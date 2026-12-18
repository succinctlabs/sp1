#include "sum_and_reduce/dot.cuh"
#include "sum_and_reduce/reduction.cuh"

template <typename F, typename BaseF>
__global__ void partialBlockInnerProductKernel(
    F* __restrict__ partial,
    F* __restrict__ A,
    BaseF* __restrict__ B,
    size_t width,
    size_t height) {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    AddOp<F> op;

    F thread_val = op.initial();

    size_t batchIdx = blockDim.y * blockIdx.y + threadIdx.y;
    if (batchIdx >= width) {
        return;
    }

    // Stride loop to accumulate partial sum
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        op.evalAssign(thread_val, A[batchIdx * height + i] * B[batchIdx * height + i]);
    }

    // Allocate shared memory
    extern __shared__ unsigned char memory[];
    F* shared = reinterpret_cast<F*>(memory);

    // // Warp-level reduction within tiles
    thread_val = partialBlockReduce(block, tile, thread_val, shared, op);

    // Write the result to the partial_sums array
    if (block.thread_rank() == 0) {
        partial[batchIdx * gridDim.x + blockIdx.x] = shared[0];
    }
}

extern "C" void* partial_inner_product_koala_bear_kernel() {
    return (void*)partialBlockInnerProductKernel<kb31_t, kb31_t>;
}

extern "C" void* partial_inner_product_koala_bear_extension_kernel() {
    return (void*)partialBlockInnerProductKernel<kb31_extension_t, kb31_extension_t>;
}

extern "C" void* partial_inner_product_koala_bear_base_extension_kernel() {
    return (void*)partialBlockInnerProductKernel<kb31_extension_t, kb31_t>;
}

template <typename EF, typename F>
__global__ void partialBlockDotKernel(
    EF* __restrict__ partial,
    F* __restrict__ A,
    EF* B,
    size_t width,
    size_t height) {
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    AddOp<EF> op;

    EF thread_val = op.initial();

    size_t batchIdx = blockDim.y * blockIdx.y + threadIdx.y;
    if (batchIdx >= width) {
        return;
    }

    // Stride loop to accumulate partial sum
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        F a = F::load(A, batchIdx * height + i);
        EF b = EF::load(B, i);
        EF c = b * a;
        op.evalAssign(thread_val, c);
    }

    // Allocate shared memory
    extern __shared__ unsigned char memory[];
    EF* shared = reinterpret_cast<EF*>(memory);

    // // Warp-level reduction within tiles
    thread_val = partialBlockReduce(block, tile, thread_val, shared, op);

    // Write the result to the partial_sums array
    if (block.thread_rank() == 0) {
        EF::store(partial, batchIdx * gridDim.x + blockIdx.x, shared[0]);
    }
}

namespace {
__device__ __forceinline__ uint32_t dot_monty_reduce_4p2(uint64_t x) {
    uint32_t lo = static_cast<uint32_t>(x);
    uint32_t hi = static_cast<uint32_t>(x >> 32);
    hi = min(hi, hi - kb31_t::MOD);
    const uint32_t red = lo * 0x7effffffu;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(lo), "+r"(hi)
        : "r"(red), "r"(kb31_t::MOD));
    return min(hi, hi - kb31_t::MOD);
}

__device__ __forceinline__ kb31_extension_t dot_load_ext_ldg(const kb31_extension_t* ptr) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr));
    kb31_extension_t r;
    r.value[0].val = v.x;
    r.value[1].val = v.y;
    r.value[2].val = v.z;
    r.value[3].val = v.w;
    return r;
}

__device__ __forceinline__ kb31_extension_t dot_warp_reduce_sum(kb31_extension_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        kb31_extension_t other;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            other.value[c].val = __shfl_down_sync(0xffffffffu, v.value[c].val, offset);
        }
        v += other;
    }
    return v;
}
} // namespace

// Processes 4 columns of base-field matrix A simultaneously against shared extension vector B,
// cutting B L2/DRAM reads by 4x and deferring Montgomery reduction across 4 stride steps.
// Must be launched with blockDim.x == 256, blockDim.y == 1, gridDim.y == ceil(width / 4).
__global__ void partialBlockDotBaseExtTiled4Kernel(
    kb31_extension_t* __restrict__ partial,
    const kb31_t* __restrict__ A,
    const kb31_extension_t* __restrict__ B,
    size_t width,
    size_t height) {
    const size_t c0 = static_cast<size_t>(blockIdx.y) * 4;
    if (c0 >= width) {
        return;
    }
    const size_t n_cols = min(static_cast<size_t>(4), width - c0);

    kb31_extension_t sum[4];
#pragma unroll
    for (int w = 0; w < 4; w++) {
        sum[w] = kb31_extension_t::zero();
    }

    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t stride4 = stride << 2;
    const size_t limit4 = (height > stride * 3) ? (height - stride * 3) : 0;
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (n_cols == 4) {
        const kb31_t* __restrict__ A0 = A + (c0 + 0) * height;
        const kb31_t* __restrict__ A1 = A + (c0 + 1) * height;
        const kb31_t* __restrict__ A2 = A + (c0 + 2) * height;
        const kb31_t* __restrict__ A3 = A + (c0 + 3) * height;

        for (; i < limit4; i += stride4) {
            uint64_t acc[4][4] = {};
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const size_t idx = i + static_cast<size_t>(u) * stride;
                const kb31_extension_t b = dot_load_ext_ldg(B + idx);
                const uint32_t a0 = __ldg(&A0[idx].val);
                const uint32_t a1 = __ldg(&A1[idx].val);
                const uint32_t a2 = __ldg(&A2[idx].val);
                const uint32_t a3 = __ldg(&A3[idx].val);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const uint64_t bv = b.value[c].val;
                    acc[0][c] += bv * a0;
                    acc[1][c] += bv * a1;
                    acc[2][c] += bv * a2;
                    acc[3][c] += bv * a3;
                }
            }
#pragma unroll
            for (int w = 0; w < 4; w++) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    sum[w].value[c] += kb31_t(dot_monty_reduce_4p2(acc[w][c]));
                }
            }
        }

        if (i < height) {
            uint64_t acc[4][4] = {};
            for (; i < height; i += stride) {
                const kb31_extension_t b = dot_load_ext_ldg(B + i);
                const uint32_t a0 = __ldg(&A0[i].val);
                const uint32_t a1 = __ldg(&A1[i].val);
                const uint32_t a2 = __ldg(&A2[i].val);
                const uint32_t a3 = __ldg(&A3[i].val);
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    const uint64_t bv = b.value[c].val;
                    acc[0][c] += bv * a0;
                    acc[1][c] += bv * a1;
                    acc[2][c] += bv * a2;
                    acc[3][c] += bv * a3;
                }
            }
#pragma unroll
            for (int w = 0; w < 4; w++) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    sum[w].value[c] += kb31_t(dot_monty_reduce_4p2(acc[w][c]));
                }
            }
        }
    } else {
        for (; i < limit4; i += stride4) {
            uint64_t acc[3][4] = {};
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const size_t idx = i + static_cast<size_t>(u) * stride;
                const kb31_extension_t b = dot_load_ext_ldg(B + idx);
                for (size_t w = 0; w < n_cols; w++) {
                    const uint32_t av = __ldg(&A[(c0 + w) * height + idx].val);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        acc[w][c] += static_cast<uint64_t>(b.value[c].val) * av;
                    }
                }
            }
            for (size_t w = 0; w < n_cols; w++) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    sum[w].value[c] += kb31_t(dot_monty_reduce_4p2(acc[w][c]));
                }
            }
        }

        if (i < height) {
            uint64_t acc[3][4] = {};
            for (; i < height; i += stride) {
                const kb31_extension_t b = dot_load_ext_ldg(B + i);
                for (size_t w = 0; w < n_cols; w++) {
                    const uint32_t av = __ldg(&A[(c0 + w) * height + i].val);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        acc[w][c] += static_cast<uint64_t>(b.value[c].val) * av;
                    }
                }
            }
            for (size_t w = 0; w < n_cols; w++) {
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    sum[w].value[c] += kb31_t(dot_monty_reduce_4p2(acc[w][c]));
                }
            }
        }
    }

    __shared__ kb31_extension_t sh[4][8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warpId = threadIdx.x >> 5;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        if (static_cast<size_t>(w) < n_cols) {
            kb31_extension_t wsum = dot_warp_reduce_sum(sum[w]);
            if (lane == 0) {
                sh[w][warpId] = wsum;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 32) {
        const uint32_t w = threadIdx.x >> 3;
        const uint32_t sub = threadIdx.x & 7u;
        kb31_extension_t v =
            (static_cast<size_t>(w) < n_cols) ? sh[w][sub] : kb31_extension_t::zero();
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            kb31_extension_t other;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                other.value[c].val = __shfl_down_sync(0xffffffffu, v.value[c].val, off);
            }
            v += other;
        }
        if (sub == 0 && static_cast<size_t>(w) < n_cols) {
            kb31_extension_t::store(partial, (c0 + w) * gridDim.x + blockIdx.x, v);
        }
    }
}

extern "C" void* partial_dot_koala_bear_kernel() {
    return (void*)partialBlockDotKernel<kb31_t, kb31_t>;
}

extern "C" void* partial_dot_koala_bear_extension_kernel() {
    return (void*)partialBlockDotKernel<kb31_extension_t, kb31_extension_t>;
}

extern "C" void* partial_dot_koala_bear_base_extension_kernel() {
    return (void*)partialBlockDotKernel<kb31_extension_t, kb31_t>;
}

extern "C" void* partial_dot_koala_bear_base_extension_tiled4_kernel() {
    return (void*)partialBlockDotBaseExtTiled4Kernel;
}

template <typename F, typename EF>
__global__ void dotAlongShortDimensionKernel(
    EF* __restrict__ result,
    F* __restrict__ A,
    EF* B,
    size_t width,
    size_t height) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        EF acc = EF::zero();
        for (size_t j = 0; j < width; j++) {
            EF b = EF::load(B, j);
            F a = F::load(A, j * height + i);
            acc += b * a;
        }
        EF::store(result, i, acc);
    }
}

extern "C" void* dot_along_short_dimension_kernel_koala_bear_base_base() {
    return (void*)dotAlongShortDimensionKernel<kb31_t, kb31_t>;
}

extern "C" void* dot_along_short_dimension_kernel_koala_bear_base_extension() {
    return (void*)dotAlongShortDimensionKernel<kb31_t, kb31_extension_t>;
}

extern "C" void* dot_along_short_dimension_kernel_koala_bear_extension_extension() {
    return (void*)dotAlongShortDimensionKernel<kb31_extension_t, kb31_extension_t>;
}
