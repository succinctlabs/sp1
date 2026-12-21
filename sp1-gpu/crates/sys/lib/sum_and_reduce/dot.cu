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

// Fused multi-chip base-field trace evaluation against a shared extension partial_lagrange B.
// Columns across all active chips are sorted by height descending and grouped into 4-column tiles.
// Tasks (tile_idx, chunk_idx) are ordered by chunk_idx ascending so all tiles on the GPU process
// the exact same chunk_rows slice of B concurrently, keeping B L2-resident (1 DRAM pass per shard).
// 4-column tiling + 4-step deferred Montgomery reduction keeps registers <=64 with 0 stack spills
// on both SM89 and SM120 (4 blocks/SM = 67% occupancy).
// Must be launched with blockDim.x == 256, gridDim.x == num_tasks.
__global__ __launch_bounds__(256, 4) void batchedEvaluateTracesBaseExtKernel(
    kb31_extension_t* __restrict__ output,
    kb31_extension_t* __restrict__ partial,
    const kb31_t* __restrict__ dense,
    const kb31_extension_t* __restrict__ B,
    const uint32_t* __restrict__ col_offsets,
    const uint32_t* __restrict__ col_heights,
    const uint32_t* __restrict__ col_out_idx,
    const uint32_t* __restrict__ col_pbase,
    const uint32_t* __restrict__ tasks, // low 16: tile_idx, high 16: chunk_idx
    uint32_t active_cols,
    uint32_t chunk_rows) {
    const uint32_t task = tasks[blockIdx.x];
    const uint32_t tile_idx = task & 0xffffu;
    const uint32_t chunk_idx = task >> 16;

    const uint32_t c0 = tile_idx * 4u;
    if (c0 >= active_cols) {
        return;
    }
    const uint32_t n_cols = min(4u, active_cols - c0);

    __shared__ uint32_t s_off[4];
    __shared__ uint32_t s_h[4];
    __shared__ uint32_t s_out[4];
    __shared__ uint32_t s_pbase[4];

    if (threadIdx.x < 4) {
        const uint32_t w = threadIdx.x;
        if (w < n_cols) {
            const uint32_t col = c0 + w;
            s_off[w] = col_offsets[col];
            s_h[w] = col_heights[col];
            s_out[w] = col_out_idx[col];
            s_pbase[w] = (partial != nullptr) ? col_pbase[col] : 0u;
        } else {
            s_off[w] = 0u;
            s_h[w] = 0u;
            s_out[w] = 0u;
            s_pbase[w] = 0u;
        }
    }
    __syncthreads();

    const size_t row_start = static_cast<size_t>(chunk_idx) * static_cast<size_t>(chunk_rows);
    const size_t tile_max_h = static_cast<size_t>(s_h[0]);
    if (row_start >= tile_max_h) {
        return;
    }
    const size_t row_end = min(row_start + static_cast<size_t>(chunk_rows), tile_max_h);

    kb31_extension_t sum[4];
#pragma unroll
    for (int w = 0; w < 4; w++) {
        sum[w] = kb31_extension_t::zero();
    }

    const bool fast4 = (n_cols == 4u) && (static_cast<size_t>(s_h[3]) >= row_end);
    if (fast4) {
        constexpr size_t STRIDE = 256;
        constexpr size_t STRIDE4 = 1024;
        const size_t limit4 = (row_end > 3 * STRIDE) ? (row_end - 3 * STRIDE) : 0;
        const kb31_t* __restrict__ A0 = dense + static_cast<size_t>(s_off[0]);
        const kb31_t* __restrict__ A1 = dense + static_cast<size_t>(s_off[1]);
        const kb31_t* __restrict__ A2 = dense + static_cast<size_t>(s_off[2]);
        const kb31_t* __restrict__ A3 = dense + static_cast<size_t>(s_off[3]);
        size_t i = row_start + threadIdx.x;
        for (; i < limit4; i += STRIDE4) {
            const uint4 b0 = __ldg(reinterpret_cast<const uint4*>(B + i));
            const uint4 b1 = __ldg(reinterpret_cast<const uint4*>(B + i + STRIDE));
            const uint4 b2 = __ldg(reinterpret_cast<const uint4*>(B + i + 2 * STRIDE));
            const uint4 b3 = __ldg(reinterpret_cast<const uint4*>(B + i + 3 * STRIDE));

            auto acc_col = [&](int w, const kb31_t* __restrict__ Aw) {
                const uint32_t a0 = __ldg(&Aw[i].val);
                const uint32_t a1 = __ldg(&Aw[i + STRIDE].val);
                const uint32_t a2 = __ldg(&Aw[i + 2 * STRIDE].val);
                const uint32_t a3 = __ldg(&Aw[i + 3 * STRIDE].val);
                sum[w].value[0] += kb31_t(dot_monty_reduce_4p2(
                    static_cast<uint64_t>(b0.x) * a0 + static_cast<uint64_t>(b1.x) * a1 +
                    static_cast<uint64_t>(b2.x) * a2 + static_cast<uint64_t>(b3.x) * a3));
                sum[w].value[1] += kb31_t(dot_monty_reduce_4p2(
                    static_cast<uint64_t>(b0.y) * a0 + static_cast<uint64_t>(b1.y) * a1 +
                    static_cast<uint64_t>(b2.y) * a2 + static_cast<uint64_t>(b3.y) * a3));
                sum[w].value[2] += kb31_t(dot_monty_reduce_4p2(
                    static_cast<uint64_t>(b0.z) * a0 + static_cast<uint64_t>(b1.z) * a1 +
                    static_cast<uint64_t>(b2.z) * a2 + static_cast<uint64_t>(b3.z) * a3));
                sum[w].value[3] += kb31_t(dot_monty_reduce_4p2(
                    static_cast<uint64_t>(b0.w) * a0 + static_cast<uint64_t>(b1.w) * a1 +
                    static_cast<uint64_t>(b2.w) * a2 + static_cast<uint64_t>(b3.w) * a3));
            };
            acc_col(0, A0);
            acc_col(1, A1);
            acc_col(2, A2);
            acc_col(3, A3);
        }
        for (; i < row_end; i += STRIDE) {
            const kb31_extension_t b = dot_load_ext_ldg(B + i);
            sum[0] += b * kb31_t(__ldg(&A0[i].val));
            sum[1] += b * kb31_t(__ldg(&A1[i].val));
            sum[2] += b * kb31_t(__ldg(&A2[i].val));
            sum[3] += b * kb31_t(__ldg(&A3[i].val));
        }
    } else {
        for (size_t i = row_start + threadIdx.x; i < row_end; i += 256) {
            const kb31_extension_t b = dot_load_ext_ldg(B + i);
#pragma unroll
            for (int w = 0; w < 4; w++) {
                if (static_cast<uint32_t>(w) < n_cols && i < static_cast<size_t>(s_h[w])) {
                    const kb31_t a(__ldg(&dense[static_cast<size_t>(s_off[w]) + i].val));
                    sum[w] += b * a;
                }
            }
        }
    }

    __shared__ kb31_extension_t sh[4][8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warpId = threadIdx.x >> 5;
#pragma unroll
    for (int w = 0; w < 4; w++) {
        if (static_cast<uint32_t>(w) < n_cols) {
            const kb31_extension_t wsum = dot_warp_reduce_sum(sum[w]);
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
            (w < n_cols) ? sh[w][sub] : kb31_extension_t::zero();
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            kb31_extension_t other;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                other.value[c].val = __shfl_down_sync(0xffffffffu, v.value[c].val, off);
            }
            v += other;
        }
        if (sub == 0 && w < n_cols && row_start < static_cast<size_t>(s_h[w])) {
            if (partial == nullptr) {
                kb31_extension_t::store(output, s_out[w], v);
            } else {
                kb31_extension_t::store(
                    partial, static_cast<size_t>(s_pbase[w]) + chunk_idx, v);
            }
        }
    }
}

// One warp reduces one column's partial chunk sums and writes directly to output[out_idx].
// Must be launched with blockDim.x == 256, gridDim.x == ceil(active_cols / 8).
__global__ __launch_bounds__(256, 4) void batchedEvaluateTracesBaseExtReduceKernel(
    kb31_extension_t* __restrict__ output,
    const kb31_extension_t* __restrict__ partial,
    const uint32_t* __restrict__ col_heights,
    const uint32_t* __restrict__ col_out_idx,
    const uint32_t* __restrict__ col_pbase,
    uint32_t active_cols,
    uint32_t chunk_rows) {
    const uint32_t col = blockIdx.x * 8u + (threadIdx.x >> 5);
    if (col >= active_cols) {
        return;
    }
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = col_heights[col];
    const uint32_t out_idx = col_out_idx[col];
    const uint32_t n_chunks = (h + chunk_rows - 1u) / chunk_rows;
    const size_t base = static_cast<size_t>(col_pbase[col]);

    kb31_extension_t v = kb31_extension_t::zero();
    for (uint32_t k = lane; k < n_chunks; k += 32u) {
        v += dot_load_ext_ldg(partial + base + k);
    }
    v = dot_warp_reduce_sum(v);
    if (lane == 0) {
        kb31_extension_t::store(output, out_idx, v);
    }
}

extern "C" void* batched_evaluate_traces_base_ext_kernel() {
    return (void*)batchedEvaluateTracesBaseExtKernel;
}

extern "C" void* batched_evaluate_traces_base_ext_reduce_kernel() {
    return (void*)batchedEvaluateTracesBaseExtReduceKernel;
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
