#include "basefold/basefold.cuh"

#include "fields/kb31_t.cuh"
#include "fields/kb31_extension_t.cuh"

namespace {
constexpr uint32_t KB31_MOD_C = 0x7f000001u;
constexpr uint32_t KB31_R_C = 0x01fffffeu; // 2^32 mod P (Montgomery form of 1)
// Canonical inverse of KoalaBear's 2^24-th two-adic generator (3^127)^{-1} mod P.
constexpr uint32_t KB31_G24_INV_CANON = 1796240327u;

constexpr uint32_t kb31_mul_canon(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % KB31_MOD_C);
}

constexpr uint32_t kb31_pow_canon(uint32_t base, uint32_t exp) {
    uint32_t acc = 1u;
    uint32_t b = base;
    while (exp > 0) {
        if (exp & 1u) acc = kb31_mul_canon(acc, b);
        b = kb31_mul_canon(b, b);
        exp >>= 1;
    }
    return acc;
}

constexpr uint32_t kb31_to_mont_c(uint32_t a) { return kb31_mul_canon(a, KB31_R_C); }

struct InvTwiddleTable {
    uint32_t t0[256]; // g_24^{-k}
    uint32_t t1[256]; // g_24^{-(k << 8)}
    uint32_t t2[128]; // g_24^{-(k << 16)}
};

constexpr InvTwiddleTable make_inv_twiddle_table() {
    InvTwiddleTable tbl{};
    const uint32_t g0 = KB31_G24_INV_CANON;
    const uint32_t g1 = kb31_pow_canon(g0, 256u);
    const uint32_t g2 = kb31_pow_canon(g1, 256u);
    uint32_t cur = 1u;
    for (int k = 0; k < 256; k++) {
        tbl.t0[k] = kb31_to_mont_c(cur);
        cur = kb31_mul_canon(cur, g0);
    }
    cur = 1u;
    for (int k = 0; k < 256; k++) {
        tbl.t1[k] = kb31_to_mont_c(cur);
        cur = kb31_mul_canon(cur, g1);
    }
    cur = 1u;
    for (int k = 0; k < 128; k++) {
        tbl.t2[k] = kb31_to_mont_c(cur);
        cur = kb31_mul_canon(cur, g2);
    }
    return tbl;
}

__constant__ constexpr InvTwiddleTable KB31_INV_TWIDDLES = make_inv_twiddle_table();

__device__ __forceinline__ kb31_t lookup_inv_twiddle_e24(uint32_t e24) {
    kb31_t a, b, c;
    a.val = KB31_INV_TWIDDLES.t0[e24 & 0xFFu];
    b.val = KB31_INV_TWIDDLES.t1[(e24 >> 8) & 0xFFu];
    c.val = KB31_INV_TWIDDLES.t2[e24 >> 16];
    return (a * b) * c;
}

__device__ __forceinline__ kb31_extension_t warpReduceSumExtBf(kb31_extension_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        kb31_extension_t other;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            other.value[k].val = __shfl_down_sync(0xffffffffu, v.value[k].val, offset);
        }
        v += other;
    }
    return v;
}

__device__ __forceinline__ void blockReduceStoreExtBf(
    kb31_extension_t acc, kb31_extension_t* __restrict__ block_sums) {
    __shared__ kb31_extension_t s_red[8];
    acc = warpReduceSumExtBf(acc);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) {
        s_red[warp] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        kb31_extension_t total = s_red[0];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_red[w];
        }
        kb31_extension_t::store(block_sums, blockIdx.x, total);
    }
}
} // namespace

template <typename F, typename EF>
__global__ void batchKernel(F* input, EF* output, EF* betaPowers, size_t height, size_t width) {
    for (size_t rowIdx = blockIdx.x * blockDim.x + threadIdx.x; rowIdx < height;
         rowIdx += blockDim.x * gridDim.x) {
        EF accumulator = EF::zero();
        for (size_t colIdx = 0; colIdx < width; colIdx++) {
            accumulator += betaPowers[colIdx] * input[colIdx * height + rowIdx];
        }
        output[rowIdx] = accumulator;
    }
}

extern "C" void* batch_koala_bear_base_ext_kernel() {
    return (void*)batchKernel<kb31_t, kb31_extension_t>;
}

// Fused batching + flatten-to-base with shared-memory caching of betaPowers.
template <typename F, typename EF>
__global__ void batchAndFlattenKernel(
    const F* __restrict__ input,
    EF* __restrict__ output_mle,
    F* __restrict__ output_flattened,
    const EF* __restrict__ betaPowers,
    size_t height,
    size_t width) {
    constexpr size_t TILE = 256;
    __shared__ EF s_beta[TILE];

    const size_t rowIdx = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = rowIdx < height;
    EF accumulator = EF::zero();

    for (size_t baseCol = 0; baseCol < width; baseCol += TILE) {
        const size_t tileLen = min(TILE, width - baseCol);
        if (threadIdx.x < tileLen) {
            s_beta[threadIdx.x] = EF::load(betaPowers, baseCol + threadIdx.x);
        }
        __syncthreads();

        if (valid) {
            const F* ptr = input + baseCol * height + rowIdx;
            for (size_t c = 0; c < tileLen; c++) {
                accumulator += s_beta[c] * ptr[c * height];
            }
        }
        __syncthreads();
    }

    if (valid) {
        EF::store(output_mle, rowIdx, accumulator);
#pragma unroll
        for (int k = 0; k < EF::D; k++) {
            output_flattened[k * height + rowIdx] = accumulator.value[k];
        }
    }
}

extern "C" void* batch_and_flatten_koala_bear_base_ext_kernel() {
    return (void*)batchAndFlattenKernel<kb31_t, kb31_extension_t>;
}

template <typename F, typename EF>
__global__ void batchKernelFlattened(
    F* __restrict__ input,
    F* __restrict__ output,
    EF* betaPowers,
    size_t height,
    size_t width) {
    for (size_t rowIdx = blockIdx.x * blockDim.x + threadIdx.x; rowIdx < height;
         rowIdx += blockDim.x * gridDim.x) {
        EF accumulator = EF::zero();
        for (size_t colIdx = 0; colIdx < width; colIdx++) {
            accumulator += betaPowers[colIdx] * input[colIdx * height + rowIdx];
        }
        for (int k = 0; k < EF::D; k++) {
            output[k * height + rowIdx] += accumulator.value[k];
        }
    }
}

extern "C" void* batch_koala_bear_base_ext_kernel_flattened() {
    return (void*)batchKernelFlattened<kb31_t, kb31_extension_t>;
}

template <typename F, typename EF>
__global__ void
transposeEvenOdd(F* __restrict__ input, F* __restrict__ output, size_t outputHeight) {
    size_t inputHeight = outputHeight << 1;
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < outputHeight;
         i += blockDim.x * gridDim.x) {
#pragma unroll
        for (size_t k = 0; k < EF::D; k++) {
            uint2 pair = reinterpret_cast<const uint2*>(input + k * inputHeight)[i];
            kb31_t ev, od;
            ev.val = pair.x;
            od.val = pair.y;
            output[k * outputHeight + i] = ev;
            output[(k + EF::D) * outputHeight + i] = od;
        }
    }
}

extern "C" void* transpose_even_odd_koala_bear_base_ext_kernel() {
    return (void*)transposeEvenOdd<kb31_t, kb31_extension_t>;
}

template <typename F, typename EF>
__global__ void flattenToBase(EF* __restrict__ input, F* __restrict__ output, size_t height) {
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        EF inputValue = EF::load(input, i);
#pragma unroll
        for (size_t k = 0; k < EF::D; k++) {
            output[k * height + i] = inputValue.value[k];
        }
    }
}

extern "C" void* flatten_to_base_koala_bear_base_ext_kernel() {
    return (void*)flattenToBase<kb31_t, kb31_extension_t>;
}

// Adjacent entries are evaluations at x and -x in bit-reversed order.
__global__ void foldCodeword(
    const kb31_t* __restrict__ input, kb31_t* __restrict__ output,
    kb31_extension_t half_beta, kb31_t inverse_generator, uint32_t log_output_height) {
    const uint32_t height = 1u << log_output_height;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= height) return;
    const uint32_t e24 = log_output_height == 0 ? 0u : (__brev(i) >> 9);
    const kb31_t inverse_x = lookup_inv_twiddle_e24(e24);
    kb31_extension_t even, odd;
#pragma unroll
    for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
        uint2 pair = reinterpret_cast<const uint2*>(input + k * (2 * height))[i];
        even.value[k].val = pair.x;
        odd.value[k].val = pair.y;
    }
    const kb31_t half = kb31_t::from_canonical_u32((kb31_t::MOD + 1u) / 2u);
    const kb31_extension_t folded = (even + odd) * half + ((even - odd) * inverse_x) * half_beta;
#pragma unroll
    for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
        output[k * height + i] = folded.value[k];
    }
}

extern "C" void* fold_codeword_koala_bear_kernel() { return (void*)foldCodeword; }

// Fused FRI fold directly from leaves_r [8, in_half_h] -> leaves_{r+1} [8, in_half_h/2],
// eliminating the intermediate [4, in_half_h] codeword and transposeEvenOdd pass.
__global__ void foldLeavesToLeaves(
    const kb31_t* __restrict__ input,
    kb31_t* __restrict__ output,
    kb31_extension_t half_beta,
    uint32_t log_in_half_height) {
    const uint32_t in_half_h = 1u << log_in_half_height;
    const uint32_t out_half_h = in_half_h >> 1;
    const kb31_t half = kb31_t::from_canonical_u32((kb31_t::MOD + 1u) / 2u);

    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < out_half_h;
         j += blockDim.x * gridDim.x) {
        // Pair of output indices: i0 = 2*j, i1 = 2*j + 1.
        // __brev(2*j) >> 9 has bit 22 == 0; __brev(2*j + 1) >> 9 sets bit 22 (b2 | 64).
        const uint32_t e24_even = __brev(j << 1) >> 9;
        kb31_t t0, t1, t2_ev, t2_od;
        t0.val = KB31_INV_TWIDDLES.t0[e24_even & 0xFFu];
        t1.val = KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu];
        const uint32_t b2 = e24_even >> 16;
        t2_ev.val = KB31_INV_TWIDDLES.t2[b2];
        t2_od.val = KB31_INV_TWIDDLES.t2[b2 | 64u];
        const kb31_t p01 = t0 * t1;
        const kb31_t inv_x0 = p01 * t2_ev;
        const kb31_t inv_x1 = p01 * t2_od;

        kb31_extension_t even0, odd0, even1, odd1;
#pragma unroll
        for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
            uint2 ev = reinterpret_cast<const uint2*>(input + k * in_half_h)[j];
            uint2 od = reinterpret_cast<const uint2*>(input + (k + kb31_extension_t::D) * in_half_h)[j];
            even0.value[k].val = ev.x;
            even1.value[k].val = ev.y;
            odd0.value[k].val = od.x;
            odd1.value[k].val = od.y;
        }

        const kb31_extension_t folded0 = (even0 + odd0) * half + ((even0 - odd0) * inv_x0) * half_beta;
        const kb31_extension_t folded1 = (even1 + odd1) * half + ((even1 - odd1) * inv_x1) * half_beta;

#pragma unroll
        for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
            output[k * out_half_h + j] = folded0.value[k];
            output[(k + kb31_extension_t::D) * out_half_h + j] = folded1.value[k];
        }
    }
}

extern "C" void* fold_leaves_to_leaves_koala_bear_kernel() { return (void*)foldLeavesToLeaves; }

// Last FRI round: compute final_poly = folded[0] directly from leaves_{d-1}[0..7, 0].
__global__ void foldLeavesFinal(
    const kb31_t* __restrict__ input,
    kb31_extension_t* __restrict__ output,
    kb31_extension_t half_beta,
    uint32_t in_half_h) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        kb31_extension_t even, odd;
#pragma unroll
        for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
            even.value[k] = input[k * in_half_h];
            odd.value[k] = input[(k + kb31_extension_t::D) * in_half_h];
        }
        const kb31_t half = kb31_t::from_canonical_u32((kb31_t::MOD + 1u) / 2u);
        const kb31_extension_t folded = (even + odd) * half + (even - odd) * half_beta;
        kb31_extension_t::store(output, 0, folded);
    }
}

extern "C" void* fold_leaves_final_koala_bear_kernel() { return (void*)foldLeavesFinal; }

// Computes sum_{j=0}^{half_height-1} mle[2*j] * eq[j] for BaseFold round 0.
// Must be launched with blockDim.x == 256.
__global__ void dotEvenExtKernel(
    const kb31_extension_t* __restrict__ mle,
    const kb31_extension_t* __restrict__ eq,
    kb31_extension_t* __restrict__ block_sums,
    size_t half_height) {
    using EF = kb31_extension_t;
    EF acc = EF::zero();
    for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < half_height;
         j += blockDim.x * gridDim.x) {
        acc += EF::load(mle, j << 1) * EF::load(eq, j);
    }
    blockReduceStoreExtBf(acc, block_sums);
}

extern "C" void* dot_even_ext_koala_bear_kernel() { return (void*)dotEvenExtKernel; }

// Fused FRI round MLE fold + eq fold + next round's zero_val dot product:
//   mle_out[2k]   = mle_in[4k]   + beta * mle_in[4k+1]
//   mle_out[2k+1] = mle_in[4k+2] + beta * mle_in[4k+3]
//   eq_out[k]     = eq_in[2k]    + eq_in[2k+1]
//   block_sums    = sum_k mle_out[2k] * eq_out[k]
// Must be launched with blockDim.x == 256.
__global__ void foldMleEqAndDotEvenKernel(
    const kb31_extension_t* __restrict__ mle_in,
    const kb31_extension_t* __restrict__ eq_in,
    kb31_extension_t* __restrict__ mle_out,
    kb31_extension_t* __restrict__ eq_out,
    kb31_extension_t* __restrict__ block_sums,
    kb31_extension_t beta,
    size_t out_eq_len) {
    using EF = kb31_extension_t;
    EF acc = EF::zero();
    for (size_t k = blockIdx.x * blockDim.x + threadIdx.x; k < out_eq_len;
         k += blockDim.x * gridDim.x) {
        const size_t base4 = k << 2;
        const EF m0 = EF::load(mle_in, base4 + 0);
        const EF m1 = EF::load(mle_in, base4 + 1);
        const EF m2 = EF::load(mle_in, base4 + 2);
        const EF m3 = EF::load(mle_in, base4 + 3);
        const EF folded_even = m0 + beta * m1;
        const EF folded_odd = m2 + beta * m3;
        EF::store(mle_out, (k << 1) + 0, folded_even);
        EF::store(mle_out, (k << 1) + 1, folded_odd);

        const EF e_folded = EF::load(eq_in, k << 1) + EF::load(eq_in, (k << 1) + 1);
        EF::store(eq_out, k, e_folded);
        acc += folded_even * e_folded;
    }
    blockReduceStoreExtBf(acc, block_sums);
}

extern "C" void* fold_mle_eq_and_dot_even_koala_bear_kernel() {
    return (void*)foldMleEqAndDotEvenKernel;
}
