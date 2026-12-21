#include "basefold/basefold.cuh"

#include "fields/kb31_t.cuh"
#include "fields/kb31_extension_t.cuh"
#include "poseidon2/poseidon2.cuh"
#include "poseidon2/duplex_challenger_warp16.cuh"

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

__device__ constexpr InvTwiddleTable KB31_INV_TWIDDLES = make_inv_twiddle_table();

// Canonical KoalaBear 2^24-th two-adic generator 3^127 mod P.
constexpr uint32_t KB31_G24_CANON = kb31_pow_canon(3u, 127u);
static_assert(
    kb31_mul_canon(KB31_G24_CANON, KB31_G24_INV_CANON) == 1u,
    "KB31_G24_CANON must be inverse of KB31_G24_INV_CANON");

struct FwdTwiddleTable {
    uint32_t t0[256];   // g_24^{k}
    uint32_t t1[256];   // g_24^{k << 8}
    uint32_t t2[256];   // g_24^{k << 16}
    uint32_t w256[128]; // omega_256^{k} = g_24^{k << 16}
};

constexpr FwdTwiddleTable make_fwd_twiddle_table() {
    FwdTwiddleTable tbl{};
    const uint32_t g0 = KB31_G24_CANON;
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
    for (int k = 0; k < 256; k++) {
        uint32_t m = kb31_to_mont_c(cur);
        tbl.t2[k] = m;
        if (k < 128) {
            tbl.w256[k] = m;
        }
        cur = kb31_mul_canon(cur, g2);
    }
    return tbl;
}

__device__ constexpr FwdTwiddleTable KB31_FWD_TWIDDLES = make_fwd_twiddle_table();

__device__ __forceinline__ kb31_t lookup_inv_twiddle_e24(uint32_t e24) {
    kb31_t a, b, c;
    a.val = __ldg(&KB31_INV_TWIDDLES.t0[e24 & 0xFFu]);
    b.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24 >> 8) & 0xFFu]);
    c.val = __ldg(&KB31_INV_TWIDDLES.t2[e24 >> 16]);
    a *= b;
    a *= c;
    return a;
}

__device__ __forceinline__ kb31_t lookup_fwd_twiddle_e24(uint32_t e24) {
    kb31_t a, b, c;
    a.val = __ldg(&KB31_FWD_TWIDDLES.t0[e24 & 0xFFu]);
    b.val = __ldg(&KB31_FWD_TWIDDLES.t1[(e24 >> 8) & 0xFFu]);
    c.val = __ldg(&KB31_FWD_TWIDDLES.t2[(e24 >> 16) & 0xFFu]);
    a *= b;
    a *= c;
    return a;
}

__device__ __forceinline__ kb31_t halve_kb31(kb31_t x) {
    constexpr uint32_t HALF_P1 = (KB31_MOD_C + 1u) >> 1;
    kb31_t r;
    r.val = (x.val >> 1) + ((x.val & 1u) ? HALF_P1 : 0u);
    return r;
}

__device__ __forceinline__ kb31_extension_t halve_ext(kb31_extension_t x) {
    kb31_extension_t r;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        r.value[k] = halve_kb31(x.value[k]);
    }
    return r;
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

__device__ __forceinline__ uint32_t kb31_monty_reduce_4p2(uint64_t x) {
    uint32_t tl = static_cast<uint32_t>(x);
    uint32_t th = static_cast<uint32_t>(x >> 32);
    // x <= 4*(MOD-1)^2 => th < 2*MOD; fold th into [0, MOD) so th + (red*MOD + tl)>>32 < 2*MOD.
    th = min(th, th - kb31_t::MOD);
    const uint32_t red = tl * kb31_extension_t::M;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32   %1, %2, %3, %1;\n\t"
        : "+r"(tl), "+r"(th)
        : "r"(red), "r"(kb31_t::MOD));
    return min(th, th - kb31_t::MOD);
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
            size_t c = 0;
            for (; c + 4u <= tileLen; c += 4u) {
                const uint32_t v0 = __ldg(&ptr[(c + 0u) * height].val);
                const uint32_t v1 = __ldg(&ptr[(c + 1u) * height].val);
                const uint32_t v2 = __ldg(&ptr[(c + 2u) * height].val);
                const uint32_t v3 = __ldg(&ptr[(c + 3u) * height].val);
                const EF b0 = s_beta[c + 0u];
                const EF b1 = s_beta[c + 1u];
                const EF b2 = s_beta[c + 2u];
                const EF b3 = s_beta[c + 3u];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    uint64_t acc = static_cast<uint64_t>(v0) * b0.value[k].val;
                    acc += static_cast<uint64_t>(v1) * b1.value[k].val;
                    acc += static_cast<uint64_t>(v2) * b2.value[k].val;
                    acc += static_cast<uint64_t>(v3) * b3.value[k].val;
                    accumulator.value[k] += kb31_t(kb31_monty_reduce_4p2(acc));
                }
            }
            if (c < tileLen) {
                uint64_t acc[4] = {0ull, 0ull, 0ull, 0ull};
                for (; c < tileLen; c++) {
                    const uint32_t v = __ldg(&ptr[c * height].val);
                    const EF b = s_beta[c];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        acc[k] += static_cast<uint64_t>(v) * b.value[k].val;
                    }
                }
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    accumulator.value[k] += kb31_t(kb31_monty_reduce_4p2(acc[k]));
                }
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
    const kb31_extension_t folded = halve_ext(even + odd) + ((even - odd) * inverse_x) * half_beta;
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

    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < out_half_h;
         j += blockDim.x * gridDim.x) {
        // Pair of output indices: i0 = 2*j, i1 = 2*j + 1.
        // __brev(2*j) >> 9 has bit 22 == 0; __brev(2*j + 1) >> 9 sets bit 22 (b2 | 64).
        const uint32_t e24_even = __brev(j << 1) >> 9;
        kb31_t t0, t1, t2_ev, t2_od;
        t0.val = __ldg(&KB31_INV_TWIDDLES.t0[e24_even & 0xFFu]);
        t1.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu]);
        const uint32_t b2 = e24_even >> 16;
        t2_ev.val = __ldg(&KB31_INV_TWIDDLES.t2[b2]);
        t2_od.val = __ldg(&KB31_INV_TWIDDLES.t2[b2 | 64u]);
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

        const kb31_extension_t folded0 = halve_ext(even0 + odd0) + ((even0 - odd0) * inv_x0) * half_beta;
        const kb31_extension_t folded1 = halve_ext(even1 + odd1) + ((even1 - odd1) * inv_x1) * half_beta;

#pragma unroll
        for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
            output[k * out_half_h + j] = folded0.value[k];
            output[(k + kb31_extension_t::D) * out_half_h + j] = folded1.value[k];
        }
    }
}

extern "C" void* fold_leaves_to_leaves_koala_bear_kernel() { return (void*)foldLeavesToLeaves; }

__global__ void foldLeavesToLeavesDevBeta(
    const kb31_t* __restrict__ input,
    kb31_t* __restrict__ output,
    const kb31_extension_t* __restrict__ half_beta_ptr,
    uint32_t log_in_half_height) {
    const kb31_extension_t half_beta = kb31_extension_t::load(half_beta_ptr, 0);
    const uint32_t in_half_h = 1u << log_in_half_height;
    const uint32_t out_half_h = in_half_h >> 1;

    for (uint32_t j = blockIdx.x * blockDim.x + threadIdx.x; j < out_half_h;
         j += blockDim.x * gridDim.x) {
        const uint32_t e24_even = __brev(j << 1) >> 9;
        kb31_t t0, t1, t2_ev, t2_od;
        t0.val = __ldg(&KB31_INV_TWIDDLES.t0[e24_even & 0xFFu]);
        t1.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu]);
        const uint32_t b2 = e24_even >> 16;
        t2_ev.val = __ldg(&KB31_INV_TWIDDLES.t2[b2]);
        t2_od.val = __ldg(&KB31_INV_TWIDDLES.t2[b2 | 64u]);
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

        const kb31_extension_t folded0 = halve_ext(even0 + odd0) + ((even0 - odd0) * inv_x0) * half_beta;
        const kb31_extension_t folded1 = halve_ext(even1 + odd1) + ((even1 - odd1) * inv_x1) * half_beta;

#pragma unroll
        for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
            output[k * out_half_h + j] = folded0.value[k];
            output[(k + kb31_extension_t::D) * out_half_h + j] = folded1.value[k];
        }
    }
}

extern "C" void* fold_leaves_to_leaves_dev_beta_koala_bear_kernel() {
    return (void*)foldLeavesToLeavesDevBeta;
}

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
        const kb31_extension_t folded = halve_ext(even + odd) + (even - odd) * half_beta;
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

__global__ void foldMleEqAndDotEvenDevBetaKernel(
    const kb31_extension_t* __restrict__ mle_in,
    const kb31_extension_t* __restrict__ eq_in,
    kb31_extension_t* __restrict__ mle_out,
    kb31_extension_t* __restrict__ eq_out,
    kb31_extension_t* __restrict__ block_sums,
    const kb31_extension_t* __restrict__ beta_ptr,
    size_t out_eq_len) {
    using EF = kb31_extension_t;
    const EF beta = EF::load(beta_ptr, 0);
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

extern "C" void* fold_mle_eq_and_dot_even_dev_beta_koala_bear_kernel() {
    return (void*)foldMleEqAndDotEvenDevBetaKernel;
}

namespace {
constexpr uint32_t FRI_TAIL_MAX_ROUNDS = 12u;
constexpr uint32_t FRI_ASYNC_MAX_ROUNDS = 28u;

struct FriMetaHash {
    kb31_t h[8];
};

struct alignas(16) FriAsyncHeader {
    sp1_duplex::PackedDuplexState challenger;
    uint32_t _pad[2];
    kb31_extension_t claim;
};

struct alignas(16) FriAsyncState {
    sp1_duplex::PackedDuplexState challenger;
    uint32_t _pad[2];
    kb31_extension_t claim;
    kb31_extension_t cur_beta;
    kb31_extension_t cur_half_beta;
    kb31_extension_t final_poly;
    kb31_extension_t uni_zero[FRI_ASYNC_MAX_ROUNDS];
    kb31_extension_t uni_one[FRI_ASYNC_MAX_ROUNDS];
    kb31_t fri_commitments[FRI_ASYNC_MAX_ROUNDS][8];
    kb31_t raw_roots[FRI_ASYNC_MAX_ROUNDS][8];
};

struct FriTailRoundBufs {
    kb31_t* leaves_ptrs[FRI_TAIL_MAX_ROUNDS];
    kb31_t* digests_ptrs[FRI_TAIL_MAX_ROUNDS];
    kb31_extension_t inv_last_coords[FRI_TAIL_MAX_ROUNDS];
    kb31_t meta_hashes[FRI_TAIL_MAX_ROUNDS][8];
};

struct FriTailOutput {
    kb31_extension_t uni_zero[FRI_TAIL_MAX_ROUNDS];
    kb31_extension_t uni_one[FRI_TAIL_MAX_ROUNDS];
    kb31_t fri_commitments[FRI_TAIL_MAX_ROUNDS][8];
    kb31_t raw_roots[FRI_TAIL_MAX_ROUNDS][8];
    kb31_extension_t final_poly;
    sp1_duplex::PackedDuplexState challenger;
};

static_assert(sizeof(FriTailRoundBufs) == 768, "FriTailRoundBufs size mismatch");
static_assert(sizeof(sp1_duplex::PackedDuplexState) == 136, "PackedDuplexState size mismatch");
static_assert(sizeof(FriTailOutput) == 1304, "FriTailOutput size mismatch");
static_assert(sizeof(FriAsyncHeader) == 160, "FriAsyncHeader size mismatch");
static_assert(sizeof(FriAsyncState) == 2896, "FriAsyncState size mismatch");
static_assert(offsetof(FriAsyncState, cur_beta) == 160, "cur_beta offset mismatch");
static_assert(offsetof(FriAsyncState, cur_half_beta) == 176, "cur_half_beta offset mismatch");
static_assert(offsetof(FriAsyncState, final_poly) == 192, "final_poly offset mismatch");
} // namespace

// Single-block step kernel for one large BaseFold FRI round:
// reduces `block_sums[0..num_blocks]` -> `zero_val`, compresses raw Merkle root with `meta_hash`,
// observes `[zero_val, one_val, comp_root]` into `state->challenger`, samples `beta`, updates
// `state->claim`, and writes `state->cur_beta` & `state->cur_half_beta` for the next fold kernels.
// Must be launched with gridDim.x == 1, blockDim.x == 128.
__global__ __launch_bounds__(128, 1) void basefoldFriStepDuplex(
    const kb31_extension_t* __restrict__ block_sums,
    uint32_t num_blocks,
    const kb31_t* __restrict__ raw_root_dev,
    kb31_extension_t inv_last_coord,
    FriMetaHash meta_hash,
    uint32_t round_idx,
    FriAsyncHeader init_header,
    FriAsyncState* __restrict__ state) {
    using EF = kb31_extension_t;
    __shared__ __align__(16) EF s_red[4];
    __shared__ __align__(16) EF s_zero_val;
    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ kb31_t s_obs[16];
    __shared__ __align__(16) EF s_beta;

    const uint32_t tid = threadIdx.x;
    EF acc = EF::zero();
    for (uint32_t i = tid; i < num_blocks; i += 128u) {
        acc += EF::load(block_sums, static_cast<int>(i));
    }
    acc = warpReduceSumExtBf(acc);
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    if (lane == 0u) {
        s_red[warp] = acc;
    }
    __syncthreads();

    if (tid == 0u) {
        EF total = s_red[0];
        total += s_red[1];
        total += s_red[2];
        total += s_red[3];
        s_zero_val = total;
    }
    __syncthreads();

    if (tid < 32u) {
        const kb31_t raw_lane = (tid < 8u) ? raw_root_dev[tid] : kb31_t::zero();
        if (tid < 8u) {
            state->raw_roots[round_idx][tid] = raw_lane;
        }

        kb31_t comp_lane =
            (tid < 8u) ? raw_lane : ((tid < 16u) ? meta_hash.h[tid - 8u] : kb31_t::zero());
        comp_lane = sp1_duplex::poseidon2_permute_fullwarp32(comp_lane, tid);
        if (tid < 8u) {
            s_obs[8u + tid] = comp_lane;
            state->fri_commitments[round_idx][tid] = comp_lane;
        }

        const bool is_first = (round_idx == 0u);
        kb31_t sponge_lane = kb31_t::zero();
        if (tid < 16u) {
            sponge_lane = is_first ? init_header.challenger.sponge_state[tid]
                                   : state->challenger.sponge_state[tid];
        }
        if (tid < 8u) {
            s_ch.input_buffer[tid] = is_first ? init_header.challenger.input_buffer[tid]
                                              : state->challenger.input_buffer[tid];
            s_ch.output_buffer[tid] = is_first ? init_header.challenger.output_buffer[tid]
                                               : state->challenger.output_buffer[tid];
        }

        EF z_reg, o_reg;
        if (tid == 0u) {
            s_ch.in_len = is_first ? init_header.challenger.in_len : state->challenger.in_len;
            s_ch.out_len = is_first ? init_header.challenger.out_len : state->challenger.out_len;
            const EF cur_claim = is_first ? init_header.claim : state->claim;
            z_reg = s_zero_val;
            o_reg = (cur_claim - z_reg) * inv_last_coord + z_reg;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s_obs[k] = z_reg.value[k];
                s_obs[4 + k] = o_reg.value[k];
            }
            state->uni_zero[round_idx] = z_reg;
            state->uni_one[round_idx] = o_reg;
        }
        __syncwarp();

        sp1_duplex::duplex_observe_16_and_sample_ext_fullwarp32(
            sponge_lane, s_ch, s_obs, s_beta, tid);

        if (tid < 16u) {
            state->challenger.sponge_state[tid] = sponge_lane;
        }
        if (tid < 8u) {
            state->challenger.input_buffer[tid] = s_ch.input_buffer[tid];
            state->challenger.output_buffer[tid] = s_ch.output_buffer[tid];
        }
        if (tid == 0u) {
            state->challenger.in_len = s_ch.in_len;
            state->challenger.out_len = s_ch.out_len;
            state->claim = z_reg + s_beta * o_reg;
            state->cur_beta = s_beta;
            state->cur_half_beta = halve_ext(s_beta);
        }
    }
}

extern "C" void* basefold_fri_step_duplex_kernel() {
    return (void*)basefoldFriStepDuplex;
}

// Single-block fused BaseFold FRI tail prover for remaining rounds once
// in_half_h <= 2048 (log_h <= 11 < MIN_TRUNCATED_HEIGHT) and eq_len <= 1024 (rem_rounds <= 11).
// Runs all remaining rounds (leaf hashing, full Merkle compression, meta-hash root compression,
// univariate message computation, duplex challenger observe+sample, MLE/eq folding, leaf folding,
// and final_poly) in ONE kernel launch with zero intermediate host syncs.
// Must be launched with gridDim.x == 1, blockDim.x == 512.
__global__ __launch_bounds__(512, 1) void basefoldFusedFriTailDuplex(
    FriTailRoundBufs bufs,
    const kb31_extension_t* __restrict__ init_mle,
    const kb31_extension_t* __restrict__ init_eq,
    uint32_t init_eq_len,
    uint32_t init_log_h,
    uint32_t num_rounds,
    kb31_extension_t init_claim,
    sp1_duplex::PackedDuplexState init_ch,
    FriTailOutput* __restrict__ out) {
    using EF = kb31_extension_t;

    // 36 KiB ping-pong SMEM for folded mle/eq across tail rounds (init_eq_len <= 1024 =>
    // after round 0, out_eq_len <= 512 and out_mle_len <= 1024).
    __shared__ __align__(16) EF s_mle_a[1024];
    __shared__ __align__(16) EF s_mle_b[512];
    __shared__ __align__(16) EF s_eq_a[512];
    __shared__ __align__(16) EF s_eq_b[256];
    __shared__ __align__(16) EF s_red[16];
    __shared__ kb31_t s_top[2][128];
    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ kb31_t s_obs[16];
    __shared__ EF s_zero_val;
    __shared__ EF s_claim;
    __shared__ EF s_beta;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    auto reduce_block_ext = [&](EF acc, EF& out_val) {
        acc = warpReduceSumExtBf(acc);
        if (lane == 0u) {
            s_red[warp] = acc;
        }
        __syncthreads();
        if (warp == 0u) {
            EF v = (lane < 16u) ? s_red[lane] : EF::zero();
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                EF other;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    other.value[k].val = __shfl_down_sync(0xffffffffu, v.value[k].val, offset);
                }
                v += other;
            }
            if (lane == 0u) {
                out_val = v;
            }
        }
    };

    kb31_t sponge_lane = kb31_t::zero();
    if (tid < 16u) {
        sponge_lane = init_ch.sponge_state[tid];
    }
    if (tid < 8u) {
        s_ch.input_buffer[tid] = init_ch.input_buffer[tid];
        s_ch.output_buffer[tid] = init_ch.output_buffer[tid];
    }
    if (tid == 0u) {
        s_ch.in_len = init_ch.in_len;
        s_ch.out_len = init_ch.out_len;
        s_claim = init_claim;
    }

    // Round 0 zero_val = sum_{j < init_eq_len} init_mle[2*j] * init_eq[j].
    {
        EF init_acc = EF::zero();
        for (uint32_t j = tid; j < init_eq_len; j += 512u) {
            init_acc += EF::load(init_mle, static_cast<int>(j << 1)) *
                        EF::load(init_eq, static_cast<int>(j));
        }
        reduce_block_ext(init_acc, s_zero_val);
    }

    uint32_t cur_eq_len = init_eq_len;
    uint32_t cur_log_h = init_log_h;

    for (uint32_t r = 0u; r < num_rounds; ++r) {
        const uint32_t h_r = 1u << cur_log_h;
        const kb31_t* leaves_r = bufs.leaves_ptrs[r];
        kb31_t* digests_r = bufs.digests_ptrs[r];

        // 1. Leaf hashing: width == 8 == RATE => 1 permutation per leaf.
        for (uint32_t idx = tid; idx < h_r; idx += 512u) {
            kb31_t state[16];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k] = leaves_r[static_cast<size_t>(k) * h_r + idx];
            }
#pragma unroll
            for (int k = 8; k < 16; k++) {
                state[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state);
            uint4* dst4 = reinterpret_cast<uint4*>(
                digests_r + static_cast<size_t>(idx + (h_r - 1u)) * 8u);
            dst4[0] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
            dst4[1] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
        }
        __syncthreads();

        // 2. Compress levels cur_log_h - 1 down to 1.
        // Levels <= 4 (<= 16 nodes) run across up to 16 parallel warps via fullwarp32 (~1.87 us/lvl).
        for (int lvl = static_cast<int>(cur_log_h) - 1; lvl >= 1; --lvl) {
            const uint32_t layer_len = 1u << lvl;
            if (lvl >= 5) {
                for (uint32_t i = tid; i < layer_len; i += 512u) {
                    const uint32_t node_idx = i + (layer_len - 1u);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        digests_r + static_cast<size_t>((node_idx << 1) + 1u) * 8u);
                    const uint4 a0 = src[0];
                    const uint4 a1 = src[1];
                    const uint4 b0 = src[2];
                    const uint4 b1 = src[3];
                    kb31_t state_c[16];
                    state_c[0].val = a0.x;  state_c[1].val = a0.y;  state_c[2].val = a0.z;  state_c[3].val = a0.w;
                    state_c[4].val = a1.x;  state_c[5].val = a1.y;  state_c[6].val = a1.z;  state_c[7].val = a1.w;
                    state_c[8].val = b0.x;  state_c[9].val = b0.y;  state_c[10].val = b0.z; state_c[11].val = b0.w;
                    state_c[12].val = b1.x; state_c[13].val = b1.y; state_c[14].val = b1.z; state_c[15].val = b1.w;
                    poseidon2::KoalaBearHasher::permute_inline_digest(state_c);
                    uint4* dst = reinterpret_cast<uint4*>(
                        digests_r + static_cast<size_t>(node_idx) * 8u);
                    dst[0] = make_uint4(state_c[0].val, state_c[1].val, state_c[2].val, state_c[3].val);
                    dst[1] = make_uint4(state_c[4].val, state_c[5].val, state_c[6].val, state_c[7].val);
                }
                __syncthreads();
            } else {
                if (warp < layer_len) {
                    const uint32_t node_idx = warp + (layer_len - 1u);
                    const bool from_smem = (lvl < 4) && (lvl + 1 < static_cast<int>(cur_log_h));
                    kb31_t v = kb31_t::zero();
                    if (lane < 16u) {
                        v = from_smem ? s_top[(lvl + 1) & 1][warp * 16u + lane]
                                      : digests_r[static_cast<size_t>((node_idx << 1) + 1u) * 8u + lane];
                    }
                    v = sp1_duplex::poseidon2_permute_fullwarp32(v, lane);
                    if (lane < 8u) {
                        digests_r[static_cast<size_t>(node_idx) * 8u + lane] = v;
                        s_top[lvl & 1][warp * 8u + lane] = v;
                    }
                }
                __syncthreads();
            }
        }

        // 3. Level-0 root + meta-hash root compression + univariate msg + duplex observe & sample.
        if (tid < 32u) {
            kb31_t raw_lane = kb31_t::zero();
            if (cur_log_h >= 1u) {
                if (tid < 16u) {
                    raw_lane = (cur_log_h >= 2u)
                                   ? s_top[1][tid]
                                   : ((tid < 8u) ? digests_r[8u + tid] : digests_r[16u + (tid - 8u)]);
                }
                raw_lane = sp1_duplex::poseidon2_permute_fullwarp32(raw_lane, tid);
                if (tid < 8u) {
                    digests_r[tid] = raw_lane;
                }
            } else if (tid < 8u) {
                raw_lane = digests_r[tid];
            }
            if (tid < 8u) {
                out->raw_roots[r][tid] = raw_lane;
            }

            kb31_t comp_lane =
                (tid < 8u) ? raw_lane : ((tid < 16u) ? bufs.meta_hashes[r][tid - 8u] : kb31_t::zero());
            comp_lane = sp1_duplex::poseidon2_permute_fullwarp32(comp_lane, tid);
            if (tid < 8u) {
                s_obs[8u + tid] = comp_lane;
                out->fri_commitments[r][tid] = comp_lane;
            }

            EF z_reg, o_reg;
            if (tid == 0u) {
                z_reg = s_zero_val;
                o_reg = (s_claim - z_reg) * bufs.inv_last_coords[r] + z_reg;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    s_obs[k] = z_reg.value[k];
                    s_obs[4 + k] = o_reg.value[k];
                }
                out->uni_zero[r] = z_reg;
                out->uni_one[r] = o_reg;
            }
            __syncwarp();

            sp1_duplex::duplex_observe_16_and_sample_ext_fullwarp32(
                sponge_lane, s_ch, s_obs, s_beta, tid);
            if (tid == 0u) {
                s_claim = z_reg + s_beta * o_reg;
            }
        }
        __syncthreads();

        // 4. Fold mle/eq (computing next zero_val) + fold leaves, or emit final_poly.
        const EF beta = s_beta;
        const EF half_beta = halve_ext(beta);
        if (r + 1u < num_rounds) {
            const EF* mle_src =
                (r == 0u) ? init_mle : (((r & 1u) == 1u) ? s_mle_a : s_mle_b);
            const EF* eq_src =
                (r == 0u) ? init_eq : (((r & 1u) == 1u) ? s_eq_a : s_eq_b);
            EF* mle_dst = ((r & 1u) == 0u) ? s_mle_a : s_mle_b;
            EF* eq_dst = ((r & 1u) == 0u) ? s_eq_a : s_eq_b;
            const uint32_t out_eq_len = cur_eq_len >> 1;

            EF acc = EF::zero();
            for (uint32_t k = tid; k < out_eq_len; k += 512u) {
                const uint32_t base4 = k << 2;
                const EF m0 = mle_src[base4 + 0u];
                const EF m1 = mle_src[base4 + 1u];
                const EF m2 = mle_src[base4 + 2u];
                const EF m3 = mle_src[base4 + 3u];
                const EF fe = m0 + beta * m1;
                const EF fo = m2 + beta * m3;
                mle_dst[(k << 1) + 0u] = fe;
                mle_dst[(k << 1) + 1u] = fo;
                const EF ef = eq_src[k << 1] + eq_src[(k << 1) + 1u];
                eq_dst[k] = ef;
                acc += fe * ef;
            }
            reduce_block_ext(acc, s_zero_val);

            kb31_t* leaves_out = bufs.leaves_ptrs[r + 1u];
            const uint32_t out_h = h_r >> 1;
            for (uint32_t j = tid; j < out_h; j += 512u) {
                const uint32_t e24_even = __brev(j << 1) >> 9;
                kb31_t t0, t1, t2_ev, t2_od;
                t0.val = __ldg(&KB31_INV_TWIDDLES.t0[e24_even & 0xFFu]);
                t1.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu]);
                const uint32_t b2 = e24_even >> 16;
                t2_ev.val = __ldg(&KB31_INV_TWIDDLES.t2[b2]);
                t2_od.val = __ldg(&KB31_INV_TWIDDLES.t2[b2 | 64u]);
                const kb31_t p01 = t0 * t1;
                const kb31_t inv_x0 = p01 * t2_ev;
                const kb31_t inv_x1 = p01 * t2_od;

                EF even0, odd0, even1, odd1;
#pragma unroll
                for (uint32_t k = 0; k < EF::D; ++k) {
                    uint2 ev =
                        reinterpret_cast<const uint2*>(leaves_r + static_cast<size_t>(k) * h_r)[j];
                    uint2 od = reinterpret_cast<const uint2*>(
                        leaves_r + static_cast<size_t>(k + EF::D) * h_r)[j];
                    even0.value[k].val = ev.x;
                    even1.value[k].val = ev.y;
                    odd0.value[k].val = od.x;
                    odd1.value[k].val = od.y;
                }

                const EF folded0 = halve_ext(even0 + odd0) + ((even0 - odd0) * inv_x0) * half_beta;
                const EF folded1 = halve_ext(even1 + odd1) + ((even1 - odd1) * inv_x1) * half_beta;

#pragma unroll
                for (uint32_t k = 0; k < EF::D; ++k) {
                    leaves_out[static_cast<size_t>(k) * out_h + j] = folded0.value[k];
                    leaves_out[static_cast<size_t>(k + EF::D) * out_h + j] = folded1.value[k];
                }
            }

            cur_eq_len = out_eq_len;
            cur_log_h -= 1u;
            __syncthreads();
        } else {
            if (tid == 0u) {
                EF even, odd;
#pragma unroll
                for (uint32_t k = 0; k < EF::D; ++k) {
                    even.value[k] = leaves_r[static_cast<size_t>(k) * h_r];
                    odd.value[k] = leaves_r[static_cast<size_t>(k + EF::D) * h_r];
                }
                out->final_poly = halve_ext(even + odd) + (even - odd) * half_beta;
                out->challenger.in_len = s_ch.in_len;
                out->challenger.out_len = s_ch.out_len;
            }
            if (tid < 16u) {
                out->challenger.sponge_state[tid] = sponge_lane;
            }
            if (tid < 8u) {
                out->challenger.input_buffer[tid] = s_ch.input_buffer[tid];
                out->challenger.output_buffer[tid] = s_ch.output_buffer[tid];
            }
        }
    }
}

extern "C" void* basefold_fused_fri_tail_duplex_kernel() {
    return (void*)basefoldFusedFriTailDuplex;
}

// Same fused FRI tail prover as `basefoldFusedFriTailDuplex`, reading `init_claim` and
// `init_ch` directly from `FriAsyncState* state` on device and writing outputs at
// `round_offset + r`, enabling zero-sync chaining of all large FRI rounds + tail.
// Must be launched with gridDim.x == 1, blockDim.x == 512.
__global__ __launch_bounds__(512, 1) void basefoldFusedFriTailDuplexFromState(
    FriTailRoundBufs bufs,
    const kb31_extension_t* __restrict__ init_mle,
    const kb31_extension_t* __restrict__ init_eq,
    uint32_t init_eq_len,
    uint32_t init_log_h,
    uint32_t num_rounds,
    uint32_t round_offset,
    FriAsyncState* __restrict__ state) {
    using EF = kb31_extension_t;

    __shared__ __align__(16) EF s_mle_a[1024];
    __shared__ __align__(16) EF s_mle_b[512];
    __shared__ __align__(16) EF s_eq_a[512];
    __shared__ __align__(16) EF s_eq_b[256];
    __shared__ __align__(16) EF s_red[16];
    __shared__ kb31_t s_top[2][128];
    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ kb31_t s_obs[16];
    __shared__ EF s_zero_val;
    __shared__ EF s_claim;
    __shared__ EF s_beta;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    auto reduce_block_ext = [&](EF acc, EF& out_val) {
        acc = warpReduceSumExtBf(acc);
        if (lane == 0u) {
            s_red[warp] = acc;
        }
        __syncthreads();
        if (warp == 0u) {
            EF v = (lane < 16u) ? s_red[lane] : EF::zero();
#pragma unroll
            for (int offset = 8; offset > 0; offset >>= 1) {
                EF other;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    other.value[k].val = __shfl_down_sync(0xffffffffu, v.value[k].val, offset);
                }
                v += other;
            }
            if (lane == 0u) {
                out_val = v;
            }
        }
    };

    kb31_t sponge_lane = kb31_t::zero();
    if (tid < 16u) {
        sponge_lane = state->challenger.sponge_state[tid];
    }
    if (tid < 8u) {
        s_ch.input_buffer[tid] = state->challenger.input_buffer[tid];
        s_ch.output_buffer[tid] = state->challenger.output_buffer[tid];
    }
    if (tid == 0u) {
        s_ch.in_len = state->challenger.in_len;
        s_ch.out_len = state->challenger.out_len;
        s_claim = state->claim;
    }

    {
        EF init_acc = EF::zero();
        for (uint32_t j = tid; j < init_eq_len; j += 512u) {
            init_acc += EF::load(init_mle, static_cast<int>(j << 1)) *
                        EF::load(init_eq, static_cast<int>(j));
        }
        reduce_block_ext(init_acc, s_zero_val);
    }

    uint32_t cur_eq_len = init_eq_len;
    uint32_t cur_log_h = init_log_h;

    for (uint32_t r = 0u; r < num_rounds; ++r) {
        const uint32_t out_r = round_offset + r;
        const uint32_t h_r = 1u << cur_log_h;
        const kb31_t* leaves_r = bufs.leaves_ptrs[r];
        kb31_t* digests_r = bufs.digests_ptrs[r];

        for (uint32_t idx = tid; idx < h_r; idx += 512u) {
            kb31_t state_p[16];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state_p[k] = leaves_r[static_cast<size_t>(k) * h_r + idx];
            }
#pragma unroll
            for (int k = 8; k < 16; k++) {
                state_p[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state_p);
            uint4* dst4 = reinterpret_cast<uint4*>(
                digests_r + static_cast<size_t>(idx + (h_r - 1u)) * 8u);
            dst4[0] = make_uint4(state_p[0].val, state_p[1].val, state_p[2].val, state_p[3].val);
            dst4[1] = make_uint4(state_p[4].val, state_p[5].val, state_p[6].val, state_p[7].val);
        }
        __syncthreads();

        for (int lvl = static_cast<int>(cur_log_h) - 1; lvl >= 1; --lvl) {
            const uint32_t layer_len = 1u << lvl;
            if (lvl >= 5) {
                for (uint32_t i = tid; i < layer_len; i += 512u) {
                    const uint32_t node_idx = i + (layer_len - 1u);
                    const uint4* src = reinterpret_cast<const uint4*>(
                        digests_r + static_cast<size_t>((node_idx << 1) + 1u) * 8u);
                    const uint4 a0 = src[0];
                    const uint4 a1 = src[1];
                    const uint4 b0 = src[2];
                    const uint4 b1 = src[3];
                    kb31_t state_c[16];
                    state_c[0].val = a0.x;  state_c[1].val = a0.y;  state_c[2].val = a0.z;  state_c[3].val = a0.w;
                    state_c[4].val = a1.x;  state_c[5].val = a1.y;  state_c[6].val = a1.z;  state_c[7].val = a1.w;
                    state_c[8].val = b0.x;  state_c[9].val = b0.y;  state_c[10].val = b0.z; state_c[11].val = b0.w;
                    state_c[12].val = b1.x; state_c[13].val = b1.y; state_c[14].val = b1.z; state_c[15].val = b1.w;
                    poseidon2::KoalaBearHasher::permute_inline_digest(state_c);
                    uint4* dst = reinterpret_cast<uint4*>(
                        digests_r + static_cast<size_t>(node_idx) * 8u);
                    dst[0] = make_uint4(state_c[0].val, state_c[1].val, state_c[2].val, state_c[3].val);
                    dst[1] = make_uint4(state_c[4].val, state_c[5].val, state_c[6].val, state_c[7].val);
                }
                __syncthreads();
            } else {
                if (warp < layer_len) {
                    const uint32_t node_idx = warp + (layer_len - 1u);
                    const bool from_smem = (lvl < 4) && (lvl + 1 < static_cast<int>(cur_log_h));
                    kb31_t v = kb31_t::zero();
                    if (lane < 16u) {
                        v = from_smem ? s_top[(lvl + 1) & 1][warp * 16u + lane]
                                      : digests_r[static_cast<size_t>((node_idx << 1) + 1u) * 8u + lane];
                    }
                    v = sp1_duplex::poseidon2_permute_fullwarp32(v, lane);
                    if (lane < 8u) {
                        digests_r[static_cast<size_t>(node_idx) * 8u + lane] = v;
                        s_top[lvl & 1][warp * 8u + lane] = v;
                    }
                }
                __syncthreads();
            }
        }

        if (tid < 32u) {
            kb31_t raw_lane = kb31_t::zero();
            if (cur_log_h >= 1u) {
                if (tid < 16u) {
                    raw_lane = (cur_log_h >= 2u)
                                   ? s_top[1][tid]
                                   : ((tid < 8u) ? digests_r[8u + tid] : digests_r[16u + (tid - 8u)]);
                }
                raw_lane = sp1_duplex::poseidon2_permute_fullwarp32(raw_lane, tid);
                if (tid < 8u) {
                    digests_r[tid] = raw_lane;
                }
            } else if (tid < 8u) {
                raw_lane = digests_r[tid];
            }
            if (tid < 8u) {
                state->raw_roots[out_r][tid] = raw_lane;
            }

            kb31_t comp_lane =
                (tid < 8u) ? raw_lane : ((tid < 16u) ? bufs.meta_hashes[r][tid - 8u] : kb31_t::zero());
            comp_lane = sp1_duplex::poseidon2_permute_fullwarp32(comp_lane, tid);
            if (tid < 8u) {
                s_obs[8u + tid] = comp_lane;
                state->fri_commitments[out_r][tid] = comp_lane;
            }

            EF z_reg, o_reg;
            if (tid == 0u) {
                z_reg = s_zero_val;
                o_reg = (s_claim - z_reg) * bufs.inv_last_coords[r] + z_reg;
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    s_obs[k] = z_reg.value[k];
                    s_obs[4 + k] = o_reg.value[k];
                }
                state->uni_zero[out_r] = z_reg;
                state->uni_one[out_r] = o_reg;
            }
            __syncwarp();

            sp1_duplex::duplex_observe_16_and_sample_ext_fullwarp32(
                sponge_lane, s_ch, s_obs, s_beta, tid);
            if (tid == 0u) {
                s_claim = z_reg + s_beta * o_reg;
            }
        }
        __syncthreads();

        const EF beta = s_beta;
        const EF half_beta = halve_ext(beta);
        if (r + 1u < num_rounds) {
            const EF* mle_src =
                (r == 0u) ? init_mle : (((r & 1u) == 1u) ? s_mle_a : s_mle_b);
            const EF* eq_src =
                (r == 0u) ? init_eq : (((r & 1u) == 1u) ? s_eq_a : s_eq_b);
            EF* mle_dst = ((r & 1u) == 0u) ? s_mle_a : s_mle_b;
            EF* eq_dst = ((r & 1u) == 0u) ? s_eq_a : s_eq_b;
            const uint32_t out_eq_len = cur_eq_len >> 1;

            EF acc = EF::zero();
            for (uint32_t k = tid; k < out_eq_len; k += 512u) {
                const uint32_t base4 = k << 2;
                const EF m0 = mle_src[base4 + 0u];
                const EF m1 = mle_src[base4 + 1u];
                const EF m2 = mle_src[base4 + 2u];
                const EF m3 = mle_src[base4 + 3u];
                const EF fe = m0 + beta * m1;
                const EF fo = m2 + beta * m3;
                mle_dst[(k << 1) + 0u] = fe;
                mle_dst[(k << 1) + 1u] = fo;
                const EF ef = eq_src[k << 1] + eq_src[(k << 1) + 1u];
                eq_dst[k] = ef;
                acc += fe * ef;
            }
            reduce_block_ext(acc, s_zero_val);

            kb31_t* leaves_out = bufs.leaves_ptrs[r + 1u];
            const uint32_t out_h = h_r >> 1;
            for (uint32_t j = tid; j < out_h; j += 512u) {
                const uint32_t e24_even = __brev(j << 1) >> 9;
                kb31_t t0, t1, t2_ev, t2_od;
                t0.val = __ldg(&KB31_INV_TWIDDLES.t0[e24_even & 0xFFu]);
                t1.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu]);
                const uint32_t b2 = e24_even >> 16;
                t2_ev.val = __ldg(&KB31_INV_TWIDDLES.t2[b2]);
                t2_od.val = __ldg(&KB31_INV_TWIDDLES.t2[b2 | 64u]);
                const kb31_t p01 = t0 * t1;
                const kb31_t inv_x0 = p01 * t2_ev;
                const kb31_t inv_x1 = p01 * t2_od;

                EF even0, odd0, even1, odd1;
#pragma unroll
                for (uint32_t k = 0; k < EF::D; ++k) {
                    uint2 ev =
                        reinterpret_cast<const uint2*>(leaves_r + static_cast<size_t>(k) * h_r)[j];
                    uint2 od = reinterpret_cast<const uint2*>(
                        leaves_r + static_cast<size_t>(k + EF::D) * h_r)[j];
                    even0.value[k].val = ev.x;
                    even1.value[k].val = ev.y;
                    odd0.value[k].val = od.x;
                    odd1.value[k].val = od.y;
                }

                const EF folded0 = halve_ext(even0 + odd0) + ((even0 - odd0) * inv_x0) * half_beta;
                const EF folded1 = halve_ext(even1 + odd1) + ((even1 - odd1) * inv_x1) * half_beta;

#pragma unroll
                for (uint32_t k = 0; k < EF::D; ++k) {
                    leaves_out[static_cast<size_t>(k) * out_h + j] = folded0.value[k];
                    leaves_out[static_cast<size_t>(k + EF::D) * out_h + j] = folded1.value[k];
                }
            }

            cur_eq_len = out_eq_len;
            cur_log_h -= 1u;
            __syncthreads();
        } else {
            if (tid == 0u) {
                EF even, odd;
#pragma unroll
                for (uint32_t k = 0; k < EF::D; ++k) {
                    even.value[k] = leaves_r[static_cast<size_t>(k) * h_r];
                    odd.value[k] = leaves_r[static_cast<size_t>(k + EF::D) * h_r];
                }
                state->final_poly = halve_ext(even + odd) + (even - odd) * half_beta;
                state->challenger.in_len = s_ch.in_len;
                state->challenger.out_len = s_ch.out_len;
            }
            if (tid < 16u) {
                state->challenger.sponge_state[tid] = sponge_lane;
            }
            if (tid < 8u) {
                state->challenger.input_buffer[tid] = s_ch.input_buffer[tid];
                state->challenger.output_buffer[tid] = s_ch.output_buffer[tid];
            }
        }
    }
}

extern "C" void* basefold_fused_fri_tail_duplex_from_state_kernel() {
    return (void*)basefoldFusedFriTailDuplexFromState;
}

namespace {
// Shared warp-independent bottom-5 Merkle reduction helper (CHUNKS in {2, 4}).
// `produce_and_hash_leaf(leafIdx, state)` computes leaf `leafIdx`, stores it to leaves_out,
// and hashes its 8 elements into `state[0..7]` in registers.
template <uint32_t CHUNKS, typename ProduceLeafFn>
__device__ __forceinline__ void friBottom5ReduceWarp(
    ProduceLeafFn produce_and_hash_leaf,
    kb31_t (*digests)[8],
    size_t out_log_h,
    uint4* s_mem) {
    using Hasher_t = poseidon2::KoalaBearHasher;
    constexpr uint32_t LEAVES_PER_WARP = CHUNKS * 64u;
    constexpr uint32_t OUT_PER_WARP = CHUNKS * 2u;
    constexpr uint32_t SLOTS = (CHUNKS == 2u) ? 2u : 3u;
    constexpr uint32_t MAX_CARRY = (CHUNKS == 2u) ? 1u : 2u;
    constexpr uint32_t REM_LEVELS = (CHUNKS == 2u) ? 3u : 2u;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const size_t global_warp = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_id;
    const size_t warpLeafBase = global_warp * LEAVES_PER_WARP;

    uint4* const s_warp = s_mem + static_cast<size_t>(warp_id) * (SLOTS * 64u);
    uint4* const s_leaf = s_warp + (SLOTS - 1u) * 64u;

    auto store_digest = [&](uint4* dst, const kb31_t state[16]) {
        dst[2u * lane + 0u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        dst[2u * lane + 1u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    };

    auto compress_smem_and_reg = [&](const uint4* s_left, kb31_t state[16]) {
        const uint32_t src_l = (lane & 15u) << 1;
        const uint32_t src_r = src_l | 1u;
        uint32_t tmp_l[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t v = state[k].val;
            tmp_l[k] = __shfl_sync(0xffffffffu, v, src_l);
            state[8 + k].val = __shfl_sync(0xffffffffu, v, src_r);
        }
        __syncwarp();
        if (lane < 16u) {
            const uint4 a0 = s_left[4u * lane + 0u];
            const uint4 a1 = s_left[4u * lane + 1u];
            const uint4 b0 = s_left[4u * lane + 2u];
            const uint4 b1 = s_left[4u * lane + 3u];
            state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
            state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
            state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
            state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
        } else {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k].val = tmp_l[k];
            }
        }
        Hasher_t::permute_inline_digest(state);
    };

    kb31_t state[16];
#pragma unroll 1
    for (uint32_t c = 0u; c < CHUNKS; c++) {
        const size_t eBase = warpLeafBase + static_cast<size_t>(c) * 64u;
#pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; sub++) {
            produce_and_hash_leaf(eBase + static_cast<size_t>(sub) * 32u + lane, state);
            if (sub == 0u) {
                store_digest(s_leaf, state);
            }
        }
        const uint32_t carries = static_cast<uint32_t>(__ffs(~c) - 1);
#pragma unroll 1
        for (uint32_t lvl = 0u; lvl <= carries; lvl++) {
            const uint4* s_left = (lvl == 0u) ? s_leaf : (s_warp + (lvl - 1u) * 64u);
            compress_smem_and_reg(s_left, state);
        }
        if (carries < MAX_CARRY) {
            store_digest(s_warp + carries * 64u, state);
        }
    }

#pragma unroll 1
    for (uint32_t r = 0u; r < REM_LEVELS; r++) {
        const uint32_t half_n = 16u >> r;
        const uint32_t src_l = (lane & (half_n - 1u)) << 1;
        const uint32_t src_r = src_l | 1u;
        uint32_t tmp_l[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t v = state[k].val;
            tmp_l[k] = __shfl_sync(0xffffffffu, v, src_l);
            state[8 + k].val = __shfl_sync(0xffffffffu, v, src_r);
        }
        if (lane < half_n) {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k].val = tmp_l[k];
            }
            Hasher_t::permute_inline_digest(state);
        }
    }
    if (lane < OUT_PER_WARP) {
        s_warp[2u * lane + 0u] =
            make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        s_warp[2u * lane + 1u] =
            make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    }
    __syncwarp();
    if (lane < OUT_PER_WARP * 2u) {
        const size_t storedHeight = out_log_h - 5;
        const size_t storedLeafBase = (static_cast<size_t>(1) << storedHeight) - 1;
        uint4* out_dst4 = reinterpret_cast<uint4*>(
            digests[storedLeafBase + global_warp * OUT_PER_WARP]);
        out_dst4[lane] = s_warp[lane];
    }
}

// 4-warp cooperative bottom-5 Merkle reduction (1024 leaves -> 32 stored digests per block).
// Runs leaf + levels 0, 1, 2 independently per warp (15 full-warp perms each = 60), then
// cooperates across warps for level 3 (2 full-warp perms) and level 4 (1 full-warp perm):
// 63 vs 68 warp-perms per 1024 leaves (-7.4% Poseidon2 compute, 100% lane utilization).
// Must be launched with blockDim.x == 128 and smem_bytes == 12288 (768 uint4s).
template <typename ProduceLeafFn>
__device__ __forceinline__ void friBottom5ReduceBlock4(
    ProduceLeafFn produce_and_hash_leaf,
    kb31_t (*digests)[8],
    size_t out_log_h,
    uint4* s_mem) {
    using Hasher_t = poseidon2::KoalaBearHasher;
    constexpr uint32_t CHUNKS = 4u;
    constexpr uint32_t SLOTS = 3u;
    constexpr uint32_t MAX_CARRY = 2u;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const size_t warpLeafBase =
        static_cast<size_t>(blockIdx.x) * 1024u + static_cast<size_t>(warp_id) * 256u;

    uint4* const s_warp = s_mem + static_cast<size_t>(warp_id) * (SLOTS * 64u);
    uint4* const s_leaf = s_warp + (SLOTS - 1u) * 64u;

    auto sw = [](uint32_t u) -> uint32_t { return u ^ ((u >> 3) & 7u); };

    auto store_digest = [&](uint4* dst, const kb31_t state[16]) {
        dst[sw(2u * lane + 0u)] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        dst[sw(2u * lane + 1u)] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    };

    auto compress_smem_and_reg = [&](const uint4* s_left, kb31_t state[16]) {
        const uint32_t src_l = (lane & 15u) << 1;
        const uint32_t src_r = src_l | 1u;
        uint32_t tmp_l[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t v = state[k].val;
            tmp_l[k] = __shfl_sync(0xffffffffu, v, src_l);
            state[8 + k].val = __shfl_sync(0xffffffffu, v, src_r);
        }
        __syncwarp();
        if (lane < 16u) {
            const uint4 a0 = s_left[sw(4u * lane + 0u)];
            const uint4 a1 = s_left[sw(4u * lane + 1u)];
            const uint4 b0 = s_left[sw(4u * lane + 2u)];
            const uint4 b1 = s_left[sw(4u * lane + 3u)];
            state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
            state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
            state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
            state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
        } else {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k].val = tmp_l[k];
            }
        }
        Hasher_t::permute_inline_digest(state);
    };

    kb31_t state[16];
#pragma unroll 1
    for (uint32_t c = 0u; c < CHUNKS; c++) {
        const size_t eBase = warpLeafBase + static_cast<size_t>(c) * 64u;
#pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; sub++) {
            produce_and_hash_leaf(eBase + static_cast<size_t>(sub) * 32u + lane, state);
            if (sub == 0u) {
                store_digest(s_leaf, state);
            }
        }
        const uint32_t carries = static_cast<uint32_t>(__ffs(~c) - 1);
#pragma unroll 1
        for (uint32_t lvl = 0u; lvl <= carries; lvl++) {
            const uint4* s_left = (lvl == 0u) ? s_leaf : (s_warp + (lvl - 1u) * 64u);
            compress_smem_and_reg(s_left, state);
        }
        if (carries < MAX_CARRY) {
            store_digest(s_warp + carries * 64u, state);
        }
    }

    // Store each warp's 32 level-2 digests into its own s_warp[0..63].
    store_digest(s_warp, state);
    __syncthreads();

    // Level 3: 128 -> 64 digests across warps 0..1 (100% full-warp).
    // Outputs go to s_l3 = s_mem[64..191], disjoint from all s_warp[0..63] reads.
    uint4* const s_l3 = s_mem + 64u;
    if (warp_id < 2u) {
        const uint32_t src_w = (warp_id << 1) | (lane >> 4);
        const uint32_t src_pair = lane & 15u;
        const uint4* src = s_mem + static_cast<size_t>(src_w) * (SLOTS * 64u);
        const uint4 a0 = src[sw(4u * src_pair + 0u)];
        const uint4 a1 = src[sw(4u * src_pair + 1u)];
        const uint4 b0 = src[sw(4u * src_pair + 2u)];
        const uint4 b1 = src[sw(4u * src_pair + 3u)];
        state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
        state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
        state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
        state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
        Hasher_t::permute_inline_digest(state);
        store_digest(s_l3 + static_cast<size_t>(warp_id) * 64u, state);
    }
    __syncthreads();

    // Level 4: 64 -> 32 digests in warp 0 (100% full-warp), then coalesced uint4 global store.
    if (warp_id == 0u) {
        const uint4 a0 = s_l3[sw(4u * lane + 0u)];
        const uint4 a1 = s_l3[sw(4u * lane + 1u)];
        const uint4 b0 = s_l3[sw(4u * lane + 2u)];
        const uint4 b1 = s_l3[sw(4u * lane + 3u)];
        state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
        state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
        state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
        state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
        Hasher_t::permute_inline_digest(state);
        store_digest(s_mem, state);
        __syncwarp();
        const size_t storedHeight = out_log_h - 5;
        const size_t storedLeafBase = (static_cast<size_t>(1) << storedHeight) - 1;
        uint4* out_dst4 = reinterpret_cast<uint4*>(
            digests[storedLeafBase + static_cast<size_t>(blockIdx.x) * 32u]);
        out_dst4[lane] = s_mem[sw(lane)];
        out_dst4[lane + 32u] = s_mem[sw(lane + 32u)];
    }
}

template <typename ProduceLeafFn>
__device__ __forceinline__ void friBottom5Reduce64(
    ProduceLeafFn produce_and_hash_leaf,
    kb31_t (*digests)[8],
    size_t out_log_h) {
    using Hasher_t = poseidon2::KoalaBearHasher;
    __shared__ uint4 s_dig4[128];

    const size_t storedHeight = out_log_h - 5;
    const size_t storedLeafBase = (static_cast<size_t>(1) << storedHeight) - 1;
    const uint32_t tid = threadIdx.x;
    const size_t leafIdx = static_cast<size_t>(blockIdx.x) * 64u + tid;

    kb31_t state[16];
    produce_and_hash_leaf(leafIdx, state);

    s_dig4[2u * tid + 0u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
    s_dig4[2u * tid + 1u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    __syncthreads();

    if (tid < 32u) {
#pragma unroll 1
        for (int lvl = 0; lvl < 5; lvl++) {
            const uint32_t half_n = 32u >> lvl;
            if (tid < half_n) {
                const uint4 a0 = s_dig4[4u * tid + 0u];
                const uint4 a1 = s_dig4[4u * tid + 1u];
                const uint4 b0 = s_dig4[4u * tid + 2u];
                const uint4 b1 = s_dig4[4u * tid + 3u];
                state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
                state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
                state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
                state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
                Hasher_t::permute_inline_digest(state);
            }
            __syncwarp();
            if (tid < half_n) {
                s_dig4[2u * tid + 0u] =
                    make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
                s_dig4[2u * tid + 1u] =
                    make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
            }
            __syncwarp();
        }
        if (tid < 4u) {
            uint4* out_dst4 = reinterpret_cast<uint4*>(
                digests[storedLeafBase + static_cast<size_t>(blockIdx.x) * 2u]);
            out_dst4[tid] = s_dig4[tid];
        }
    }
}

struct FriBatchQueryBufs {
    const kb31_t* leaves_ptrs[FRI_ASYNC_MAX_ROUNDS];
    const kb31_t (*digests_ptrs[FRI_ASYNC_MAX_ROUNDS])[8];
    uint32_t heights[FRI_ASYNC_MAX_ROUNDS];
    uint32_t stored_heights[FRI_ASYNC_MAX_ROUNDS];
    uint32_t openings_offsets[FRI_ASYNC_MAX_ROUNDS];
    uint32_t paths_offsets[FRI_ASYNC_MAX_ROUNDS];
};
static_assert(sizeof(FriBatchQueryBufs) == 896, "FriBatchQueryBufs size mismatch");
} // namespace

// Fused FRI round-0 transposeEvenOdd + leafHashAndCompressBottom5: reads codeword_batch once,
// writes current_leaves[8, out_half_h], and hashes + reduces bottom-5 levels in registers/SMEM.
__global__ __launch_bounds__(128, 8) void friTransposeAndHashBottom5_256(
    const kb31_t* __restrict__ codeword_in,
    kb31_t* __restrict__ leaves_out,
    kb31_t (*digests)[8],
    size_t out_log_h) {
    extern __shared__ uint4 s_mem[];
    const size_t out_half_h = static_cast<size_t>(1) << out_log_h;
    const size_t in_h = out_half_h << 1;

    friBottom5ReduceBlock4(
        [&](size_t leafIdx, kb31_t state[16]) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint2 pair = __ldg(
                    reinterpret_cast<const uint2*>(codeword_in + static_cast<size_t>(k) * in_h) +
                    leafIdx);
                leaves_out[static_cast<size_t>(k) * out_half_h + leafIdx].val = pair.x;
                leaves_out[static_cast<size_t>(k + 4) * out_half_h + leafIdx].val = pair.y;
                state[k].val = pair.x;
                state[k + 4].val = pair.y;
            }
#pragma unroll
            for (int k = 8; k < 16; k++) {
                state[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state);
        },
        digests,
        out_log_h,
        s_mem);
}

template <uint32_t CHUNKS, uint32_t MIN_BLOCKS>
__global__ __launch_bounds__(64, MIN_BLOCKS) void friTransposeAndHashBottom5(
    const kb31_t* __restrict__ codeword_in,
    kb31_t* __restrict__ leaves_out,
    kb31_t (*digests)[8],
    size_t out_log_h) {
    extern __shared__ uint4 s_mem[];
    const size_t out_half_h = static_cast<size_t>(1) << out_log_h;
    const size_t in_h = out_half_h << 1;

    friBottom5ReduceWarp<CHUNKS>(
        [&](size_t leafIdx, kb31_t state[16]) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint2 pair = __ldg(
                    reinterpret_cast<const uint2*>(codeword_in + static_cast<size_t>(k) * in_h) +
                    leafIdx);
                leaves_out[static_cast<size_t>(k) * out_half_h + leafIdx].val = pair.x;
                leaves_out[static_cast<size_t>(k + 4) * out_half_h + leafIdx].val = pair.y;
                state[k].val = pair.x;
                state[k + 4].val = pair.y;
            }
#pragma unroll
            for (int k = 8; k < 16; k++) {
                state[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state);
        },
        digests,
        out_log_h,
        s_mem);
}

__global__ __launch_bounds__(64, 16) void friTransposeAndHashBottom5_64(
    const kb31_t* __restrict__ codeword_in,
    kb31_t* __restrict__ leaves_out,
    kb31_t (*digests)[8],
    size_t out_log_h) {
    const size_t out_half_h = static_cast<size_t>(1) << out_log_h;
    const size_t in_h = out_half_h << 1;

    friBottom5Reduce64(
        [&](size_t leafIdx, kb31_t state[16]) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint2 pair = __ldg(
                    reinterpret_cast<const uint2*>(codeword_in + static_cast<size_t>(k) * in_h) +
                    leafIdx);
                leaves_out[static_cast<size_t>(k) * out_half_h + leafIdx].val = pair.x;
                leaves_out[static_cast<size_t>(k + 4) * out_half_h + leafIdx].val = pair.y;
                state[k].val = pair.x;
                state[k + 4].val = pair.y;
            }
#pragma unroll
            for (int k = 8; k < 16; k++) {
                state[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state);
        },
        digests,
        out_log_h);
}

extern "C" void* fri_transpose_and_hash_bottom5_256_kernel() {
    return (void*)friTransposeAndHashBottom5_256;
}
extern "C" void* fri_transpose_and_hash_bottom5_128_kernel() {
    return (void*)friTransposeAndHashBottom5<2u, 20u>;
}
extern "C" void* fri_transpose_and_hash_bottom5_64_kernel() {
    return (void*)friTransposeAndHashBottom5_64;
}

// Fused FRI foldLeavesToLeavesDevBeta + leafHashAndCompressBottom5: folds leaves_r[8, in_half_h]
// -> leaves_{r+1}[8, out_half_h], stores leaves_{r+1}, and hashes + reduces bottom-5 levels in
// registers/SMEM without reading leaves_{r+1} back from DRAM.
__global__ __launch_bounds__(128, 8) void friFoldAndHashBottom5DevBeta_256(
    const kb31_t* __restrict__ input,
    kb31_t* __restrict__ output,
    kb31_t (*digests)[8],
    const kb31_extension_t* __restrict__ half_beta_ptr,
    uint32_t log_in_half_height) {
    extern __shared__ uint4 s_mem[];
    const kb31_extension_t half_beta = kb31_extension_t::load(half_beta_ptr, 0);
    const size_t in_half_h = static_cast<size_t>(1) << log_in_half_height;
    const size_t out_log_h = static_cast<size_t>(log_in_half_height - 1u);
    const size_t out_half_h = in_half_h >> 1;

    friBottom5ReduceBlock4(
        [&](size_t leafIdx, kb31_t state[16]) {
            const uint32_t j = static_cast<uint32_t>(leafIdx);
            const uint32_t e24_even = __brev(j << 1) >> 9;
            kb31_t t0, t1, t2_ev, t2_od;
            t0.val = __ldg(&KB31_INV_TWIDDLES.t0[e24_even & 0xFFu]);
            t1.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu]);
            const uint32_t b2 = e24_even >> 16;
            t2_ev.val = __ldg(&KB31_INV_TWIDDLES.t2[b2]);
            t2_od.val = __ldg(&KB31_INV_TWIDDLES.t2[b2 | 64u]);
            const kb31_t p01 = t0 * t1;
            const kb31_t inv_x0 = p01 * t2_ev;
            const kb31_t inv_x1 = p01 * t2_od;

            kb31_extension_t even0, odd0, even1, odd1;
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint2 ev = __ldg(
                    reinterpret_cast<const uint2*>(input + static_cast<size_t>(k) * in_half_h) + j);
                const uint2 od = __ldg(
                    reinterpret_cast<const uint2*>(
                        input + static_cast<size_t>(k + 4u) * in_half_h) +
                    j);
                even0.value[k].val = ev.x;
                even1.value[k].val = ev.y;
                odd0.value[k].val = od.x;
                odd1.value[k].val = od.y;
            }
            const kb31_extension_t folded0 =
                halve_ext(even0 + odd0) + ((even0 - odd0) * inv_x0) * half_beta;
            const kb31_extension_t folded1 =
                halve_ext(even1 + odd1) + ((even1 - odd1) * inv_x1) * half_beta;
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                output[static_cast<size_t>(k) * out_half_h + j] = folded0.value[k];
                output[static_cast<size_t>(k + 4u) * out_half_h + j] = folded1.value[k];
                state[k] = folded0.value[k];
                state[k + 4u] = folded1.value[k];
            }
#pragma unroll
            for (int k = 8; k < 16; ++k) {
                state[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state);
        },
        digests,
        out_log_h,
        s_mem);
}

template <uint32_t CHUNKS, uint32_t MIN_BLOCKS>
__global__ __launch_bounds__(64, MIN_BLOCKS) void friFoldAndHashBottom5DevBeta(
    const kb31_t* __restrict__ input,
    kb31_t* __restrict__ output,
    kb31_t (*digests)[8],
    const kb31_extension_t* __restrict__ half_beta_ptr,
    uint32_t log_in_half_height) {
    extern __shared__ uint4 s_mem[];
    const kb31_extension_t half_beta = kb31_extension_t::load(half_beta_ptr, 0);
    const size_t in_half_h = static_cast<size_t>(1) << log_in_half_height;
    const size_t out_log_h = static_cast<size_t>(log_in_half_height - 1u);
    const size_t out_half_h = in_half_h >> 1;

    friBottom5ReduceWarp<CHUNKS>(
        [&](size_t leafIdx, kb31_t state[16]) {
            const uint32_t j = static_cast<uint32_t>(leafIdx);
            const uint32_t e24_even = __brev(j << 1) >> 9;
            kb31_t t0, t1, t2_ev, t2_od;
            t0.val = __ldg(&KB31_INV_TWIDDLES.t0[e24_even & 0xFFu]);
            t1.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu]);
            const uint32_t b2 = e24_even >> 16;
            t2_ev.val = __ldg(&KB31_INV_TWIDDLES.t2[b2]);
            t2_od.val = __ldg(&KB31_INV_TWIDDLES.t2[b2 | 64u]);
            const kb31_t p01 = t0 * t1;
            const kb31_t inv_x0 = p01 * t2_ev;
            const kb31_t inv_x1 = p01 * t2_od;

            kb31_extension_t even0, odd0, even1, odd1;
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint2 ev = __ldg(
                    reinterpret_cast<const uint2*>(input + static_cast<size_t>(k) * in_half_h) + j);
                const uint2 od = __ldg(
                    reinterpret_cast<const uint2*>(
                        input + static_cast<size_t>(k + 4u) * in_half_h) +
                    j);
                even0.value[k].val = ev.x;
                even1.value[k].val = ev.y;
                odd0.value[k].val = od.x;
                odd1.value[k].val = od.y;
            }
            const kb31_extension_t folded0 =
                halve_ext(even0 + odd0) + ((even0 - odd0) * inv_x0) * half_beta;
            const kb31_extension_t folded1 =
                halve_ext(even1 + odd1) + ((even1 - odd1) * inv_x1) * half_beta;
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                output[static_cast<size_t>(k) * out_half_h + j] = folded0.value[k];
                output[static_cast<size_t>(k + 4u) * out_half_h + j] = folded1.value[k];
                state[k] = folded0.value[k];
                state[k + 4u] = folded1.value[k];
            }
#pragma unroll
            for (int k = 8; k < 16; ++k) {
                state[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state);
        },
        digests,
        out_log_h,
        s_mem);
}

__global__ __launch_bounds__(64, 16) void friFoldAndHashBottom5DevBeta_64(
    const kb31_t* __restrict__ input,
    kb31_t* __restrict__ output,
    kb31_t (*digests)[8],
    const kb31_extension_t* __restrict__ half_beta_ptr,
    uint32_t log_in_half_height) {
    const kb31_extension_t half_beta = kb31_extension_t::load(half_beta_ptr, 0);
    const size_t in_half_h = static_cast<size_t>(1) << log_in_half_height;
    const size_t out_log_h = static_cast<size_t>(log_in_half_height - 1u);
    const size_t out_half_h = in_half_h >> 1;

    friBottom5Reduce64(
        [&](size_t leafIdx, kb31_t state[16]) {
            const uint32_t j = static_cast<uint32_t>(leafIdx);
            const uint32_t e24_even = __brev(j << 1) >> 9;
            kb31_t t0, t1, t2_ev, t2_od;
            t0.val = __ldg(&KB31_INV_TWIDDLES.t0[e24_even & 0xFFu]);
            t1.val = __ldg(&KB31_INV_TWIDDLES.t1[(e24_even >> 8) & 0xFFu]);
            const uint32_t b2 = e24_even >> 16;
            t2_ev.val = __ldg(&KB31_INV_TWIDDLES.t2[b2]);
            t2_od.val = __ldg(&KB31_INV_TWIDDLES.t2[b2 | 64u]);
            const kb31_t p01 = t0 * t1;
            const kb31_t inv_x0 = p01 * t2_ev;
            const kb31_t inv_x1 = p01 * t2_od;

            kb31_extension_t even0, odd0, even1, odd1;
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                const uint2 ev = __ldg(
                    reinterpret_cast<const uint2*>(input + static_cast<size_t>(k) * in_half_h) + j);
                const uint2 od = __ldg(
                    reinterpret_cast<const uint2*>(
                        input + static_cast<size_t>(k + 4u) * in_half_h) +
                    j);
                even0.value[k].val = ev.x;
                even1.value[k].val = ev.y;
                odd0.value[k].val = od.x;
                odd1.value[k].val = od.y;
            }
            const kb31_extension_t folded0 =
                halve_ext(even0 + odd0) + ((even0 - odd0) * inv_x0) * half_beta;
            const kb31_extension_t folded1 =
                halve_ext(even1 + odd1) + ((even1 - odd1) * inv_x1) * half_beta;
#pragma unroll
            for (uint32_t k = 0; k < 4u; ++k) {
                output[static_cast<size_t>(k) * out_half_h + j] = folded0.value[k];
                output[static_cast<size_t>(k + 4u) * out_half_h + j] = folded1.value[k];
                state[k] = folded0.value[k];
                state[k + 4u] = folded1.value[k];
            }
#pragma unroll
            for (int k = 8; k < 16; ++k) {
                state[k].set_to_zero();
            }
            poseidon2::KoalaBearHasher::permute_inline_digest(state);
        },
        digests,
        out_log_h);
}

extern "C" void* fri_fold_and_hash_bottom5_dev_beta_256_kernel() {
    return (void*)friFoldAndHashBottom5DevBeta_256;
}
extern "C" void* fri_fold_and_hash_bottom5_dev_beta_128_kernel() {
    return (void*)friFoldAndHashBottom5DevBeta<2u, 16u>;
}
extern "C" void* fri_fold_and_hash_bottom5_dev_beta_64_kernel() {
    return (void*)friFoldAndHashBottom5DevBeta_64;
}

// Fused compressTopLevelsKb16 (start_layer <= 9 down to 0) + basefoldFriStepDuplex:
// eliminates one grid=1 kernel launch boundary and raw_root DRAM round-trip per large FRI round,
// uses scalar Poseidon2 for k >= 5 and multi-warp fullwarp32 for k <= 4 (~2.7x lower top-level
// latency), and uses blockDim.x <= 256 (<=16K regs, co-schedules with Pass2).
// Must be launched with gridDim.x == 1, blockDim.x <= 256.
__global__ __launch_bounds__(256, 1) void basefoldFriCompressTopAndStepDuplex(
    kb31_t (*digests)[8],
    uint32_t start_layer,
    const kb31_extension_t* __restrict__ block_sums,
    uint32_t num_blocks,
    kb31_extension_t inv_last_coord,
    FriMetaHash meta_hash,
    uint32_t round_idx,
    FriAsyncHeader init_header,
    FriAsyncState* __restrict__ state) {
    using EF = kb31_extension_t;
    using Hasher_t = poseidon2::KoalaBearHasher;

    __shared__ uint4 s_buf[1024]; // up to 512 digests (16 KiB)
    __shared__ kb31_t s_top[2][128];
    __shared__ __align__(16) EF s_red[16];
    __shared__ __align__(16) EF s_zero_val;
    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ kb31_t s_obs[16];
    __shared__ __align__(16) EF s_beta;

    const uint32_t tid = threadIdx.x;
    const uint32_t bdim = blockDim.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t num_warps = bdim >> 5;

    // 1. Reduce block_sums -> s_zero_val.
    EF acc = EF::zero();
    for (uint32_t i = tid; i < num_blocks; i += bdim) {
        acc += EF::load(block_sums, static_cast<int>(i));
    }
    acc = warpReduceSumExtBf(acc);
    if (lane == 0u) {
        s_red[warp] = acc;
    }
    __syncthreads();
    if (warp == 0u) {
        EF v = (lane < num_warps) ? s_red[lane] : EF::zero();
#pragma unroll
        for (int offset = 8; offset > 0; offset >>= 1) {
            EF other;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                other.value[k].val = __shfl_down_sync(0xffffffffu, v.value[k].val, offset);
            }
            v += other;
        }
        if (lane == 0u) {
            s_zero_val = v;
        }
    }

    // 2. Compress levels start_layer down to 1:
    //    - k >= 5 (layerLen >= 32): scalar per-thread Poseidon2.
    //    - k <= 4 (layerLen <= 16): parallel fullwarp32 across warps with s_top ping-pong.
    const int k0 = static_cast<int>(start_layer);
    if (k0 >= 5) {
        const uint32_t layerLen = 1u << k0;
        for (uint32_t i = tid; i < layerLen; i += bdim) {
            const size_t nodeIdx = static_cast<size_t>(i) + (layerLen - 1u);
            const uint4* src = reinterpret_cast<const uint4*>(digests[(nodeIdx << 1) + 1]);
            const uint4 a0 = __ldg(src + 0);
            const uint4 a1 = __ldg(src + 1);
            const uint4 b0 = __ldg(src + 2);
            const uint4 b1 = __ldg(src + 3);
            kb31_t st[16];
            st[0].val = a0.x;  st[1].val = a0.y;  st[2].val = a0.z;  st[3].val = a0.w;
            st[4].val = a1.x;  st[5].val = a1.y;  st[6].val = a1.z;  st[7].val = a1.w;
            st[8].val = b0.x;  st[9].val = b0.y;  st[10].val = b0.z; st[11].val = b0.w;
            st[12].val = b1.x; st[13].val = b1.y; st[14].val = b1.z; st[15].val = b1.w;
            Hasher_t::permute_inline_digest(st);
            const uint4 o0 = make_uint4(st[0].val, st[1].val, st[2].val, st[3].val);
            const uint4 o1 = make_uint4(st[4].val, st[5].val, st[6].val, st[7].val);
            uint4* dst = reinterpret_cast<uint4*>(digests[nodeIdx]);
            dst[0] = o0;
            dst[1] = o1;
            s_buf[2u * i + 0u] = o0;
            s_buf[2u * i + 1u] = o1;
        }
        __syncthreads();

        for (int k = k0 - 1; k >= 5; k--) {
            const uint32_t layerLenK = 1u << k;
            uint4 o0, o1;
            if (tid < layerLenK) {
                const uint4 a0 = s_buf[4u * tid + 0u];
                const uint4 a1 = s_buf[4u * tid + 1u];
                const uint4 b0 = s_buf[4u * tid + 2u];
                const uint4 b1 = s_buf[4u * tid + 3u];
                kb31_t st[16];
                st[0].val = a0.x;  st[1].val = a0.y;  st[2].val = a0.z;  st[3].val = a0.w;
                st[4].val = a1.x;  st[5].val = a1.y;  st[6].val = a1.z;  st[7].val = a1.w;
                st[8].val = b0.x;  st[9].val = b0.y;  st[10].val = b0.z; st[11].val = b0.w;
                st[12].val = b1.x; st[13].val = b1.y; st[14].val = b1.z; st[15].val = b1.w;
                Hasher_t::permute_inline_digest(st);
                o0 = make_uint4(st[0].val, st[1].val, st[2].val, st[3].val);
                o1 = make_uint4(st[4].val, st[5].val, st[6].val, st[7].val);
                uint4* dst = reinterpret_cast<uint4*>(digests[tid + (layerLenK - 1u)]);
                dst[0] = o0;
                dst[1] = o1;
            }
            __syncthreads();
            if (tid < layerLenK) {
                s_buf[2u * tid + 0u] = o0;
                s_buf[2u * tid + 1u] = o1;
            }
            __syncthreads();
        }
    }

    const int k_top = (k0 < 4) ? k0 : 4;
    for (int k = k_top; k >= 1; k--) {
        const uint32_t layerLen = 1u << k;
        for (uint32_t i = warp; i < layerLen; i += num_warps) {
            const size_t nodeIdx = static_cast<size_t>(i) + (layerLen - 1u);
            kb31_t v = kb31_t::zero();
            if (lane < 16u) {
                if (k == k0) {
                    v = reinterpret_cast<const kb31_t*>(digests[(nodeIdx << 1) + 1])[lane];
                } else if (k == 4) {
                    v = reinterpret_cast<const kb31_t*>(s_buf)[i * 16u + lane];
                } else {
                    v = s_top[(k + 1) & 1][i * 16u + lane];
                }
            }
            v = sp1_duplex::poseidon2_permute_fullwarp32(v, lane);
            if (lane < 8u) {
                digests[nodeIdx][lane] = v;
                s_top[k & 1][i * 8u + lane] = v;
            }
        }
        __syncthreads();
    }

    // 3. Warp 0: k == 0 root (fullwarp32 with direct reg handoff) + meta-hash + duplex step.
    if (tid < 32u) {
        kb31_t raw_lane = kb31_t::zero();
        if (tid < 16u) {
            raw_lane = (k0 == 0) ? reinterpret_cast<const kb31_t*>(digests[1])[tid]
                                 : s_top[1][tid];
        }
        raw_lane = sp1_duplex::poseidon2_permute_fullwarp32(raw_lane, tid);
        if (tid < 8u) {
            digests[0][tid] = raw_lane;
            state->raw_roots[round_idx][tid] = raw_lane;
        }

        kb31_t comp_lane =
            (tid < 8u) ? raw_lane : ((tid < 16u) ? meta_hash.h[tid - 8u] : kb31_t::zero());
        comp_lane = sp1_duplex::poseidon2_permute_fullwarp32(comp_lane, tid);
        if (tid < 8u) {
            s_obs[8u + tid] = comp_lane;
            state->fri_commitments[round_idx][tid] = comp_lane;
        }

        const bool is_first = (round_idx == 0u);
        kb31_t sponge_lane = kb31_t::zero();
        if (tid < 16u) {
            sponge_lane = is_first ? init_header.challenger.sponge_state[tid]
                                   : state->challenger.sponge_state[tid];
        }
        if (tid < 8u) {
            s_ch.input_buffer[tid] = is_first ? init_header.challenger.input_buffer[tid]
                                              : state->challenger.input_buffer[tid];
            s_ch.output_buffer[tid] = is_first ? init_header.challenger.output_buffer[tid]
                                               : state->challenger.output_buffer[tid];
        }

        EF z_reg, o_reg;
        if (tid == 0u) {
            s_ch.in_len = is_first ? init_header.challenger.in_len : state->challenger.in_len;
            s_ch.out_len = is_first ? init_header.challenger.out_len : state->challenger.out_len;
            const EF cur_claim = is_first ? init_header.claim : state->claim;
            z_reg = s_zero_val;
            o_reg = (cur_claim - z_reg) * inv_last_coord + z_reg;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s_obs[k] = z_reg.value[k];
                s_obs[4 + k] = o_reg.value[k];
            }
            state->uni_zero[round_idx] = z_reg;
            state->uni_one[round_idx] = o_reg;
        }
        __syncwarp();

        sp1_duplex::duplex_observe_16_and_sample_ext_fullwarp32(
            sponge_lane, s_ch, s_obs, s_beta, tid);

        if (tid < 16u) {
            state->challenger.sponge_state[tid] = sponge_lane;
        }
        if (tid < 8u) {
            state->challenger.input_buffer[tid] = s_ch.input_buffer[tid];
            state->challenger.output_buffer[tid] = s_ch.output_buffer[tid];
        }
        if (tid == 0u) {
            state->challenger.in_len = s_ch.in_len;
            state->challenger.out_len = s_ch.out_len;
            state->claim = z_reg + s_beta * o_reg;
            state->cur_beta = s_beta;
            state->cur_half_beta = halve_ext(s_beta);
        }
    }
}

extern "C" void* basefold_fri_compress_top_and_step_duplex_kernel() {
    return (void*)basefoldFriCompressTopAndStepDuplex;
}

// Batched FRI query openings + bottom-5 recomputation + stored upper Merkle paths across all
// FRI commit layers in ONE launch.
// Grid: (ceil(num_queries / 4), num_layers), Block: 128 (4 warps/CTA, 1 warp per (query, layer)).
__global__ __launch_bounds__(128, 8) void basefoldBatchFriQueryOpeningsAndPaths(
    FriBatchQueryBufs bufs,
    const size_t* __restrict__ indices,
    uint32_t num_queries,
    kb31_t* __restrict__ all_openings,
    kb31_t (*all_paths)[8]) {
    const uint32_t q = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (q >= num_queries) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t layer = blockIdx.y;
    const uint32_t shift = layer + 1u;

    const kb31_t* leaves = bufs.leaves_ptrs[layer];
    const kb31_t (*digests)[8] = bufs.digests_ptrs[layer];
    const uint32_t h = bufs.heights[layer];
    const uint32_t stored_h = bufs.stored_heights[layer];
    const uint32_t bottom = h - stored_h;
    const size_t matrix_h = static_cast<size_t>(1) << h;
    const size_t leaf_idx = indices[q] >> shift;

    // 1. Gather 8 opening elements for (q, layer).
    if (lane < 8u) {
        all_openings[static_cast<size_t>(bufs.openings_offsets[layer]) + static_cast<size_t>(q) * 8u +
                     lane] = leaves[static_cast<size_t>(lane) * matrix_h + leaf_idx];
    }

    const size_t path_base =
        static_cast<size_t>(bufs.paths_offsets[layer]) + static_cast<size_t>(q) * h;

    // 2. Recompute bottom-5 path siblings in warp registers if truncated.
    if (bottom == 5u) {
        const size_t base = leaf_idx & ~static_cast<size_t>(31u);
        const uint32_t local = static_cast<uint32_t>(leaf_idx & 31u);
        const kb31_t* col = leaves + base + lane;
        kb31_t st[16];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            st[k].val = __ldg(reinterpret_cast<const uint32_t*>(col + static_cast<size_t>(k) * matrix_h));
        }
#pragma unroll
        for (int k = 8; k < 16; k++) {
            st[k].set_to_zero();
        }
        poseidon2::KoalaBearHasher::permute_inline_digest(st);

#pragma unroll 1
        for (uint32_t k = 0u; k < 5u; k++) {
            const uint32_t sib = (local >> k) ^ 1u;
            if (lane == sib) {
                uint4* dst = reinterpret_cast<uint4*>(all_paths[path_base + k]);
                dst[0] = make_uint4(st[0].val, st[1].val, st[2].val, st[3].val);
                dst[1] = make_uint4(st[4].val, st[5].val, st[6].val, st[7].val);
            }
            if (k == 4u) {
                break;
            }
            const uint32_t half_n = 16u >> k;
            const uint32_t src_l = (lane & (half_n - 1u)) << 1;
            const uint32_t src_r = src_l | 1u;
            uint32_t tmp_l[8];
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const uint32_t v = st[i].val;
                tmp_l[i] = __shfl_sync(0xffffffffu, v, src_l);
                st[8 + i].val = __shfl_sync(0xffffffffu, v, src_r);
            }
            if (lane < half_n) {
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    st[i].val = tmp_l[i];
                }
                poseidon2::KoalaBearHasher::permute_inline_digest(st);
            }
        }
    }

    // 3. Copy stored upper Merkle path siblings (coalesced 8 lanes per digest).
    if (stored_h > 0u) {
        size_t idx = (static_cast<size_t>(1) << stored_h) - 1u + (leaf_idx >> bottom);
        for (uint32_t k = 0u; k < stored_h; k++) {
            const size_t sibling_idx = ((idx - 1u) ^ 1u) + 1u;
            const size_t parent_idx = (idx - 1u) >> 1;
            if (lane < 8u) {
                all_paths[path_base + bottom + k][lane] = digests[sibling_idx][lane];
            }
            idx = parent_idx;
        }
    }
}

extern "C" void* basefold_batch_fri_query_openings_and_paths_kernel() {
    return (void*)basefoldBatchFriQueryOpeningsAndPaths;
}

// Directly evaluates the 256-leaf bit-reversed DFT subtrees for `num_queries` FRI queries from
// stacked polynomial coefficients `d_in[P, 1 << log_height]`, avoiding materializing the full
// 2^(log_height + log_blowup) codeword.
//
// For query q with subtree base = indices[q] & ~255, let k0 = bitrev_L(base), r = omega_N^k0.
// Then codeword[p, base + j] = sum_{m=0}^{255} (r^m * sum_{t=0}^{D/256-1} c[p, 256*t+m] * (r^256)^t)
//                                              * omega_256^{m * bitrev_8(j)}.
// Output layout: d_subtrees[(q * num_polys + p) * 256 + j].
// Launch with grid = (ceil(num_queries / 12), num_polys), block = 256.
__launch_bounds__(256, 2)
__global__ void evalDftQuerySubtrees256Kernel(
    const kb31_t* __restrict__ d_in,
    kb31_t* __restrict__ d_subtrees,
    const size_t* __restrict__ d_indices,
    size_t num_queries,
    size_t num_polys,
    uint32_t log_height,
    uint32_t log_blowup) {
    constexpr uint32_t Q_TILE = 12;
    const uint32_t m = threadIdx.x;
    const size_t q_base = static_cast<size_t>(blockIdx.x) * Q_TILE;
    const size_t p = static_cast<size_t>(blockIdx.y);
    if (q_base >= num_queries || p >= num_polys) return;

    const uint32_t q_cnt = static_cast<uint32_t>(
        (q_base + Q_TILE <= num_queries) ? Q_TILE : (num_queries - q_base));

    __shared__ uint32_t s_e24_r[Q_TILE];
    __shared__ kb31_t s_rS[Q_TILE];
    __shared__ kb31_t s_ntt[256];

    if (m < q_cnt) {
        const uint32_t base = static_cast<uint32_t>(d_indices[q_base + m]) & ~255u;
        // k0 * 2^(24 - L) == __brev(base) >> 8 for all 8 <= L <= 24.
        const uint32_t e24_r = __brev(base) >> 8;
        s_e24_r[m] = e24_r;
        s_rS[m] = lookup_fwd_twiddle_e24((e24_r << 8) & 0xFFFFFFu);
    }
    __syncthreads();

    kb31_t rS[Q_TILE];
    kb31_t acc[Q_TILE];
#pragma unroll
    for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
        rS[qi] = (qi < q_cnt) ? s_rS[qi] : kb31_t::zero();
        acc[qi] = kb31_t::zero();
    }

    const size_t domain_size = static_cast<size_t>(1) << log_height;
    const kb31_t* poly_in = d_in + p * domain_size;

    if (log_height >= 8) {
        const uint32_t T = 1u << (log_height - 8u);
        if (T >= 4) {
            for (int t = static_cast<int>(T) - 1; t >= 3; t -= 4) {
                const kb31_t v0 = poly_in[(static_cast<size_t>(t) << 8) + m];
                const kb31_t v1 = poly_in[(static_cast<size_t>(t - 1) << 8) + m];
                const kb31_t v2 = poly_in[(static_cast<size_t>(t - 2) << 8) + m];
                const kb31_t v3 = poly_in[(static_cast<size_t>(t - 3) << 8) + m];
#pragma unroll
                for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
                    kb31_t a = acc[qi];
                    const kb31_t step = rS[qi];
                    a *= step;
                    a += v0;
                    a *= step;
                    a += v1;
                    a *= step;
                    a += v2;
                    a *= step;
                    a += v3;
                    acc[qi] = a;
                }
            }
        } else {
            for (int t = static_cast<int>(T) - 1; t >= 0; --t) {
                const kb31_t v = poly_in[(static_cast<size_t>(t) << 8) + m];
#pragma unroll
                for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
                    acc[qi] *= rS[qi];
                    acc[qi] += v;
                }
            }
        }
    } else {
        const kb31_t v = (m < domain_size) ? poly_in[m] : kb31_t::zero();
#pragma unroll
        for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
            acc[qi] = v;
        }
    }

    const uint32_t lane = m & 31u;
    kb31_t tw16, tw8, tw4, tw2;
    tw16.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 15u) << 3]);
    tw8.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 7u) << 4]);
    tw4.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 3u) << 5]);
    tw2.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 1u) << 6]);

    for (uint32_t qi = 0; qi < q_cnt; ++qi) {
        const uint32_t e24_r = s_e24_r[qi];
        const kb31_t rm = lookup_fwd_twiddle_e24((e24_r * m) & 0xFFFFFFu);
        kb31_t init_v = acc[qi];
        init_v *= rm;
        s_ntt[m] = init_v;
        __syncthreads();

        // Stage 7: half = 128
        if (m < 128u) {
            kb31_t u = s_ntt[m];
            kb31_t v = s_ntt[m + 128u];
            kb31_t tw;
            tw.val = __ldg(&KB31_FWD_TWIDDLES.w256[m]);
            kb31_t diff = u - v;
            diff *= tw;
            s_ntt[m] = u + v;
            s_ntt[m + 128u] = diff;
        }
        __syncthreads();

        // Stage 6: half = 64
        if ((m & 64u) == 0u) {
            kb31_t u = s_ntt[m];
            kb31_t v = s_ntt[m + 64u];
            kb31_t tw;
            tw.val = __ldg(&KB31_FWD_TWIDDLES.w256[(m & 63u) << 1]);
            kb31_t diff = u - v;
            diff *= tw;
            s_ntt[m] = u + v;
            s_ntt[m + 64u] = diff;
        }
        __syncthreads();

        // Stage 5: half = 32
        if ((m & 32u) == 0u) {
            kb31_t u = s_ntt[m];
            kb31_t v = s_ntt[m + 32u];
            kb31_t tw;
            tw.val = __ldg(&KB31_FWD_TWIDDLES.w256[(m & 31u) << 2]);
            kb31_t diff = u - v;
            diff *= tw;
            s_ntt[m] = u + v;
            s_ntt[m + 32u] = diff;
        }
        __syncthreads();

        // Stages 4..0 in warp shuffles (zero __syncthreads).
        kb31_t val = s_ntt[m];
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 16);
            kb31_t diff = peer - val;
            diff *= tw16;
            val = (lane & 16u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 8);
            kb31_t diff = peer - val;
            diff *= tw8;
            val = (lane & 8u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 4);
            kb31_t diff = peer - val;
            diff *= tw4;
            val = (lane & 4u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 2);
            kb31_t diff = peer - val;
            diff *= tw2;
            val = (lane & 2u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 1);
            val = (lane & 1u) ? (peer - val) : (val + peer);
        }

        d_subtrees[((q_base + qi) * num_polys + p) * 256u + m] = val;
        __syncthreads();
    }
}

// Generic fallback for small trees with bottom_levels < 8 (e.g. unit tests with height < 8).
// Launch with grid = (num_queries, num_polys), block = 1 << bottom_levels.
__global__ void evalDftQuerySubtreesGenericKernel(
    const kb31_t* __restrict__ d_in,
    kb31_t* __restrict__ d_subtrees,
    const size_t* __restrict__ d_indices,
    size_t num_queries,
    size_t num_polys,
    uint32_t log_height,
    uint32_t log_blowup,
    uint32_t bottom_levels) {
    const size_t q = static_cast<size_t>(blockIdx.x);
    const size_t p = static_cast<size_t>(blockIdx.y);
    const uint32_t t = threadIdx.x;
    const uint32_t subtree_leaves = 1u << bottom_levels;
    if (q >= num_queries || p >= num_polys || t >= subtree_leaves) return;

    const uint32_t L = log_height + log_blowup;
    const size_t domain_size = static_cast<size_t>(1) << log_height;
    const size_t leaf_idx = d_indices[q];
    const uint32_t base =
        static_cast<uint32_t>((leaf_idx >> bottom_levels) << bottom_levels);
    const uint32_t row = base + t;
    const uint32_t e24 =
        (L == 0u) ? 0u : ((__brev(row) >> (32u - L)) << (24u - L));
    const kb31_t x = lookup_fwd_twiddle_e24(e24);

    const kb31_t* poly_in = d_in + p * domain_size;
    kb31_t acc = kb31_t::zero();
    for (int n = static_cast<int>(domain_size) - 1; n >= 0; --n) {
        acc *= x;
        acc += poly_in[n];
    }
    d_subtrees[(q * num_polys + p) * subtree_leaves + t] = acc;
}

// Warp-parallel direct evaluation of 32-leaf bit-reversed DFT subtrees (`bottom_levels == 5`)
// for `num_queries` FRI queries from stacked polynomial coefficients `d_in[P, 1 << log_height]`.
// Each warp handles one polynomial `p` and tiles `Q_TILE = 16` queries in registers using pure
// warp-shuffle 32-point DIF NTTs with zero shared memory and zero `__syncthreads()`.
// Output layout: d_subtrees[(q * num_polys + p) * 32 + j].
// Launch with grid = (ceil(num_queries / 16), ceil(num_polys / 8)), block = 256.
__launch_bounds__(256, 4)
__global__ void evalDftQuerySubtrees32Kernel(
    const kb31_t* __restrict__ d_in,
    kb31_t* __restrict__ d_subtrees,
    const size_t* __restrict__ d_indices,
    size_t num_queries,
    size_t num_polys,
    uint32_t log_height,
    uint32_t log_blowup) {
    (void)log_blowup;
    constexpr uint32_t Q_TILE = 16;
    constexpr uint32_t WARPS_PER_BLOCK = 8;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const size_t q_base = static_cast<size_t>(blockIdx.x) * Q_TILE;
    const size_t p = static_cast<size_t>(blockIdx.y) * WARPS_PER_BLOCK + warp;
    if (q_base >= num_queries || p >= num_polys) return;

    const uint32_t q_cnt = static_cast<uint32_t>(
        (q_base + Q_TILE <= num_queries) ? Q_TILE : (num_queries - q_base));

    uint32_t e24_r_lane = 0u;
    kb31_t rS_lane = kb31_t::zero();
    if (lane < q_cnt) {
        const uint32_t base = static_cast<uint32_t>(d_indices[q_base + lane]) & ~31u;
        // k0 * 2^(24 - L) == __brev(base) >> 8 for all 5 <= L <= 24.
        e24_r_lane = __brev(base) >> 8;
        rS_lane = lookup_fwd_twiddle_e24((e24_r_lane << 5) & 0xFFFFFFu);
    }

    uint32_t e24_r[Q_TILE];
    kb31_t rS[Q_TILE];
    kb31_t acc[Q_TILE];
#pragma unroll
    for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
        e24_r[qi] = __shfl_sync(0xffffffffu, e24_r_lane, qi);
        rS[qi].val = __shfl_sync(0xffffffffu, rS_lane.val, qi);
        acc[qi] = kb31_t::zero();
    }

    const size_t domain_size = static_cast<size_t>(1) << log_height;
    const kb31_t* poly_in = d_in + p * domain_size;

    if (log_height >= 5u) {
        const uint32_t T = 1u << (log_height - 5u);
        if (T >= 4u) {
            for (int t = static_cast<int>(T) - 1; t >= 3; t -= 4) {
                const kb31_t v0 = poly_in[(static_cast<size_t>(t) << 5) + lane];
                const kb31_t v1 = poly_in[(static_cast<size_t>(t - 1) << 5) + lane];
                const kb31_t v2 = poly_in[(static_cast<size_t>(t - 2) << 5) + lane];
                const kb31_t v3 = poly_in[(static_cast<size_t>(t - 3) << 5) + lane];
#pragma unroll
                for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
                    kb31_t a = acc[qi];
                    const kb31_t step = rS[qi];
                    a *= step;
                    a += v0;
                    a *= step;
                    a += v1;
                    a *= step;
                    a += v2;
                    a *= step;
                    a += v3;
                    acc[qi] = a;
                }
            }
        } else {
            for (int t = static_cast<int>(T) - 1; t >= 0; --t) {
                const kb31_t v = poly_in[(static_cast<size_t>(t) << 5) + lane];
#pragma unroll
                for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
                    acc[qi] *= rS[qi];
                    acc[qi] += v;
                }
            }
        }
    } else {
        const kb31_t v = (lane < domain_size) ? poly_in[lane] : kb31_t::zero();
#pragma unroll
        for (uint32_t qi = 0; qi < Q_TILE; ++qi) {
            acc[qi] = v;
        }
    }

    kb31_t tw16, tw8, tw4, tw2;
    tw16.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 15u) << 3]);
    tw8.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 7u) << 4]);
    tw4.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 3u) << 5]);
    tw2.val = __ldg(&KB31_FWD_TWIDDLES.w256[(lane & 1u) << 6]);

    for (uint32_t qi = 0; qi < q_cnt; ++qi) {
        const kb31_t rm = lookup_fwd_twiddle_e24((e24_r[qi] * lane) & 0xFFFFFFu);
        kb31_t val = acc[qi];
        val *= rm;

        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 16);
            kb31_t diff = peer - val;
            diff *= tw16;
            val = (lane & 16u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 8);
            kb31_t diff = peer - val;
            diff *= tw8;
            val = (lane & 8u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 4);
            kb31_t diff = peer - val;
            diff *= tw4;
            val = (lane & 4u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 2);
            kb31_t diff = peer - val;
            diff *= tw2;
            val = (lane & 2u) ? diff : (val + peer);
        }
        {
            kb31_t peer;
            peer.val = __shfl_xor_sync(0xffffffffu, val.val, 1);
            val = (lane & 1u) ? (peer - val) : (val + peer);
        }

        d_subtrees[((q_base + qi) * num_polys + p) * 32u + lane] = val;
    }
}

extern "C" void* eval_dft_query_subtrees_32_koala_bear_kernel() {
    return (void*)evalDftQuerySubtrees32Kernel;
}

extern "C" void* eval_dft_query_subtrees_256_koala_bear_kernel() {
    return (void*)evalDftQuerySubtrees256Kernel;
}

extern "C" void* eval_dft_query_subtrees_generic_koala_bear_kernel() {
    return (void*)evalDftQuerySubtreesGenericKernel;
}
