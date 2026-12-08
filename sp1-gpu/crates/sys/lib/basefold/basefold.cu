#include "basefold/basefold.cuh"

#include "fields/kb31_t.cuh"
#include "fields/kb31_extension_t.cuh"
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

namespace {
constexpr uint32_t FRI_TAIL_MAX_ROUNDS = 12u;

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
} // namespace

// Single-block fused BaseFold FRI tail prover for remaining rounds once
// in_half_h <= 2048 (log_h <= 11 < MIN_TRUNCATED_HEIGHT) and eq_len <= 1024 (rem_rounds <= 11).
// Runs all remaining rounds (leaf hashing, full Merkle compression, meta-hash root compression,
// univariate message computation, duplex challenger observe+sample, MLE/eq folding, leaf folding,
// and final_poly) in ONE kernel launch with zero intermediate host syncs.
// Must be launched with gridDim.x == 1, blockDim.x == 256.
__global__ __launch_bounds__(256, 1) void basefoldFusedFriTailDuplex(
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
    __shared__ __align__(16) EF s_red[8];
    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ kb31_t s_obs[16];
    __shared__ EF s_zero_val;
    __shared__ EF s_claim;
    __shared__ EF s_beta;

    const uint32_t tid = threadIdx.x;
    const kb31_t half = kb31_t::from_canonical_u32((kb31_t::MOD + 1u) / 2u);

    auto reduce_block_ext = [&](EF acc, EF& out_val) {
        acc = warpReduceSumExtBf(acc);
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5;
        if (lane == 0u) {
            s_red[warp] = acc;
        }
        __syncthreads();
        if (tid == 0u) {
            EF total = s_red[0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                total += s_red[w];
            }
            out_val = total;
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
        for (uint32_t j = tid; j < init_eq_len; j += 256u) {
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
        for (uint32_t idx = tid; idx < h_r; idx += 256u) {
            __align__(16) kb31_t state[16];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k] = leaves_r[static_cast<size_t>(k) * h_r + idx];
            }
#pragma unroll
            for (int k = 8; k < 16; k++) {
                state[k].set_to_zero();
            }
            sp1_duplex::poseidon2_permute_kb31_16_const(state);
            kb31_t* dst = digests_r + static_cast<size_t>(idx + (h_r - 1u)) * 8u;
#pragma unroll
            for (int k = 0; k < 8; k++) {
                dst[k] = state[k];
            }
        }
        __syncthreads();

        // 2. Compress levels cur_log_h - 1 down to 1.
        for (int lvl = static_cast<int>(cur_log_h) - 1; lvl >= 1; --lvl) {
            const uint32_t layer_len = 1u << lvl;
            for (uint32_t i = tid; i < layer_len; i += 256u) {
                const uint32_t node_idx = i + (layer_len - 1u);
                const uint32_t left_idx = (node_idx << 1) + 1u;
                const uint32_t right_idx = left_idx + 1u;
                sp1_duplex::poseidon2_compress_kb31_16_const(
                    digests_r + static_cast<size_t>(left_idx) * 8u,
                    digests_r + static_cast<size_t>(right_idx) * 8u,
                    digests_r + static_cast<size_t>(node_idx) * 8u);
            }
            __syncthreads();
        }

        // 3. Level-0 root + meta-hash root compression + univariate msg + duplex observe & sample.
        if (tid < 16u) {
            kb31_t raw_lane;
            if (cur_log_h >= 1u) {
                raw_lane = (tid < 8u) ? digests_r[8u + tid] : digests_r[16u + (tid - 8u)];
                raw_lane = sp1_duplex::poseidon2_permute_warp16(raw_lane, tid);
                if (tid < 8u) {
                    digests_r[tid] = raw_lane;
                }
            } else {
                raw_lane = (tid < 8u) ? digests_r[tid] : kb31_t::zero();
            }
            if (tid < 8u) {
                out->raw_roots[r][tid] = raw_lane;
            }

            kb31_t comp_lane = (tid < 8u) ? raw_lane : bufs.meta_hashes[r][tid - 8u];
            comp_lane = sp1_duplex::poseidon2_permute_warp16(comp_lane, tid);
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
            __syncwarp(0xffffu);

            sp1_duplex::duplex_observe_16_and_sample_ext_warp16(
                sponge_lane, s_ch, s_obs, s_beta, tid);
            if (tid == 0u) {
                s_claim = z_reg + s_beta * o_reg;
            }
        }
        __syncthreads();

        // 4. Fold mle/eq (computing next zero_val) + fold leaves, or emit final_poly.
        const EF beta = s_beta;
        const EF half_beta = beta * half;
        if (r + 1u < num_rounds) {
            const EF* mle_src =
                (r == 0u) ? init_mle : (((r & 1u) == 1u) ? s_mle_a : s_mle_b);
            const EF* eq_src =
                (r == 0u) ? init_eq : (((r & 1u) == 1u) ? s_eq_a : s_eq_b);
            EF* mle_dst = ((r & 1u) == 0u) ? s_mle_a : s_mle_b;
            EF* eq_dst = ((r & 1u) == 0u) ? s_eq_a : s_eq_b;
            const uint32_t out_eq_len = cur_eq_len >> 1;

            EF acc = EF::zero();
            for (uint32_t k = tid; k < out_eq_len; k += 256u) {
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
            for (uint32_t j = tid; j < out_h; j += 256u) {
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

                const EF folded0 = (even0 + odd0) * half + ((even0 - odd0) * inv_x0) * half_beta;
                const EF folded1 = (even1 + odd1) * half + ((even1 - odd1) * inv_x1) * half_beta;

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
                out->final_poly = (even + odd) * half + (even - odd) * half_beta;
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
