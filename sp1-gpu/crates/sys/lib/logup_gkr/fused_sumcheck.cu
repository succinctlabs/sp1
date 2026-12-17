// Single-block fused LogUp GKR tail sumcheck with on-device KoalaBear DuplexChallenger.
//
// Runs all remaining CircuitLayer rounds (once pair height <= 2048 and num_row_vars <= 12),
// the CircuitLayer -> InteractionsLayer transition, all InteractionsLayer rounds
// (num_int_vars <= 12), and the final fix_last_variable in ONE kernel launch with ZERO
// intermediate allocations, launches, or host synchronizations.

#include "logup_gkr/fused_sumcheck.cuh"
#include "logup_gkr/round.cuh"
#include "poseidon2/poseidon2.cuh"
#include "poseidon2/poseidon2_kb31_16.cuh"
#include "sum_and_reduce/reduce.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ uint64_t shfl_xor_u64(unsigned mask, uint64_t v, int delta) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(mask, lo, delta);
    hi = __shfl_xor_sync(mask, hi, delta);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint32_t
ext_linear_warp16(uint32_t sv, uint32_t lane, uint32_t add_rc) {
    using KB = poseidon2_kb31_16::KoalaBear;
    uint32_t sum = KB::kb_add32(sv, __shfl_xor_sync(0xffffu, sv, 4));
    sum = KB::kb_add32(sum, __shfl_xor_sync(0xffffu, sum, 8));
    const uint32_t x = KB::kb_add32(sv, sum);
    const int base = static_cast<int>(lane & ~3u);
    const uint32_t s0 = __shfl_sync(0xffffu, x, base + 0);
    const uint32_t s1 = __shfl_sync(0xffffu, x, base + 1);
    const uint32_t s2 = __shfl_sync(0xffffu, x, base + 2);
    const uint32_t s3 = __shfl_sync(0xffffu, x, base + 3);
    const uint32_t t01 = KB::kb_add32(s0, s1);
    const uint32_t t23 = KB::kb_add32(s2, s3);
    const uint32_t t0123 = KB::kb_add32(t01, t23);
    const uint32_t sub = lane & 3u;
    uint32_t yi;
    if (sub == 0u) {
        yi = KB::kb_add32(KB::kb_add32(t0123, s1), t01);
    } else if (sub == 1u) {
        yi = KB::kb_add32(KB::kb_add32(t0123, s1), KB::kb_add32(s2, s2));
    } else if (sub == 2u) {
        yi = KB::kb_add32(KB::kb_add32(t0123, s3), t23);
    } else {
        yi = KB::kb_add32(KB::kb_add32(t0123, s3), KB::kb_add32(s0, s0));
    }
    return KB::kb_add32(yi, add_rc);
}

// 16-lane warp-parallel KoalaBear16 Poseidon2 permutation (lanes 0..15 of warp 0).
__device__ __noinline__ kb31_t poseidon2_permute_warp16(kb31_t s, uint32_t lane) {
    using KB = poseidon2_kb31_16::KoalaBear;
    using namespace poseidon2_kb31_16::constants;

    s.val = ext_linear_warp16(s.val, lane, EXTERNAL_ROUND_CONSTANTS[lane].val);
    s = KB::sbox3(s);
#pragma unroll 1
    for (int r = 1; r < 4; r++) {
        s.val = ext_linear_warp16(s.val, lane, EXTERNAL_ROUND_CONSTANTS[r * 16 + lane].val);
        s = KB::sbox3(s);
    }
    s.val = ext_linear_warp16(s.val, lane, 0u);

    const uint32_t mul_sh = (lane == 0u) ? 0u : ((lane < 15u) ? (1u << (lane - 1u)) : (1u << 15));
#pragma unroll 1
    for (int r = 0; r < ROUNDS_P; r++) {
        if (lane == 0u) {
            s.val = KB::kb_add32(s.val, INTERNAL_ROUND_CONSTANTS[r].val);
            s = KB::sbox3(s);
        }
        const uint32_t pair_sum = s.val + __shfl_xor_sync(0xffffu, s.val, 1);
        uint64_t sum64 = static_cast<uint64_t>(pair_sum);
        sum64 += shfl_xor_u64(0xffffu, sum64, 2);
        sum64 += shfl_xor_u64(0xffffu, sum64, 4);
        sum64 += shfl_xor_u64(0xffffu, sum64, 8);
        if (lane == 0u) {
            const uint64_t s0 = sum64 + static_cast<uint64_t>(2u * kb31_t::MOD - (s.val << 1));
            s.val = KB::monty_reduce_32(s0);
        } else {
            const uint64_t si = KB::mad_wide_u32(s.val, mul_sh, sum64);
            s.val = KB::monty_reduce_unreduced(si);
        }
    }
    if (lane != 0u) {
        s.val = min(s.val, s.val - kb31_t::MOD);
    }

    s.val = KB::kb_add32(s.val, EXTERNAL_ROUND_CONSTANTS[4 * 16 + lane].val);
    s = KB::sbox3(s);
#pragma unroll 1
    for (int r = 5; r < 8; r++) {
        s.val = ext_linear_warp16(s.val, lane, EXTERNAL_ROUND_CONSTANTS[r * 16 + lane].val);
        s = KB::sbox3(s);
    }
    s.val = ext_linear_warp16(s.val, lane, 0u);
    return s;
}

// Observe 4 ext_t coefficients (16 felts in s_poly) and sample 1 ext_t challenge using lanes 0..15.
__device__ __forceinline__ void duplex_observe_poly4_and_sample_warp16(
    kb31_t& sponge_lane,
    PackedDuplexState& s_ch,
    const ext_t s_poly[4],
    ext_t& s_alpha,
    uint32_t lane) {
    // Lane `lane` reads felt `lane` of the 16-felt polynomial message.
    const kb31_t my_coeff = s_poly[lane >> 2].value[lane & 3u];
    uint32_t in_len = s_ch.in_len;
    uint32_t out_len = s_ch.out_len;

    // Absorb 16 felts in at most 3 chunks of up to 8 (matching DuplexChallenger::observe_slice).
    // Chunk 1: fill remaining `8 - in_len` slots of input_buffer, then permute.
    const uint32_t first_take = 8u - in_len;
    if (lane < first_take) {
        s_ch.input_buffer[in_len + lane] = my_coeff;
    }
    __syncwarp(0xffffu);
    if (lane < 8u) {
        sponge_lane = s_ch.input_buffer[lane];
    }
    sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);

    // Chunk 2: next 8 felts `first_take .. first_take + 8` go directly into sponge_lane[0..8]!
    const kb31_t c_mid = kb31_t(__shfl_sync(0xffffu, my_coeff.val, static_cast<int>(first_take + (lane & 7u))));
    if (lane < 8u) {
        sponge_lane = c_mid;
    }
    sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);
    if (lane < 8u) {
        s_ch.output_buffer[lane] = sponge_lane;
    }
    out_len = 8u;

    // Chunk 3: leftover `16 - (first_take + 8) = in_len` felts (0..7) go into input_buffer.
    const uint32_t rem = in_len;
    if (rem > 0u) {
        const int src_lane = static_cast<int>((first_take + 8u + (lane & 7u)) & 15u);
        const kb31_t c_tail = kb31_t(__shfl_sync(0xffffu, my_coeff.val, src_lane));
        if (lane < rem) {
            s_ch.input_buffer[lane] = c_tail;
        }
        out_len = 0u;
    }
    in_len = rem;
    __syncwarp(0xffffu);

    // Sample 4 felts: if in_len != 0 (or out_len == 0), permute once first; then pop 4 from output_buffer[7..4].
    if (in_len != 0u || out_len == 0u) {
        if (lane < in_len) {
            sponge_lane = s_ch.input_buffer[lane];
        }
        in_len = 0u;
        sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);
        if (lane < 8u) {
            s_ch.output_buffer[lane] = sponge_lane;
        }
        out_len = 8u;
        __syncwarp(0xffffu);
    }

    if (lane == 0u) {
        ext_t alpha;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            out_len -= 1u;
            alpha.value[i] = s_ch.output_buffer[out_len];
        }
        s_ch.in_len = in_len;
        s_ch.out_len = out_len;
        s_alpha = alpha;
    }
    __syncwarp(0xffffu);
}

__device__ __noinline__ void interpolate_gkr_device(
    const ext_t& z,
    const ext_t& y0,
    const ext_t& y1,
    const ext_t& yh,
    ext_t& c0,
    ext_t& c1,
    ext_t& c2,
    ext_t& c3) {
    const ext_t zero = ext_t::zero();
    const ext_t one = ext_t::one();
    const ext_t two_z = z + z;
    if (z != zero && z != one && two_z != one) {
        const ext_t a = one - z;
        const ext_t b = two_z - one;
        const ext_t inv = (z * a).reciprocal();
        const ext_t inv_a = z * inv;
        const ext_t inv_z = a * inv;
        const ext_t q0 = y0 * inv_a;
        const ext_t q1 = y1 * inv_z;
        const ext_t qh = yh + yh;
        const ext_t t = q0 + q1 - (qh + qh);
        const ext_t q2 = t + t;
        const ext_t q_lin = q1 - q0 - q2;
        c0 = a * q0;
        c1 = a * q_lin + b * q0;
        c2 = a * q2 + b * q_lin;
        c3 = b * q2;
    } else {
        // Degenerate z in {0, 1, 1/2}: degree <= 2.
        const ext_t t = y0 + y1 - (yh + yh);
        c0 = y0;
        c2 = t + t;
        c1 = y1 - y0 - c2;
        c3 = zero;
    }
}

__device__ __forceinline__ ext_t*
build_partial_lagrange_block(const ext_t* pt, uint32_t n_vars, ext_t* buf_a, ext_t* buf_b) {
    const uint32_t tid = threadIdx.x;
    if (tid == 0) {
        ext_t::store(buf_a, 0, ext_t::one());
    }
    __syncthreads();
    ext_t* cur = buf_a;
    ext_t* nxt = buf_b;
    for (uint32_t k = 0; k < n_vars; k++) {
        const uint32_t half = 1u << k;
        const ext_t z = pt[k];
        const ext_t one_minus_z = ext_t::one() - z;
        for (uint32_t i = tid; i < half; i += blockDim.x) {
            const ext_t v = ext_t::load(cur, i);
            ext_t::store(nxt, i << 1, v * one_minus_z);
            ext_t::store(nxt, (i << 1) | 1u, v * z);
        }
        __syncthreads();
        ext_t* tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    return cur;
}

__device__ __forceinline__ ext_t
eval_cubic_device(const ext_t& c0, const ext_t& c1, const ext_t& c2, const ext_t& c3, const ext_t& x) {
    return ((c3 * x + c2) * x + c1) * x + c0;
}

__device__ __forceinline__ void run_fused_tail_body(
    const ext_t* __restrict__ init_layer,
    const ext_t* __restrict__ init_eq_row,
    const ext_t* __restrict__ init_eq_int,
    uint32_t init_height,
    uint32_t init_num_row_vars,
    uint32_t init_num_int_vars,
    ext_t lambda,
    uint32_t has_pending_alpha,
    const FusedPointArg& s_point,
    const FusedDepthMeta& s_meta,
    ext_t* __restrict__ workspace,
    ext_t* __restrict__ out_polys,
    ext_t* __restrict__ out_alphas,
    ext_t* __restrict__ out_evals,
    ext_t* __restrict__ out_final_claim,
    PackedDuplexState* __restrict__ out_challenger,
    kb31_t& sponge_lane,
    ext_t& s_claim,
    ext_t& s_eq_adj,
    ext_t& s_pad_adj,
    ext_t& s_alpha,
    PackedDuplexState& s_ch,
    ext_t s_poly[4],
    ext_t s_reduce[3][8],
    ext_t* s_layer_a,
    ext_t* s_layer_b,
    ext_t* s_eq_row_a,
    ext_t* s_eq_row_b,
    ext_t* s_eq_int_a,
    ext_t* s_eq_int_b) {

    const uint32_t tid = threadIdx.x;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    constexpr size_t LAYER_STRIDE = static_cast<size_t>(LOGUP_FUSED_MAX_PAIRS) * 8u;
    constexpr size_t EQ_ROW_STRIDE = static_cast<size_t>(1u) << LOGUP_FUSED_MAX_ROW_VARS;
    constexpr size_t EQ_INT_STRIDE = static_cast<size_t>(1u) << LOGUP_FUSED_MAX_INT_VARS;
    constexpr uint32_t SMEM_LAYER_EXTS = 1024u;
    constexpr uint32_t SMEM_EQ_ROW_EXTS = 128u;
    constexpr uint32_t SMEM_EQ_INT_EXTS = 256u;

    ext_t* ws_layer_a = workspace;
    ext_t* ws_layer_b = ws_layer_a + LAYER_STRIDE;
    ext_t* ws_eq_row_a = ws_layer_b + LAYER_STRIDE;
    ext_t* ws_eq_row_b = ws_eq_row_a + EQ_ROW_STRIDE;
    ext_t* ws_eq_int_a = ws_eq_row_b + EQ_ROW_STRIDE;
    ext_t* ws_eq_int_b = ws_eq_int_a + EQ_INT_STRIDE;

    auto pick_nxt_layer = [&](const ext_t* cur, uint32_t needed_exts) -> ext_t* {
        if (needed_exts <= SMEM_LAYER_EXTS) {
            return (cur == s_layer_a) ? s_layer_b : s_layer_a;
        }
        return (cur == ws_layer_a) ? ws_layer_b : ws_layer_a;
    };
    auto pick_nxt_eq_row = [&](const ext_t* cur, uint32_t needed_exts) -> ext_t* {
        if (needed_exts <= SMEM_EQ_ROW_EXTS) {
            return (cur == s_eq_row_a) ? s_eq_row_b : s_eq_row_a;
        }
        return (cur == ws_eq_row_a) ? ws_eq_row_b : ws_eq_row_a;
    };
    auto pick_nxt_eq_int = [&](const ext_t* cur, uint32_t needed_exts) -> ext_t* {
        if (needed_exts <= SMEM_EQ_INT_EXTS) {
            return (cur == s_eq_int_a) ? s_eq_int_b : s_eq_int_a;
        }
        return (cur == ws_eq_int_a) ? ws_eq_int_b : ws_eq_int_a;
    };

    // Initialize eq_interaction and eq_row (in SMEM whenever they fit).
    const ext_t* cur_eq_int = init_eq_int;
    if (cur_eq_int == nullptr) {
        ext_t* ba = ((1u << init_num_int_vars) <= SMEM_EQ_INT_EXTS) ? s_eq_int_a : ws_eq_int_a;
        ext_t* bb = ((1u << init_num_int_vars) <= SMEM_EQ_INT_EXTS) ? s_eq_int_b : ws_eq_int_b;
        cur_eq_int = build_partial_lagrange_block(s_point.coords, init_num_int_vars, ba, bb);
    }

    const ext_t* cur_eq_row = init_eq_row;
    if (init_num_row_vars > 0 && cur_eq_row == nullptr) {
        ext_t* ba = ((1u << init_num_row_vars) <= SMEM_EQ_ROW_EXTS) ? s_eq_row_a : ws_eq_row_a;
        ext_t* bb = ((1u << init_num_row_vars) <= SMEM_EQ_ROW_EXTS) ? s_eq_row_b : ws_eq_row_b;
        cur_eq_row = build_partial_lagrange_block(
            s_point.coords + init_num_int_vars, init_num_row_vars, ba, bb);
    }

    const ext_t* cur_layer = init_layer;

    uint32_t cur_row_vars = init_num_row_vars;
    uint32_t cur_int_vars = init_num_int_vars;
    uint32_t cur_height = init_height;
    uint32_t cur_point_len = init_num_row_vars + init_num_int_vars;

    // Constant 1/8 in KoalaBear (8^{-1} mod (2^31 - 2^24 + 1) = 1864368129).
    const ext_t inv_eight = ext_t(kb31_t::from_canonical_u32(1864368129u));
    const ext_t four = ext_t(kb31_t::from_canonical_u32(4u));

    auto fold_step = [&](const ext_t& alpha) {
        const ext_t z_last = s_point.coords[cur_point_len - 1];
        const ext_t eq_factor = z_last * alpha + (ext_t::one() - z_last) * (ext_t::one() - alpha);

        if (cur_row_vars >= 2) {
            const uint32_t next_depth = cur_row_vars - 1;
            const uint32_t next_height = s_meta.heights[next_depth];
            const uint32_t* cur_col_idx = s_meta.col_idx[cur_row_vars];
            const uint32_t* cur_start = s_meta.start_idx[cur_row_vars];
            const uint32_t* nxt_start = s_meta.start_idx[next_depth];
            ext_t* nxt_layer = pick_nxt_layer(cur_layer, next_height * 8u);
            const uint32_t next_eq_len = 1u << next_depth;
            ext_t* nxt_eq_row = pick_nxt_eq_row(cur_eq_row, next_eq_len);

            for (uint32_t i = tid; i < cur_height; i += blockDim.x) {
                const uint32_t colIdx = cur_col_idx[i];
                const uint32_t startIdx = cur_start[colIdx];
                const uint32_t interactionHeight = cur_start[colIdx + 1] - startIdx;
                const uint32_t rowIdx = i - startIdx;

                const uint32_t zeroIdx = i << 1;
                const uint32_t oneIdx = zeroIdx + 1;
                const uint32_t restrictedIdx = (nxt_start[colIdx] << 1) + rowIdx;

                CircuitValues v0 = CircuitValues::load(cur_layer, zeroIdx, cur_height);
                CircuitValues v1 = CircuitValues::load(cur_layer, oneIdx, cur_height);
                CircuitValues vf = CircuitValues::fix_last_variable(v0, v1, alpha);
                vf.store(nxt_layer, restrictedIdx, next_height);

                if ((interactionHeight & 3u) && (rowIdx == interactionHeight - 1)) {
                    CircuitValues pad = CircuitValues::paddingValues();
                    pad.store(nxt_layer, restrictedIdx + 1, next_height);
                    pad.store(nxt_layer, restrictedIdx + 2, next_height);
                }
            }

            for (uint32_t i = tid; i < next_eq_len; i += blockDim.x) {
                const ext_t e0 = ext_t::load(cur_eq_row, i << 1);
                const ext_t e1 = ext_t::load(cur_eq_row, (i << 1) | 1u);
                ext_t::store(nxt_eq_row, i, alpha.interpolateLinear(e1, e0));
            }

            if (tid == 0) {
                s_pad_adj = s_pad_adj * eq_factor;
            }
            __syncthreads();

            cur_layer = nxt_layer;
            cur_eq_row = nxt_eq_row;
            cur_height = next_height;
            cur_row_vars = next_depth;
            cur_point_len -= 1;
        } else if (cur_row_vars == 1) {
            const uint32_t out_height = cur_height >> 1;
            ext_t* nxt_layer = pick_nxt_layer(cur_layer, out_height * 4u);
            for (uint32_t i = tid; i < out_height; i += blockDim.x) {
                const uint32_t zeroIdx = i << 2;
                const uint32_t oneIdx = zeroIdx + 1;
                CircuitValues v0 = CircuitValues::load(cur_layer, zeroIdx, cur_height);
                CircuitValues v1 = CircuitValues::load(cur_layer, oneIdx, cur_height);
                CircuitValues vf = CircuitValues::fix_last_variable(v0, v1, alpha);
                ext_t::store(nxt_layer, i, vf.numeratorZero);
                ext_t::store(nxt_layer, out_height + i, vf.numeratorOne);
                ext_t::store(nxt_layer, 2 * out_height + i, vf.denominatorZero);
                ext_t::store(nxt_layer, 3 * out_height + i, vf.denominatorOne);
            }

            if (tid == 0) {
                const ext_t new_pad = s_pad_adj * eq_factor;
                s_eq_adj = s_eq_adj * new_pad;
                s_pad_adj = ext_t::one();
            }
            __syncthreads();

            cur_layer = nxt_layer;
            cur_height = out_height;
            cur_row_vars = 0;
            cur_point_len -= 1;
        } else {
            const uint32_t out_height = (cur_height + 1) >> 1;
            ext_t* nxt_layer = pick_nxt_layer(cur_layer, out_height * 4u);
            for (uint32_t i = tid; i < out_height; i += blockDim.x) {
                fixLastVariableInteractionsLayerInner(
                    cur_layer, nxt_layer, alpha, cur_height, out_height, i);
            }

            ext_t* nxt_eq_int = nullptr;
            if (cur_int_vars > 1) {
                const uint32_t next_eq_len = 1u << (cur_int_vars - 1);
                nxt_eq_int = pick_nxt_eq_int(cur_eq_int, next_eq_len);
                for (uint32_t i = tid; i < next_eq_len; i += blockDim.x) {
                    const ext_t e0 = ext_t::load(cur_eq_int, i << 1);
                    const ext_t e1 = ext_t::load(cur_eq_int, (i << 1) | 1u);
                    ext_t::store(nxt_eq_int, i, alpha.interpolateLinear(e1, e0));
                }
            }

            if (tid == 0) {
                s_pad_adj = s_pad_adj * eq_factor;
            }
            __syncthreads();

            cur_layer = nxt_layer;
            if (cur_int_vars > 1) {
                cur_eq_int = nxt_eq_int;
            }
            cur_height = out_height;
            cur_int_vars -= 1;
            cur_point_len -= 1;
        }
    };

    if (has_pending_alpha) {
        fold_step(s_alpha);
    }

    const uint32_t total_rounds = cur_point_len;
    for (uint32_t r = 0; r < total_rounds; r++) {
        ext_t evalZero = ext_t::zero();
        ext_t evalHalf = ext_t::zero();
        ext_t eqSum = ext_t::zero();
        uint32_t work = 0u;

        if (cur_row_vars >= 2) {
            work = cur_height;
            const uint32_t* cur_col_idx = s_meta.col_idx[cur_row_vars];
            const uint32_t* cur_start = s_meta.start_idx[cur_row_vars];
            for (uint32_t i = tid; i < cur_height; i += blockDim.x) {
                const uint32_t colIdx = cur_col_idx[i];
                const uint32_t startIdx = cur_start[colIdx];
                SumAsPolyResult res = sumAsPolyCircuitLayerInner(
                    cur_layer, colIdx, startIdx, cur_eq_row, cur_eq_int, lambda, cur_height, i);
                evalZero += res.evalZero;
                evalHalf += res.evalHalf;
                eqSum += res.eqSum;
            }
        } else if (cur_row_vars == 1) {
            const uint32_t num_int = cur_height >> 1;
            work = num_int;
            const uint32_t* cur_col_idx = s_meta.col_idx[1];
            const ext_t eqRow0 = ext_t::load(cur_eq_row, 0);
            const ext_t eqRow1 = ext_t::load(cur_eq_row, 1);
            for (uint32_t j = tid; j < num_int; j += blockDim.x) {
                const uint32_t i = j << 1;
                const uint32_t colIdx = cur_col_idx[i];
                const ext_t eqInt = ext_t::load(cur_eq_int, colIdx);
                const ext_t eqVal0 = eqRow0 * eqInt;
                const ext_t eqVal1 = eqRow1 * eqInt;
                const ext_t eqValH = eqVal0 + eqVal1;
                eqSum += eqValH;

                const uint32_t zeroIdx = i << 1;
                const uint32_t oneIdx = zeroIdx + 1;
                CircuitValues v0 = CircuitValues::load(cur_layer, zeroIdx, cur_height);
                CircuitValues v1 = CircuitValues::load(cur_layer, oneIdx, cur_height);
                CircuitValues vh;
                vh.numeratorZero = v0.numeratorZero + v1.numeratorZero;
                vh.numeratorOne = v0.numeratorOne + v1.numeratorOne;
                vh.denominatorZero = v0.denominatorZero + v1.denominatorZero;
                vh.denominatorOne = v0.denominatorOne + v1.denominatorOne;
                evalZero += v0.sumAsPoly(lambda, eqVal0);
                evalHalf += vh.sumAsPoly(lambda, eqValH);
            }
        } else {
            const uint32_t half_h = (cur_height + 1) >> 1;
            work = half_h;
            for (uint32_t i = tid; i < half_h; i += blockDim.x) {
                SumAsPolyResult res = sumAsPolyInteractionLayerInner(
                    const_cast<ext_t*>(cur_layer), cur_eq_int, lambda, cur_height, i);
                evalZero += res.evalZero;
                evalHalf += res.evalHalf;
                eqSum += res.eqSum;
            }
        }

        ext_t blkZero, blkHalf, blkEq;
        if (work <= 32u) {
            if (tid < 32u) {
                blkZero = cg::reduce(tile, evalZero, cg::plus<ext_t>());
                blkHalf = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
                blkEq = cg::reduce(tile, eqSum, cg::plus<ext_t>());
            }
        } else {
            evalZero = cg::reduce(tile, evalZero, cg::plus<ext_t>());
            evalHalf = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
            eqSum = cg::reduce(tile, eqSum, cg::plus<ext_t>());
            if (tile.thread_rank() == 0) {
                const uint32_t w = tile.meta_group_rank();
                s_reduce[0][w] = evalZero;
                s_reduce[1][w] = evalHalf;
                s_reduce[2][w] = eqSum;
            }
            __syncthreads();
            if (tid == 0u) {
                blkZero = s_reduce[0][0];
                blkHalf = s_reduce[1][0];
                blkEq = s_reduce[2][0];
#pragma unroll
                for (int w = 1; w < 8; w++) {
                    blkZero += s_reduce[0][w];
                    blkHalf += s_reduce[1][w];
                    blkEq += s_reduce[2][w];
                }
            }
        }

        if (tid < 16u) {
            if (tid == 0u) {
                const ext_t z_last = s_point.coords[cur_point_len - 1];
                const ext_t eq_corr = s_pad_adj - blkEq;
                ext_t ez = (blkZero + eq_corr * (ext_t::one() - z_last)) * s_eq_adj;
                ext_t eh = (blkHalf + eq_corr * four) * inv_eight * s_eq_adj;
                ext_t e1 = s_claim - ez;

                ext_t c0, c1, c2, c3;
                interpolate_gkr_device(z_last, ez, e1, eh, c0, c1, c2, c3);

                out_polys[r * 4 + 0] = c0;
                out_polys[r * 4 + 1] = c1;
                out_polys[r * 4 + 2] = c2;
                out_polys[r * 4 + 3] = c3;
                s_poly[0] = c0;
                s_poly[1] = c1;
                s_poly[2] = c2;
                s_poly[3] = c3;
            }
            __syncwarp(0xffffu);

            duplex_observe_poly4_and_sample_warp16(sponge_lane, s_ch, s_poly, s_alpha, tid);

            if (tid == 0u) {
                const ext_t alpha = s_alpha;
                out_alphas[r] = alpha;
                s_claim = eval_cubic_device(s_poly[0], s_poly[1], s_poly[2], s_poly[3], alpha);
            }
        }
        __syncthreads();

        fold_step(s_alpha);
    }

    if (tid < 16u) {
        s_ch.sponge_state[tid] = sponge_lane;
        __syncwarp(0xffffu);
        if (tid == 0u) {
            out_evals[0] = ext_t::load(cur_layer, 0);
            out_evals[1] = ext_t::load(cur_layer, 1);
            out_evals[2] = ext_t::load(cur_layer, 2);
            out_evals[3] = ext_t::load(cur_layer, 3);
            *out_final_claim = s_claim;
            *out_challenger = s_ch;
        }
    }
}

__global__ void logupGkrFusedTailSumcheckDuplex(
    const ext_t* __restrict__ init_layer,
    const ext_t* __restrict__ init_eq_row,
    const ext_t* __restrict__ init_eq_int,
    uint32_t init_height,
    uint32_t init_num_row_vars,
    uint32_t init_num_int_vars,
    ext_t lambda,
    ext_t claim,
    ext_t eq_adjustment,
    ext_t padding_adjustment,
    uint32_t has_pending_alpha,
    ext_t pending_alpha,
    FusedPointArg point_arg,
    FusedDepthMeta meta,
    PackedDuplexState init_challenger,
    ext_t* __restrict__ workspace,
    FusedTailOutput* __restrict__ output) {

    const uint32_t tid = threadIdx.x;
    __shared__ ext_t s_layer_a[1024];
    __shared__ ext_t s_layer_b[1024];
    __shared__ ext_t s_eq_row_a[128];
    __shared__ ext_t s_eq_row_b[128];
    __shared__ ext_t s_eq_int_a[256];
    __shared__ ext_t s_eq_int_b[256];
    __shared__ FusedPointArg s_point;
    __shared__ FusedDepthMeta s_meta;
    __shared__ ext_t s_reduce[3][8];
    __shared__ ext_t s_poly[4];
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_eq_adj;
    __shared__ ext_t s_pad_adj;
    __shared__ PackedDuplexState s_ch;

    kb31_t sponge_lane = kb31_t::zero();
    if (tid < 16u) {
        sponge_lane = init_challenger.sponge_state[tid];
    }
    if (tid == 0u) {
        s_claim = claim;
        s_eq_adj = eq_adjustment;
        s_pad_adj = padding_adjustment;
        s_alpha = pending_alpha;
        s_ch = init_challenger;
        s_point = point_arg;
        s_meta = meta;
    }
    __syncthreads();

    run_fused_tail_body(
        init_layer,
        init_eq_row,
        init_eq_int,
        init_height,
        init_num_row_vars,
        init_num_int_vars,
        lambda,
        has_pending_alpha,
        s_point,
        s_meta,
        workspace,
        output->polys,
        output->alphas,
        output->evals,
        &output->final_claim,
        &output->challenger,
        sponge_lane,
        s_claim,
        s_eq_adj,
        s_pad_adj,
        s_alpha,
        s_ch,
        s_poly,
        s_reduce,
        s_layer_a,
        s_layer_b,
        s_eq_row_a,
        s_eq_row_b,
        s_eq_int_a,
        s_eq_int_b);
}

__global__ void logupGkrFusedTailFromState(
    const ext_t* __restrict__ init_layer,
    const ext_t* __restrict__ init_eq_row,
    const ext_t* __restrict__ init_eq_int,
    uint32_t init_height,
    uint32_t init_num_row_vars,
    uint32_t init_num_int_vars,
    ext_t lambda,
    FusedPointArg point_arg,
    FusedDepthMeta meta,
    uint32_t round_offset,
    ext_t* __restrict__ workspace,
    AsyncGkrState* __restrict__ state) {

    const uint32_t tid = threadIdx.x;
    __shared__ ext_t s_layer_a[1024];
    __shared__ ext_t s_layer_b[1024];
    __shared__ ext_t s_eq_row_a[128];
    __shared__ ext_t s_eq_row_b[128];
    __shared__ ext_t s_eq_int_a[256];
    __shared__ ext_t s_eq_int_b[256];
    __shared__ FusedPointArg s_point;
    __shared__ FusedDepthMeta s_meta;
    __shared__ ext_t s_reduce[3][8];
    __shared__ ext_t s_poly[4];
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_eq_adj;
    __shared__ ext_t s_pad_adj;
    __shared__ PackedDuplexState s_ch;

    kb31_t sponge_lane = kb31_t::zero();
    if (tid < 16u) {
        sponge_lane = state->challenger.sponge_state[tid];
    }
    if (tid == 0u) {
        s_claim = state->claim;
        s_eq_adj = state->eq_adjustment;
        s_pad_adj = state->padding_adjustment;
        s_alpha = state->cur_alpha;
        s_ch = state->challenger;
        s_point = point_arg;
        s_meta = meta;
    }
    __syncthreads();

    run_fused_tail_body(
        init_layer,
        init_eq_row,
        init_eq_int,
        init_height,
        init_num_row_vars,
        init_num_int_vars,
        lambda,
        1u,
        s_point,
        s_meta,
        workspace,
        state->polys + round_offset * 4u,
        state->alphas + round_offset,
        state->evals,
        &state->claim,
        &state->challenger,
        sponge_lane,
        s_claim,
        s_eq_adj,
        s_pad_adj,
        s_alpha,
        s_ch,
        s_poly,
        s_reduce,
        s_layer_a,
        s_layer_b,
        s_eq_row_a,
        s_eq_row_b,
        s_eq_int_a,
        s_eq_int_b);
}

// Single-warp (32 threads) device-side stepper for the 10-slot two-round lookahead grid.
// Replaces the first two D2H syncs + host interpolations + challenger observe/samples.
__global__ void logupGkrStepTwoRoundDuplex(
    AsyncGkrState* __restrict__ state,
    AsyncGkrHeader init_header,
    const ext_t* __restrict__ grid_partials,
    uint32_t grid_dim,
    ext_t z_y,
    ext_t z_x) {

    const uint32_t tid = threadIdx.x;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    __shared__ ext_t s_g[10];
    __shared__ ext_t s_poly[4];
    __shared__ ext_t s_alpha;
    __shared__ PackedDuplexState s_ch;
    __shared__ ext_t s_eq_adj;
    __shared__ ext_t s_pad_adj;
    __shared__ ext_t s_claim;

#pragma unroll
    for (uint32_t k = 0; k < 10; k++) {
        ext_t acc = ext_t::zero();
        const ext_t* row = grid_partials + static_cast<size_t>(k) * grid_dim;
        for (uint32_t i = tid; i < grid_dim; i += 32u) {
            acc += ext_t::load(row, i);
        }
        const ext_t sum = cg::reduce(tile, acc, cg::plus<ext_t>());
        if (tid == 0u) {
            s_g[k] = sum;
        }
    }

    if (tid < 16u) {
        kb31_t sponge_lane = init_header.challenger.sponge_state[tid];
        if (tid == 0u) {
            s_ch = init_header.challenger;
            s_eq_adj = init_header.eq_adjustment;
            s_pad_adj = init_header.padding_adjustment;
            s_claim = init_header.claim;
            state->eq_adjustment = init_header.eq_adjustment;
        }
        __syncwarp(0xffffu);

        const ext_t inv_eight = ext_t(kb31_t::from_canonical_u32(1864368129u));
        const ext_t four = ext_t(kb31_t::from_canonical_u32(4u));
        const ext_t one = ext_t::one();
        ext_t claim_2 = ext_t::zero();
        ext_t alpha_1 = ext_t::zero();

        if (tid == 0u) {
            const ext_t eq_adj = s_eq_adj;
            const ext_t pad_adj = s_pad_adj;
            const ext_t eq_corr = pad_adj - (s_g[8] + s_g[9]);
            const ext_t ez = (s_g[0] + s_g[3] + eq_corr * (one - z_y)) * eq_adj;
            const ext_t eh = (s_g[2] + s_g[4] + eq_corr * four) * inv_eight * eq_adj;
            const ext_t e1 = s_claim - ez;
            ext_t c0, c1, c2, c3;
            interpolate_gkr_device(z_y, ez, e1, eh, c0, c1, c2, c3);
            s_poly[0] = c0;
            s_poly[1] = c1;
            s_poly[2] = c2;
            s_poly[3] = c3;
            state->polys[0] = c0;
            state->polys[1] = c1;
            state->polys[2] = c2;
            state->polys[3] = c3;
        }
        __syncwarp(0xffffu);

        duplex_observe_poly4_and_sample_warp16(sponge_lane, s_ch, s_poly, s_alpha, tid);

        if (tid == 0u) {
            alpha_1 = s_alpha;
            state->alphas[0] = alpha_1;
            claim_2 = eval_cubic_device(s_poly[0], s_poly[1], s_poly[2], s_poly[3], alpha_1);

            ext_t c0, c1, c2, c3;
            interpolate_gkr_device(z_y, s_g[0], s_g[1], s_g[2] * inv_eight, c0, c1, c2, c3);
            const ext_t folded_ez = eval_cubic_device(c0, c1, c2, c3, alpha_1);

            interpolate_gkr_device(z_y, s_g[5], s_g[6], s_g[7] * inv_eight, c0, c1, c2, c3);
            const ext_t folded_eh = eval_cubic_device(c0, c1, c2, c3, alpha_1);

            const ext_t eq_adj = s_eq_adj;
            const ext_t pad_adj_1 =
                s_pad_adj * (z_y * alpha_1 + (one - z_y) * (one - alpha_1));
            const ext_t eq_sum = s_g[8] + alpha_1 * (s_g[9] - s_g[8]);
            const ext_t eq_corr2 = pad_adj_1 - eq_sum;
            const ext_t ez2 = (folded_ez + eq_corr2 * (one - z_x)) * eq_adj;
            const ext_t eh2 = (folded_eh + eq_corr2 * four) * inv_eight * eq_adj;
            const ext_t e1_2 = claim_2 - ez2;

            interpolate_gkr_device(z_x, ez2, e1_2, eh2, c0, c1, c2, c3);
            s_poly[0] = c0;
            s_poly[1] = c1;
            s_poly[2] = c2;
            s_poly[3] = c3;
            state->polys[4] = c0;
            state->polys[5] = c1;
            state->polys[6] = c2;
            state->polys[7] = c3;
            // Temporarily stash pad_adj_1 so we can finish updating padding_adjustment after alpha_2.
            state->padding_adjustment = pad_adj_1;
        }
        __syncwarp(0xffffu);

        duplex_observe_poly4_and_sample_warp16(sponge_lane, s_ch, s_poly, s_alpha, tid);

        s_ch.sponge_state[tid] = sponge_lane;
        __syncwarp(0xffffu);
        if (tid == 0u) {
            const ext_t alpha_2 = s_alpha;
            state->alphas[1] = alpha_2;
            state->prev_alpha = alpha_1;
            state->cur_alpha = alpha_2;
            state->claim = eval_cubic_device(s_poly[0], s_poly[1], s_poly[2], s_poly[3], alpha_2);
            state->padding_adjustment =
                state->padding_adjustment * (z_x * alpha_2 + (one - z_x) * (one - alpha_2));
            state->challenger = s_ch;
        }
    }
}

// Single-warp (32 threads) device-side stepper for a 3-slot univariate round.
__global__ void logupGkrStepUnivarDuplex(
    AsyncGkrState* __restrict__ state,
    const ext_t* __restrict__ univar_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    ext_t z_cur,
    uint32_t apply_prev_eq,
    ext_t z_prev) {

    const uint32_t tid = threadIdx.x;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    ext_t s0 = ext_t::zero();
    ext_t s1 = ext_t::zero();
    ext_t s2 = ext_t::zero();
    for (uint32_t i = tid; i < grid_dim; i += 32u) {
        s0 += ext_t::load(univar_partials, i);
        s1 += ext_t::load(univar_partials, grid_dim + i);
        s2 += ext_t::load(univar_partials, 2u * grid_dim + i);
    }
    const ext_t blkZero = cg::reduce(tile, s0, cg::plus<ext_t>());
    const ext_t blkHalf = cg::reduce(tile, s1, cg::plus<ext_t>());
    const ext_t blkEq = cg::reduce(tile, s2, cg::plus<ext_t>());

    __shared__ ext_t s_poly[4];
    __shared__ ext_t s_alpha;
    __shared__ PackedDuplexState s_ch;

    if (tid < 16u) {
        kb31_t sponge_lane = state->challenger.sponge_state[tid];
        if (tid == 0u) {
            s_ch = state->challenger;
            const ext_t one = ext_t::one();
            const ext_t inv_eight = ext_t(kb31_t::from_canonical_u32(1864368129u));
            const ext_t four = ext_t(kb31_t::from_canonical_u32(4u));

            ext_t pad_adj = state->padding_adjustment;
            if (apply_prev_eq) {
                const ext_t a_prev = state->cur_alpha;
                pad_adj = pad_adj * (z_prev * a_prev + (one - z_prev) * (one - a_prev));
                state->padding_adjustment = pad_adj;
            }
            const ext_t eq_adj = state->eq_adjustment;
            const ext_t eq_corr = pad_adj - blkEq;
            const ext_t ez = (blkZero + eq_corr * (one - z_cur)) * eq_adj;
            const ext_t eh = (blkHalf + eq_corr * four) * inv_eight * eq_adj;
            const ext_t e1 = state->claim - ez;

            ext_t c0, c1, c2, c3;
            interpolate_gkr_device(z_cur, ez, e1, eh, c0, c1, c2, c3);
            s_poly[0] = c0;
            s_poly[1] = c1;
            s_poly[2] = c2;
            s_poly[3] = c3;
            state->polys[round_idx * 4u + 0u] = c0;
            state->polys[round_idx * 4u + 1u] = c1;
            state->polys[round_idx * 4u + 2u] = c2;
            state->polys[round_idx * 4u + 3u] = c3;
        }
        __syncwarp(0xffffu);

        duplex_observe_poly4_and_sample_warp16(sponge_lane, s_ch, s_poly, s_alpha, tid);

        s_ch.sponge_state[tid] = sponge_lane;
        __syncwarp(0xffffu);
        if (tid == 0u) {
            const ext_t alpha = s_alpha;
            state->alphas[round_idx] = alpha;
            state->cur_alpha = alpha;
            state->claim = eval_cubic_device(s_poly[0], s_poly[1], s_poly[2], s_poly[3], alpha);
            state->challenger = s_ch;
        }
    }
}

__global__ void logupGkrEqRowFold1DevAlpha(
    const ext_t* __restrict__ eq_in,
    ext_t* __restrict__ eq_out,
    uint32_t out_len,
    const ext_t* __restrict__ alpha_ptr) {
    const ext_t alpha = ext_t::load(alpha_ptr, 0);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < out_len;
         i += blockDim.x * gridDim.x) {
        const ext_t e0 = ext_t::load(eq_in, i << 1);
        const ext_t e1 = ext_t::load(eq_in, (i << 1) | 1u);
        ext_t::store(eq_out, i, alpha.interpolateLinear(e1, e0));
    }
}

__global__ void logupGkrEqRowFold2DevAlpha(
    const ext_t* __restrict__ eq_in,
    ext_t* __restrict__ eq_out,
    uint32_t out_len,
    const ext_t* __restrict__ alpha1_ptr,
    const ext_t* __restrict__ alpha2_ptr) {
    const ext_t a1 = ext_t::load(alpha1_ptr, 0);
    const ext_t a2 = ext_t::load(alpha2_ptr, 0);
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < out_len;
         i += blockDim.x * gridDim.x) {
        const uint32_t b = i << 2;
        const ext_t m0 = a1.interpolateLinear(ext_t::load(eq_in, b + 1u), ext_t::load(eq_in, b));
        const ext_t m1 =
            a1.interpolateLinear(ext_t::load(eq_in, b + 3u), ext_t::load(eq_in, b + 2u));
        ext_t::store(eq_out, i, a2.interpolateLinear(m1, m0));
    }
}

} // namespace

extern "C" void* logup_gkr_fused_tail_sumcheck_duplex() {
    return (void*)logupGkrFusedTailSumcheckDuplex;
}

extern "C" void* logup_gkr_fused_tail_from_state() {
    return (void*)logupGkrFusedTailFromState;
}

extern "C" void* logup_gkr_step_two_round_duplex() {
    return (void*)logupGkrStepTwoRoundDuplex;
}

extern "C" void* logup_gkr_step_univar_duplex() {
    return (void*)logupGkrStepUnivarDuplex;
}

extern "C" void* logup_gkr_eq_row_fold1_dev_alpha() {
    return (void*)logupGkrEqRowFold1DevAlpha;
}

extern "C" void* logup_gkr_eq_row_fold2_dev_alpha() {
    return (void*)logupGkrEqRowFold2DevAlpha;
}
