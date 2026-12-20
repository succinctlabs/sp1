// Single-block fused LogUp GKR tail sumcheck with on-device KoalaBear DuplexChallenger.
//
// Runs all remaining CircuitLayer rounds (once pair height <= 2560 and num_row_vars <= 16),
// the CircuitLayer -> InteractionsLayer transition, all InteractionsLayer rounds
// (num_int_vars <= 12), and the final fix_last_variable in ONE kernel launch with ZERO
// intermediate allocations, launches, or host synchronizations.
//
// Optimizations:
// 1. 16-lane warp-parallel Poseidon2-16 permutation (`duplex_observe_16_and_sample_ext_warp16`)
//    running across warp 0 lanes 0..15 in parallel with warps 1 & 2.
// 2. Zero global `eq_row` builds/folds: `eq_row` is evaluated on-the-fly from two 64-entry
//    SMEM tables (`s_eq_lo`, `s_eq_hi`, 2 KiB total) built by warps 1 & 2 in parallel with
//    warp 0's Poseidon2 duplex, with both `s_pad_adj` and `(1 - z_last)` factored out of the loop.
// 3. Fused `fold_and_sum`: folds `cur_layer -> nxt_layer` and immediately accumulates the NEXT
//    round's `(evalZero, evalHalf, eqSum)` in registers (halves layer traffic & barriers).

#include "logup_gkr/fused_sumcheck.cuh"
#include "logup_gkr/round.cuh"
#include "poseidon2/duplex_challenger_warp16.cuh"
#include "sum_and_reduce/reduce.cuh"

#include <atomic>
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ void duplex_observe_poly4_and_sample_warp16(
    kb31_t& sponge_lane,
    PackedDuplexState& s_ch,
    const ext_t s_poly[4],
    ext_t& s_alpha,
    uint32_t lane) {
    static_assert(
        sizeof(PackedDuplexState) == sizeof(sp1_duplex::PackedDuplexState),
        "PackedDuplexState layout mismatch");
    const kb31_t* s_vals = reinterpret_cast<const kb31_t*>(s_poly);
    sp1_duplex::duplex_observe_16_and_sample_ext_warp16(
        sponge_lane, reinterpret_cast<sp1_duplex::PackedDuplexState&>(s_ch), s_vals, s_alpha, lane);
}

__device__ __forceinline__ void duplex_observe_poly4_and_sample_fullwarp32(
    kb31_t& sponge_lane,
    PackedDuplexState& s_ch,
    const ext_t s_poly[4],
    ext_t& s_alpha,
    uint32_t lane32) {
    const kb31_t* s_vals = reinterpret_cast<const kb31_t*>(s_poly);
    sp1_duplex::duplex_observe_16_and_sample_ext_fullwarp32(
        sponge_lane,
        reinterpret_cast<sp1_duplex::PackedDuplexState&>(s_ch),
        s_vals,
        s_alpha,
        lane32);
}

__device__ __forceinline__ void load_duplex_ch_warp32(
    PackedDuplexState& s_ch,
    const PackedDuplexState* __restrict__ g_ch,
    uint32_t lane32) {
    sp1_duplex::load_duplex_state_warp32(
        reinterpret_cast<sp1_duplex::PackedDuplexState&>(s_ch),
        reinterpret_cast<const sp1_duplex::PackedDuplexState*>(g_ch),
        lane32);
}

__device__ __forceinline__ void store_duplex_ch_warp32(
    PackedDuplexState* __restrict__ g_ch,
    const PackedDuplexState& s_ch,
    uint32_t lane32) {
    sp1_duplex::store_duplex_state_warp32(
        reinterpret_cast<sp1_duplex::PackedDuplexState*>(g_ch),
        reinterpret_cast<const sp1_duplex::PackedDuplexState&>(s_ch),
        lane32);
}

__device__ __forceinline__ ext_t compute_inv_za_device(const ext_t& z) {
    const ext_t zero = ext_t::zero();
    const ext_t one = ext_t::one();
    const ext_t two_z = z + z;
    return (z != zero && z != one && two_z != one) ? (z * (one - z)).reciprocal() : zero;
}

__device__ __forceinline__ void interpolate_gkr_with_inv_device(
    const ext_t& z,
    const ext_t& inv_za,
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
        const ext_t inv_a = z * inv_za;
        const ext_t inv_z = a * inv_za;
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

__device__ __forceinline__ void interpolate_gkr_device(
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
    const ext_t inv = (z != zero && z != one && two_z != one) ? (z * (one - z)).reciprocal() : zero;
    interpolate_gkr_with_inv_device(z, inv, y0, y1, yh, c0, c1, c2, c3);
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

__device__ __forceinline__ void build_partial_lagrange_to_dst(
    const ext_t* pt,
    uint32_t n_vars,
    ext_t* dst,
    ext_t* smem_a,
    ext_t* smem_b,
    ext_t* ws_tmp,
    uint32_t smem_limit) {
    const uint32_t tid = threadIdx.x;
    if (n_vars == 0u) {
        if (tid == 0u) {
            ext_t::store(dst, 0u, ext_t::one());
        }
        __syncthreads();
        return;
    }
    const uint32_t out_len = 1u << n_vars;
    if (smem_a != nullptr && out_len <= smem_limit) {
        if (tid == 0u) {
            smem_a[0] = ext_t::one();
        }
        __syncthreads();
        ext_t* cur = smem_a;
        ext_t* nxt = smem_b;
        for (uint32_t k = 0; k < n_vars; k++) {
            const uint32_t half = 1u << k;
            const ext_t z = ext_t::load(pt, k);
            const ext_t one_minus_z = ext_t::one() - z;
            ext_t* out = (k + 1u == n_vars) ? dst : nxt;
            for (uint32_t i = tid; i < half; i += blockDim.x) {
                const ext_t v = cur[i];
                ext_t::store(out, i << 1, v * one_minus_z);
                ext_t::store(out, (i << 1) | 1u, v * z);
            }
            __syncthreads();
            ext_t* tmp = cur;
            cur = nxt;
            nxt = tmp;
        }
    } else {
        ext_t* ba = (n_vars & 1u) ? ws_tmp : dst;
        ext_t* bb = (n_vars & 1u) ? dst : ws_tmp;
        build_partial_lagrange_block(pt, n_vars, ba, bb);
    }
}

// Build an in-place partial Lagrange table of size 2^n_bits (n_bits <= 6) inside a single warp.
__device__ __forceinline__ void build_eq_table_warp(
    const ext_t* pt,
    uint32_t n_bits,
    ext_t init_scale,
    ext_t* s_out,
    uint32_t lane) {
    if (lane == 0u) {
        s_out[0] = init_scale;
    }
    __syncwarp();
    for (uint32_t k = 0; k < n_bits; k++) {
        const uint32_t half = 1u << k;
        const ext_t z = pt[k];
        const ext_t omz = ext_t::one() - z;
        ext_t v = ext_t::zero();
        if (lane < half) {
            v = s_out[lane];
        }
        __syncwarp();
        if (lane < half) {
            s_out[lane << 1] = v * omz;
            s_out[(lane << 1) | 1u] = v * z;
        }
        __syncwarp();
    }
}

// Populate `s_eq_lo[64]` and `s_eq_hi[64]` for `eq(z_row[0..d-2])[rowIdx]` (for rowIdx < 4096)
// using Warp 1 (`32..63`) and Warp 2 (`64..95`) in parallel with Warp 0's duplex challenger.
__device__ __forceinline__ void build_eq_row_tables_warps12(
    const ext_t* z_row,
    uint32_t d,
    ext_t s_eq_lo[64],
    ext_t s_eq_hi[64],
    uint32_t tid) {
    const uint32_t m = d - 1u; // 1 .. 15
    const uint32_t top_zeros = (m > 12u) ? (m - 12u) : 0u;
    const uint32_t active_bits = m - top_zeros; // 1 .. 12
    const uint32_t lo_bits = (active_bits > 6u) ? 6u : active_bits;
    const uint32_t hi_bits = active_bits - lo_bits; // 0 .. 6
    if (tid >= 32u && tid < 64u) {
        build_eq_table_warp(z_row + (m - lo_bits), lo_bits, ext_t::one(), s_eq_lo, tid - 32u);
    } else if (tid >= 64u && tid < 96u) {
        ext_t scale = ext_t::one();
        for (uint32_t j = 0; j < top_zeros; j++) {
            scale = scale * (ext_t::one() - z_row[j]);
        }
        build_eq_table_warp(z_row + top_zeros, hi_bits, scale, s_eq_hi, tid - 64u);
    }
}

__device__ __forceinline__ CircuitValues add_circuit_values(
    const CircuitValues& a,
    const CircuitValues& b) {
    CircuitValues h;
    h.numeratorZero = a.numeratorZero + b.numeratorZero;
    h.numeratorOne = a.numeratorOne + b.numeratorOne;
    h.denominatorZero = a.denominatorZero + b.denominatorZero;
    h.denominatorOne = a.denominatorOne + b.denominatorOne;
    return h;
}

__device__ __forceinline__ CircuitValues
load_inter_elem(const ext_t* layer, uint32_t height, uint32_t idx) {
    CircuitValues v;
    v.numeratorZero = ext_t::load(layer, idx);
    v.numeratorOne = ext_t::load(layer, height + idx);
    v.denominatorZero = ext_t::load(layer, 2u * height + idx);
    v.denominatorOne = ext_t::load(layer, 3u * height + idx);
    return v;
}

__device__ __forceinline__ void
store_inter_elem(ext_t* layer, uint32_t height, uint32_t idx, const CircuitValues& v) {
    ext_t::store(layer, idx, v.numeratorZero);
    ext_t::store(layer, height + idx, v.numeratorOne);
    ext_t::store(layer, 2u * height + idx, v.denominatorZero);
    ext_t::store(layer, 3u * height + idx, v.denominatorOne);
}

__device__ __forceinline__ void eval_pair_scaled(
    const CircuitValues& v0,
    const CircuitValues& v1,
    const ext_t& lambda,
    const ext_t& eq0,
    const ext_t& eqH,
    ext_t& evalZero,
    ext_t& evalHalf) {
    const ext_t n0_d0_0 = lambda * v0.numeratorZero + v0.denominatorZero;
    const ext_t n1_l_0 = lambda * v0.numeratorOne;
    evalZero += eq0 * ext_t::mul_add_pair(n0_d0_0, v0.denominatorOne, n1_l_0, v0.denominatorZero);
    const ext_t n0_d0_h = n0_d0_0 + (lambda * v1.numeratorZero + v1.denominatorZero);
    const ext_t n1_l_h = n1_l_0 + lambda * v1.numeratorOne;
    const ext_t d0_h = v0.denominatorZero + v1.denominatorZero;
    const ext_t d1_h = v0.denominatorOne + v1.denominatorOne;
    evalHalf += eqH * ext_t::mul_add_pair(n0_d0_h, d1_h, n1_l_h, d0_h);
}

__device__ __forceinline__ ext_t
eval_cubic_device(const ext_t& c0, const ext_t& c1, const ext_t& c2, const ext_t& c3, const ext_t& x) {
    return ((c3 * x + c2) * x + c1) * x + c0;
}

template <
    bool AlwaysPendingAlpha,
    uint32_t NumWarps = 8u>
__device__ __forceinline__ void run_fused_tail_body(
    const ext_t* __restrict__ init_layer,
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
    ext_t& s_claim,
    ext_t& s_eq_adj,
    ext_t& s_pad_adj,
    ext_t& s_alpha,
    PackedDuplexState& s_ch,
    ext_t s_reduce[3][8],
    ext_t* s_layer_a,
    ext_t* s_layer_b,
    ext_t s_eq_lo[64],
    ext_t s_eq_hi[64],
    ext_t* s_eq_int_a,
    ext_t* s_eq_int_b,
    uint32_t smem_layer_a_exts,
    uint32_t smem_layer_b_exts,
    uint32_t smem_eq_int_exts,
    ext_t* s_evals_out = nullptr,
    const ext_t* __restrict__ pre_inv_za = nullptr,
    const ext_t* s_prev_alpha_ptr = nullptr) {

    const uint32_t tid = threadIdx.x;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    kb31_t sponge_lane = (tid < 16u) ? s_ch.sponge_state[tid] : kb31_t::zero();

    constexpr size_t LAYER_STRIDE = static_cast<size_t>(LOGUP_FUSED_MAX_PAIRS) * 8u;
    constexpr size_t EQ_INT_STRIDE = static_cast<size_t>(1u) << LOGUP_FUSED_MAX_INT_VARS;

    ext_t* ws_layer_a = workspace;
    ext_t* ws_layer_b = ws_layer_a + LAYER_STRIDE;
    ext_t* ws_eq_int_a = ws_layer_b + LAYER_STRIDE;
    ext_t* ws_eq_int_b = ws_eq_int_a + EQ_INT_STRIDE;

    auto pick_nxt_layer = [&](const ext_t* cur, uint32_t needed_exts) -> ext_t* {
        if (cur == s_layer_a) {
            if (needed_exts <= smem_layer_b_exts) {
                return s_layer_b;
            }
            return ws_layer_a;
        }
        if (needed_exts <= smem_layer_a_exts) {
            return s_layer_a;
        }
        return (cur == ws_layer_a) ? ws_layer_b : ws_layer_a;
    };
    auto pick_nxt_eq_int = [&](const ext_t* cur, uint32_t needed_exts) -> ext_t* {
        if (needed_exts <= smem_eq_int_exts) {
            return (cur == s_eq_int_a) ? s_eq_int_b : s_eq_int_a;
        }
        return (cur == ws_eq_int_a) ? ws_eq_int_b : ws_eq_int_a;
    };

    // Initialize eq_interaction (in SMEM whenever <= smem_eq_int_exts ext_t).
    const ext_t* cur_eq_int = init_eq_int;
    if (cur_eq_int == nullptr) {
        ext_t* ba = ((1u << init_num_int_vars) <= smem_eq_int_exts) ? s_eq_int_a : ws_eq_int_a;
        ext_t* bb = ((1u << init_num_int_vars) <= smem_eq_int_exts) ? s_eq_int_b : ws_eq_int_b;
        cur_eq_int = build_partial_lagrange_block(s_point.coords, init_num_int_vars, ba, bb);
    }

    const ext_t* cur_layer = init_layer;

    uint32_t cur_row_vars = init_num_row_vars;
    uint32_t cur_int_vars = init_num_int_vars;
    uint32_t cur_height = init_height;
    uint32_t cur_point_len = init_num_row_vars + init_num_int_vars;

    // Constant 1/8 in KoalaBear (8^{-1} mod (2^31 - 2^24 + 1) = 1864368129).
    const kb31_t inv_eight_kb = kb31_t::from_canonical_u32(1864368129u);
    auto ext_mul4 = [](const ext_t& x) -> ext_t {
        const ext_t x2 = x + x;
        return x2 + x2;
    };
    const ext_t one = ext_t::one();
    const bool pending1 = AlwaysPendingAlpha || (has_pending_alpha == 1u);
    const bool pending2 = (!AlwaysPendingAlpha) && (has_pending_alpha == 2u);

    // Final fold (cur_point_len == 1): folds the last remaining variable and writes out_evals.
    auto fold_final = [&](const ext_t& alpha) {
        if (out_challenger != nullptr && tid < 32u) {
            store_duplex_ch_warp32(out_challenger, s_ch, tid);
        }
        if (tid == 0u) {
            CircuitValues vf;
            if (cur_row_vars == 0u) {
                const CircuitValues v0 = load_inter_elem(cur_layer, cur_height, 0u);
                const CircuitValues v1 = (cur_height > 1u)
                    ? load_inter_elem(cur_layer, cur_height, 1u)
                    : CircuitValues::paddingValues();
                vf = CircuitValues::fix_last_variable(v0, v1, alpha);
            } else {
                // Degenerate cur_row_vars == 1, cur_int_vars == 0.
                const CircuitValues v0 = CircuitValues::load(cur_layer, 0u, cur_height);
                const CircuitValues v1 = CircuitValues::load(cur_layer, 1u, cur_height);
                vf = CircuitValues::fix_last_variable(v0, v1, alpha);
            }
            out_evals[0] = vf.numeratorZero;
            out_evals[1] = vf.numeratorOne;
            out_evals[2] = vf.denominatorZero;
            out_evals[3] = vf.denominatorOne;
            if (s_evals_out != nullptr) {
                s_evals_out[0] = vf.numeratorZero;
                s_evals_out[1] = vf.numeratorOne;
                s_evals_out[2] = vf.denominatorZero;
                s_evals_out[3] = vf.denominatorOne;
            }
            *out_final_claim = s_claim;
        }
    };

    // Handle edge case where pending_alpha folds the very last variable (total_rounds == 0).
    if (pending1 && cur_point_len == 1u) {
        fold_final(s_alpha);
        return;
    }

    // Load precomputed (z * (1 - z))^{-1} when available, or compute in parallel across warp 0.
    __shared__ ext_t s_inv_za[LOGUP_FUSED_MAX_TOTAL_VARS];
    if (tid < cur_point_len) {
        if (pre_inv_za != nullptr) {
            s_inv_za[tid] = ext_t::load(pre_inv_za, tid);
        } else {
            s_inv_za[tid] = compute_inv_za_device(s_point.coords[tid]);
        }
    }
    __syncthreads();

    // Fused fold + next-round sum (single call site inside the main round loop to avoid
    // duplicating 200+ lines of inlined PTX and blowing the register budget).
    auto fold_and_sum = [&](const ext_t& alpha,
                            ext_t& evalZero,
                            ext_t& evalHalf,
                            ext_t& eqSum,
                            uint32_t& work) {
        evalZero = ext_t::zero();
        evalHalf = ext_t::zero();
        eqSum = ext_t::zero();

        const ext_t z_last = s_point.coords[cur_point_len - 1u];
        const ext_t eq_factor = z_last * alpha + (one - z_last) * (one - alpha);

        if (cur_row_vars >= 2u) {
            const uint32_t next_depth = cur_row_vars - 1u;
            const uint32_t next_height = s_meta.heights[next_depth];
            const uint32_t* cur_col_idx = s_meta.col_idx[cur_row_vars];
            const uint32_t* cur_start = s_meta.start_idx[cur_row_vars];
            const uint32_t* nxt_start = s_meta.start_idx[next_depth];
            ext_t* nxt_layer = pick_nxt_layer(cur_layer, next_height * 8u);
            const uint32_t num_quads = cur_height >> 1;
            const bool use_eq_row = (cur_row_vars >= 3u);
            work = num_quads;

            for (uint32_t q = tid; q < num_quads; q += blockDim.x) {
                const uint32_t firstIdx = q << 1;
                const uint32_t colIdx = cur_col_idx[firstIdx];
                const uint32_t startIdx = cur_start[colIdx];
                const uint32_t interactionHeight = cur_start[colIdx + 1u] - startIdx;
                const uint32_t rowIdx0 = firstIdx - startIdx; // always even
                const uint32_t restricted0 = (nxt_start[colIdx] << 1) + rowIdx0;
                const uint32_t inBase = firstIdx << 1;

                const CircuitValues v00 = CircuitValues::load(cur_layer, inBase, cur_height);
                const CircuitValues v01 = CircuitValues::load(cur_layer, inBase + 1u, cur_height);
                const CircuitValues vf0 = CircuitValues::fix_last_variable(v00, v01, alpha);
                vf0.store(nxt_layer, restricted0, next_height);

                const CircuitValues v10 = CircuitValues::load(cur_layer, inBase + 2u, cur_height);
                const CircuitValues v11 = CircuitValues::load(cur_layer, inBase + 3u, cur_height);
                const CircuitValues vf1 = CircuitValues::fix_last_variable(v10, v11, alpha);
                vf1.store(nxt_layer, restricted0 + 1u, next_height);

                // Padding pairs cancel identically against `eq_corr = s_pad_adj - blkEq`,
                // so we store them for the next fold without summing them here.
                if ((interactionHeight & 3u) && (rowIdx0 + 1u == interactionHeight - 1u)) {
                    const CircuitValues pad = CircuitValues::paddingValues();
                    pad.store(nxt_layer, restricted0 + 2u, next_height);
                    pad.store(nxt_layer, restricted0 + 3u, next_height);
                }

                if (use_eq_row || rowIdx0 == 0u) {
                    const ext_t eqInt = ext_t::load(cur_eq_int, colIdx);
                    const ext_t eqValH = use_eq_row
                        ? ((s_eq_hi[rowIdx0 >> 7] * s_eq_lo[(rowIdx0 >> 1) & 63u]) * eqInt)
                        : eqInt;
                    eqSum += eqValH;
                    eval_pair_scaled(vf0, vf1, lambda, eqValH, eqValH, evalZero, evalHalf);
                }
            }

            if (tid == 0u) {
                s_pad_adj = s_pad_adj * eq_factor;
            }

            cur_layer = nxt_layer;
            cur_height = next_height;
            cur_row_vars = next_depth;
            cur_point_len -= 1u;
        } else if (cur_row_vars == 1u) {
            // Transition CircuitLayer (depth 1) -> InteractionsLayer (depth 0).
            const uint32_t out_height = cur_height >> 1;
            const uint32_t half_out = (out_height + 1u) >> 1;
            ext_t* nxt_layer = pick_nxt_layer(cur_layer, out_height * 4u);
            work = half_out;

            for (uint32_t j = tid; j < half_out; j += blockDim.x) {
                const uint32_t outIdx0 = j << 1;
                const uint32_t z0 = outIdx0 << 2;
                const CircuitValues v00 = CircuitValues::load(cur_layer, z0, cur_height);
                const CircuitValues v01 = CircuitValues::load(cur_layer, z0 + 1u, cur_height);
                const CircuitValues vf0 = CircuitValues::fix_last_variable(v00, v01, alpha);
                store_inter_elem(nxt_layer, out_height, outIdx0, vf0);

                CircuitValues vf1;
                const uint32_t outIdx1 = outIdx0 + 1u;
                if (outIdx1 < out_height) {
                    const uint32_t z1 = outIdx1 << 2;
                    const CircuitValues v10 = CircuitValues::load(cur_layer, z1, cur_height);
                    const CircuitValues v11 = CircuitValues::load(cur_layer, z1 + 1u, cur_height);
                    vf1 = CircuitValues::fix_last_variable(v10, v11, alpha);
                    store_inter_elem(nxt_layer, out_height, outIdx1, vf1);
                } else {
                    vf1 = CircuitValues::paddingValues();
                }

                const ext_t eq0 = ext_t::load(cur_eq_int, outIdx0);
                const ext_t eq1 = ext_t::load(cur_eq_int, outIdx1);
                const ext_t eqH = eq0 + eq1;
                eqSum += eqH;
                eval_pair_scaled(vf0, vf1, lambda, eq0, eqH, evalZero, evalHalf);
            }

            if (tid == 0u) {
                const ext_t new_pad = s_pad_adj * eq_factor;
                s_eq_adj = s_eq_adj * new_pad;
                s_pad_adj = one;
            }

            cur_layer = nxt_layer;
            cur_height = out_height;
            cur_row_vars = 0u;
            cur_point_len -= 1u;
        } else {
            // InteractionsLayer -> InteractionsLayer (cur_int_vars >= 2).
            const uint32_t out_height = (cur_height + 1u) >> 1;
            const uint32_t half_out = (out_height + 1u) >> 1;
            const uint32_t next_eq_len = 1u << (cur_int_vars - 1u);
            ext_t* nxt_layer = pick_nxt_layer(cur_layer, out_height * 4u);
            ext_t* nxt_eq_int = pick_nxt_eq_int(cur_eq_int, next_eq_len);
            const bool in_odd = (cur_height & 1u) != 0u;
            work = half_out;

            for (uint32_t j = tid; j < half_out; j += blockDim.x) {
                const uint32_t outIdx0 = j << 1;
                const uint32_t z0 = outIdx0 << 1;
                const CircuitValues v00 = load_inter_elem(cur_layer, cur_height, z0);
                const CircuitValues v01 = (in_odd && outIdx0 == out_height - 1u)
                    ? CircuitValues::paddingValues()
                    : load_inter_elem(cur_layer, cur_height, z0 + 1u);
                const CircuitValues vf0 = CircuitValues::fix_last_variable(v00, v01, alpha);
                store_inter_elem(nxt_layer, out_height, outIdx0, vf0);

                CircuitValues vf1;
                const uint32_t outIdx1 = outIdx0 + 1u;
                if (outIdx1 < out_height) {
                    const uint32_t z1 = outIdx1 << 1;
                    const CircuitValues v10 = load_inter_elem(cur_layer, cur_height, z1);
                    const CircuitValues v11 = (in_odd && outIdx1 == out_height - 1u)
                        ? CircuitValues::paddingValues()
                        : load_inter_elem(cur_layer, cur_height, z1 + 1u);
                    vf1 = CircuitValues::fix_last_variable(v10, v11, alpha);
                    store_inter_elem(nxt_layer, out_height, outIdx1, vf1);
                } else {
                    vf1 = CircuitValues::paddingValues();
                }

                // Fold the two eq_int entries directly in registers & write for subsequent rounds.
                const uint32_t eq_base = j << 2;
                const ext_t eq0 = alpha.interpolateLinear(
                    ext_t::load(cur_eq_int, eq_base + 1u), ext_t::load(cur_eq_int, eq_base));
                const ext_t eq1 = alpha.interpolateLinear(
                    ext_t::load(cur_eq_int, eq_base + 3u), ext_t::load(cur_eq_int, eq_base + 2u));
                ext_t::store(nxt_eq_int, outIdx0, eq0);
                ext_t::store(nxt_eq_int, outIdx1, eq1);

                const ext_t eqH = eq0 + eq1;
                eqSum += eqH;
                eval_pair_scaled(vf0, vf1, lambda, eq0, eqH, evalZero, evalHalf);
            }
            for (uint32_t idx = (half_out << 1) + tid; idx < next_eq_len; idx += blockDim.x) {
                const uint32_t eq_base = idx << 1;
                const ext_t eqv = alpha.interpolateLinear(
                    ext_t::load(cur_eq_int, eq_base + 1u), ext_t::load(cur_eq_int, eq_base));
                ext_t::store(nxt_eq_int, idx, eqv);
            }

            if (tid == 0u) {
                s_pad_adj = s_pad_adj * eq_factor;
            }

            cur_layer = nxt_layer;
            cur_eq_int = nxt_eq_int;
            cur_height = out_height;
            cur_int_vars -= 1u;
            cur_point_len -= 1u;
        }
    };

    // Initial round setup.
    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();
    uint32_t work = 0u;

    if (pending2) {
        if constexpr (!AlwaysPendingAlpha) {
            const uint32_t next_depth = cur_row_vars - 2u;
            const uint32_t next_height = s_meta.heights[next_depth];
            const uint32_t* cur_start = s_meta.start_idx[cur_row_vars];
            const uint32_t* nxt_col_idx = s_meta.col_idx[next_depth];
            const uint32_t* nxt_start = s_meta.start_idx[next_depth];
            const ext_t a1 = *s_prev_alpha_ptr;
            const ext_t a2 = s_alpha;
            if (next_depth >= 2u) {
                build_eq_row_tables_warps12(
                    s_point.coords + cur_int_vars, next_depth, s_eq_lo, s_eq_hi, tid);
                __syncthreads();
            }
            ext_t* nxt_layer = pick_nxt_layer(cur_layer, next_height * 8u);
            work = next_height;
            const uint32_t in_h2 = cur_height << 1;

            auto fold2_plane = [&](const ext_t* plane, uint32_t base_elem) -> ext_t {
                const ext_t lo = a1.interpolateLinear(
                    ext_t::load(plane, base_elem + 1u), ext_t::load(plane, base_elem));
                const ext_t hi = a1.interpolateLinear(
                    ext_t::load(plane, base_elem + 3u), ext_t::load(plane, base_elem + 2u));
                return a2.interpolateLinear(hi, lo);
            };
            auto fold2_circuit = [&](uint32_t base_elem) -> CircuitValues {
                CircuitValues out;
                out.numeratorZero = fold2_plane(cur_layer, base_elem);
                out.numeratorOne = fold2_plane(cur_layer + in_h2, base_elem);
                out.denominatorZero = fold2_plane(cur_layer + (in_h2 << 1), base_elem);
                out.denominatorOne = fold2_plane(cur_layer + in_h2 * 3u, base_elem);
                return out;
            };

            for (uint32_t p = tid; p < next_height; p += blockDim.x) {
                const uint32_t colIdx = nxt_col_idx[p];
                const uint32_t outStartPairs = nxt_start[colIdx];
                const uint32_t inStartPairs = cur_start[colIdx];
                const uint32_t realOutElems = (cur_start[colIdx + 1u] - inStartPairs) >> 1;
                const uint32_t pairRow = p - outStartPairs;
                const uint32_t outRow0 = pairRow << 1;
                const uint32_t outRow1 = outRow0 + 1u;
                const uint32_t inBasePairs = inStartPairs << 1;

                const CircuitValues vf0 = (outRow0 < realOutElems)
                    ? fold2_circuit(inBasePairs + (outRow0 << 2))
                    : CircuitValues::paddingValues();
                const CircuitValues vf1 = (outRow1 < realOutElems)
                    ? fold2_circuit(inBasePairs + (outRow1 << 2))
                    : CircuitValues::paddingValues();

                const uint32_t elemOut0 = p << 1;
                vf0.store(nxt_layer, elemOut0, next_height);
                vf1.store(nxt_layer, elemOut0 + 1u, next_height);

                if (next_depth >= 2u || pairRow == 0u) {
                    const ext_t eqInt = ext_t::load(cur_eq_int, colIdx);
                    const ext_t eqValH = (next_depth >= 2u)
                        ? ((s_eq_hi[pairRow >> 6] * s_eq_lo[pairRow & 63u]) * eqInt)
                        : eqInt;
                    eqSum += eqValH;
                    eval_pair_scaled(vf0, vf1, lambda, eqValH, eqValH, evalZero, evalHalf);
                }
            }

            cur_layer = nxt_layer;
            cur_height = next_height;
            cur_row_vars = next_depth;
            cur_point_len -= 2u;
        }
    } else if (pending1) {
        if (cur_row_vars >= 3u) {
            build_eq_row_tables_warps12(
                s_point.coords + cur_int_vars, cur_row_vars - 1u, s_eq_lo, s_eq_hi, tid);
            __syncthreads();
        }
    } else if constexpr (!AlwaysPendingAlpha) {
        if (cur_row_vars >= 2u) {
            build_eq_row_tables_warps12(
                s_point.coords + cur_int_vars, cur_row_vars, s_eq_lo, s_eq_hi, tid);
            __syncthreads();
            work = cur_height;
            const uint32_t* cur_col_idx = s_meta.col_idx[cur_row_vars];
            const uint32_t* cur_start = s_meta.start_idx[cur_row_vars];
            for (uint32_t i = tid; i < cur_height; i += blockDim.x) {
                const uint32_t colIdx = cur_col_idx[i];
                const uint32_t rowIdx = i - cur_start[colIdx];
                const ext_t eqRowH = s_eq_hi[rowIdx >> 6] * s_eq_lo[rowIdx & 63u];
                const ext_t eqInt = ext_t::load(cur_eq_int, colIdx);
                const ext_t eqValH = eqRowH * eqInt;
                eqSum += eqValH;

                const uint32_t zeroIdx = i << 1;
                const CircuitValues v0 = CircuitValues::load(cur_layer, zeroIdx, cur_height);
                const CircuitValues v1 = CircuitValues::load(cur_layer, zeroIdx + 1u, cur_height);
                eval_pair_scaled(v0, v1, lambda, eqValH, eqValH, evalZero, evalHalf);
            }
        } else if (cur_row_vars == 1u) {
            const uint32_t num_int = cur_height >> 1;
            work = num_int;
            const uint32_t* cur_col_idx = s_meta.col_idx[1];
            for (uint32_t j = tid; j < num_int; j += blockDim.x) {
                const uint32_t i = j << 1;
                const uint32_t colIdx = cur_col_idx[i];
                const ext_t eqInt = ext_t::load(cur_eq_int, colIdx);
                eqSum += eqInt;

                const uint32_t zeroIdx = i << 1;
                const CircuitValues v0 = CircuitValues::load(cur_layer, zeroIdx, cur_height);
                const CircuitValues v1 = CircuitValues::load(cur_layer, zeroIdx + 1u, cur_height);
                eval_pair_scaled(v0, v1, lambda, eqInt, eqInt, evalZero, evalHalf);
            }
        } else {
            const uint32_t half_h = (cur_height + 1u) >> 1;
            work = half_h;
            for (uint32_t i = tid; i < half_h; i += blockDim.x) {
                const SumAsPolyResult res = sumAsPolyInteractionLayerInner(
                    const_cast<ext_t*>(cur_layer), cur_eq_int, lambda, cur_height, i);
                evalZero += res.evalZero;
                evalHalf += res.evalHalf;
                eqSum += res.eqSum;
            }
        }
    }

    const uint32_t total_rounds = pending1 ? (cur_point_len - 1u) : cur_point_len;

    for (uint32_t r = 0; r < total_rounds; r++) {
        if (pending1 || r > 0u) {
            fold_and_sum(s_alpha, evalZero, evalHalf, eqSum, work);
        }

        ext_t blkZero, blkHalf, blkEq;
        if (work <= 32u && cur_row_vars < 3u) {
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
                for (int w = 1; w < static_cast<int>(NumWarps); w++) {
                    blkZero += s_reduce[0][w];
                    blkHalf += s_reduce[1][w];
                    blkEq += s_reduce[2][w];
                }
            }
        }

        __shared__ ext_t s_poly[4];
        if (tid == 0u) {
            const ext_t z_last = s_point.coords[cur_point_len - 1u];
            const ext_t pad_adj = s_pad_adj;
            if (cur_row_vars >= 1u) {
                blkZero = blkZero * pad_adj;
                blkHalf = blkHalf * pad_adj;
                blkEq = blkEq * pad_adj;
            }
            const ext_t eq_corr = pad_adj - blkEq;
            const ext_t ez = (cur_row_vars >= 1u)
                ? ((blkZero + eq_corr) * (one - z_last) * s_eq_adj)
                : ((blkZero + eq_corr * (one - z_last)) * s_eq_adj);
            const ext_t eh = ((blkHalf + ext_mul4(eq_corr)) * inv_eight_kb) * s_eq_adj;
            const ext_t e1 = s_claim - ez;

            ext_t c0, c1, c2, c3;
            interpolate_gkr_with_inv_device(
                z_last, s_inv_za[cur_point_len - 1u], ez, e1, eh, c0, c1, c2, c3);

            s_poly[0] = c0;
            s_poly[1] = c1;
            s_poly[2] = c2;
            s_poly[3] = c3;
            out_polys[r * 4u + 0u] = c0;
            out_polys[r * 4u + 1u] = c1;
            out_polys[r * 4u + 2u] = c2;
            out_polys[r * 4u + 3u] = c3;
        }
        if (tid < 32u) {
            __syncwarp();
            duplex_observe_poly4_and_sample_fullwarp32(sponge_lane, s_ch, s_poly, s_alpha, tid);
            if (tid == 0u) {
                const ext_t alpha = s_alpha;
                out_alphas[r] = alpha;
                s_claim = eval_cubic_device(s_poly[0], s_poly[1], s_poly[2], s_poly[3], alpha);
            }
        } else if (cur_row_vars >= 3u && r + 1u < total_rounds) {
            // Overlap next round's SMEM eq_row table build on Warps 1 & 2 with Warp 0's duplex!
            build_eq_row_tables_warps12(
                s_point.coords + cur_int_vars, cur_row_vars - 1u, s_eq_lo, s_eq_hi, tid);
        }
        __syncthreads();
    }

    if (tid < 16u) {
        s_ch.sponge_state[tid] = sponge_lane;
    }
    __syncthreads();
    fold_final(s_alpha);
}

__global__ __launch_bounds__(256, 1) void logupGkrFusedTailSumcheckDuplex(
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
    (void)init_eq_row;

    const uint32_t tid = threadIdx.x;
    __shared__ ext_t s_layer_a[1024];
    __shared__ ext_t s_layer_b[1024];
    __shared__ ext_t s_eq_lo[64];
    __shared__ ext_t s_eq_hi[64];
    __shared__ ext_t s_eq_int_a[256];
    __shared__ ext_t s_eq_int_b[256];
    __shared__ FusedPointArg s_point;
    __shared__ FusedDepthMeta s_meta;
    __shared__ ext_t s_reduce[3][8];
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_eq_adj;
    __shared__ ext_t s_pad_adj;
    __shared__ PackedDuplexState s_ch;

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

    run_fused_tail_body<false>(
        init_layer,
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
        s_claim,
        s_eq_adj,
        s_pad_adj,
        s_alpha,
        s_ch,
        s_reduce,
        s_layer_a,
        s_layer_b,
        s_eq_lo,
        s_eq_hi,
        s_eq_int_a,
        s_eq_int_b,
        1024u,
        1024u,
        256u);
}

__global__ __launch_bounds__(256, 1) void logupGkrFusedTailFromState(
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
    (void)init_eq_row;

    const uint32_t tid = threadIdx.x;
    __shared__ ext_t s_layer_a[1024];
    __shared__ ext_t s_layer_b[1024];
    __shared__ ext_t s_eq_lo[64];
    __shared__ ext_t s_eq_hi[64];
    __shared__ ext_t s_eq_int_a[256];
    __shared__ ext_t s_eq_int_b[256];
    __shared__ FusedPointArg s_point;
    __shared__ FusedDepthMeta s_meta;
    __shared__ ext_t s_reduce[3][8];
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_eq_adj;
    __shared__ ext_t s_pad_adj;
    __shared__ PackedDuplexState s_ch;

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

    run_fused_tail_body<true>(
        init_layer,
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
        s_claim,
        s_eq_adj,
        s_pad_adj,
        s_alpha,
        s_ch,
        s_reduce,
        s_layer_a,
        s_layer_b,
        s_eq_lo,
        s_eq_hi,
        s_eq_int_a,
        s_eq_int_b,
        1024u,
        1024u,
        256u);
}

// 9-warp (288 threads: 1 warp per partial slot k = 0..8) device-side stepper for the 9-slot
// SMEM-factored two-round lookahead grid. All 9 partial rows are reduced in parallel across
// 9 warps into SMEM, then warp 0 interpolates and runs the two Poseidon2 duplex steps.
template <bool FromState>
static __device__ __forceinline__ void step_two_round_duplex_body(
    AsyncGkrState* __restrict__ state,
    const AsyncGkrHeader* init_header,
    const ext_t* __restrict__ grid_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    ext_t z_y,
    ext_t z_x) {

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..8
    const uint32_t lane = tid & 31u; // 0..31
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    __shared__ ext_t s_u[9];
    __shared__ ext_t s_g[8];
    __shared__ ext_t s_fac[3];
    __shared__ ext_t s_inv[2];
    __shared__ ext_t s_hdr[3]; // 0: eq_adj, 1: pad_adj, 2: claim
    __shared__ ext_t s_fold[2]; // 0: folded_ez, 1: folded_eh
    __shared__ PackedDuplexState s_ch;
    __shared__ ext_t s_poly[4];
    __shared__ ext_t s_alpha;

    if (warp < 9u) {
        ext_t acc = ext_t::zero();
        const ext_t* row = grid_partials + static_cast<size_t>(warp) * grid_dim;
        for (uint32_t i = lane; i < grid_dim; i += 32u) {
            acc += ext_t::load(row, i);
        }
        const ext_t slot_sum = cg::reduce(tile, acc, cg::plus<ext_t>());
        if (lane == 0u) {
            s_u[warp] = slot_sum;
        }
    }
    __syncthreads();
    if (warp != 0u) {
        return;
    }

    const ext_t zero = ext_t::zero();
    const ext_t one = ext_t::one();
    const kb31_t inv_eight_kb = kb31_t::from_canonical_u32(1864368129u);
    auto ext_mul4 = [](const ext_t& x) -> ext_t {
        const ext_t x2 = x + x;
        return x2 + x2;
    };
    const ext_t omzy = one - z_y;
    const ext_t omzx = one - z_x;

    // Load state header on lane 0, compute (z*(1-z))^{-1} on lanes 0..1, and compute the 3
    // cross-products (omzx*omzy, omzx*z_y, z_x*omzy) on lanes 2..4 in parallel.
    if (tid == 0u) {
        if constexpr (FromState) {
            s_ch = state->challenger;
            s_hdr[0] = state->eq_adjustment;
            s_hdr[1] = state->padding_adjustment;
            s_hdr[2] = state->claim;
        } else {
            s_ch = init_header->challenger;
            s_hdr[0] = init_header->eq_adjustment;
            s_hdr[1] = init_header->padding_adjustment;
            s_hdr[2] = init_header->claim;
            state->eq_adjustment = init_header->eq_adjustment;
        }
    }
    if (tid < 2u) {
        const ext_t z_mine = (tid == 0u) ? z_y : z_x;
        const ext_t a_mine = one - z_mine;
        const ext_t two_z_mine = z_mine + z_mine;
        s_inv[tid] = (z_mine != zero && z_mine != one && two_z_mine != one)
            ? (z_mine * a_mine).reciprocal()
            : zero;
    } else if (tid < 5u) {
        const ext_t lhs = (tid < 4u) ? omzx : z_x;
        const ext_t rhs = (tid == 3u) ? z_y : omzy;
        s_fac[tid - 2u] = lhs * rhs;
    }
    __syncwarp();

    // Scale all 9 partial sums by pad_adj (if FromState) in parallel across lanes 0..8,
    // then multiply lanes 0..6 by their eq-weight factors in parallel to produce s_g[0..7].
    if (tid < 9u) {
        ext_t u_mine = s_u[tid];
        if constexpr (FromState) {
            u_mine = u_mine * s_hdr[1];
            s_u[tid] = u_mine;
        }
        if (tid < 7u) {
            ext_t fac;
            switch (tid) {
                case 0u: fac = s_fac[0]; break;
                case 1u: fac = s_fac[1]; break;
                case 2u: fac = omzx; break;
                case 3u: fac = s_fac[2]; break;
                case 4u: fac = z_x; break;
                case 5u: fac = omzy; break;
                default: fac = z_y; break;
            }
            s_g[tid] = u_mine * fac;
        } else if (tid == 7u) {
            s_g[7] = u_mine;
        }
    }
    __syncwarp();

    auto interp_with_inv = [&](const ext_t& z,
                               const ext_t& inv_za,
                               const ext_t& y0,
                               const ext_t& y1,
                               const ext_t& yh,
                               ext_t& c0,
                               ext_t& c1,
                               ext_t& c2,
                               ext_t& c3) {
        const ext_t two_z = z + z;
        if (z != zero && z != one && two_z != one) {
            const ext_t a = one - z;
            const ext_t b = two_z - one;
            const ext_t inv_a = z * inv_za;
            const ext_t inv_z = a * inv_za;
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
            const ext_t t = y0 + y1 - (yh + yh);
            c0 = y0;
            c2 = t + t;
            c1 = y1 - y0 - c2;
            c3 = zero;
        }
    };

    kb31_t sponge_lane = (tid < 16u) ? s_ch.sponge_state[tid] : kb31_t::zero();
    ext_t eq_adj = s_hdr[0];
    ext_t pad_adj = s_hdr[1];
    ext_t claim = s_hdr[2];
    ext_t pad_adj_1 = zero;
    ext_t alpha_1 = zero;

#pragma unroll 1
    for (uint32_t step = 0u; step < 2u; ++step) {
        if (step == 1u) {
            // Compute folded_ez (lane 0) and folded_eh (lane 1) in parallel!
            if (tid < 2u) {
                const ext_t y0 = (tid == 0u) ? s_g[0] : s_g[5];
                const ext_t y1 = (tid == 0u) ? s_g[1] : s_g[6];
                const ext_t yh = ((tid == 0u) ? s_g[2] : s_g[7]) * inv_eight_kb;
                ext_t c0, c1, c2, c3;
                interp_with_inv(z_y, s_inv[0], y0, y1, yh, c0, c1, c2, c3);
                s_fold[tid] = eval_cubic_device(c0, c1, c2, c3, s_alpha);
            }
            __syncwarp();
        }

        if (tid == 0u) {
            ext_t ez, eh, z_cur, inv_cur;
            if (step == 0u) {
                const ext_t eq_corr = pad_adj - s_u[8];
                ez = (s_g[0] + s_g[3] + eq_corr * omzy) * eq_adj;
                eh = ((s_g[2] + s_g[4] + ext_mul4(eq_corr)) * inv_eight_kb) * eq_adj;
                z_cur = z_y;
                inv_cur = s_inv[0];
            } else {
                const ext_t eq_y_a1 = z_y * alpha_1 + omzy * (one - alpha_1);
                pad_adj_1 = pad_adj * eq_y_a1;
                const ext_t eq_corr2 = pad_adj_1 - s_u[8] * eq_y_a1;
                ez = (s_fold[0] + eq_corr2 * omzx) * eq_adj;
                eh = ((s_fold[1] + ext_mul4(eq_corr2)) * inv_eight_kb) * eq_adj;
                z_cur = z_x;
                inv_cur = s_inv[1];
            }
            const ext_t e1 = claim - ez;
            ext_t c0, c1, c2, c3;
            interp_with_inv(z_cur, inv_cur, ez, e1, eh, c0, c1, c2, c3);
            s_poly[0] = c0;
            s_poly[1] = c1;
            s_poly[2] = c2;
            s_poly[3] = c3;
            const uint32_t p_off = (round_idx + step) * 4u;
            state->polys[p_off + 0u] = c0;
            state->polys[p_off + 1u] = c1;
            state->polys[p_off + 2u] = c2;
            state->polys[p_off + 3u] = c3;
        }
        __syncwarp();

        if (tid < 16u) {
            duplex_observe_poly4_and_sample_warp16(sponge_lane, s_ch, s_poly, s_alpha, tid);
        }
        __syncwarp();

        if (tid == 0u) {
            const ext_t alpha = s_alpha;
            state->alphas[round_idx + step] = alpha;
            claim = eval_cubic_device(s_poly[0], s_poly[1], s_poly[2], s_poly[3], alpha);
            if (step == 0u) {
                alpha_1 = alpha;
            } else {
                state->prev_alpha = alpha_1;
                state->cur_alpha = alpha;
                state->claim = claim;
                state->padding_adjustment = pad_adj_1 * (z_x * alpha + omzx * (one - alpha));
            }
        }
        __syncwarp();
    }

    if (tid < 16u) {
        s_ch.sponge_state[tid] = sponge_lane;
    }
    __syncwarp();
    if (tid == 0u) {
        state->challenger = s_ch;
    }
}

__global__ void logupGkrStepTwoRoundDuplex(
    AsyncGkrState* __restrict__ state,
    AsyncGkrHeader init_header,
    const ext_t* __restrict__ grid_partials,
    uint32_t grid_dim,
    ext_t z_y,
    ext_t z_x) {
    step_two_round_duplex_body<false>(state, &init_header, grid_partials, grid_dim, 0u, z_y, z_x);
}

__global__ void logupGkrStepTwoRoundFromStateDuplex(
    AsyncGkrState* __restrict__ state,
    const ext_t* __restrict__ grid_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    ext_t z_y,
    ext_t z_x) {
    step_two_round_duplex_body<true>(state, nullptr, grid_partials, grid_dim, round_idx, z_y, z_x);
}

// 3-warp (96 threads: 1 warp per partial slot k = 0..2) device-side stepper for a 3-slot
// unscaled EqSmem univariate round.
__global__ void logupGkrStepUnivarDuplex(
    AsyncGkrState* __restrict__ state,
    const ext_t* __restrict__ univar_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    ext_t z_cur,
    uint32_t apply_prev_eq,
    ext_t z_prev) {

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..2
    const uint32_t lane = tid & 31u; // 0..31
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    __shared__ ext_t s_u[3];
    if (warp < 3u) {
        ext_t acc = ext_t::zero();
        const ext_t* row = univar_partials + static_cast<size_t>(warp) * grid_dim;
        for (uint32_t i = lane; i < grid_dim; i += 32u) {
            acc += ext_t::load(row, i);
        }
        const ext_t slot_sum = cg::reduce(tile, acc, cg::plus<ext_t>());
        if (lane == 0u) {
            s_u[warp] = slot_sum;
        }
    }
    __syncthreads();
    if (warp != 0u) {
        return;
    }

    const ext_t uZero = s_u[0];
    const ext_t uHalf = s_u[1];
    const ext_t uEq = s_u[2];

    __shared__ PackedDuplexState s_ch;
    __shared__ ext_t s_poly[4];
    __shared__ ext_t s_alpha;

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
        const ext_t blkZero = uZero * pad_adj;
        const ext_t blkHalf = uHalf * pad_adj;
        const ext_t blkEq = uEq * pad_adj;
        const ext_t eq_corr = pad_adj - blkEq;
        const ext_t ez = (blkZero + eq_corr) * (one - z_cur) * eq_adj;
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
    __syncwarp();
    if (tid < 16u) {
        kb31_t sponge_lane = s_ch.sponge_state[tid];
        duplex_observe_poly4_and_sample_warp16(sponge_lane, s_ch, s_poly, s_alpha, tid);
        s_ch.sponge_state[tid] = sponge_lane;
    }
    __syncwarp();
    if (tid == 0u) {
        const ext_t alpha = s_alpha;
        state->alphas[round_idx] = alpha;
        state->cur_alpha = alpha;
        state->claim = eval_cubic_device(s_poly[0], s_poly[1], s_poly[2], s_poly[3], alpha);
        state->challenger = s_ch;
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

__global__ void logupGkrChainInit(
    AsyncGkrChainState* __restrict__ chain,
    AsyncGkrLayerOutput* __restrict__ first_layer_out,
    AsyncGkrChainInit init,
    uint32_t init_dim,
    uint32_t num_int_vars,
    uint32_t build_eq_int,
    ext_t* __restrict__ workspace) {
    const uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        const uint32_t* src = reinterpret_cast<const uint32_t*>(&init.challenger);
        uint32_t* dst = reinterpret_cast<uint32_t*>(&chain->hdr.challenger);
        dst[tid] = src[tid];
        if (tid < 2u) {
            dst[32u + tid] = src[32u + tid];
        }
    }
    if (tid == 0u) {
        chain->hdr.claim = init.claim;
        chain->hdr.eq_adjustment = init.eq_adjustment;
        chain->hdr.padding_adjustment = init.padding_adjustment;
        chain->hdr.lambda = init.lambda;
        first_layer_out->claimed_sum = init.claim;
    }
    if (tid < init_dim) {
        const ext_t z = init.eval_point[tid];
        ext_t::store(chain->hdr.eval_point, tid, z);
        ext_t::store(chain->hdr.inv_za, tid, compute_inv_za_device(z));
    }
    __syncthreads();
    if (build_eq_int != 0u) {
        __shared__ ext_t s_eq_a[512];
        __shared__ ext_t s_eq_b[512];
        constexpr size_t LAYER_STRIDE = static_cast<size_t>(LOGUP_FUSED_MAX_PAIRS) * 8u;
        ext_t* ws_eq_int_a = workspace + 2u * LAYER_STRIDE;
        build_partial_lagrange_to_dst(
            chain->hdr.eval_point,
            num_int_vars,
            chain->eq_int,
            s_eq_a,
            s_eq_b,
            ws_eq_int_a,
            512u);
    }
}

struct alignas(16) StepTwoRoundSmem {
    ext_t u[9];
    ext_t g[8];
    ext_t fac[3];
    ext_t hdr[3];
    ext_t fold[2];
    ext_t poly[4];
    ext_t alpha;
    PackedDuplexState ch;
};

struct alignas(16) StepUnivarSmem {
    ext_t u[3];
    ext_t poly[4];
    ext_t alpha;
    PackedDuplexState ch;
};

__device__ __forceinline__ void step_two_round_chain_impl(
    AsyncGkrChainState* __restrict__ chain,
    AsyncGkrLayerOutput* __restrict__ layer_out,
    const ext_t* __restrict__ grid_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    uint32_t z_y_idx,
    uint32_t z_x_idx,
    StepTwoRoundSmem& s) {

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    if (grid_dim == 1u) {
        if (warp != 0u) {
            return;
        }
        if (lane < 9u) {
            s.u[lane] = ext_t::load(grid_partials, lane);
        }
        __syncwarp();
    } else {
        const uint32_t num_warps = blockDim.x >> 5;
        for (uint32_t slot = warp; slot < 9u; slot += num_warps) {
            ext_t acc = ext_t::zero();
            const ext_t* row = grid_partials + static_cast<size_t>(slot) * grid_dim;
            for (uint32_t i = lane; i < grid_dim; i += 32u) {
                acc += ext_t::load(row, i);
            }
            const ext_t slot_sum = cg::reduce(tile, acc, cg::plus<ext_t>());
            if (lane == 0u) {
                s.u[slot] = slot_sum;
            }
        }
        __syncthreads();
        if (warp != 0u) {
            return;
        }
    }

    // All 32 lanes of warp 0 are converged from here to return.
    load_duplex_ch_warp32(s.ch, &chain->hdr.challenger, tid);

    const ext_t z_y = ext_t::load(chain->hdr.eval_point, z_y_idx);
    const ext_t z_x = ext_t::load(chain->hdr.eval_point, z_x_idx);
    const ext_t inv_y = ext_t::load(chain->hdr.inv_za, z_y_idx);
    const ext_t inv_x = ext_t::load(chain->hdr.inv_za, z_x_idx);
    const ext_t zero = ext_t::zero();
    const ext_t one = ext_t::one();
    const kb31_t inv_eight_kb = kb31_t::from_canonical_u32(1864368129u);
    auto ext_mul4 = [](const ext_t& x) -> ext_t {
        const ext_t x2 = x + x;
        return x2 + x2;
    };
    const ext_t omzy = one - z_y;
    const ext_t omzx = one - z_x;

    if (tid == 0u) {
        s.hdr[0] = chain->hdr.eq_adjustment;
        s.hdr[1] = chain->hdr.padding_adjustment;
        s.hdr[2] = chain->hdr.claim;
    } else if (tid >= 2u && tid < 5u) {
        const ext_t lhs = (tid < 4u) ? omzx : z_x;
        const ext_t rhs = (tid == 3u) ? z_y : omzy;
        s.fac[tid - 2u] = lhs * rhs;
    }
    __syncwarp();

    if (tid < 9u) {
        ext_t u_mine = s.u[tid];
        if (round_idx > 0u) {
            u_mine = u_mine * s.hdr[1];
            s.u[tid] = u_mine;
        }
        if (tid < 7u) {
            ext_t fac;
            switch (tid) {
                case 0u: fac = s.fac[0]; break;
                case 1u: fac = s.fac[1]; break;
                case 2u: fac = omzx; break;
                case 3u: fac = s.fac[2]; break;
                case 4u: fac = z_x; break;
                case 5u: fac = omzy; break;
                default: fac = z_y; break;
            }
            s.g[tid] = u_mine * fac;
        } else if (tid == 7u) {
            s.g[7] = u_mine;
        }
    }
    __syncwarp();

    kb31_t sponge_lane = (tid < 16u) ? s.ch.sponge_state[tid] : kb31_t::zero();
    ext_t eq_adj = s.hdr[0];
    ext_t pad_adj = s.hdr[1];
    ext_t claim = s.hdr[2];
    ext_t pad_adj_1 = zero;
    ext_t alpha_1 = zero;

#pragma unroll 1
    for (uint32_t step = 0u; step < 2u; ++step) {
        if (step == 1u) {
            if (tid < 2u) {
                const ext_t y0 = (tid == 0u) ? s.g[0] : s.g[5];
                const ext_t y1 = (tid == 0u) ? s.g[1] : s.g[6];
                const ext_t yh = ((tid == 0u) ? s.g[2] : s.g[7]) * inv_eight_kb;
                ext_t c0, c1, c2, c3;
                interpolate_gkr_with_inv_device(z_y, inv_y, y0, y1, yh, c0, c1, c2, c3);
                s.fold[tid] = eval_cubic_device(c0, c1, c2, c3, s.alpha);
            }
            __syncwarp();
        }

        if (tid == 0u) {
            ext_t ez, eh, z_cur, inv_cur;
            if (step == 0u) {
                const ext_t eq_corr = pad_adj - s.u[8];
                ez = (s.g[0] + s.g[3] + eq_corr * omzy) * eq_adj;
                eh = ((s.g[2] + s.g[4] + ext_mul4(eq_corr)) * inv_eight_kb) * eq_adj;
                z_cur = z_y;
                inv_cur = inv_y;
            } else {
                const ext_t eq_y_a1 = z_y * alpha_1 + omzy * (one - alpha_1);
                pad_adj_1 = pad_adj * eq_y_a1;
                const ext_t eq_corr2 = pad_adj_1 - s.u[8] * eq_y_a1;
                ez = (s.fold[0] + eq_corr2 * omzx) * eq_adj;
                eh = ((s.fold[1] + ext_mul4(eq_corr2)) * inv_eight_kb) * eq_adj;
                z_cur = z_x;
                inv_cur = inv_x;
            }
            const ext_t e1 = claim - ez;
            ext_t c0, c1, c2, c3;
            interpolate_gkr_with_inv_device(z_cur, inv_cur, ez, e1, eh, c0, c1, c2, c3);
            s.poly[0] = c0;
            s.poly[1] = c1;
            s.poly[2] = c2;
            s.poly[3] = c3;
            const uint32_t p_off = (round_idx + step) * 4u;
            layer_out->polys[p_off + 0u] = c0;
            layer_out->polys[p_off + 1u] = c1;
            layer_out->polys[p_off + 2u] = c2;
            layer_out->polys[p_off + 3u] = c3;
        }
        __syncwarp();

        duplex_observe_poly4_and_sample_fullwarp32(sponge_lane, s.ch, s.poly, s.alpha, tid);

        if (tid == 0u) {
            const ext_t alpha = s.alpha;
            layer_out->alphas[round_idx + step] = alpha;
            claim = eval_cubic_device(s.poly[0], s.poly[1], s.poly[2], s.poly[3], alpha);
            if (step == 0u) {
                alpha_1 = alpha;
            } else {
                chain->hdr.prev_alpha = alpha_1;
                chain->hdr.cur_alpha = alpha;
                chain->hdr.claim = claim;
                chain->hdr.padding_adjustment = pad_adj_1 * (z_x * alpha + omzx * (one - alpha));
            }
        }
        __syncwarp();
    }

    if (tid < 16u) {
        s.ch.sponge_state[tid] = sponge_lane;
    }
    __syncwarp();
    store_duplex_ch_warp32(&chain->hdr.challenger, s.ch, tid);
}

__device__ __forceinline__ void step_univar_chain_impl(
    AsyncGkrChainState* __restrict__ chain,
    AsyncGkrLayerOutput* __restrict__ layer_out,
    const ext_t* __restrict__ univar_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    uint32_t z_cur_idx,
    uint32_t apply_prev_eq,
    uint32_t z_prev_idx,
    StepUnivarSmem& s) {

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    if (grid_dim == 1u) {
        if (warp != 0u) {
            return;
        }
        if (lane < 3u) {
            s.u[lane] = ext_t::load(univar_partials, lane);
        }
        __syncwarp();
    } else {
        if (warp < 3u) {
            ext_t acc = ext_t::zero();
            const ext_t* row = univar_partials + static_cast<size_t>(warp) * grid_dim;
            for (uint32_t i = lane; i < grid_dim; i += 32u) {
                acc += ext_t::load(row, i);
            }
            const ext_t slot_sum = cg::reduce(tile, acc, cg::plus<ext_t>());
            if (lane == 0u) {
                s.u[warp] = slot_sum;
            }
        }
        __syncthreads();
        if (warp != 0u) {
            return;
        }
    }

    // All 32 lanes of warp 0 are converged from here to return.
    load_duplex_ch_warp32(s.ch, &chain->hdr.challenger, tid);

    if (tid == 0u) {
        const ext_t uZero = s.u[0];
        const ext_t uHalf = s.u[1];
        const ext_t uEq = s.u[2];
        const ext_t z_cur = ext_t::load(chain->hdr.eval_point, z_cur_idx);
        const ext_t inv_cur = ext_t::load(chain->hdr.inv_za, z_cur_idx);
        const ext_t one = ext_t::one();
        const kb31_t inv_eight_kb = kb31_t::from_canonical_u32(1864368129u);
        auto ext_mul4 = [](const ext_t& x) -> ext_t {
            const ext_t x2 = x + x;
            return x2 + x2;
        };

        ext_t pad_adj = chain->hdr.padding_adjustment;
        if (apply_prev_eq != 0u) {
            const ext_t z_prev = ext_t::load(chain->hdr.eval_point, z_prev_idx);
            const ext_t a_prev = chain->hdr.cur_alpha;
            pad_adj = pad_adj * (z_prev * a_prev + (one - z_prev) * (one - a_prev));
            chain->hdr.padding_adjustment = pad_adj;
        }
        const ext_t eq_adj = chain->hdr.eq_adjustment;
        const ext_t blkZero = uZero * pad_adj;
        const ext_t blkHalf = uHalf * pad_adj;
        const ext_t blkEq = uEq * pad_adj;
        const ext_t eq_corr = pad_adj - blkEq;
        const ext_t ez = (blkZero + eq_corr) * (one - z_cur) * eq_adj;
        const ext_t eh = ((blkHalf + ext_mul4(eq_corr)) * inv_eight_kb) * eq_adj;
        const ext_t e1 = chain->hdr.claim - ez;

        ext_t c0, c1, c2, c3;
        interpolate_gkr_with_inv_device(z_cur, inv_cur, ez, e1, eh, c0, c1, c2, c3);
        s.poly[0] = c0;
        s.poly[1] = c1;
        s.poly[2] = c2;
        s.poly[3] = c3;
        layer_out->polys[round_idx * 4u + 0u] = c0;
        layer_out->polys[round_idx * 4u + 1u] = c1;
        layer_out->polys[round_idx * 4u + 2u] = c2;
        layer_out->polys[round_idx * 4u + 3u] = c3;
    }
    __syncwarp();

    kb31_t sponge_lane = (tid < 16u) ? s.ch.sponge_state[tid] : kb31_t::zero();
    duplex_observe_poly4_and_sample_fullwarp32(sponge_lane, s.ch, s.poly, s.alpha, tid);
    if (tid < 16u) {
        s.ch.sponge_state[tid] = sponge_lane;
    }
    __syncwarp();
    store_duplex_ch_warp32(&chain->hdr.challenger, s.ch, tid);
    if (tid == 0u) {
        const ext_t alpha = s.alpha;
        layer_out->alphas[round_idx] = alpha;
        chain->hdr.cur_alpha = alpha;
        chain->hdr.claim = eval_cubic_device(s.poly[0], s.poly[1], s.poly[2], s.poly[3], alpha);
    }
}

__global__ __launch_bounds__(288, 2) void logupGkrStepTwoRoundChain(
    AsyncGkrChainState* __restrict__ chain,
    AsyncGkrLayerOutput* __restrict__ layer_out,
    const ext_t* __restrict__ grid_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    uint32_t z_y_idx,
    uint32_t z_x_idx) {
    __shared__ StepTwoRoundSmem s;
    step_two_round_chain_impl(
        chain, layer_out, grid_partials, grid_dim, round_idx, z_y_idx, z_x_idx, s);
}

__global__ __launch_bounds__(96, 4) void logupGkrStepUnivarChain(
    AsyncGkrChainState* __restrict__ chain,
    AsyncGkrLayerOutput* __restrict__ layer_out,
    const ext_t* __restrict__ univar_partials,
    uint32_t grid_dim,
    uint32_t round_idx,
    uint32_t z_cur_idx,
    uint32_t apply_prev_eq,
    uint32_t z_prev_idx) {
    __shared__ StepUnivarSmem s;
    step_univar_chain_impl(
        chain, layer_out, univar_partials, grid_dim, round_idx, z_cur_idx, apply_prev_eq,
        z_prev_idx, s);
}

__global__ __launch_bounds__(256, 1) void logupGkrFusedTailChain(
    const ext_t* __restrict__ init_layer,
    const ext_t* __restrict__ init_eq_int,
    uint32_t init_height,
    uint32_t init_num_row_vars,
    uint32_t init_num_int_vars,
    FusedDepthMeta meta,
    uint32_t round_offset,
    uint32_t total_vars,
    uint32_t has_pending_alpha,
    uint32_t do_observe_evals,
    uint32_t has_next_layer,
    uint32_t next_needs_eq_int,
    uint32_t smem_layer_a_exts,
    uint32_t smem_layer_b_exts,
    uint32_t smem_eq_int_exts,
    ext_t* __restrict__ workspace,
    AsyncGkrChainState* __restrict__ chain,
    AsyncGkrLayerOutput* __restrict__ layer_out,
    AsyncGkrLayerOutput* __restrict__ next_layer_out) {

    const uint32_t tid = threadIdx.x;
    extern __shared__ ext_t s_dyn[];
    ext_t* s_layer_a = s_dyn;
    ext_t* s_layer_b = s_layer_a + smem_layer_a_exts;
    ext_t* s_eq_int_a = s_layer_b + smem_layer_b_exts;
    ext_t* s_eq_int_b = s_eq_int_a + smem_eq_int_exts;

    __shared__ ext_t s_eq_lo[64];
    __shared__ ext_t s_eq_hi[64];
    __shared__ FusedPointArg s_point;
    __shared__ FusedDepthMeta s_meta;
    __shared__ ext_t s_reduce[3][8];
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_prev_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_eq_adj;
    __shared__ ext_t s_pad_adj;
    __shared__ ext_t s_lambda;
    __shared__ PackedDuplexState s_ch;
    __shared__ ext_t s_evals[4];
    __shared__ ext_t s_last_coord;

    const uint32_t rem_vars = init_num_row_vars + init_num_int_vars;
    if (tid < 32u) {
        load_duplex_ch_warp32(s_ch, &chain->hdr.challenger, tid);
    }
    if (tid == 0u) {
        s_claim = chain->hdr.claim;
        s_eq_adj = chain->hdr.eq_adjustment;
        s_pad_adj = chain->hdr.padding_adjustment;
        s_alpha = chain->hdr.cur_alpha;
        s_prev_alpha = chain->hdr.prev_alpha;
        s_lambda = chain->hdr.lambda;
        s_meta = meta;
    }
    if (tid < rem_vars) {
        s_point.coords[tid] = ext_t::load(chain->hdr.eval_point, tid);
    }
    __syncthreads();

    run_fused_tail_body<false, 8u>(
        init_layer,
        init_eq_int,
        init_height,
        init_num_row_vars,
        init_num_int_vars,
        s_lambda,
        has_pending_alpha,
        s_point,
        s_meta,
        workspace,
        layer_out->polys + round_offset * 4u,
        layer_out->alphas + round_offset,
        layer_out->evals,
        &layer_out->final_claim,
        (do_observe_evals == 0u) ? &chain->hdr.challenger : nullptr,
        s_claim,
        s_eq_adj,
        s_pad_adj,
        s_alpha,
        s_ch,
        s_reduce,
        s_layer_a,
        s_layer_b,
        s_eq_lo,
        s_eq_hi,
        s_eq_int_a,
        s_eq_int_b,
        smem_layer_a_exts,
        smem_layer_b_exts,
        smem_eq_int_exts,
        s_evals,
        chain->hdr.inv_za,
        &s_prev_alpha);

    if (do_observe_evals == 0u) {
        return;
    }
    __syncthreads();

    if (tid < 32u) {
        kb31_t sponge_lane = (tid < 16u) ? s_ch.sponge_state[tid] : kb31_t::zero();
        duplex_observe_poly4_and_sample_fullwarp32(sponge_lane, s_ch, s_evals, s_last_coord, tid);
        if (tid < 16u) {
            s_ch.sponge_state[tid] = sponge_lane;
        }
    }
    __syncthreads();

    if (tid <= total_vars) {
        const ext_t coord = (tid < total_vars)
            ? ext_t::load(layer_out->alphas, total_vars - 1u - tid)
            : s_last_coord;
        ext_t::store(chain->hdr.eval_point, tid, coord);
        if (has_next_layer != 0u) {
            ext_t::store(chain->hdr.inv_za, tid, compute_inv_za_device(coord));
        }
    }
    if (tid == 0u && has_next_layer != 0u) {
        const ext_t last_coord = s_last_coord;
        ext_t next_lambda;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            s_ch.out_len -= 1u;
            next_lambda.value[i] = s_ch.output_buffer[s_ch.out_len];
        }
        const ext_t n0 = s_evals[0];
        const ext_t n1 = s_evals[1];
        const ext_t d0 = s_evals[2];
        const ext_t d1 = s_evals[3];
        const ext_t next_num = n0 + (n1 - n0) * last_coord;
        const ext_t next_den = d0 + (d1 - d0) * last_coord;
        const ext_t next_claim = next_num * next_lambda + next_den;
        chain->hdr.lambda = next_lambda;
        chain->hdr.claim = next_claim;
        chain->hdr.eq_adjustment = ext_t::one();
        chain->hdr.padding_adjustment = ext_t::one();
        next_layer_out->claimed_sum = next_claim;
    }
    __syncthreads();
    if (tid < 32u) {
        store_duplex_ch_warp32(&chain->hdr.challenger, s_ch, tid);
    }

    if (has_next_layer != 0u && next_needs_eq_int != 0u) {
        constexpr size_t LAYER_STRIDE = static_cast<size_t>(LOGUP_FUSED_MAX_PAIRS) * 8u;
        ext_t* ws_eq_int_a = workspace + 2u * LAYER_STRIDE;
        build_partial_lagrange_to_dst(
            chain->hdr.eval_point,
            init_num_int_vars,
            chain->eq_int,
            s_eq_int_a,
            s_eq_int_b,
            ws_eq_int_a,
            smem_eq_int_exts);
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

extern "C" void* logup_gkr_step_two_round_from_state_duplex() {
    return (void*)logupGkrStepTwoRoundFromStateDuplex;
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

extern "C" void* logup_gkr_chain_init() {
    return (void*)logupGkrChainInit;
}

extern "C" void* logup_gkr_step_two_round_chain() {
    return (void*)logupGkrStepTwoRoundChain;
}

extern "C" void* logup_gkr_step_univar_chain() {
    return (void*)logupGkrStepUnivarChain;
}

extern "C" void* logup_gkr_fused_tail_chain() {
    return (void*)logupGkrFusedTailChain;
}
