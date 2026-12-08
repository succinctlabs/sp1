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
    const int base = static_cast<int>(lane & ~3u);
    const uint32_t s0 = __shfl_sync(0xffffu, sv, base + 0);
    const uint32_t s1 = __shfl_sync(0xffffu, sv, base + 1);
    const uint32_t s2 = __shfl_sync(0xffffu, sv, base + 2);
    const uint32_t s3 = __shfl_sync(0xffffu, sv, base + 3);
    const uint32_t t01 = s0 + s1;
    const uint32_t t23 = s2 + s3;
    const uint64_t t0123 = static_cast<uint64_t>(t01) + static_cast<uint64_t>(t23);
    uint64_t yi;
    const uint32_t sub = lane & 3u;
    if (sub == 0u) {
        yi = (t0123 + static_cast<uint64_t>(s1)) + static_cast<uint64_t>(t01);
    } else if (sub == 1u) {
        yi = (t0123 + static_cast<uint64_t>(s1)) + static_cast<uint64_t>(s2 << 1);
    } else if (sub == 2u) {
        yi = (t0123 + static_cast<uint64_t>(s3)) + static_cast<uint64_t>(t23);
    } else {
        yi = (t0123 + static_cast<uint64_t>(s3)) + static_cast<uint64_t>(s0 << 1);
    }
    uint64_t sum = yi + shfl_xor_u64(0xffffu, yi, 4);
    sum += shfl_xor_u64(0xffffu, sum, 8);
    return poseidon2_kb31_16::KoalaBear::reduce_lt_36mod(
        yi + sum + static_cast<uint64_t>(add_rc));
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
            s += INTERNAL_ROUND_CONSTANTS[r];
            s = KB::sbox3(s);
        }
        uint64_t sum64 = static_cast<uint64_t>(s.val);
        sum64 += shfl_xor_u64(0xffffu, sum64, 1);
        sum64 += shfl_xor_u64(0xffffu, sum64, 2);
        sum64 += shfl_xor_u64(0xffffu, sum64, 4);
        sum64 += shfl_xor_u64(0xffffu, sum64, 8);
        if (lane == 0u) {
            const uint64_t s0 = sum64 + static_cast<uint64_t>(2u * kb31_t::MOD - (s.val << 1));
            s.val = kb31_t::monty_reduce(s0);
        } else {
            uint64_t si;
            mad_wide(si, s.val, mul_sh, sum64);
            s.val = KB::monty_reduce_unreduced(si);
        }
    }
    if (lane != 0u && s.val >= kb31_t::MOD) {
        s.val -= kb31_t::MOD;
    }

    s += EXTERNAL_ROUND_CONSTANTS[4 * 16 + lane];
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
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    __shared__ ext_t s_reduce[3][8];
    __shared__ ext_t s_poly[4];
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_eq_adj;
    __shared__ ext_t s_pad_adj;
    __shared__ PackedDuplexState s_ch;

    ext_t* ws_layer_a = workspace;
    ext_t* ws_layer_b = ws_layer_a + 16384;
    ext_t* ws_eq_row_a = ws_layer_b + 16384;
    ext_t* ws_eq_row_b = ws_eq_row_a + 4096;
    ext_t* ws_eq_int_a = ws_eq_row_b + 4096;
    ext_t* ws_eq_int_b = ws_eq_int_a + 4096;

    kb31_t sponge_lane = kb31_t::zero();
    if (tid < 16u) {
        sponge_lane = init_challenger.sponge_state[tid];
    }
    if (tid == 0) {
        s_claim = claim;
        s_eq_adj = eq_adjustment;
        s_pad_adj = padding_adjustment;
        s_ch = init_challenger;
    }
    __syncthreads();

    // Initialize eq_interaction and eq_row (either from provided pointers or built from point_arg).
    const ext_t* cur_eq_int = init_eq_int;
    ext_t* nxt_eq_int = ws_eq_int_a;
    if (cur_eq_int == nullptr) {
        ext_t* built = build_partial_lagrange_block(
            point_arg.coords, init_num_int_vars, ws_eq_int_a, ws_eq_int_b);
        cur_eq_int = built;
        nxt_eq_int = (built == ws_eq_int_a) ? ws_eq_int_b : ws_eq_int_a;
    }

    const ext_t* cur_eq_row = init_eq_row;
    ext_t* nxt_eq_row = ws_eq_row_a;
    if (init_num_row_vars > 0 && cur_eq_row == nullptr) {
        ext_t* built = build_partial_lagrange_block(
            point_arg.coords + init_num_int_vars, init_num_row_vars, ws_eq_row_a, ws_eq_row_b);
        cur_eq_row = built;
        nxt_eq_row = (built == ws_eq_row_a) ? ws_eq_row_b : ws_eq_row_a;
    }

    const ext_t* cur_layer = init_layer;
    ext_t* nxt_layer = ws_layer_a;

    uint32_t cur_row_vars = init_num_row_vars;
    uint32_t cur_int_vars = init_num_int_vars;
    uint32_t cur_height = init_height;
    uint32_t cur_point_len = init_num_row_vars + init_num_int_vars;

    // Constant 1/8 in KoalaBear (8^{-1} mod (2^31 - 2^24 + 1) = 1864368129).
    const ext_t inv_eight = ext_t(kb31_t::from_canonical_u32(1864368129u));
    const ext_t four = ext_t(kb31_t::from_canonical_u32(4u));

    auto fold_step = [&](const ext_t& alpha) {
        const ext_t z_last = point_arg.coords[cur_point_len - 1];
        const ext_t eq_factor = z_last * alpha + (ext_t::one() - z_last) * (ext_t::one() - alpha);

        if (cur_row_vars >= 2) {
            const uint32_t next_depth = cur_row_vars - 1;
            const uint32_t next_height = meta.heights[next_depth];
            const uint32_t* cur_col_idx = meta.col_idx[cur_row_vars];
            const uint32_t* cur_start = meta.start_idx[cur_row_vars];
            const uint32_t* nxt_start = meta.start_idx[next_depth];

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

            const uint32_t next_eq_len = 1u << next_depth;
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
            nxt_layer = (nxt_layer == ws_layer_a) ? ws_layer_b : ws_layer_a;
            cur_eq_row = nxt_eq_row;
            nxt_eq_row = (nxt_eq_row == ws_eq_row_a) ? ws_eq_row_b : ws_eq_row_a;
            cur_height = next_height;
            cur_row_vars = next_depth;
            cur_point_len -= 1;
        } else if (cur_row_vars == 1) {
            // Transition from last CircuitLayer (pair height = 2 * num_interactions) to InteractionsLayer.
            const uint32_t out_height = cur_height >> 1;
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
            nxt_layer = (nxt_layer == ws_layer_a) ? ws_layer_b : ws_layer_a;
            cur_height = out_height;
            cur_row_vars = 0;
            cur_point_len -= 1;
        } else {
            // InteractionsLayer fold.
            const uint32_t out_height = (cur_height + 1) >> 1;
            for (uint32_t i = tid; i < out_height; i += blockDim.x) {
                fixLastVariableInteractionsLayerInner(
                    cur_layer, nxt_layer, alpha, cur_height, out_height, i);
            }

            if (cur_int_vars > 1) {
                const uint32_t next_eq_len = 1u << (cur_int_vars - 1);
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
            nxt_layer = (nxt_layer == ws_layer_a) ? ws_layer_b : ws_layer_a;
            if (cur_int_vars > 1) {
                cur_eq_int = nxt_eq_int;
                nxt_eq_int = (nxt_eq_int == ws_eq_int_a) ? ws_eq_int_b : ws_eq_int_a;
            }
            cur_height = out_height;
            cur_int_vars -= 1;
            cur_point_len -= 1;
        }
    };

    if (has_pending_alpha) {
        fold_step(pending_alpha);
    }

    const uint32_t total_rounds = cur_point_len;
    for (uint32_t r = 0; r < total_rounds; r++) {
        ext_t evalZero = ext_t::zero();
        ext_t evalHalf = ext_t::zero();
        ext_t eqSum = ext_t::zero();

        if (cur_row_vars >= 2) {
            const uint32_t* cur_col_idx = meta.col_idx[cur_row_vars];
            const uint32_t* cur_start = meta.start_idx[cur_row_vars];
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
            const uint32_t* cur_col_idx = meta.col_idx[1];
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
            for (uint32_t i = tid; i < half_h; i += blockDim.x) {
                SumAsPolyResult res = sumAsPolyInteractionLayerInner(
                    const_cast<ext_t*>(cur_layer), cur_eq_int, lambda, cur_height, i);
                evalZero += res.evalZero;
                evalHalf += res.evalHalf;
                eqSum += res.eqSum;
            }
        }

        // Single-sync 3-way block reduction across the 8 warps.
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

        if (tid < 16u) {
            if (tid == 0u) {
                ext_t blkZero = s_reduce[0][0];
                ext_t blkHalf = s_reduce[1][0];
                ext_t blkEq = s_reduce[2][0];
#pragma unroll
                for (int w = 1; w < 8; w++) {
                    blkZero += s_reduce[0][w];
                    blkHalf += s_reduce[1][w];
                    blkEq += s_reduce[2][w];
                }
                const ext_t z_last = point_arg.coords[cur_point_len - 1];
                const ext_t eq_corr = s_pad_adj - blkEq;
                ext_t ez = (blkZero + eq_corr * (ext_t::one() - z_last)) * s_eq_adj;
                ext_t eh = (blkHalf + eq_corr * four) * inv_eight * s_eq_adj;
                ext_t e1 = s_claim - ez;

                ext_t c0, c1, c2, c3;
                interpolate_gkr_device(z_last, ez, e1, eh, c0, c1, c2, c3);

                output->polys[r * 4 + 0] = c0;
                output->polys[r * 4 + 1] = c1;
                output->polys[r * 4 + 2] = c2;
                output->polys[r * 4 + 3] = c3;
                s_poly[0] = c0;
                s_poly[1] = c1;
                s_poly[2] = c2;
                s_poly[3] = c3;
            }
            __syncwarp(0xffffu);

            duplex_observe_poly4_and_sample_warp16(sponge_lane, s_ch, s_poly, s_alpha, tid);

            if (tid == 0u) {
                const ext_t alpha = s_alpha;
                output->alphas[r] = alpha;
                s_claim =
                    ((s_poly[3] * alpha + s_poly[2]) * alpha + s_poly[1]) * alpha + s_poly[0];
            }
        }
        __syncthreads();

        fold_step(s_alpha);
    }

    if (tid < 16u) {
        s_ch.sponge_state[tid] = sponge_lane;
        __syncwarp(0xffffu);
        if (tid == 0u) {
            output->evals[0] = ext_t::load(cur_layer, 0);
            output->evals[1] = ext_t::load(cur_layer, 1);
            output->evals[2] = ext_t::load(cur_layer, 2);
            output->evals[3] = ext_t::load(cur_layer, 3);
            output->final_claim = s_claim;
            output->challenger = s_ch;
        }
    }
}

} // namespace

extern "C" void* logup_gkr_fused_tail_sumcheck_duplex() {
    return (void*)logupGkrFusedTailSumcheckDuplex;
}
