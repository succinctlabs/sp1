#include <cstddef>

#include "sp1-gpu-cbindgen.hpp"

#include "fields/kb31_t.cuh"
#include "fields/kb31_extension_t.cuh"
#include "fields/kb31_septic_extension_t.cuh"

#include "poseidon2/poseidon2.cuh"
#include "poseidon2/poseidon2_kb31_16.cuh"

#include "tracegen/poseidon2_wide.cuh"

namespace {
constexpr uintptr_t POSEIDON2_WIDTH = poseidon2_kb31_16::constants::WIDTH;
constexpr uint32_t HALF_MOD_LOW = (kb31_t::MOD - 1) / 2;

using GlobalColsT = sp1_gpu_sys::GlobalCols<kb31_t>;
using GlobalInteractionT = sp1_gpu_sys::GlobalInteractionOperation<kb31_t>;
using GlobalAccumulationT = decltype(GlobalColsT::accumulation);

constexpr size_t COL_MESSAGE = offsetof(GlobalColsT, message) / sizeof(kb31_t);
constexpr size_t COL_KIND = offsetof(GlobalColsT, kind) / sizeof(kb31_t);
constexpr size_t COL_IS_RECEIVE = offsetof(GlobalColsT, is_receive) / sizeof(kb31_t);
constexpr size_t COL_IS_SEND = offsetof(GlobalColsT, is_send) / sizeof(kb31_t);
constexpr size_t COL_IS_REAL = offsetof(GlobalColsT, is_real) / sizeof(kb31_t);
constexpr size_t COL_MSG0_16 = offsetof(GlobalColsT, message_0_16bit_limb) / sizeof(kb31_t);
constexpr size_t COL_MSG0_8 = offsetof(GlobalColsT, message_0_8bit_limb) / sizeof(kb31_t);
constexpr size_t COL_INDEX = offsetof(GlobalColsT, index) / sizeof(kb31_t);

constexpr size_t COL_INTERACTION_BASE = offsetof(GlobalColsT, interaction) / sizeof(kb31_t);
constexpr size_t COL_OFFSET =
    COL_INTERACTION_BASE + offsetof(GlobalInteractionT, offset) / sizeof(kb31_t);
constexpr size_t COL_X_COORD =
    COL_INTERACTION_BASE + offsetof(GlobalInteractionT, x_coordinate) / sizeof(kb31_t);
constexpr size_t COL_Y_COORD =
    COL_INTERACTION_BASE + offsetof(GlobalInteractionT, y_coordinate) / sizeof(kb31_t);
constexpr size_t COL_Y6_BYTES =
    COL_INTERACTION_BASE + offsetof(GlobalInteractionT, y6_byte_decomp) / sizeof(kb31_t);
constexpr size_t COL_PERM =
    COL_INTERACTION_BASE + offsetof(GlobalInteractionT, permutation) / sizeof(kb31_t);
constexpr size_t PERM_COLS = sizeof(GlobalInteractionT::permutation) / sizeof(kb31_t);

constexpr size_t COL_ACCUM_BASE = offsetof(GlobalColsT, accumulation) / sizeof(kb31_t);
constexpr size_t COL_INIT_DIGEST_X =
    COL_ACCUM_BASE + offsetof(GlobalAccumulationT, initial_digest) / sizeof(kb31_t);
constexpr size_t COL_INIT_DIGEST_Y = COL_INIT_DIGEST_X + 7;
constexpr size_t COL_CUM_SUM_X =
    COL_ACCUM_BASE + offsetof(GlobalAccumulationT, cumulative_sum) / sizeof(kb31_t);
constexpr size_t COL_CUM_SUM_Y = COL_CUM_SUM_X + 7;

__device__ __forceinline__ bb31_septic_curve_t populate_global_interaction_direct(
    kb31_t* __restrict__ trace,
    uintptr_t row_idx,
    uintptr_t trace_height,
    const sp1_gpu_sys::GlobalInteractionEvent& event) {
    kb31_t m_base[8];
    m_base[0] = kb31_t::from_canonical_u32(event.message[0]) +
                kb31_t::from_canonical_u32(uint32_t(event.kind) << 24);
#pragma unroll
    for (int k = 1; k < 8; k++) {
        m_base[k] = kb31_t::from_canonical_u32(event.message[k]);
    }
    const kb31_t offset_step = kb31_t::from_canonical_u32(1u << 16);
    kb31_t m7_cur = m_base[7];

    uint32_t offset = 0;
    uint32_t found_offset = 0;
    kb31_t found_m7 = m7_cur;
    kb31_septic_extension_t found_x;
    kb31_septic_extension_t found_y_sq;
    kb31_t found_y_sq_pow_r;
    kb31_septic_extension_t y;

    // Decouple the geometric offset search (~E[max_32] ≈ 6.1 iters) from the heavy
    // sqrt() and 220-column trace writes so all 32 lanes converge before sqrt() and
    // perform coalesced trace writes in lockstep.
    for (;;) {
        bool found = false;
#pragma unroll 1
        for (; offset < 256; ++offset) {
            kb31_t state[POSEIDON2_WIDTH];
#pragma unroll
            for (int k = 0; k < 7; k++) {
                state[k] = m_base[k];
            }
            state[7] = m7_cur;
#pragma unroll
            for (int k = 8; k < 16; k++) {
                state[k] = kb31_t::zero();
            }

            poseidon2::KoalaBearHasher::permute_inline(state);

            kb31_septic_extension_t x_trial;
#pragma unroll
            for (uint32_t k = 0; k < 7; k++) {
                x_trial.value[k] = state[k];
            }

            kb31_septic_extension_t y_sq = x_trial.curve_formula();
            kb31_t y_sq_pow_r = y_sq.pow_r();
            if (kb31_septic_extension_t::pow_half_mod_m1(y_sq_pow_r) == kb31_t::one()) {
                found_offset = offset;
                found_m7 = m7_cur;
                found_x = x_trial;
                found_y_sq = y_sq;
                found_y_sq_pow_r = y_sq_pow_r;
                found = true;
                break;
            }
            m7_cur += offset_step;
        }
        if (!found) {
            return bb31_septic_curve_t();
        }
        y = found_y_sq.sqrt(found_y_sq_pow_r);
        if (!y.is_exception()) {
            break;
        }
        m7_cur += offset_step;
        ++offset;
    }

    if (y.is_receive() != event.is_receive) {
        y = kb31_septic_extension_t::zero() - y;
    }
    trace[row_idx + COL_OFFSET * trace_height] = kb31_t::from_canonical_u32(found_offset);
#pragma unroll
    for (uintptr_t k = 0; k < 7; k++) {
        trace[row_idx + (COL_X_COORD + k) * trace_height] = found_x.value[k];
        trace[row_idx + (COL_Y_COORD + k) * trace_height] = y.value[k];
    }
    const uint32_t y6_canon = y.value[6].as_canonical_u32();
    const uint32_t range_check_value =
        event.is_receive ? (y6_canon - 1u) : (kb31_t::MOD - y6_canon - 1u);
#pragma unroll
    for (uint32_t idx = 0; idx < 4; idx++) {
        trace[row_idx + (COL_Y6_BYTES + idx) * trace_height] =
            kb31_t::from_canonical_u32((range_check_value >> (idx * 8)) & 0xFFu);
    }

    kb31_t m_final[POSEIDON2_WIDTH];
#pragma unroll
    for (int k = 0; k < 7; k++) {
        m_final[k] = m_base[k];
    }
    m_final[7] = found_m7;
#pragma unroll
    for (int k = 8; k < 16; k++) {
        m_final[k] = kb31_t::zero();
    }
    poseidon2_wide::event_to_row_direct(
        m_final, trace + COL_PERM * trace_height, row_idx, trace_height);

    return bb31_septic_curve_t(found_x, y);
}
} // namespace

// Assumes `trace` is already zero-initialized. Writes each row's initial septic curve
// contribution directly into `initial_digests[i]` in row-major order, eliminating the
// intermediate column-major write + transpose kernel before `hierarchical_curve_scan`.
__global__ void riscv_global_generate_trace_decompress_kernel(
    kb31_t* __restrict__ trace,
    uintptr_t trace_height,
    const sp1_gpu_sys::GlobalInteractionEvent* __restrict__ events,
    uintptr_t nb_events,
    bb31_septic_curve_t* __restrict__ initial_digests) {
    __shared__ kb31_t s_dummy_perm[PERM_COLS];
    __shared__ bb31_septic_curve_t s_start;
    if (threadIdx.x == 0) {
        kb31_t zero_in[POSEIDON2_WIDTH];
#pragma unroll
        for (int k = 0; k < 16; k++) {
            zero_in[k] = kb31_t::zero();
        }
        poseidon2_wide::event_to_row_direct(zero_in, s_dummy_perm, 0, 1);
        s_start = bb31_septic_curve_t::start_point();
    }
    __syncthreads();

    for (uintptr_t i = static_cast<uintptr_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < trace_height;
         i += static_cast<uintptr_t>(blockDim.x) * gridDim.x) {
        bb31_septic_curve_t sum = (i == 0) ? s_start : bb31_septic_curve_t();

        if (i < nb_events) {
            const sp1_gpu_sys::GlobalInteractionEvent ev = events[i];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                trace[i + (COL_MESSAGE + k) * trace_height] =
                    kb31_t::from_canonical_u32(ev.message[k]);
            }
            const kb31_t is_recv = kb31_t::from_bool(ev.is_receive);
            trace[i + COL_IS_RECEIVE * trace_height] = is_recv;
            trace[i + COL_KIND * trace_height] = kb31_t::from_canonical_u8(ev.kind);
            trace[i + COL_IS_SEND * trace_height] = kb31_t::one() - is_recv;
            trace[i + COL_IS_REAL * trace_height] = kb31_t::one();
            trace[i + COL_MSG0_16 * trace_height] =
                kb31_t::from_canonical_u32(ev.message[0] & 0xFFFFu);
            trace[i + COL_MSG0_8 * trace_height] =
                kb31_t::from_canonical_u32((ev.message[0] >> 16) & 0xFFu);
            trace[i + COL_INDEX * trace_height] = kb31_t::from_canonical_u32(static_cast<uint32_t>(i));

            const bb31_septic_curve_t point =
                populate_global_interaction_direct(trace, i, trace_height, ev);
            sum += point;
        } else {
            for (size_t k = 0; k < PERM_COLS; k++) {
                trace[i + (COL_PERM + k) * trace_height] = s_dummy_perm[k];
            }
        }

        initial_digests[i] = sum;
    }
}

__global__ void riscv_global_generate_trace_finalize_kernel(
    kb31_t* __restrict__ trace,
    uintptr_t trace_height,
    const bb31_septic_curve_t* __restrict__ cumulative_sums,
    uintptr_t nb_events) {
    __shared__ bb31_septic_curve_t s_dummy;
    __shared__ bb31_septic_curve_t s_start;
    __shared__ bb31_septic_curve_t s_start_plus_dummy;
    if (threadIdx.x == 0) {
        s_dummy = bb31_septic_curve_t::dummy_point();
        s_start = bb31_septic_curve_t::start_point();
        bb31_septic_curve_t sum = s_start;
        sum += s_dummy;
        s_start_plus_dummy = sum;
    }
    __syncthreads();

    for (uintptr_t i = static_cast<uintptr_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < trace_height;
         i += static_cast<uintptr_t>(blockDim.x) * gridDim.x) {
        if (i < nb_events) {
            // `cumulative_sums` is the inclusive prefix sum of `initial_digests` where
            // `initial_digests[0] = s_start + point[0]` and `initial_digests[k] = point[k]`.
            // Hence `cumulative_sums[i] - point[i]` is algebraically `s_start` for `i == 0`
            // and `cumulative_sums[i - 1]` for `i > 0`, avoiding an affine EC subtraction per row.
            const bb31_septic_curve_t sum = cumulative_sums[i];
            const bb31_septic_curve_t init_digest = (i == 0) ? s_start : cumulative_sums[i - 1];
#pragma unroll
            for (int k = 0; k < 7; k++) {
                trace[i + (COL_CUM_SUM_X + k) * trace_height] = sum.x.value[k];
                trace[i + (COL_CUM_SUM_Y + k) * trace_height] = sum.y.value[k];
                trace[i + (COL_INIT_DIGEST_X + k) * trace_height] = init_digest.x.value[k];
                trace[i + (COL_INIT_DIGEST_Y + k) * trace_height] = init_digest.y.value[k];
            }
        } else {
#pragma unroll
            for (int k = 0; k < 7; k++) {
                trace[i + (COL_INIT_DIGEST_X + k) * trace_height] = s_start.x.value[k];
                trace[i + (COL_INIT_DIGEST_Y + k) * trace_height] = s_start.y.value[k];
                trace[i + (COL_X_COORD + k) * trace_height] = s_dummy.x.value[k];
                trace[i + (COL_Y_COORD + k) * trace_height] = s_dummy.y.value[k];
                trace[i + (COL_CUM_SUM_X + k) * trace_height] = s_start_plus_dummy.x.value[k];
                trace[i + (COL_CUM_SUM_Y + k) * trace_height] = s_start_plus_dummy.y.value[k];
            }
        }
    }
}

namespace sp1_gpu_sys {
extern KernelPtr riscv_global_generate_trace_decompress_kernel() {
    return (KernelPtr)::riscv_global_generate_trace_decompress_kernel;
}
extern KernelPtr riscv_global_generate_trace_finalize_kernel() {
    return (KernelPtr)::riscv_global_generate_trace_finalize_kernel;
}
} // namespace sp1_gpu_sys
