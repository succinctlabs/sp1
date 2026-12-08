#include "sp1-gpu-cbindgen.hpp"

#include "fields/kb31_t.cuh"
#include "fields/kb31_extension_t.cuh"
#include "fields/kb31_septic_extension_t.cuh"

#include "poseidon2/poseidon2.cuh"
#include "poseidon2/poseidon2_kb31_16.cuh"

#include "tracegen/poseidon2_wide.cuh"

constexpr static const uintptr_t POSEIDON2_WIDTH = poseidon2_kb31_16::constants::WIDTH;

// (kb::MOD-1) / 2
constexpr static const uint32_t HALF_MOD_LOW = (kb31_t::MOD - 1) / 2;
// (kb::MOD+1)/2
constexpr static const uint32_t HALF_MOD_HIGH = (kb31_t::MOD + 1) / 2;
#include <cstddef>

namespace {
using GlobalColsKb = sp1_gpu_sys::GlobalCols<kb31_t>;
constexpr size_t COL_MESSAGE = offsetof(GlobalColsKb, message) / sizeof(kb31_t);
constexpr size_t COL_KIND = offsetof(GlobalColsKb, kind) / sizeof(kb31_t);
constexpr size_t COL_MSG0_16 = offsetof(GlobalColsKb, message_0_16bit_limb) / sizeof(kb31_t);
constexpr size_t COL_MSG0_8 = offsetof(GlobalColsKb, message_0_8bit_limb) / sizeof(kb31_t);
constexpr size_t COL_INTERACTION = offsetof(GlobalColsKb, interaction) / sizeof(kb31_t);
constexpr size_t COL_X_COORD =
    COL_INTERACTION + offsetof(sp1_gpu_sys::GlobalInteractionOperation<kb31_t>, x_coordinate) / sizeof(kb31_t);
constexpr size_t COL_Y_COORD =
    COL_INTERACTION + offsetof(sp1_gpu_sys::GlobalInteractionOperation<kb31_t>, y_coordinate) / sizeof(kb31_t);
constexpr size_t COL_PERM =
    COL_INTERACTION + offsetof(sp1_gpu_sys::GlobalInteractionOperation<kb31_t>, permutation) / sizeof(kb31_t);
constexpr size_t COL_OFFSET =
    COL_INTERACTION + offsetof(sp1_gpu_sys::GlobalInteractionOperation<kb31_t>, offset) / sizeof(kb31_t);
constexpr size_t COL_Y6_DECOMP =
    COL_INTERACTION + offsetof(sp1_gpu_sys::GlobalInteractionOperation<kb31_t>, y6_byte_decomp) / sizeof(kb31_t);
constexpr size_t COL_IS_REAL = offsetof(GlobalColsKb, is_real) / sizeof(kb31_t);
constexpr size_t COL_IS_RECEIVE = offsetof(GlobalColsKb, is_receive) / sizeof(kb31_t);
constexpr size_t COL_IS_SEND = offsetof(GlobalColsKb, is_send) / sizeof(kb31_t);
constexpr size_t COL_INDEX = offsetof(GlobalColsKb, index) / sizeof(kb31_t);
constexpr size_t COL_ACCUM = offsetof(GlobalColsKb, accumulation) / sizeof(kb31_t);
constexpr size_t COL_INIT_DIGEST =
    COL_ACCUM + offsetof(sp1_gpu_sys::GlobalAccumulationOperation<kb31_t>, initial_digest) / sizeof(kb31_t);
constexpr size_t COL_CUM_SUM =
    COL_ACCUM + offsetof(sp1_gpu_sys::GlobalAccumulationOperation<kb31_t>, cumulative_sum) / sizeof(kb31_t);
} // namespace

__device__ void populate_global_interaction_direct(
    kb31_t* trace,
    uintptr_t row,
    uintptr_t trace_height,
    const sp1_gpu_sys::GlobalInteractionEvent* event,
    kb31_septic_extension_t& out_x,
    kb31_septic_extension_t& out_y) {
    const kb31_t msg0 = kb31_t::from_canonical_u32(event->message[0]) +
                        kb31_t::from_canonical_u32(uint32_t(event->kind) << 24);
    const kb31_t msg1 = kb31_t::from_canonical_u32(event->message[1]);
    const kb31_t msg2 = kb31_t::from_canonical_u32(event->message[2]);
    const kb31_t msg3 = kb31_t::from_canonical_u32(event->message[3]);
    const kb31_t msg4 = kb31_t::from_canonical_u32(event->message[4]);
    const kb31_t msg5 = kb31_t::from_canonical_u32(event->message[5]);
    const kb31_t msg6 = kb31_t::from_canonical_u32(event->message[6]);
    const kb31_t msg7_base = kb31_t::from_canonical_u32(event->message[7]);

    uint32_t start_offset = 0;
#pragma unroll(1)
    while (start_offset < 256) {
        bool found = false;
        uint32_t found_offset = 0;
        kb31_septic_extension_t found_x;
        kb31_septic_extension_t found_y_sq;
        kb31_t found_pow_r;

#pragma unroll(1)
        for (uint32_t offset = start_offset; offset < 256; ++offset) {
            kb31_t m_trial[POSEIDON2_WIDTH];
            m_trial[0] = msg0;
            m_trial[1] = msg1;
            m_trial[2] = msg2;
            m_trial[3] = msg3;
            m_trial[4] = msg4;
            m_trial[5] = msg5;
            m_trial[6] = msg6;
            m_trial[7] = msg7_base + kb31_t::from_canonical_u32(offset << 16);
#pragma unroll
            for (int j = 8; j < 16; ++j) {
                m_trial[j] = kb31_t::zero();
            }

            kb31_t m_hash[POSEIDON2_WIDTH];
            poseidon2::KoalaBearHasher::permute(m_trial, m_hash);

            kb31_septic_extension_t x_trial;
#pragma unroll
            for (uint32_t i = 0; i < 7; i++) {
                x_trial.value[i] = m_hash[i];
            }

            kb31_septic_extension_t y_sq = x_trial.curve_formula();
            kb31_t y_sq_pow_r = y_sq.pow_r();
            kb31_t is_square = y_sq_pow_r ^ HALF_MOD_LOW;
            if (is_square == kb31_t::one()) {
                found = true;
                found_offset = offset;
                found_x = x_trial;
                found_y_sq = y_sq;
                found_pow_r = y_sq_pow_r;
                break;
            }
        }

        if (!found) {
            return;
        }

        // Run sqrt + trace writes warp-converged outside the search loop.
        kb31_septic_extension_t y = found_y_sq.sqrt(found_pow_r);
        if (y.is_exception()) {
            start_offset = found_offset + 1;
            continue;
        }
        if (y.is_receive() != event->is_receive) {
            y = kb31_septic_extension_t::zero() - y;
        }
        out_x = found_x;
        out_y = y;

        trace[row + COL_OFFSET * trace_height] = kb31_t::from_canonical_u32(found_offset);
#pragma unroll
        for (uintptr_t i = 0; i < 7; i++) {
            trace[row + (COL_X_COORD + i) * trace_height] = found_x.value[i];
            trace[row + (COL_Y_COORD + i) * trace_height] = y.value[i];
        }
        uint32_t range_check_value;
        if (event->is_receive) {
            range_check_value = y.value[6].as_canonical_u32() - 1;
        } else {
            range_check_value = kb31_t::MOD - y.value[6].as_canonical_u32() - 1;
        }
#pragma unroll
        for (uint32_t idx = 0; idx < 4; idx++) {
            trace[row + (COL_Y6_DECOMP + idx) * trace_height] =
                kb31_t::from_canonical_u32((range_check_value >> (idx * 8)) & 0xFF);
        }
        kb31_t m_trial[POSEIDON2_WIDTH];
        m_trial[0] = msg0;
        m_trial[1] = msg1;
        m_trial[2] = msg2;
        m_trial[3] = msg3;
        m_trial[4] = msg4;
        m_trial[5] = msg5;
        m_trial[6] = msg6;
        m_trial[7] = msg7_base + kb31_t::from_canonical_u32(found_offset << 16);
#pragma unroll
        for (int j = 8; j < 16; ++j) {
            m_trial[j] = kb31_t::zero();
        }
        poseidon2_wide::event_to_row(m_trial, trace + COL_PERM * trace_height, row, trace_height);
        return;
    }
}

__global__ void riscv_global_generate_trace_decompress_kernel(
    kb31_t* __restrict__ trace,
    uintptr_t trace_height,
    const sp1_gpu_sys::GlobalInteractionEvent* __restrict__ events,
    uintptr_t nb_events,
    bb31_septic_curve_t* __restrict__ initial_digests) {
    // Note: `trace` is zero-initialized prior to launch, so padding/zero fields need not be written.
    int i = blockIdx.x * blockDim.x + threadIdx.x;
#pragma unroll(1)
    for (; i < trace_height; i += blockDim.x * gridDim.x) {
        bb31_septic_curve_t sum = bb31_septic_curve_t();
        if (i == 0) {
            sum = bb31_septic_curve_t::start_point();
        }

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
                kb31_t::from_canonical_u32(ev.message[0] & 0xFFFF);
            trace[i + COL_MSG0_8 * trace_height] =
                kb31_t::from_canonical_u32((ev.message[0] >> 16) & 0xFF);
            trace[i + COL_INDEX * trace_height] = kb31_t::from_canonical_u32(i);

            kb31_septic_extension_t x_coord, y_coord;
            populate_global_interaction_direct(trace, i, trace_height, &ev, x_coord, y_coord);

            bb31_septic_curve_t point(x_coord, y_coord);
            sum += point;
        } else {
            kb31_t m_trial[POSEIDON2_WIDTH];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                m_trial[j] = kb31_t::zero();
            }
            poseidon2_wide::event_to_row(m_trial, trace + COL_PERM * trace_height, i, trace_height);
        }

        // Write `sum` directly to row-major `initial_digests` for the curve scan (skipping transpose).
        initial_digests[i] = sum;
    }
}

__global__ void riscv_global_generate_trace_finalize_kernel(
    kb31_t* __restrict__ trace,
    uintptr_t trace_height,
    const bb31_septic_curve_t* __restrict__ cumulative_sums,
    uintptr_t nb_events) {
    __shared__ bb31_septic_curve_t s_start_plus_dummy;
    if (threadIdx.x == 0) {
        s_start_plus_dummy = bb31_septic_curve_t::start_point() + bb31_septic_curve_t::dummy_point();
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;

#pragma unroll(1)
    for (; i < trace_height; i += blockDim.x * gridDim.x) {
        if (i < nb_events) {
            const bb31_septic_curve_t sum = cumulative_sums[i];
            // Since cumulative_sums[0] = start + p_0 and cumulative_sums[i] = cumulative_sums[i-1] + p_i,
            // the pre-addition initial_digest is simply start_point (for i == 0) or cumulative_sums[i - 1],
            // avoiding an affine elliptic-curve subtraction + GF(p^7) inversion per row.
            const bb31_septic_curve_t init_digest =
                (i == 0) ? bb31_septic_curve_t::start_point() : cumulative_sums[i - 1];
#pragma unroll
            for (int k = 0; k < 7; k++) {
                trace[i + (COL_CUM_SUM + k) * trace_height] = sum.x.value[k];
                trace[i + (COL_CUM_SUM + 7 + k) * trace_height] = sum.y.value[k];
                trace[i + (COL_INIT_DIGEST + k) * trace_height] = init_digest.x.value[k];
                trace[i + (COL_INIT_DIGEST + 7 + k) * trace_height] = init_digest.y.value[k];
            }
        } else {
            const bb31_septic_curve_t dummy = bb31_septic_curve_t::dummy_point();
            const bb31_septic_curve_t start = bb31_septic_curve_t::start_point();
            const bb31_septic_curve_t cum = s_start_plus_dummy;
#pragma unroll
            for (int k = 0; k < 7; k++) {
                trace[i + (COL_INIT_DIGEST + k) * trace_height] = start.x.value[k];
                trace[i + (COL_INIT_DIGEST + 7 + k) * trace_height] = start.y.value[k];
                trace[i + (COL_X_COORD + k) * trace_height] = dummy.x.value[k];
                trace[i + (COL_Y_COORD + k) * trace_height] = dummy.y.value[k];
                trace[i + (COL_CUM_SUM + k) * trace_height] = cum.x.value[k];
                trace[i + (COL_CUM_SUM + 7 + k) * trace_height] = cum.y.value[k];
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
