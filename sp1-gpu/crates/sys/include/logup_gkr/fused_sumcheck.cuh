#pragma once

#include "config.cuh"
#include <cstdint>

constexpr uint32_t LOGUP_FUSED_MAX_ROW_VARS = 16;
constexpr uint32_t LOGUP_FUSED_MAX_INT_VARS = 12;
constexpr uint32_t LOGUP_FUSED_MAX_TOTAL_VARS = 28;
constexpr uint32_t LOGUP_FUSED_MAX_PAIRS = 2560;
constexpr uint32_t LOGUP_ASYNC_MAX_TOTAL_VARS = 36;

// Total ext_t workspace slots:
//   2 * (8 * 2560) (layer A/B: 20480 ext_t each)
// + 2 * 65536      (eq_row A/B: 2^16 each)
// + 2 * 4096       (eq_int A/B: 2^12 each)
// = 180224 ext_t = 2.75 MiB (fits in L2 cache).
constexpr size_t LOGUP_FUSED_WORKSPACE_EXTS =
    2 * (static_cast<size_t>(LOGUP_FUSED_MAX_PAIRS) * 8u)
    + 2 * (static_cast<size_t>(1u) << LOGUP_FUSED_MAX_ROW_VARS)
    + 2 * (static_cast<size_t>(1u) << LOGUP_FUSED_MAX_INT_VARS);

struct PackedDuplexState {
    kb31_t sponge_state[16];
    kb31_t input_buffer[8];
    kb31_t output_buffer[8];
    uint32_t in_len;
    uint32_t out_len;
};

struct FusedDepthMeta {
    const uint32_t* col_idx[LOGUP_FUSED_MAX_ROW_VARS + 1];
    const uint32_t* start_idx[LOGUP_FUSED_MAX_ROW_VARS + 1];
    uint32_t heights[LOGUP_FUSED_MAX_ROW_VARS + 1];
    uint32_t _pad;
};

struct FusedPointArg {
    ext_t coords[LOGUP_FUSED_MAX_TOTAL_VARS];
};

struct FusedTailOutput {
    ext_t polys[LOGUP_FUSED_MAX_TOTAL_VARS * 4];
    ext_t alphas[LOGUP_FUSED_MAX_TOTAL_VARS];
    ext_t evals[4];
    ext_t final_claim;
    PackedDuplexState challenger;
};

struct alignas(16) AsyncGkrHeader {
    PackedDuplexState challenger;
    uint32_t _pad[2];
    ext_t claim;
    ext_t eq_adjustment;
    ext_t padding_adjustment;
};

struct alignas(16) AsyncGkrState {
    PackedDuplexState challenger;
    uint32_t _pad[2];
    ext_t claim;
    ext_t eq_adjustment;
    ext_t padding_adjustment;
    ext_t cur_alpha;
    ext_t prev_alpha;
    ext_t evals[4];
    ext_t polys[LOGUP_ASYNC_MAX_TOTAL_VARS * 4];
    ext_t alphas[LOGUP_ASYNC_MAX_TOTAL_VARS];
};

static_assert(sizeof(PackedDuplexState) == 136, "PackedDuplexState layout mismatch");
static_assert(sizeof(AsyncGkrHeader) == 192, "AsyncGkrHeader layout mismatch");
static_assert(sizeof(AsyncGkrState) == 3168, "AsyncGkrState layout mismatch");

extern "C" void* logup_gkr_fused_tail_sumcheck_duplex();
extern "C" void* logup_gkr_fused_tail_from_state();
extern "C" void* logup_gkr_step_two_round_duplex();
extern "C" void* logup_gkr_step_univar_duplex();
extern "C" void* logup_gkr_eq_row_fold1_dev_alpha();
extern "C" void* logup_gkr_eq_row_fold2_dev_alpha();
