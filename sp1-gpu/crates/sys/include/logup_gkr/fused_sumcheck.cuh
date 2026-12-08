#pragma once

#include "config.cuh"
#include <cstdint>

constexpr uint32_t LOGUP_FUSED_MAX_ROW_VARS = 12;
constexpr uint32_t LOGUP_FUSED_MAX_INT_VARS = 12;
constexpr uint32_t LOGUP_FUSED_MAX_TOTAL_VARS = 24;
constexpr uint32_t LOGUP_FUSED_MAX_PAIRS = 2048;

// Total ext_t workspace slots:
//   2 * 16384 (layer A/B: 8 * 2048 ext_t each)
// + 2 * 4096  (eq_row A/B: 2^12 each)
// + 2 * 4096  (eq_int A/B: 2^12 each)
// = 49152 ext_t = 768 KiB.
constexpr size_t LOGUP_FUSED_WORKSPACE_EXTS = 2 * 16384 + 2 * 4096 + 2 * 4096;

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

extern "C" void* logup_gkr_fused_tail_sumcheck_duplex();
