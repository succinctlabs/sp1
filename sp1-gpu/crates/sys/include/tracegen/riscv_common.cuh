#pragma once

#include "fields/kb31_t.cuh"

#include <stdint.h>

namespace riscv_tracegen {

constexpr uint32_t ONE_VAL = kb31_t::to_monty(1u);
constexpr uint32_t R2_MOD = static_cast<uint32_t>(
    (static_cast<uint64_t>(ONE_VAL) * static_cast<uint64_t>(ONE_VAL)) % kb31_t::MOD);

__device__ __forceinline__ kb31_t to_monty_fast(uint32_t x) {
    return kb31_t(x) * kb31_t(R2_MOD);
}

__device__ __forceinline__ kb31_t to_monty_bool(uint32_t cond) {
    return kb31_t(cond ? ONE_VAL : 0u);
}

__device__ __forceinline__ void write_zero_cols(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t num_cols,
    size_t row) {
    for (size_t c = 0; c < num_cols; ++c) {
        trace[c * height + row] = kb31_t(0u);
    }
}

__device__ __forceinline__ void write_word(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t w) {
    trace[(col_base + 0u) * height + row] = to_monty_fast(static_cast<uint32_t>(w & 0xFFFFu));
    trace[(col_base + 1u) * height + row] =
        to_monty_fast(static_cast<uint32_t>((w >> 16) & 0xFFFFu));
    trace[(col_base + 2u) * height + row] =
        to_monty_fast(static_cast<uint32_t>((w >> 32) & 0xFFFFu));
    trace[(col_base + 3u) * height + row] = to_monty_fast(static_cast<uint32_t>(w >> 48));
}

// Writes CPUState<kb31_t> (6 columns): clk_high, clk_16_24, clk_0_16, pc[0..3].
__device__ __forceinline__ void write_cpu_state(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t clk,
    uint64_t pc) {
    trace[(col_base + 0u) * height + row] = to_monty_fast(static_cast<uint32_t>(clk >> 24));
    trace[(col_base + 1u) * height + row] =
        to_monty_fast(static_cast<uint32_t>((clk >> 16) & 0xFFu));
    trace[(col_base + 2u) * height + row] = to_monty_fast(static_cast<uint32_t>(clk & 0xFFFFu));
    trace[(col_base + 3u) * height + row] = to_monty_fast(static_cast<uint32_t>(pc & 0xFFFFu));
    trace[(col_base + 4u) * height + row] =
        to_monty_fast(static_cast<uint32_t>((pc >> 16) & 0xFFFFu));
    trace[(col_base + 5u) * height + row] =
        to_monty_fast(static_cast<uint32_t>((pc >> 32) & 0xFFFFu));
}

// Writes RegisterAccessCols<kb31_t> (6 columns): prev_value[0..4], prev_low, diff_low_limb.
// `ts_packed` packs: low32 = old_timestamp (24-bit), high32 = diff_low_limb (16-bit).
__device__ __forceinline__ void write_reg_access(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t prev_value,
    uint64_t ts_packed) {
    write_word(trace, height, col_base, row, prev_value);
    trace[(col_base + 4u) * height + row] = to_monty_fast(static_cast<uint32_t>(ts_packed));
    trace[(col_base + 5u) * height + row] = to_monty_fast(static_cast<uint32_t>(ts_packed >> 32));
}

// Writes MemoryAccessCols<kb31_t> (9 columns):
//   prev_value[0..4], prev_high, prev_low, compare_low, diff_low_limb, diff_high_limb.
__device__ __forceinline__ void write_mem_access(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t prev_value,
    uint64_t prev_ts,
    uint64_t cur_ts) {
    write_word(trace, height, col_base, row, prev_value);
    const uint32_t prev_high = static_cast<uint32_t>(prev_ts >> 24);
    const uint32_t prev_low = static_cast<uint32_t>(prev_ts & 0xFFFFFFu);
    const uint32_t cur_high = static_cast<uint32_t>(cur_ts >> 24);
    const uint32_t cur_low = static_cast<uint32_t>(cur_ts & 0xFFFFFFu);
    const bool use_low = (prev_high == cur_high);
    const uint32_t diff_minus_one =
        use_low ? (cur_low - prev_low - 1u) : (cur_high - prev_high - 1u);

    trace[(col_base + 4u) * height + row] = to_monty_fast(prev_high);
    trace[(col_base + 5u) * height + row] = to_monty_fast(prev_low);
    trace[(col_base + 6u) * height + row] = to_monty_bool(use_low ? 1u : 0u);
    trace[(col_base + 7u) * height + row] = to_monty_fast(diff_minus_one & 0xFFFFu);
    trace[(col_base + 8u) * height + row] = to_monty_fast(diff_minus_one >> 16);
}

// Writes ITypeReader<kb31_t> (19 columns):
//   0: op_a, 1..6: op_a_memory, 7: op_a_0, 8: op_b, 9..14: op_b_memory, 15..18: op_c_imm.
__device__ __forceinline__ void write_i_type(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint32_t op_a,
    uint64_t a_prev_value,
    uint64_t a_ts_packed,
    uint32_t op_b,
    uint64_t b_prev_value,
    uint64_t b_ts_packed,
    uint64_t c_imm) {
    trace[(col_base + 0u) * height + row] = to_monty_fast(op_a);
    write_reg_access(trace, height, col_base + 1u, row, a_prev_value, a_ts_packed);
    trace[(col_base + 7u) * height + row] = to_monty_bool(op_a == 0u ? 1u : 0u);
    trace[(col_base + 8u) * height + row] = to_monty_fast(op_b);
    write_reg_access(trace, height, col_base + 9u, row, b_prev_value, b_ts_packed);
    write_word(trace, height, col_base + 15u, row, c_imm);
}

// Writes RTypeReader<kb31_t> (21 columns):
//   0: op_a, 1..6: op_a_memory, 7: op_a_0, 8: op_b, 9..14: op_b_memory, 15: op_c, 16..21: op_c_memory.
__device__ __forceinline__ void write_r_type(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint32_t op_a,
    uint64_t a_prev_value,
    uint64_t a_ts_packed,
    uint32_t op_b,
    uint64_t b_prev_value,
    uint64_t b_ts_packed,
    uint32_t op_c,
    uint64_t c_prev_value,
    uint64_t c_ts_packed) {
    trace[(col_base + 0u) * height + row] = to_monty_fast(op_a);
    write_reg_access(trace, height, col_base + 1u, row, a_prev_value, a_ts_packed);
    trace[(col_base + 7u) * height + row] = to_monty_bool(op_a == 0u ? 1u : 0u);
    trace[(col_base + 8u) * height + row] = to_monty_fast(op_b);
    write_reg_access(trace, height, col_base + 9u, row, b_prev_value, b_ts_packed);
    trace[(col_base + 15u) * height + row] = to_monty_fast(op_c);
    write_reg_access(trace, height, col_base + 16u, row, c_prev_value, c_ts_packed);
}

// Writes ALUTypeReader<kb31_t> (26 columns):
//   0: op_a, 1..6: op_a_memory, 7: op_a_0, 8: op_b, 9..14: op_b_memory,
//   15..18: op_c, 19..24: op_c_memory, 25: imm_c.
__device__ __forceinline__ void write_alu_type(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint32_t op_a,
    uint64_t a_prev_value,
    uint64_t a_ts_packed,
    uint32_t op_b,
    uint64_t b_prev_value,
    uint64_t b_ts_packed,
    uint64_t op_c,
    uint64_t c_prev_value,
    uint64_t c_ts_packed,
    uint32_t imm_c) {
    trace[(col_base + 0u) * height + row] = to_monty_fast(op_a);
    write_reg_access(trace, height, col_base + 1u, row, a_prev_value, a_ts_packed);
    trace[(col_base + 7u) * height + row] = to_monty_bool(op_a == 0u ? 1u : 0u);
    trace[(col_base + 8u) * height + row] = to_monty_fast(op_b);
    write_reg_access(trace, height, col_base + 9u, row, b_prev_value, b_ts_packed);
    write_word(trace, height, col_base + 15u, row, op_c);
    write_reg_access(trace, height, col_base + 19u, row, c_prev_value, c_ts_packed);
    trace[(col_base + 25u) * height + row] = to_monty_bool(imm_c);
}

// Writes AddressOperation<kb31_t> (4 columns): addr[0..3], top_two_limb_inv.
__device__ __forceinline__ void write_address_op(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t addr) {
    const uint32_t a0 = static_cast<uint32_t>(addr & 0xFFFFu);
    const uint32_t a1 = static_cast<uint32_t>((addr >> 16) & 0xFFFFu);
    const uint32_t a2 = static_cast<uint32_t>((addr >> 32) & 0xFFFFu);
    trace[(col_base + 0u) * height + row] = to_monty_fast(a0);
    trace[(col_base + 1u) * height + row] = to_monty_fast(a1);
    trace[(col_base + 2u) * height + row] = to_monty_fast(a2);
    trace[(col_base + 3u) * height + row] = to_monty_fast(a1 + a2).reciprocal();
}

} // namespace riscv_tracegen
