#include "sp1-gpu-cbindgen.hpp"
#include "tracegen/riscv_common.cuh"

#include <stdint.h>

namespace riscv_core_ops {

using namespace riscv_tracegen;

// Must match Rust `#[repr(C)]` structs in `sp1-gpu/crates/tracegen/src/riscv/core_ops.rs`.

struct RiscvAddiGpuEvent {
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_imm;
    uint64_t pc_flags;
    uint64_t ts0;
    uint64_t ts1;
};

struct RiscvAddGpuEvent {
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_prev_value;
    uint64_t pc_flags;
    uint64_t ts0;
    uint64_t ts1;
    uint64_t ts2;
};

struct RiscvBitwiseGpuEvent {
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_word;
    uint64_t pc_flags;
    uint64_t ts0;
    uint64_t ts1;
    uint64_t ts2;
};

struct RiscvBranchGpuEvent {
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_imm;
    uint64_t pc_flags;
    uint64_t ts0;
    uint64_t ts1;
};

struct RiscvLoadStoreDoubleGpuEvent {
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t mem_prev_value;
    uint64_t pc_flags;
    uint64_t ts0;
    uint64_t ts1;
    uint64_t mem_ts_imm;
};

struct RiscvLoadByteGpuEvent {
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t mem_prev_value;
    uint64_t pc_flags;
    uint64_t ts0;
    uint64_t ts1;
    uint64_t mem_ts_imm;
};

struct RiscvStoreByteGpuEvent {
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t mem_prev_value;
    uint64_t pc_flags;
    uint64_t ts0;
    uint64_t ts1;
    uint64_t mem_ts_imm;
};

__device__ __forceinline__ uint64_t unpack_pc(uint64_t pc_flags) {
    return pc_flags & 0x0000FFFFFFFFFFFFULL;
}

__device__ __forceinline__ uint32_t unpack_flags16(uint64_t pc_flags) {
    return static_cast<uint32_t>(pc_flags >> 48);
}

__device__ __forceinline__ uint64_t unpack_clk(uint64_t ts0) {
    return ts0 & 0x0000FFFFFFFFFFFFULL;
}

__device__ __forceinline__ uint64_t unpack_a_ts(uint64_t ts0, uint64_t ts1) {
    const uint64_t a_prev_low = ts1 & 0x00FFFFFFULL;
    const uint64_t a_diff = ts0 >> 48;
    return a_prev_low | (a_diff << 32);
}

__device__ __forceinline__ uint64_t unpack_b_ts(uint64_t ts1) {
    const uint64_t b_prev_low = (ts1 >> 24) & 0x00FFFFFFULL;
    const uint64_t b_diff = ts1 >> 48;
    return b_prev_low | (b_diff << 32);
}

__device__ __forceinline__ uint64_t unpack_c_ts(uint64_t ts2) {
    const uint64_t c_prev_low = ts2 & 0x00FFFFFFULL;
    const uint64_t c_diff = (ts2 >> 24) & 0xFFFFULL;
    return c_prev_low | (c_diff << 32);
}

__device__ __forceinline__ uint64_t unpack_mem_prev_ts(uint64_t mem_ts_imm) {
    return mem_ts_imm & 0x0000FFFFFFFFFFFFULL;
}

__device__ __forceinline__ uint64_t unpack_imm16(uint64_t mem_ts_imm) {
    const int16_t imm16 = static_cast<int16_t>(static_cast<uint16_t>(mem_ts_imm >> 48));
    return static_cast<uint64_t>(static_cast<int64_t>(imm16));
}

__device__ __forceinline__ uint32_t unpack_op_tag(uint64_t ts2) {
    return static_cast<uint32_t>(ts2 >> 45) & 7u;
}

// Writes LtOperationSigned<kb31_t> (10 columns):
//   0: bit, 1..4: u16_flags, 5: not_eq_inv, 6..7: comparison_limbs, 8: b_msb, 9: c_msb.
__device__ __forceinline__ void write_lt_signed(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t b,
    uint64_t c,
    bool is_signed) {
    const uint64_t sign_mask = is_signed ? (1ULL << 63) : 0ULL;
    const uint64_t b_comp = b ^ sign_mask;
    const uint64_t c_comp = c ^ sign_mask;
    trace[col_base * height + row] = to_monty_bool(b_comp < c_comp);

    uint32_t flags_mask = 0u;
    uint32_t comp_b = 0u;
    uint32_t comp_c = 0u;
    kb31_t not_eq_inv = kb31_t(0u);
    for (int i = 3; i >= 0; --i) {
        const uint32_t bl = static_cast<uint32_t>((b_comp >> (i * 16)) & 0xFFFFu);
        const uint32_t cl = static_cast<uint32_t>((c_comp >> (i * 16)) & 0xFFFFu);
        if (bl != cl) {
            flags_mask = 1u << static_cast<uint32_t>(i);
            comp_b = bl;
            comp_c = cl;
            not_eq_inv = (to_monty_fast(bl) - to_monty_fast(cl)).reciprocal();
            break;
        }
    }
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        trace[(col_base + 1u + i) * height + row] = to_monty_bool((flags_mask >> i) & 1u);
    }
    trace[(col_base + 5u) * height + row] = not_eq_inv;
    trace[(col_base + 6u) * height + row] = to_monty_fast(comp_b);
    trace[(col_base + 7u) * height + row] = to_monty_fast(comp_c);
    trace[(col_base + 8u) * height + row] =
        to_monty_bool(is_signed ? static_cast<uint32_t>(b >> 63) : 0u);
    trace[(col_base + 9u) * height + row] =
        to_monty_bool(is_signed ? static_cast<uint32_t>(c >> 63) : 0u);
}

// Writes CPUState and RTypeReader (columns 0..28), and returns `is_trusted`.
__device__ __forceinline__ uint32_t write_r_type_row(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t row,
    const RiscvAddGpuEvent& ev) {
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    write_cpu_state(trace, height, 0u, row, unpack_clk(ev.ts0), unpack_pc(ev.pc_flags));
    write_r_type(
        trace, height, 6u, row, flags & 0x1Fu, ev.a_prev_value, unpack_a_ts(ev.ts0, ev.ts1),
        (flags >> 5) & 0x1Fu, ev.b_prev_value, unpack_b_ts(ev.ts1), (flags >> 11) & 0x1Fu,
        ev.c_prev_value, unpack_c_ts(ev.ts2));
    return (flags >> 10) & 1u;
}

// Writes CPUState and ALUTypeReader (columns 0..32), and returns `is_trusted`.
__device__ __forceinline__ uint32_t write_alu_type_row(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t row,
    const RiscvBitwiseGpuEvent& ev) {
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t imm_c = (flags >> 11) & 1u;
    write_cpu_state(trace, height, 0u, row, unpack_clk(ev.ts0), unpack_pc(ev.pc_flags));
    write_alu_type(
        trace, height, 6u, row, flags & 0x1Fu, ev.a_prev_value, unpack_a_ts(ev.ts0, ev.ts1),
        (flags >> 5) & 0x1Fu, ev.b_prev_value, unpack_b_ts(ev.ts1),
        imm_c ? ev.c_word : ((ev.ts2 >> 40) & 0x1Fu), ev.c_word,
        imm_c ? 0ULL : unpack_c_ts(ev.ts2), imm_c);
    return (flags >> 10) & 1u;
}

__global__ void riscv_addi_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvAddiGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t num_cols = is_user_mode ? 31u : 30u;
    if (row >= nb_events) {
        write_zero_cols(trace, height, num_cols, row);
        return;
    }

    const RiscvAddiGpuEvent ev = events[row];
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t op_a = flags & 0x1Fu;
    const uint32_t op_b = (flags >> 5) & 0x1Fu;
    const uint32_t is_trusted = (flags >> 10) & 1u;
    const uint64_t clk = unpack_clk(ev.ts0);
    const uint64_t pc = unpack_pc(ev.pc_flags);
    const uint64_t a_ts = unpack_a_ts(ev.ts0, ev.ts1);
    const uint64_t b_ts = unpack_b_ts(ev.ts1);

    write_cpu_state(trace, height, 0u, row, clk, pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, a_ts, op_b, ev.b_prev_value, b_ts,
        ev.c_imm);
    write_word(trace, height, 25u, row, ev.b_prev_value + ev.c_imm);
    trace[29u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[30u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_add_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvAddGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t num_cols = is_user_mode ? 34u : 33u;
    if (row >= nb_events) {
        write_zero_cols(trace, height, num_cols, row);
        return;
    }

    const RiscvAddGpuEvent ev = events[row];
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t op_a = flags & 0x1Fu;
    const uint32_t op_b = (flags >> 5) & 0x1Fu;
    const uint32_t is_trusted = (flags >> 10) & 1u;
    const uint32_t op_c = (flags >> 11) & 0x1Fu;
    const uint64_t clk = unpack_clk(ev.ts0);
    const uint64_t pc = unpack_pc(ev.pc_flags);
    const uint64_t a_ts = unpack_a_ts(ev.ts0, ev.ts1);
    const uint64_t b_ts = unpack_b_ts(ev.ts1);
    const uint64_t c_ts = unpack_c_ts(ev.ts2);

    write_cpu_state(trace, height, 0u, row, clk, pc);
    write_r_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, a_ts, op_b, ev.b_prev_value, b_ts, op_c,
        ev.c_prev_value, c_ts);
    write_word(trace, height, 28u, row, ev.b_prev_value + ev.c_prev_value);
    trace[32u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[33u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_bitwise_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvBitwiseGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t num_cols = is_user_mode ? 52u : 51u;
    if (row >= nb_events) {
        write_zero_cols(trace, height, num_cols, row);
        return;
    }

    const RiscvBitwiseGpuEvent ev = events[row];
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t op_a = flags & 0x1Fu;
    const uint32_t op_b = (flags >> 5) & 0x1Fu;
    const uint32_t is_trusted = (flags >> 10) & 1u;
    const uint32_t imm_c = (flags >> 11) & 1u;
    const uint32_t op_tag = unpack_op_tag(ev.ts2);
    const uint64_t clk = unpack_clk(ev.ts0);
    const uint64_t pc = unpack_pc(ev.pc_flags);
    const uint64_t a_ts = unpack_a_ts(ev.ts0, ev.ts1);
    const uint64_t b_ts = unpack_b_ts(ev.ts1);
    const uint64_t op_c_word = imm_c ? ev.c_word : static_cast<uint64_t>((ev.ts2 >> 40) & 0x1Fu);
    const uint64_t c_ts = imm_c ? 0ULL : unpack_c_ts(ev.ts2);

    write_cpu_state(trace, height, 0u, row, clk, pc);
    write_alu_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, a_ts, op_b, ev.b_prev_value, b_ts,
        op_c_word, ev.c_word, c_ts, imm_c);

    // b_low_bytes[0..4] (cols 32..35) and c_low_bytes[0..4] (cols 36..39).
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        trace[(32u + i) * height + row] =
            to_monty_fast(static_cast<uint32_t>((ev.b_prev_value >> (i * 16u)) & 0xFFu));
        trace[(36u + i) * height + row] =
            to_monty_fast(static_cast<uint32_t>((ev.c_word >> (i * 16u)) & 0xFFu));
    }

    // bitwise_operation.result[0..8] (cols 40..47).
    const uint64_t res_a = (op_tag == 0u) ? (ev.b_prev_value ^ ev.c_word)
                                          : ((op_tag == 1u) ? (ev.b_prev_value | ev.c_word)
                                                            : (ev.b_prev_value & ev.c_word));
    const uint32_t res_lo = static_cast<uint32_t>(res_a);
    const uint32_t res_hi = static_cast<uint32_t>(res_a >> 32);
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        trace[(40u + i) * height + row] = to_monty_fast((res_lo >> (i * 8u)) & 0xFFu);
        trace[(44u + i) * height + row] = to_monty_fast((res_hi >> (i * 8u)) & 0xFFu);
    }

    trace[48u * height + row] = to_monty_bool(op_tag == 0u);
    trace[49u * height + row] = to_monty_bool(op_tag == 1u);
    trace[50u * height + row] = to_monty_bool(op_tag == 2u);
    if (is_user_mode) {
        trace[51u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_branch_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvBranchGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t num_cols = is_user_mode ? 46u : 45u;
    if (row >= nb_events) {
        write_zero_cols(trace, height, num_cols, row);
        return;
    }

    const RiscvBranchGpuEvent ev = events[row];
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t op_a = flags & 0x1Fu;
    const uint32_t op_b = (flags >> 5) & 0x1Fu;
    const uint32_t is_trusted = (flags >> 10) & 1u;
    const uint32_t op_tag = (flags >> 11) & 7u;
    const uint64_t clk = unpack_clk(ev.ts0);
    const uint64_t pc = unpack_pc(ev.pc_flags);
    const uint64_t a_ts = unpack_a_ts(ev.ts0, ev.ts1);
    const uint64_t b_ts = unpack_b_ts(ev.ts1);

    write_cpu_state(trace, height, 0u, row, clk, pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, a_ts, op_b, ev.b_prev_value, b_ts,
        ev.c_imm);

    const bool use_signed = (op_tag == 2u) || (op_tag == 3u);
    const uint64_t sign_mask = use_signed ? (1ULL << 63) : 0ULL;
    const bool a_eq_b = (ev.a_prev_value == ev.b_prev_value);
    const bool a_lt_b = (ev.a_prev_value ^ sign_mask) < (ev.b_prev_value ^ sign_mask);

    bool branching = false;
    if (op_tag == 0u) {
        branching = a_eq_b;
    } else if (op_tag == 1u) {
        branching = !a_eq_b;
    } else if (op_tag == 2u || op_tag == 4u) {
        branching = a_lt_b;
    } else {
        branching = !a_lt_b;
    }
    const uint64_t next_pc = branching ? (pc + ev.c_imm) : (pc + 4ULL);

    // next_pc[0..3] (cols 25..27)
    trace[25u * height + row] = to_monty_fast(static_cast<uint32_t>(next_pc & 0xFFFFu));
    trace[26u * height + row] = to_monty_fast(static_cast<uint32_t>((next_pc >> 16) & 0xFFFFu));
    trace[27u * height + row] = to_monty_fast(static_cast<uint32_t>((next_pc >> 32) & 0xFFFFu));

    // is_beq..is_bgeu (cols 28..33)
#pragma unroll
    for (uint32_t i = 0; i < 6u; ++i) {
        trace[(28u + i) * height + row] = to_monty_bool(op_tag == i);
    }

    trace[34u * height + row] = to_monty_bool(branching ? 1u : 0u);

    write_lt_signed(trace, height, 35u, row, ev.a_prev_value, ev.b_prev_value, use_signed);

    if (is_user_mode) {
        trace[45u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_load_store_double_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvLoadStoreDoubleGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t num_cols = is_user_mode ? 40u : 39u;
    if (row >= nb_events) {
        write_zero_cols(trace, height, num_cols, row);
        return;
    }

    const RiscvLoadStoreDoubleGpuEvent ev = events[row];
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t op_a = flags & 0x1Fu;
    const uint32_t op_b = (flags >> 5) & 0x1Fu;
    const uint32_t is_trusted = (flags >> 10) & 1u;
    const uint64_t clk = unpack_clk(ev.ts0);
    const uint64_t pc = unpack_pc(ev.pc_flags);
    const uint64_t a_ts = unpack_a_ts(ev.ts0, ev.ts1);
    const uint64_t b_ts = unpack_b_ts(ev.ts1);
    const uint64_t mem_prev_ts = unpack_mem_prev_ts(ev.mem_ts_imm);
    const uint64_t c_imm = unpack_imm16(ev.mem_ts_imm);
    const uint64_t addr = ev.b_prev_value + c_imm;

    write_cpu_state(trace, height, 0u, row, clk, pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, a_ts, op_b, ev.b_prev_value, b_ts, c_imm);
    write_address_op(trace, height, 25u, row, addr);
    write_mem_access(trace, height, 29u, row, ev.mem_prev_value, mem_prev_ts, clk + 1ULL);
    trace[38u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[39u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_load_byte_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvLoadByteGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t num_cols = is_user_mode ? 48u : 47u;
    if (row >= nb_events) {
        write_zero_cols(trace, height, num_cols, row);
        return;
    }

    const RiscvLoadByteGpuEvent ev = events[row];
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t op_a = flags & 0x1Fu;
    const uint32_t op_b = (flags >> 5) & 0x1Fu;
    const uint32_t is_trusted = (flags >> 10) & 1u;
    const uint32_t is_lb = (flags >> 11) & 1u;
    const uint64_t clk = unpack_clk(ev.ts0);
    const uint64_t pc = unpack_pc(ev.pc_flags);
    const uint64_t a_ts = unpack_a_ts(ev.ts0, ev.ts1);
    const uint64_t b_ts = unpack_b_ts(ev.ts1);
    const uint64_t mem_prev_ts = unpack_mem_prev_ts(ev.mem_ts_imm);
    const uint64_t c_imm = unpack_imm16(ev.mem_ts_imm);
    const uint64_t addr = ev.b_prev_value + c_imm;

    write_cpu_state(trace, height, 0u, row, clk, pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, a_ts, op_b, ev.b_prev_value, b_ts, c_imm);
    write_address_op(trace, height, 25u, row, addr);
    write_mem_access(trace, height, 29u, row, ev.mem_prev_value, mem_prev_ts, clk + 1ULL);

    const uint32_t bit0 = static_cast<uint32_t>(addr & 1u);
    const uint32_t bit1 = static_cast<uint32_t>((addr >> 1) & 1u);
    const uint32_t bit2 = static_cast<uint32_t>((addr >> 2) & 1u);
    trace[38u * height + row] = to_monty_bool(bit0);
    trace[39u * height + row] = to_monty_bool(bit1);
    trace[40u * height + row] = to_monty_bool(bit2);

    const uint32_t limb_idx = (bit2 << 1) | bit1;
    const uint32_t limb = static_cast<uint32_t>((ev.mem_prev_value >> (limb_idx * 16u)) & 0xFFFFu);
    const uint32_t limb_lo = limb & 0xFFu;
    const uint32_t byte_val = bit0 ? (limb >> 8) : limb_lo;

    trace[41u * height + row] = to_monty_fast(limb);
    trace[42u * height + row] = to_monty_fast(limb_lo);
    trace[43u * height + row] = to_monty_fast(byte_val);
    trace[44u * height + row] = to_monty_bool(is_lb ? (byte_val >> 7) : 0u);
    trace[45u * height + row] = to_monty_bool(is_lb);
    trace[46u * height + row] = to_monty_bool(is_lb ^ 1u);
    if (is_user_mode) {
        trace[47u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_store_byte_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvStoreByteGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t num_cols = is_user_mode ? 51u : 50u;
    if (row >= nb_events) {
        write_zero_cols(trace, height, num_cols, row);
        return;
    }

    const RiscvStoreByteGpuEvent ev = events[row];
    const uint32_t flags = unpack_flags16(ev.pc_flags);
    const uint32_t op_a = flags & 0x1Fu;
    const uint32_t op_b = (flags >> 5) & 0x1Fu;
    const uint32_t is_trusted = (flags >> 10) & 1u;
    const uint32_t reg_low_byte = static_cast<uint32_t>(ev.a_prev_value & 0xFFu);
    const uint64_t clk = unpack_clk(ev.ts0);
    const uint64_t pc = unpack_pc(ev.pc_flags);
    const uint64_t a_ts = unpack_a_ts(ev.ts0, ev.ts1);
    const uint64_t b_ts = unpack_b_ts(ev.ts1);
    const uint64_t mem_prev_ts = unpack_mem_prev_ts(ev.mem_ts_imm);
    const uint64_t c_imm = unpack_imm16(ev.mem_ts_imm);
    const uint64_t addr = ev.b_prev_value + c_imm;

    write_cpu_state(trace, height, 0u, row, clk, pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, a_ts, op_b, ev.b_prev_value, b_ts, c_imm);
    write_address_op(trace, height, 25u, row, addr);
    write_mem_access(trace, height, 29u, row, ev.mem_prev_value, mem_prev_ts, clk + 1ULL);

    const uint32_t bit0 = static_cast<uint32_t>(addr & 1u);
    const uint32_t bit1 = static_cast<uint32_t>((addr >> 1) & 1u);
    const uint32_t bit2 = static_cast<uint32_t>((addr >> 2) & 1u);
    trace[38u * height + row] = to_monty_bool(bit0);
    trace[39u * height + row] = to_monty_bool(bit1);
    trace[40u * height + row] = to_monty_bool(bit2);

    const uint32_t limb_idx = (bit2 << 1) | bit1;
    const uint32_t limb = static_cast<uint32_t>((ev.mem_prev_value >> (limb_idx * 16u)) & 0xFFFFu);
    const uint32_t limb_lo = limb & 0xFFu;

    const kb31_t f_limb = to_monty_fast(limb);
    const kb31_t f_limb_lo = to_monty_fast(limb_lo);
    const kb31_t f_reg_lo = to_monty_fast(reg_low_byte);
    const kb31_t increment =
        bit0 ? (to_monty_fast(reg_low_byte << 8) - f_limb + f_limb_lo) : (f_reg_lo - f_limb_lo);

    const uint32_t shift = static_cast<uint32_t>(addr & 7u) * 8u;
    const uint64_t mem_val = (ev.mem_prev_value & ~(0xFFULL << shift)) |
                             (static_cast<uint64_t>(reg_low_byte) << shift);

    trace[41u * height + row] = f_limb;
    trace[42u * height + row] = f_limb_lo;
    trace[43u * height + row] = f_reg_lo;
    trace[44u * height + row] = increment;
    write_word(trace, height, 45u, row, mem_val);
    trace[49u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[50u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_sub_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvAddGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    if (row >= nb_events) {
        write_zero_cols(trace, height, is_user_mode ? 34u : 33u, row);
        return;
    }

    const RiscvAddGpuEvent ev = events[row];
    const uint32_t is_trusted = write_r_type_row(trace, height, row, ev);
    write_word(trace, height, 28u, row, ev.b_prev_value - ev.c_prev_value);
    trace[32u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[33u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_addw_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvBitwiseGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    if (row >= nb_events) {
        write_zero_cols(trace, height, is_user_mode ? 37u : 36u, row);
        return;
    }

    const RiscvBitwiseGpuEvent ev = events[row];
    const uint32_t is_trusted = write_alu_type_row(trace, height, row, ev);
    const uint32_t value =
        static_cast<uint32_t>(ev.b_prev_value) + static_cast<uint32_t>(ev.c_word);
    trace[32u * height + row] = to_monty_fast(value & 0xFFFFu);
    trace[33u * height + row] = to_monty_fast(value >> 16);
    trace[34u * height + row] = to_monty_bool(value >> 31);
    trace[35u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[36u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_lt_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvBitwiseGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    if (row >= nb_events) {
        write_zero_cols(trace, height, is_user_mode ? 45u : 44u, row);
        return;
    }

    const RiscvBitwiseGpuEvent ev = events[row];
    const uint32_t is_trusted = write_alu_type_row(trace, height, row, ev);
    const bool is_slt = unpack_op_tag(ev.ts2) == 0u;
    trace[32u * height + row] = to_monty_bool(is_slt);
    trace[33u * height + row] = to_monty_bool(!is_slt);
    write_lt_signed(trace, height, 34u, row, ev.b_prev_value, ev.c_word, is_slt);
    if (is_user_mode) {
        trace[44u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_mul_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvAddGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    if (row >= nb_events) {
        write_zero_cols(trace, height, is_user_mode ? 83u : 82u, row);
        return;
    }

    const RiscvAddGpuEvent ev = events[row];
    const uint32_t is_trusted = write_r_type_row(trace, height, row, ev);
    const uint64_t b = ev.b_prev_value;
    const uint64_t c = ev.c_prev_value;

    // MUL, MULH, MULHU, MULHSU, MULW
    const uint32_t op_tag = unpack_op_tag(ev.ts2);
    const bool is_mulw = op_tag == 4u;
    const uint32_t b_msb = static_cast<uint32_t>(b >> 63);
    const uint32_t c_msb = static_cast<uint32_t>(c >> 63);
    const uint32_t b_sign_extend = (op_tag == 1u || op_tag == 3u) ? b_msb : 0u;
    const uint32_t c_sign_extend = (op_tag == 1u) ? c_msb : 0u;

    const uint64_t lo = b * c;
    uint64_t a = lo;
    if (is_mulw) {
        a = static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(lo)));
    } else if (op_tag != 0u) {
        a = __umul64hi(b, c) - (b_sign_extend ? c : 0ULL) - (c_sign_extend ? b : 0ULL);
    }
    write_word(trace, height, 28u, row, a);

    // carry (cols 32..47) and product (cols 48..63)
    uint32_t carry = 0u;
#pragma unroll 1
    for (uint32_t k = 0; k < 16u; ++k) {
        uint32_t acc = carry;
#pragma unroll 1
        for (uint32_t i = 0; i <= k; ++i) {
            const uint32_t j = k - i;
            const uint32_t b_byte = i < 8u ? static_cast<uint32_t>(b >> (8u * i)) & 0xFFu
                                           : b_sign_extend * 0xFFu;
            const uint32_t c_byte = j < 8u ? static_cast<uint32_t>(c >> (8u * j)) & 0xFFu
                                           : c_sign_extend * 0xFFu;
            acc += b_byte * c_byte;
        }
        carry = acc >> 8;
        trace[(32u + k) * height + row] = to_monty_fast(carry);
        trace[(48u + k) * height + row] = to_monty_fast(acc & 0xFFu);
    }

    // b_lower_byte (cols 64..67) and c_lower_byte (cols 68..71)
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        trace[(64u + i) * height + row] =
            to_monty_fast(static_cast<uint32_t>(b >> (16u * i)) & 0xFFu);
        trace[(68u + i) * height + row] =
            to_monty_fast(static_cast<uint32_t>(c >> (16u * i)) & 0xFFu);
    }
    trace[72u * height + row] = to_monty_bool(b_msb);
    trace[73u * height + row] = to_monty_bool(c_msb);
    trace[74u * height + row] = to_monty_bool(is_mulw && ((lo >> 31) & 1u));
    trace[75u * height + row] = to_monty_bool(b_sign_extend);
    trace[76u * height + row] = to_monty_bool(c_sign_extend);
#pragma unroll
    for (uint32_t i = 0; i < 5u; ++i) {
        trace[(77u + i) * height + row] = to_monty_bool(op_tag == i);
    }
    if (is_user_mode) {
        trace[82u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_shift_left_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvBitwiseGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    if (row >= nb_events) {
        write_zero_cols(trace, height, is_user_mode ? 66u : 65u, row);
        trace[42u * height + row] = kb31_t(ONE_VAL);
        trace[43u * height + row] = kb31_t(ONE_VAL);
        trace[44u * height + row] = kb31_t(ONE_VAL);
        return;
    }

    const RiscvBitwiseGpuEvent ev = events[row];
    const uint32_t is_trusted = write_alu_type_row(trace, height, row, ev);
    const uint64_t b = ev.b_prev_value;
    const uint32_t c = static_cast<uint32_t>(ev.c_word) & 0xFFFFu;
    const bool is_sll = unpack_op_tag(ev.ts2) == 0u;

    const uint32_t word_result = static_cast<uint32_t>(b << (c & 31u));
    const uint64_t a =
        is_sll ? b << (c & 63u)
               : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(word_result)));
    write_word(trace, height, 32u, row, a);

    // c_bits (cols 36..41)
#pragma unroll
    for (uint32_t i = 0; i < 6u; ++i) {
        trace[(36u + i) * height + row] = to_monty_bool((c >> i) & 1u);
    }
    trace[42u * height + row] = to_monty_fast(1u << (c & 3u));
    trace[43u * height + row] = to_monty_fast(1u << (c & 7u));
    trace[44u * height + row] = to_monty_fast(1u << (c & 15u));

    // shift_u16 (45..48), lower_limb (49..52), higher_limb (53..56), limb_result (57..60)
    const uint32_t limb_shift = is_sll ? (c >> 4) & 3u : (c >> 4) & 1u;
    const uint32_t bit_shift = c & 15u;
    uint32_t prev_higher = 0u;
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t limb = static_cast<uint32_t>(b >> (16u * i)) & 0xFFFFu;
        const uint32_t lower = limb & ((1u << (16u - bit_shift)) - 1u);
        const uint32_t higher = limb >> (16u - bit_shift);
        trace[(45u + i) * height + row] = to_monty_bool(i == limb_shift);
        trace[(49u + i) * height + row] = to_monty_fast(lower);
        trace[(53u + i) * height + row] = to_monty_fast(higher);
        trace[(57u + i) * height + row] = to_monty_fast((lower << bit_shift) + prev_higher);
        prev_higher = higher;
    }

    trace[61u * height + row] = to_monty_bool(!is_sll && (word_result >> 31));
    trace[62u * height + row] = to_monty_bool(is_sll);
    trace[63u * height + row] = to_monty_bool(!is_sll);
    trace[64u * height + row] = to_monty_bool(!is_sll && ((ev.pc_flags >> 59) & 1u));
    if (is_user_mode) {
        trace[65u * height + row] = to_monty_bool(is_trusted);
    }
}

__global__ void riscv_shift_right_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const RiscvBitwiseGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t is_user_mode) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    if (row >= nb_events) {
        write_zero_cols(trace, height, is_user_mode ? 70u : 69u, row);
        trace[45u * height + row] = to_monty_fast(1u << 16);
        trace[46u * height + row] = to_monty_fast(1u << 8);
        trace[47u * height + row] = to_monty_fast(1u << 4);
        return;
    }

    const RiscvBitwiseGpuEvent ev = events[row];
    const uint32_t is_trusted = write_alu_type_row(trace, height, row, ev);
    const uint32_t c = static_cast<uint32_t>(ev.c_word) & 0xFFFFu;

    // SRL, SRA, SRLW, SRAW
    const uint32_t op_tag = unpack_op_tag(ev.ts2);
    const bool is_word = op_tag >= 2u;
    const bool is_arithmetic = (op_tag & 1u) != 0u;
    const uint64_t b = is_word ? ev.b_prev_value & 0xFFFFFFFFULL : ev.b_prev_value;

    uint64_t a;
    if (is_word) {
        const uint32_t word = static_cast<uint32_t>(b);
        const int32_t result = is_arithmetic ? static_cast<int32_t>(word) >> (c & 31u)
                                             : static_cast<int32_t>(word >> (c & 31u));
        a = static_cast<uint64_t>(static_cast<int64_t>(result));
    } else {
        a = is_arithmetic ? static_cast<uint64_t>(static_cast<int64_t>(b) >> (c & 63u))
                          : b >> (c & 63u);
    }
    write_word(trace, height, 32u, row, a);

    const uint32_t bit_shift = c & 15u;
    const uint32_t v_0123 = 1u << (16u - bit_shift);
    const uint32_t b_msb =
        is_arithmetic ? static_cast<uint32_t>(b >> (is_word ? 31u : 63u)) & 1u : 0u;
    trace[36u * height + row] = to_monty_bool(b_msb);
    trace[37u * height + row] = to_monty_bool(is_word && ((a >> 31) & 1u));

    // c_bits (cols 38..43)
#pragma unroll
    for (uint32_t i = 0; i < 6u; ++i) {
        trace[(38u + i) * height + row] = to_monty_bool((c >> i) & 1u);
    }
    trace[44u * height + row] = to_monty_fast(b_msb * v_0123);
    trace[45u * height + row] = to_monty_fast(v_0123);
    trace[46u * height + row] = to_monty_fast(1u << (8u - (c & 7u)));
    trace[47u * height + row] = to_monty_fast(1u << (4u - (c & 3u)));

    // lower_limb (48..51), higher_limb (52..55), limb_result (56..59), shift_u16 (60..63)
    const uint32_t limb_shift = is_word ? (c >> 4) & 1u : (c >> 4) & 3u;
    uint32_t next_lower = 0u;
#pragma unroll
    for (int i = 3; i >= 0; --i) {
        const uint32_t limb = static_cast<uint32_t>(b >> (16 * i)) & 0xFFFFu;
        const uint32_t lower = limb & ((1u << bit_shift) - 1u);
        const uint32_t higher = limb >> bit_shift;
        trace[(48u + i) * height + row] = to_monty_fast(lower);
        trace[(52u + i) * height + row] = to_monty_fast(higher);
        trace[(56u + i) * height + row] = to_monty_fast(higher + (next_lower << (16u - bit_shift)));
        trace[(60u + i) * height + row] = to_monty_bool(static_cast<uint32_t>(i) == limb_shift);
        next_lower = lower;
    }

#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        trace[(64u + i) * height + row] = to_monty_bool(op_tag == i);
    }
    trace[68u * height + row] = to_monty_bool(is_word && ((ev.pc_flags >> 59) & 1u));
    if (is_user_mode) {
        trace[69u * height + row] = to_monty_bool(is_trusted);
    }
}

} // namespace riscv_core_ops

namespace sp1_gpu_sys {

extern KernelPtr riscv_sub_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_sub_generate_trace_kernel_impl;
}

extern KernelPtr riscv_addw_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_addw_generate_trace_kernel_impl;
}

extern KernelPtr riscv_lt_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_lt_generate_trace_kernel_impl;
}

extern KernelPtr riscv_mul_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_mul_generate_trace_kernel_impl;
}

extern KernelPtr riscv_shift_left_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_shift_left_generate_trace_kernel_impl;
}

extern KernelPtr riscv_shift_right_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_shift_right_generate_trace_kernel_impl;
}

extern KernelPtr riscv_addi_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_addi_generate_trace_kernel_impl;
}

extern KernelPtr riscv_add_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_add_generate_trace_kernel_impl;
}

extern KernelPtr riscv_bitwise_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_bitwise_generate_trace_kernel_impl;
}

extern KernelPtr riscv_branch_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_branch_generate_trace_kernel_impl;
}

extern KernelPtr riscv_load_store_double_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_load_store_double_generate_trace_kernel_impl;
}

extern KernelPtr riscv_load_byte_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_load_byte_generate_trace_kernel_impl;
}

extern KernelPtr riscv_store_byte_generate_trace_kernel() {
    return (KernelPtr)riscv_core_ops::riscv_store_byte_generate_trace_kernel_impl;
}

} // namespace sp1_gpu_sys
