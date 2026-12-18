#include "sp1-gpu-cbindgen.hpp"
#include "tracegen/riscv_common.cuh"

#include <stdint.h>

namespace riscv_core_ops {

using namespace riscv_tracegen;

// Must match Rust `#[repr(C)]` structs in `sp1-gpu/crates/tracegen/src/riscv/core_ops.rs`.

struct RiscvAddiGpuEvent {
    uint64_t clk;
    uint64_t pc;
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_imm;
    uint64_t add_val;
    uint64_t a_ts_packed;
    uint64_t b_ts_packed;
    uint32_t op_b;
    uint32_t flags; // bits 0..7 = op_a, bit 8 = is_trusted
};

struct RiscvAddGpuEvent {
    uint64_t clk;
    uint64_t pc;
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_prev_value;
    uint64_t add_val;
    uint64_t a_ts_packed;
    uint64_t b_ts_packed;
    uint64_t c_ts_packed;
    uint32_t op_b;
    uint32_t op_c;
    uint32_t flags; // bits 0..7 = op_a, bit 8 = is_trusted
    uint32_t _pad;
};

struct RiscvBitwiseGpuEvent {
    uint64_t clk;
    uint64_t pc;
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t op_c_word;
    uint64_t c_prev_value;
    uint64_t res_a;
    uint64_t a_ts_packed;
    uint64_t b_ts_packed;
    uint64_t c_ts_packed;
    uint32_t b_low_bytes; // 4 packed low bytes of event.b limbs
    uint32_t c_low_bytes; // 4 packed low bytes of event.c limbs
    uint32_t op_b;
    uint32_t flags; // bits 0..7 = op_a, bit 8 = is_trusted, bit 9 = imm_c, bits 10..11 = opcode_tag
                    // (0=XOR, 1=OR, 2=AND)
};

struct RiscvBranchGpuEvent {
    uint64_t clk;
    uint64_t pc;
    uint64_t next_pc;
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_imm;
    uint64_t ev_a;
    uint64_t ev_b;
    uint64_t a_ts_packed;
    uint64_t b_ts_packed;
    uint32_t op_b;
    uint32_t flags; // bits 0..7 = op_a, bit 8 = is_trusted, bits 9..11 = opcode_tag
                    // (0=BEQ, 1=BNE, 2=BLT, 3=BGE, 4=BLTU, 5=BGEU)
};

struct RiscvLoadStoreDoubleGpuEvent {
    uint64_t clk;
    uint64_t pc;
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_imm;
    uint64_t mem_prev_value;
    uint64_t mem_prev_ts;
    uint64_t mem_cur_ts;
    uint64_t addr;
    uint64_t a_ts_packed;
    uint64_t b_ts_packed;
    uint32_t op_b;
    uint32_t flags; // bits 0..7 = op_a, bit 8 = is_trusted
};

struct RiscvLoadByteGpuEvent {
    uint64_t clk;
    uint64_t pc;
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_imm;
    uint64_t mem_prev_value;
    uint64_t mem_prev_ts;
    uint64_t mem_cur_ts;
    uint64_t addr;
    uint64_t mem_val;
    uint64_t a_ts_packed;
    uint64_t b_ts_packed;
    uint32_t op_b;
    uint32_t flags; // bits 0..7 = op_a, bit 8 = is_trusted, bit 9 = is_lb
};

struct RiscvStoreByteGpuEvent {
    uint64_t clk;
    uint64_t pc;
    uint64_t a_prev_value;
    uint64_t b_prev_value;
    uint64_t c_imm;
    uint64_t mem_prev_value;
    uint64_t mem_prev_ts;
    uint64_t mem_cur_ts;
    uint64_t addr;
    uint64_t mem_val;
    uint64_t a_ts_packed;
    uint64_t b_ts_packed;
    uint32_t op_b;
    uint32_t flags; // bits 0..7 = op_a, bit 8 = is_trusted, bits 16..23 = reg_low_byte (ev.a & 0xFF)
};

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
    const uint32_t op_a = ev.flags & 0xFFu;
    write_cpu_state(trace, height, 0u, row, ev.clk, ev.pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, ev.a_ts_packed, ev.op_b, ev.b_prev_value,
        ev.b_ts_packed, ev.c_imm);
    write_word(trace, height, 25u, row, ev.add_val);
    trace[29u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[30u * height + row] = to_monty_bool((ev.flags >> 8) & 1u);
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
    const uint32_t op_a = ev.flags & 0xFFu;
    write_cpu_state(trace, height, 0u, row, ev.clk, ev.pc);
    write_r_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, ev.a_ts_packed, ev.op_b, ev.b_prev_value,
        ev.b_ts_packed, ev.op_c, ev.c_prev_value, ev.c_ts_packed);
    write_word(trace, height, 28u, row, ev.add_val);
    trace[32u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[33u * height + row] = to_monty_bool((ev.flags >> 8) & 1u);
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
    const uint32_t op_a = ev.flags & 0xFFu;
    const uint32_t is_trusted = (ev.flags >> 8) & 1u;
    const uint32_t imm_c = (ev.flags >> 9) & 1u;
    const uint32_t op_tag = (ev.flags >> 10) & 3u;

    write_cpu_state(trace, height, 0u, row, ev.clk, ev.pc);
    write_alu_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, ev.a_ts_packed, ev.op_b, ev.b_prev_value,
        ev.b_ts_packed, ev.op_c_word, ev.c_prev_value, ev.c_ts_packed, imm_c);

    // b_low_bytes[0..4] (cols 32..35) and c_low_bytes[0..4] (cols 36..39).
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        trace[(32u + i) * height + row] = to_monty_fast((ev.b_low_bytes >> (i * 8u)) & 0xFFu);
        trace[(36u + i) * height + row] = to_monty_fast((ev.c_low_bytes >> (i * 8u)) & 0xFFu);
    }

    // bitwise_operation.result[0..8] (cols 40..47).
    const uint32_t res_lo = static_cast<uint32_t>(ev.res_a);
    const uint32_t res_hi = static_cast<uint32_t>(ev.res_a >> 32);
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
    const uint32_t op_a = ev.flags & 0xFFu;
    const uint32_t is_trusted = (ev.flags >> 8) & 1u;
    const uint32_t op_tag = (ev.flags >> 9) & 7u;

    write_cpu_state(trace, height, 0u, row, ev.clk, ev.pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, ev.a_ts_packed, ev.op_b, ev.b_prev_value,
        ev.b_ts_packed, ev.c_imm);

    // next_pc[0..3] (cols 25..27)
    trace[25u * height + row] = to_monty_fast(static_cast<uint32_t>(ev.next_pc & 0xFFFFu));
    trace[26u * height + row] = to_monty_fast(static_cast<uint32_t>((ev.next_pc >> 16) & 0xFFFFu));
    trace[27u * height + row] = to_monty_fast(static_cast<uint32_t>((ev.next_pc >> 32) & 0xFFFFu));

    // is_beq..is_bgeu (cols 28..33)
#pragma unroll
    for (uint32_t i = 0; i < 6u; ++i) {
        trace[(28u + i) * height + row] = to_monty_bool(op_tag == i);
    }

    const bool use_signed = (op_tag == 2u) || (op_tag == 3u);
    const uint64_t sign_mask = use_signed ? (1ULL << 63) : 0ULL;
    const uint64_t b_comp = ev.ev_a ^ sign_mask;
    const uint64_t c_comp = ev.ev_b ^ sign_mask;
    const bool a_eq_b = (ev.ev_a == ev.ev_b);
    const bool a_lt_b = (b_comp < c_comp);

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
    trace[34u * height + row] = to_monty_bool(branching ? 1u : 0u);

    // LtOperationSigned:
    //   35: bit
    //   36..39: u16_flags[0..4]
    //   40: not_eq_inv
    //   41..42: comparison_limbs[0..2]
    //   43: b_msb
    //   44: c_msb
    trace[35u * height + row] = to_monty_bool(a_lt_b ? 1u : 0u);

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
        trace[(36u + i) * height + row] = to_monty_bool((flags_mask >> i) & 1u);
    }
    trace[40u * height + row] = not_eq_inv;
    trace[41u * height + row] = to_monty_fast(comp_b);
    trace[42u * height + row] = to_monty_fast(comp_c);
    trace[43u * height + row] = to_monty_bool(use_signed ? static_cast<uint32_t>(ev.ev_a >> 63) : 0u);
    trace[44u * height + row] = to_monty_bool(use_signed ? static_cast<uint32_t>(ev.ev_b >> 63) : 0u);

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
    const uint32_t op_a = ev.flags & 0xFFu;
    const uint32_t is_trusted = (ev.flags >> 8) & 1u;

    write_cpu_state(trace, height, 0u, row, ev.clk, ev.pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, ev.a_ts_packed, ev.op_b, ev.b_prev_value,
        ev.b_ts_packed, ev.c_imm);
    write_address_op(trace, height, 25u, row, ev.addr);
    write_mem_access(trace, height, 29u, row, ev.mem_prev_value, ev.mem_prev_ts, ev.mem_cur_ts);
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
    const uint32_t op_a = ev.flags & 0xFFu;
    const uint32_t is_trusted = (ev.flags >> 8) & 1u;
    const uint32_t is_lb = (ev.flags >> 9) & 1u;

    write_cpu_state(trace, height, 0u, row, ev.clk, ev.pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, ev.a_ts_packed, ev.op_b, ev.b_prev_value,
        ev.b_ts_packed, ev.c_imm);
    write_address_op(trace, height, 25u, row, ev.addr);
    write_mem_access(trace, height, 29u, row, ev.mem_prev_value, ev.mem_prev_ts, ev.mem_cur_ts);

    const uint32_t bit0 = static_cast<uint32_t>(ev.addr & 1u);
    const uint32_t bit1 = static_cast<uint32_t>((ev.addr >> 1) & 1u);
    const uint32_t bit2 = static_cast<uint32_t>((ev.addr >> 2) & 1u);
    trace[38u * height + row] = to_monty_bool(bit0);
    trace[39u * height + row] = to_monty_bool(bit1);
    trace[40u * height + row] = to_monty_bool(bit2);

    const uint32_t limb_idx = (bit2 << 1) | bit1;
    const uint32_t limb = static_cast<uint32_t>((ev.mem_val >> (limb_idx * 16u)) & 0xFFFFu);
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
    const uint32_t op_a = ev.flags & 0xFFu;
    const uint32_t is_trusted = (ev.flags >> 8) & 1u;
    const uint32_t reg_low_byte = (ev.flags >> 16) & 0xFFu;

    write_cpu_state(trace, height, 0u, row, ev.clk, ev.pc);
    write_i_type(
        trace, height, 6u, row, op_a, ev.a_prev_value, ev.a_ts_packed, ev.op_b, ev.b_prev_value,
        ev.b_ts_packed, ev.c_imm);
    write_address_op(trace, height, 25u, row, ev.addr);
    write_mem_access(trace, height, 29u, row, ev.mem_prev_value, ev.mem_prev_ts, ev.mem_cur_ts);

    const uint32_t bit0 = static_cast<uint32_t>(ev.addr & 1u);
    const uint32_t bit1 = static_cast<uint32_t>((ev.addr >> 1) & 1u);
    const uint32_t bit2 = static_cast<uint32_t>((ev.addr >> 2) & 1u);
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

    trace[41u * height + row] = f_limb;
    trace[42u * height + row] = f_limb_lo;
    trace[43u * height + row] = f_reg_lo;
    trace[44u * height + row] = increment;
    write_word(trace, height, 45u, row, ev.mem_val);
    trace[49u * height + row] = kb31_t(ONE_VAL);
    if (is_user_mode) {
        trace[50u * height + row] = to_monty_bool(is_trusted);
    }
}

} // namespace riscv_core_ops

namespace sp1_gpu_sys {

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
