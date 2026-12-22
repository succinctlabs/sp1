use core::mem::{offset_of, size_of};

use rayon::prelude::*;
use slop_air::BaseAir;
use slop_alloc::mem::CopyError;
use slop_alloc::Buffer;
use slop_tensor::Tensor;
use sp1_core_executor::{events::RegisterAccessRecord, ExecutionRecord, Opcode};
use sp1_core_machine::{
    adapter::{
        register::{alu_type::ALUTypeReader, i_type::ITypeReader, r_type::RTypeReader},
        state::CPUState,
    },
    alu::{
        add::{AddChip, AddCols},
        addi::{AddiChip, AddiCols},
        addw::{AddwChip, AddwCols},
        bitwise::{BitwiseChip, BitwiseCols},
        sub::{SubChip, SubCols},
        LtChip, LtCols, MulChip, MulCols, ShiftLeftChip, ShiftLeftCols, ShiftRightChip,
        ShiftRightCols,
    },
    control_flow::{BranchChip, BranchColumns},
    memory::{
        load::{
            load_byte::{LoadByteChip, LoadByteColumns},
            load_double::{LoadDoubleChip, LoadDoubleColumns},
        },
        store::{
            store_byte::{StoreByteChip, StoreByteColumns},
            store_double::{StoreDoubleChip, StoreDoubleColumns},
        },
        MemoryAccessCols, RegisterAccessCols,
    },
    operations::{
        AddressOperation, BitwiseU16Operation, LtOperationSigned, LtOperationUnsigned, MulOperation,
    },
    SupervisorMode, TrustMode, UserMode,
};
use sp1_gpu_cudart::{
    args, sys::runtime::KernelPtr, DeviceMle, TaskScope, TracegenRiscvCoreOpsKernel,
};
use sp1_hypercube::air::MachineAir;

use crate::{CudaTracegenAir, F};

// Compile-time verification that Rust's `<F>` column layouts match the column indices hardcoded
// in `sp1-gpu/crates/sys/include/tracegen/riscv_common.cuh` and
// `sp1-gpu/crates/sys/lib/tracegen/riscv/core_ops.cu`.
const _: () = {
    const FS: usize = size_of::<F>();

    // Shared sub-structures
    assert!(size_of::<CPUState<F>>() == 6 * FS);
    assert!(offset_of!(CPUState<F>, clk_high) == 0);
    assert!(offset_of!(CPUState<F>, clk_16_24) == FS);
    assert!(offset_of!(CPUState<F>, clk_0_16) == 2 * FS);
    assert!(offset_of!(CPUState<F>, pc) == 3 * FS);

    assert!(size_of::<RegisterAccessCols<F>>() == 6 * FS);
    assert!(offset_of!(RegisterAccessCols<F>, prev_value) == 0);
    assert!(offset_of!(RegisterAccessCols<F>, access_timestamp) == 4 * FS);

    assert!(size_of::<MemoryAccessCols<F>>() == 9 * FS);
    assert!(offset_of!(MemoryAccessCols<F>, prev_value) == 0);
    assert!(offset_of!(MemoryAccessCols<F>, access_timestamp) == 4 * FS);

    assert!(size_of::<ITypeReader<F>>() == 19 * FS);
    assert!(offset_of!(ITypeReader<F>, op_a) == 0);
    assert!(offset_of!(ITypeReader<F>, op_a_memory) == FS);
    assert!(offset_of!(ITypeReader<F>, op_a_0) == 7 * FS);
    assert!(offset_of!(ITypeReader<F>, op_b) == 8 * FS);
    assert!(offset_of!(ITypeReader<F>, op_b_memory) == 9 * FS);
    assert!(offset_of!(ITypeReader<F>, op_c_imm) == 15 * FS);

    assert!(size_of::<RTypeReader<F>>() == 22 * FS);
    assert!(offset_of!(RTypeReader<F>, op_a) == 0);
    assert!(offset_of!(RTypeReader<F>, op_a_memory) == FS);
    assert!(offset_of!(RTypeReader<F>, op_a_0) == 7 * FS);
    assert!(offset_of!(RTypeReader<F>, op_b) == 8 * FS);
    assert!(offset_of!(RTypeReader<F>, op_b_memory) == 9 * FS);
    assert!(offset_of!(RTypeReader<F>, op_c) == 15 * FS);
    assert!(offset_of!(RTypeReader<F>, op_c_memory) == 16 * FS);

    assert!(size_of::<ALUTypeReader<F>>() == 26 * FS);
    assert!(offset_of!(ALUTypeReader<F>, op_a) == 0);
    assert!(offset_of!(ALUTypeReader<F>, op_a_memory) == FS);
    assert!(offset_of!(ALUTypeReader<F>, op_a_0) == 7 * FS);
    assert!(offset_of!(ALUTypeReader<F>, op_b) == 8 * FS);
    assert!(offset_of!(ALUTypeReader<F>, op_b_memory) == 9 * FS);
    assert!(offset_of!(ALUTypeReader<F>, op_c) == 15 * FS);
    assert!(offset_of!(ALUTypeReader<F>, op_c_memory) == 19 * FS);
    assert!(offset_of!(ALUTypeReader<F>, imm_c) == 25 * FS);

    assert!(size_of::<AddressOperation<F>>() == 4 * FS);
    assert!(offset_of!(AddressOperation<F>, addr_operation) == 0);
    assert!(offset_of!(AddressOperation<F>, top_two_limb_inv) == 3 * FS);

    assert!(size_of::<BitwiseU16Operation<F>>() == 16 * FS);
    assert!(offset_of!(BitwiseU16Operation<F>, b_low_bytes) == 0);
    assert!(offset_of!(BitwiseU16Operation<F>, c_low_bytes) == 4 * FS);
    assert!(offset_of!(BitwiseU16Operation<F>, bitwise_operation) == 8 * FS);

    assert!(size_of::<LtOperationUnsigned<F>>() == 8 * FS);
    assert!(offset_of!(LtOperationUnsigned<F>, u16_compare_operation) == 0);
    assert!(offset_of!(LtOperationUnsigned<F>, u16_flags) == FS);
    assert!(offset_of!(LtOperationUnsigned<F>, not_eq_inv) == 5 * FS);
    assert!(offset_of!(LtOperationUnsigned<F>, comparison_limbs) == 6 * FS);

    assert!(size_of::<LtOperationSigned<F>>() == 10 * FS);
    assert!(offset_of!(LtOperationSigned<F>, result) == 0);
    assert!(offset_of!(LtOperationSigned<F>, b_msb) == 8 * FS);
    assert!(offset_of!(LtOperationSigned<F>, c_msb) == 9 * FS);

    // Chip column layouts
    assert!(size_of::<AddiCols<F, SupervisorMode>>() == 30 * FS);
    assert!(size_of::<AddiCols<F, UserMode>>() == 31 * FS);
    assert!(offset_of!(AddiCols<F, UserMode>, state) == 0);
    assert!(offset_of!(AddiCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(AddiCols<F, UserMode>, add_operation) == 25 * FS);
    assert!(offset_of!(AddiCols<F, UserMode>, is_real) == 29 * FS);
    assert!(offset_of!(AddiCols<F, UserMode>, adapter_cols) == 30 * FS);

    assert!(size_of::<AddCols<F, SupervisorMode>>() == 33 * FS);
    assert!(size_of::<AddCols<F, UserMode>>() == 34 * FS);
    assert!(offset_of!(AddCols<F, UserMode>, state) == 0);
    assert!(offset_of!(AddCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(AddCols<F, UserMode>, add_operation) == 28 * FS);
    assert!(offset_of!(AddCols<F, UserMode>, is_real) == 32 * FS);
    assert!(offset_of!(AddCols<F, UserMode>, adapter_cols) == 33 * FS);

    assert!(size_of::<BitwiseCols<F, SupervisorMode>>() == 51 * FS);
    assert!(size_of::<BitwiseCols<F, UserMode>>() == 52 * FS);
    assert!(offset_of!(BitwiseCols<F, UserMode>, state) == 0);
    assert!(offset_of!(BitwiseCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(BitwiseCols<F, UserMode>, bitwise_operation) == 32 * FS);
    assert!(offset_of!(BitwiseCols<F, UserMode>, is_xor) == 48 * FS);
    assert!(offset_of!(BitwiseCols<F, UserMode>, is_or) == 49 * FS);
    assert!(offset_of!(BitwiseCols<F, UserMode>, is_and) == 50 * FS);
    assert!(offset_of!(BitwiseCols<F, UserMode>, adapter_cols) == 51 * FS);

    assert!(size_of::<BranchColumns<F, SupervisorMode>>() == 45 * FS);
    assert!(size_of::<BranchColumns<F, UserMode>>() == 46 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, state) == 0);
    assert!(offset_of!(BranchColumns<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, next_pc) == 25 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, is_beq) == 28 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, is_bne) == 29 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, is_blt) == 30 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, is_bge) == 31 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, is_bltu) == 32 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, is_bgeu) == 33 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, is_branching) == 34 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, compare_operation) == 35 * FS);
    assert!(offset_of!(BranchColumns<F, UserMode>, adapter_cols) == 45 * FS);

    assert!(size_of::<LoadDoubleColumns<F, SupervisorMode>>() == 39 * FS);
    assert!(size_of::<LoadDoubleColumns<F, UserMode>>() == 40 * FS);
    assert!(offset_of!(LoadDoubleColumns<F, UserMode>, state) == 0);
    assert!(offset_of!(LoadDoubleColumns<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(LoadDoubleColumns<F, UserMode>, address_operation) == 25 * FS);
    assert!(offset_of!(LoadDoubleColumns<F, UserMode>, memory_access) == 29 * FS);
    assert!(offset_of!(LoadDoubleColumns<F, UserMode>, is_real) == 38 * FS);
    assert!(offset_of!(LoadDoubleColumns<F, UserMode>, adapter_cols) == 39 * FS);

    assert!(size_of::<StoreDoubleColumns<F, SupervisorMode>>() == 39 * FS);
    assert!(size_of::<StoreDoubleColumns<F, UserMode>>() == 40 * FS);
    assert!(offset_of!(StoreDoubleColumns<F, UserMode>, state) == 0);
    assert!(offset_of!(StoreDoubleColumns<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(StoreDoubleColumns<F, UserMode>, address_operation) == 25 * FS);
    assert!(offset_of!(StoreDoubleColumns<F, UserMode>, memory_access) == 29 * FS);
    assert!(offset_of!(StoreDoubleColumns<F, UserMode>, is_real) == 38 * FS);
    assert!(offset_of!(StoreDoubleColumns<F, UserMode>, adapter_cols) == 39 * FS);

    assert!(size_of::<LoadByteColumns<F, SupervisorMode>>() == 47 * FS);
    assert!(size_of::<LoadByteColumns<F, UserMode>>() == 48 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, state) == 0);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, address_operation) == 25 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, memory_access) == 29 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, offset_bit) == 38 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, selected_limb) == 41 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, selected_limb_low_byte) == 42 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, selected_byte) == 43 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, msb) == 44 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, is_lb) == 45 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, is_lbu) == 46 * FS);
    assert!(offset_of!(LoadByteColumns<F, UserMode>, adapter_cols) == 47 * FS);

    assert!(size_of::<StoreByteColumns<F, SupervisorMode>>() == 50 * FS);
    assert!(size_of::<StoreByteColumns<F, UserMode>>() == 51 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, state) == 0);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, address_operation) == 25 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, memory_access) == 29 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, offset_bit) == 38 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, mem_limb) == 41 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, mem_limb_low_byte) == 42 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, register_low_byte) == 43 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, increment) == 44 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, store_value) == 45 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, is_real) == 49 * FS);
    assert!(offset_of!(StoreByteColumns<F, UserMode>, adapter_cols) == 50 * FS);

    assert!(size_of::<SubCols<F, SupervisorMode>>() == 33 * FS);
    assert!(size_of::<SubCols<F, UserMode>>() == 34 * FS);
    assert!(offset_of!(SubCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(SubCols<F, UserMode>, sub_operation) == 28 * FS);
    assert!(offset_of!(SubCols<F, UserMode>, is_real) == 32 * FS);
    assert!(offset_of!(SubCols<F, UserMode>, adapter_cols) == 33 * FS);

    assert!(size_of::<AddwCols<F, SupervisorMode>>() == 36 * FS);
    assert!(size_of::<AddwCols<F, UserMode>>() == 37 * FS);
    assert!(offset_of!(AddwCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(AddwCols<F, UserMode>, addw_operation) == 32 * FS);
    assert!(offset_of!(AddwCols<F, UserMode>, is_real) == 35 * FS);
    assert!(offset_of!(AddwCols<F, UserMode>, adapter_cols) == 36 * FS);

    assert!(size_of::<LtCols<F, SupervisorMode>>() == 44 * FS);
    assert!(size_of::<LtCols<F, UserMode>>() == 45 * FS);
    assert!(offset_of!(LtCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(LtCols<F, UserMode>, is_slt) == 32 * FS);
    assert!(offset_of!(LtCols<F, UserMode>, is_sltu) == 33 * FS);
    assert!(offset_of!(LtCols<F, UserMode>, lt_operation) == 34 * FS);
    assert!(offset_of!(LtCols<F, UserMode>, adapter_cols) == 44 * FS);

    assert!(size_of::<MulOperation<F>>() == 45 * FS);
    assert!(offset_of!(MulOperation<F>, carry) == 0);
    assert!(offset_of!(MulOperation<F>, product) == 16 * FS);
    assert!(offset_of!(MulOperation<F>, b_lower_byte) == 32 * FS);
    assert!(offset_of!(MulOperation<F>, c_lower_byte) == 36 * FS);
    assert!(offset_of!(MulOperation<F>, b_msb) == 40 * FS);
    assert!(offset_of!(MulOperation<F>, c_msb) == 41 * FS);
    assert!(offset_of!(MulOperation<F>, product_msb) == 42 * FS);
    assert!(offset_of!(MulOperation<F>, b_sign_extend) == 43 * FS);
    assert!(offset_of!(MulOperation<F>, c_sign_extend) == 44 * FS);

    assert!(size_of::<MulCols<F, SupervisorMode>>() == 82 * FS);
    assert!(size_of::<MulCols<F, UserMode>>() == 83 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, a) == 28 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, mul_operation) == 32 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, is_mul) == 77 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, is_mulh) == 78 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, is_mulhu) == 79 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, is_mulhsu) == 80 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, is_mulw) == 81 * FS);
    assert!(offset_of!(MulCols<F, UserMode>, adapter_cols) == 82 * FS);

    assert!(size_of::<ShiftLeftCols<F, SupervisorMode>>() == 65 * FS);
    assert!(size_of::<ShiftLeftCols<F, UserMode>>() == 66 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, a) == 32 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, c_bits) == 36 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, v_01) == 42 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, v_012) == 43 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, v_0123) == 44 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, shift_u16) == 45 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, lower_limb) == 49 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, higher_limb) == 53 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, limb_result) == 57 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, sllw_msb) == 61 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, is_sll) == 62 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, is_sllw) == 63 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, is_sllw_imm) == 64 * FS);
    assert!(offset_of!(ShiftLeftCols<F, UserMode>, adapter_cols) == 65 * FS);

    assert!(size_of::<ShiftRightCols<F, SupervisorMode>>() == 69 * FS);
    assert!(size_of::<ShiftRightCols<F, UserMode>>() == 70 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, adapter) == 6 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, a) == 32 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, b_msb) == 36 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, srw_msb) == 37 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, c_bits) == 38 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, sra_msb_v0123) == 44 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, v_0123) == 45 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, v_012) == 46 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, v_01) == 47 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, lower_limb) == 48 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, higher_limb) == 52 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, limb_result) == 56 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, shift_u16) == 60 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, is_srl) == 64 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, is_sra) == 65 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, is_srlw) == 66 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, is_sraw) == 67 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, is_w_imm) == 68 * FS);
    assert!(offset_of!(ShiftRightCols<F, UserMode>, adapter_cols) == 69 * FS);
};

#[inline(always)]
fn pack_pc_flags(pc: u64, op_a: u8, op_b: u8, is_trusted: bool, extra5: u16) -> u64 {
    debug_assert!(pc < (1u64 << 48), "pc exceeds 48 bits: {pc:#x}");
    debug_assert!(op_a < 32 && op_b < 32);
    debug_assert!(extra5 < 32);
    let flags16: u64 = (op_a as u64)
        | ((op_b as u64) << 5)
        | (u64::from(is_trusted) << 10)
        | ((extra5 as u64) << 11);
    (pc & 0x0000_FFFF_FFFF_FFFF) | (flags16 << 48)
}

#[inline(always)]
fn pack_clk_ab_ts(clk: u64, a: RegisterAccessRecord, b: RegisterAccessRecord) -> (u64, u64) {
    debug_assert!(clk < (1u64 << 48), "clk exceeds 48 bits: {clk:#x}");
    let a_diff = (a.diff_minus_one & 0xFFFF) as u64;
    let a_prev_low = (a.prev_low & 0xFF_FFFF) as u64;
    let b_prev_low = (b.prev_low & 0xFF_FFFF) as u64;
    let b_diff = (b.diff_minus_one & 0xFFFF) as u64;
    let ts0 = (clk & 0x0000_FFFF_FFFF_FFFF) | (a_diff << 48);
    let ts1 = a_prev_low | (b_prev_low << 24) | (b_diff << 48);
    (ts0, ts1)
}

#[inline(always)]
fn pack_c_ts(c: RegisterAccessRecord, extra_u8: u8) -> u64 {
    let c_prev_low = (c.prev_low & 0xFF_FFFF) as u64;
    let c_diff = (c.diff_minus_one & 0xFFFF) as u64;
    c_prev_low | (c_diff << 24) | ((extra_u8 as u64) << 40)
}

#[inline(always)]
fn pack_mem_ts_imm16(mem_prev_ts: u64, imm: u64) -> u64 {
    debug_assert!(mem_prev_ts < (1u64 << 48), "mem_prev_ts exceeds 48 bits: {mem_prev_ts:#x}");
    let imm_i64 = imm as i64;
    debug_assert!(
        imm_i64 >= i16::MIN as i64 && imm_i64 <= i16::MAX as i64,
        "load/store immediate out of i16 range: {imm_i64}"
    );
    let imm_u16 = (imm_i64 as i16) as u16;
    (mem_prev_ts & 0x0000_FFFF_FFFF_FFFF) | ((imm_u16 as u64) << 48)
}

#[inline(always)]
pub(super) fn pack_events_into<E: Sync, P: Copy + Send>(
    events: &[E],
    dst: &mut [core::mem::MaybeUninit<F>],
    f: impl Fn(&E) -> P + Sync + Send,
) {
    debug_assert_eq!(size_of::<P>() % 8, 0);
    debug_assert_eq!(dst.len() * size_of::<F>(), events.len() * size_of::<P>());
    debug_assert_eq!(dst.as_ptr() as usize % align_of::<P>(), 0);
    if events.is_empty() {
        return;
    }
    let out = unsafe {
        core::slice::from_raw_parts_mut(
            dst.as_mut_ptr() as *mut core::mem::MaybeUninit<P>,
            events.len(),
        )
    };
    const CHUNK: usize = 4096;
    if events.len() >= CHUNK {
        events.par_chunks(CHUNK).zip(out.par_chunks_mut(CHUNK)).for_each(|(e_chunk, o_chunk)| {
            for (e, slot) in e_chunk.iter().zip(o_chunk.iter_mut()) {
                slot.write(f(e));
            }
        });
    } else {
        for (e, slot) in events.iter().zip(out.iter_mut()) {
            slot.write(f(e));
        }
    }
}

#[inline]
pub(super) unsafe fn launch_packed_kernel(
    dst_ptr: usize,
    height: usize,
    events_device_ptr: *const u8,
    nb_events: usize,
    is_user_mode: bool,
    kernel_fn: fn() -> KernelPtr,
    scope: &TaskScope,
) {
    if height == 0 {
        return;
    }
    const BLOCK_DIM: usize = 256;
    let grid_dim = height.div_ceil(BLOCK_DIM);
    let user_flag: u32 = u32::from(is_user_mode);
    let kernel = kernel_fn();
    let args = args!(dst_ptr as *mut F, height, events_device_ptr, nb_events, user_flag);
    scope.launch_kernel(kernel, grid_dim, BLOCK_DIM, &args, 0).unwrap();
}

macro_rules! impl_packed_core_chip {
    ($chip:ident, $field:ident, $packed:ty, $pack_fn:ident, $kernel_fn:path) => {
        impl<M: TrustMode> CudaTracegenAir<F> for $chip<M> {
            fn supports_device_main_tracegen(&self) -> bool {
                // Uses the off-critical-path pinned packed-event pipeline instead of
                // blocking the GPU permit during CPU event packing.
                false
            }

            fn packed_device_events_len(&self, input: &ExecutionRecord) -> Option<(usize, usize)> {
                if input.program.enable_untrusted_programs == M::IS_TRUSTED {
                    return Some((0, 0));
                }
                let nb_events = input.$field.len();
                let felts_per_event = size_of::<$packed>() / size_of::<F>();
                Some((nb_events * felts_per_event, nb_events))
            }

            fn pack_device_events_into(
                &self,
                input: &ExecutionRecord,
                dst: &mut [core::mem::MaybeUninit<F>],
            ) {
                if input.program.enable_untrusted_programs == M::IS_TRUSTED {
                    debug_assert!(dst.is_empty());
                    return;
                }
                pack_events_into(&input.$field, dst, $pack_fn);
            }

            unsafe fn launch_packed_tracegen_device_into(
                &self,
                dst_ptr: usize,
                height: usize,
                events_device_ptr: *const u8,
                nb_events: usize,
                scope: &TaskScope,
            ) {
                launch_packed_kernel(
                    dst_ptr,
                    height,
                    events_device_ptr,
                    nb_events,
                    !M::IS_TRUSTED,
                    $kernel_fn,
                    scope,
                );
            }

            async fn generate_trace_device_into(
                &self,
                input: &ExecutionRecord,
                _output: &mut ExecutionRecord,
                dst_ptr: usize,
                height: usize,
                scope: &TaskScope,
            ) -> Result<(), CopyError> {
                if height == 0 {
                    return Ok(());
                }
                let (packed_felts, nb_events) = self.packed_device_events_len(input).unwrap();
                let mut host_packed = Vec::<$packed>::with_capacity(nb_events);
                unsafe {
                    let felt_slice = core::slice::from_raw_parts_mut(
                        host_packed.as_mut_ptr() as *mut core::mem::MaybeUninit<F>,
                        packed_felts,
                    );
                    self.pack_device_events_into(input, felt_slice);
                    host_packed.set_len(nb_events);
                }
                let mut events_device =
                    Buffer::<$packed, TaskScope>::try_with_capacity_in(nb_events, scope.clone())
                        .expect("device allocation for packed RISC-V events failed");
                if !host_packed.is_empty() {
                    events_device.extend_from_host_slice(&host_packed)?;
                }
                unsafe {
                    self.launch_packed_tracegen_device_into(
                        dst_ptr,
                        height,
                        events_device.as_ptr() as *const u8,
                        nb_events,
                        scope,
                    );
                }
                Ok(())
            }

            async fn generate_trace_device(
                &self,
                input: &ExecutionRecord,
                output: &mut ExecutionRecord,
                scope: &TaskScope,
            ) -> Result<DeviceMle<F>, CopyError> {
                let width = <Self as BaseAir<F>>::width(self);
                let height = <Self as MachineAir<F>>::num_rows(self, input).unwrap();
                let mut trace =
                    Tensor::<F, TaskScope>::with_sizes_in([width, height], scope.clone());
                unsafe { trace.assume_init() };
                let dst_ptr = trace.as_mut_ptr() as usize;
                self.generate_trace_device_into(input, output, dst_ptr, height, scope).await?;
                Ok(DeviceMle::from(trace))
            }
        }
    };
}

// ---------------------------------------------------------------------------
// 1. AddiChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvAddiGpuEvent {
    a_prev_value: u64,
    b_prev_value: u64,
    c_imm: u64,
    pc_flags: u64,
    ts0: u64,
    ts1: u64,
}
const _: () = assert!(size_of::<RiscvAddiGpuEvent>() == 48);

#[inline(always)]
fn pack_addi_event(
    (ev, rec): &(sp1_core_executor::events::AluEvent, sp1_core_executor::ITypeRecord),
) -> RiscvAddiGpuEvent {
    debug_assert_eq!(rec.b.prev_value, ev.b);
    debug_assert_eq!(rec.op_c, ev.c);
    let (ts0, ts1) = pack_clk_ab_ts(ev.clk, rec.a, rec.b);
    RiscvAddiGpuEvent {
        a_prev_value: rec.a.prev_value,
        b_prev_value: rec.b.prev_value,
        c_imm: rec.op_c,
        pc_flags: pack_pc_flags(ev.pc, rec.op_a, rec.op_b, !rec.is_untrusted, 0),
        ts0,
        ts1,
    }
}

impl_packed_core_chip!(
    AddiChip,
    addi_events,
    RiscvAddiGpuEvent,
    pack_addi_event,
    TaskScope::tracegen_riscv_addi_kernel
);

// ---------------------------------------------------------------------------
// 2. AddChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvAddGpuEvent {
    a_prev_value: u64,
    b_prev_value: u64,
    c_prev_value: u64,
    pc_flags: u64,
    ts0: u64,
    ts1: u64,
    ts2: u64,
}
const _: () = assert!(size_of::<RiscvAddGpuEvent>() == 56);

#[inline(always)]
fn pack_r_type_event(
    (ev, rec): &(sp1_core_executor::events::AluEvent, sp1_core_executor::RTypeRecord),
) -> RiscvAddGpuEvent {
    let op_tag: u8 = match ev.opcode {
        Opcode::ADD | Opcode::SUB | Opcode::MUL => 0,
        Opcode::MULH => 1,
        Opcode::MULHU => 2,
        Opcode::MULHSU => 3,
        Opcode::MULW => 4,
        _ => unreachable!("unexpected R-type opcode {:?}", ev.opcode),
    };
    debug_assert_eq!(rec.b.prev_value, ev.b);
    debug_assert_eq!(rec.c.prev_value, ev.c);
    let (ts0, ts1) = pack_clk_ab_ts(ev.clk, rec.a, rec.b);
    RiscvAddGpuEvent {
        a_prev_value: rec.a.prev_value,
        b_prev_value: rec.b.prev_value,
        c_prev_value: rec.c.prev_value,
        pc_flags: pack_pc_flags(ev.pc, rec.op_a, rec.op_b, !rec.is_untrusted, rec.op_c as u16),
        ts0,
        ts1,
        ts2: pack_c_ts(rec.c, op_tag << 5),
    }
}

impl_packed_core_chip!(
    AddChip,
    add_events,
    RiscvAddGpuEvent,
    pack_r_type_event,
    TaskScope::tracegen_riscv_add_kernel
);

impl_packed_core_chip!(
    SubChip,
    sub_events,
    RiscvAddGpuEvent,
    pack_r_type_event,
    TaskScope::tracegen_riscv_sub_kernel
);

impl_packed_core_chip!(
    MulChip,
    mul_events,
    RiscvAddGpuEvent,
    pack_r_type_event,
    TaskScope::tracegen_riscv_mul_kernel
);

// ---------------------------------------------------------------------------
// 3. BitwiseChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvBitwiseGpuEvent {
    a_prev_value: u64,
    b_prev_value: u64,
    c_word: u64,
    pc_flags: u64,
    ts0: u64,
    ts1: u64,
    ts2: u64,
}
const _: () = assert!(size_of::<RiscvBitwiseGpuEvent>() == 56);

#[inline(always)]
fn pack_alu_type_event(
    (ev, rec): &(sp1_core_executor::events::AluEvent, sp1_core_executor::ALUTypeRecord),
) -> RiscvBitwiseGpuEvent {
    debug_assert_eq!(rec.b.prev_value, ev.b);
    let op_tag: u64 = match ev.opcode {
        Opcode::XOR | Opcode::ADDW | Opcode::SLT | Opcode::SLL | Opcode::SRL => 0,
        Opcode::OR | Opcode::SLTU | Opcode::SLLW | Opcode::SRA => 1,
        Opcode::AND | Opcode::SRLW => 2,
        Opcode::SRAW => 3,
        _ => unreachable!("unexpected ALU-type opcode {:?}", ev.opcode),
    };
    let (c_word, c_ts) = if rec.is_imm {
        debug_assert_eq!(rec.op_c, ev.c);
        (rec.op_c, 0u64)
    } else {
        debug_assert_eq!(rec.c.prev_value, ev.c);
        debug_assert!(rec.op_c < 32);
        (rec.c.prev_value, pack_c_ts(rec.c, rec.op_c as u8))
    };
    let ts2 = c_ts | (op_tag << 45);
    let extra5 = u16::from(rec.is_imm);
    let (ts0, ts1) = pack_clk_ab_ts(ev.clk, rec.a, rec.b);
    RiscvBitwiseGpuEvent {
        a_prev_value: rec.a.prev_value,
        b_prev_value: rec.b.prev_value,
        c_word,
        pc_flags: pack_pc_flags(ev.pc, rec.op_a, rec.op_b, !rec.is_untrusted, extra5),
        ts0,
        ts1,
        ts2,
    }
}

impl_packed_core_chip!(
    BitwiseChip,
    bitwise_events,
    RiscvBitwiseGpuEvent,
    pack_alu_type_event,
    TaskScope::tracegen_riscv_bitwise_kernel
);

impl_packed_core_chip!(
    AddwChip,
    addw_events,
    RiscvBitwiseGpuEvent,
    pack_alu_type_event,
    TaskScope::tracegen_riscv_addw_kernel
);

impl_packed_core_chip!(
    LtChip,
    lt_events,
    RiscvBitwiseGpuEvent,
    pack_alu_type_event,
    TaskScope::tracegen_riscv_lt_kernel
);

impl_packed_core_chip!(
    ShiftLeftChip,
    shift_left_events,
    RiscvBitwiseGpuEvent,
    pack_alu_type_event,
    TaskScope::tracegen_riscv_shift_left_kernel
);

impl_packed_core_chip!(
    ShiftRightChip,
    shift_right_events,
    RiscvBitwiseGpuEvent,
    pack_alu_type_event,
    TaskScope::tracegen_riscv_shift_right_kernel
);

// ---------------------------------------------------------------------------
// 4. BranchChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvBranchGpuEvent {
    a_prev_value: u64,
    b_prev_value: u64,
    c_imm: u64,
    pc_flags: u64,
    ts0: u64,
    ts1: u64,
}
const _: () = assert!(size_of::<RiscvBranchGpuEvent>() == 48);

#[inline(always)]
fn pack_branch_event(
    (ev, rec): &(sp1_core_executor::events::BranchEvent, sp1_core_executor::ITypeRecord),
) -> RiscvBranchGpuEvent {
    debug_assert_eq!(rec.a.prev_value, ev.a);
    debug_assert_eq!(rec.b.prev_value, ev.b);
    debug_assert_eq!(rec.op_c, ev.c);
    let op_tag: u16 = match ev.opcode {
        Opcode::BEQ => 0,
        Opcode::BNE => 1,
        Opcode::BLT => 2,
        Opcode::BGE => 3,
        Opcode::BLTU => 4,
        Opcode::BGEU => 5,
        _ => unreachable!("unexpected branch opcode {:?}", ev.opcode),
    };
    let (ts0, ts1) = pack_clk_ab_ts(ev.clk, rec.a, rec.b);
    RiscvBranchGpuEvent {
        a_prev_value: rec.a.prev_value,
        b_prev_value: rec.b.prev_value,
        c_imm: rec.op_c,
        pc_flags: pack_pc_flags(ev.pc, rec.op_a, rec.op_b, !rec.is_untrusted, op_tag),
        ts0,
        ts1,
    }
}

impl_packed_core_chip!(
    BranchChip,
    branch_events,
    RiscvBranchGpuEvent,
    pack_branch_event,
    TaskScope::tracegen_riscv_branch_kernel
);

// ---------------------------------------------------------------------------
// 5 & 6. LoadDoubleChip & StoreDoubleChip (shared layout and kernel)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvLoadStoreDoubleGpuEvent {
    a_prev_value: u64,
    b_prev_value: u64,
    mem_prev_value: u64,
    pc_flags: u64,
    ts0: u64,
    ts1: u64,
    mem_ts_imm: u64,
}
const _: () = assert!(size_of::<RiscvLoadStoreDoubleGpuEvent>() == 56);

#[inline(always)]
fn pack_load_store_double_event(
    (ev, rec): &(sp1_core_executor::events::MemInstrEvent, sp1_core_executor::ITypeRecord),
) -> RiscvLoadStoreDoubleGpuEvent {
    debug_assert_eq!(rec.b.prev_value, ev.b);
    debug_assert_eq!(rec.op_c, ev.c);
    let mem_prev = ev.mem_access.previous_record();
    debug_assert_eq!(ev.mem_access.current_record().timestamp, ev.clk + 1);
    let (ts0, ts1) = pack_clk_ab_ts(ev.clk, rec.a, rec.b);
    RiscvLoadStoreDoubleGpuEvent {
        a_prev_value: rec.a.prev_value,
        b_prev_value: rec.b.prev_value,
        mem_prev_value: mem_prev.value,
        pc_flags: pack_pc_flags(ev.pc, rec.op_a, rec.op_b, !rec.is_untrusted, 0),
        ts0,
        ts1,
        mem_ts_imm: pack_mem_ts_imm16(mem_prev.timestamp, rec.op_c),
    }
}

impl_packed_core_chip!(
    LoadDoubleChip,
    memory_load_double_events,
    RiscvLoadStoreDoubleGpuEvent,
    pack_load_store_double_event,
    TaskScope::tracegen_riscv_load_store_double_kernel
);

impl_packed_core_chip!(
    StoreDoubleChip,
    memory_store_double_events,
    RiscvLoadStoreDoubleGpuEvent,
    pack_load_store_double_event,
    TaskScope::tracegen_riscv_load_store_double_kernel
);

// ---------------------------------------------------------------------------
// 7. LoadByteChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvLoadByteGpuEvent {
    a_prev_value: u64,
    b_prev_value: u64,
    mem_prev_value: u64,
    pc_flags: u64,
    ts0: u64,
    ts1: u64,
    mem_ts_imm: u64,
}
const _: () = assert!(size_of::<RiscvLoadByteGpuEvent>() == 56);

#[inline(always)]
fn pack_load_byte_event(
    (ev, rec): &(sp1_core_executor::events::MemInstrEvent, sp1_core_executor::ITypeRecord),
) -> RiscvLoadByteGpuEvent {
    debug_assert_eq!(rec.b.prev_value, ev.b);
    debug_assert_eq!(rec.op_c, ev.c);
    let mem_prev = ev.mem_access.previous_record();
    debug_assert_eq!(ev.mem_access.value(), mem_prev.value);
    debug_assert_eq!(ev.mem_access.current_record().timestamp, ev.clk + 1);
    let (ts0, ts1) = pack_clk_ab_ts(ev.clk, rec.a, rec.b);
    let is_lb = u16::from(ev.opcode == Opcode::LB);
    RiscvLoadByteGpuEvent {
        a_prev_value: rec.a.prev_value,
        b_prev_value: rec.b.prev_value,
        mem_prev_value: mem_prev.value,
        pc_flags: pack_pc_flags(ev.pc, rec.op_a, rec.op_b, !rec.is_untrusted, is_lb),
        ts0,
        ts1,
        mem_ts_imm: pack_mem_ts_imm16(mem_prev.timestamp, rec.op_c),
    }
}

impl_packed_core_chip!(
    LoadByteChip,
    memory_load_byte_events,
    RiscvLoadByteGpuEvent,
    pack_load_byte_event,
    TaskScope::tracegen_riscv_load_byte_kernel
);

// ---------------------------------------------------------------------------
// 8. StoreByteChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvStoreByteGpuEvent {
    a_prev_value: u64,
    b_prev_value: u64,
    mem_prev_value: u64,
    pc_flags: u64,
    ts0: u64,
    ts1: u64,
    mem_ts_imm: u64,
}
const _: () = assert!(size_of::<RiscvStoreByteGpuEvent>() == 56);

#[inline(always)]
fn pack_store_byte_event(
    (ev, rec): &(sp1_core_executor::events::MemInstrEvent, sp1_core_executor::ITypeRecord),
) -> RiscvStoreByteGpuEvent {
    debug_assert_eq!(rec.a.prev_value, ev.a);
    debug_assert_eq!(rec.b.prev_value, ev.b);
    debug_assert_eq!(rec.op_c, ev.c);
    let mem_prev = ev.mem_access.previous_record();
    debug_assert_eq!(ev.mem_access.current_record().timestamp, ev.clk + 1);
    let (ts0, ts1) = pack_clk_ab_ts(ev.clk, rec.a, rec.b);
    RiscvStoreByteGpuEvent {
        a_prev_value: rec.a.prev_value,
        b_prev_value: rec.b.prev_value,
        mem_prev_value: mem_prev.value,
        pc_flags: pack_pc_flags(ev.pc, rec.op_a, rec.op_b, !rec.is_untrusted, 0),
        ts0,
        ts1,
        mem_ts_imm: pack_mem_ts_imm16(mem_prev.timestamp, rec.op_c),
    }
}

impl_packed_core_chip!(
    StoreByteChip,
    memory_store_byte_events,
    RiscvStoreByteGpuEvent,
    pack_store_byte_event,
    TaskScope::tracegen_riscv_store_byte_kernel
);

#[cfg(test)]
mod tests {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_tensor::Tensor;
    use sp1_core_executor::{
        events::{
            AluEvent, BranchEvent, MemInstrEvent, MemoryReadRecord, MemoryRecordEnum,
            MemoryWriteRecord,
        },
        ALUTypeRecord, ExecutionRecord, ITypeRecord, Opcode, RTypeRecord,
    };
    use sp1_core_machine::{
        alu::{
            add::AddChip, addi::AddiChip, addw::AddwChip, bitwise::BitwiseChip, sub::SubChip,
            LtChip, MulChip, ShiftLeftChip, ShiftRightChip,
        },
        control_flow::BranchChip,
        memory::{
            load::{load_byte::LoadByteChip, load_double::LoadDoubleChip},
            store::{store_byte::StoreByteChip, store_double::StoreDoubleChip},
        },
        SupervisorMode, TrustMode, UserMode,
    };
    use std::sync::Arc;

    use crate::{CudaTracegenAir, F};

    fn rand_reg_read(
        rng: &mut StdRng,
        clk: u64,
        pos: u64,
        cross_high: bool,
        value: u64,
    ) -> sp1_core_executor::events::RegisterAccessRecord {
        let cur_ts = clk + pos;
        let prev_ts = if cross_high && (cur_ts >> 24) > 0 {
            ((cur_ts >> 24) - 1) << 24 | (rng.gen::<u64>() & 0xFF_FFFF)
        } else {
            let low = cur_ts & 0xFF_FFFF;
            let delta = 1 + (rng.gen::<u64>() % low.min(5000).max(1));
            cur_ts - delta
        };
        sp1_core_executor::events::RegisterAccessRecord::from_memory_record(MemoryRecordEnum::Read(
            MemoryReadRecord {
                value,
                timestamp: cur_ts,
                prev_timestamp: prev_ts,
                prev_page_prot_record: None,
            },
        ))
    }

    fn rand_reg_write(
        rng: &mut StdRng,
        clk: u64,
        pos: u64,
        cross_high: bool,
    ) -> sp1_core_executor::events::RegisterAccessRecord {
        let cur_ts = clk + pos;
        let prev_ts = if cross_high && (cur_ts >> 24) > 0 {
            ((cur_ts >> 24) - 1) << 24 | (rng.gen::<u64>() & 0xFF_FFFF)
        } else {
            let low = cur_ts & 0xFF_FFFF;
            let delta = 1 + (rng.gen::<u64>() % low.min(5000).max(1));
            cur_ts - delta
        };
        sp1_core_executor::events::RegisterAccessRecord::from_memory_record(
            MemoryRecordEnum::Write(MemoryWriteRecord {
                value: rng.gen(),
                timestamp: cur_ts,
                prev_value: rng.gen(),
                prev_timestamp: prev_ts,
                prev_page_prot_record: None,
            }),
        )
    }

    fn rand_mem_access(
        rng: &mut StdRng,
        clk: u64,
        is_write: bool,
        cross_high: bool,
        write_val: Option<u64>,
    ) -> MemoryRecordEnum {
        let cur_ts = clk + 1;
        let prev_ts = if cross_high && (cur_ts >> 24) > 0 {
            let hi_delta = 1 + (rng.gen::<u64>() % (cur_ts >> 24).min(1000));
            (((cur_ts >> 24) - hi_delta) << 24) | (rng.gen::<u64>() & 0xFF_FFFF)
        } else {
            let low = cur_ts & 0xFF_FFFF;
            let delta = 1 + (rng.gen::<u64>() % low.min(50000).max(1));
            cur_ts - delta
        };
        if is_write {
            let prev_value: u64 = rng.gen();
            MemoryRecordEnum::Write(MemoryWriteRecord {
                value: write_val.unwrap_or_else(|| rng.gen()),
                timestamp: cur_ts,
                prev_value,
                prev_timestamp: prev_ts,
                prev_page_prot_record: None,
            })
        } else {
            MemoryRecordEnum::Read(MemoryReadRecord {
                value: rng.gen(),
                timestamp: cur_ts,
                prev_timestamp: prev_ts,
                prev_page_prot_record: None,
            })
        }
    }

    fn rand_clk(rng: &mut StdRng) -> u64 {
        let hi = (rng.gen::<u64>() % 100) + 1;
        let lo = ((rng.gen::<u64>() % 50000) + 100) * 8 + 1;
        (hi << 24) | (lo & 0xFF_FFFF)
    }

    fn rand_addr_pair(rng: &mut StdRng, align8: bool) -> (u64, u64) {
        // Ensure b.wrapping_add(c) is in [2^16, 2^48) with a 12-bit signed immediate.
        let mut target = (rng.gen::<u64>() & 0x0000_FFFF_FFFF_FFFF).max(1 << 17);
        if align8 {
            target &= !7u64;
        }
        let imm12 = (rng.gen_range(-2048i16..=2047i16)) as i64 as u64;
        let b = target.wrapping_sub(imm12);
        (b, imm12)
    }

    async fn assert_chip_matches_cpu<C>(
        chip: &C,
        record: &ExecutionRecord,
        scope: &sp1_gpu_cudart::TaskScope,
        label: &str,
    ) where
        C: CudaTracegenAir<F, Record = ExecutionRecord>,
    {
        let cpu_trace = chip.generate_trace(record, &mut ExecutionRecord::default());
        let cpu_tensor = Tensor::<F>::from(cpu_trace);

        let gpu_mle = chip
            .generate_trace_device(record, &mut ExecutionRecord::default(), scope)
            .await
            .unwrap();
        let gpu_tensor = gpu_mle.to_host().unwrap().into_guts();

        assert_eq!(cpu_tensor.sizes(), gpu_tensor.sizes(), "{label}: size mismatch");
        let height = cpu_tensor.sizes()[0];
        let width = cpu_tensor.sizes()[1];
        let cpu_s = cpu_tensor.as_slice();
        let gpu_s = gpu_tensor.as_slice();
        for r in 0..height {
            for c in 0..width {
                let idx = r * width + c;
                assert_eq!(
                    cpu_s[idx], gpu_s[idx],
                    "{label}: mismatch at row={r}, col={c} (height={height}, width={width})"
                );
            }
        }
    }

    fn build_test_record(rng: &mut StdRng, user_mode: bool, n: usize) -> ExecutionRecord {
        let mut record = ExecutionRecord::default();
        let mut prog = (*record.program).clone();
        prog.enable_untrusted_programs = user_mode;
        record.program = Arc::new(prog);

        for i in 0..n {
            let clk = rand_clk(rng);
            let pc = (rng.gen::<u64>() & 0x0000_FFFF_FFFF_FFFC).max(4);
            let cross = i % 3 == 0;
            let op_a = if i % 5 == 0 { 0u8 } else { (rng.gen::<u8>() % 31) + 1 };
            let op_b = rng.gen::<u8>() % 32;
            let op_c_reg = rng.gen::<u8>() % 32;
            let is_untrusted = user_mode && (i % 2 == 0);

            // Addi
            let b_val: u64 = rng.gen();
            let c_val: u64 = rng.gen();
            record.addi_events.push((
                AluEvent::new(
                    clk,
                    pc,
                    Opcode::ADDI,
                    b_val.wrapping_add(c_val),
                    b_val,
                    c_val,
                    op_a == 0,
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 4, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, b_val),
                    op_c: c_val,
                    is_untrusted,
                },
            ));

            // Add
            record.add_events.push((
                AluEvent::new(
                    clk,
                    pc,
                    Opcode::ADD,
                    b_val.wrapping_add(c_val),
                    b_val,
                    c_val,
                    op_a == 0,
                ),
                RTypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 4, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, b_val),
                    op_c: op_c_reg,
                    c: rand_reg_read(rng, clk, 2, cross, c_val),
                    is_untrusted,
                },
            ));

            // Bitwise (XOR, OR, AND; both imm and reg)
            let bw_op = [Opcode::XOR, Opcode::OR, Opcode::AND][i % 3];
            let bw_a = match bw_op {
                Opcode::XOR => b_val ^ c_val,
                Opcode::OR => b_val | c_val,
                Opcode::AND => b_val & c_val,
                _ => unreachable!(),
            };
            let is_imm = i % 2 == 0;
            record.bitwise_events.push((
                AluEvent::new(clk, pc, bw_op, bw_a, b_val, c_val, op_a == 0),
                ALUTypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 4, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, b_val),
                    op_c: if is_imm { c_val } else { op_c_reg as u64 },
                    c: if is_imm {
                        sp1_core_executor::events::RegisterAccessRecord::default()
                    } else {
                        rand_reg_read(rng, clk, 2, cross, c_val)
                    },
                    is_imm,
                    is_untrusted,
                },
            ));

            let extreme = [0u64, 1, u64::MAX, 1 << 63, 0x8000_0000, 0xFFFF_FFFF, b_val, c_val];
            let (x, y) = (extreme[rng.gen_range(0..8)], extreme[rng.gen_range(0..8)]);
            let sext = |v: u32| v as i32 as i64 as u64;

            for (op, a) in [
                (Opcode::SUB, x.wrapping_sub(y)),
                (Opcode::MUL, x.wrapping_mul(y)),
                (Opcode::MULH, ((x as i64 as i128 * y as i64 as i128) >> 64) as u64),
                (Opcode::MULHU, ((x as u128 * y as u128) >> 64) as u64),
                (Opcode::MULHSU, ((x as i64 as i128 * y as i128) >> 64) as u64),
                (Opcode::MULW, sext((x as u32).wrapping_mul(y as u32))),
            ] {
                let event = (
                    AluEvent::new(clk, pc, op, a, x, y, op_a == 0),
                    RTypeRecord {
                        op_a,
                        a: rand_reg_write(rng, clk, 4, cross),
                        op_b,
                        b: rand_reg_read(rng, clk, 3, cross, x),
                        op_c: op_c_reg,
                        c: rand_reg_read(rng, clk, 2, cross, y),
                        is_untrusted,
                    },
                );
                if op == Opcode::SUB {
                    record.sub_events.push(event);
                } else {
                    record.mul_events.push(event);
                }
            }

            let shift = [0u64, 1, 15, 16, 17, 31, 32, 48, 63, y][rng.gen_range(0..10)];
            let word_shift = if is_imm { shift % 32 } else { shift };
            for (op, c, a) in [
                (Opcode::ADDW, y, sext((x as u32).wrapping_add(y as u32))),
                (Opcode::SLT, y, ((x as i64) < (y as i64)) as u64),
                (Opcode::SLTU, y, (x < y) as u64),
                (Opcode::SLL, shift, x << (shift & 63)),
                (Opcode::SLLW, word_shift, sext((x as u32) << (word_shift & 31))),
                (Opcode::SRL, shift, x >> (shift & 63)),
                (Opcode::SRA, shift, ((x as i64) >> (shift & 63)) as u64),
                (Opcode::SRLW, word_shift, sext((x as u32) >> (word_shift & 31))),
                (Opcode::SRAW, word_shift, sext(((x as i32) >> (word_shift & 31)) as u32)),
            ] {
                let event = (
                    AluEvent::new(clk, pc, op, a, x, c, op_a == 0),
                    ALUTypeRecord {
                        op_a,
                        a: rand_reg_write(rng, clk, 4, cross),
                        op_b,
                        b: rand_reg_read(rng, clk, 3, cross, x),
                        op_c: if is_imm { c } else { op_c_reg as u64 },
                        c: if is_imm {
                            sp1_core_executor::events::RegisterAccessRecord::default()
                        } else {
                            rand_reg_read(rng, clk, 2, cross, c)
                        },
                        is_imm,
                        is_untrusted,
                    },
                );
                match op {
                    Opcode::ADDW => record.addw_events.push(event),
                    Opcode::SLT | Opcode::SLTU => record.lt_events.push(event),
                    Opcode::SLL | Opcode::SLLW => record.shift_left_events.push(event),
                    _ => record.shift_right_events.push(event),
                }
            }

            // Branch (all 6 opcodes + equal/limb-differing edge cases)
            let br_op =
                [Opcode::BEQ, Opcode::BNE, Opcode::BLT, Opcode::BGE, Opcode::BLTU, Opcode::BGEU]
                    [i % 6];
            let (br_a, br_b) = match i % 7 {
                0 => (b_val, b_val),                                // equal
                1 => (b_val, b_val ^ 0x0000_0000_0000_00FF),        // differ limb 0
                2 => (b_val, b_val ^ 0x0000_0000_00FF_0000),        // differ limb 1
                3 => (b_val, b_val ^ 0x0000_00FF_0000_0000),        // differ limb 2
                4 => (b_val | (1u64 << 63), b_val & !(1u64 << 63)), // signed vs unsigned flip
                5 => (0u64, u64::MAX),                              // extremes
                _ => (rng.gen(), rng.gen()),
            };
            let br_imm = (rng.gen_range(-2048i16..=2047i16) * 2) as i64 as u64;
            let branching = match br_op {
                Opcode::BEQ => br_a == br_b,
                Opcode::BNE => br_a != br_b,
                Opcode::BLT => (br_a as i64) < (br_b as i64),
                Opcode::BGE => (br_a as i64) >= (br_b as i64),
                Opcode::BLTU => br_a < br_b,
                Opcode::BGEU => br_a >= br_b,
                _ => unreachable!(),
            };
            let next_pc = if branching { pc.wrapping_add(br_imm) } else { pc.wrapping_add(4) };
            record.branch_events.push((
                BranchEvent {
                    clk,
                    pc,
                    next_pc,
                    opcode: br_op,
                    a: br_a,
                    b: br_b,
                    c: br_imm,
                    op_a_0: op_a == 0,
                },
                ITypeRecord {
                    op_a,
                    a: rand_reg_read(rng, clk, 4, cross, br_a),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, br_b),
                    op_c: br_imm,
                    is_untrusted,
                },
            ));

            // LoadDouble & StoreDouble
            let (ld_b, ld_c) = rand_addr_pair(rng, true);
            record.memory_load_double_events.push((
                MemInstrEvent::new(
                    clk,
                    pc,
                    Opcode::LD,
                    rng.gen(),
                    ld_b,
                    ld_c,
                    op_a == 0,
                    rand_mem_access(rng, clk, false, cross, None),
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 4, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, ld_b),
                    op_c: ld_c,
                    is_untrusted,
                },
            ));

            let (sd_b, sd_c) = rand_addr_pair(rng, true);
            let sd_a: u64 = rng.gen();
            record.memory_store_double_events.push((
                MemInstrEvent::new(
                    clk,
                    pc,
                    Opcode::SD,
                    sd_a,
                    sd_b,
                    sd_c,
                    op_a == 0,
                    rand_mem_access(rng, clk, true, cross, Some(sd_a)),
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_read(rng, clk, 4, cross, sd_a),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, sd_b),
                    op_c: sd_c,
                    is_untrusted,
                },
            ));

            // LoadByte (LB + LBU, all 8 byte offsets)
            let (lb_b, lb_c) = rand_addr_pair(rng, false);
            let lb_op = if i % 2 == 0 { Opcode::LB } else { Opcode::LBU };
            record.memory_load_byte_events.push((
                MemInstrEvent::new(
                    clk,
                    pc,
                    lb_op,
                    rng.gen(),
                    lb_b,
                    lb_c,
                    op_a == 0,
                    rand_mem_access(rng, clk, false, cross, None),
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 4, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, lb_b),
                    op_c: lb_c,
                    is_untrusted,
                },
            ));

            // StoreByte (all 8 byte offsets, low/high byte negative/positive increment)
            let (sb_b, sb_c) = rand_addr_pair(rng, false);
            let sb_a: u64 = rng.gen();
            let sb_addr = sb_b.wrapping_add(sb_c);
            let mut sb_mem = rand_mem_access(rng, clk, true, cross, None);
            if let MemoryRecordEnum::Write(ref mut w) = sb_mem {
                let shift = (sb_addr % 8) * 8;
                w.value = ((sb_a & 0xFF) << shift) | (w.prev_value & !(0xFF << shift));
            }
            record.memory_store_byte_events.push((
                MemInstrEvent::new(clk, pc, Opcode::SB, sb_a, sb_b, sb_c, op_a == 0, sb_mem),
                ITypeRecord {
                    op_a,
                    a: rand_reg_read(rng, clk, 4, cross, sb_a),
                    op_b,
                    b: rand_reg_read(rng, clk, 3, cross, sb_b),
                    op_c: sb_c,
                    is_untrusted,
                },
            ));
        }
        record
    }

    async fn assert_alu_chips_match_cpu<M: TrustMode + Default>(
        record: &ExecutionRecord,
        scope: &sp1_gpu_cudart::TaskScope,
    ) {
        assert_chip_matches_cpu(&SubChip::<M>::default(), record, scope, "Sub").await;
        assert_chip_matches_cpu(&AddwChip::<M>::default(), record, scope, "Addw").await;
        assert_chip_matches_cpu(&LtChip::<M>::default(), record, scope, "Lt").await;
        assert_chip_matches_cpu(&MulChip::<M>::default(), record, scope, "Mul").await;
        assert_chip_matches_cpu(&ShiftLeftChip::<M>::default(), record, scope, "ShiftLeft").await;
        assert_chip_matches_cpu(&ShiftRightChip::<M>::default(), record, scope, "ShiftRight").await;
    }

    #[tokio::test]
    async fn test_riscv_alu_tracegen_matches_cpu() {
        sp1_gpu_cudart::spawn(move |scope| async move {
            let mut rng = StdRng::seed_from_u64(0xA1B2_C3D4);
            for n in [1usize, 37, 290, 3000] {
                let record = build_test_record(&mut rng, false, n);
                assert_alu_chips_match_cpu::<SupervisorMode>(&record, &scope).await;
                let record = build_test_record(&mut rng, true, n);
                assert_alu_chips_match_cpu::<UserMode>(&record, &scope).await;
            }
        })
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_riscv_core_ops_tracegen_matches_cpu() {
        sp1_gpu_cudart::spawn(move |scope| async move {
            let mut rng = StdRng::seed_from_u64(0xC0DE_5050);
            for &n in &[1usize, 37, 290] {
                let sup_record = build_test_record(&mut rng, false, n);
                assert_chip_matches_cpu(
                    &AddiChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "Addi",
                )
                .await;
                assert_chip_matches_cpu(
                    &AddChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "Add",
                )
                .await;
                assert_chip_matches_cpu(
                    &BitwiseChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "Bitwise",
                )
                .await;
                assert_chip_matches_cpu(
                    &BranchChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "Branch",
                )
                .await;
                assert_chip_matches_cpu(
                    &LoadDoubleChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "LoadDouble",
                )
                .await;
                assert_chip_matches_cpu(
                    &StoreDoubleChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "StoreDouble",
                )
                .await;
                assert_chip_matches_cpu(
                    &LoadByteChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "LoadByte",
                )
                .await;
                assert_chip_matches_cpu(
                    &StoreByteChip::<SupervisorMode>::default(),
                    &sup_record,
                    &scope,
                    "StoreByte",
                )
                .await;

                let usr_record = build_test_record(&mut rng, true, n);
                assert_chip_matches_cpu(
                    &AddiChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "AddiUser",
                )
                .await;
                assert_chip_matches_cpu(
                    &AddChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "AddUser",
                )
                .await;
                assert_chip_matches_cpu(
                    &BitwiseChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "BitwiseUser",
                )
                .await;
                assert_chip_matches_cpu(
                    &BranchChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "BranchUser",
                )
                .await;
                assert_chip_matches_cpu(
                    &LoadDoubleChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "LoadDoubleUser",
                )
                .await;
                assert_chip_matches_cpu(
                    &StoreDoubleChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "StoreDoubleUser",
                )
                .await;
                assert_chip_matches_cpu(
                    &LoadByteChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "LoadByteUser",
                )
                .await;
                assert_chip_matches_cpu(
                    &StoreByteChip::<UserMode>::default(),
                    &usr_record,
                    &scope,
                    "StoreByteUser",
                )
                .await;
            }
        })
        .await
        .unwrap();
    }
}
