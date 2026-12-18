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
        bitwise::{BitwiseChip, BitwiseCols},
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
    operations::{AddressOperation, BitwiseU16Operation, LtOperationSigned, LtOperationUnsigned},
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
};

#[inline(always)]
fn pack_reg_ts(rec: RegisterAccessRecord) -> (u64, u64) {
    let diff_low = rec.diff_minus_one & 0xFFFF;
    (rec.prev_value, (rec.prev_low as u64) | ((diff_low as u64) << 32))
}

#[inline(always)]
fn pack_u16_low_bytes(x: u64) -> u32 {
    let b0 = (x & 0xFF) as u32;
    let b1 = ((x >> 16) & 0xFF) as u32;
    let b2 = ((x >> 32) & 0xFF) as u32;
    let b3 = ((x >> 48) & 0xFF) as u32;
    b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

#[inline(always)]
fn pack_events_into<E: Sync, P: Copy + Send>(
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
unsafe fn launch_packed_kernel(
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
    clk: u64,
    pc: u64,
    a_prev_value: u64,
    b_prev_value: u64,
    c_imm: u64,
    add_val: u64,
    a_ts_packed: u64,
    b_ts_packed: u64,
    op_b: u32,
    flags: u32,
}
const _: () = assert!(size_of::<RiscvAddiGpuEvent>() == 72);

#[inline(always)]
fn pack_addi_event(
    (ev, rec): &(sp1_core_executor::events::AluEvent, sp1_core_executor::ITypeRecord),
) -> RiscvAddiGpuEvent {
    let (a_prev_value, a_ts_packed) = pack_reg_ts(rec.a);
    let (b_prev_value, b_ts_packed) = pack_reg_ts(rec.b);
    let flags = (rec.op_a as u32) | (u32::from(!rec.is_untrusted) << 8);
    RiscvAddiGpuEvent {
        clk: ev.clk,
        pc: ev.pc,
        a_prev_value,
        b_prev_value,
        c_imm: rec.op_c,
        add_val: ev.b.wrapping_add(ev.c),
        a_ts_packed,
        b_ts_packed,
        op_b: rec.op_b as u32,
        flags,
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
    clk: u64,
    pc: u64,
    a_prev_value: u64,
    b_prev_value: u64,
    c_prev_value: u64,
    add_val: u64,
    a_ts_packed: u64,
    b_ts_packed: u64,
    c_ts_packed: u64,
    op_b: u32,
    op_c: u32,
    flags: u32,
    _pad: u32,
}
const _: () = assert!(size_of::<RiscvAddGpuEvent>() == 88);

#[inline(always)]
fn pack_add_event(
    (ev, rec): &(sp1_core_executor::events::AluEvent, sp1_core_executor::RTypeRecord),
) -> RiscvAddGpuEvent {
    let (a_prev_value, a_ts_packed) = pack_reg_ts(rec.a);
    let (b_prev_value, b_ts_packed) = pack_reg_ts(rec.b);
    let (c_prev_value, c_ts_packed) = pack_reg_ts(rec.c);
    let flags = (rec.op_a as u32) | (u32::from(!rec.is_untrusted) << 8);
    RiscvAddGpuEvent {
        clk: ev.clk,
        pc: ev.pc,
        a_prev_value,
        b_prev_value,
        c_prev_value,
        add_val: ev.b.wrapping_add(ev.c),
        a_ts_packed,
        b_ts_packed,
        c_ts_packed,
        op_b: rec.op_b as u32,
        op_c: rec.op_c as u32,
        flags,
        _pad: 0,
    }
}

impl_packed_core_chip!(
    AddChip,
    add_events,
    RiscvAddGpuEvent,
    pack_add_event,
    TaskScope::tracegen_riscv_add_kernel
);

// ---------------------------------------------------------------------------
// 3. BitwiseChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvBitwiseGpuEvent {
    clk: u64,
    pc: u64,
    a_prev_value: u64,
    b_prev_value: u64,
    op_c_word: u64,
    c_prev_value: u64,
    res_a: u64,
    a_ts_packed: u64,
    b_ts_packed: u64,
    c_ts_packed: u64,
    b_low_bytes: u32,
    c_low_bytes: u32,
    op_b: u32,
    flags: u32,
}
const _: () = assert!(size_of::<RiscvBitwiseGpuEvent>() == 96);

#[inline(always)]
fn pack_bitwise_event(
    (ev, rec): &(sp1_core_executor::events::AluEvent, sp1_core_executor::ALUTypeRecord),
) -> RiscvBitwiseGpuEvent {
    let (a_prev_value, a_ts_packed) = pack_reg_ts(rec.a);
    let (b_prev_value, b_ts_packed) = pack_reg_ts(rec.b);
    let (imm_c, c_prev_value, c_ts_packed) = if rec.is_imm {
        (1u32, rec.op_c, 0u64)
    } else {
        let (v, ts) = pack_reg_ts(rec.c);
        (0u32, v, ts)
    };
    let op_tag: u32 = match ev.opcode {
        Opcode::XOR => 0,
        Opcode::OR => 1,
        Opcode::AND => 2,
        _ => 3,
    };
    let flags =
        (rec.op_a as u32) | (u32::from(!rec.is_untrusted) << 8) | (imm_c << 9) | (op_tag << 10);
    RiscvBitwiseGpuEvent {
        clk: ev.clk,
        pc: ev.pc,
        a_prev_value,
        b_prev_value,
        op_c_word: rec.op_c,
        c_prev_value,
        res_a: ev.a,
        a_ts_packed,
        b_ts_packed,
        c_ts_packed,
        b_low_bytes: pack_u16_low_bytes(ev.b),
        c_low_bytes: pack_u16_low_bytes(ev.c),
        op_b: rec.op_b as u32,
        flags,
    }
}

impl_packed_core_chip!(
    BitwiseChip,
    bitwise_events,
    RiscvBitwiseGpuEvent,
    pack_bitwise_event,
    TaskScope::tracegen_riscv_bitwise_kernel
);

// ---------------------------------------------------------------------------
// 4. BranchChip
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct RiscvBranchGpuEvent {
    clk: u64,
    pc: u64,
    next_pc: u64,
    a_prev_value: u64,
    b_prev_value: u64,
    c_imm: u64,
    ev_a: u64,
    ev_b: u64,
    a_ts_packed: u64,
    b_ts_packed: u64,
    op_b: u32,
    flags: u32,
}
const _: () = assert!(size_of::<RiscvBranchGpuEvent>() == 88);

#[inline(always)]
fn pack_branch_event(
    (ev, rec): &(sp1_core_executor::events::BranchEvent, sp1_core_executor::ITypeRecord),
) -> RiscvBranchGpuEvent {
    let (a_prev_value, a_ts_packed) = pack_reg_ts(rec.a);
    let (b_prev_value, b_ts_packed) = pack_reg_ts(rec.b);
    let op_tag: u32 = match ev.opcode {
        Opcode::BEQ => 0,
        Opcode::BNE => 1,
        Opcode::BLT => 2,
        Opcode::BGE => 3,
        Opcode::BLTU => 4,
        Opcode::BGEU => 5,
        _ => unreachable!("unexpected branch opcode {:?}", ev.opcode),
    };
    let flags = (rec.op_a as u32) | (u32::from(!rec.is_untrusted) << 8) | (op_tag << 9);
    RiscvBranchGpuEvent {
        clk: ev.clk,
        pc: ev.pc,
        next_pc: ev.next_pc,
        a_prev_value,
        b_prev_value,
        c_imm: rec.op_c,
        ev_a: ev.a,
        ev_b: ev.b,
        a_ts_packed,
        b_ts_packed,
        op_b: rec.op_b as u32,
        flags,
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
    clk: u64,
    pc: u64,
    a_prev_value: u64,
    b_prev_value: u64,
    c_imm: u64,
    mem_prev_value: u64,
    mem_prev_ts: u64,
    mem_cur_ts: u64,
    addr: u64,
    a_ts_packed: u64,
    b_ts_packed: u64,
    op_b: u32,
    flags: u32,
}
const _: () = assert!(size_of::<RiscvLoadStoreDoubleGpuEvent>() == 96);

#[inline(always)]
fn pack_load_store_double_event(
    (ev, rec): &(sp1_core_executor::events::MemInstrEvent, sp1_core_executor::ITypeRecord),
) -> RiscvLoadStoreDoubleGpuEvent {
    let (a_prev_value, a_ts_packed) = pack_reg_ts(rec.a);
    let (b_prev_value, b_ts_packed) = pack_reg_ts(rec.b);
    let mem_prev = ev.mem_access.previous_record();
    let mem_cur = ev.mem_access.current_record();
    let flags = (rec.op_a as u32) | (u32::from(!rec.is_untrusted) << 8);
    RiscvLoadStoreDoubleGpuEvent {
        clk: ev.clk,
        pc: ev.pc,
        a_prev_value,
        b_prev_value,
        c_imm: rec.op_c,
        mem_prev_value: mem_prev.value,
        mem_prev_ts: mem_prev.timestamp,
        mem_cur_ts: mem_cur.timestamp,
        addr: ev.b.wrapping_add(ev.c),
        a_ts_packed,
        b_ts_packed,
        op_b: rec.op_b as u32,
        flags,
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
    clk: u64,
    pc: u64,
    a_prev_value: u64,
    b_prev_value: u64,
    c_imm: u64,
    mem_prev_value: u64,
    mem_prev_ts: u64,
    mem_cur_ts: u64,
    addr: u64,
    mem_val: u64,
    a_ts_packed: u64,
    b_ts_packed: u64,
    op_b: u32,
    flags: u32,
}
const _: () = assert!(size_of::<RiscvLoadByteGpuEvent>() == 104);

#[inline(always)]
fn pack_load_byte_event(
    (ev, rec): &(sp1_core_executor::events::MemInstrEvent, sp1_core_executor::ITypeRecord),
) -> RiscvLoadByteGpuEvent {
    let (a_prev_value, a_ts_packed) = pack_reg_ts(rec.a);
    let (b_prev_value, b_ts_packed) = pack_reg_ts(rec.b);
    let mem_prev = ev.mem_access.previous_record();
    let mem_cur = ev.mem_access.current_record();
    let flags = (rec.op_a as u32)
        | (u32::from(!rec.is_untrusted) << 8)
        | (u32::from(ev.opcode == Opcode::LB) << 9);
    RiscvLoadByteGpuEvent {
        clk: ev.clk,
        pc: ev.pc,
        a_prev_value,
        b_prev_value,
        c_imm: rec.op_c,
        mem_prev_value: mem_prev.value,
        mem_prev_ts: mem_prev.timestamp,
        mem_cur_ts: mem_cur.timestamp,
        addr: ev.b.wrapping_add(ev.c),
        mem_val: ev.mem_access.value(),
        a_ts_packed,
        b_ts_packed,
        op_b: rec.op_b as u32,
        flags,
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
    clk: u64,
    pc: u64,
    a_prev_value: u64,
    b_prev_value: u64,
    c_imm: u64,
    mem_prev_value: u64,
    mem_prev_ts: u64,
    mem_cur_ts: u64,
    addr: u64,
    mem_val: u64,
    a_ts_packed: u64,
    b_ts_packed: u64,
    op_b: u32,
    flags: u32,
}
const _: () = assert!(size_of::<RiscvStoreByteGpuEvent>() == 104);

#[inline(always)]
fn pack_store_byte_event(
    (ev, rec): &(sp1_core_executor::events::MemInstrEvent, sp1_core_executor::ITypeRecord),
) -> RiscvStoreByteGpuEvent {
    let (a_prev_value, a_ts_packed) = pack_reg_ts(rec.a);
    let (b_prev_value, b_ts_packed) = pack_reg_ts(rec.b);
    let mem_prev = ev.mem_access.previous_record();
    let mem_cur = ev.mem_access.current_record();
    let reg_low_byte = (ev.a & 0xFF) as u32;
    let flags = (rec.op_a as u32) | (u32::from(!rec.is_untrusted) << 8) | (reg_low_byte << 16);
    RiscvStoreByteGpuEvent {
        clk: ev.clk,
        pc: ev.pc,
        a_prev_value,
        b_prev_value,
        c_imm: rec.op_c,
        mem_prev_value: mem_prev.value,
        mem_prev_ts: mem_prev.timestamp,
        mem_cur_ts: mem_cur.timestamp,
        addr: ev.b.wrapping_add(ev.c),
        mem_val: ev.mem_access.value(),
        a_ts_packed,
        b_ts_packed,
        op_b: rec.op_b as u32,
        flags,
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
        alu::{add::AddChip, addi::AddiChip, bitwise::BitwiseChip},
        control_flow::BranchChip,
        memory::{
            load::{load_byte::LoadByteChip, load_double::LoadDoubleChip},
            store::{store_byte::StoreByteChip, store_double::StoreDoubleChip},
        },
        SupervisorMode, UserMode,
    };
    use std::sync::Arc;

    use crate::{CudaTracegenAir, F};

    fn rand_reg_read(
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
        sp1_core_executor::events::RegisterAccessRecord::from_memory_record(MemoryRecordEnum::Read(
            MemoryReadRecord {
                value: rng.gen(),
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
    ) -> MemoryRecordEnum {
        let cur_ts = clk + 3;
        let prev_ts = if cross_high && (cur_ts >> 24) > 0 {
            let hi_delta = 1 + (rng.gen::<u64>() % (cur_ts >> 24).min(1000));
            (((cur_ts >> 24) - hi_delta) << 24) | (rng.gen::<u64>() & 0xFF_FFFF)
        } else {
            let low = cur_ts & 0xFF_FFFF;
            let delta = 1 + (rng.gen::<u64>() % low.min(50000).max(1));
            cur_ts - delta
        };
        if is_write {
            MemoryRecordEnum::Write(MemoryWriteRecord {
                value: rng.gen(),
                timestamp: cur_ts,
                prev_value: rng.gen(),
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
        // Ensure b.wrapping_add(c) is in [2^16, 2^48)
        let mut target = (rng.gen::<u64>() & 0x0000_FFFF_FFFF_FFFF).max(1 << 17);
        if align8 {
            target &= !7u64;
        }
        let c = rng.gen::<u64>() & 0xFFFF_FFFF;
        let b = target.wrapping_sub(c);
        (b, c)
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
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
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
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
                    op_c: op_c_reg,
                    c: rand_reg_read(rng, clk, 3, cross),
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
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
                    op_c: if is_imm { c_val } else { op_c_reg as u64 },
                    c: if is_imm {
                        sp1_core_executor::events::RegisterAccessRecord::default()
                    } else {
                        rand_reg_read(rng, clk, 3, cross)
                    },
                    is_imm,
                    is_untrusted,
                },
            ));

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
            let next_pc = (rng.gen::<u64>() & 0x0000_FFFF_FFFF_FFFC).max(4);
            record.branch_events.push((
                BranchEvent {
                    clk,
                    pc,
                    next_pc,
                    opcode: br_op,
                    a: br_a,
                    b: br_b,
                    c: c_val,
                    op_a_0: op_a == 0,
                },
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
                    op_c: c_val,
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
                    rand_mem_access(rng, clk, false, cross),
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
                    op_c: ld_c,
                    is_untrusted,
                },
            ));

            let (sd_b, sd_c) = rand_addr_pair(rng, true);
            record.memory_store_double_events.push((
                MemInstrEvent::new(
                    clk,
                    pc,
                    Opcode::SD,
                    rng.gen(),
                    sd_b,
                    sd_c,
                    op_a == 0,
                    rand_mem_access(rng, clk, true, cross),
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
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
                    rand_mem_access(rng, clk, false, cross),
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
                    op_c: lb_c,
                    is_untrusted,
                },
            ));

            // StoreByte (all 8 byte offsets, low/high byte negative/positive increment)
            let (sb_b, sb_c) = rand_addr_pair(rng, false);
            record.memory_store_byte_events.push((
                MemInstrEvent::new(
                    clk,
                    pc,
                    Opcode::SB,
                    rng.gen(),
                    sb_b,
                    sb_c,
                    op_a == 0,
                    rand_mem_access(rng, clk, true, cross),
                ),
                ITypeRecord {
                    op_a,
                    a: rand_reg_write(rng, clk, 1, cross),
                    op_b,
                    b: rand_reg_read(rng, clk, 2, cross),
                    op_c: sb_c,
                    is_untrusted,
                },
            ));
        }
        record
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
