use core::mem::{offset_of, size_of};

use slop_air::BaseAir;
use slop_alloc::mem::CopyError;
use slop_alloc::Buffer;
use slop_tensor::Tensor;
use sp1_core_executor::{events::PrecompileEvent, SyscallCode};
use sp1_core_machine::syscall::precompiles::keccak256::{
    columns::{KeccakMemCols, NUM_KECCAK_MEM_COLS},
    KeccakPermuteChip,
};
use sp1_gpu_cudart::{args, DeviceMle, TaskScope, TracegenRiscvKeccakPermuteKernel};
use sp1_hypercube::air::MachineAir;

use crate::{CudaTracegenAir, F};

// Compile-time verification that Rust's `KeccakMemCols<u8>` matches the column offsets hardcoded
// in `sp1-gpu/crates/sys/lib/tracegen/riscv/keccak_permute.cu`.
const _: () = {
    assert!(NUM_KECCAK_MEM_COLS == 2640);
    assert!(size_of::<KeccakMemCols<u8>>() == 2640);
    assert!(offset_of!(KeccakMemCols<u8>, keccak) == 0);
    assert!(offset_of!(KeccakMemCols<u8>, clk_high) == 2633);
    assert!(offset_of!(KeccakMemCols<u8>, clk_low) == 2634);
    assert!(offset_of!(KeccakMemCols<u8>, state_addr) == 2635);
    assert!(offset_of!(KeccakMemCols<u8>, index) == 2638);
    assert!(offset_of!(KeccakMemCols<u8>, is_real) == 2639);
};

/// Compact host-to-device representation of one Keccak permutation event (224 bytes vs 253 KiB
/// expanded trace — >1,100x PCIe H2D compression).
#[repr(C)]
#[derive(Clone, Copy)]
struct KeccakPermuteGpuEvent {
    pre_state: [u64; 25],
    clk: u64,
    state_addr: u64,
    is_real: u32,
    _pad: u32,
}

const _: () = assert!(size_of::<KeccakPermuteGpuEvent>() == 224);

async fn launch_keccak_permute_into(
    input: &sp1_core_executor::ExecutionRecord,
    dst_ptr: usize,
    height: usize,
    scope: &TaskScope,
) -> Result<(), CopyError> {
    let raw_events = input.get_precompile_events(SyscallCode::KECCAK_PERMUTE);
    let nb_events = raw_events.len();

    let mut packed = Vec::with_capacity(nb_events);
    for (syscall_ev, precompile_ev) in raw_events {
        if let PrecompileEvent::KeccakPermute(ev) = precompile_ev {
            if syscall_ev.trap_error.is_none() {
                packed.push(KeccakPermuteGpuEvent {
                    pre_state: ev.pre_state,
                    clk: ev.clk,
                    state_addr: ev.state_addr,
                    is_real: 1,
                    _pad: 0,
                });
            } else {
                packed.push(KeccakPermuteGpuEvent {
                    pre_state: [0u64; 25],
                    clk: 0,
                    state_addr: 0,
                    is_real: 0,
                    _pad: 0,
                });
            }
        } else {
            unreachable!("expected PrecompileEvent::KeccakPermute");
        }
    }

    let events_device = {
        let mut buf = Buffer::<KeccakPermuteGpuEvent, TaskScope>::try_with_capacity_in(
            packed.len(),
            scope.clone(),
        )
        .unwrap();
        if !packed.is_empty() {
            buf.extend_from_host_slice(&packed)?;
        }
        buf
    };

    if height > 0 {
        unsafe {
            const BLOCK_DIM: usize = 192; // 8 events * 24 rounds = 192 rows/block
            let grid_dim = height.div_ceil(BLOCK_DIM);
            let args = args!(dst_ptr as *mut F, height, events_device.as_ptr(), nb_events);
            scope
                .launch_kernel(
                    TaskScope::tracegen_riscv_keccak_permute_kernel(),
                    grid_dim,
                    BLOCK_DIM,
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    Ok(())
}

impl CudaTracegenAir<F> for KeccakPermuteChip {
    fn supports_device_main_tracegen(&self) -> bool {
        true
    }

    async fn generate_trace_device_into(
        &self,
        input: &Self::Record,
        _output: &mut Self::Record,
        dst_ptr: usize,
        height: usize,
        scope: &TaskScope,
    ) -> Result<(), CopyError> {
        launch_keccak_permute_into(input, dst_ptr, height, scope).await
    }

    async fn generate_trace_device(
        &self,
        input: &Self::Record,
        _output: &mut Self::Record,
        scope: &TaskScope,
    ) -> Result<DeviceMle<F>, CopyError> {
        let width = <Self as BaseAir<F>>::width(self);
        let height = <Self as MachineAir<F>>::num_rows(self, input)
            .expect("num_rows(...) should be Some(_)");
        let mut trace = Tensor::<F, TaskScope>::with_sizes_in([width, height], scope.clone());
        unsafe { trace.assume_init() };
        let dst_ptr = trace.as_mut_ptr() as usize;
        launch_keccak_permute_into(input, dst_ptr, height, scope).await?;
        Ok(DeviceMle::from(trace))
    }
}

#[cfg(test)]
mod tests {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_tensor::Tensor;
    use sp1_core_executor::{
        events::{KeccakPermuteEvent, PrecompileEvent, SyscallEvent},
        ExecutionRecord, SyscallCode, TrapError,
    };
    use sp1_core_machine::syscall::precompiles::keccak256::KeccakPermuteChip;
    use sp1_hypercube::air::MachineAir;

    use crate::{CudaTracegenAir, F};

    #[tokio::test]
    async fn test_keccak_permute_tracegen_matches_cpu() {
        sp1_gpu_cudart::spawn(move |scope| async move {
            let mut rng = StdRng::seed_from_u64(0xBEEF_CAFE);
            for &num_events in &[1usize, 7, 19, 32] {
                let mut record = ExecutionRecord::default();
                let mut evs = Vec::with_capacity(num_events);
                for i in 0..num_events {
                    let mut pre_state = [0u64; 25];
                    for w in pre_state.iter_mut() {
                        *w = rng.gen();
                    }
                    let trap_error = if i == num_events / 2 && num_events > 2 {
                        Some(TrapError::PagePermissionViolation(1))
                    } else {
                        None
                    };
                    let syscall_ev = SyscallEvent {
                        pc: 0,
                        next_pc: 4,
                        clk: 0,
                        should_send: true,
                        syscall_code: SyscallCode::KECCAK_PERMUTE,
                        syscall_id: 0,
                        arg1: 0,
                        arg2: 0,
                        op_a_value: 0,
                        exit_code: 0,
                        sig_return_pc_record: None,
                        trap_result: None,
                        trap_error,
                    };
                    let ev = KeccakPermuteEvent {
                        clk: rng.gen::<u64>() & 0x0000_FFFF_FFFF_FFFF,
                        pre_state,
                        post_state: [0u64; 25],
                        state_read_records: Vec::new(),
                        state_write_records: Vec::new(),
                        state_addr: rng.gen::<u64>() & 0x0000_FFFF_FFFF_FFF8,
                        local_mem_access: Vec::new(),
                        local_page_prot_access: Vec::new(),
                        page_prot_records: Default::default(),
                    };
                    evs.push((syscall_ev, PrecompileEvent::KeccakPermute(ev)));
                }
                record
                    .precompile_events
                    .events
                    .entry(SyscallCode::KECCAK_PERMUTE)
                    .or_default()
                    .extend(evs);

                let chip = KeccakPermuteChip;
                let cpu_trace = chip.generate_trace(&record, &mut ExecutionRecord::default());
                let cpu_tensor = Tensor::<F>::from(cpu_trace);

                let gpu_mle = chip
                    .generate_trace_device(&record, &mut ExecutionRecord::default(), &scope)
                    .await
                    .unwrap();
                let gpu_tensor = gpu_mle.to_host().unwrap().into_guts();

                assert_eq!(
                    cpu_tensor.sizes(),
                    gpu_tensor.sizes(),
                    "size mismatch for n={num_events}"
                );
                let height = cpu_tensor.sizes()[0];
                let width = cpu_tensor.sizes()[1];
                let cpu_s = cpu_tensor.as_slice();
                let gpu_s = gpu_tensor.as_slice();
                for r in 0..height {
                    for c in 0..width {
                        let idx = r * width + c;
                        assert_eq!(
                            cpu_s[idx], gpu_s[idx],
                            "mismatch for n={num_events} at row={r}, col={c}"
                        );
                    }
                }
            }
        })
        .await
        .unwrap();
    }
}
