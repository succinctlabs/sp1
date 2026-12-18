mod global;
mod keccak_permute;

use slop_alloc::mem::CopyError;
use sp1_core_machine::riscv::RiscvAir;
use sp1_gpu_cudart::{DeviceMle, TaskScope};
use sp1_hypercube::{air::MachineAir, Machine, MachineRecord};

use crate::{CudaTracegenAir, F};

impl CudaTracegenAir<F> for RiscvAir<F> {
    fn byte_lookups_deferred(record: &Self::Record) -> bool {
        record.byte_lookups_deferred
    }

    fn prepare_record(machine: &Machine<F, Self>, record: &mut Self::Record) {
        // Keep the CPU dependency implementation available for A/B measurements.
        // This switch is read only by the GPU backend. User-mode programs and
        // records without the Global GPU optimization retain the existing path.
        if std::env::var("SP1_GPU_TRACE_LOOKUPS").as_deref() == Ok("0")
            || record.program.enable_untrusted_programs
            || !record.global_dependencies_opt
        {
            machine.generate_dependencies(std::iter::once(record), None);
            return;
        }
        assert!(!record.byte_lookups_deferred, "record already prepared");
        assert!(record.byte_lookups.is_empty(), "expected a raw execution record");
        assert!(record.global_interaction_events.is_empty(), "expected raw structural events");
        record.byte_lookups_deferred = true;

        for chip in machine.chips() {
            if matches!(chip.air.as_ref(), Self::Global(_)) {
                record.public_values.global_count =
                    record.global_interaction_events.len().try_into().unwrap();
                continue;
            }
            // These chips create the structural events consumed by Global.
            let structural = matches!(
                chip.air.as_ref(),
                Self::MemoryLocal(_)
                    | Self::MemoryGlobalInit(_)
                    | Self::MemoryGlobalFinal(_)
                    | Self::PageProtLocal(_)
                    | Self::PageProtGlobalInit(_)
                    | Self::PageProtGlobalFinal(_)
                    | Self::SyscallCore(_)
                    | Self::SyscallPrecompile(_)
                    | Self::SyscallCoreUser(_)
                    | Self::SyscallPrecompileUser(_)
            );
            // Lookup tables retain public-value sends. Global's nine lookups
            // are counted from its native GPU trace along with the other producers.
            let retained = matches!(chip.air.as_ref(), Self::ByteLookup(_) | Self::RangeLookup(_));
            if structural || retained {
                let mut output = Self::Record::default();
                chip.generate_dependencies(record, &mut output);
                if structural {
                    output.byte_lookups.clear();
                }
                record.append(&mut output);
            }
        }
    }

    fn supports_device_main_tracegen(&self) -> bool {
        match self {
            Self::Global(chip) => chip.supports_device_main_tracegen(),
            Self::KeccakP(chip) => chip.supports_device_main_tracegen(),
            // Other chips don't have `CudaTracegenAir` implemented yet.
            _ => false,
        }
    }

    async fn generate_trace_device(
        &self,
        input: &Self::Record,
        output: &mut Self::Record,
        scope: &TaskScope,
    ) -> Result<DeviceMle<F>, CopyError> {
        match self {
            Self::Global(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::KeccakP(chip) => chip.generate_trace_device(input, output, scope).await,
            // Other chips don't have `CudaTracegenAir` implemented yet.
            _ => unimplemented!(),
        }
    }

    async fn generate_trace_device_into(
        &self,
        input: &Self::Record,
        output: &mut Self::Record,
        dst_ptr: usize,
        height: usize,
        scope: &TaskScope,
    ) -> Result<(), CopyError> {
        match self {
            Self::Global(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::KeccakP(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            _ => unimplemented!(),
        }
    }
}
