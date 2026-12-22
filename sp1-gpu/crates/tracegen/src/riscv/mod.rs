mod core_ops;
mod global;
mod keccak_permute;
mod sha256;

use slop_alloc::mem::CopyError;
use sp1_core_machine::riscv::RiscvAir;
use sp1_gpu_cudart::{DeviceMle, TaskScope};
use sp1_hypercube::{air::MachineAir, Machine, MachineRecord};

use crate::{CudaTracegenAir, F};

/// Evaluates `$body` with `$chip` bound to the packed-event chip in `$air`, or `$default`.
macro_rules! match_packed_chip {
    ($air:expr, $chip:ident => $body:expr, _ => $default:expr) => {
        match_packed_chip!(
            @arms $air, $chip => $body, _ => $default,
            Addi, AddiUser, Add, AddUser, Sub, SubUser, Addw, AddwUser, Mul, MulUser, Lt, LtUser,
            Bitwise, BitwiseUser, ShiftLeft, ShiftLeftUser, ShiftRight, ShiftRightUser, Branch,
            BranchUser, LoadDouble, LoadDoubleUser, StoreDouble, StoreDoubleUser, LoadByte,
            LoadByteUser, StoreByte, StoreByteUser, Sha256Extend, Sha256Compress
        )
    };
    (@arms $air:expr, $chip:ident => $body:expr, _ => $default:expr, $($variant:ident),*) => {
        match $air {
            $(RiscvAir::$variant($chip) => $body,)*
            _ => $default,
        }
    };
}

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

    fn packed_device_events_len(&self, input: &Self::Record) -> Option<(usize, usize)> {
        match_packed_chip!(self, chip => chip.packed_device_events_len(input), _ => None)
    }

    fn pack_device_events_into(&self, input: &Self::Record, dst: &mut [core::mem::MaybeUninit<F>]) {
        match_packed_chip!(
            self,
            chip => chip.pack_device_events_into(input, dst),
            _ => unimplemented!()
        )
    }

    unsafe fn launch_packed_tracegen_device_into(
        &self,
        dst_ptr: usize,
        height: usize,
        events_device_ptr: *const u8,
        nb_events: usize,
        scope: &TaskScope,
    ) {
        match_packed_chip!(
            self,
            chip => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            _ => unimplemented!()
        )
    }
}
