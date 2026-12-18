mod core_ops;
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
            Self::Addi(chip) => chip.supports_device_main_tracegen(),
            Self::AddiUser(chip) => chip.supports_device_main_tracegen(),
            Self::Add(chip) => chip.supports_device_main_tracegen(),
            Self::AddUser(chip) => chip.supports_device_main_tracegen(),
            Self::Bitwise(chip) => chip.supports_device_main_tracegen(),
            Self::BitwiseUser(chip) => chip.supports_device_main_tracegen(),
            Self::Branch(chip) => chip.supports_device_main_tracegen(),
            Self::BranchUser(chip) => chip.supports_device_main_tracegen(),
            Self::LoadDouble(chip) => chip.supports_device_main_tracegen(),
            Self::LoadDoubleUser(chip) => chip.supports_device_main_tracegen(),
            Self::StoreDouble(chip) => chip.supports_device_main_tracegen(),
            Self::StoreDoubleUser(chip) => chip.supports_device_main_tracegen(),
            Self::LoadByte(chip) => chip.supports_device_main_tracegen(),
            Self::LoadByteUser(chip) => chip.supports_device_main_tracegen(),
            Self::StoreByte(chip) => chip.supports_device_main_tracegen(),
            Self::StoreByteUser(chip) => chip.supports_device_main_tracegen(),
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
            Self::Addi(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::AddiUser(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::Add(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::AddUser(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::Bitwise(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::BitwiseUser(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::Branch(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::BranchUser(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::LoadDouble(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::LoadDoubleUser(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::StoreDouble(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::StoreDoubleUser(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::LoadByte(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::LoadByteUser(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::StoreByte(chip) => chip.generate_trace_device(input, output, scope).await,
            Self::StoreByteUser(chip) => chip.generate_trace_device(input, output, scope).await,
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
            Self::Addi(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::AddiUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::Add(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::AddUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::Bitwise(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::BitwiseUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::Branch(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::BranchUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::LoadDouble(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::LoadDoubleUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::StoreDouble(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::StoreDoubleUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::LoadByte(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::LoadByteUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::StoreByte(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            Self::StoreByteUser(chip) => {
                chip.generate_trace_device_into(input, output, dst_ptr, height, scope).await
            }
            _ => unimplemented!(),
        }
    }

    fn packed_device_events_len(&self, input: &Self::Record) -> Option<(usize, usize)> {
        match self {
            Self::Addi(chip) => chip.packed_device_events_len(input),
            Self::AddiUser(chip) => chip.packed_device_events_len(input),
            Self::Add(chip) => chip.packed_device_events_len(input),
            Self::AddUser(chip) => chip.packed_device_events_len(input),
            Self::Bitwise(chip) => chip.packed_device_events_len(input),
            Self::BitwiseUser(chip) => chip.packed_device_events_len(input),
            Self::Branch(chip) => chip.packed_device_events_len(input),
            Self::BranchUser(chip) => chip.packed_device_events_len(input),
            Self::LoadDouble(chip) => chip.packed_device_events_len(input),
            Self::LoadDoubleUser(chip) => chip.packed_device_events_len(input),
            Self::StoreDouble(chip) => chip.packed_device_events_len(input),
            Self::StoreDoubleUser(chip) => chip.packed_device_events_len(input),
            Self::LoadByte(chip) => chip.packed_device_events_len(input),
            Self::LoadByteUser(chip) => chip.packed_device_events_len(input),
            Self::StoreByte(chip) => chip.packed_device_events_len(input),
            Self::StoreByteUser(chip) => chip.packed_device_events_len(input),
            _ => None,
        }
    }

    fn pack_device_events_into(&self, input: &Self::Record, dst: &mut [core::mem::MaybeUninit<F>]) {
        match self {
            Self::Addi(chip) => chip.pack_device_events_into(input, dst),
            Self::AddiUser(chip) => chip.pack_device_events_into(input, dst),
            Self::Add(chip) => chip.pack_device_events_into(input, dst),
            Self::AddUser(chip) => chip.pack_device_events_into(input, dst),
            Self::Bitwise(chip) => chip.pack_device_events_into(input, dst),
            Self::BitwiseUser(chip) => chip.pack_device_events_into(input, dst),
            Self::Branch(chip) => chip.pack_device_events_into(input, dst),
            Self::BranchUser(chip) => chip.pack_device_events_into(input, dst),
            Self::LoadDouble(chip) => chip.pack_device_events_into(input, dst),
            Self::LoadDoubleUser(chip) => chip.pack_device_events_into(input, dst),
            Self::StoreDouble(chip) => chip.pack_device_events_into(input, dst),
            Self::StoreDoubleUser(chip) => chip.pack_device_events_into(input, dst),
            Self::LoadByte(chip) => chip.pack_device_events_into(input, dst),
            Self::LoadByteUser(chip) => chip.pack_device_events_into(input, dst),
            Self::StoreByte(chip) => chip.pack_device_events_into(input, dst),
            Self::StoreByteUser(chip) => chip.pack_device_events_into(input, dst),
            _ => unimplemented!(),
        }
    }

    unsafe fn launch_packed_tracegen_device_into(
        &self,
        dst_ptr: usize,
        height: usize,
        events_device_ptr: *const u8,
        nb_events: usize,
        scope: &TaskScope,
    ) {
        match self {
            Self::Addi(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::AddiUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::Add(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::AddUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::Bitwise(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::BitwiseUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::Branch(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::BranchUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::LoadDouble(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::LoadDoubleUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::StoreDouble(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::StoreDoubleUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::LoadByte(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::LoadByteUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::StoreByte(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            Self::StoreByteUser(chip) => chip.launch_packed_tracegen_device_into(
                dst_ptr,
                height,
                events_device_ptr,
                nb_events,
                scope,
            ),
            _ => unimplemented!(),
        }
    }
}
