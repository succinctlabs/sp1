use core::mem::size_of;

use slop_air::BaseAir;
use slop_alloc::mem::{CopyError, DeviceMemory};
use slop_alloc::Buffer;
use slop_tensor::Tensor;
use sp1_gpu_cudart::{args, DeviceMle, TaskScope, TracegenRecursionMemVarKernel};
use sp1_hypercube::air::MachineAir;
use sp1_recursion_executor::MemEvent;
use sp1_recursion_machine::chips::mem::{MemoryConstChip, MemoryVarChip};

use crate::{CudaTracegenAir, F};

const _: () = assert!(size_of::<MemEvent<F>>() == 4 * size_of::<F>());

async fn launch_mem_var_into<const VAR_EVENTS_PER_ROW: usize>(
    input: &sp1_recursion_executor::ExecutionRecord<F>,
    dst_ptr: usize,
    height: usize,
    scope: &TaskScope,
) -> Result<(), CopyError> {
    let events = &input.mem_var_events;
    let events_device = {
        let mut buf =
            Buffer::<MemEvent<F>, TaskScope>::try_with_capacity_in(events.len(), scope.clone())
                .unwrap();
        if !events.is_empty() {
            buf.extend_from_host_slice(events)?;
        }
        buf
    };

    if height > 0 {
        unsafe {
            const BLOCK_DIM: usize = 256;
            let grid_dim = height.div_ceil(BLOCK_DIM);
            let args = args!(
                dst_ptr as *mut F,
                height,
                events_device.as_ptr() as *const F,
                events.len(),
                VAR_EVENTS_PER_ROW
            );
            scope
                .launch_kernel(
                    TaskScope::tracegen_recursion_mem_var_kernel(),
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

impl<const VAR_EVENTS_PER_ROW: usize> CudaTracegenAir<F> for MemoryVarChip<F, VAR_EVENTS_PER_ROW> {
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
        launch_mem_var_into::<VAR_EVENTS_PER_ROW>(input, dst_ptr, height, scope).await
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
        launch_mem_var_into::<VAR_EVENTS_PER_ROW>(input, dst_ptr, height, scope).await?;
        Ok(DeviceMle::from(trace))
    }
}

impl CudaTracegenAir<F> for MemoryConstChip<F> {
    fn supports_device_main_tracegen(&self) -> bool {
        true
    }

    async fn generate_trace_device_into(
        &self,
        _input: &Self::Record,
        _output: &mut Self::Record,
        dst_ptr: usize,
        height: usize,
        scope: &TaskScope,
    ) -> Result<(), CopyError> {
        let width = <Self as BaseAir<F>>::width(self);
        let bytes = width * height * size_of::<F>();
        if bytes > 0 {
            unsafe {
                scope.write_bytes(dst_ptr as *mut u8, 0, bytes)?;
            }
        }
        Ok(())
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
        let trace = Tensor::<F, TaskScope>::zeros_in([width, height], scope.clone());
        Ok(DeviceMle::from(trace))
    }
}

#[cfg(test)]
mod tests {
    use rand::Rng;
    use sp1_recursion_executor::{Block, ExecutionRecord, MemEvent};
    use sp1_recursion_machine::chips::mem::MemoryVarChip;

    #[tokio::test]
    async fn test_mem_var_generate_main_trace() {
        sp1_gpu_cudart::spawn(move |scope| {
            crate::tests::test_main_tracegen(
                MemoryVarChip::<crate::F, 2>::default(),
                |rng| MemEvent { inner: Block(rng.gen()) },
                |mem_var_events| ExecutionRecord { mem_var_events, ..Default::default() },
                scope,
            )
        })
        .await
        .unwrap();
    }
}
