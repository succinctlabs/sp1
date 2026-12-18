use core::mem;

use slop_algebra::PrimeField32;
use slop_alloc::mem::CopyError;
use slop_alloc::Buffer;
use slop_tensor::Tensor;
use sp1_core_machine::global::{GlobalChip, GlobalCols};
use sp1_gpu_cudart::{args, DeviceMle, TaskScope};
use sp1_hypercube::air::MachineAir;
use sp1_hypercube::septic_curve::SepticCurve;
use sp1_hypercube::septic_digest::SepticDigest;
use sp1_hypercube::septic_extension::SepticBlock;

use sp1_gpu_cudart::TracegenRiscvGlobalKernel;

use crate::{CudaTracegenAir, F};

// Keep in sync with the CUDA constants in sys/lib/scan/scan.cu.
const CURVE_SCAN_BLOCK_SIZE: usize = 256;
const CURVE_SCAN_POINTS_PER_BLOCK: usize = 2 * CURVE_SCAN_BLOCK_SIZE;

// Stream-ordered scratch holds one total per block at each recursion level.
unsafe fn hierarchical_curve_scan(
    output: *mut SepticCurve<F>,
    input: *const SepticCurve<F>,
    n: usize,
    scope: &TaskScope,
) {
    let blocks = n.div_ceil(CURVE_SCAN_POINTS_PER_BLOCK);
    let mut totals = Buffer::<SepticCurve<F>, _>::with_capacity_in(blocks, scope.clone());
    let args = args!(output, input, n, totals.as_mut_ptr());
    scope
        .launch_kernel(
            sp1_gpu_cudart::sys::scan::curve_scan_local_kernel(),
            blocks,
            CURVE_SCAN_BLOCK_SIZE,
            &args,
            0,
        )
        .unwrap();
    if blocks > 1 {
        hierarchical_curve_scan(totals.as_mut_ptr(), totals.as_ptr(), blocks, scope);
        let args = args!(output, totals.as_ptr(), n);
        scope
            .launch_kernel(
                sp1_gpu_cudart::sys::scan::curve_scan_offsets_kernel(),
                blocks - 1,
                CURVE_SCAN_BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    }
}

async fn launch_global_into(
    input: &sp1_core_executor::ExecutionRecord,
    output: &mut sp1_core_executor::ExecutionRecord,
    dst_ptr: usize,
    height: usize,
    zero_first: bool,
    scope: &TaskScope,
) -> Result<(), CopyError> {
    let events = &input.global_interaction_events;
    let events_len = events.len();

    let events_device = {
        let mut buf = Buffer::try_with_capacity_in(events.len(), scope.clone()).unwrap();
        buf.extend_from_host_slice(events)?;
        buf
    };

    const NUM_GLOBAL_COLS: usize = size_of::<GlobalCols<u8>>();

    if zero_first {
        unsafe {
            use slop_alloc::mem::DeviceMemory;
            scope.write_bytes(dst_ptr as *mut u8, 0, NUM_GLOBAL_COLS * height * size_of::<F>())?;
        }
    }

    // The curve is over a degree 7 extension of the base field F.
    const CURVE_FIELD_EXT_DEGREE: usize = 7;
    assert_eq!(CURVE_FIELD_EXT_DEGREE * mem::size_of::<F>(), mem::size_of::<SepticBlock<F>>());
    // A point on the curve is described by two coordinates.
    const CURVE_POINT_WIDTH: usize = 2 * CURVE_FIELD_EXT_DEGREE;
    assert_eq!(mem::size_of::<[SepticBlock<F>; 2]>(), CURVE_POINT_WIDTH * mem::size_of::<F>());
    assert_eq!(mem::size_of::<SepticCurve<F>>(), CURVE_POINT_WIDTH * mem::size_of::<F>());

    // Row-major initial digests written directly by decompress for the parallel prefix scan.
    let mut accumulation_initial_digest_row_major =
        Buffer::<SepticCurve<F>, _>::with_capacity_in(height, scope.clone());

    // "Round 1": call the decompress kernel.
    unsafe {
        const BLOCK_DIM: usize = 256;
        let grid_dim = height.div_ceil(BLOCK_DIM);
        let tracegen_riscv_global_args = args!(
            dst_ptr as *mut F,
            height,
            events_device.as_ptr(),
            events.len(),
            accumulation_initial_digest_row_major.as_mut_ptr()
        );
        scope
            .launch_kernel(
                TaskScope::tracegen_riscv_global_decompress_kernel(),
                grid_dim,
                BLOCK_DIM,
                &tracegen_riscv_global_args,
                0,
            )
            .unwrap();
    }

    // "Round 2": call the parallel prefix scan kernel.
    let mut cumulative_sums = Buffer::<SepticCurve<F>, _>::with_capacity_in(height, scope.clone());

    unsafe {
        hierarchical_curve_scan(
            cumulative_sums.as_mut_ptr(),
            accumulation_initial_digest_row_major.as_ptr(),
            height,
            scope,
        );
    }
    // This row-major buffer was only needed for the scan operation.
    drop(accumulation_initial_digest_row_major);

    // "Round 3": call the finalize kernel.
    unsafe {
        const BLOCK_DIM: usize = 256;
        let grid_dim = height.div_ceil(BLOCK_DIM);
        let tracegen_riscv_global_args =
            args!(dst_ptr as *mut F, height, cumulative_sums.as_ptr(), events.len());
        scope
            .launch_kernel(
                TaskScope::tracegen_riscv_global_finalize_kernel(),
                grid_dim,
                BLOCK_DIM,
                &tracegen_riscv_global_args,
                0,
            )
            .unwrap();
    }

    // Modify the records passed as arguments.
    output.global_interaction_event_count =
        events.len().try_into().expect("number of Global events should fit in a u32");

    let global_sum = if events.is_empty() {
        SepticDigest(SepticCurve::convert(SepticDigest::<F>::zero().0, |x| F::as_canonical_u32(&x)))
    } else {
        // Copy the final cumulative sum point directly from `cumulative_sums[events_len - 1]`
        // in a single 56-byte D2H transfer (identical to the last row of `cumulative_sum`).
        let final_curve = unsafe {
            cumulative_sums.set_len(height);
            cumulative_sums.owned_unchecked()[events_len - 1].copy_into_host(scope)
        };
        SepticDigest(SepticCurve::convert(final_curve, |x| x.as_canonical_u32()))
    };

    *input.global_cumulative_sum.lock().unwrap() = global_sum;

    Ok(())
}

impl CudaTracegenAir<F> for GlobalChip {
    fn supports_device_main_tracegen(&self) -> bool {
        true
    }

    async fn generate_trace_device_into(
        &self,
        input: &Self::Record,
        output: &mut Self::Record,
        dst_ptr: usize,
        height: usize,
        scope: &TaskScope,
    ) -> Result<(), CopyError> {
        launch_global_into(input, output, dst_ptr, height, true, scope).await
    }

    async fn generate_trace_device(
        &self,
        input: &Self::Record,
        output: &mut Self::Record,
        scope: &TaskScope,
    ) -> Result<DeviceMle<F>, CopyError> {
        const NUM_GLOBAL_COLS: usize = size_of::<GlobalCols<u8>>();
        let height = <Self as MachineAir<F>>::num_rows(self, input)
            .expect("num_rows(...) should be Some(_)");
        let mut trace = Tensor::<F, TaskScope>::zeros_in([NUM_GLOBAL_COLS, height], scope.clone());
        let dst_ptr = trace.as_mut_ptr() as usize;
        launch_global_into(input, output, dst_ptr, height, false, scope).await?;
        Ok(DeviceMle::from(trace))
    }
}

#[cfg(test)]
mod tests {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_algebra::PrimeField32;
    use slop_tensor::Tensor;
    use sp1_core_executor::{events::GlobalInteractionEvent, ExecutionRecord};
    use sp1_core_machine::global::GlobalChip;
    use sp1_gpu_cudart::TaskScope;
    use sp1_hypercube::air::MachineAir;
    use sp1_hypercube::MachineRecord;

    use crate::{CudaTracegenAir, F};

    #[test]
    fn test_hierarchical_curve_scan_boundaries() {
        use slop_alloc::Buffer;
        use sp1_gpu_cudart::DeviceBuffer;
        use sp1_hypercube::septic_curve::SepticCurve;

        sp1_gpu_cudart::run_sync_in_place(|scope| {
            let p = SepticCurve::<F>::dummy();
            let zero = SepticCurve::<F>::default();
            // Cancellation, identity, partial blocks, and a second recursion level.
            let points_per_block = super::CURVE_SCAN_POINTS_PER_BLOCK;
            for n in [
                1,
                points_per_block - 1,
                points_per_block,
                points_per_block + 1,
                points_per_block * points_per_block + 1,
            ] {
                let values: Vec<_> = (0..n).map(|i| [p, p.neg(), zero][i % 3]).collect();
                let mut input = Buffer::with_capacity_in(n, scope.clone());
                input.extend_from_host_slice(&values).unwrap();
                let mut output = Buffer::<SepticCurve<F>, _>::with_capacity_in(n, scope.clone());
                unsafe {
                    super::hierarchical_curve_scan(output.as_mut_ptr(), input.as_ptr(), n, &scope);
                    output.set_len(n);
                }
                let actual = DeviceBuffer::from_raw(output).to_host().unwrap();
                for (i, value) in actual.iter().enumerate() {
                    assert_eq!(*value, if i % 3 == 0 { p } else { zero }, "n={n}, i={i}");
                }
            }
        })
        .unwrap();
    }

    #[tokio::test]
    async fn test_global_generate_trace() {
        for count in [0, 1, 32, 512, 513, 1000] {
            sp1_gpu_cudart::spawn(move |scope| inner_test_global_generate_trace(scope, count))
                .await
                .unwrap();
        }
    }

    async fn inner_test_global_generate_trace(scope: TaskScope, count: usize) {
        let mut rng = StdRng::seed_from_u64(0xDEADBEEF);
        let events = core::iter::repeat_with(|| GlobalInteractionEvent {
            // These seem to be the numerical bounds that make a `GlobalInteractionEvent` valid.
            message: core::array::from_fn(|_| rng.gen::<F>().as_canonical_u32()),
            is_receive: rng.gen(),
            kind: rng.gen_range(0..(1 << 6)),
        })
        .take(count)
        .collect::<Vec<_>>();

        let [shard, gpu_shard] = core::array::from_fn(|_| ExecutionRecord {
            global_interaction_events: events.clone(),
            ..Default::default()
        });

        let chip = GlobalChip;

        let trace = Tensor::<F>::from(chip.generate_trace(&shard, &mut ExecutionRecord::default()));

        let gpu_trace = chip
            .generate_trace_device(&gpu_shard, &mut ExecutionRecord::default(), &scope)
            .await
            .expect("should copy events to device successfully")
            .to_host()
            .expect("should copy trace to host successfully")
            .into_guts();

        crate::tests::test_traces_eq(&trace, &gpu_trace, &events);

        assert_eq!(
            *gpu_shard.global_cumulative_sum.lock().unwrap(),
            *shard.global_cumulative_sum.lock().unwrap()
        );

        assert_eq!(gpu_shard.public_values::<F>(), shard.public_values::<F>());
    }
}
