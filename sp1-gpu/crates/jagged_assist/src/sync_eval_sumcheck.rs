//! Sync versions of jagged eval sumcheck for GPU (TaskScope).
//! These avoid the async trait overhead since GPU operations are already sync.

use std::sync::Arc;

use itertools::Itertools;
use slop_algebra::{interpolate_univariate_polynomial, ExtensionField, Field};
use slop_alloc::Buffer;
use slop_challenger::FieldChallenger;
use slop_jagged::{
    JaggedEvalSumcheckPoly, JaggedLittlePolynomialProverParams, JaggedSumcheckEvalProof,
};
use slop_multilinear::{Mle, Point};
use slop_sumcheck::PartialSumcheckProof;
use slop_tensor::Tensor;
use sp1_gpu_challenger::FromHostChallengerSync;
use sp1_gpu_cudart::args;
use sp1_gpu_cudart::reduce::DeviceSumKernel;
use sp1_gpu_cudart::transpose::DeviceTransposeKernel;
use sp1_gpu_cudart::{DeviceBuffer, TaskScope};

use crate::{AsMutRawChallenger, BranchingProgramKernel, JaggedAssistSumAsPolyGPUImpl};

/// Returns the ceiling of log2 of `n`. If `n` is 0, returns 0.
#[inline]
fn log2_ceil_usize(n: usize) -> usize {
    if n <= 1 {
        0
    } else {
        usize::BITS as usize - (n - 1).leading_zeros() as usize
    }
}

/// Sync version of JaggedEvalSumcheckPoly::new_from_jagged_params for TaskScope.
/// Uses DeviceBuffer::from_host() for sync device copies.
#[allow(clippy::type_complexity)]
pub fn new_jagged_eval_sumcheck_poly_sync<F, EF, HostChallenger, DeviceChallenger>(
    z_row: Point<EF>,
    z_col: Point<EF>,
    z_index: Point<EF>,
    prefix_sums: Vec<usize>,
    backend: &TaskScope,
) -> JaggedEvalSumcheckPoly<
    F,
    EF,
    HostChallenger,
    DeviceChallenger,
    JaggedAssistSumAsPolyGPUImpl<F, EF, DeviceChallenger>,
    TaskScope,
>
where
    F: Field,
    EF: ExtensionField<F>,
    HostChallenger: FieldChallenger<F> + Send + Sync,
    DeviceChallenger: AsMutRawChallenger + Send + Sync + Clone,
    TaskScope: BranchingProgramKernel<F, EF, DeviceChallenger>
        + DeviceSumKernel<EF>
        + DeviceTransposeKernel<F>,
{
    let log_m = log2_ceil_usize(*prefix_sums.last().unwrap());
    let col_prefix_sums: Vec<Point<F>> =
        prefix_sums.iter().map(|&x| Point::from_usize(x, log_m + 1)).collect();

    // Generate all of the merged prefix sums
    let merged_prefix_sums: Vec<Point<F>> = col_prefix_sums
        .windows(2)
        .map(|prefix_sums| {
            let mut merged_prefix_sum = prefix_sums[0].clone();
            merged_prefix_sum.extend(&prefix_sums[1]);
            merged_prefix_sum
        })
        .collect();

    // Generate z_col partial lagrange mle
    let z_col_partial_lagrange = Mle::blocking_partial_lagrange(&z_col);

    // Condense merged_prefix_sums and z_col_eq_vals for empty tables
    let (merged_prefix_sums, z_col_eq_vals): (Vec<Point<F>>, Vec<EF>) = merged_prefix_sums
        .iter()
        .zip(z_col_partial_lagrange.guts().as_slice())
        .chunk_by(|(merged_prefix_sum, _)| *merged_prefix_sum)
        .into_iter()
        .map(|(merged_prefix_sum, group)| {
            let group_elements =
                group.into_iter().map(|(_, z_col_eq_val)| *z_col_eq_val).collect_vec();
            (merged_prefix_sum.clone(), group_elements.into_iter().sum::<EF>())
        })
        .unzip();

    let merged_prefix_sums_len = merged_prefix_sums.len();
    let num_variables = merged_prefix_sums[0].dimension();
    assert!(merged_prefix_sums_len == z_col_eq_vals.len());

    let merged_prefix_sums = Arc::new(merged_prefix_sums);

    // Sync device copy for z_col
    let z_col_buffer: Buffer<EF> = z_col.to_vec().into();
    let z_col_device: Point<EF, TaskScope> =
        Point::new(DeviceBuffer::from_host(&z_col_buffer, backend).unwrap().into_inner());

    let half = EF::two().inverse();

    // Create the GPU implementation sync
    let bp_batch_eval = JaggedAssistSumAsPolyGPUImpl::new(
        z_row,
        z_index,
        &merged_prefix_sums,
        &z_col_eq_vals,
        backend,
    );

    // Sync device copies
    let z_col_eq_vals_buffer = Buffer::<EF>::from(z_col_eq_vals);
    let z_col_eq_vals_device =
        DeviceBuffer::from_host(&z_col_eq_vals_buffer, backend).unwrap().into_inner();

    let merged_prefix_sums_flat: Buffer<F> =
        merged_prefix_sums.iter().flat_map(|point| point.iter()).copied().collect();
    let merged_prefix_sums_device =
        DeviceBuffer::from_host(&merged_prefix_sums_flat, backend).unwrap().into_inner();

    let intermediate_eq_full_evals = vec![EF::one(); merged_prefix_sums_len];
    let intermediate_eq_full_evals_buffer = Buffer::<EF>::from(intermediate_eq_full_evals);
    let intermediate_eq_full_evals_device =
        DeviceBuffer::from_host(&intermediate_eq_full_evals_buffer, backend).unwrap().into_inner();

    JaggedEvalSumcheckPoly::new(
        bp_batch_eval,
        Point::new(Buffer::with_capacity_in(0, backend.clone())),
        z_col_device,
        merged_prefix_sums_device,
        z_col_eq_vals_device,
        0,
        intermediate_eq_full_evals_device,
        half,
        num_variables as u32,
    )
}

/// Sync version of prove_jagged_eval_sumcheck for TaskScope.
/// Calls sync methods directly instead of using async/.await.
pub fn prove_jagged_eval_sumcheck_sync<F, EF, HostChallenger, DeviceChallenger>(
    mut poly: JaggedEvalSumcheckPoly<
        F,
        EF,
        HostChallenger,
        DeviceChallenger,
        JaggedAssistSumAsPolyGPUImpl<F, EF, DeviceChallenger>,
        TaskScope,
    >,
    challenger: &mut DeviceChallenger,
    claim: EF,
    t: usize,
    sum_values: &mut Buffer<EF, TaskScope>,
) -> PartialSumcheckProof<EF>
where
    F: Field,
    EF: ExtensionField<F> + Send + Sync,
    HostChallenger: FieldChallenger<F> + Send + Sync,
    DeviceChallenger: AsMutRawChallenger + Send + Sync + Clone,
    TaskScope: BranchingProgramKernel<F, EF, DeviceChallenger>
        + DeviceSumKernel<EF>
        + DeviceTransposeKernel<F>,
{
    let num_variables = poly.num_variables();

    // First round of sumcheck - sync call
    let (mut round_claim, new_point) = poly.bp_batch_eval.sum_as_poly_and_sample_into_point(
        poly.round_num,
        &poly.z_col_eq_vals,
        &poly.intermediate_eq_full_evals,
        sum_values,
        challenger,
        claim,
        poly.rho.clone(),
    );
    poly.rho = new_point;

    // Fix last variable - sync call
    JaggedAssistSumAsPolyGPUImpl::<F, EF, DeviceChallenger>::fix_last_variable_kernel::<
        DeviceChallenger,
    >(
        &poly.merged_prefix_sums,
        &mut poly.intermediate_eq_full_evals,
        &poly.rho,
        poly.prefix_sum_dimension as usize,
        poly.round_num,
    );
    poly.round_num += 1;

    for _ in t..num_variables as usize {
        let (new_claim, new_point) = poly.bp_batch_eval.sum_as_poly_and_sample_into_point(
            poly.round_num,
            &poly.z_col_eq_vals,
            &poly.intermediate_eq_full_evals,
            sum_values,
            challenger,
            round_claim,
            poly.rho.clone(),
        );
        round_claim = new_claim;
        poly.rho = new_point;

        JaggedAssistSumAsPolyGPUImpl::<F, EF, DeviceChallenger>::fix_last_variable_kernel::<
            DeviceChallenger,
        >(
            &poly.merged_prefix_sums,
            &mut poly.intermediate_eq_full_evals,
            &poly.rho,
            poly.prefix_sum_dimension as usize,
            poly.round_num,
        );
        poly.round_num += 1;
    }

    // Move sum_as_poly evaluations to CPU
    let host_sum_values = unsafe { sum_values.copy_into_host_vec() };

    let (sum_value_chunks, remainder) = host_sum_values.as_slice().as_chunks::<3>();
    assert!(remainder.is_empty(), "sumcheck evaluations must form complete rounds");

    let univariate_polys = sum_value_chunks
        .iter()
        .map(|ys| {
            let xs: [EF; 3] = [EF::zero(), EF::two().inverse(), EF::one()];
            interpolate_univariate_polynomial(&xs, ys)
        })
        .collect::<Vec<_>>();

    // Move randomness point to CPU
    let point_host = unsafe { poly.rho.values().copy_into_host_vec() };

    let final_claim: EF =
        univariate_polys.last().unwrap().eval_at_point(point_host.first().copied().unwrap());

    PartialSumcheckProof {
        univariate_polys,
        claimed_sum: claim,
        point_and_eval: (point_host.into(), final_claim),
    }
}

/// Sync version of prove_jagged_evaluation for TaskScope.
/// This is the main entry point for sync jagged evaluation proving.
#[allow(clippy::too_many_arguments)]
pub fn prove_jagged_evaluation_sync<F, EF, HostChallenger, DeviceChallenger>(
    params: &JaggedLittlePolynomialProverParams,
    z_row: &Point<EF>,
    z_col: &Point<EF>,
    z_trace: &Point<EF>,
    challenger: &mut HostChallenger,
    expected_sum: EF,
    backend: &TaskScope,
) -> JaggedSumcheckEvalProof<EF>
where
    F: Field,
    EF: ExtensionField<F> + Send + Sync,
    HostChallenger: FieldChallenger<F> + Send + Sync,
    DeviceChallenger:
        AsMutRawChallenger + FromHostChallengerSync<HostChallenger> + Clone + Send + Sync,
    TaskScope: BranchingProgramKernel<F, EF, DeviceChallenger>
        + DeviceSumKernel<EF>
        + DeviceTransposeKernel<F>,
{
    let log_m = log2_ceil_usize(*params.col_prefix_sums_usize.last().unwrap());
    let prefix_sum_length = log_m + 1;
    let num_layers = z_row.dimension().max(z_trace.dimension()) + 1;

    if prefix_sum_length > 64 || num_layers > 64 {
        let jagged_eval_sc_poly =
            new_jagged_eval_sumcheck_poly_sync::<F, EF, HostChallenger, DeviceChallenger>(
                z_row.clone(),
                z_col.clone(),
                z_trace.clone(),
                params.col_prefix_sums_usize.clone(),
                backend,
            );
        let mut sum_values =
            Tensor::zeros_in([3, 2 * prefix_sum_length], backend.clone()).into_buffer();
        challenger.observe_ext_element(expected_sum);
        let mut device_challenger =
            DeviceChallenger::from_host_challenger_sync(challenger, backend);
        let partial_sumcheck_proof = prove_jagged_eval_sumcheck_sync(
            jagged_eval_sc_poly,
            &mut device_challenger,
            expected_sum,
            1,
            &mut sum_values,
        );
        for poly in &partial_sumcheck_proof.univariate_polys {
            for &coeff in &poly.coefficients {
                challenger.observe_ext_element(coeff);
            }
            let _: EF = challenger.sample_ext_element();
        }
        return JaggedSumcheckEvalProof { partial_sumcheck_proof };
    }

    // Condense consecutive identical (curr, next) prefix sums directly in u64 form.
    let z_col_partial_lagrange = Mle::blocking_partial_lagrange(z_col);
    let max_cols = params.col_prefix_sums_usize.len().saturating_sub(1);
    let mut curr_bits: Vec<u64> = Vec::with_capacity(max_cols);
    let mut next_bits: Vec<u64> = Vec::with_capacity(max_cols);
    let mut z_col_eq_vals: Vec<EF> = Vec::with_capacity(max_cols);

    for (pair, &eq_val) in
        params.col_prefix_sums_usize.windows(2).zip(z_col_partial_lagrange.guts().as_slice())
    {
        let c = pair[0] as u64;
        let n = pair[1] as u64;
        if let (Some(&last_c), Some(&last_n)) = (curr_bits.last(), next_bits.last()) {
            if last_c == c && last_n == n {
                *z_col_eq_vals.last_mut().unwrap() += eq_val;
                continue;
            }
        }
        curr_bits.push(c);
        next_bits.push(n);
        z_col_eq_vals.push(eq_val);
    }

    let num_columns = curr_bits.len();
    assert!(num_columns > 0, "jagged evaluation requires at least one column");

    // Pack curr_bits and next_bits into one H2D buffer.
    let mut bits_host = Vec::with_capacity(2 * num_columns);
    bits_host.extend_from_slice(&curr_bits);
    bits_host.extend_from_slice(&next_bits);
    let mut bits_device =
        Buffer::<u64, TaskScope>::with_capacity_in(bits_host.len(), backend.clone());
    bits_device.extend_from_host_slice(&bits_host).unwrap();

    // Pack z_row, z_index, z_col_eq_vals into one H2D buffer.
    let z_row_len = z_row.dimension();
    let z_index_len = z_trace.dimension();
    let mut ef_host = Vec::with_capacity(z_row_len + z_index_len + num_columns);
    ef_host.extend_from_slice(z_row.values().as_slice());
    ef_host.extend_from_slice(z_trace.values().as_slice());
    ef_host.extend_from_slice(&z_col_eq_vals);
    let mut ef_device = Buffer::<EF, TaskScope>::with_capacity_in(ef_host.len(), backend.clone());
    ef_device.extend_from_host_slice(&ef_host).unwrap();

    challenger.observe_ext_element(expected_sum);
    let mut device_challenger = DeviceChallenger::from_host_challenger_sync(challenger, backend);

    let scratch_len = (4 * num_layers + 5) * num_columns + 256;
    let mut scratch = Buffer::<EF, TaskScope>::with_capacity_in(scratch_len, backend.clone());

    let num_rounds = 2 * prefix_sum_length;
    let sum_values_len = 3 * num_rounds;
    let total_out_len = sum_values_len + num_rounds;
    let mut out_device = Buffer::<EF, TaskScope>::with_capacity_in(total_out_len, backend.clone());

    let half_base = F::two().inverse();

    unsafe {
        scratch.assume_init();
        out_device.assume_init();
        let curr_bits_ptr = bits_device.as_ptr();
        let next_bits_ptr = curr_bits_ptr.add(num_columns);
        let z_row_ptr = ef_device.as_ptr();
        let z_index_ptr = z_row_ptr.add(z_row_len);
        let z_col_eq_ptr = z_index_ptr.add(z_index_len);
        let sum_values_ptr = out_device.as_mut_ptr();
        let rho_out_ptr = sum_values_ptr.add(sum_values_len);

        let mut kernel_args = args!(
            curr_bits_ptr,
            next_bits_ptr,
            z_row_ptr,
            z_row_len,
            z_index_ptr,
            z_index_len,
            z_col_eq_ptr,
            num_columns,
            prefix_sum_length,
            expected_sum,
            half_base,
            device_challenger.as_mut_raw(),
            scratch.as_mut_ptr(),
            sum_values_ptr,
            rho_out_ptr
        );

        const BLOCK_X: u32 = 256;
        // Single-block non-cooperative launch for <= 4096 columns avoids ~100 grid-wide
        // cooperative barriers and lets other shard streams run concurrently on the remaining SMs.
        let desired_blocks = if num_columns <= 4096 {
            1
        } else {
            (num_columns.div_ceil(BLOCK_X as usize)).clamp(1, 64) as u32
        };
        sp1_gpu_cudart::CudaError::result_from_ffi(
            sp1_gpu_cudart::sys::jagged::launch_fused_jagged_eval_sumcheck_coop(
                <TaskScope as BranchingProgramKernel<F, EF, DeviceChallenger>>::fused_jagged_eval_sumcheck_kernel(),
                desired_blocks,
                BLOCK_X,
                kernel_args.as_mut_ptr(),
                backend.handle(),
            ),
        )
        .unwrap();
    }

    let host_out = unsafe { out_device.copy_into_host_vec() };
    let (host_sum_values, host_rho) = host_out.split_at(sum_values_len);

    let (sum_value_chunks, remainder) = host_sum_values.as_chunks::<3>();
    assert!(remainder.is_empty(), "sumcheck evaluations must form complete rounds");

    let xs: [EF; 3] = [EF::zero(), EF::two().inverse(), EF::one()];
    let univariate_polys = sum_value_chunks
        .iter()
        .map(|ys| interpolate_univariate_polynomial(&xs, ys))
        .collect::<Vec<_>>();

    let point_host = host_rho.to_vec();
    let final_claim: EF =
        univariate_polys.last().unwrap().eval_at_point(point_host.first().copied().unwrap());

    let partial_sumcheck_proof = PartialSumcheckProof {
        univariate_polys,
        claimed_sum: expected_sum,
        point_and_eval: (point_host.into(), final_claim),
    };

    // Sync CPU challenger with device challenger state
    for poly in &partial_sumcheck_proof.univariate_polys {
        // Inline observe_constant_length_extension_slice to avoid VariableLengthChallenger bound
        for &coeff in &poly.coefficients {
            challenger.observe_ext_element(coeff);
        }
        let _: EF = challenger.sample_ext_element();
    }

    JaggedSumcheckEvalProof { partial_sumcheck_proof }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{thread_rng, Rng};
    use slop_bn254::{Bn254Fr, BNGC};
    use slop_challenger::IopCtx;
    use slop_koala_bear::KoalaBearDegree4Duplex;
    use sp1_gpu_challenger::{DuplexChallenger, MultiField32Challenger};
    use sp1_primitives::{SP1ExtensionField, SP1Field};

    type F = SP1Field;
    type EF = SP1ExtensionField;

    fn compare_fused_vs_ref<HostChallenger, DeviceChallenger>(
        mut host_challenger_ref: HostChallenger,
        mut host_challenger_fused: HostChallenger,
        col_heights: Vec<usize>,
        z_row_dim: usize,
        z_trace_dim: usize,
    ) where
        HostChallenger: FieldChallenger<F> + Send + Sync,
        DeviceChallenger:
            AsMutRawChallenger + FromHostChallengerSync<HostChallenger> + Clone + Send + Sync,
        TaskScope: BranchingProgramKernel<F, EF, DeviceChallenger>,
    {
        let mut rng = thread_rng();
        let params = JaggedLittlePolynomialProverParams::new(col_heights, z_row_dim);
        let num_cols = params.col_prefix_sums_usize.len() - 1;
        let z_col_dim = num_cols.next_power_of_two().ilog2() as usize;

        let z_row = Point::<EF>::rand(&mut rng, z_row_dim as u32);
        let z_col = Point::<EF>::rand(&mut rng, z_col_dim as u32);
        let z_trace = Point::<EF>::rand(&mut rng, z_trace_dim as u32);
        let expected_sum: EF = rng.gen();

        sp1_gpu_cudart::run_sync_in_place(|t| {
            // Reference path (multi-kernel)
            let log_m = log2_ceil_usize(*params.col_prefix_sums_usize.last().unwrap());
            let ref_poly =
                new_jagged_eval_sumcheck_poly_sync::<F, EF, HostChallenger, DeviceChallenger>(
                    z_row.clone(),
                    z_col.clone(),
                    z_trace.clone(),
                    params.col_prefix_sums_usize.clone(),
                    &t,
                );
            let mut sum_values =
                Tensor::zeros_in([3, 2 * (log_m + 1)], t.clone()).into_buffer();
            host_challenger_ref.observe_ext_element(expected_sum);
            let mut dev_ch =
                DeviceChallenger::from_host_challenger_sync(&host_challenger_ref, &t);
            let ref_proof = prove_jagged_eval_sumcheck_sync(
                ref_poly,
                &mut dev_ch,
                expected_sum,
                1,
                &mut sum_values,
            );
            for poly in &ref_proof.univariate_polys {
                for &coeff in &poly.coefficients {
                    host_challenger_ref.observe_ext_element(coeff);
                }
                let _: EF = host_challenger_ref.sample_ext_element();
            }

            // Fused single-block path
            let fused_proof = prove_jagged_evaluation_sync::<
                F,
                EF,
                HostChallenger,
                DeviceChallenger,
            >(
                &params,
                &z_row,
                &z_col,
                &z_trace,
                &mut host_challenger_fused,
                expected_sum,
                &t,
            );

            assert_eq!(
                fused_proof.partial_sumcheck_proof.univariate_polys,
                ref_proof.univariate_polys
            );
            assert_eq!(
                fused_proof.partial_sumcheck_proof.point_and_eval,
                ref_proof.point_and_eval
            );
            assert_eq!(
                host_challenger_fused.sample_ext_element::<EF>(),
                host_challenger_ref.sample_ext_element::<EF>(),
            );
        })
        .unwrap();
    }

    #[test]
    fn test_fused_jagged_eval_matches_reference_duplex() {
        // Case 1: typical shape with empty tables, P == num_layers
        let heights: Vec<_> =
            (0..64).map(|i| if i % 5 == 0 { 0 } else { 16 * ((i % 7) + 1) }).collect();
        compare_fused_vs_ref::<_, DuplexChallenger<F, TaskScope>>(
            KoalaBearDegree4Duplex::default_challenger(),
            KoalaBearDegree4Duplex::default_challenger(),
            heights.clone(),
            12,
            14,
        );

        // Case 2: P > num_layers (large prefix sum sum, smaller z_row/z_trace)
        compare_fused_vs_ref::<_, DuplexChallenger<F, TaskScope>>(
            KoalaBearDegree4Duplex::default_challenger(),
            KoalaBearDegree4Duplex::default_challenger(),
            vec![1024; 300],
            10,
            10,
        );

        // Case 3: P < num_layers (small prefix sums, larger z_row/z_trace)
        compare_fused_vs_ref::<_, DuplexChallenger<F, TaskScope>>(
            KoalaBearDegree4Duplex::default_challenger(),
            KoalaBearDegree4Duplex::default_challenger(),
            vec![16, 0, 0, 32, 16, 0, 16, 16],
            16,
            18,
        );

        // Case 4: multi-col per thread on single block (512 < num_columns <= 2048)
        let heights_1500: Vec<_> =
            (0..1500).map(|i| if i % 11 == 0 { 0 } else { 16 * ((i % 5) + 1) }).collect();
        compare_fused_vs_ref::<_, DuplexChallenger<F, TaskScope>>(
            KoalaBearDegree4Duplex::default_challenger(),
            KoalaBearDegree4Duplex::default_challenger(),
            heights_1500,
            14,
            18,
        );

        // Case 5: multi-block cooperative path (num_columns > 2048)
        let heights_2500: Vec<_> =
            (0..2500).map(|i| if i % 13 == 0 { 0 } else { 16 * ((i % 3) + 1) }).collect();
        compare_fused_vs_ref::<_, DuplexChallenger<F, TaskScope>>(
            KoalaBearDegree4Duplex::default_challenger(),
            KoalaBearDegree4Duplex::default_challenger(),
            heights_2500,
            14,
            18,
        );
    }

    #[test]
    fn test_fused_jagged_eval_matches_reference_multi_field32() {
        let heights: Vec<_> =
            (0..128).map(|i| if i % 3 == 0 { 0 } else { 32 * ((i % 5) + 1) }).collect();
        compare_fused_vs_ref::<_, MultiField32Challenger<F, Bn254Fr, TaskScope>>(
            BNGC::<F, EF>::default_challenger(),
            BNGC::<F, EF>::default_challenger(),
            heights,
            14,
            16,
        );
    }
}
