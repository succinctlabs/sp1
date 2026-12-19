//! Each chip may have some associated lookups. We place each chip's traces together in a single "jagged" buffer, since each chip may have a different height.
//! Then, once we have run GKR for every chip to completion, we join the results together with the "interactions layers".
//!
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use itertools::Itertools;
use slop_algebra::AbstractField;
use slop_alloc::HasBackend;
use slop_challenger::{CanObserve, FieldChallenger, IopCtx, VariableLengthChallenger};
use slop_multilinear::{MleEval, MultilinearPcsChallenger, Point};
use sp1_gpu_basefold::{DeviceGrindingChallenger, GrindingPowCudaProver};
use sp1_gpu_cudart::{DevicePoint, TaskScope};
use tracing::instrument;

use sp1_hypercube::{
    air::MachineAir, Chip, ChipEvaluation, LogUpEvaluations, LogUpGkrOutput, LogupGkrProof,
    LogupGkrRoundProof, GKR_GRINDING_BITS,
};

use crate::execution::DeviceLogUpGkrOutput;
use sp1_gpu_utils::traces::JaggedTraceMle;
use sp1_gpu_utils::{Ext, Felt};
use sp1_gpu_zerocheck::primitives::round_batch_evaluations;
mod execution;
mod interactions;
mod layer;
mod sumcheck;
mod tracegen;
mod utils;

pub use interactions::Interactions;
pub use tracegen::{generate_gkr_circuit, CudaLogUpGkrOptions};
pub use utils::*;

pub use sumcheck::{
    bench_materialized_sumcheck, first_round_sumcheck, materialized_round_sumcheck,
};

pub use execution::{extract_outputs, gkr_transition};

use crate::sumcheck::{
    active_round_sumcheck_with_context, first_round_sumcheck_with_context,
    try_prove_async_circuit_layer_duplex, try_prove_async_first_layer_duplex,
    try_prove_async_virtual_first_layer_duplex, try_prove_chained_gkr_circuit,
    try_prove_fused_fresh_layer, ActiveCircuitLayer, ActiveRoundPoly, CachedDepthMeta,
    FusedTailWorkspace,
};

/// Single-threaded evaluation of two equal-length multilinear polynomials at `point`
/// (avoids Rayon thread-pool contention from `Mle::eval_at` on small <= 4096-element outputs).
fn eval_mle_host_pair(a: &[Ext], b: &[Ext], point: &Point<Ext>) -> (Ext, Ext) {
    let n = 1usize << point.dimension();
    debug_assert_eq!(a.len(), n);
    debug_assert_eq!(b.len(), n);
    let mut eq = Vec::with_capacity(n);
    eq.push(Ext::one());
    let mut next = Vec::with_capacity(n);
    for &z in point.iter() {
        let one_minus_z = Ext::one() - z;
        next.clear();
        for &v in &eq {
            next.push(v * one_minus_z);
            next.push(v * z);
        }
        std::mem::swap(&mut eq, &mut next);
    }
    let mut acc_a = Ext::zero();
    let mut acc_b = Ext::zero();
    for ((&va, &vb), &e) in a.iter().zip(b.iter()).zip(eq.iter()) {
        acc_a += va * e;
        acc_b += vb * e;
    }
    (acc_a, acc_b)
}

#[allow(clippy::too_many_arguments)]
fn prove_active_materialized_round<'a, C: FieldChallenger<Felt> + 'static>(
    layer: ActiveCircuitLayer<'a>,
    eval_point: &Point<Ext>,
    numerator_eval: Ext,
    denominator_eval: Ext,
    challenger: &mut C,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
    mut fused_ws: Option<&mut FusedTailWorkspace>,
) -> LogupGkrRoundProof<Ext> {
    let lambda = challenger.sample_ext_element::<Ext>();
    let claim = numerator_eval * lambda + denominator_eval;
    let backend = layer.dense_data.layer.backend().clone();

    if let Some(ws) = fused_ws.as_deref_mut() {
        if let Some((sumcheck_proof, openings)) = try_prove_fused_fresh_layer(
            &backend,
            &layer.dense_data,
            layer.num_row_variables,
            layer.num_interaction_variables,
            eval_point,
            lambda,
            claim,
            cached_meta,
            challenger,
            ws,
        ) {
            let [numerator_0, numerator_1, denominator_0, denominator_1] =
                openings.try_into().unwrap();
            return LogupGkrRoundProof {
                numerator_0,
                numerator_1,
                denominator_0,
                denominator_1,
                sumcheck_proof,
            };
        }
    }

    let (interaction_point, row_point) =
        eval_point.split_at(layer.num_interaction_variables as usize);

    let interaction_point =
        DevicePoint::from_host(&interaction_point, &backend).unwrap().into_inner();
    let eq_interaction = DevicePoint::new(interaction_point).partial_lagrange();

    if let Some(ws) = fused_ws.as_deref_mut() {
        if let Some((sumcheck_proof, openings)) = try_prove_async_circuit_layer_duplex(
            &layer,
            &eq_interaction,
            lambda,
            claim,
            eval_point,
            cached_meta,
            challenger,
            ws,
        ) {
            let [numerator_0, numerator_1, denominator_0, denominator_1] =
                openings.try_into().unwrap();
            return LogupGkrRoundProof {
                numerator_0,
                numerator_1,
                denominator_0,
                denominator_1,
                sumcheck_proof,
            };
        }
    }

    let row_point = DevicePoint::from_host(&row_point, &backend).unwrap().into_inner();
    let eq_row = DevicePoint::new(row_point).partial_lagrange();
    let sumcheck_poly =
        ActiveRoundPoly::new_circuit(layer, eq_row, eq_interaction, lambda, eval_point.clone());

    let (sumcheck_proof, openings) = active_round_sumcheck_with_context(
        sumcheck_poly,
        challenger,
        claim,
        heights,
        cached_meta,
        fused_ws,
    );
    let [numerator_0, numerator_1, denominator_0, denominator_1] = openings.try_into().unwrap();

    LogupGkrRoundProof { numerator_0, numerator_1, denominator_0, denominator_1, sumcheck_proof }
}

#[allow(clippy::too_many_arguments)]
fn prove_first_round<C: FieldChallenger<Felt> + 'static>(
    layer: FirstGkrLayer,
    eval_point: &Point<Ext>,
    numerator_eval: Ext,
    denominator_eval: Ext,
    challenger: &mut C,
    heights: &[Option<usize>],
    cached_meta: &[Option<CachedDepthMeta>],
    mut fused_ws: Option<&mut FusedTailWorkspace>,
) -> LogupGkrRoundProof<Ext> {
    let lambda = challenger.sample_ext_element::<Ext>();
    let claim = numerator_eval * lambda + denominator_eval;
    let (interaction_point, row_point) =
        eval_point.split_at(layer.num_interaction_variables as usize);

    let backend = layer.jagged_mle.backend();
    let interaction_point =
        DevicePoint::from_host(&interaction_point, backend).unwrap().into_inner();
    let eq_interaction = DevicePoint::new(interaction_point).partial_lagrange();

    if let Some(ws) = fused_ws.as_deref_mut() {
        if let Some((sumcheck_proof, openings)) = try_prove_async_first_layer_duplex(
            &layer,
            &eq_interaction,
            lambda,
            claim,
            eval_point,
            cached_meta,
            challenger,
            ws,
        ) {
            let [numerator_0, numerator_1, denominator_0, denominator_1] =
                openings.try_into().unwrap();
            return LogupGkrRoundProof {
                numerator_0,
                numerator_1,
                denominator_0,
                denominator_1,
                sumcheck_proof,
            };
        }
    }

    let row_point = DevicePoint::from_host(&row_point, backend).unwrap().into_inner();
    let eq_row = DevicePoint::new(row_point).partial_lagrange();

    let sumcheck_poly =
        FirstLayerPolynomial { layer, eq_row, eq_interaction, lambda, point: eval_point.clone() };

    let (sumcheck_proof, openings) = first_round_sumcheck_with_context(
        sumcheck_poly,
        challenger,
        claim,
        heights,
        cached_meta,
        fused_ws,
    );
    let [numerator_0, numerator_1, denominator_0, denominator_1] = openings.try_into().unwrap();
    LogupGkrRoundProof { numerator_0, numerator_1, denominator_0, denominator_1, sumcheck_proof }
}

pub fn prove_round<'a, C: FieldChallenger<Felt> + 'static>(
    circuit: GkrCircuitLayer<'a>,
    eval_point: &Point<Ext>,
    numerator_eval: Ext,
    denominator_eval: Ext,
    challenger: &mut C,
) -> LogupGkrRoundProof<Ext> {
    match circuit {
        GkrCircuitLayer::Materialized(layer) => {
            let lambda = challenger.sample_ext_element::<Ext>();
            let claim = numerator_eval * lambda + denominator_eval;
            let (interaction_point, row_point) =
                eval_point.split_at(layer.num_interaction_variables as usize);

            let backend = layer.jagged_mle.backend().clone();
            let interaction_point =
                DevicePoint::from_host(&interaction_point, &backend).unwrap().into_inner();
            let row_point = DevicePoint::from_host(&row_point, &backend).unwrap().into_inner();
            let eq_interaction = DevicePoint::new(interaction_point).partial_lagrange();
            let eq_row = DevicePoint::new(row_point).partial_lagrange();
            let sumcheck_poly = LogupRoundPolynomial {
                layer: PolynomialLayer::CircuitLayer(layer),
                eq_row,
                eq_interaction,
                lambda,
                eq_adjustment: Ext::one(),
                padding_adjustment: Ext::one(),
                point: eval_point.clone(),
            };

            let (sumcheck_proof, openings) =
                materialized_round_sumcheck(sumcheck_poly, challenger, claim);
            let [numerator_0, numerator_1, denominator_0, denominator_1] =
                openings.try_into().unwrap();
            LogupGkrRoundProof {
                numerator_0,
                numerator_1,
                denominator_0,
                denominator_1,
                sumcheck_proof,
            }
        }
        GkrCircuitLayer::FirstLayer(layer) => prove_first_round(
            layer,
            eval_point,
            numerator_eval,
            denominator_eval,
            challenger,
            &[],
            &[],
            None,
        ),
        GkrCircuitLayer::FirstLayerVirtual(_) => unreachable!(),
    }
}

/// Proves the GKR circuit, layer by layer.
#[instrument(skip_all, level = "debug")]
pub fn prove_gkr_circuit<'a, C: FieldChallenger<Felt> + 'static>(
    numerator_value: Ext,
    denominator_value: Ext,
    eval_point: Point<Ext>,
    mut circuit: LogUpCudaCircuit<'a, TaskScope>,
    challenger: &mut C,
    recompute_first_layer: bool,
) -> (Point<Ext>, Vec<LogupGkrRoundProof<Ext>>) {
    let backend = circuit.backend().clone();
    let mut fused_ws = FusedTailWorkspace::new(&backend);
    let _ = recompute_first_layer;

    if let Some(res) = try_prove_chained_gkr_circuit(
        numerator_value,
        denominator_value,
        &eval_point,
        &mut circuit,
        challenger,
        &mut fused_ws,
    ) {
        return res;
    }

    let mut heights = Vec::new();
    for layer in &circuit.materialized_layers {
        if let GkrCircuitLayer::Materialized(layer) = layer {
            let depth = layer.num_row_variables as usize;
            heights.resize(heights.len().max(depth + 1), None);
            heights[depth] = Some(layer.jagged_mle.dense_data.height);
        }
    }
    let mut cached_meta: Vec<Option<CachedDepthMeta>> = (0..heights.len()).map(|_| None).collect();

    let mut round_proofs = Vec::new();
    let mut numerator_eval = numerator_value;
    let mut denominator_eval = denominator_value;
    let mut eval_point = eval_point;

    fn finish_gkr_round<C: FieldChallenger<Felt>>(
        round_proof: LogupGkrRoundProof<Ext>,
        challenger: &mut C,
        eval_point: &mut Point<Ext>,
        numerator_eval: &mut Ext,
        denominator_eval: &mut Ext,
        round_proofs: &mut Vec<LogupGkrRoundProof<Ext>>,
    ) {
        challenger.observe_ext_element::<Ext>(round_proof.numerator_0);
        challenger.observe_ext_element::<Ext>(round_proof.numerator_1);
        challenger.observe_ext_element::<Ext>(round_proof.denominator_0);
        challenger.observe_ext_element::<Ext>(round_proof.denominator_1);

        *eval_point = round_proof.sumcheck_proof.point_and_eval.0.clone();
        let last_coordinate = challenger.sample_ext_element::<Ext>();

        *numerator_eval = round_proof.numerator_0
            + (round_proof.numerator_1 - round_proof.numerator_0) * last_coordinate;
        *denominator_eval = round_proof.denominator_0
            + (round_proof.denominator_1 - round_proof.denominator_0) * last_coordinate;
        eval_point.add_dimension_back(last_coordinate);

        round_proofs.push(round_proof);
    }

    while let Some(layer) = circuit.materialized_layers.pop() {
        let round_proof = match layer {
            GkrCircuitLayer::Materialized(layer) => {
                let depth = layer.num_row_variables as usize;
                let num_row_variables = layer.num_row_variables;
                let num_interaction_variables = layer.num_interaction_variables;
                let sp1_gpu_utils::JaggedMle {
                    col_index,
                    start_indices,
                    column_heights,
                    dense_data,
                } = layer.jagged_mle;
                if cached_meta.len() <= depth {
                    cached_meta.resize_with(depth + 1, || None);
                }
                let height = dense_data.height;
                cached_meta[depth] =
                    Some(CachedDepthMeta { col_index, start_indices, column_heights, height });
                let active_layer = ActiveCircuitLayer::from_cached(
                    dense_data,
                    cached_meta[depth].as_ref().unwrap(),
                    num_row_variables,
                    num_interaction_variables,
                );
                prove_active_materialized_round(
                    active_layer,
                    &eval_point,
                    numerator_eval,
                    denominator_eval,
                    challenger,
                    &heights,
                    &cached_meta,
                    Some(&mut fused_ws),
                )
            }
            GkrCircuitLayer::FirstLayer(layer) => prove_first_round(
                layer,
                &eval_point,
                numerator_eval,
                denominator_eval,
                challenger,
                &heights,
                &cached_meta,
                Some(&mut fused_ws),
            ),
            GkrCircuitLayer::FirstLayerVirtual(_) => unreachable!(),
        };
        finish_gkr_round(
            round_proof,
            challenger,
            &mut eval_point,
            &mut numerator_eval,
            &mut denominator_eval,
            &mut round_proofs,
        );
    }

    if circuit.num_virtual_layers > 0 {
        assert_eq!(circuit.num_virtual_layers, 1);
        circuit.num_virtual_layers = 0;
        let round_proof = if let Some((sumcheck_proof, openings)) =
            try_prove_async_virtual_first_layer_duplex(
                &circuit.input_data,
                &eval_point,
                numerator_eval,
                denominator_eval,
                &cached_meta,
                challenger,
                &mut fused_ws,
            ) {
            let [numerator_0, numerator_1, denominator_0, denominator_1] =
                openings.try_into().unwrap();
            LogupGkrRoundProof {
                numerator_0,
                numerator_1,
                denominator_0,
                denominator_1,
                sumcheck_proof,
            }
        } else {
            let layer = tracegen::generate_first_layer(&circuit.input_data, &backend);
            prove_first_round(
                layer,
                &eval_point,
                numerator_eval,
                denominator_eval,
                challenger,
                &heights,
                &cached_meta,
                Some(&mut fused_ws),
            )
        };
        finish_gkr_round(
            round_proof,
            challenger,
            &mut eval_point,
            &mut numerator_eval,
            &mut denominator_eval,
            &mut round_proofs,
        );
    }

    (eval_point, round_proofs)
}

/// End-to-end proves lookups for a given trace.
pub fn prove_logup_gkr<GC: IopCtx<F = Felt, EF = Ext>, A: MachineAir<Felt>>(
    chips: &BTreeSet<Chip<Felt, A>>,
    all_interactions: BTreeMap<String, Arc<Interactions<Felt, TaskScope>>>,
    jagged_trace_data: &JaggedTraceMle<Felt, TaskScope>,
    options: CudaLogUpGkrOptions,
    challenger: &mut GC::Challenger,
) -> LogupGkrProof<Felt, Ext>
where
    GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
{
    let CudaLogUpGkrOptions { recompute_first_layer, num_row_variables } = options;
    let backend = jagged_trace_data.backend().clone();

    let max_interaction_arity = chips
        .iter()
        .flat_map(|c| c.sends().iter().chain(c.receives().iter()))
        .map(|i| i.values.len() + 1)
        .max()
        .unwrap();
    let beta_seed_dim = max_interaction_arity.next_power_of_two().ilog2();

    let witness = GrindingPowCudaProver::grind(challenger, GKR_GRINDING_BITS, &backend);

    // Sample the logup challenges.
    let alpha = challenger.sample_ext_element::<GC::EF>();

    let beta_seed =
        (0..beta_seed_dim).map(|_| challenger.sample_ext_element::<GC::EF>()).collect::<Point<_>>();
    let _pv_challenge = challenger.sample_ext_element::<GC::EF>();

    let num_interactions =
        chips.iter().map(|chip| chip.sends().len() + chip.receives().len()).sum::<usize>();
    let num_interaction_variables = num_interactions.next_power_of_two().ilog2();

    // Run the GKR circuit and get the output.
    let (output, circuit) = generate_gkr_circuit(
        chips,
        all_interactions,
        jagged_trace_data,
        alpha,
        beta_seed,
        options,
        backend,
    );

    let DeviceLogUpGkrOutput { numerator, denominator } = &output;

    // Copy the output to host and observe the claims.
    let host_numerator = numerator.to_host().unwrap();
    let host_denominator = denominator.to_host().unwrap();
    challenger
        .observe_variable_length_extension_slice(host_numerator.guts().as_buffer().as_slice());
    challenger
        .observe_variable_length_extension_slice(host_denominator.guts().as_buffer().as_slice());

    let output_host = LogUpGkrOutput { numerator: host_numerator, denominator: host_denominator };

    // TODO: instead calculate from number of interactions.
    let initial_number_of_variables = numerator.num_variables();
    assert_eq!(initial_number_of_variables, num_interaction_variables + 1);
    let first_eval_point = challenger.sample_point::<Ext>(initial_number_of_variables);

    // Evaluate the tiny circuit outputs (<= 2^12 elements) directly on host in a single-threaded
    // pass (avoiding Rayon thread-pool contention from `Mle::eval_at` and GPU syncs).
    let (first_numerator_eval, first_denominator_eval) = eval_mle_host_pair(
        output_host.numerator.guts().as_buffer().as_slice(),
        output_host.denominator.guts().as_buffer().as_slice(),
        &first_eval_point,
    );

    let (eval_point, round_proofs) = prove_gkr_circuit(
        first_numerator_eval,
        first_denominator_eval,
        first_eval_point,
        circuit,
        challenger,
        recompute_first_layer,
    );

    // Get the evaluations for each chip at the evaluation point of the last round.
    // We accomplish this by doing jagged fix last variable on the evaluation point.
    let eval_point = eval_point.last_k(num_row_variables as usize);
    let host_evaluations = round_batch_evaluations(&eval_point, jagged_trace_data);
    let [preprocessed, main]: [Vec<MleEval<Ext>>; 2] = host_evaluations.rounds.try_into().unwrap();

    let mut chip_evaluations = BTreeMap::new();

    let mut preprocessed_so_far = 0;

    challenger.observe(Felt::from_canonical_usize(chips.len()));
    for (chip, main_evals) in chips.iter().zip_eq(main) {
        let openings = ChipEvaluation {
            main_trace_evaluations: main_evals,
            preprocessed_trace_evaluations: if chip.preprocessed_width() != 0 {
                let res = Some(preprocessed[preprocessed_so_far].clone());
                preprocessed_so_far += 1;
                res
            } else {
                None
            },
        };

        // Observe the openings.
        if let Some(prep_eval) = openings.preprocessed_trace_evaluations.as_ref() {
            challenger.observe_variable_length_extension_slice(prep_eval);
        }
        challenger.observe_variable_length_extension_slice(&openings.main_trace_evaluations);

        chip_evaluations.insert(chip.name().to_string(), openings);
    }

    let logup_evaluations = LogUpEvaluations { point: eval_point, chip_openings: chip_evaluations };

    LogupGkrProof { circuit_output: output_host, round_proofs, logup_evaluations, witness }
}

#[cfg(test)]
mod tests {
    use crate::utils::{
        generate_test_data, get_polys_from_layer, jagged_first_gkr_layer_to_device,
        jagged_gkr_layer_to_device, jagged_gkr_layer_to_host, random_first_layer, GkrTestData,
    };
    use itertools::Itertools;
    use serial_test::serial;
    use slop_challenger::{FieldChallenger, IopCtx};
    use slop_futures::queue::WorkerQueue;
    use slop_multilinear::Mle;
    use slop_sumcheck::partially_verify_sumcheck_proof;
    use sp1_core_machine::io::SP1Stdin;
    use sp1_core_machine::riscv::RiscvAir;
    use sp1_gpu_cudart::{run_sync_in_place, DevicePoint, PinnedBuffer};
    use sp1_gpu_jagged_tracegen::{
        full_tracegen,
        test_utils::tracegen_setup::{self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT},
        CORE_MAX_TRACE_SIZE,
    };
    use sp1_gpu_utils::TestGC;
    use sp1_hypercube::{prover::ProverSemaphore, SP1SC};
    use std::sync::Arc;

    use crate::execution::{extract_outputs, gkr_transition, layer_transition};

    use super::*;

    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    #[serial]
    fn test_logup_gkr_circuit_transition() {
        let mut rng = StdRng::seed_from_u64(1);

        let interaction_row_counts: Vec<u32> =
            vec![(1 << 10) + 32, (1 << 10) - 2, 1 << 6, 1 << 8, (1 << 10) + 2];
        let (layer, test_data) = generate_test_data(&mut rng, interaction_row_counts, None);
        let GkrTestData { numerator_0, numerator_1, denominator_0, denominator_1 } = test_data;

        let GkrLayer { jagged_mle, num_interaction_variables, num_row_variables } = layer;

        run_sync_in_place(move |t| {
            let jagged_mle = jagged_gkr_layer_to_device(jagged_mle, &t);

            let layer = GkrLayer { jagged_mle, num_interaction_variables, num_row_variables };

            // Test a single transition.
            let next_layer = layer_transition(&layer);

            let GkrLayer {
                jagged_mle: next_layer_data,
                num_interaction_variables,
                num_row_variables,
            } = next_layer;

            let next_layer_data = jagged_gkr_layer_to_host(next_layer_data);

            let next_layer_host = GkrLayer {
                jagged_mle: next_layer_data,
                num_interaction_variables,
                num_row_variables,
            };

            let next_layer_data = get_polys_from_layer(&next_layer_host);

            let next_numerator_0 = next_layer_data.numerator_0;
            let next_numerator_1 = next_layer_data.numerator_1;
            let next_denominator_0 = next_layer_data.denominator_0;
            let next_denominator_1 = next_layer_data.denominator_1;

            let next_n_values = next_numerator_0
                .guts()
                .as_slice()
                .iter()
                .interleave(next_numerator_1.guts().as_slice())
                .copied()
                .collect::<Vec<_>>();
            assert_eq!(next_n_values.len(), numerator_0.guts().as_slice().len());
            let next_d_values = next_denominator_0
                .guts()
                .as_slice()
                .iter()
                .interleave(next_denominator_1.guts().as_slice())
                .copied()
                .collect::<Vec<_>>();

            for (i, (((((next_n, next_d), n_0), n_1), d_0), d_1)) in next_n_values
                .iter()
                .zip_eq(next_d_values)
                .zip_eq(numerator_0.guts().as_slice())
                .zip_eq(numerator_1.guts().as_slice())
                .zip_eq(denominator_0.guts().as_slice())
                .zip_eq(denominator_1.guts().as_slice())
                .enumerate()
            {
                assert_eq!(next_d, *d_0 * *d_1, "failed at index {i}");
                assert_eq!(*next_n, *n_0 * *d_1 + *n_1 * *d_0, "failed at index {i}");
            }
        })
        .unwrap();
    }

    #[test]
    #[serial]
    fn test_logup_gkr_round_prover() {
        let mut rng = StdRng::seed_from_u64(1);

        let get_challenger = move || TestGC::default_challenger();

        let interaction_row_counts: Vec<u32> = vec![
            99064, 99064, 99064, 188896, 188896, 188896, 85256, 107776, 107776, 25112, 25112,
            25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112,
            25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112, 25112,
            25112, 25112, 25112, 25112, 25112, 25112, 56360, 56360, 56360, 56360, 56360, 56360, 4,
            169496, 169496, 169496, 169496, 169496,
        ];
        let layer = random_first_layer(&mut rng, interaction_row_counts, Some(19));
        println!("generated test data");

        let FirstGkrLayer { jagged_mle, num_interaction_variables, num_row_variables } = layer;

        println!("num row variables: {}", num_row_variables);

        let first_eval_point = Point::<Ext>::rand(&mut rng, num_interaction_variables + 1);

        run_sync_in_place(move |t| {
            let jagged_mle = jagged_first_gkr_layer_to_device(jagged_mle, &t);

            let layer = FirstGkrLayer { jagged_mle, num_interaction_variables, num_row_variables };
            let layer = GkrCircuitLayer::FirstLayer(layer);

            t.synchronize_blocking().unwrap();
            let time = std::time::Instant::now();
            let mut layers = vec![layer];
            for _ in 0..num_row_variables - 1 {
                let layer = gkr_transition(layers.last().unwrap());
                layers.push(layer);
            }
            t.synchronize_blocking().unwrap();
            println!("trace generation time: {:?}", time.elapsed());

            let time = std::time::Instant::now();
            layers.reverse();
            let first_layer =
                if let GkrCircuitLayer::Materialized(first_layer) = layers.first().unwrap() {
                    first_layer
                } else {
                    panic!("first layer not correct");
                };
            assert_eq!(first_layer.num_row_variables, 1);

            let output = extract_outputs(first_layer, num_interaction_variables);
            println!("time to extract values: {:?}", time.elapsed());

            let first_point_device =
                DevicePoint::from_host(&first_eval_point, &t).unwrap().into_inner();
            let device_numerator = output.numerator;
            let device_denominator = output.denominator;
            let first_point_eq = DevicePoint::new(first_point_device).partial_lagrange();
            let first_numerator_eval =
                device_numerator.eval_at_eq(&first_point_eq).to_host_vec().unwrap()[0];
            let first_denominator_eval =
                device_denominator.eval_at_eq(&first_point_eq).to_host_vec().unwrap()[0];

            let mut challenger = get_challenger();
            t.synchronize_blocking().unwrap();
            let time = std::time::Instant::now();
            let mut round_proofs = Vec::new();
            // Follow the GKR protocol layer by layer.
            let mut numerator_eval = first_numerator_eval;
            let mut denominator_eval = first_denominator_eval;
            let mut eval_point = first_eval_point.clone();

            for layer in layers {
                let round_proof = prove_round(
                    layer,
                    &eval_point,
                    numerator_eval,
                    denominator_eval,
                    &mut challenger,
                );

                // Observe the prover message.
                challenger.observe_ext_element(round_proof.numerator_0);
                challenger.observe_ext_element(round_proof.numerator_1);
                challenger.observe_ext_element(round_proof.denominator_0);
                challenger.observe_ext_element(round_proof.denominator_1);
                // Get the evaluation point for the claims.
                eval_point = round_proof.sumcheck_proof.point_and_eval.0.clone();
                // Sample the last coordinate.
                let last_coordinate = challenger.sample_ext_element::<Ext>();
                // Compute the evaluation of the numerator and denominator at the last coordinate.
                numerator_eval = round_proof.numerator_0
                    + (round_proof.numerator_1 - round_proof.numerator_0) * last_coordinate;
                denominator_eval = round_proof.denominator_0
                    + (round_proof.denominator_1 - round_proof.denominator_0) * last_coordinate;
                eval_point.add_dimension_back(last_coordinate);
                // Add the round proof to the total
                round_proofs.push(round_proof);
            }
            t.synchronize_blocking().unwrap();
            println!("proof generation time: {:?}", time.elapsed());

            // Follow the GKR protocol layer by layer.
            let mut challenger = get_challenger();
            let mut numerator_eval = first_numerator_eval;
            let mut denominator_eval = first_denominator_eval;
            let mut eval_point = first_eval_point;
            let num_proofs = round_proofs.len();
            println!("Num rounds: {num_proofs}");
            for (i, round_proof) in round_proofs.iter().enumerate() {
                // Get the batching challenge for combining the claims.
                let lambda = challenger.sample_ext_element::<Ext>();
                // Check that the claimed sum is consitent with the previous round values.
                let expected_claim = numerator_eval * lambda + denominator_eval;
                assert_eq!(round_proof.sumcheck_proof.claimed_sum, expected_claim);
                // Verify the sumcheck proof.
                partially_verify_sumcheck_proof(
                    &round_proof.sumcheck_proof,
                    &mut challenger,
                    i + num_interaction_variables as usize + 1,
                    3,
                )
                .unwrap();
                // Verify that the evaluation claim is consistent with the prover messages.
                let (point, final_eval) = round_proof.sumcheck_proof.point_and_eval.clone();
                let eq_eval = Mle::full_lagrange_eval(&point, &eval_point);
                let numerator_sumcheck_eval = round_proof.numerator_0 * round_proof.denominator_1
                    + round_proof.numerator_1 * round_proof.denominator_0;
                let denominator_sumcheck_eval =
                    round_proof.denominator_0 * round_proof.denominator_1;
                let expected_final_eval =
                    eq_eval * (numerator_sumcheck_eval * lambda + denominator_sumcheck_eval);

                assert_eq!(final_eval, expected_final_eval, "Failure in round {i}");

                // Observe the prover message.
                challenger.observe_ext_element(round_proof.numerator_0);
                challenger.observe_ext_element(round_proof.numerator_1);
                challenger.observe_ext_element(round_proof.denominator_0);
                challenger.observe_ext_element(round_proof.denominator_1);

                // Get the evaluation point for the claims.
                eval_point = round_proof.sumcheck_proof.point_and_eval.0.clone();

                // Sample the last coordinate and add to the point.
                let last_coordinate = challenger.sample_ext_element::<Ext>();
                eval_point.add_dimension_back(last_coordinate);
                // Update the evaluation of the numerator and denominator at the last coordinate.
                numerator_eval = round_proof.numerator_0
                    + (round_proof.numerator_1 - round_proof.numerator_0) * last_coordinate;
                denominator_eval = round_proof.denominator_0
                    + (round_proof.denominator_1 - round_proof.denominator_0) * last_coordinate;
            }
        })
        .unwrap();
    }

    #[test]
    #[serial]
    fn test_logup_gkr_e2e() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (machine, record, program) =
            rt.block_on(tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()));

        run_sync_in_place(|scope| {
            // *********** Generate traces using the host tracegen. ***********
            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = rt.block_on(queue.pop()).unwrap();
            let (public_values, jagged_trace_data, shard_chips, _permit) =
                rt.block_on(full_tracegen(
                    &machine,
                    program.clone(),
                    Arc::new(record),
                    &buffer,
                    CORE_MAX_TRACE_SIZE as usize,
                    LOG_STACKING_HEIGHT,
                    CORE_MAX_LOG_ROW_COUNT,
                    &scope,
                    ProverSemaphore::new(1),
                    true,
                ));

            // *********** Generate LogupGKR traces and prove end to end ***********
            let challenger = TestGC::default_challenger();

            let shard_chips = machine.smallest_cluster(&shard_chips).unwrap();

            let mut all_interactions = BTreeMap::new();
            for chip in shard_chips.iter() {
                let interactions = Interactions::new(chip.sends(), chip.receives());
                let device_interactions = interactions.copy_to_device(&scope).unwrap();
                all_interactions.insert(chip.name().to_string(), Arc::new(device_interactions));
            }

            let mut prover_challenger = challenger.clone();
            let proof = super::prove_logup_gkr::<TestGC, RiscvAir<Felt>>(
                shard_chips,
                all_interactions,
                &jagged_trace_data,
                CudaLogUpGkrOptions {
                    recompute_first_layer: true,
                    num_row_variables: CORE_MAX_LOG_ROW_COUNT,
                },
                &mut prover_challenger,
            );
            let prover_challenge: Ext = prover_challenger.sample_ext_element();

            let degrees = shard_chips
                .iter()
                .map(|c| {
                    let poly_size = jagged_trace_data.main_poly_height(c.name()).unwrap();

                    let threshold_point =
                        Point::<Felt>::from_usize(poly_size, CORE_MAX_LOG_ROW_COUNT as usize + 1);
                    (c.name().to_string(), threshold_point)
                })
                .collect();

            let mut verifier_challenger = challenger.clone();
            sp1_hypercube::LogUpGkrVerifier::<TestGC, SP1SC<TestGC, RiscvAir<Felt>>>::verify_logup_gkr(
                shard_chips,
                &degrees,
                CORE_MAX_LOG_ROW_COUNT as usize,
                &proof,
                &public_values,
                &mut verifier_challenger,
            )
            .unwrap();

            // Assert the prover and verifier have the same challenger state.
            let verifier_challenge: Ext = verifier_challenger.sample_ext_element();
            assert_eq!(verifier_challenge, prover_challenge);
        })
        .unwrap();
    }
}
