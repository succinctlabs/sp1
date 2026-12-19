use std::{
    collections::{BTreeMap, BTreeSet},
    iter::once,
    sync::Arc,
};

use slop_alloc::{
    mem::{CopyDirection, DeviceMemory},
    Buffer, HasBackend,
};
use slop_multilinear::Point;
use slop_tensor::Tensor;
use sp1_gpu_cudart::{
    args,
    sys::kernels::{
        logup_gkr_populate_first_and_transition_batched,
        logup_gkr_populate_last_circuit_layer_batched,
    },
    DeviceBuffer, DevicePoint, TaskScope,
};
use sp1_hypercube::{air::MachineAir, Chip};
use tracing::instrument;

use crate::{
    execution::{
        first_layer_transition_with_meta, layer_transition2_with_meta, layer_transition_with_meta,
        DeviceLogUpGkrOutput, LayerMeta,
    },
    extract_outputs,
    interactions::{Interactions, InteractionsRaw},
    layer::{JaggedFirstGkrLayer, JaggedGkrLayer},
    utils::{FirstGkrLayer, GkrCircuitLayer, GkrInputData, GkrLayer, LogUpCudaCircuit},
};
use sp1_gpu_utils::{traces::JaggedTraceMle, JaggedMle};
use sp1_gpu_utils::{Ext, Felt};

#[derive(Clone, Copy)]
#[repr(C)]
struct BatchedTracegenChipDesc {
    interactions: InteractionsRaw<Felt>,
    preprocessed: *const Felt,
    main: *const Felt,
    interaction_offset: usize,
    trace_height: usize,
    first_block: u32,
    blocks_x: u32,
    num_interactions: u32,
    is_padding: u32,
}

unsafe impl Send for BatchedTracegenChipDesc {}
unsafe impl Sync for BatchedTracegenChipDesc {}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct VirtualFirstChipDesc {
    pub interactions: InteractionsRaw<Felt>,
    pub preprocessed: *const Felt,
    pub main: *const Felt,
    pub interaction_offset: usize,
    pub trace_height: usize,
    pub first_tile: u32,
    pub tiles_x: u32,
    pub out_total_elems: u32,
    pub num_interactions: u32,
    pub is_padding: u32,
}

unsafe impl Send for VirtualFirstChipDesc {}
unsafe impl Sync for VirtualFirstChipDesc {}

pub(crate) fn can_use_virtual_first_layer(input_data: &GkrInputData<'_>) -> bool {
    if input_data.num_row_variables < 4 {
        return false;
    }
    input_data.all_interactions.iter().filter(|(name, _)| input_data.chip_set.contains(*name)).all(
        |(name, _)| {
            let rh = input_data.main_poly_height(name).unwrap();
            rh == 0 || (rh >= 8 && rh.is_multiple_of(8))
        },
    )
}

pub(crate) fn build_virtual_first_descs(
    input_data: &GkrInputData<'_>,
    is_fix: bool,
) -> (Vec<VirtualFirstChipDesc>, u32, usize) {
    const TILE_ELEMS: usize = 256;
    let mut interaction_offset = 0usize;
    let mut total_tiles = 0u32;
    let mut descs = Vec::new();
    for (name, interactions) in
        input_data.all_interactions.iter().filter(|(name, _)| input_data.chip_set.contains(*name))
    {
        let num_interactions = interactions.num_interactions;
        let real_height = input_data.main_poly_height(name).unwrap();
        if num_interactions > 0 {
            let is_padding = real_height == 0;
            let out_total_elems = if is_fix {
                let h0 = std::cmp::max(real_height, 8).div_ceil(4);
                let h1 = h0.div_ceil(4) * 2;
                let h2 = h1.div_ceil(4) * 2;
                h2 * 2
            } else if is_padding {
                4
            } else {
                real_height >> 1
            };
            let tiles_x = out_total_elems.div_ceil(TILE_ELEMS) as u32;
            let chip_tiles = tiles_x * (num_interactions as u32);
            let (preprocessed, main) =
                unsafe { (input_data.preprocessed_ptr(name), input_data.main_ptr(name)) };
            descs.push(VirtualFirstChipDesc {
                interactions: interactions.as_raw(),
                preprocessed,
                main,
                interaction_offset,
                trace_height: real_height,
                first_tile: total_tiles,
                tiles_x,
                out_total_elems: out_total_elems as u32,
                num_interactions: num_interactions as u32,
                is_padding: u32::from(is_padding),
            });
            total_tiles += chip_tiles;
        }
        interaction_offset += num_interactions;
    }
    (descs, total_tiles, interaction_offset)
}

pub struct CudaLogUpGkrOptions {
    pub recompute_first_layer: bool,
    pub num_row_variables: u32,
}

/// Generates the first layer of the GKR circuit.
///
/// Processes all of the chip interaction information and traces into GKR circuit format.
#[instrument(skip_all, level = "debug")]
pub fn generate_first_layer<'a>(
    input_data: &GkrInputData<'a>,
    backend: &TaskScope,
) -> FirstGkrLayer {
    generate_first_layer_with_counts(input_data, backend, None).0
}

fn async_d2d_slice(
    src_flat: &Buffer<u32, TaskScope>,
    offset: usize,
    len: usize,
    backend: &TaskScope,
) -> Buffer<u32, TaskScope> {
    let mut dst = Buffer::<u32, TaskScope>::with_capacity_in(len, backend.clone());
    unsafe {
        backend
            .copy_nonoverlapping(
                src_flat.as_ptr().add(offset) as *const u8,
                dst.as_mut_ptr() as *mut u8,
                len * std::mem::size_of::<u32>(),
                CopyDirection::DeviceToDevice,
            )
            .unwrap();
        dst.assume_init();
    }
    dst
}

struct PreUploadedMeta<'a> {
    flat: &'a Buffer<u32, TaskScope>,
    start_off: usize,
    start_len: usize,
    cnt_off: usize,
    cnt_len: usize,
    height: usize,
}

fn generate_first_layer_with_counts<'a>(
    input_data: &GkrInputData<'a>,
    backend: &TaskScope,
    pre_uploaded_meta: Option<PreUploadedMeta<'_>>,
) -> (FirstGkrLayer, Vec<u32>) {
    let num_row_variables = input_data.num_row_variables - 1;

    let (interaction_row_counts, interaction_start_indices, interaction_row_counts_dev, height) =
        if let Some(m) = pre_uploaded_meta {
            let start_dev = async_d2d_slice(m.flat, m.start_off, m.start_len, backend);
            let counts_dev = async_d2d_slice(m.flat, m.cnt_off, m.cnt_len, backend);
            (Vec::new(), start_dev, counts_dev, m.height)
        } else {
            let counts = compute_first_layer_counts(input_data);
            let start_indices = once(0u32)
                .chain(counts.iter().scan(0u32, |acc, &x| {
                    *acc += x;
                    Some(*acc)
                }))
                .collect::<Vec<_>>();
            let h = *start_indices.last().unwrap() as usize;
            let mut flat_host = Vec::with_capacity(start_indices.len() + counts.len());
            flat_host.extend_from_slice(&start_indices);
            flat_host.extend_from_slice(&counts);
            let flat_dev = DeviceBuffer::from_host_slice(&flat_host, backend).unwrap().into_inner();
            let start_dev = async_d2d_slice(&flat_dev, 0, start_indices.len(), backend);
            let counts_dev = async_d2d_slice(&flat_dev, start_indices.len(), counts.len(), backend);
            (counts, start_dev, counts_dev, h)
        };

    let mut interaction_data = Buffer::<u32, _>::with_capacity_in(height, backend.clone());
    let mut numerator = Tensor::<Felt, _>::with_sizes_in([2, 1, height * 2], backend.clone());
    let mut denominator = Tensor::<Ext, _>::with_sizes_in([2, 1, height * 2], backend.clone());

    let beta = input_data.beta_seed.clone();
    let beta = DevicePoint::from_host(&beta, backend).unwrap().into_inner();
    let betas = DevicePoint::new(beta).partial_lagrange();

    // Generate traces for all chips in a single batched launch.
    const BLOCK_SIZE: usize = 256;
    let mut interaction_offset = 0usize;
    let mut total_blocks = 0u32;
    let mut descs = Vec::new();
    for (name, interactions) in
        input_data.all_interactions.iter().filter(|(name, _)| input_data.chip_set.contains(*name))
    {
        let num_interactions = interactions.num_interactions;
        let real_height = input_data.main_poly_height(name).unwrap();
        // To fit the padding requirement, each trace must have even height.
        assert_eq!(real_height % 2, 0);
        if num_interactions > 0 {
            let is_padding = real_height == 0;
            let matrix_height = std::cmp::max(real_height, 2);
            let half_height = matrix_height.div_ceil(2);
            let blocks_x = half_height.div_ceil(BLOCK_SIZE) as u32;
            let chip_blocks = blocks_x * (num_interactions as u32);
            let (preprocessed, main) =
                unsafe { (input_data.preprocessed_ptr(name), input_data.main_ptr(name)) };
            descs.push(BatchedTracegenChipDesc {
                interactions: interactions.as_raw(),
                preprocessed,
                main,
                interaction_offset,
                trace_height: real_height,
                first_block: total_blocks,
                blocks_x,
                num_interactions: num_interactions as u32,
                is_padding: u32::from(is_padding),
            });
            total_blocks += chip_blocks;
        }
        interaction_offset += num_interactions;
    }

    if total_blocks > 0 {
        let num_chips = descs.len() as u32;
        let descs_dev = DeviceBuffer::from_host_slice(&descs, backend).unwrap().into_inner();
        unsafe {
            let args = args!(
                descs_dev.as_ptr(),
                num_chips,
                interaction_start_indices.as_ptr(),
                interaction_data.as_mut_ptr(),
                numerator.as_mut_ptr(),
                denominator.as_mut_ptr(),
                input_data.alpha,
                betas.guts().as_ptr(),
                height
            );
            backend
                .launch_kernel(
                    logup_gkr_populate_last_circuit_layer_batched(),
                    (total_blocks as usize, 1, 1),
                    BLOCK_SIZE,
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    unsafe {
        interaction_data.assume_init();
        numerator.assume_init();
        denominator.assume_init();
    }

    // Height is half of the actual height of the numerator tensor.
    let height = numerator.sizes()[2] / 2;
    let jagged_layer = JaggedFirstGkrLayer { numerator, denominator, height };

    let jagged_mle = JaggedMle::new(
        jagged_layer,
        interaction_data,
        interaction_start_indices,
        interaction_row_counts_dev,
    );

    let num_interaction_variables = interaction_offset.next_power_of_two().ilog2();

    (
        FirstGkrLayer { jagged_mle, num_row_variables, num_interaction_variables },
        interaction_row_counts,
    )
}

fn compute_first_layer_counts(input_data: &GkrInputData<'_>) -> Vec<u32> {
    let mut counts = Vec::new();
    for (name, interactions) in
        input_data.all_interactions.iter().filter(|(name, _)| input_data.chip_set.contains(*name))
    {
        let real_height = input_data.main_poly_height(name).unwrap();
        let height = std::cmp::max(real_height, 8).div_ceil(4) as u32;
        counts.resize(counts.len() + interactions.num_interactions, height);
    }
    counts
}

impl<'a> LogUpCudaCircuit<'a, TaskScope> {
    pub fn next(&'_ mut self, _recompute_first_layer: bool) -> Option<GkrCircuitLayer<'_>> {
        if let Some(layer) = self.materialized_layers.pop() {
            Some(layer)
        } else {
            if self.num_virtual_layers == 0 {
                return None;
            }
            assert!(self.num_virtual_layers == 1);
            // Fallback materialization when caller iterates layers directly instead of fused proving.
            let layer = generate_first_layer(&self.input_data, self.backend());
            self.num_virtual_layers = 0;
            Some(GkrCircuitLayer::FirstLayer(layer))
        }
    }
}

/// Generates a GKR circuit from the given chips and jagged trace data.
#[instrument(skip_all, level = "debug")]
pub fn generate_gkr_circuit<'a, A: MachineAir<Felt>>(
    chips: &BTreeSet<Chip<Felt, A>>,
    all_interactions: BTreeMap<String, Arc<Interactions<Felt, TaskScope>>>,
    jagged_trace_data: &'a JaggedTraceMle<Felt, TaskScope>,
    alpha: Ext,
    beta_seed: Point<Ext>,
    options: CudaLogUpGkrOptions,
    backend: TaskScope,
) -> (DeviceLogUpGkrOutput<Ext>, LogUpCudaCircuit<'a, TaskScope>) {
    let CudaLogUpGkrOptions { recompute_first_layer, num_row_variables } = options;
    let input_data = GkrInputData {
        chip_set: chips.iter().map(|chip| chip.name().to_string()).collect(),
        all_interactions,
        jagged_trace_data,
        alpha,
        beta_seed,
        num_row_variables,
        backend: backend.clone(),
    };

    let mut materialized_layers = Vec::new();
    let num_row_variables_first = input_data.num_row_variables - 1;

    // Precompute ALL layers' (start_indices, column_heights, output_height) on CPU and upload
    // them in ONE single H2D transfer before launching any GPU kernels (zero stream syncs across
    // the entire circuit generation).
    let mut cur_row_counts = compute_first_layer_counts(&input_data);
    let n_cols = cur_row_counts.len();
    let num_layers_total = num_row_variables_first as usize; // first + (num_row_variables_first - 1) transitions
    let mut flat_host = Vec::with_capacity(num_layers_total * (2 * n_cols + 1));
    let mut layer_specs: Vec<(usize, usize, usize, usize, usize)> =
        Vec::with_capacity(num_layers_total);

    let push_spec = |counts: &[u32],
                     flat: &mut Vec<u32>,
                     specs: &mut Vec<(usize, usize, usize, usize, usize)>| {
        let start_off = flat.len();
        let mut acc = 0u32;
        flat.push(0u32);
        for &h in counts {
            acc += h;
            flat.push(acc);
        }
        let start_len = counts.len() + 1;
        let cnt_off = flat.len();
        flat.extend_from_slice(counts);
        let cnt_len = counts.len();
        specs.push((start_off, start_len, cnt_off, cnt_len, acc as usize));
    };

    push_spec(&cur_row_counts, &mut flat_host, &mut layer_specs);
    for _ in 0..(num_row_variables_first - 1) {
        for h in cur_row_counts.iter_mut() {
            *h = h.div_ceil(4) * 2;
        }
        push_spec(&cur_row_counts, &mut flat_host, &mut layer_specs);
    }

    let flat_dev = DeviceBuffer::from_host_slice(&flat_host, &backend).unwrap().into_inner();
    let (s0, sl0, c0, cl0, h0) = layer_specs[0];
    let (s1, sl1, c1, cl1, h1) = layer_specs[1];

    let can_fuse_first_transition = input_data
        .all_interactions
        .iter()
        .filter(|(name, _)| input_data.chip_set.contains(*name))
        .all(|(name, _)| {
            let rh = input_data.main_poly_height(name).unwrap();
            rh == 0 || (rh >= 8 && rh.is_multiple_of(8))
        });

    let can_fuse_l2 = can_fuse_first_transition
        && num_row_variables_first >= 3
        && input_data
            .all_interactions
            .iter()
            .filter(|(name, _)| input_data.chip_set.contains(*name))
            .all(|(name, _)| {
                let rh = input_data.main_poly_height(name).unwrap();
                rh == 0 || rh == 8 || (rh >= 16 && rh.is_multiple_of(16))
            });

    let use_virtual_first = can_use_virtual_first_layer(&input_data);

    let (num_row_variables, num_interaction_variables, fused_l2) = if can_fuse_first_transition {
        let mut first_bufs = if recompute_first_layer || use_virtual_first {
            None
        } else {
            let start_dev_0 = async_d2d_slice(&flat_dev, s0, sl0, &backend);
            let counts_dev_0 = async_d2d_slice(&flat_dev, c0, cl0, &backend);
            let col_index_0 = Buffer::<u32, _>::with_capacity_in(h0, backend.clone());
            let numerator_0 = Tensor::<Felt, _>::with_sizes_in([2, 1, h0 * 2], backend.clone());
            let denominator_0 = Tensor::<Ext, _>::with_sizes_in([2, 1, h0 * 2], backend.clone());
            Some((start_dev_0, counts_dev_0, col_index_0, numerator_0, denominator_0))
        };

        let start_dev_1 = async_d2d_slice(&flat_dev, s1, sl1, &backend);
        let counts_dev_1 = async_d2d_slice(&flat_dev, c1, cl1, &backend);
        let mut col_index_1 = Buffer::<u32, _>::with_capacity_in(h1, backend.clone());
        let mut out_layer_1 = Tensor::<Ext, _>::with_sizes_in([4, 1, h1 * 2], backend.clone());

        let mut l2_bufs = if can_fuse_l2 {
            let (s2, sl2, c2, cl2, h2) = layer_specs[2];
            let start_dev_2 = async_d2d_slice(&flat_dev, s2, sl2, &backend);
            let counts_dev_2 = async_d2d_slice(&flat_dev, c2, cl2, &backend);
            let col_index_2 = Buffer::<u32, _>::with_capacity_in(h2, backend.clone());
            let out_layer_2 = Tensor::<Ext, _>::with_sizes_in([4, 1, h2 * 2], backend.clone());
            Some((start_dev_2, counts_dev_2, col_index_2, out_layer_2, h2))
        } else {
            None
        };

        let beta = DevicePoint::from_host(&input_data.beta_seed, &backend).unwrap().into_inner();
        let betas = DevicePoint::new(beta).partial_lagrange();

        const BLOCK_SIZE: usize = 256;
        const TILES_PER_BLOCK: usize = 4;
        let mut interaction_offset = 0usize;
        let mut total_blocks = 0u32;
        let mut descs = Vec::new();
        for (name, interactions) in input_data
            .all_interactions
            .iter()
            .filter(|(name, _)| input_data.chip_set.contains(*name))
        {
            let num_interactions = interactions.num_interactions;
            let real_height = input_data.main_poly_height(name).unwrap();
            if num_interactions > 0 {
                let is_padding = real_height == 0;
                let num_pairs = if is_padding { 1 } else { real_height >> 1 };
                let blocks_x = if is_padding {
                    1u32
                } else {
                    num_pairs.div_ceil(BLOCK_SIZE * TILES_PER_BLOCK) as u32
                };
                let chip_blocks = blocks_x * (num_interactions as u32);
                let (preprocessed, main) =
                    unsafe { (input_data.preprocessed_ptr(name), input_data.main_ptr(name)) };
                descs.push(BatchedTracegenChipDesc {
                    interactions: interactions.as_raw(),
                    preprocessed,
                    main,
                    interaction_offset,
                    trace_height: real_height,
                    first_block: total_blocks,
                    blocks_x,
                    num_interactions: num_interactions as u32,
                    is_padding: u32::from(is_padding),
                });
                total_blocks += chip_blocks;
            }
            interaction_offset += num_interactions;
        }

        if total_blocks > 0 {
            let num_chips = descs.len() as u32;
            let descs_dev = DeviceBuffer::from_host_slice(&descs, &backend).unwrap().into_inner();
            let (start0_ptr, col0_ptr, num0_ptr, den0_ptr) = match first_bufs.as_mut() {
                Some((s0_buf, _, c0_buf, n0_buf, d0_buf)) => {
                    (s0_buf.as_ptr(), c0_buf.as_mut_ptr(), n0_buf.as_mut_ptr(), d0_buf.as_mut_ptr())
                }
                None => (
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                ),
            };
            let (start2_ptr, col2_ptr, out2_ptr, h2) = match l2_bufs.as_mut() {
                Some((s2_buf, _, c2_buf, o2_buf, h2_val)) => {
                    (s2_buf.as_ptr(), c2_buf.as_mut_ptr(), o2_buf.as_mut_ptr(), *h2_val)
                }
                None => (std::ptr::null(), std::ptr::null_mut(), std::ptr::null_mut(), 0usize),
            };
            unsafe {
                let args = args!(
                    descs_dev.as_ptr(),
                    num_chips,
                    start0_ptr,
                    col0_ptr,
                    num0_ptr,
                    den0_ptr,
                    start_dev_1.as_ptr(),
                    col_index_1.as_mut_ptr(),
                    out_layer_1.as_mut_ptr(),
                    start2_ptr,
                    col2_ptr,
                    out2_ptr,
                    input_data.alpha,
                    betas.guts().as_ptr(),
                    h0,
                    h1,
                    h2
                );
                backend
                    .launch_kernel(
                        logup_gkr_populate_first_and_transition_batched(),
                        (total_blocks as usize, 1, 1),
                        BLOCK_SIZE,
                        &args,
                        0,
                    )
                    .unwrap();
            }
        }

        let num_interaction_variables = interaction_offset.next_power_of_two().ilog2();
        if let Some((
            start_dev_0,
            counts_dev_0,
            mut col_index_0,
            mut numerator_0,
            mut denominator_0,
        )) = first_bufs
        {
            unsafe {
                col_index_0.assume_init();
                numerator_0.assume_init();
                denominator_0.assume_init();
            }
            let first_layer = FirstGkrLayer {
                jagged_mle: JaggedMle::new(
                    JaggedFirstGkrLayer {
                        numerator: numerator_0,
                        denominator: denominator_0,
                        height: h0,
                    },
                    col_index_0,
                    start_dev_0,
                    counts_dev_0,
                ),
                num_row_variables: num_row_variables_first,
                num_interaction_variables,
            };
            materialized_layers.push(GkrCircuitLayer::FirstLayer(first_layer));
        }

        unsafe {
            col_index_1.assume_init();
            out_layer_1.assume_init();
        }
        let layer_1 = GkrLayer {
            jagged_mle: JaggedMle::new(
                JaggedGkrLayer::new(out_layer_1, h1),
                col_index_1,
                start_dev_1,
                counts_dev_1,
            ),
            num_row_variables: num_row_variables_first - 1,
            num_interaction_variables,
        };
        materialized_layers.push(GkrCircuitLayer::Materialized(layer_1));

        let fused_l2 = if let Some((
            start_dev_2,
            counts_dev_2,
            mut col_index_2,
            mut out_layer_2,
            h2,
        )) = l2_bufs
        {
            unsafe {
                col_index_2.assume_init();
                out_layer_2.assume_init();
            }
            let layer_2 = GkrLayer {
                jagged_mle: JaggedMle::new(
                    JaggedGkrLayer::new(out_layer_2, h2),
                    col_index_2,
                    start_dev_2,
                    counts_dev_2,
                ),
                num_row_variables: num_row_variables_first - 2,
                num_interaction_variables,
            };
            materialized_layers.push(GkrCircuitLayer::Materialized(layer_2));
            true
        } else {
            false
        };
        (num_row_variables_first, num_interaction_variables, fused_l2)
    } else {
        let (first_layer, _) = generate_first_layer_with_counts(
            &input_data,
            &backend,
            Some(PreUploadedMeta {
                flat: &flat_dev,
                start_off: s0,
                start_len: sl0,
                cnt_off: c0,
                cnt_len: cl0,
                height: h0,
            }),
        );
        let num_row_variables = first_layer.num_row_variables;
        let num_interaction_variables = first_layer.num_interaction_variables;

        let start_dev = async_d2d_slice(&flat_dev, s1, sl1, &backend);
        let counts_dev = async_d2d_slice(&flat_dev, c1, cl1, &backend);
        let layer = GkrCircuitLayer::Materialized(first_layer_transition_with_meta(
            &first_layer,
            start_dev,
            counts_dev,
            h1,
        ));

        let first_layer = GkrCircuitLayer::FirstLayer(first_layer);
        if recompute_first_layer {
            drop(first_layer);
        } else {
            materialized_layers.push(first_layer);
        }

        materialized_layers.push(layer);
        (num_row_variables, num_interaction_variables, false)
    };
    let num_transitions = (num_row_variables - 2) as usize;
    let mut i = if fused_l2 { 1usize } else { 0usize };
    while i + 1 < num_transitions {
        let (s1, sl1, c1, cl1, h1) = layer_specs[i + 2];
        let (s2, sl2, c2, cl2, h2) = layer_specs[i + 3];
        let mid_meta = LayerMeta {
            start_indices: async_d2d_slice(&flat_dev, s1, sl1, &backend),
            row_counts: async_d2d_slice(&flat_dev, c1, cl1, &backend),
            height: h1,
        };
        let out_meta = LayerMeta {
            start_indices: async_d2d_slice(&flat_dev, s2, sl2, &backend),
            row_counts: async_d2d_slice(&flat_dev, c2, cl2, &backend),
            height: h2,
        };
        let prev = match materialized_layers.last().unwrap() {
            GkrCircuitLayer::Materialized(l) => l,
            _ => unreachable!(),
        };
        let (mid_layer, out_layer) = tracing::trace_span!("gkr transition2", layer = i)
            .in_scope(|| layer_transition2_with_meta(prev, mid_meta, out_meta));
        materialized_layers.push(GkrCircuitLayer::Materialized(mid_layer));
        materialized_layers.push(GkrCircuitLayer::Materialized(out_layer));
        i += 2;
    }
    if i < num_transitions {
        let (si, sli, ci, cli, out_height) = layer_specs[i + 2];
        let start_dev = async_d2d_slice(&flat_dev, si, sli, &backend);
        let counts_dev = async_d2d_slice(&flat_dev, ci, cli, &backend);
        let prev = match materialized_layers.last().unwrap() {
            GkrCircuitLayer::Materialized(l) => l,
            _ => unreachable!(),
        };
        let layer = tracing::trace_span!("gkr transition", layer = i).in_scope(|| {
            GkrCircuitLayer::Materialized(layer_transition_with_meta(
                prev, start_dev, counts_dev, out_height,
            ))
        });
        materialized_layers.push(layer);
    }

    let last_layer =
        if let GkrCircuitLayer::Materialized(last_layer) = materialized_layers.last().unwrap() {
            last_layer
        } else {
            panic!("last layer not correct");
        };
    assert_eq!(last_layer.num_row_variables, 1);

    // Extract the outputs from the last layer.
    let output = extract_outputs(last_layer, num_interaction_variables);
    let num_virtual_layers =
        if matches!(materialized_layers.first(), Some(GkrCircuitLayer::FirstLayer(_))) {
            0
        } else {
            1
        };
    let circuit = LogUpCudaCircuit { materialized_layers, input_data, num_virtual_layers };

    (output, circuit)
}
