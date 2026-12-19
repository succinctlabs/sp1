use core::pin::pin;
use itertools::{Either, Itertools};
use slop_alloc::mem::DeviceMemory;
use slop_futures::queue::Worker;
use slop_tensor::{Dimensions, Tensor};
use sp1_core_machine::global::GLOBAL_OFFSET_POS_COPY;
use std::collections::{BTreeMap, BTreeSet};
use std::future::ready;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::sync::Arc;
use tokio::join;
use tokio::sync::Mutex;
use tracing::{instrument, Instrument};

use futures::stream::FuturesUnordered;
use futures::StreamExt;
use rayon::iter::{IntoParallelIterator, ParallelIterator};
use slop_air::BaseAir;
use slop_alloc::{Backend, Buffer, HasBackend, Slice};
use slop_challenger::IopCtx;
use slop_jagged::JaggedProverData;
use slop_multilinear::Mle;
use sp1_gpu_cudart::sys::kernels::{
    count_and_add_kernel, fill_buffer, generate_col_index, generate_start_indices,
    sum_to_trace_kernel,
};
use sp1_gpu_cudart::{
    args, transpose_raw_into, DeviceBuffer, DeviceTensor, PinnedBuffer, TaskScope,
};
use sp1_gpu_tracegen::CudaTracegenAir;
use sp1_hypercube::prover::{ProverPermit, ProverSemaphore};

use sp1_core_executor::ELEMENT_THRESHOLD;
use sp1_hypercube::{air::MachineAir, Machine};
use sp1_hypercube::{Chip, ChipStatistics, MachineRecord};

use sp1_gpu_basefold::CudaStackedPcsProverData;
use sp1_gpu_utils::{Felt, JaggedMle, JaggedTraceMle, TraceDenseData, TraceOffset};

mod lookup_counts;

pub mod test_utils;

// ------------- The following logic is mostly copied from crates/tracegen/src/lib.rs -------------
// TODO: is this a reasonable upper bound on number of columns per trace? ~16k
pub const MAX_COLS_PER_TRACE: usize = 1 << 14;
pub const CORE_MAX_TRACE_SIZE: u32 = (ELEMENT_THRESHOLD + (ELEMENT_THRESHOLD >> 1)) as u32;

/// A single chip's host-generated trace (or compact packed GPU events) ready for H2D upload.
pub struct HostTraceChunk<A> {
    pub name: String,
    pub start_pointer: usize,
    pub height: usize,
    pub width: usize,
    /// Present only when the chip did not fit in the preallocated pinned buffer (8-byte aligned).
    pub overflow: Option<Vec<MaybeUninit<u64>>>,
    /// When `Some((air, packed_felts, nb_events))`, the slice holds `packed_felts` of compact
    /// GPU events instead of a full row-major trace; the GPU copies only `packed_felts` and
    /// expands directly into the column-major trace buffer.
    pub packed_device: Option<(Arc<A>, usize, usize)>,
}

/// The output of the host phase of the tracegen.
pub struct HostPhaseTracegen<A> {
    /// Which airs need to be generated on device.
    pub device_airs: Vec<Arc<A>>,
    /// The real traces (or packed GPU events) generated in the host phase.
    pub host_traces: futures::channel::mpsc::UnboundedReceiver<HostTraceChunk<A>>,
}

/// Information about the traces generated in the host phase.
pub struct HostPhaseShapeInfo<A> {
    /// The traces generated in the host phase.
    pub traces_by_name: BTreeMap<String, Trace<TaskScope>>,
    /// The set of chips we need to generate traces for.
    pub chip_set: BTreeSet<Chip<Felt, A>>,
}

/// Traces generated
pub enum Trace<B: Backend = TaskScope> {
    // Real trace
    Real(Mle<Felt, B>),
    // Number of columns
    Padding(usize),
}

impl Trace<TaskScope> {
    pub fn num_real_entries(&self) -> usize {
        match self {
            Trace::Real(mle) => mle.num_non_zero_entries(),
            Trace::Padding(_) => 0,
        }
    }
}

/// Where the preprocessed traces of a shard come from.
pub enum Preprocessed<'a, P> {
    /// They are generated from the program.
    Program(Arc<P>),
    /// They are copied from the traces of a setup.
    Setup(&'a JaggedTraceMle<Felt, TaskScope>),
}

pub struct CudaShardProverData<GC: IopCtx, Air: MachineAir<GC::F>> {
    /// The preprocessed traces.
    pub preprocessed_traces: Arc<JaggedTraceMle<Felt, TaskScope>>,
    /// The pcs data for the preprocessed traces.
    pub preprocessed_data: Arc<JaggedProverData<GC, CudaStackedPcsProverData<GC>>>,
    phantom: PhantomData<Air>,
}

impl<GC: IopCtx, Air: MachineAir<GC::F>> CudaShardProverData<GC, Air> {
    pub fn new(
        preprocessed_traces: JaggedTraceMle<Felt, TaskScope>,
        preprocessed_data: Arc<JaggedProverData<GC, CudaStackedPcsProverData<GC>>>,
    ) -> Self {
        Self {
            preprocessed_traces: Arc::new(preprocessed_traces),
            preprocessed_data,
            phantom: PhantomData,
        }
    }

    pub fn preprocessed_table_heights(&self) -> BTreeMap<String, usize> {
        self.preprocessed_traces
            .dense()
            .preprocessed_table_index
            .iter()
            .map(|(name, offset)| (name.clone(), offset.poly_size))
            .collect()
    }
}

fn fill_buf(dst: *mut u32, val: u32, len: usize, max_log_row_count: u32, backend: &TaskScope) {
    let args = args!(dst, val, max_log_row_count, len);
    const BLOCK_DIM: usize = 256;
    let grid_dim = len.div_ceil(BLOCK_DIM);

    unsafe {
        backend.launch_kernel(fill_buffer(), grid_dim, BLOCK_DIM, &args, 0).unwrap();
    }
}

fn count_and_add(dst: *mut u32, src: *const Felt, len: usize, backend: &TaskScope) {
    let args = args!(dst, src, len);
    const BLOCK_DIM: usize = 16;
    const NUM_BINS: usize = 256;
    let grid_dim: usize = 1024;

    let shared_mem = NUM_BINS * std::mem::size_of::<u32>() * BLOCK_DIM;

    unsafe {
        backend
            .launch_kernel(count_and_add_kernel(), grid_dim, BLOCK_DIM, &args, shared_mem)
            .unwrap();
    }
}

fn sum_to_trace(dst: *mut Felt, src: *const u32, backend: &TaskScope) {
    let args = args!(dst, src);
    const BLOCK_DIM: usize = 128;
    let grid_dim: usize = 32;

    unsafe {
        backend.launch_kernel(sum_to_trace_kernel(), grid_dim, BLOCK_DIM, &args, 0).unwrap();
    }
}

/// Sets up the jagged traces. TODO: can use fewer arguments by packing the mutable stuff into TraceDenseData.
///
/// Returns the final offset, the final number of columns, the amount of padding, and the table index.
/// dense_data, col_index, etc. are preallocated and filled in during this function
#[allow(clippy::too_many_arguments)]
#[instrument(skip_all, level = "debug")]
async fn generate_jagged_traces(
    dense_data: &mut Buffer<Felt, TaskScope>,
    col_index: &mut Buffer<u32, TaskScope>,
    start_indices: &mut Buffer<u32, TaskScope>,
    column_heights: &mut Vec<u32>,
    traces: BTreeMap<String, Trace>,
    initial_offset: usize,
    initial_cols: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
) -> (usize, usize, usize, usize, BTreeMap<String, TraceOffset>) {
    // Returns (final_offset, final_cols, padding_size_elements,
    // padding_col_count, table_index). `padding_col_count` is the number of
    // padding *columns* the "final padding" closure appended (always ≥ 1);
    // both callers (prep and main phases) propagate it into
    // `TraceDenseData.{prep,main}_padding_col_count` so downstream consumers
    // don't have to guess.
    let mut offset = initial_offset;
    let mut cols_so_far = initial_cols;
    let mut table_index = BTreeMap::new();
    let backend = dense_data.backend().clone();
    column_heights.truncate(initial_cols);

    // Maps chip name -> (dense range, col index range, start indices range)
    let mut trace_offsets = BTreeMap::new();

    // First, get the offsets for each trace.
    for (name, trace) in traces.iter() {
        match trace {
            Trace::Real(trace) => {
                let trace_buf = trace.guts().as_buffer();
                let trace_num_rows = trace.num_non_zero_entries();
                let trace_num_cols = trace.num_polynomials();
                let trace_size = trace_buf.len();

                let dense_range = offset..offset + trace_size;
                let col_index_range = offset >> 1..((offset + trace_size) >> 1);
                let start_indices_range = cols_so_far..cols_so_far + trace_num_cols;

                trace_offsets.insert(
                    name.clone(),
                    (dense_range.clone(), col_index_range, start_indices_range),
                );

                let current_column_heights = vec![(trace_num_rows >> 1) as u32; trace_num_cols];
                column_heights.extend_from_slice(&current_column_heights);

                table_index.insert(
                    name.clone(),
                    TraceOffset {
                        dense_offset: dense_range,
                        poly_size: trace_num_rows,
                        num_polys: trace_num_cols,
                    },
                );
                offset += trace_size;
                cols_so_far += trace_num_cols;
            }
            Trace::Padding(padding_cols) => {
                column_heights.extend_from_slice(&vec![0; *padding_cols]);
                table_index.insert(
                    name.clone(),
                    TraceOffset {
                        dense_offset: offset..offset,
                        poly_size: 0,
                        num_polys: *padding_cols,
                    },
                );
                trace_offsets.insert(
                    name.clone(),
                    (
                        usize::MAX..usize::MAX,
                        usize::MAX..usize::MAX,
                        cols_so_far..cols_so_far + *padding_cols,
                    ),
                );
                cols_so_far += *padding_cols;
            }
        }
    }
    offset = initial_offset;
    cols_so_far = initial_cols;

    for (name, trace) in traces.iter() {
        let (dense_range, col_index_range, start_indices_range) = trace_offsets.get(name).unwrap();
        match trace {
            Trace::Real(trace) => {
                let trace_buf = trace.guts().as_buffer();
                let trace_num_rows = trace.num_non_zero_entries();
                let trace_num_cols = trace.num_polynomials();
                let trace_size = trace_buf.len();
                assert_eq!(trace_num_rows * trace_num_cols, trace_buf.len());

                tracing::trace_span!("dense buffer copy", chip = %name).in_scope(|| {
                    let dst_slice: &mut Slice<_, _> = &mut dense_data[dense_range.clone()];
                    let src_slice: &Slice<_, _> = &trace_buf[..];
                    unsafe {
                        dst_slice.copy_from_slice(src_slice, &backend).unwrap();
                    }
                });

                tracing::trace_span!("col index gen", chip = %name).in_scope(|| unsafe {
                    let args = args!(
                        col_index.as_mut_ptr().add(col_index_range.start),
                        cols_so_far as u32,
                        trace_num_cols,
                        trace_num_rows
                    );
                    const BLOCK_SIZE: usize = 256;
                    let total = (trace_num_cols * trace_num_rows) >> 1;
                    let grid_dim = total.div_ceil(BLOCK_SIZE * 4).clamp(1, 2048);
                    backend
                        .launch_kernel(generate_col_index(), grid_dim, BLOCK_SIZE, &args, 0)
                        .unwrap();
                });

                tracing::trace_span!("start indices gen", chip = %name).in_scope(|| unsafe {
                    let args = args!(
                        start_indices.as_mut_ptr().add(start_indices_range.start),
                        offset,
                        trace_num_cols,
                        trace_num_rows
                    );
                    const BLOCK_SIZE: usize = 256;
                    let grid_dim = trace_num_cols.div_ceil(BLOCK_SIZE);
                    backend
                        .launch_kernel(generate_start_indices(), grid_dim, BLOCK_SIZE, &args, 0)
                        .unwrap();
                });

                offset += trace_size;
                cols_so_far += trace_num_cols;
            }
            Trace::Padding(padding_cols) => {
                // Don't touch the dense data. This trace isn't real.
                // We just need to add some dummy values to start_indices.

                tracing::trace_span!("padding start indices gen and copy", chip = %name, padding_cols = %padding_cols).in_scope(
                    || unsafe {
                        fill_buf(start_indices.as_mut_ptr().add(start_indices_range.start), (offset >> 1) as u32, *padding_cols, max_log_row_count, &backend);
                    },
                );

                cols_so_far += *padding_cols;
            }
        }
    }

    let result = tracing::trace_span!("final padding").in_scope(|| {
        // Now, pad the dense data with 0's to the next multiple of 2^log_stacking_height.
        let next_multiple = offset.next_multiple_of(1 << log_stacking_height);
        let num_added_vals = next_multiple - offset;
        let num_added_cols = num_added_vals.div_ceil(1 << max_log_row_count).max(1);
        let remainder = num_added_vals % (1 << max_log_row_count);
        if next_multiple == offset {
            tracing::warn!("Perfect multiple of 2^{}", log_stacking_height);
            // commit_multilinears always creates at least one padding column via .max(1).
            // Write two identical start indices for the phantom 0-height padding column
            // so that start_indices stays in sync with row_counts/column_counts.
            let end_idx = [(offset >> 1) as u32, (offset >> 1) as u32];
            unsafe {
                backend
                    .copy_nonoverlapping(
                        end_idx.as_ptr() as *const u8,
                        start_indices.as_mut_ptr().add(cols_so_far) as *mut u8,
                        std::mem::size_of::<u32>() * 2,
                        slop_alloc::mem::CopyDirection::HostToDevice,
                    )
                    .unwrap();
            }
            column_heights.push(0);
            cols_so_far += 1;
            return (next_multiple, cols_so_far, 0, 1, table_index);
        }
        let dst_dense_slice = &mut dense_data[offset..next_multiple];
        let dst_col_idx_slice = &mut col_index[offset >> 1..(next_multiple >> 1)];
        let dst_start_idx_slice = &mut start_indices[cols_so_far..cols_so_far + 1 + num_added_cols];

        unsafe {
            backend
                .write_bytes(
                    dst_dense_slice.as_mut_ptr() as *mut u8,
                    0u8,
                    (next_multiple - offset) * size_of::<Felt>(),
                )
                .unwrap();
        }

        fill_buf(
            dst_col_idx_slice.as_mut_ptr(),
            cols_so_far as u32,
            (next_multiple - offset) >> 1,
            max_log_row_count,
            &backend,
        );

        let mut start_idx_vec = vec![(offset >> 1) as u32];

        for i in 0..num_added_cols - 1 {
            start_idx_vec
                .push((offset >> 1) as u32 + ((i + 1) * (1 << (max_log_row_count - 1))) as u32);
        }

        start_idx_vec.push((next_multiple >> 1) as u32);

        let start_idx_buf = Buffer::from(start_idx_vec);
        let start_idx = DeviceBuffer::from_host(&start_idx_buf, &backend).unwrap().into_inner();

        unsafe {
            dst_start_idx_slice.copy_from_slice(&start_idx[..], &backend).unwrap();
        }

        column_heights
            .extend((0..num_added_cols - 1).map(|_| (1 << (max_log_row_count - 1)) as u32));
        column_heights.push((remainder >> 1) as u32);
        cols_so_far += num_added_cols;
        (next_multiple, cols_so_far, next_multiple - offset, num_added_cols, table_index)
    });

    result
}

#[instrument(skip_all, level = "debug")]
async fn host_preprocessed_tracegen<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    buffer_ptr: usize,
    buffer_capacity: usize,
    program: Arc<<A as MachineAir<Felt>>::Program>,
) -> (HostPhaseTracegen<A>, usize) {
    // Clone chips so we can move them into spawn_blocking.
    let chips: Vec<_> = machine.chips().iter().map(|chip| chip.air.clone()).collect();

    // Move ALL CPU-intensive work into spawn_blocking to avoid blocking the async runtime.
    let (device_airs, host_traces, total_size) = tokio::task::spawn_blocking(move || {
        // Split chips based on where we will generate their traces.
        let (device_airs, host_airs): (Vec<_>, Vec<_>) =
            chips.into_iter().partition(|air| air.supports_device_preprocessed_tracegen());

        let mut total_size = 0;
        let mut jobs = Vec::new();
        for air in host_airs.iter() {
            let height = air.preprocessed_num_rows(&program);
            let width = air.preprocessed_width();
            jobs.push((air.clone(), total_size, height, width));
            if let Some(height) = height {
                total_size += height * width;
            }
        }

        // Spawn a rayon task to generate the traces on the CPU.
        // `traces` is a futures Stream that will immediately begin buffering traces.
        let (host_traces_tx, host_traces) = futures::channel::mpsc::unbounded();
        rayon::spawn(move || {
            jobs.into_par_iter().for_each_with(
                host_traces_tx,
                |tx, (air, offset, height, width)| {
                    let base_ptr = buffer_ptr as *mut MaybeUninit<Felt>;
                    if let Some(height) = height {
                        let trace_len = height * width;
                        let chunk = if offset + trace_len <= buffer_capacity {
                            let slice: &mut [MaybeUninit<Felt>] = unsafe {
                                std::slice::from_raw_parts_mut(base_ptr.add(offset), trace_len)
                            };
                            air.generate_preprocessed_trace_into(&program, slice);
                            let start_pointer = unsafe { base_ptr.add(offset) as usize };
                            HostTraceChunk {
                                name: air.name().to_string(),
                                start_pointer,
                                height,
                                width,
                                overflow: None,
                                packed_device: None,
                            }
                        } else {
                            let overflow_u64s = trace_len.div_ceil(2);
                            let mut overflow =
                                Vec::<MaybeUninit<u64>>::with_capacity(overflow_u64s);
                            unsafe { overflow.set_len(overflow_u64s) };
                            let slice: &mut [MaybeUninit<Felt>] = unsafe {
                                std::slice::from_raw_parts_mut(
                                    overflow.as_mut_ptr() as *mut MaybeUninit<Felt>,
                                    trace_len,
                                )
                            };
                            air.generate_preprocessed_trace_into(&program, slice);
                            let start_pointer = overflow.as_ptr() as usize;
                            HostTraceChunk {
                                name: air.name().to_string(),
                                start_pointer,
                                height,
                                width,
                                overflow: Some(overflow),
                                packed_device: None,
                            }
                        };
                        // Since it's unbounded, it will only error if the receiver is disconnected.
                        // If the receiver dropped (task cancelled), exit gracefully instead of panicking.
                        let _ = tx.unbounded_send(chunk);
                    }
                },
            );
            // Make this explicit.
            // If we are the last users of the program, this will expensively drop it.
            drop(program);
        });
        (device_airs, host_traces, total_size)
    })
    .await
    .unwrap();

    (HostPhaseTracegen { device_airs, host_traces }, total_size)
}

#[instrument(skip_all, level = "debug")]
async fn device_preprocessed_tracegen<A: CudaTracegenAir<Felt>>(
    program: Arc<<A as MachineAir<Felt>>::Program>,
    host_phase_tracegen: HostPhaseTracegen<A>,
    backend: &TaskScope,
) -> BTreeMap<String, Trace<TaskScope>> {
    let HostPhaseTracegen { device_airs, host_traces } = host_phase_tracegen;

    // Stream that, when polled, copies the host traces to the device.
    let copied_host_traces = pin!(host_traces.then(|chunk| async move {
        let HostTraceChunk { name, start_pointer, height, width, overflow, packed_device: _ } =
            chunk;
        let trace_len = height * width;
        let mut storage: Buffer<Felt, TaskScope> =
            Buffer::with_capacity_in(trace_len, backend.clone());
        if let Some(overflow) = overflow {
            let slice =
                unsafe { std::slice::from_raw_parts(overflow.as_ptr() as *const Felt, trace_len) };
            storage.extend_from_host_slice(slice).unwrap();
        } else {
            unsafe {
                backend
                    .copy_from_pinned_host_async(
                        start_pointer as *const u8,
                        storage.as_mut_ptr() as *mut u8,
                        trace_len * std::mem::size_of::<Felt>(),
                    )
                    .unwrap();
                storage.set_len(trace_len);
            }
        }
        let dims: Dimensions = [height, width].try_into().unwrap();
        let tensor = Tensor { storage, dimensions: dims };
        let guts = DeviceTensor::from_raw(tensor).transpose().into_inner();
        (name, Mle::new(guts))
    }));

    // Stream that, when polled, copies events to the device and generates traces.
    let device_traces = device_airs
        .into_iter()
        .map(|air| {
            // We want to borrow the program and move the air.
            let program = program.as_ref();
            async move {
                let maybe_trace =
                    air.generate_preprocessed_trace_device(program, backend).await.unwrap();
                (air, maybe_trace)
            }
        })
        .collect::<FuturesUnordered<_>>()
        .filter_map(|(air, maybe_trace)| {
            ready(maybe_trace.map(|trace| (air.name().to_string(), trace.into())))
        });

    let named_traces = futures::stream_select!(copied_host_traces, device_traces)
        .map(|(name, trace)| (name, Trace::Real(trace)))
        .collect::<BTreeMap<_, _>>()
        .await;

    // If we're the last users of the program, expensively drop it in a separate task.
    // TODO: in general, figure out the best way to drop expensive-to-drop things.
    tokio::task::spawn_blocking(move || drop(program));

    named_traces
}

/// The cells that `traces` take in the dense data, with its padding.
fn padded_trace_size(traces: &BTreeMap<String, Trace>, log_stacking_height: u32) -> usize {
    traces
        .values()
        .map(|trace| match trace {
            Trace::Real(mle) => mle.guts().as_buffer().len(),
            Trace::Padding(_) => 0,
        })
        .sum::<usize>()
        .next_multiple_of(1 << log_stacking_height)
}

/// Grow the storage of a key to `required` cells, keeping the `prefix` that it holds.
fn reserve_trace<T: Copy>(buffer: &mut Buffer<T, TaskScope>, prefix: usize, required: usize) {
    if required > buffer.capacity() {
        let mut grown = Buffer::with_capacity_in(required, buffer.backend().clone());
        grown.extend_from_device_slice(&buffer[..prefix]).unwrap();
        *buffer = grown;
    }
}

async fn allocate_and_initialize_traces(
    preprocessed_traces: BTreeMap<String, Trace<TaskScope>>,
    capacity: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
) -> JaggedTraceMle<Felt, TaskScope> {
    let total_bytes = capacity * std::mem::size_of::<Felt>()
        + (capacity >> 1) * std::mem::size_of::<u32>()
        + MAX_COLS_PER_TRACE * std::mem::size_of::<u32>();

    let total_gb = total_bytes as f64 / (1 << 30) as f64;
    tracing::debug!("Allocating {:?} GB of traces", total_gb);
    let mut dense_data: Buffer<Felt, TaskScope> =
        Buffer::with_capacity_in(capacity, backend.clone());
    let mut col_index: Buffer<u32, TaskScope> =
        Buffer::with_capacity_in(capacity >> 1, backend.clone());

    let mut start_indices: Buffer<u32, TaskScope> =
        Buffer::with_capacity_in(MAX_COLS_PER_TRACE, backend.clone());

    let mut column_heights: Vec<u32> = Vec::with_capacity(MAX_COLS_PER_TRACE);

    unsafe {
        dense_data.assume_init();
        col_index.assume_init();
        start_indices.assume_init();
    }

    // Put them in right places. Todo: parallelize.
    let (
        preprocessed_offset,
        preprocessed_cols,
        preprocessed_padding,
        prep_padding_col_count,
        preprocessed_table_index,
    ) = generate_jagged_traces(
        &mut dense_data,
        &mut col_index,
        &mut start_indices,
        &mut column_heights,
        preprocessed_traces,
        0,
        0,
        log_stacking_height,
        max_log_row_count,
    )
    .await;

    let prep_padding_heights =
        column_heights[column_heights.len() - prep_padding_col_count..].to_vec();
    let trace_dense_data: TraceDenseData<Felt, TaskScope> = TraceDenseData {
        dense: dense_data,
        preprocessed_offset,
        preprocessed_cols,
        preprocessed_table_index,
        main_table_index: BTreeMap::new(),
        preprocessed_padding,
        main_padding: 0,
        prep_padding_col_count,
        // Main phase hasn't run yet; updated in `copy_main_jagged_traces`.
        main_padding_col_count: 0,
        prep_padding_heights,
        main_padding_heights: Vec::new(),
    };

    // Upload column_heights once at the end of tracegen — the rest of the
    // pipeline (zerocheck, fix-last-variable) consumes it on device.
    let column_heights_dev =
        DeviceBuffer::from_host_slice(&column_heights, backend).unwrap().into_inner();
    JaggedTraceMle(JaggedMle {
        dense_data: trace_dense_data,
        col_index,
        start_indices,
        column_heights: column_heights_dev,
    })
}

/// Copy the preprocessed traces of `source` into storage for `capacity` cells.
pub fn copy_program_prefix(
    source: &JaggedTraceMle<Felt, TaskScope>,
    capacity: usize,
    backend: &TaskScope,
) -> JaggedTraceMle<Felt, TaskScope> {
    fn copy<T: Copy>(
        source: &Slice<T, TaskScope>,
        capacity: usize,
        backend: &TaskScope,
    ) -> Buffer<T, TaskScope> {
        let mut target = Buffer::with_capacity_in(capacity, backend.clone());
        target.extend_from_device_slice(source).unwrap();
        target
    }
    let prefix = source.dense();
    let cells = prefix.preprocessed_offset;
    let cols = prefix.preprocessed_cols;
    JaggedTraceMle(JaggedMle {
        dense_data: TraceDenseData {
            dense: copy(&prefix.dense[..cells], capacity, backend),
            preprocessed_offset: cells,
            preprocessed_cols: cols,
            preprocessed_table_index: prefix.preprocessed_table_index.clone(),
            main_table_index: BTreeMap::new(),
            preprocessed_padding: prefix.preprocessed_padding,
            main_padding: 0,
            prep_padding_col_count: prefix.prep_padding_col_count,
            main_padding_col_count: 0,
            prep_padding_heights: prefix.prep_padding_heights.clone(),
            main_padding_heights: Vec::new(),
        },
        col_index: copy(&source.col_index[..cells >> 1], capacity >> 1, backend),
        start_indices: copy(&source.start_indices[..cols + 1], MAX_COLS_PER_TRACE, backend),
        column_heights: copy(&source.column_heights[..cols], MAX_COLS_PER_TRACE, backend),
    })
}

fn update_global_dependencies(
    dense_data: &mut Buffer<Felt, TaskScope>,
    main_table_index: &BTreeMap<String, TraceOffset>,
) {
    let global_trace_offset = main_table_index.get("Global").unwrap();
    let global_dependencies_offset = global_trace_offset.dense_offset.start
        + global_trace_offset.poly_size * GLOBAL_OFFSET_POS_COPY;
    let len = global_trace_offset.poly_size;
    let byte_trace_offset = main_table_index.get("Byte").unwrap().dense_offset.start;

    let backend = dense_data.backend().clone();
    let mut cnt_buf = Tensor::<u32, TaskScope>::zeros_in([320], backend.clone());

    count_and_add(
        cnt_buf.as_mut_ptr(),
        unsafe { dense_data.as_ptr().add(global_dependencies_offset) },
        len,
        &backend,
    );

    sum_to_trace(
        unsafe { dense_data.as_mut_ptr().add(byte_trace_offset) },
        cnt_buf.as_ptr(),
        &backend,
    );
}

enum ChipSpec {
    Real { height: usize, width: usize },
    Padding(usize),
}

fn reconstruct_preprocessed_column_heights(
    dense: &TraceDenseData<Felt, TaskScope>,
    max_log_row_count: u32,
) -> Vec<u32> {
    let mut column_heights = Vec::with_capacity(dense.preprocessed_cols);
    for offset in dense.preprocessed_table_index.values() {
        let h = (offset.poly_size >> 1) as u32;
        column_heights.resize(column_heights.len() + offset.num_polys, h);
    }
    let num_added_cols = dense.prep_padding_col_count;
    if num_added_cols > 0 {
        if dense.preprocessed_padding == 0 {
            column_heights.resize(column_heights.len() + num_added_cols, 0);
        } else {
            let max_rows = 1usize << max_log_row_count;
            let remainder = dense.preprocessed_padding % max_rows;
            column_heights.extend((0..num_added_cols - 1).map(|_| (max_rows >> 1) as u32));
            column_heights.push((remainder >> 1) as u32);
        }
    }
    debug_assert_eq!(column_heights.len(), dense.preprocessed_cols);
    column_heights
}

/// Initializes jagged main-trace metadata (`col_index`, `start_indices`, `column_heights`,
/// `main_table_index`, and tail zero-padding in `dense`) upfront from known chip dimensions so
/// host traces can transpose directly into `dense` without intermediate per-chip buffers or D2D
/// copies.
fn init_main_jagged_layout(
    jagged_traces: &mut JaggedTraceMle<Felt, TaskScope>,
    specs: &BTreeMap<String, ChipSpec>,
    log_stacking_height: u32,
    max_log_row_count: u32,
) {
    let mut column_heights_host =
        reconstruct_preprocessed_column_heights(jagged_traces.dense(), max_log_row_count);

    let JaggedMle { dense_data: trace_dense_data, col_index, start_indices, column_heights } =
        &mut **jagged_traces;

    let TraceDenseData {
        dense: dense_data,
        preprocessed_offset,
        preprocessed_cols,
        main_table_index,
        main_padding,
        main_padding_col_count,
        main_padding_heights,
        ..
    } = trace_dense_data;

    let main_cells: usize = specs
        .values()
        .map(|spec| match spec {
            ChipSpec::Real { height, width } => height * width,
            ChipSpec::Padding(_) => 0,
        })
        .sum();
    let required = *preprocessed_offset + main_cells.next_multiple_of(1 << log_stacking_height);
    reserve_trace(dense_data, *preprocessed_offset, required);
    reserve_trace(col_index, *preprocessed_offset >> 1, required >> 1);

    unsafe {
        dense_data.set_len(dense_data.capacity());
        col_index.set_len(col_index.capacity());
        start_indices.set_len(start_indices.capacity());
    }

    let backend = dense_data.backend().clone();
    let mut offset = *preprocessed_offset;
    let mut cols_so_far = *preprocessed_cols;
    let mut table_index = BTreeMap::new();

    for (name, spec) in specs {
        match *spec {
            ChipSpec::Real { height, width } => {
                let trace_size = height * width;
                let dense_range = offset..offset + trace_size;
                let col_index_start = offset >> 1;
                let start_indices_start = cols_so_far;

                column_heights_host.resize(column_heights_host.len() + width, (height >> 1) as u32);
                table_index.insert(
                    name.clone(),
                    TraceOffset { dense_offset: dense_range, poly_size: height, num_polys: width },
                );

                unsafe {
                    let args = args!(
                        col_index.as_mut_ptr().add(col_index_start),
                        cols_so_far as u32,
                        width,
                        height
                    );
                    const BLOCK_SIZE: usize = 256;
                    let total = trace_size >> 1;
                    let grid_dim = total.div_ceil(BLOCK_SIZE * 4).clamp(1, 2048);
                    backend
                        .launch_kernel(generate_col_index(), grid_dim, BLOCK_SIZE, &args, 0)
                        .unwrap();
                }

                unsafe {
                    let args = args!(
                        start_indices.as_mut_ptr().add(start_indices_start),
                        offset,
                        width,
                        height
                    );
                    const BLOCK_SIZE: usize = 256;
                    let grid_dim = width.div_ceil(BLOCK_SIZE);
                    backend
                        .launch_kernel(generate_start_indices(), grid_dim, BLOCK_SIZE, &args, 0)
                        .unwrap();
                }

                offset += trace_size;
                cols_so_far += width;
            }
            ChipSpec::Padding(padding_cols) => {
                column_heights_host.resize(column_heights_host.len() + padding_cols, 0);
                table_index.insert(
                    name.clone(),
                    TraceOffset {
                        dense_offset: offset..offset,
                        poly_size: 0,
                        num_polys: padding_cols,
                    },
                );
                unsafe {
                    fill_buf(
                        start_indices.as_mut_ptr().add(cols_so_far),
                        (offset >> 1) as u32,
                        padding_cols,
                        max_log_row_count,
                        &backend,
                    );
                }
                cols_so_far += padding_cols;
            }
        }
    }

    let next_multiple = offset.next_multiple_of(1 << log_stacking_height);
    let num_added_vals = next_multiple - offset;
    let num_added_cols = num_added_vals.div_ceil(1 << max_log_row_count).max(1);
    let remainder = num_added_vals % (1 << max_log_row_count);

    let (final_offset, final_cols, final_main_padding, final_main_padding_col_count) =
        if next_multiple == offset {
            let end_idx = [(offset >> 1) as u32, (offset >> 1) as u32];
            unsafe {
                backend
                    .copy_nonoverlapping(
                        end_idx.as_ptr() as *const u8,
                        start_indices.as_mut_ptr().add(cols_so_far) as *mut u8,
                        std::mem::size_of::<u32>() * 2,
                        slop_alloc::mem::CopyDirection::HostToDevice,
                    )
                    .unwrap();
            }
            column_heights_host.push(0);
            cols_so_far += 1;
            (next_multiple, cols_so_far, 0, 1)
        } else {
            let dst_dense_slice = &mut dense_data[offset..next_multiple];
            let dst_col_idx_slice = &mut col_index[offset >> 1..(next_multiple >> 1)];
            let dst_start_idx_slice =
                &mut start_indices[cols_so_far..cols_so_far + 1 + num_added_cols];

            unsafe {
                backend
                    .write_bytes(
                        dst_dense_slice.as_mut_ptr() as *mut u8,
                        0u8,
                        num_added_vals * size_of::<Felt>(),
                    )
                    .unwrap();
            }

            fill_buf(
                dst_col_idx_slice.as_mut_ptr(),
                cols_so_far as u32,
                num_added_vals >> 1,
                max_log_row_count,
                &backend,
            );

            let mut start_idx_vec = Vec::with_capacity(num_added_cols + 1);
            start_idx_vec.push((offset >> 1) as u32);
            for i in 0..num_added_cols - 1 {
                start_idx_vec
                    .push((offset >> 1) as u32 + ((i + 1) * (1 << (max_log_row_count - 1))) as u32);
            }
            start_idx_vec.push((next_multiple >> 1) as u32);

            unsafe {
                backend
                    .copy_nonoverlapping(
                        start_idx_vec.as_ptr() as *const u8,
                        dst_start_idx_slice.as_mut_ptr() as *mut u8,
                        start_idx_vec.len() * std::mem::size_of::<u32>(),
                        slop_alloc::mem::CopyDirection::HostToDevice,
                    )
                    .unwrap();
            }

            column_heights_host
                .extend((0..num_added_cols - 1).map(|_| (1 << (max_log_row_count - 1)) as u32));
            column_heights_host.push((remainder >> 1) as u32);
            cols_so_far += num_added_cols;
            (next_multiple, cols_so_far, num_added_vals, num_added_cols)
        };

    *column_heights =
        DeviceBuffer::from_host_slice(&column_heights_host, &backend).unwrap().into_inner();
    *main_table_index = table_index;
    *main_padding = final_main_padding;
    *main_padding_col_count = final_main_padding_col_count;
    *main_padding_heights =
        column_heights_host[column_heights_host.len() - final_main_padding_col_count..].to_vec();

    unsafe {
        dense_data.set_len(final_offset);
        col_index.set_len(final_offset >> 1);
        start_indices.set_len(final_cols + 1);
    }
}

async fn copy_main_jagged_traces(
    traces: BTreeMap<String, Trace<TaskScope>>,
    jagged_traces: &mut JaggedTraceMle<Felt, TaskScope>,
    log_stacking_height: u32,
    max_log_row_count: u32,
    global_dependencies_opt: bool,
) {
    // Reconstruct preprocessed column heights on host instead of issuing a synchronous D2H copy.
    let mut column_heights_host =
        reconstruct_preprocessed_column_heights(jagged_traces.dense(), max_log_row_count);

    // At this point, all traces are on device. Now we need to copy them into the Jagged MLE struct.
    let JaggedMle { dense_data: trace_dense_data, col_index, start_indices, column_heights } =
        &mut **jagged_traces;

    let TraceDenseData {
        dense: dense_data,
        preprocessed_offset,
        preprocessed_cols,
        main_table_index,
        main_padding,
        main_padding_col_count,
        main_padding_heights,
        ..
    } = trace_dense_data;

    let required = *preprocessed_offset + padded_trace_size(&traces, log_stacking_height);
    reserve_trace(dense_data, *preprocessed_offset, required);
    reserve_trace(col_index, *preprocessed_offset >> 1, required >> 1);

    unsafe {
        dense_data.set_len(dense_data.capacity());
        col_index.set_len(col_index.capacity());
        start_indices.set_len(start_indices.capacity());
    }

    let backend = dense_data.backend().clone();

    // Put them in right places. Todo: parallelize.
    let (
        final_offset,
        final_cols,
        final_main_padding,
        final_main_padding_col_count,
        new_main_table_index,
    ) = generate_jagged_traces(
        dense_data,
        col_index,
        start_indices,
        &mut column_heights_host,
        traces,
        *preprocessed_offset,
        *preprocessed_cols,
        log_stacking_height,
        max_log_row_count,
    )
    .await;

    *column_heights =
        DeviceBuffer::from_host_slice(&column_heights_host, &backend).unwrap().into_inner();
    *main_table_index = new_main_table_index;
    *main_padding = final_main_padding;
    *main_padding_col_count = final_main_padding_col_count;
    *main_padding_heights =
        column_heights_host[column_heights_host.len() - final_main_padding_col_count..].to_vec();

    if main_table_index.contains_key("Global") && global_dependencies_opt {
        update_global_dependencies(dense_data, main_table_index);
    }

    // Shrink the len of the dense data to match the actual size.
    unsafe {
        dense_data.set_len(final_offset);
        col_index.set_len(final_offset >> 1);
        start_indices.set_len(final_cols + 1);
    }
}

#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
async fn setup_tracegen_with_capacity<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    buffer_ptr: usize,
    buffer_capacity: usize,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    prover_permit: ProverSemaphore,
    backend: &TaskScope,
) -> (JaggedTraceMle<Felt, TaskScope>, ProverPermit) {
    // Generate traces on host.
    let (host_phase_tracegen, _) =
        host_preprocessed_tracegen(machine, buffer_ptr, buffer_capacity, Arc::clone(&program))
            .await;

    let permit = prover_permit.acquire().await.unwrap();
    // - Copying host traces to the device.
    // - Generating traces on the device.
    let preprocessed_traces =
        device_preprocessed_tracegen(program, host_phase_tracegen, backend).await;
    backend.synchronize().await.unwrap();

    let capacity = padded_trace_size(&preprocessed_traces, log_stacking_height);
    assert!(capacity <= max_trace_size, "trace exceeds the configured maximum");
    let jagged_traces = allocate_and_initialize_traces(
        preprocessed_traces,
        capacity,
        log_stacking_height,
        max_log_row_count,
        backend,
    )
    .await;

    (jagged_traces, permit)
}

/// Corresponds to `generate_preprocessed_traces`.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub async fn setup_tracegen<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    buffer_ptr: usize,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    prover_permit: ProverSemaphore,
    backend: &TaskScope,
) -> (JaggedTraceMle<Felt, TaskScope>, ProverPermit) {
    setup_tracegen_with_capacity(
        machine,
        program,
        buffer_ptr,
        max_trace_size,
        max_trace_size,
        log_stacking_height,
        max_log_row_count,
        prover_permit,
        backend,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub async fn setup_tracegen_permit<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    prover_permit: ProverSemaphore,
    backend: &TaskScope,
) -> (JaggedTraceMle<Felt, TaskScope>, ProverPermit) {
    let (jagged_traces, permit) = setup_tracegen_with_capacity(
        machine,
        program,
        buffer.as_ptr() as usize,
        buffer.capacity(),
        max_trace_size,
        log_stacking_height,
        max_log_row_count,
        prover_permit,
        backend,
    )
    .await;
    (jagged_traces, permit)
}

/// The sizes of a shard's traces, known before they are on the device.
pub struct TraceShape {
    /// The cells of the preprocessed traces, with their padding.
    pub preprocessed: usize,
    /// Whether the shard generates its preprocessed traces, or copies those of a setup.
    pub generates_preprocessed: bool,
    /// The cells of the main traces, with their padding.
    pub main: usize,
    /// The rows of the main traces, counted once for each interaction of their chip.
    pub interaction_rows: usize,
}

/// Returns a tuple of (host phase tracegen, shape info).
#[instrument(skip_all, level = "debug")]
async fn host_main_tracegen<A>(
    machine: &Machine<Felt, A>,
    buffer_ptr: usize,
    buffer_capacity: usize,
    start_idx: usize,
    record: Arc<<A as MachineAir<Felt>>::Record>,
) -> (HostPhaseTracegen<A>, HostPhaseShapeInfo<A>)
where
    A: CudaTracegenAir<Felt>,
{
    // Clone the chips and shape so we can move them into spawn_blocking.
    let chips: Vec<_> = machine.chips().to_vec();
    let shape = machine.shape().clone();
    let outer_span = tracing::Span::current();

    // Move ALL CPU-intensive work into spawn_blocking to avoid blocking the async runtime.
    // This includes: chip filtering, num_rows() calls, and trace generation.
    let (device_airs, host_traces, chip_set, shard_chips) =
        tokio::task::spawn_blocking(move || {
            // Set of chips we need to generate traces for.
            let chip_set: BTreeSet<_> = chips
                .iter()
                .filter(|chip| chip.included(&record))
                .cloned()
                .collect();

            // Split chips based on where we will generate their traces.
            let (device_airs, host_airs): (Vec<_>, Vec<_>) = chip_set
                .iter()
                .map(|chip| chip.air.clone())
                .partition(|c| c.supports_device_main_tracegen());

            let mut total_size = (start_idx + 1) & !1;
            let mut jobs = Vec::new();
            for air in host_airs.iter() {
                let packed = air.packed_device_events_len(&record);
                let slot_felts = match packed {
                    Some((packed_felts, _)) => packed_felts,
                    None => air.num_rows(&record).unwrap() * air.width(),
                };
                jobs.push((air.clone(), total_size, packed));
                total_size = (total_size + slot_felts + 1) & !1;
            }

            // Get the smallest cluster containing our tracegen chip set.
            let shard_chips = shape.smallest_cluster(&chip_set).unwrap().clone();

            // Spawn a rayon task to generate the traces (or pack compact GPU events) on the CPU.
            // `host_traces` is a futures Stream that will immediately begin buffering traces.
            let (host_traces_tx, host_traces) = futures::channel::mpsc::unbounded();
            rayon::spawn(move || {
                jobs.into_par_iter().for_each_with(host_traces_tx, |tx, (air, offset, packed)| {
                    tracing::trace_span!(parent: &outer_span, "chip host main tracegen", chip = %air.name()).in_scope(
                        || {
                            let base_ptr = buffer_ptr as *mut MaybeUninit<Felt>;
                            let height = air.num_rows(&record).unwrap();
                            let width = air.width();
                            let (slot_felts, packed_device) = match packed {
                                Some((packed_felts, nb_events)) => {
                                    (packed_felts, Some((air.clone(), packed_felts, nb_events)))
                                }
                                None => (height * width, None),
                            };
                            let chunk = if offset + slot_felts <= buffer_capacity {
                                let slice: &mut [MaybeUninit<Felt>] = unsafe {
                                    std::slice::from_raw_parts_mut(base_ptr.add(offset), slot_felts)
                                };
                                if packed_device.is_some() {
                                    air.pack_device_events_into(&record, slice);
                                } else {
                                    air.generate_trace_into(
                                        &record,
                                        &mut A::Record::default(),
                                        slice,
                                    );
                                }
                                let start_pointer = unsafe { base_ptr.add(offset) as usize };
                                HostTraceChunk {
                                    name: air.name().to_string(),
                                    start_pointer,
                                    height,
                                    width,
                                    overflow: None,
                                    packed_device,
                                }
                            } else {
                                let overflow_u64s = slot_felts.div_ceil(2);
                                let mut overflow =
                                    Vec::<MaybeUninit<u64>>::with_capacity(overflow_u64s);
                                unsafe { overflow.set_len(overflow_u64s) };
                                let slice: &mut [MaybeUninit<Felt>] = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        overflow.as_mut_ptr() as *mut MaybeUninit<Felt>,
                                        slot_felts,
                                    )
                                };
                                if packed_device.is_some() {
                                    air.pack_device_events_into(&record, slice);
                                } else {
                                    air.generate_trace_into(
                                        &record,
                                        &mut A::Record::default(),
                                        slice,
                                    );
                                }
                                let start_pointer = overflow.as_ptr() as usize;
                                HostTraceChunk {
                                    name: air.name().to_string(),
                                    start_pointer,
                                    height,
                                    width,
                                    overflow: Some(overflow),
                                    packed_device,
                                }
                            };
                            // If the receiver dropped (task cancelled), exit gracefully instead of panicking.
                            let _ = tx.unbounded_send(chunk);
                        },
                    );
                });
                // Make this explicit.
                // If we are the last users of the record, this will expensively drop it.
                drop(record);
            });

            (device_airs, host_traces, chip_set, shard_chips)
        })
        .await
        .unwrap();

    // For every AIR in the cluster, make a (virtual) padded trace.
    let initial_traces = shard_chips
        .iter()
        .filter(|chip| !chip_set.contains(chip))
        .map(|chip| {
            let num_polynomials = chip.width();
            (chip.name().to_string(), Trace::Padding(num_polynomials))
        })
        .collect::<BTreeMap<_, _>>();

    let host_phase_shape_info = HostPhaseShapeInfo { traces_by_name: initial_traces, chip_set };

    let host_phase_tracegen = HostPhaseTracegen { device_airs, host_traces };

    (host_phase_tracegen, host_phase_shape_info)
}

/// Puts traces on device. Returns (traces, public values).
#[instrument(skip_all, level = "debug")]
async fn device_main_tracegen<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    host_phase_tracegen: HostPhaseTracegen<A>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    initial_traces: BTreeMap<String, Trace>,
    backend: &TaskScope,
) -> (BTreeMap<String, Trace>, Vec<Felt>) {
    let HostPhaseTracegen { device_airs, host_traces } = host_phase_tracegen;

    let outer_span = tracing::Span::current();
    // Stream that, when polled, copies the host traces (or packed events) to the device.
    let copied_host_traces = pin!(host_traces.then(|chunk| {
        let HostTraceChunk { name, start_pointer, height, width, overflow, packed_device } = chunk;
        let inner_name = name.clone();
        let guts = if let Some((air, packed_felts, nb_events)) = packed_device {
            let mut events_dev: Buffer<Felt, TaskScope> =
                Buffer::with_capacity_in(packed_felts, backend.clone());
            if packed_felts > 0 {
                if let Some(overflow) = overflow {
                    let slice = unsafe {
                        std::slice::from_raw_parts(overflow.as_ptr() as *const Felt, packed_felts)
                    };
                    events_dev.extend_from_host_slice(slice).unwrap();
                } else {
                    unsafe {
                        backend
                            .copy_from_pinned_host_async(
                                start_pointer as *const u8,
                                events_dev.as_mut_ptr() as *mut u8,
                                packed_felts * std::mem::size_of::<Felt>(),
                            )
                            .unwrap();
                        events_dev.set_len(packed_felts);
                    }
                }
            }
            let mut trace =
                Tensor::<Felt, TaskScope>::with_sizes_in([width, height], backend.clone());
            unsafe {
                trace.assume_init();
                air.launch_packed_tracegen_device_into(
                    trace.as_mut_ptr() as usize,
                    height,
                    events_dev.as_ptr() as *const u8,
                    nb_events,
                    backend,
                );
            }
            trace
        } else {
            let trace_len = height * width;
            let mut storage: Buffer<Felt, TaskScope> =
                Buffer::with_capacity_in(trace_len, backend.clone());
            if let Some(overflow) = overflow {
                let slice = unsafe {
                    std::slice::from_raw_parts(overflow.as_ptr() as *const Felt, trace_len)
                };
                storage.extend_from_host_slice(slice).unwrap();
            } else {
                unsafe {
                    backend
                        .copy_from_pinned_host_async(
                            start_pointer as *const u8,
                            storage.as_mut_ptr() as *mut u8,
                            trace_len * std::mem::size_of::<Felt>(),
                        )
                        .unwrap();
                    storage.set_len(trace_len);
                }
            }
            let dims: Dimensions = [height, width].try_into().unwrap();
            let tensor = Tensor { storage, dimensions: dims };
            DeviceTensor::from_raw(tensor).transpose().into_inner()
        };
        async move { (inner_name, Mle::new(guts)) }.instrument(
            tracing::trace_span!(parent: &outer_span, "copy host trace to device", chip = %name),
        )
    }));

    // Stream that, when polled, copies events to the device and generates traces.
    let device_traces = device_airs
        .into_iter()
        .map(|air| {
            // We want to borrow the record and move the chip.
            let record = record.as_ref();
            let outer_span = outer_span.clone();
            async move {
                let trace = air
                    .generate_trace_device(record, &mut A::Record::default(), backend)
                    .instrument(tracing::trace_span!(parent: &outer_span, "device chip tracegen", chip = %air.name()))
                    .await
                    .unwrap();
                (air.name().to_string(), trace.into())
            }
        })
        .collect::<FuturesUnordered<_>>();

    let mut counts = A::byte_lookups_deferred(&record)
        .then(|| lookup_counts::LookupCounts::new(machine, &record, backend));
    let mut all_traces = initial_traces;

    // Combine the host and device trace streams and insert them into `all_traces`.
    futures::stream_select!(copied_host_traces, device_traces)
        .for_each(|(name, trace)| {
            if let Some(counts) = &mut counts {
                counts.count(&name, &trace);
            }
            all_traces.insert(name, Trace::Real(trace));
            ready(())
        })
        .instrument(tracing::debug_span!("wait for device traces"))
        .await;

    if let Some(counts) = counts {
        // All producer counts are queued on the same stream as the uploads.
        // Patch the receiving tables before jagged assembly and commitment.
        counts.finalize(&mut all_traces);
    }

    // All traces are now generated, so the public values are ready.
    // That is, this value will have the correct global cumulative sum.
    let public_values = record.public_values::<Felt>();

    // If we're the last users of the record, expensively drop it in a separate task.
    // TODO: in general, figure out the best way to drop expensive-to-drop things.
    tokio::task::spawn_blocking(move || drop(record));

    (all_traces, public_values)
}

/// Corresponds to `generate_main_traces`.
/// Mutates jagged_traces in place, and returns public values.
#[instrument(skip_all, level = "debug")]
#[allow(clippy::too_many_arguments)]
pub async fn main_tracegen<GC: IopCtx<F = Felt>, A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    jagged_traces: &Mutex<CudaShardProverData<GC, A>>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permit: ProverSemaphore,
    global_dependencies_opt: bool,
) -> (Vec<Felt>, BTreeSet<Chip<Felt, A>>, ProverPermit) {
    // Deferred counting includes Global's sends. Its native trace generator
    // remains enabled, but the legacy five-send histogram must not be added twice.
    let patch_global_lookups = global_dependencies_opt && !A::byte_lookups_deferred(&record);
    // Start generating traces on host.
    let (host_phase_tracegen, host_phase_shape_info) =
        host_main_tracegen(machine, buffer.as_ptr() as usize, buffer.capacity(), 0, record.clone())
            .await;

    let HostPhaseShapeInfo { traces_by_name: initial_traces, chip_set } = host_phase_shape_info;
    let permit =
        prover_permit.acquire().instrument(tracing::debug_span!("acquire permit")).await.unwrap();
    let mut jagged_traces = jagged_traces.lock().await;

    // Now that the permit is acquired, we can begin the following two tasks:
    // - Copying host traces to the device.
    // - Generating traces on the device.
    let (traces, public_values) =
        device_main_tracegen(machine, host_phase_tracegen, record, initial_traces, backend).await;
    backend.synchronize().await.unwrap();

    log_chip_stats(machine, &chip_set, &traces);

    copy_main_jagged_traces(
        traces,
        Arc::make_mut(&mut jagged_traces.preprocessed_traces),
        log_stacking_height,
        max_log_row_count,
        patch_global_lookups,
    )
    .await;

    (public_values, chip_set, permit)
}

#[allow(clippy::too_many_arguments)]
pub async fn main_tracegen_permit<GC: IopCtx<F = Felt>, A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    jagged_traces: &Mutex<CudaShardProverData<GC, A>>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permit: ProverSemaphore,
    global_dependencies_opt: bool,
) -> (Vec<Felt>, BTreeSet<Chip<Felt, A>>, ProverPermit) {
    let (public_values, chip_set, permit) = main_tracegen(
        machine,
        record,
        jagged_traces,
        buffer,
        log_stacking_height,
        max_log_row_count,
        backend,
        prover_permit,
        global_dependencies_opt,
    )
    .await;

    (public_values, chip_set, permit)
}

/// Does tracegen for both preprocessed and main.
///
/// TODO: output a `MainTraceData` (from shard_prover/types.rs)
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub async fn full_tracegen<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    program: Arc<<A as MachineAir<Felt>>::Program>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    buffer: &Worker<PinnedBuffer<Felt>>,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permits: ProverSemaphore,
    global_dependencies_opt: bool,
) -> (Vec<Felt>, JaggedTraceMle<Felt, TaskScope>, BTreeSet<Chip<Felt, A>>, ProverPermit) {
    full_tracegen_permit_inner(
        machine,
        Preprocessed::Program(program),
        record,
        buffer.as_ptr() as usize,
        buffer.capacity(),
        || (),
        max_trace_size,
        log_stacking_height,
        max_log_row_count,
        backend,
        prover_permits.exclusive(),
        |_| unreachable!("a handle that takes the whole device does not ask for a workspace"),
        global_dependencies_opt,
    )
    .await
}

/// Does tracegen for main, and for preprocessed unless a setup has those traces.
#[instrument(skip_all, level = "debug", name = "full_tracegen")]
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub async fn full_tracegen_permit<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    preprocessed: Preprocessed<'_, <A as MachineAir<Felt>>::Program>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    buffer: Worker<PinnedBuffer<Felt>>,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permits: ProverSemaphore,
    workspace: impl FnOnce(TraceShape) -> usize,
    global_dependencies_opt: bool,
) -> (Vec<Felt>, JaggedTraceMle<Felt, TaskScope>, BTreeSet<Chip<Felt, A>>, ProverPermit) {
    let buffer_ptr = buffer.as_ptr() as usize;
    let buffer_capacity = buffer.capacity();
    full_tracegen_permit_inner(
        machine,
        preprocessed,
        record,
        buffer_ptr,
        buffer_capacity,
        move || drop(buffer),
        max_trace_size,
        log_stacking_height,
        max_log_row_count,
        backend,
        prover_permits,
        workspace,
        global_dependencies_opt,
    )
    .await
}

#[instrument(skip_all, level = "debug")]
async fn device_main_tracegen_direct<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    host_phase_tracegen: HostPhaseTracegen<A>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    jagged_mle: &mut JaggedTraceMle<Felt, TaskScope>,
    backend: &TaskScope,
    on_buffer_done: impl FnOnce() + Send + 'static,
    patch_global_lookups: bool,
) -> Vec<Felt> {
    let HostPhaseTracegen { device_airs, mut host_traces } = host_phase_tracegen;
    let outer_span = tracing::Span::current();
    let counts = A::byte_lookups_deferred(&record)
        .then(|| lookup_counts::LookupCounts::new(machine, &record, backend));

    let dense_base_addr = jagged_mle.dense_data.dense.as_mut_ptr() as usize;
    let main_table_index = &jagged_mle.dense_data.main_table_index;

    let host_fut = async {
        while let Some(chunk) = host_traces.next().await {
            let HostTraceChunk { name, start_pointer, height, width, overflow, packed_device } =
                chunk;
            let offset = main_table_index.get(&name).unwrap();
            assert_eq!(offset.poly_size, height);
            assert_eq!(offset.num_polys, width);
            let dst_ptr = unsafe { (dense_base_addr as *mut Felt).add(offset.dense_offset.start) };
            if let Some((air, packed_felts, nb_events)) = packed_device {
                let mut events_dev: Buffer<Felt, TaskScope> =
                    Buffer::with_capacity_in(packed_felts, backend.clone());
                if packed_felts > 0 {
                    if let Some(overflow) = overflow {
                        let slice = unsafe {
                            std::slice::from_raw_parts(
                                overflow.as_ptr() as *const Felt,
                                packed_felts,
                            )
                        };
                        events_dev.extend_from_host_slice(slice).unwrap();
                    } else {
                        unsafe {
                            backend
                                .copy_from_pinned_host_async(
                                    start_pointer as *const u8,
                                    events_dev.as_mut_ptr() as *mut u8,
                                    packed_felts * std::mem::size_of::<Felt>(),
                                )
                                .unwrap();
                        }
                    }
                }
                unsafe {
                    air.launch_packed_tracegen_device_into(
                        dst_ptr as usize,
                        height,
                        events_dev.as_ptr() as *const u8,
                        nb_events,
                        backend,
                    );
                    if let Some(counts) = &counts {
                        counts.count_raw(&name, dst_ptr, height, width);
                    }
                }
            } else {
                let trace_len = height * width;
                let mut storage: Buffer<Felt, TaskScope> =
                    Buffer::with_capacity_in(trace_len, backend.clone());
                if let Some(overflow) = overflow {
                    let slice = unsafe {
                        std::slice::from_raw_parts(overflow.as_ptr() as *const Felt, trace_len)
                    };
                    storage.extend_from_host_slice(slice).unwrap();
                } else {
                    unsafe {
                        backend
                            .copy_from_pinned_host_async(
                                start_pointer as *const u8,
                                storage.as_mut_ptr() as *mut u8,
                                trace_len * std::mem::size_of::<Felt>(),
                            )
                            .unwrap();
                    }
                }
                unsafe {
                    transpose_raw_into(storage.as_ptr(), dst_ptr, height, width, backend);
                    if let Some(counts) = &counts {
                        counts.count_raw(&name, dst_ptr, height, width);
                    }
                }
            }
        }
        // Release the pinned host trace buffer asynchronously as soon as the H2D copies complete,
        // without blocking this shard from launching remaining work and Basefold commit.
        let rx = backend.on_stream_complete().unwrap();
        tokio::spawn(async move {
            let _ = rx.await;
            on_buffer_done();
        });
    };

    let dev_fut = async {
        let mut device_traces = device_airs
            .into_iter()
            .map(|air| {
                let record = record.as_ref();
                let outer_span = outer_span.clone();
                let name = air.name().to_string();
                let offset = main_table_index.get(&name).unwrap();
                let dst_ptr =
                    unsafe { (dense_base_addr as *mut Felt).add(offset.dense_offset.start) }
                        as usize;
                let height = offset.poly_size;
                let width = offset.num_polys;
                async move {
                    air.generate_trace_device_into(
                        record,
                        &mut A::Record::default(),
                        dst_ptr,
                        height,
                        backend,
                    )
                    .instrument(tracing::trace_span!(
                        parent: &outer_span,
                        "device chip tracegen",
                        chip = %air.name()
                    ))
                    .await
                    .unwrap();
                    (name, dst_ptr, height, width)
                }
            })
            .collect::<FuturesUnordered<_>>();

        while let Some((name, dst_ptr, height, width)) = device_traces.next().await {
            if let Some(counts) = &counts {
                unsafe {
                    counts.count_raw(&name, dst_ptr as *const Felt, height, width);
                }
            }
        }
    };

    join!(host_fut, dev_fut);

    if let Some(counts) = counts {
        let byte_off = main_table_index.get("Byte").expect("missing Byte");
        assert_eq!(byte_off.num_polys, 6);
        assert_eq!(byte_off.poly_size, 1 << 16);
        let range_off = main_table_index.get("Range").expect("missing Range");
        assert_eq!(range_off.num_polys, 1);
        assert_eq!(range_off.poly_size, 1 << 17);
        unsafe {
            let base = dense_base_addr as *mut Felt;
            counts.finalize_raw(
                base.add(byte_off.dense_offset.start),
                base.add(range_off.dense_offset.start),
            );
        }
    }

    if patch_global_lookups && jagged_mle.dense_data.main_table_index.contains_key("Global") {
        let dense_data = &mut jagged_mle.dense_data;
        update_global_dependencies(&mut dense_data.dense, &dense_data.main_table_index);
    }

    let public_values = record.public_values::<Felt>();
    tokio::task::spawn_blocking(move || drop(record));
    public_values
}

#[allow(clippy::type_complexity, clippy::too_many_arguments)]
async fn full_tracegen_permit_inner<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    preprocessed: Preprocessed<'_, <A as MachineAir<Felt>>::Program>,
    record: Arc<<A as MachineAir<Felt>>::Record>,
    buffer_ptr: usize,
    buffer_capacity: usize,
    on_buffer_done: impl FnOnce() + Send + 'static,
    max_trace_size: usize,
    log_stacking_height: u32,
    max_log_row_count: u32,
    backend: &TaskScope,
    prover_permits: ProverSemaphore,
    workspace: impl FnOnce(TraceShape) -> usize,
    global_dependencies_opt: bool,
) -> (Vec<Felt>, JaggedTraceMle<Felt, TaskScope>, BTreeSet<Chip<Felt, A>>, ProverPermit) {
    // Deferred counting includes Global's sends. Its native trace generator
    // remains enabled, but the legacy five-send histogram must not be added twice.
    let patch_global_lookups = global_dependencies_opt && !A::byte_lookups_deferred(&record);
    let preprocessed = match preprocessed {
        Preprocessed::Setup(prefix) => Either::Left(prefix),
        Preprocessed::Program(program) => {
            let host_phase_tracegen =
                host_preprocessed_tracegen(machine, buffer_ptr, buffer_capacity, program.clone())
                    .await;
            Either::Right((program, host_phase_tracegen))
        }
    };
    let start_idx = preprocessed.as_ref().right().map_or(0, |(_, (_, start_idx))| *start_idx);

    let (main_host_phase_tracegen, HostPhaseShapeInfo { traces_by_name: initial_traces, chip_set }) =
        host_main_tracegen(machine, buffer_ptr, buffer_capacity, start_idx, record.clone()).await;

    // Wait for a prover to be available.
    let permit = prover_permits
        .acquire_for_trace(|| {
            let stacking = 1 << log_stacking_height;
            let generates_preprocessed = preprocessed.is_right();
            let preprocessed = match &preprocessed {
                Either::Left(prefix) => prefix.dense().preprocessed_offset,
                Either::Right((program, _)) => machine
                    .chips()
                    .iter()
                    .map(|chip| {
                        chip.preprocessed_num_rows(program).unwrap_or(0) * chip.preprocessed_width()
                    })
                    .sum::<usize>()
                    .next_multiple_of(stacking),
            };
            let rows = |chip: &Chip<Felt, A>| chip.num_rows(record.as_ref()).unwrap_or(0);
            workspace(TraceShape {
                preprocessed,
                generates_preprocessed,
                main: chip_set
                    .iter()
                    .map(|chip| rows(chip) * chip.width())
                    .sum::<usize>()
                    .next_multiple_of(stacking),
                interaction_rows: chip_set
                    .iter()
                    .map(|chip| rows(chip) * (chip.sends().len() + chip.receives().len()))
                    .sum(),
            })
        })
        .instrument(tracing::debug_span!("acquire"))
        .await
        .unwrap();

    // Fast path when preprocessed traces come from a shared setup (all shards after setup):
    // allocate `jagged_mle` once upfront, transpose host traces directly into `dense` without
    // intermediate per-chip buffers or D2D copies, and release the pinned host buffer via an
    // async stream callback with zero `backend.synchronize()` stall.
    if let Either::Left(prefix) = preprocessed {
        let mut specs = BTreeMap::new();
        let mut main_cells = 0usize;
        for chip in machine.smallest_cluster(&chip_set).unwrap() {
            let name = chip.name().to_string();
            if chip_set.contains(chip) {
                let height = chip.num_rows(record.as_ref()).unwrap();
                let width = chip.width();
                main_cells += height * width;
                specs.insert(name, ChipSpec::Real { height, width });
            } else {
                specs.insert(name, ChipSpec::Padding(chip.width()));
            }
        }
        let capacity = prefix.dense().preprocessed_offset
            + main_cells.next_multiple_of(1 << log_stacking_height);
        assert!(capacity <= max_trace_size, "trace exceeds the configured maximum");

        let mut jagged_mle = copy_program_prefix(prefix, capacity, backend);
        init_main_jagged_layout(&mut jagged_mle, &specs, log_stacking_height, max_log_row_count);

        let public_values = device_main_tracegen_direct(
            machine,
            main_host_phase_tracegen,
            record,
            &mut jagged_mle,
            backend,
            on_buffer_done,
            patch_global_lookups,
        )
        .await;

        log_chip_stats_from_index(machine, &chip_set, &jagged_mle.dense().main_table_index);
        return (public_values, jagged_mle, chip_set, permit);
    }

    // Now that the permit is acquired, we can begin the following two tasks:
    // - Copying host traces to the device.
    // - Generating traces on the device.

    let (preprocessed, (main_traces, public_values)) = join!(
        async {
            match preprocessed {
                Either::Left(prefix) => Either::Left(prefix),
                Either::Right((program, (host_phase_tracegen, _))) => Either::Right(
                    device_preprocessed_tracegen(program, host_phase_tracegen, backend).await,
                ),
            }
        },
        device_main_tracegen(machine, main_host_phase_tracegen, record, initial_traces, backend)
    );
    // Ensure all async H2D copies from the pinned trace buffer have completed, then release it
    // before jagged trace assembly so the next shard can begin host tracegen immediately.
    backend.synchronize().await.unwrap();
    on_buffer_done();

    log_chip_stats(machine, &chip_set, &main_traces);

    let preprocessed_size = match &preprocessed {
        Either::Left(prefix) => prefix.dense().preprocessed_offset,
        Either::Right(preprocessed_traces) => {
            padded_trace_size(preprocessed_traces, log_stacking_height)
        }
    };
    let capacity = preprocessed_size + padded_trace_size(&main_traces, log_stacking_height);
    assert!(capacity <= max_trace_size, "trace exceeds the configured maximum");
    let mut jagged_mle = match preprocessed {
        Either::Left(prefix) => copy_program_prefix(prefix, capacity, backend),
        Either::Right(preprocessed_traces) => {
            allocate_and_initialize_traces(
                preprocessed_traces,
                capacity,
                log_stacking_height,
                max_log_row_count,
                backend,
            )
            .await
        }
    };

    copy_main_jagged_traces(
        main_traces,
        &mut jagged_mle,
        log_stacking_height,
        max_log_row_count,
        patch_global_lookups,
    )
    .await;

    (public_values, jagged_mle, chip_set, permit)
}

fn log_chip_stats<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    chip_set: &BTreeSet<Chip<Felt, A>>,
    traces: &BTreeMap<String, Trace<TaskScope>>,
) {
    let mut total_number_of_cells = 0;
    tracing::debug!("Proving shard");
    for (chip, trace) in machine.smallest_cluster(chip_set).unwrap().iter().zip_eq(traces.values())
    {
        let height = trace.num_real_entries();
        let stats = ChipStatistics::new(chip, height);
        tracing::debug!("{}", stats);
        total_number_of_cells += stats.total_number_of_cells();
    }

    tracing::debug!(
        "Total number of cells: {}, number of variables: {}",
        total_number_of_cells,
        total_number_of_cells.next_power_of_two().ilog2(),
    );
}

fn log_chip_stats_from_index<A: CudaTracegenAir<Felt>>(
    machine: &Machine<Felt, A>,
    chip_set: &BTreeSet<Chip<Felt, A>>,
    table_index: &BTreeMap<String, TraceOffset>,
) {
    let mut total_number_of_cells = 0;
    tracing::debug!("Proving shard");
    for chip in machine.smallest_cluster(chip_set).unwrap() {
        let height = table_index.get(chip.name()).map_or(0, |o| o.poly_size);
        let stats = ChipStatistics::new(chip, height);
        tracing::debug!("{}", stats);
        total_number_of_cells += stats.total_number_of_cells();
    }

    tracing::debug!(
        "Total number of cells: {}, number of variables: {}",
        total_number_of_cells,
        total_number_of_cells.next_power_of_two().ilog2(),
    );
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::sync::Arc;

    use slop_algebra::PrimeField32;
    use slop_futures::queue::WorkerQueue;
    use slop_multilinear::{Mle, Point};
    use slop_tensor::Tensor;

    use serial_test::serial;
    use slop_algebra::AbstractField;
    use slop_alloc::{Buffer, GLOBAL_CPU_BACKEND};
    use sp1_gpu_cudart::sys::kernels::jagged_eval_kernel_chunked_felt;
    use sp1_gpu_cudart::{
        run_in_place, DeviceBuffer, DevicePoint, DeviceTensor, PinnedBuffer, TaskScope,
    };
    use sp1_gpu_tracing::init_tracer;
    use sp1_gpu_utils::traces::{JaggedTraceMle, TraceDenseData};
    use sp1_gpu_utils::{Ext, Felt};
    use sp1_gpu_zerocheck::primitives::{evaluate_jagged_mle_chunked, evaluate_traces};
    use sp1_hypercube::prover::{DefaultTraceGenerator, ProverSemaphore, TraceGenerator};

    use crate::test_utils::tracegen_setup::{self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT};
    use crate::{
        count_and_add, fill_buf, full_tracegen, generate_jagged_traces, Trace, CORE_MAX_TRACE_SIZE,
    };
    use sp1_core_machine::io::SP1Stdin;

    use rand::SeedableRng;
    use rand::{rngs::StdRng, Rng};

    /// Takes a pre-generated proof and vk, and generates traces for the shrink program.
    /// Then, asserts that the jagged traces generated are the same as the traces in the old format.
    #[tokio::test]
    #[serial]
    async fn test_jagged_tracegen() {
        init_tracer();
        let (machine, record, program) =
            tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()).await;

        let mut rng = StdRng::seed_from_u64(4);
        run_in_place(|scope| async move {
            let z_row: Point<Ext, _> = Point::rand(&mut rng, CORE_MAX_LOG_ROW_COUNT);

            let semaphore = ProverSemaphore::new(1);

            // Generate traces using the host tracegen.
            let trace_generator =
                DefaultTraceGenerator::new_in(machine.clone(), GLOBAL_CPU_BACKEND);

            scope.synchronize().await.unwrap();
            let now = std::time::Instant::now();
            let old_traces = trace_generator
                .generate_traces(
                    program.clone(),
                    record.clone(),
                    CORE_MAX_LOG_ROW_COUNT as usize,
                    semaphore.clone(),
                )
                .await;
            scope.synchronize().await.unwrap();
            tracing::info!("host traces generated in {:?}", now.elapsed());

            let record = Arc::new(record);

            let mut num_cols = 0;
            let mut all_evals_host = vec![];

            // Evaluate all of the real traces at z_row. Concatenate evaluations into `all_evals_host`.
            for trace in old_traces.preprocessed_traces.values() {
                assert_eq!(trace.num_variables(), CORE_MAX_LOG_ROW_COUNT);

                let trace = trace.eval_at(&z_row);

                num_cols += trace.num_evaluations();
                let tensor = trace.into_evaluations();

                all_evals_host.extend_from_slice(tensor.as_buffer());
            }

            // Add zero evaluation for preprocessed padding to next multiple of 2^log stacking height.
            num_cols += 1;
            all_evals_host.extend_from_slice(&[Ext::zero()]);

            for trace in old_traces.main_trace_data.traces.values() {
                assert_eq!(trace.num_variables(), CORE_MAX_LOG_ROW_COUNT);

                let trace = trace.eval_at(&z_row);

                num_cols += trace.num_evaluations();
                let tensor = trace.into_evaluations();

                all_evals_host.extend_from_slice(tensor.as_buffer());
            }

            num_cols += 1;
            all_evals_host.extend_from_slice(&[Ext::zero()]);

            // Evaluate `all_evals_host` as an MLE at z_col.
            let all_evals_mle = Mle::from_buffer(all_evals_host.into());
            let num_col_variables = num_cols.next_power_of_two().ilog2();
            let z_col: Point<Ext, _> = Point::rand(&mut rng, num_col_variables);
            let old_tracegen_eval = all_evals_mle.eval_at(&z_col).evaluations().as_slice()[0];

            scope.synchronize().await.unwrap();
            drop(old_traces.main_trace_data.permit);
            let now = std::time::Instant::now();

            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = queue.pop().await.unwrap();

            // Do tracegen with the new setup.
            let (_public_values, jagged_trace_data, _chip_set_, _permit) = full_tracegen(
                &machine,
                program.clone(),
                record,
                &buffer,
                CORE_MAX_TRACE_SIZE as usize,
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT,
                &scope,
                semaphore.clone(),
                false,
            )
            .await;

            scope.synchronize().await.unwrap();
            tracing::info!(
                "new traces generated in ( inaccurate, needs warmup ) {:?}",
                now.elapsed()
            );

            let num_dense_cols = jagged_trace_data.start_indices.len() - 1;
            tracing::info!("num dense cols: {}", num_dense_cols);

            let z_row_device = DevicePoint::from_host(&z_row, &scope).unwrap().into_inner();
            let z_col_device = DevicePoint::from_host(&z_col, &scope).unwrap().into_inner();

            let total_len = jagged_trace_data.dense_data.dense.len() / 2;
            tracing::info!("total len: {}", total_len);
            let zerocheck_eval = evaluate_jagged_mle_chunked(
                jagged_trace_data,
                z_row_device,
                z_col_device,
                num_dense_cols,
                total_len,
                jagged_eval_kernel_chunked_felt,
            );

            let zerocheck_eval_host = DeviceTensor::from_raw(zerocheck_eval).to_host().unwrap();
            assert_eq!(old_tracegen_eval, zerocheck_eval_host.as_slice()[0]);
        })
        .await;
    }

    #[tokio::test]
    async fn test_fill_buf() {
        let mut rng = StdRng::seed_from_u64(5);
        let val = rng.gen::<u32>();

        let randoms = vec![val; 1024];

        run_in_place(|scope| async move {
            let copied_buf =
                DeviceBuffer::from_host(&Buffer::from(randoms), &scope).unwrap().into_inner();

            let mut generated_buf: Buffer<u32, _> = Buffer::with_capacity_in(1024, scope.clone());
            fill_buf(generated_buf.as_mut_ptr(), val, 1024, 11, &scope);

            unsafe {
                generated_buf.set_len(1024);
            }

            let host_copied_buf = DeviceBuffer::from_raw(copied_buf).to_host().unwrap();
            let host_generated_buf = DeviceBuffer::from_raw(generated_buf).to_host().unwrap();

            assert_eq!(host_copied_buf.as_slice(), host_generated_buf.as_slice());
        })
        .await;
    }

    /// Tests the "Perfect multiple of 2^{}" edge case in generate_jagged_traces.
    /// Constructs traces whose total size is exactly 2^log_stacking_height, builds a
    /// JaggedTraceMle, evaluates it via the GPU pipeline, and compares against a CPU reference.
    #[tokio::test]
    #[serial]
    async fn test_generate_jagged_traces_perfect_multiple() {
        init_tracer();
        run_in_place(|scope| async move {
            let log_stacking_height = 3u32;
            let max_log_row_count = 4u32;
            let num_rows = 8usize; // 2^3
            let num_cols = 1usize;
            let trace_size = num_rows * num_cols; // 8 = 2^3, perfect multiple
            assert_eq!(trace_size, 1 << log_stacking_height);

            let mut rng = StdRng::seed_from_u64(42);

            // Build a trace Mle on device.
            let host_data: Vec<Felt> =
                (0..trace_size).map(|i| Felt::from_canonical_u32(i as u32 + 1)).collect();
            let host_buf = Buffer::from(host_data.clone());
            let device_buf = DeviceBuffer::from_host(&host_buf, &scope).unwrap().into_inner();
            let dims: slop_tensor::Dimensions = [num_cols, num_rows].try_into().unwrap();
            let tensor = Tensor { storage: device_buf, dimensions: dims };
            let mle: Mle<Felt, TaskScope> = Mle::new(tensor);

            let mut traces = BTreeMap::new();
            traces.insert("TestChip".to_string(), Trace::Real(mle));

            // Allocate device buffers.
            let mut dense_data: Buffer<Felt, TaskScope> =
                Buffer::with_capacity_in(trace_size * 2, scope.clone());
            let mut col_index: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(trace_size, scope.clone());
            let mut start_indices: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(16, scope.clone());
            let mut column_heights: Vec<u32> = Vec::new();

            unsafe {
                dense_data.assume_init();
                col_index.assume_init();
                start_indices.assume_init();
            }

            let (final_offset, final_cols, padding, prep_padding_col_count, table_index) =
                generate_jagged_traces(
                    &mut dense_data,
                    &mut col_index,
                    &mut start_indices,
                    &mut column_heights,
                    traces,
                    0,
                    0,
                    log_stacking_height,
                    max_log_row_count,
                )
                .await;

            assert_eq!(padding, 0, "Expected zero padding for perfect multiple");

            // Set buffer lengths to match actual data.
            unsafe {
                dense_data.set_len(final_offset);
                col_index.set_len(final_offset >> 1);
                start_indices.set_len(final_cols + 1);
            }

            // Build a JaggedTraceMle for evaluation.
            let trace_dense_data = TraceDenseData {
                dense: dense_data,
                preprocessed_offset: final_offset,
                preprocessed_cols: final_cols,
                preprocessed_table_index: table_index,
                main_table_index: BTreeMap::new(),
                preprocessed_padding: padding,
                main_padding: 0,
                prep_padding_col_count,
                main_padding_col_count: 0,
                prep_padding_heights: column_heights
                    [column_heights.len() - prep_padding_col_count..]
                    .to_vec(),
                main_padding_heights: Vec::new(),
            };
            let column_heights_dev =
                DeviceBuffer::from_host_slice(&column_heights, &scope).unwrap().into_inner();
            let jagged_trace_mle =
                JaggedTraceMle::new(trace_dense_data, col_index, start_indices, column_heights_dev);

            // Evaluate the jagged MLE at a random point using the GPU pipeline.
            let z_row: Point<Ext, _> = Point::rand(&mut rng, max_log_row_count);
            let gpu_evals = evaluate_traces(&jagged_trace_mle, &z_row);

            // Compute reference evaluations on CPU using standard Mle::eval_at.
            let max_rows = 1usize << max_log_row_count;
            for (col, &eval) in gpu_evals.iter().enumerate().take(num_cols) {
                let col_start = col * num_rows;
                let col_end = col_start + num_rows;
                let col_data = &host_data[col_start..col_end];

                // Pad column to 2^max_log_row_count rows (zeros beyond num_rows).
                let mut padded: Vec<Felt> = col_data.to_vec();
                padded.resize(max_rows, Felt::zero());
                let cpu_mle = Mle::<Felt, _>::from_buffer(Buffer::from(padded));
                let expected = cpu_mle.eval_at(&z_row).evaluations().as_slice()[0];

                assert_eq!(
                    eval, expected,
                    "Column {col} evaluation mismatch: GPU={:?}, CPU={:?}",
                    eval, expected
                );
            }
        })
        .await;
    }

    /// Same evaluation test but with a NON-perfect-multiple trace size (goes through the normal
    /// padding path). This should pass, confirming the bug is specific to the perfect-multiple path.
    #[tokio::test]
    #[serial]
    async fn test_generate_jagged_traces_not_perfect_multiple() {
        init_tracer();
        run_in_place(|scope| async move {
            let log_stacking_height = 3u32;
            let max_log_row_count = 4u32;
            let num_rows = 4usize;
            let num_cols = 1usize;
            let trace_size = num_rows * num_cols; // 4, NOT a multiple of 2^3=8
            assert_ne!(trace_size % (1 << log_stacking_height), 0);

            let mut rng = StdRng::seed_from_u64(42);

            let host_data: Vec<Felt> =
                (0..trace_size).map(|i| Felt::from_canonical_u32(i as u32 + 1)).collect();
            let host_buf = Buffer::from(host_data.clone());
            let device_buf = DeviceBuffer::from_host(&host_buf, &scope).unwrap().into_inner();
            let dims: slop_tensor::Dimensions = [num_cols, num_rows].try_into().unwrap();
            let tensor = Tensor { storage: device_buf, dimensions: dims };
            let mle: Mle<Felt, TaskScope> = Mle::new(tensor);

            let mut traces = BTreeMap::new();
            traces.insert("TestChip".to_string(), Trace::Real(mle));

            let mut dense_data: Buffer<Felt, TaskScope> =
                Buffer::with_capacity_in(trace_size * 4, scope.clone());
            let mut col_index: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(trace_size * 2, scope.clone());
            let mut start_indices: Buffer<u32, TaskScope> =
                Buffer::with_capacity_in(16, scope.clone());
            let mut column_heights: Vec<u32> = Vec::new();

            unsafe {
                dense_data.assume_init();
                col_index.assume_init();
                start_indices.assume_init();
            }

            let (final_offset, final_cols, padding, prep_padding_col_count, table_index) =
                generate_jagged_traces(
                    &mut dense_data,
                    &mut col_index,
                    &mut start_indices,
                    &mut column_heights,
                    traces,
                    0,
                    0,
                    log_stacking_height,
                    max_log_row_count,
                )
                .await;

            assert!(padding > 0, "Expected non-zero padding for non-perfect-multiple");

            unsafe {
                dense_data.set_len(final_offset);
                col_index.set_len(final_offset >> 1);
                start_indices.set_len(final_cols + 1);
            }

            let trace_dense_data = TraceDenseData {
                dense: dense_data,
                preprocessed_offset: final_offset,
                preprocessed_cols: final_cols,
                preprocessed_table_index: table_index,
                main_table_index: BTreeMap::new(),
                preprocessed_padding: padding,
                main_padding: 0,
                prep_padding_col_count,
                main_padding_col_count: 0,
                prep_padding_heights: column_heights
                    [column_heights.len() - prep_padding_col_count..]
                    .to_vec(),
                main_padding_heights: Vec::new(),
            };
            let column_heights_dev =
                DeviceBuffer::from_host_slice(&column_heights, &scope).unwrap().into_inner();
            let jagged_trace_mle =
                JaggedTraceMle::new(trace_dense_data, col_index, start_indices, column_heights_dev);

            let z_row: Point<Ext, _> = Point::rand(&mut rng, max_log_row_count);
            let gpu_evals = evaluate_traces(&jagged_trace_mle, &z_row);

            // Only check the real columns (skip padding columns).
            let max_rows = 1usize << max_log_row_count;
            for (col, &eval) in gpu_evals.iter().enumerate().take(num_cols) {
                let col_start = col * num_rows;
                let col_end = col_start + num_rows;
                let col_data = &host_data[col_start..col_end];

                // Pad column to 2^max_log_row_count rows (zeros beyond num_rows).
                let mut padded: Vec<Felt> = col_data.to_vec();
                padded.resize(max_rows, Felt::zero());
                let cpu_mle = Mle::<Felt, _>::from_buffer(Buffer::from(padded));
                let expected = cpu_mle.eval_at(&z_row).evaluations().as_slice()[0];

                assert_eq!(
                    eval, expected,
                    "Column {col} evaluation mismatch: GPU={:?}, CPU={:?}",
                    eval, expected
                );
            }
        })
        .await;
    }

    #[tokio::test]
    async fn test_count_and_add() {
        init_tracer();

        let mut rng = StdRng::seed_from_u64(5);
        let len = 1 << 20;
        let mut randoms = Vec::with_capacity(len * 6);
        for _ in 0..4 * len {
            randoms.push(Felt::from_canonical_u8(rng.gen::<u8>()));
        }
        for _ in 0..len {
            randoms.push(Felt::from_canonical_u8(rng.gen::<u8>() % 64));
        }
        for _ in 0..len {
            randoms.push(Felt::from_canonical_u8(rng.gen::<u8>() % 2));
        }
        let mut cnt = vec![0u32; 320];
        for i in 0..len {
            if randoms[5 * len + i].as_canonical_u32() == 1 {
                cnt[randoms[i].as_canonical_u32() as usize] += 1;
                cnt[randoms[len + i].as_canonical_u32() as usize] += 1;
                cnt[randoms[2 * len + i].as_canonical_u32() as usize] += 1;
                cnt[randoms[3 * len + i].as_canonical_u32() as usize] += 1;
                cnt[randoms[4 * len + i].as_canonical_u32() as usize + 256] += 1;
            }
        }

        run_in_place(|scope| async move {
            let random_buf =
                DeviceBuffer::from_host(&Buffer::from(randoms), &scope).unwrap().into_inner();
            scope.synchronize().await.unwrap();

            let t = std::time::Instant::now();
            let mut cnt_buf = Tensor::<u32, TaskScope>::zeros_in([320], scope.clone());
            count_and_add(cnt_buf.as_mut_ptr(), random_buf.as_ptr(), len, &scope);
            let final_cnt_host =
                DeviceTensor::from_raw(cnt_buf).to_host().unwrap().into_buffer().to_vec();

            tracing::info!("elapsed time for [1 << 20] x [6] elements: {:?}", t.elapsed());

            assert_eq!(cnt, final_cnt_host);
        })
        .await;
    }
}
