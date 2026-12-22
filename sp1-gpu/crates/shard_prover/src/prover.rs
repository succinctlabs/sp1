use crate::{MainTraceData, ShardData};
use slop_algebra::AbstractField;
use slop_alloc::{Buffer, HasBackend};
use slop_challenger::{CanObserve, FieldChallenger, FromChallenger, IopCtx};
use slop_commit::Rounds;
use slop_futures::queue::{Worker, WorkerQueue};
use slop_jagged::{
    unzip_and_prefix_sums, JaggedLittlePolynomialProverParams, JaggedPcsProof, JaggedProverData,
    JaggedProverError, PrefixSumsMaxLogRowCount,
};
use slop_multilinear::{MleEval, MultilinearPcsVerifier, Point};
use sp1_gpu_air::ir::{ChunkBudget, DagBuilder};
use sp1_gpu_basefold::{
    CudaB31Kernels, CudaStackedPcsProverData, DeviceGrindingChallenger, FriCudaProver,
};
use sp1_gpu_challenger::FromHostChallengerSync;
use sp1_gpu_cudart::PinnedBuffer;
use sp1_gpu_cudart::{
    cuda_memory_info, cuda_pool_available_memory, DeviceMle, DevicePoint, TaskScope,
};
use sp1_gpu_jagged_assist::prove_jagged_evaluation_sync;
use sp1_gpu_jagged_sumcheck::{generate_jagged_sumcheck_poly, jagged_sumcheck};
use sp1_gpu_jagged_tracegen::{
    copy_program_prefix, full_tracegen_permit, main_tracegen_permit, CudaShardProverData,
    Preprocessed,
};
use sp1_gpu_logup_gkr::{prove_logup_gkr, CudaLogUpGkrOptions, Interactions};
use sp1_gpu_merkle_tree::{CudaTcsProver, SingleLayerMerkleTreeProverError};
use sp1_gpu_tracegen::CudaTracegenAir;
use sp1_gpu_utils::{Ext, Felt, JaggedTraceMle};
use sp1_gpu_zerocheck::prover::{upload_machine_bytecode, zerocheck, MachineBytecode};
use sp1_hypercube::prover::ZerocheckAir;
use sp1_hypercube::{
    air::{MachineAir, MachineProgram},
    prover::{AirProver, PreprocessedData, ProverPermit, ProverSemaphore, ProvingKey},
    septic_digest::SepticDigest,
    Machine, MachineVerifyingKey, ShardProof, UntrustedConfig,
};
use sp1_hypercube::{SP1PcsProof, ShardContextImpl};
use std::collections::BTreeMap;
use std::iter::once;
use std::vec;
use std::{
    marker::PhantomData,
    sync::{Arc, LazyLock},
};
use thiserror::Error;
use tokio::sync::Mutex;
use tracing::Instrument;

pub trait CudaShardProverComponents<GC: IopCtx>: Send + Sync + 'static {
    type P: CudaTcsProver<GC>;
    type Air: CudaTracegenAir<GC::F>
        + ZerocheckAir<Felt, Ext>
        + for<'a> slop_air::Air<DagBuilder<'a>>;
    type C: MultilinearPcsVerifier<GC> + Send + Sync;
    /// The device challenger type used for GPU-based challenger operations.
    type DeviceChallenger: sp1_gpu_jagged_assist::AsMutRawChallenger
        + FromChallenger<GC::Challenger, TaskScope>
        + FromHostChallengerSync<GC::Challenger>
        + Clone
        + Send
        + Sync;
}

pub struct CudaShardProver<GC: IopCtx, PC: CudaShardProverComponents<GC>> {
    inner: Arc<CudaShardProverInner<GC, PC>>,
}

impl<GC: IopCtx, PC: CudaShardProverComponents<GC>> Clone for CudaShardProver<GC, PC> {
    fn clone(&self) -> Self {
        Self { inner: self.inner.clone() }
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>> CudaShardProver<GC, PC> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        trace_buffers: Arc<WorkerQueue<PinnedBuffer<GC::F>>>,
        max_log_row_count: u32,
        basefold_prover: FriCudaProver<GC, PC::P, GC::F>,
        machine: Machine<GC::F, PC::Air>,
        max_trace_size: usize,
        backend: TaskScope,
        all_interactions: BTreeMap<String, Arc<Interactions<GC::F, TaskScope>>>,
        recompute_first_layer: bool,
        drop_ldes: bool,
    ) -> Self {
        let max_ntt_log_size =
            basefold_prover.log_height + basefold_prover.config.log_blowup() as u32;
        CudaB31Kernels::initialize_twiddles(max_ntt_log_size, &backend).unwrap();

        // Compile + upload the whole machine's zerocheck bytecode once.
        // It's machine-stable, so every shard reuses this single upload.
        let machine_bytecode = {
            let machine = machine.clone();
            let backend = backend.clone();
            let mut upload = UploadThread(Some(std::thread::spawn(move || {
                Arc::new(upload_machine_bytecode(
                    &machine.chips().iter().cloned().collect(),
                    &machine.shape().chip_clusters,
                    ChunkBudget::recommended(),
                    &backend,
                ))
            })));
            LazyLock::new(Box::new(move || upload.0.take().unwrap().join().unwrap()) as Box<_>)
        };
        let max_program_setups = if drop_ldes {
            let total_vram = sp1_gpu_cudart::cuda_memory_info().map_or(0, |(_, total)| total);
            if total_vram >= 28usize << 30 {
                16
            } else {
                3
            }
        } else {
            0
        };
        Self {
            inner: Arc::new(CudaShardProverInner {
                trace_buffers,
                max_log_row_count,
                basefold_prover,
                machine,
                max_trace_size,
                backend,
                all_interactions,
                machine_bytecode,
                last_setup: Default::default(),
                program_setups: Default::default(),
                seen_programs: Default::default(),
                setup_cache_copy_lock: Mutex::new(()),
                max_program_setups,
                recompute_first_layer,
                drop_ldes,
                _marker: PhantomData,
            }),
        }
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>> CudaShardProver<GC, PC> {
    /// Prove trusted evaluations for a shard.
    #[allow(clippy::type_complexity)]
    pub fn prove_trusted_evaluations(
        &self,
        eval_point: Point<Ext>,
        evaluation_claims: Rounds<MleEval<Ext, TaskScope>>,
        all_mles: &JaggedTraceMle<Felt, TaskScope>,
        prover_data: Rounds<&JaggedProverData<GC, CudaStackedPcsProverData<GC>>>,
        challenger: &mut GC::Challenger,
    ) -> Result<
        JaggedPcsProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        JaggedProverError<CudaShardProverError>,
    >
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
        GC::Challenger: slop_challenger::FieldChallenger<
            <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
        >,
        SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        TaskScope:
            sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
    {
        self.inner.prove_trusted_evaluations(
            eval_point,
            evaluation_claims,
            all_mles,
            prover_data,
            challenger,
        )
    }
}

type BytecodeUpload = Box<dyn FnOnce() -> Arc<MachineBytecode> + Send>;

type ProgramSetup<GC> = (
    MachineVerifyingKey<GC>,
    Arc<JaggedTraceMle<Felt, TaskScope>>,
    Arc<JaggedProverData<GC, CudaStackedPcsProverData<GC>>>,
);

/// Cached preprocessed setup keyed by the stable `Arc<Program>` allocation address.
/// Retaining a `Weak` keeps the allocation address unique while letting the program's
/// heap payload drop immediately once `SP1NormalizeCache` evicts it.
pub(crate) struct CachedProgramSetup<GC: IopCtx, PC: CudaShardProverComponents<GC>> {
    pub program_ptr: usize,
    pub _program: std::sync::Weak<<PC::Air as MachineAir<GC::F>>::Program>,
    pub setup: ProgramSetup<GC>,
}

/// The thread uses the task's scope, so a prover that is dropped before its first shard joins it.
struct UploadThread(Option<std::thread::JoinHandle<Arc<MachineBytecode>>>);

impl Drop for UploadThread {
    fn drop(&mut self) {
        if let Some(thread) = self.0.take() {
            let _ = thread.join();
        }
    }
}

/// A prover for the hypercube STARK, given a configuration.
pub(crate) struct CudaShardProverInner<GC: IopCtx, PC: CudaShardProverComponents<GC>> {
    #[allow(clippy::type_complexity)]
    pub trace_buffers: Arc<WorkerQueue<PinnedBuffer<GC::F>>>,
    pub max_log_row_count: u32,
    pub basefold_prover: FriCudaProver<GC, PC::P, GC::F>,
    pub machine: Machine<GC::F, PC::Air>,
    pub max_trace_size: usize,
    pub backend: TaskScope,
    pub all_interactions: BTreeMap<String, Arc<Interactions<GC::F, TaskScope>>>,
    /// The whole machine's DAG-native bytecode, compiled and uploaded to
    /// the GPU once at prover construction. The bytecode is machine-stable
    /// (cluster-independent — see `compile_chips`), so every shard reuses
    /// this single upload instead of re-compiling + re-uploading per shard.
    pub machine_bytecode: LazyLock<Arc<MachineBytecode>, BytecodeUpload>,
    /// The preprocessed traces and their commitment from the last setup inside a proof.
    pub last_setup: std::sync::Mutex<Option<ProgramSetup<GC>>>,
    /// Bounded LRU cache of preprocessed setups keyed by `Arc<Program>` pointer (used for
    /// normalize shards where `vk` is `None` and programs come from `SP1NormalizeCache`).
    pub program_setups: std::sync::Mutex<Vec<CachedProgramSetup<GC, PC>>>,
    /// Tracks `Arc<Program>` pointers already seen so only recurring normalize shapes populate
    /// `program_setups`.
    pub seen_programs: std::sync::Mutex<std::collections::HashSet<usize>>,
    /// Serializes short D2D copies onto `backend` when persisting a cached setup from a pooled
    /// stream so concurrent shards never need an exclusive GPU drain.
    pub setup_cache_copy_lock: Mutex<()>,
    pub max_program_setups: usize,
    pub recompute_first_layer: bool,
    pub drop_ldes: bool,
    pub _marker: PhantomData<GC>,
}

fn clone_preprocessed_data_in<GC: IopCtx<F = Felt, EF = Ext>>(
    data: &JaggedProverData<GC, CudaStackedPcsProverData<GC>>,
    backend: &TaskScope,
) -> JaggedProverData<GC, CudaStackedPcsProverData<GC>> {
    let (tree, root, height, leaf_len) = &data.pcs_prover_data.merkle_tree_tcs_data;
    let mut digests = Buffer::with_capacity_in(tree.digests.len(), backend.clone());
    digests.extend_from_device_slice(&tree.digests).unwrap();
    let cloned_tree = sp1_gpu_merkle_tree::MerkleTree {
        digests,
        height: tree.height,
        stored_height: tree.stored_height,
    };
    let cloned_codeword = data.pcs_prover_data.codeword_mle.as_ref().map(|t| {
        let mut storage = Buffer::with_capacity_in(t.storage.len(), backend.clone());
        storage.extend_from_device_slice(&t.storage).unwrap();
        Arc::new(slop_tensor::Tensor { storage, dimensions: t.dimensions.clone() })
    });
    JaggedProverData {
        pcs_prover_data: CudaStackedPcsProverData {
            merkle_tree_tcs_data: (cloned_tree, *root, *height, *leaf_len),
            codeword_mle: cloned_codeword,
        },
        row_counts: data.row_counts.clone(),
        column_counts: data.column_counts.clone(),
        padding_column_count: data.padding_column_count,
        original_commitment: data.original_commitment,
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>>
    CudaShardProverInner<GC, PC>
{
    pub async fn get_buffer(&self) -> Worker<PinnedBuffer<GC::F>> {
        self.trace_buffers.clone().pop().await.expect("buffer pool exhausted")
    }

    fn machine(&self) -> &Machine<GC::F, PC::Air> {
        &self.machine
    }
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>>
    AirProver<GC, ShardContextImpl<GC, PC::C, PC::Air>> for CudaShardProver<GC, PC>
where
    GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
    GC::Challenger: slop_challenger::FieldChallenger<
        <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
    >,
    SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
    TaskScope: sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
{
    type PreprocessedData = Mutex<CudaShardProverData<GC, PC::Air>>;

    fn prepare_record(&self, record: &mut <PC::Air as MachineAir<GC::F>>::Record) {
        <PC::Air as CudaTracegenAir<GC::F>>::prepare_record(self.machine(), record);
    }

    fn machine(&self) -> &Machine<GC::F, PC::Air> {
        &self.inner.machine
    }

    /// Setup a shard, using a verifying key if provided.
    async fn setup_from_vk(
        &self,
        program: Arc<<PC::Air as MachineAir<GC::F>>::Program>,
        vk: Option<MachineVerifyingKey<GC>>,
        prover_permits: ProverSemaphore,
    ) -> (
        PreprocessedData<ProvingKey<GC, ShardContextImpl<GC, PC::C, PC::Air>, Self>>,
        MachineVerifyingKey<GC>,
    ) {
        let inner = self.inner.clone();
        if let Some(vk) = vk {
            let initial_global_cumulative_sum = vk.initial_global_cumulative_sum;
            inner
                .setup_with_initial_global_cumulative_sum(
                    program,
                    initial_global_cumulative_sum,
                    prover_permits,
                )
                .await
        } else {
            let program_sent = program.clone();
            let initial_global_cumulative_sum =
                tokio::task::spawn_blocking(move || program_sent.initial_global_cumulative_sum())
                    .await
                    .unwrap();
            inner
                .setup_with_initial_global_cumulative_sum(
                    program,
                    initial_global_cumulative_sum,
                    prover_permits,
                )
                .await
        }
    }

    /// Setup and prove a shard.
    async fn setup_and_prove_shard(
        &self,
        program: Arc<<PC::Air as MachineAir<GC::F>>::Program>,
        record: <PC::Air as MachineAir<GC::F>>::Record,
        vk: Option<MachineVerifyingKey<GC>>,
        prover_permits: ProverSemaphore,
    ) -> (
        MachineVerifyingKey<GC>,
        ShardProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        ProverPermit,
    ) {
        // The shards of a program share its setup: the key commits to the preprocessed traces.
        // For core shards (`vk.is_some()`), check `last_setup`; for normalize/deferred shards
        // (`vk.is_none()`), check the bounded LRU `program_setups` keyed by `Arc::as_ptr`.
        let program_ptr = Arc::as_ptr(&program) as usize;
        let setup = if vk.is_some() {
            self.inner
                .last_setup
                .lock()
                .unwrap()
                .clone()
                .filter(|(setup_vk, _, _)| vk.as_ref() == Some(setup_vk))
        } else if self.inner.max_program_setups > 0 {
            let mut cache = self.inner.program_setups.lock().unwrap();
            cache.retain(|e| e._program.strong_count() > 0);
            if let Some(pos) = cache.iter().position(|e| e.program_ptr == program_ptr) {
                let entry = cache.remove(pos);
                let setup = entry.setup.clone();
                cache.push(entry);
                Some(setup)
            } else {
                None
            }
        } else {
            None
        };
        let Some(setup) = setup else {
            // Get the initial global cumulative sum and pc start.
            let pc_start = program.pc_start();
            let untrusted_config = program.untrusted_config();
            let cache_program = vk.is_none()
                && self.inner.max_program_setups > 0
                && !self.inner.seen_programs.lock().unwrap().insert(program_ptr);
            let keep = vk.is_some() || cache_program;
            let initial_global_cumulative_sum = if let Some(vk) = vk {
                vk.initial_global_cumulative_sum
            } else {
                let program = program.clone();
                tokio::task::spawn_blocking(move || program.initial_global_cumulative_sum())
                    .instrument(tracing::debug_span!("initial_global_cumulative_sum"))
                    .await
                    .unwrap()
            };
            let setup = ShardSetup::Program {
                program,
                pc_start,
                initial_global_cumulative_sum,
                untrusted_config,
                keep,
                cache_program,
            };
            return self.prove_record(setup, record, prover_permits).await;
        };
        self.prove_record(ShardSetup::Shared(setup), record, prover_permits).await
    }

    /// Prove a shard with a given proving key.
    async fn prove_shard_with_pk(
        &self,
        pk: Arc<ProvingKey<GC, ShardContextImpl<GC, PC::C, PC::Air>, Self>>,
        record: <PC::Air as MachineAir<GC::F>>::Record,
        prover_permits: ProverSemaphore,
    ) -> (ShardProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>, ProverPermit) {
        if prover_permits.allows_concurrent_traces() {
            // Proofs with a key run side by side: each copies the key's traces into storage of
            // its own.
            let key = pk.preprocessed_data.lock().await;
            let setup =
                (pk.vk.clone(), key.preprocessed_traces.clone(), key.preprocessed_data.clone());
            drop(key);
            let (_, proof, permit) =
                self.prove_record(ShardSetup::Shared(setup), record, prover_permits).await;
            return (proof, permit);
        }

        // Generate the traces.
        let record = Arc::new(record);

        let buffer = self.inner.get_buffer().await;

        let (public_values, chip_set, permit) = main_tracegen_permit(
            &self.inner.machine,
            record,
            &pk.preprocessed_data,
            &buffer,
            self.inner.basefold_prover.log_height,
            self.inner.max_log_row_count,
            &self.inner.backend,
            prover_permits,
            true,
        )
        .instrument(tracing::debug_span!("generate main traces"))
        .await;
        drop(buffer);

        let shard_data = ShardData {
            main_trace_data: MainTraceData {
                traces: pk.clone(),
                public_values,
                shard_chips: chip_set,
                permit,
            },
        };

        let mut challenger = GC::default_challenger();
        pk.vk.observe_into(&mut challenger);

        let inner = self.inner.clone();
        let (shard_proof, permit) = tokio::task::spawn_blocking({
            let span = tracing::debug_span!("prove_shard_with_data");
            move || {
                let _guard = span.enter();
                inner.prove_shard_with_data(shard_data, challenger)
            }
        })
        .await
        .unwrap();

        (shard_proof, permit)
    }

    async fn preprocessed_table_heights(
        pk: Arc<ProvingKey<GC, ShardContextImpl<GC, PC::C, PC::Air>, Self>>,
    ) -> BTreeMap<String, usize> {
        // Access through pk.preprocessed_data which is of type CudaShardProverData
        let preprocessed_data = pk.preprocessed_data.lock().await;
        preprocessed_data
            .preprocessed_traces
            .dense()
            .preprocessed_table_index
            .iter()
            .map(|(name, offset)| (name.clone(), offset.poly_size))
            .collect()
    }
}

// With virtual FirstLayer, the first GKR layer is never materialized in DRAM (0 bytes instead of
// 21 bytes/row). The shrinking materialized layers (L1..L_top + ping_a/ping_b) take about 35 bytes
// per interaction row. Round up to 36 bytes/row plus scratch.
const LOGUP_BYTES_PER_ROW: usize = 36;
const SCRATCH_BYTES: usize = 256 << 20;

/// On high-VRAM GPUs (>= 28 GiB, e.g. RTX 5090 32 GiB) with `drop_ldes` enabled,
/// reserve the LogUp GKR workspace permits upfront at shard admission rather than
/// relying on opportunistic `try_grow` later.
/// On 24 GiB GPUs (e.g. RTX 4090), preserve the existing minimal-admission + `try_grow`
/// fallback so peak VRAM stays strictly within 24 GiB.
fn reserve_logup_first_layer_upfront(drop_ldes: bool) -> bool {
    if !drop_ldes {
        return false;
    }
    static HIGH_VRAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *HIGH_VRAM.get_or_init(|| cuda_memory_info().is_ok_and(|(_free, total)| total >= 28usize << 30))
}

/// The most device memory that the phases of a shard's proof take beside its traces, in bytes.
struct ShardWorkspace {
    /// The codeword of the main traces.
    codeword: usize,
    /// LogUp GKR workspace (virtual FirstLayer uses 0 bytes).
    logup: usize,
    /// The first layer of LogUp GKR (0 when computed virtually).
    first_layer: usize,
    /// The openings of a proof that has its codeword.
    openings: usize,
    /// The zerocheck.
    zerocheck: usize,
}

impl ShardWorkspace {
    /// From this many interaction rows on, a shard decides at LogUp what it keeps.
    const LARGE: usize = 1 << 25;

    fn new(codeword: usize, cells: usize, interaction_rows: usize) -> Self {
        Self {
            codeword,
            logup: interaction_rows * LOGUP_BYTES_PER_ROW + SCRATCH_BYTES,
            first_layer: 0,
            // FRI openings evaluate query subtrees directly without materializing full LDEs.
            openings: cells * 10 + SCRATCH_BYTES,
            // Measured the same way: 5 bytes a trace cell at the most.
            zerocheck: cells * 5 + SCRATCH_BYTES,
        }
    }

    /// The peak of a proof that keeps its codeword and its first LogUp layer, or not.
    fn peak(&self, codeword: bool, first_layer: bool) -> usize {
        let logup = if first_layer { self.logup } else { self.logup - self.first_layer };
        if codeword {
            self.codeword + logup.max(self.openings)
        } else {
            // The commit holds `d_chunk` + `d_sponge` (already counted in `self.codeword`) and
            // the truncated Merkle tree (~16 MiB), then drops them before LogUp, zerocheck, and
            // FRI openings (which evaluate query subtrees directly).
            (self.codeword + SCRATCH_BYTES).max(logup).max(self.zerocheck).max(self.openings)
        }
    }

    /// Peak workspace remaining after `prove_logup_gkr` drops its materialized layers.
    fn post_logup_peak(&self, has_codeword: bool) -> usize {
        if has_codeword {
            self.codeword + self.openings.max(self.zerocheck)
        } else {
            self.zerocheck.max(self.openings)
        }
    }
}

/// What a shard takes its preprocessed traces from.
enum ShardSetup<GC: IopCtx, P> {
    /// A setup of its program, whose traces it copies.
    Shared(ProgramSetup<GC>),
    /// Its program, with what the program's key takes from it, and whether to keep the setup.
    Program {
        program: Arc<P>,
        pc_start: [GC::F; 3],
        initial_global_cumulative_sum: SepticDigest<GC::F>,
        untrusted_config: UntrustedConfig<GC::F>,
        keep: bool,
        cache_program: bool,
    },
}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>> CudaShardProver<GC, PC>
where
    GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
    GC::Challenger: slop_challenger::FieldChallenger<
        <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
    >,
    SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
    TaskScope: sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
{
    /// Prove a shard in storage of its own, on a stream of its own if proofs share the device.
    async fn prove_record(
        &self,
        setup: ShardSetup<GC, <PC::Air as MachineAir<GC::F>>::Program>,
        record: <PC::Air as MachineAir<GC::F>>::Record,
        prover_permits: ProverSemaphore,
    ) -> (
        MachineVerifyingKey<GC>,
        ShardProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        ProverPermit,
    ) {
        let private = prover_permits.allows_concurrent_traces();
        let prove = |scope: TaskScope| async move {
            let buffer = self.inner.get_buffer().await;

            let record = Arc::new(record);

            // Generate trace.
            let (public_values, trace_data, chip_set, permit) = full_tracegen_permit(
                self.machine(),
                match &setup {
                    ShardSetup::Shared((_, prefix, _)) => Preprocessed::Setup(prefix),
                    ShardSetup::Program { program, .. } => Preprocessed::Program(program.clone()),
                },
                record,
                buffer,
                self.inner.max_trace_size,
                self.inner.basefold_prover.log_height,
                self.inner.max_log_row_count,
                &scope,
                prover_permits,
                |shape| {
                    // A cell takes four bytes, its column index two, its codeword the blowup.
                    let log_height = self.inner.basefold_prover.log_height;
                    let log_blowup = self.inner.basefold_prover.config.log_blowup() as u32;
                    let codeword = size_of::<Felt>() << log_blowup;
                    let cells = shape.preprocessed + shape.main;
                    let setup = if shape.generates_preprocessed { shape.preprocessed } else { 0 };
                    let (main_commit_bytes, setup_commit_bytes) = if self.inner.drop_ldes {
                        let main_polys = shape.main.div_ceil(1usize << log_height);
                        let setup_polys = setup.div_ceil(1usize << log_height);
                        (
                            sp1_gpu_basefold::fused_commit_scratch_bytes(
                                main_polys, log_height, log_blowup,
                            ),
                            sp1_gpu_basefold::fused_commit_scratch_bytes(
                                setup_polys,
                                log_height,
                                log_blowup,
                            ),
                        )
                    } else {
                        (codeword * shape.main, codeword * setup)
                    };
                    let parts =
                        ShardWorkspace::new(main_commit_bytes, cells, shape.interaction_rows);
                    // A large shard decides at LogUp what it keeps, and takes permits then —
                    // except on >= 28 GiB GPUs (e.g. RTX 5090 32 GiB) with `drop_ldes`, where
                    // reserving the first LogUp layer upfront avoids failing `try_grow` under
                    // 3-way admission and eliminates `populateLastCircuitLayerBatched` recompute.
                    let small = shape.interaction_rows < ShardWorkspace::LARGE;
                    let keep_first_layer =
                        small || reserve_logup_first_layer_upfront(self.inner.drop_ldes);
                    if self.inner.drop_ldes {
                        6 * cells + setup_commit_bytes.max(parts.peak(false, keep_first_layer))
                    } else {
                        6 * cells + setup_commit_bytes + parts.peak(small, small)
                    }
                },
                true,
            )
            .instrument(tracing::debug_span!("generate all traces"))
            .await;

            let (pk, vk) = match setup {
                ShardSetup::Shared((vk, _, preprocessed_data)) => {
                    (CudaShardProverData::new(trace_data, preprocessed_data), vk)
                }
                ShardSetup::Program {
                    program,
                    pc_start,
                    initial_global_cumulative_sum,
                    untrusted_config,
                    keep,
                    cache_program,
                } => {
                    let inner = self.inner.clone();
                    let (pk, vk) = tokio::task::spawn_blocking({
                        let span = tracing::debug_span!("setup_from_preprocessed_data_and_traces");
                        move || {
                            let _guard = span.enter();
                            inner.setup_from_preprocessed_data_and_traces(
                                pc_start,
                                initial_global_cumulative_sum,
                                trace_data,
                                untrusted_config,
                            )
                        }
                    })
                    .await
                    .unwrap();
                    if keep {
                        let (prefix, saved_preprocessed_data) = if private {
                            // Ensure preprocessed traces and Merkle tree written on this pooled
                            // stream are complete before copying them onto the permanent backend
                            // stream that outlives the pooled stream.
                            scope.synchronize().await.unwrap();
                            let _copy_guard = self.inner.setup_cache_copy_lock.lock().await;
                            let prefix = copy_program_prefix(
                                &pk.preprocessed_traces,
                                pk.preprocessed_traces.dense().preprocessed_offset,
                                &self.inner.backend,
                            );
                            let saved_data = clone_preprocessed_data_in(
                                pk.preprocessed_data.as_ref(),
                                &self.inner.backend,
                            );
                            // Shards on other streams read the setup once it is kept.
                            self.inner.backend.synchronize().await.unwrap();
                            (prefix, Arc::new(saved_data))
                        } else {
                            let prefix = copy_program_prefix(
                                &pk.preprocessed_traces,
                                pk.preprocessed_traces.dense().preprocessed_offset,
                                &scope,
                            );
                            // Shards on other streams read the setup once it is kept.
                            scope.synchronize().await.unwrap();
                            (prefix, pk.preprocessed_data.clone())
                        };
                        let saved = (vk.clone(), Arc::new(prefix), saved_preprocessed_data);
                        if cache_program {
                            let program_ptr = Arc::as_ptr(&program) as usize;
                            let mut cache = self.inner.program_setups.lock().unwrap();
                            cache.retain(|e| e._program.strong_count() > 0);
                            if let Some(pos) =
                                cache.iter().position(|e| e.program_ptr == program_ptr)
                            {
                                cache.remove(pos);
                            }
                            cache.push(CachedProgramSetup {
                                program_ptr,
                                _program: Arc::downgrade(&program),
                                setup: saved,
                            });
                            while cache.len() > self.inner.max_program_setups {
                                cache.remove(0);
                            }
                        } else {
                            *self.inner.last_setup.lock().unwrap() = Some(saved);
                        }
                    }
                    (pk, vk)
                }
            };

            let trace_data = Mutex::new(pk);

            let pk = ProvingKey { vk: vk.clone(), preprocessed_data: trace_data };

            let pk = Arc::new(pk);

            let main_trace_data =
                MainTraceData { traces: pk, public_values, shard_chips: chip_set, permit };

            // Create a chanllenger
            let mut challenger = GC::default_challenger();
            // Observe the preprocessed information.
            vk.observe_into(&mut challenger);

            let shard_data = ShardData { main_trace_data };

            let inner = self.inner.clone();
            let (shard_proof, permit) = tokio::task::spawn_blocking({
                let span = tracing::debug_span!("prove_shard_with_data");
                move || {
                    let _guard = span.enter();
                    inner.prove_shard_with_data(shard_data, challenger)
                }
            })
            .await
            .unwrap();

            (vk, shard_proof, permit)
        };
        if !private {
            return prove(self.inner.backend.clone()).await;
        }
        let mut proven = None;
        self.inner
            .backend
            .run_in_place(|scope| {
                let proven = &mut proven;
                async move {
                    *proven = Some(prove(scope.clone()).await);
                    // The proof's device data is its own: its transfers end before the stream
                    // goes back to the pool.
                    scope.synchronize().await.unwrap();
                }
            })
            .await
            .unwrap();
        proven.unwrap()
    }
}

// An error type for cuda jagged prover
#[derive(Debug, Error)]
pub enum CudaShardProverError {}

impl<GC: IopCtx<F = Felt, EF = Ext>, PC: CudaShardProverComponents<GC>>
    CudaShardProverInner<GC, PC>
{
    /// Commit to a batch of padded multilinears.
    ///
    /// The jagged polynomial commitments scheme is able to commit to sparse polynomials having
    /// very few or no real rows.
    /// **Note** the padding values will be ignored and treated as though they are zero.
    #[allow(clippy::type_complexity)]
    pub fn commit_multilinears(
        &self,
        multilinears: &JaggedTraceMle<Felt, TaskScope>,
        use_preprocessed_data: bool,
    ) -> Result<
        (GC::Digest, JaggedProverData<GC, CudaStackedPcsProverData<GC>>),
        JaggedProverError<SingleLayerMerkleTreeProverError>,
    > {
        sp1_gpu_commit::commit_multilinears::<GC, PC::P>(
            multilinears,
            self.max_log_row_count,
            use_preprocessed_data,
            self.drop_ldes,
            &self.basefold_prover,
        )
        .map_err(JaggedProverError::BatchPcsProverError)
    }

    /// Prove trusted evaluations (sync version).
    #[allow(clippy::type_complexity)]
    pub fn prove_trusted_evaluations(
        &self,
        eval_point: Point<Ext>,
        evaluation_claims: Rounds<MleEval<Ext, TaskScope>>,
        all_mles: &JaggedTraceMle<Felt, TaskScope>,
        prover_data: Rounds<&JaggedProverData<GC, CudaStackedPcsProverData<GC>>>,
        challenger: &mut GC::Challenger,
    ) -> Result<
        JaggedPcsProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        JaggedProverError<CudaShardProverError>,
    >
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
        GC::Challenger: slop_challenger::FieldChallenger<
            <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
        >,
        SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        TaskScope:
            sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
    {
        let num_col_variables = prover_data
            .iter()
            .map(|data| data.column_counts.iter().sum::<usize>())
            .sum::<usize>()
            .next_power_of_two()
            .ilog2();
        let z_col = (0..num_col_variables)
            .map(|_| challenger.sample_ext_element::<Ext>())
            .collect::<Point<_>>();

        let z_row = eval_point.clone();

        let backend = evaluation_claims[0].backend().clone();

        // First, allocate a buffer for all of the column claims on device.
        let total_column_claims =
            evaluation_claims.iter().map(|evals| evals.num_evaluations()).sum::<usize>();

        // Add in the dummy padding columns added during the stacked PCS commitment.
        let total_len = total_column_claims
            + prover_data.iter().map(|data| data.padding_column_count).sum::<usize>();

        let mut column_claims: Buffer<Ext, TaskScope> =
            Buffer::with_capacity_in(total_len, backend.clone());

        // Then, copy the column claims from the evaluation claims into the buffer, inserting extra
        // zeros for the dummy columns.
        for (column_claim_round, data) in evaluation_claims.into_iter().zip(prover_data.iter()) {
            column_claims
                .extend_from_device_slice(column_claim_round.into_evaluations().as_buffer())?;
            column_claims
                .extend_from_host_slice(vec![Ext::zero(); data.padding_column_count].as_slice())?;
        }

        assert!(prover_data
            .iter()
            .flat_map(|data| data.row_counts.iter())
            .all(|x| *x <= 1 << self.max_log_row_count));

        // Collect the jagged polynomial parameters.
        let params = JaggedLittlePolynomialProverParams::new(
            prover_data
                .iter()
                .flat_map(|data| {
                    data.row_counts
                        .iter()
                        .copied()
                        .zip(data.column_counts.iter().copied())
                        .flat_map(|(row_count, column_count)| {
                            std::iter::repeat_n(row_count, column_count)
                        })
                })
                .collect(),
            self.max_log_row_count as usize,
        );

        // Generate the jagged sumcheck proof.
        let z_row_device = DevicePoint::from_host(&z_row, &backend).unwrap();
        let z_col_device = DevicePoint::from_host(&z_col, &backend).unwrap();

        // The overall evaluation claim of the sparse polynomial is inferred from the individual
        // table claims.
        let device_column_claims = DeviceMle::from(column_claims);

        // Compute eq_z_col once and reuse it for both the claim evaluation and jagged sumcheck.
        let eq_z_col = z_col_device.partial_lagrange();

        // Use the sync GPU evaluation
        let sumcheck_claims = device_column_claims.eval_at_eq(&eq_z_col);
        let sumcheck_claims_host = sumcheck_claims.to_host_vec().unwrap();
        let sumcheck_claim = sumcheck_claims_host[0];

        // Compute eq_z_row for the jagged sumcheck
        let eq_z_row = z_row_device.partial_lagrange();

        let sumcheck_poly =
            generate_jagged_sumcheck_poly(all_mles, eq_z_col, eq_z_row).with_z_row(z_row.to_vec());

        let log_stacking_height = self.basefold_prover.log_height as usize;

        let (sumcheck_proof, component_poly_evals, column_evals) =
            tracing::debug_span!("jagged sumcheck").in_scope(|| {
                jagged_sumcheck(sumcheck_poly, challenger, sumcheck_claim, log_stacking_height)
            });
        let final_eval_point = sumcheck_proof.point_and_eval.0.clone();

        // Use sync GPU jagged evaluation proof
        let jagged_eval_proof = tracing::debug_span!("jagged evaluation proof").in_scope(|| {
            prove_jagged_evaluation_sync::<Felt, Ext, GC::Challenger, PC::DeviceChallenger>(
                &params,
                &z_row,
                &z_col,
                &final_eval_point,
                challenger,
                component_poly_evals[1],
                &backend,
            )
        });

        let (row_counts, column_counts): (Rounds<_>, Rounds<_>) = prover_data
            .iter()
            .map(|data| {
                (Clone::clone(data.row_counts.as_ref()), Clone::clone(data.column_counts.as_ref()))
            })
            .unzip();

        let original_commitments: Rounds<_> =
            prover_data.iter().map(|data| data.original_commitment).collect();

        let stacked_prover_data =
            prover_data.iter().map(|data| &data.pcs_prover_data).collect::<Rounds<_>>();

        let final_eval_point = sumcheck_proof.point_and_eval.0.clone();

        let (_, stack_point) =
            final_eval_point.split_at(final_eval_point.dimension() - log_stacking_height);

        // Copy column evals to host once and reuse for the challenger transcript, the basefold
        // call, and the SP1PcsProof field.
        let column_evals_host = column_evals.to_host().unwrap();

        challenger.observe_ext_element(component_poly_evals[0]);
        for &evaluation in &column_evals_host {
            challenger.observe_ext_element(evaluation);
        }

        let pcs_proof = tracing::debug_span!("prove trusted evaluations basefold")
            .in_scope(|| {
                self.basefold_prover.prove_trusted_evaluations_basefold(
                    stack_point,
                    column_evals_host.clone(),
                    all_mles,
                    stacked_prover_data,
                    challenger,
                )
            })
            .unwrap();

        let row_counts_and_column_counts: Rounds<Vec<(usize, usize)>> = row_counts
            .into_iter()
            .zip(column_counts)
            .map(|(r, c)| r.into_iter().zip(c).collect())
            .collect();

        let preprocessed_stacked_size =
            all_mles.dense().preprocessed_offset / (1 << log_stacking_height);
        let mut prep_evals_host = column_evals_host;
        let main_evals_host = prep_evals_host.split_off(preprocessed_stacked_size);

        let host_batch_evaluations: Rounds<MleEval<Ext>> = Rounds {
            rounds: vec![
                MleEval::new(prep_evals_host.into()),
                MleEval::new(main_evals_host.into()),
            ],
        };

        let stacked_basefold_proof =
            SP1PcsProof { basefold_proof: pcs_proof, batch_evaluations: host_batch_evaluations };

        let PrefixSumsMaxLogRowCount { log_m, .. } =
            unzip_and_prefix_sums(&row_counts_and_column_counts);

        Ok(JaggedPcsProof {
            pcs_proof: stacked_basefold_proof.into(),
            sumcheck_proof,
            jagged_eval_proof,
            row_counts_and_column_counts,
            merkle_tree_commitments: original_commitments,
            expected_eval: component_poly_evals[0],
            max_log_row_count: self.max_log_row_count as usize,
            log_m,
        })
    }

    fn commit_traces(
        &self,
        traces: &JaggedTraceMle<GC::F, TaskScope>,
        use_preprocessed: bool,
    ) -> (GC::Digest, JaggedProverData<GC, CudaStackedPcsProverData<GC>>) {
        self.commit_multilinears(traces, use_preprocessed).unwrap()
    }

    /// Prove a shard with the given data (sync version).
    /// This is the main proving function that runs on the GPU.
    #[allow(clippy::type_complexity)]
    pub fn prove_shard_with_data(
        &self,
        data: ShardData<GC, PC>,
        mut challenger: GC::Challenger,
    ) -> (ShardProof<GC, <PC::C as MultilinearPcsVerifier<GC>>::Proof>, ProverPermit)
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
        GC::Challenger: slop_challenger::FieldChallenger<
            <GC::Challenger as slop_challenger::GrindingChallenger>::Witness,
        >,
        SP1PcsProof<GC>: Into<<PC::C as MultilinearPcsVerifier<GC>>::Proof>,
        TaskScope:
            sp1_gpu_jagged_assist::BranchingProgramKernel<GC::F, GC::EF, PC::DeviceChallenger>,
    {
        let ShardData { main_trace_data } = data;
        let MainTraceData { traces, public_values, shard_chips, mut permit } = main_trace_data;

        let shard_chips = self.machine().smallest_cluster(&shard_chips).unwrap();

        // Observe the public values.
        challenger.observe_slice(&public_values);

        let locked_preprocessed_data = traces.preprocessed_data.blocking_lock();
        let traces = &locked_preprocessed_data.preprocessed_traces;
        let preprocessed_data = locked_preprocessed_data.preprocessed_data.as_ref();

        // Commit to the traces.
        let (main_commit, mut main_data) =
            tracing::debug_span!("commit traces").in_scope(|| self.commit_traces(traces, false));
        // Observe the commitments.
        <GC::Challenger as CanObserve<GC::Digest>>::observe(&mut challenger, main_commit);
        challenger.observe(GC::F::from_canonical_usize(shard_chips.len()));

        for (chip_name, chip_height) in traces.dense().main_table_index.iter() {
            let chip_height = chip_height.poly_size;
            challenger.observe(GC::F::from_canonical_usize(chip_height));
            challenger.observe(GC::F::from_canonical_usize(chip_name.len()));
            for byte in chip_name.as_bytes() {
                challenger.observe(GC::F::from_canonical_u8(*byte));
            }
        }

        // The first LogUp layer, its folded extension-field layers and the
        // sumcheck scratch space coexist with the committed main codeword.
        let interaction_rows: usize = shard_chips
            .iter()
            .map(|chip| {
                traces.main_poly_height(chip.name()).unwrap_or(0)
                    * (chip.sends().len() + chip.receives().len())
            })
            .sum();
        let mut recompute_first_layer = self.recompute_first_layer;
        if interaction_rows >= ShardWorkspace::LARGE {
            let workspace =
                interaction_rows.saturating_mul(LOGUP_BYTES_PER_ROW).saturating_add(SCRATCH_BYTES);
            if let Ok(mut available) = cuda_pool_available_memory() {
                if permit.shares_device() {
                    // What is free now is not this proof's own: other proofs allocate later, up
                    // to what their permits stand for. This one was admitted for the least it
                    // can do with. It keeps its codeword and its first layer if it gets permits
                    // for them.
                    let codeword_bytes = main_data
                        .pcs_prover_data
                        .codeword_mle
                        .as_ref()
                        .map_or(0, |codeword| codeword.total_len() * size_of::<Felt>());
                    let reserved_codeword_bytes = if self.drop_ldes {
                        let log_height = self.basefold_prover.log_height;
                        let log_blowup = self.basefold_prover.config.log_blowup() as u32;
                        let main_polys = traces.dense().main_size().div_ceil(1usize << log_height);
                        sp1_gpu_basefold::fused_commit_scratch_bytes(
                            main_polys, log_height, log_blowup,
                        )
                    } else {
                        codeword_bytes
                    };
                    let parts = ShardWorkspace::new(
                        reserved_codeword_bytes,
                        traces.dense().dense.len(),
                        interaction_rows,
                    );
                    let least = parts.peak(false, false);
                    let own = if self.drop_ldes {
                        if reserve_logup_first_layer_upfront(true)
                            || permit.try_grow(parts.peak(false, true) - least)
                        {
                            workspace
                        } else {
                            0
                        }
                    } else if permit.try_grow(parts.peak(true, true) - least) {
                        workspace
                    } else if permit.try_grow(parts.peak(false, true) - least) {
                        workspace.saturating_sub(codeword_bytes)
                    } else {
                        0
                    };
                    available = available.min(own);
                }
                if available < workspace {
                    if let Some(codeword) = main_data.pcs_prover_data.codeword_mle.take() {
                        let codeword_bytes = codeword.total_len() * size_of::<Felt>();
                        tracing::debug!(
                            interaction_rows,
                            available,
                            codeword_bytes,
                            "Re-encoding main codeword at FRI openings"
                        );
                        available = available.saturating_add(codeword_bytes);
                    }
                    recompute_first_layer |= available < workspace;
                }
            }
        }
        // When `drop_ldes` is enabled, `commit_traces` has already dropped its fused NTT/sponge
        // scratch (`d_chunk` + `d_sponge`). Release those VRAM permits before LogUp GKR so other
        // shards can overlap sooner.
        if self.drop_ldes && permit.shares_device() {
            let cells = traces.dense().dense.len();
            let parts = ShardWorkspace::new(0, cells, interaction_rows);
            let post_commit_peak = parts.logup.max(parts.zerocheck).max(parts.openings);
            permit.shrink_to(6 * cells + post_commit_peak);
        }
        let logup_gkr_proof = tracing::debug_span!("logup gkr proof").in_scope(|| {
            prove_logup_gkr::<GC, _>(
                shard_chips,
                self.all_interactions.clone(),
                traces,
                CudaLogUpGkrOptions {
                    recompute_first_layer,
                    num_row_variables: self.max_log_row_count,
                },
                &mut challenger,
            )
        });
        if permit.shares_device() {
            let cells = traces.dense().dense.len();
            let codeword_bytes = main_data
                .pcs_prover_data
                .codeword_mle
                .as_ref()
                .map_or(0, |codeword| codeword.total_len() * size_of::<Felt>());
            let parts = ShardWorkspace::new(codeword_bytes, cells, 0);
            permit.shrink_to(
                6 * cells + parts.post_logup_peak(main_data.pcs_prover_data.codeword_mle.is_some()),
            );
        }
        // Get the challenge for batching constraints.
        let batching_challenge = challenger.sample_ext_element::<GC::EF>();
        // Get the challenge for batching the evaluations from the GKR proof.
        let gkr_opening_batch_challenge = challenger.sample_ext_element::<GC::EF>();

        // Generate the zerocheck proof via the DAG-native fused-kernel path.
        // The bytecode is compiled + uploaded once per machine at prover
        // construction (see `machine_bytecode`); `zerocheck` just selects
        // this shard's chips from it.
        let (shard_open_values, zerocheck_partial_sumcheck_proof) =
            tracing::debug_span!("zerocheck").in_scope(|| {
                zerocheck(
                    shard_chips,
                    &self.machine_bytecode,
                    traces,
                    batching_challenge,
                    gkr_opening_batch_challenge,
                    &logup_gkr_proof.logup_evaluations,
                    public_values.clone(),
                    &mut challenger,
                    self.max_log_row_count,
                )
            });

        // Get the evaluation point for the trace polynomials.
        let evaluation_point = zerocheck_partial_sumcheck_proof.point_and_eval.0.clone();
        let mut preprocessed_host: Vec<GC::EF> = Vec::new();
        let mut main_host: Vec<GC::EF> = Vec::new();
        let mut has_preprocessed = false;

        let alloc = traces.backend().clone();

        for open_values in shard_open_values.chips.values() {
            let prep_local = &open_values.preprocessed.local;
            let main_local = &open_values.main.local;
            if !prep_local.is_empty() {
                has_preprocessed = true;
                preprocessed_host.extend_from_slice(prep_local);
            }
            main_host.extend_from_slice(main_local);
        }

        let main_evaluation_claims = MleEval::new(
            sp1_gpu_cudart::DeviceTensor::from_host(
                &MleEval::from(main_host).into_evaluations(),
                &alloc,
            )
            .unwrap()
            .into_inner(),
        );
        let preprocessed_evaluation_claims = has_preprocessed.then(|| {
            MleEval::new(
                sp1_gpu_cudart::DeviceTensor::from_host(
                    &MleEval::from(preprocessed_host).into_evaluations(),
                    &alloc,
                )
                .unwrap()
                .into_inner(),
            )
        });

        let round_evaluation_claims = preprocessed_evaluation_claims
            .into_iter()
            .chain(once(main_evaluation_claims))
            .collect::<Rounds<_>>();

        let round_prover_data =
            once(preprocessed_data).chain(once(&main_data)).collect::<Rounds<_>>();

        // Generate the evaluation proof (sync call).
        let evaluation_proof = tracing::debug_span!("prove evaluation claims").in_scope(|| {
            self.prove_trusted_evaluations(
                evaluation_point,
                round_evaluation_claims,
                traces,
                round_prover_data,
                &mut challenger,
            )
            .unwrap()
        });

        let proof = ShardProof {
            main_commitment: main_commit,
            opened_values: shard_open_values,
            logup_gkr_proof,
            evaluation_proof,
            zerocheck_proof: zerocheck_partial_sumcheck_proof,
            public_values,
        };

        (proof, permit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serial_test::serial;
    use slop_basefold::BasefoldVerifier;
    use slop_jagged::JaggedPcsVerifier;
    use slop_multilinear::MultilinearPcsChallenger;
    use slop_tensor::Tensor;
    use sp1_core_machine::io::SP1Stdin;
    use sp1_core_machine::riscv::RiscvAir;
    use sp1_gpu_cudart::run_in_place;
    use sp1_gpu_jagged_tracegen::test_utils::tracegen_setup::{
        self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT,
    };
    use sp1_gpu_jagged_tracegen::{full_tracegen, CORE_MAX_TRACE_SIZE};
    use sp1_gpu_merkle_tree::{CudaTcsProver, Poseidon2SP1Field16CudaProver};
    use sp1_gpu_utils::TestGC;
    use sp1_gpu_zerocheck::primitives::round_batch_evaluations;
    use sp1_hypercube::SP1InnerPcs;
    use sp1_primitives::fri_params::core_fri_config;

    pub struct TestProverComponentsImpl {}

    impl CudaShardProverComponents<TestGC> for TestProverComponentsImpl {
        type P = Poseidon2SP1Field16CudaProver;
        type Air = RiscvAir<Felt>;
        type C = SP1InnerPcs;
        type DeviceChallenger = sp1_gpu_challenger::DuplexChallenger<Felt, TaskScope>;
    }

    #[tokio::test]
    #[serial]
    async fn test_prove_trusted_evaluations() {
        let (machine, record, program) =
            tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()).await;
        run_in_place(|scope| async move {
            // *********** Generate traces using the host tracegen. ***********
            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = queue.pop().await.unwrap();
            let (_public_values, jagged_trace_data, _shard_chips, _permit) = full_tracegen(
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
            )
            .await;

            let jagged_trace_data = Arc::new(jagged_trace_data);

            let verifier = BasefoldVerifier::<TestGC>::new(core_fri_config(), 2);

            let basefold_prover = FriCudaProver::<TestGC, _, Felt>::new(
                Poseidon2SP1Field16CudaProver::new(&scope),
                verifier.fri_config,
                LOG_STACKING_HEIGHT,
            );

            let mut all_interactions = BTreeMap::new();

            for chip in machine.chips().iter() {
                let host_interactions = Interactions::new(chip.sends(), chip.receives());
                let device_interactions = host_interactions.copy_to_device(&scope).unwrap();
                all_interactions.insert(chip.name().to_string(), Arc::new(device_interactions));
            }

            let num_workers = 1;
            let mut trace_buffers = Vec::with_capacity(num_workers);
            for _ in 0..num_workers {
                let buffer = PinnedBuffer::<Felt>::with_capacity(CORE_MAX_TRACE_SIZE as usize);
                trace_buffers.push(buffer);
            }

            let machine_bytecode = {
                let bytecode = upload_machine_bytecode(
                    &machine.chips().iter().cloned().collect(),
                    &machine.shape().chip_clusters,
                    ChunkBudget::recommended(),
                    &scope,
                );
                LazyLock::new(Box::new(move || Arc::new(bytecode)) as Box<_>)
            };
            let shard_prover_inner: CudaShardProverInner<TestGC, TestProverComponentsImpl> =
                CudaShardProverInner {
                    trace_buffers: Arc::new(WorkerQueue::new(trace_buffers)),
                    all_interactions,
                    machine_bytecode,
                    last_setup: Default::default(),
                    program_setups: Default::default(),
                    seen_programs: Default::default(),
                    setup_cache_copy_lock: Default::default(),
                    max_program_setups: 0,
                    max_log_row_count: CORE_MAX_LOG_ROW_COUNT,
                    basefold_prover,
                    max_trace_size: CORE_MAX_TRACE_SIZE as usize,
                    machine,
                    recompute_first_layer: false,
                    drop_ldes: false,
                    backend: scope.clone(),
                    _marker: PhantomData,
                };
            let shard_prover = CudaShardProver { inner: Arc::new(shard_prover_inner) };

            let mut challenger = TestGC::default_challenger();

            let eval_point = challenger.sample_point(CORE_MAX_LOG_ROW_COUNT);

            // round_batch_evaluations is now sync and returns host evaluations
            let evaluation_claims =
                round_batch_evaluations(&eval_point, jagged_trace_data.as_ref());

            let (preprocessed_digest, preprocessed_prover_data) =
                shard_prover.inner.commit_multilinears(jagged_trace_data.as_ref(), true).unwrap();

            let (main_digest, main_prover_data) =
                shard_prover.inner.commit_multilinears(jagged_trace_data.as_ref(), false).unwrap();

            let prover_data = Rounds::from_iter([&preprocessed_prover_data, &main_prover_data]);

            // The evaluation_claims are already on host (CpuBackend) and split per chip.
            // Pack each round's per-chip evaluations into a single host buffer, then upload
            // once per round to the device.
            let mut new_evaluation_claims = Vec::new();
            for round_evals in evaluation_claims.iter() {
                let mut round_host: Vec<Ext> = Vec::new();
                for eval in round_evals.iter() {
                    round_host.extend_from_slice(eval.to_vec().as_slice());
                }
                let device_tensor = sp1_gpu_cudart::DeviceTensor::from_host(
                    &MleEval::from(round_host).into_evaluations(),
                    &scope,
                )
                .unwrap();
                new_evaluation_claims.push(MleEval::new(device_tensor.into_inner()));
            }

            let mut prover_challenger = challenger.clone();
            let proof = shard_prover
                .inner
                .prove_trusted_evaluations(
                    eval_point.clone(),
                    new_evaluation_claims.into_iter().collect(),
                    jagged_trace_data.as_ref(),
                    prover_data,
                    &mut prover_challenger,
                )
                .unwrap();

            let jagged_verifier = JaggedPcsVerifier::<_, SP1InnerPcs>::new_from_basefold_params(
                core_fri_config(),
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT as usize,
                2,
            );

            // evaluation_claims are already on host, just extract the values
            let mut all_evaluations = Vec::new();
            for round_evals in evaluation_claims.iter() {
                let mut host_evals = Vec::new();
                for eval in round_evals.iter() {
                    // eval is already MleEval<Ext, CpuBackend>
                    host_evals.extend_from_slice(eval.evaluations().as_buffer().as_slice());
                }
                let buf = Buffer::from(host_evals);
                let mle_eval = MleEval::new(Tensor::from(buf));
                all_evaluations.push(mle_eval);
            }

            let mut verifier_challenger = challenger.clone();
            jagged_verifier
                .verify_trusted_evaluations(
                    &[preprocessed_digest, main_digest],
                    eval_point,
                    &all_evaluations,
                    &proof,
                    &mut verifier_challenger,
                )
                .unwrap();
        })
        .await;
    }
}
