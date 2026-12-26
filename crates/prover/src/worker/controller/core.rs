use std::{
    marker::PhantomData,
    sync::{Arc, OnceLock},
};

use futures::{prelude::*, stream::FuturesUnordered};
use serde::{Deserialize, Serialize};
use slop_futures::pipeline::{Pipeline, TaskJoinError};
use sp1_core_executor::{
    events::{MemoryInitializeFinalizeEvent, MemoryRecord, PageProtInitializeFinalizeEvent},
    CoreVM, ExecutionError, Program, SP1CoreOpts, SyscallCode, UnsafeMemory,
    MINIMAL_TRACE_CHUNK_CYCLES,
};
use sp1_core_executor_runner::MinimalExecutorRunner;
use sp1_core_machine::{executor::ExecutionOutput, io::SP1Stdin, riscv::RiscvAir};
use sp1_hypercube::{
    air::{ShardRange, PROOF_NONCE_NUM_WORDS, PV_DIGEST_NUM_WORDS},
    Machine, SP1VerifyingKey, DIGEST_SIZE,
};
use sp1_jit::MinimalTrace;
use sp1_primitives::SP1Field;
use sp1_prover_types::{
    network_base_types::ProofMode, Artifact, ArtifactClient, SerializableRiscvMachine, TaskType,
};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
};
use tracing::Instrument;

use crate::worker::{
    controller::splicing::disconnected, global_memory, precompile_channel, AttemptId,
    DeferredMessage, MinimalExecutorCache, PrecompileArtifactSlice, ProveShardTaskRequest,
    RawTaskRequest, SplicingEngine, SplicingTask, Stamp, TaskContext, TaskError, TaskId,
    WorkerClient,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProofData {
    pub task_id: TaskId,
    pub range: ShardRange,
    pub proof: Artifact,
}

#[derive(Debug, Clone)]
pub struct MessageSender<W: WorkerClient, T: Serialize> {
    attempt: Arc<Attempt<W>>,
    _marker: PhantomData<T>,
}

#[derive(Debug)]
struct Attempt<W> {
    worker_client: W,
    task_id: TaskId,
    id: AttemptId,
    first_acked: OnceLock<Vec<u8>>,
}

impl<W: WorkerClient, T: Serialize> MessageSender<W, T> {
    pub fn new(worker_client: W, task_id: TaskId) -> Self {
        let attempt = Attempt {
            worker_client,
            task_id,
            id: AttemptId::random(),
            first_acked: OnceLock::new(),
        };
        Self { attempt: Arc::new(attempt), _marker: PhantomData }
    }

    pub async fn send(&self, message: T) -> anyhow::Result<()> {
        let message = bincode::serialize(&message)?;
        self.attempt.post(Stamp::Running(self.attempt.id), &message).await?;
        // Record the message only after the send is acknowledged. A cancelled or failed send
        // must not make `finish` replay a message that the reader never got.
        self.attempt.first_acked.get_or_init(|| message);
        Ok(())
    }

    // Every clone must have sent its last message first, because the reader drops a precompile
    // shard that arrives after the marker.
    pub async fn finish(self) -> anyhow::Result<()> {
        let Some(message) = self.attempt.first_acked.get() else {
            return Ok(());
        };
        // The completion marker replays an acknowledged message. A reader that predates stamps
        // decodes it as a `T` that it already saw. A reader with the duplicate filter drops it.
        self.attempt.post(Stamp::Completed(self.attempt.id), message).await
    }
}

impl<W: WorkerClient> Attempt<W> {
    async fn post(&self, stamp: Stamp, message: &[u8]) -> anyhow::Result<()> {
        self.worker_client.send_task_message(&self.task_id, stamp.encode(message)?).await
    }
}

#[derive(Serialize, Deserialize)]
struct CoreExecuteMetadata {
    num_deferred_proofs: usize,
    cycle_limit: Option<u64>,
    machine: SerializableRiscvMachine,
    #[serde(default)]
    stdin_private: bool,
}

pub struct CoreExecuteTaskRequest {
    pub elf: Artifact,
    pub stdin: Artifact,
    pub common_input: Artifact,
    pub execution_output: Artifact,
    pub num_deferred_proofs: usize,
    pub cycle_limit: Option<u64>,
    pub context: TaskContext,
    pub machine: Machine<SP1Field, RiscvAir<SP1Field>>,
    pub stdin_private: bool,
}

impl CoreExecuteTaskRequest {
    pub fn from_raw(request: RawTaskRequest) -> Result<Self, TaskError> {
        Self::from_raw_with_machine(request, Into::into)
    }

    pub(crate) fn from_raw_with_machine(
        request: RawTaskRequest,
        resolve_machine: impl FnOnce(SerializableRiscvMachine) -> Machine<SP1Field, RiscvAir<SP1Field>>,
    ) -> Result<Self, TaskError> {
        let RawTaskRequest { inputs, outputs, context } = request;
        let [elf, stdin, common_input, metadata] = inputs
            .try_into()
            .map_err(|e| TaskError::Fatal(anyhow::anyhow!("invalid task inputs: {e:?}")))?;
        let [execution_output] = outputs
            .try_into()
            .map_err(|e| TaskError::Fatal(anyhow::anyhow!("invalid task outputs: {e:?}")))?;
        let CoreExecuteMetadata { num_deferred_proofs, cycle_limit, machine, stdin_private } =
            serde_json::from_str(&metadata.to_id()).map_err(|e| {
                TaskError::Fatal(anyhow::anyhow!("failed to deserialize CoreExecuteMetadata: {e}"))
            })?;
        Ok(CoreExecuteTaskRequest {
            elf,
            stdin,
            common_input,
            execution_output,
            num_deferred_proofs,
            cycle_limit,
            context,
            machine: resolve_machine(machine),
            stdin_private,
        })
    }

    pub fn into_raw(self) -> Result<RawTaskRequest, TaskError> {
        let metadata = CoreExecuteMetadata {
            num_deferred_proofs: self.num_deferred_proofs,
            cycle_limit: self.cycle_limit,
            machine: self.machine.into(),
            stdin_private: self.stdin_private,
        };
        let metadata_str = serde_json::to_string(&metadata).map_err(|e| {
            TaskError::Fatal(anyhow::anyhow!("failed to serialize CoreExecuteMetadata: {e}"))
        })?;
        let metadata_artifact = Artifact::from(metadata_str);

        let inputs = vec![self.elf, self.stdin, self.common_input, metadata_artifact];
        let outputs = vec![self.execution_output];
        Ok(RawTaskRequest { inputs, outputs, context: self.context })
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub enum TraceData {
    /// A core record to be proven.
    Core(#[serde(with = "trace_bytes")] Vec<u8>),
    // Precompile data. Several `PrecompileArtifactSlice`s, and the type of precompile.
    Precompile(Vec<PrecompileArtifactSlice>, SyscallCode),
    /// Memory data.
    Memory(Box<GlobalMemoryShard>),
    /// In-memory-only fast path carrying a materialized [`sp1_jit::TraceChunk`] directly
    /// without bincode round-tripping. Never emitted on remote/serialized transports.
    #[serde(skip)]
    CoreChunk(Box<sp1_jit::TraceChunk>),
}

// The public TraceData enum and its wire format also serve remote workers. Keep the
// pre-traced record private and move its permit with it through the local artifact store.
#[derive(Clone, Serialize)]
pub(crate) enum ShardInput {
    Trace(TraceData),
    #[serde(skip)]
    Record(Box<sp1_core_executor::ExecutionRecord>, Arc<tokio::sync::OwnedSemaphorePermit>),
}

impl From<TraceData> for ShardInput {
    fn from(trace: TraceData) -> Self {
        Self::Trace(trace)
    }
}

impl ShardInput {
    async fn upload(self, client: &impl ArtifactClient, artifact: &Artifact) -> anyhow::Result<()> {
        match self {
            Self::Trace(trace) => client.upload_owned(artifact, trace).await,
            Self::Record(..) => client.upload_owned(artifact, self).await,
        }
    }

    pub(crate) async fn take(
        client: &impl ArtifactClient,
        artifact: &Artifact,
        is_execution: bool,
    ) -> anyhow::Result<Self> {
        if is_execution {
            if let Some((store, _)) = fused_store(client) {
                if let Some(record) = store.take_if_typed::<Self>(artifact).await {
                    return Ok(record);
                }
            }
        }
        client.take_or_download::<TraceData>(artifact).await.map(Self::Trace)
    }
}

// The producer and consumer must agree for the lifetime of an in-flight record.
pub(super) fn fused_store(
    client: &impl ArtifactClient,
) -> Option<(&sp1_prover_types::InMemoryArtifactClient, usize)> {
    let store = client.local_store()?;
    static SLOTS: OnceLock<usize> = OnceLock::new();
    let slots = *SLOTS.get_or_init(|| {
        let Some(raw) = std::env::var_os("SP1_WORKER_FUSED_TRACE_SLOTS") else {
            return 0;
        };
        match raw.to_str().and_then(|value| value.parse::<usize>().ok()) {
            Some(value) if value <= tokio::sync::Semaphore::MAX_PERMITS => value,
            _ => {
                tracing::warn!("Invalid SP1_WORKER_FUSED_TRACE_SLOTS, disabling fused tracing");
                0
            }
        }
    });
    (slots > 0).then_some((store, slots))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GlobalMemoryShard {
    pub final_state: FinalVmState,
    pub initialize_events: Vec<MemoryInitializeFinalizeEvent>,
    pub finalize_events: Vec<MemoryInitializeFinalizeEvent>,
    pub page_prot_initialize_events: Vec<PageProtInitializeFinalizeEvent>,
    pub page_prot_finalize_events: Vec<PageProtInitializeFinalizeEvent>,
    pub previous_init_addr: u64,
    pub previous_finalize_addr: u64,
    pub previous_init_page_idx: u64,
    pub previous_finalize_page_idx: u64,
    pub last_init_addr: u64,
    pub last_finalize_addr: u64,
    pub last_init_page_idx: u64,
    pub last_finalize_page_idx: u64,
}

pub struct ProveShardInput {
    pub elf: Vec<u8>,
    pub common_input: CommonProverInput,
    pub record: TraceData,
    pub opts: SP1CoreOpts,
}

#[derive(Clone, Serialize, Deserialize)]
pub struct CommonProverInput {
    pub vk: SP1VerifyingKey,
    pub mode: ProofMode,
    pub deferred_digest: [u32; DIGEST_SIZE],
    pub num_deferred_proofs: usize,
    pub nonce: [u32; PROOF_NONCE_NUM_WORDS],
}

pub struct SP1CoreExecutor<A: ArtifactClient, W: WorkerClient> {
    splicing_engine: Arc<SplicingEngine<A, W>>,
    global_memory_buffer_size: usize,
    elf: Artifact,
    stdin: Arc<SP1Stdin>,
    common_input: Artifact,
    opts: SP1CoreOpts,
    num_deferred_proofs: usize,
    context: TaskContext,
    sender: MessageSender<W, ProofData>,
    artifact_client: A,
    worker_client: W,
    gate: super::ProveShardGate<A, W>,
    minimal_executor_cache: Option<MinimalExecutorCache>,
    cycle_limit: Option<u64>,
    _machine: Machine<SP1Field, RiscvAir<SP1Field>>,
}

impl<A: ArtifactClient, W: WorkerClient> SP1CoreExecutor<A, W> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        splicing_engine: Arc<SplicingEngine<A, W>>,
        global_memory_buffer_size: usize,
        elf: Artifact,
        stdin: Arc<SP1Stdin>,
        common_input: Artifact,
        opts: SP1CoreOpts,
        num_deferred_proofs: usize,
        context: TaskContext,
        sender: MessageSender<W, ProofData>,
        artifact_client: A,
        worker_client: W,
        gate: super::ProveShardGate<A, W>,
        minimal_executor_cache: Option<MinimalExecutorCache>,
        cycle_limit: Option<u64>,
        _machine: Machine<SP1Field, RiscvAir<SP1Field>>,
    ) -> Self {
        Self {
            splicing_engine,
            global_memory_buffer_size,
            elf,
            stdin,
            common_input,
            opts,
            num_deferred_proofs,
            context,
            sender,
            artifact_client,
            worker_client,
            gate,
            minimal_executor_cache,
            cycle_limit,
            _machine,
        }
    }
}

impl<A, W> SP1CoreExecutor<A, W>
where
    A: ArtifactClient,
    W: WorkerClient,
{
    pub async fn execute(self) -> Result<ExecutionOutput, TaskError> {
        let elf_bytes = self.artifact_client.download_program(&self.elf).await?;
        let stdin = self.stdin.clone();
        let opts = self.opts.clone();

        let elf_digest: [u8; 32] = {
            use sha2::Digest;
            sha2::Sha256::digest(&elf_bytes).into()
        };
        let executor_key = super::MinimalExecutorKey {
            elf_digest,
            minimal_trace_chunk_threshold: opts.minimal_trace_chunk_threshold,
            memory_limit: opts.memory_limit,
            trace_chunk_slots: opts.trace_chunk_slots,
        };
        let (cached_program, cached_runner) = if let Some(cache) = &self.minimal_executor_cache {
            cache.take_for(executor_key).await
        } else {
            (None, None)
        };

        // Get the program from the elf (reusing cached disassembly on repeated proofs).
        let program = if let Some(program) = cached_program {
            program
        } else {
            Arc::new(Program::from(&elf_bytes).map_err(|e| {
                TaskError::Execution(ExecutionError::Other(format!(
                    "failed to dissassemble program: {}",
                    e
                )))
            })?)
        };

        // Initialize the touched addresses map.
        let (all_touched_addresses, all_touched_pages, global_memory_handler) =
            global_memory(self.global_memory_buffer_size);
        let (deferred_marker_tx, precompile_handler) = precompile_channel(&program, &opts);
        // Initialize the final vm state.
        let final_vm_state = FinalVmStateLock::new();
        let (final_state_tx, final_state_rx) = oneshot::channel::<FinalVmState>();

        // Create a join set in order to be able to cancel all tasks
        let mut join_set = JoinSet::<Result<(), TaskError>>::new();

        // Start the minimal executor.
        let (memory_tx, memory_rx) = oneshot::channel::<UnsafeMemory>();
        let (minimal_executor_tx, minimal_executor_rx) =
            oneshot::channel::<MinimalExecutorRunner>();
        let (output_tx, output_rx) = oneshot::channel::<ExecutionOutput>();
        // Create a channel to send the splicing handles to be awaited and their task_ids being
        // sent after being submitted to the splicing pipeline.
        let (splicing_submit_tx, mut splicing_submit_rx) = mpsc::unbounded_channel();
        let span = tracing::debug_span!("minimal executor");

        // Making the minimal executor blocks the rest of execution anyway, so we initialize it before spawning the rest of the tokio tasks.
        let mut minimal_executor = if let Some(minimal_executor) = cached_runner {
            tracing::info!("minimal executor cache hit");
            minimal_executor
        } else {
            MinimalExecutorRunner::new(
                program.clone(),
                false,
                Some(opts.minimal_trace_chunk_threshold),
                opts.memory_limit,
                opts.trace_chunk_slots,
            )
            .with_max_chunk_cycles(MINIMAL_TRACE_CHUNK_CYCLES)
        };
        join_set.spawn_blocking({
            let program = program.clone();
            let elf = self.elf.clone();
            let common_input_artifact = self.common_input.clone();
            let context = self.context.clone();
            let sender = self.sender.clone();
            let final_vm_state = final_vm_state.clone();
            let opts = opts.clone();
            let splicing_engine = self.splicing_engine.clone();

            move || {
                let _guard = span.enter();
                // Write input to the minimal executor.
                for buf in stdin.buffer.iter() {
                    minimal_executor.with_input(buf);
                }
                // Get the unsafe memory view of the minimal executor.
                let unsafe_memory = minimal_executor.unsafe_memory();
                // Send the unsafe memory view to the parent task.
                memory_tx
                    .send(unsafe_memory)
                    .map_err(|_| anyhow::anyhow!("failed to send unsafe memory"))?;
                tracing::debug!("Starting minimal executor");
                let now = std::time::Instant::now();
                let mut chunk_count = 0;
                while let Some(chunk) =
                    minimal_executor.try_execute_chunk().map_err(classify_chunk_error)?
                {
                    tracing::debug!(
                        trace_chunk = chunk_count,
                        "mem reads chunk size bytes {}, program is done?: {}",
                        chunk.num_mem_reads() * std::mem::size_of::<sp1_jit::MemValue>() as u64,
                        minimal_executor.is_done()
                    );

                    // Check the `end_clk` for cycle limit
                    if let Some(cycle_limit) = self.cycle_limit {
                        let last_clk = chunk.global_clk_end();
                        if last_clk > cycle_limit {
                            tracing::error!("Cycle limit exceeded: last_clk = {last_clk}, cycle_limit = {cycle_limit}");
                            return Err(TaskError::Execution(ExecutionError::ExceededCycleLimit(
                                cycle_limit,
                            )));
                        }
                    }

                    // Create a splicing task
                    let task = SplicingTask {
                        program: program.clone(),
                        chunk,
                        elf_artifact: elf.clone(),
                        common_input_artifact: common_input_artifact.clone(),
                        num_deferred_proofs: self.num_deferred_proofs,
                        all_touched_addresses: all_touched_addresses.clone(),
                        all_touched_pages: all_touched_pages.clone(),
                        final_vm_state: final_vm_state.clone(),
                        prove_shard_tx: sender.clone(),
                        context: context.clone(),
                        opts: opts.clone(),
                        deferred_marker_tx: deferred_marker_tx.clone(),
                    };

                    let splicing_handle = tracing::debug_span!("splicing", idx = chunk_count)
                        .in_scope(|| {
                            splicing_engine.blocking_submit(task).map_err(|e| {
                                anyhow::anyhow!("failed to submit splicing task: {}", e)
                            })
                        })?;
                    splicing_submit_tx
                        .send((chunk_count, splicing_handle))
                        .map_err(|e| disconnected("failed to send splicing handle", e))?;

                    chunk_count += 1;
                }
                let elapsed = now.elapsed().as_secs_f64();
                tracing::debug!(
                    "minimal Executor finished. elapsed: {}s, mhz: {}",
                    elapsed,
                    minimal_executor.global_clk() as f64 / (elapsed * 1e6)
                );

                if chunk_count == 0 {
                    return Err(TaskError::Fatal(anyhow::anyhow!(
                        "executor produced zero trace chunks in {elapsed:.3}s \
                         (global_clk={}, is_done={})",
                        minimal_executor.global_clk(),
                        minimal_executor.is_done(),
                    )));
                }
                // Get the output and send it to the output channel.
                let cycles = minimal_executor.global_clk();
                let public_value_stream = minimal_executor.public_values_stream().clone();

                let output = ExecutionOutput { cycles, public_value_stream };
                output_tx.send(output).map_err(|_| anyhow::anyhow!("failed to send output"))?;
                // Send the hints to the global memory handler.
                minimal_executor_tx
                    .send(minimal_executor)
                    .map_err(|_| disconnected("failed to send minimal executor", "receiver dropped"))?;
                Ok::<_, TaskError>(())
            }
        });

        let memory =
            memory_rx.await.map_err(|_| anyhow::anyhow!("failed to receive unsafe memory"))?;

        join_set.spawn({
            async move {
                let mut splicing_handles = FuturesUnordered::new();
                loop {
                    tokio::select! {
                        Some((chunk_count, splicing_handle)) = splicing_submit_rx.recv() => {
                            tracing::debug!(chunk_count = chunk_count, "Received splicing handle");
                            let handle = splicing_handle
                                .map(move |result| spliced_chunk(chunk_count, result));
                            splicing_handles.push(handle);
                        }
                        Some(result) = splicing_handles.next() => {
                            let chunk_count = result?;
                            tracing::debug!(chunk_count = chunk_count, "Splicing task finished");
                        }
                        else => {
                            tracing::debug!("No more splicing handles to receive");
                            break;
                        }
                    }
                }
                // Now that all the splicing tasks are finished, send the final vm state to the global memory handler.
                let final_state = final_vm_state.final_state_or_stopped()?;
                final_state_tx.send(final_state).map_err(|_| {
                    disconnected("failed to send final vm state", "receiver dropped")
                })?;
                Ok::<_, TaskError>(())
            }
            .instrument(tracing::debug_span!("wait for splicers"))
        });

        // Emit the global memory shards.
        join_set.spawn(
            {
                let artifact_client = self.artifact_client.clone();
                let worker_client = self.worker_client.clone();
                let gate = self.gate.clone();
                let num_deferred_proofs = self.num_deferred_proofs;
                let sender = self.sender.clone();
                let elf = self.elf.clone();
                let common_input = self.common_input.clone();
                let context = self.context.clone();
                let minimal_executor_cache =
                    self.minimal_executor_cache.clone().map(|c| (c, executor_key));

                async move {
                    global_memory_handler
                        .emit_global_memory_shards(
                            program,
                            final_state_rx,
                            minimal_executor_rx,
                            sender,
                            elf,
                            common_input,
                            context,
                            memory,
                            opts,
                            num_deferred_proofs,
                            artifact_client,
                            worker_client,
                            gate,
                            minimal_executor_cache,
                        )
                        .await?;
                    Ok::<_, TaskError>(())
                }
            }
            .instrument(tracing::debug_span!("emit global memory shards")),
        );

        // Emit the precompile shards.
        join_set.spawn({
            let artifact_client = self.artifact_client.clone();
            let worker_client = self.worker_client.clone();
            let gate = self.gate.clone();
            let sender = self.sender.clone();
            let elf = self.elf.clone();
            let common_input = self.common_input.clone();
            let context = self.context.clone();
            async move {
                precompile_handler
                    .emit_precompile_shards(
                        elf,
                        common_input,
                        sender,
                        artifact_client,
                        worker_client,
                        gate,
                        context,
                    )
                    .await?;
                Ok::<_, TaskError>(())
            }
            .instrument(tracing::debug_span!("emit precompile shards"))
        });

        // Wait for tasks to finish
        while let Some(result) = join_set.join_next().await {
            result.map_err(|e| TaskError::Fatal(e.into()))??;
        }

        let output = output_rx.await.map_err(|_| anyhow::anyhow!("failed to receive output"))?;

        Ok(output)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default)]
pub struct FinalVmState {
    pub registers: [MemoryRecord; 32],
    pub timestamp: u64,
    pub pc: u64,
    pub exit_code: u32,
    pub public_value_digest: [u32; PV_DIGEST_NUM_WORDS],
    pub proof_nonce: [u32; PROOF_NONCE_NUM_WORDS],
}

impl FinalVmState {
    pub fn new<'a, 'b, M: sp1_core_executor::ExecutionMode>(vm: &'a CoreVM<'b, M>) -> Self {
        let registers = *vm.registers();
        let timestamp = vm.clk();
        let pc = vm.pc();
        let exit_code = vm.exit_code();
        let public_value_digest = vm.public_value_digest;
        let proof_nonce = vm.proof_nonce;

        Self { registers, timestamp, pc, exit_code, public_value_digest, proof_nonce }
    }

    /// Create from a `GasEstimatingVMEnum`.
    pub fn from_gas_estimating_vm_enum(vm: &sp1_core_executor::GasEstimatingVMEnum<'_>) -> Self {
        Self {
            registers: vm.registers(),
            timestamp: vm.clk(),
            pc: vm.pc(),
            exit_code: vm.exit_code(),
            public_value_digest: vm.public_value_digest(),
            proof_nonce: vm.proof_nonce(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct FinalVmStateLock {
    inner: Arc<OnceLock<FinalVmState>>,
}

impl Default for FinalVmStateLock {
    fn default() -> Self {
        Self::new()
    }
}

impl FinalVmStateLock {
    pub fn new() -> Self {
        Self { inner: Arc::new(OnceLock::new()) }
    }

    pub fn set(&self, state: FinalVmState) -> Result<(), TaskError> {
        self.inner
            .set(state)
            .map_err(|_| TaskError::Fatal(anyhow::anyhow!("final vm state already set")))
    }

    pub fn get(&self) -> Option<&FinalVmState> {
        self.inner.get()
    }

    // The state is unset when the executor stopped before its last chunk. The executor reports
    // that cause itself, so a missing state must not fail the proof first.
    fn final_state_or_stopped(&self) -> Result<FinalVmState, TaskError> {
        self.get().copied().ok_or_else(|| {
            disconnected("final vm state not set", "the executor stopped before its last chunk")
        })
    }
}

pub struct SpawnProveOutput {
    pub deferred_message: Option<DeferredMessage>,
    pub proof_data: ProofData,
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn create_core_proving_task<A: ArtifactClient, W: WorkerClient>(
    elf_artifact: Artifact,
    common_input_artifact: Artifact,
    context: TaskContext,
    range: ShardRange,
    trace_data: impl Into<ShardInput>,
    worker_client: W,
    artifact_client: A,
    gate: &super::ProveShardGate<A, W>,
) -> Result<SpawnProveOutput, TaskError> {
    let record_artifact = artifact_client.create_artifact()?;

    // Reserve before upload; held across upload + submit + task completion.
    let shard_permit = gate.acquire(&record_artifact).await;

    // Make a deferred marker task. This is used for the worker to send
    // its deferred record back to the controller.
    let trace_data = trace_data.into();
    let deferred_message = match &trace_data {
        ShardInput::Trace(TraceData::Core(_) | TraceData::CoreChunk(_))
        | ShardInput::Record(..) => {
            let marker_task_id = worker_client
                .submit_task(
                    TaskType::MarkerDeferredRecord,
                    RawTaskRequest {
                        inputs: vec![],
                        outputs: vec![],
                        context: TaskContext {
                            proof_id: context.proof_id.clone(),
                            parent_id: None,
                            parent_context: None,
                            requester_id: context.requester_id.clone(),
                        },
                    },
                )
                .await?;
            let deferred_output_artifact = artifact_client.create_artifact()?;
            Some(DeferredMessage { task_id: marker_task_id, record: deferred_output_artifact })
        }
        ShardInput::Trace(TraceData::Memory(_) | TraceData::Precompile(_, _)) => None,
    };

    trace_data.upload(&artifact_client, &record_artifact).await?;

    // Allocate an artifact for the proof
    let proof_artifact = artifact_client.create_artifact()?;

    let request = ProveShardTaskRequest {
        elf: elf_artifact,
        common_input: common_input_artifact,
        record: record_artifact,
        output: proof_artifact.clone(),
        deferred_marker_task: deferred_message
            .as_ref()
            .map(|m| Artifact::from(m.task_id.to_string()))
            .unwrap_or(Artifact::from("dummy marker task".to_string())),
        deferred_output: deferred_message.as_ref().map(|m| m.record.clone()),
        context,
    };

    let task = request.into_raw()?;

    // Send the task to the worker.
    let task_id = worker_client.submit_task(TaskType::ProveShard, task).await?;

    gate.schedule_release(task_id.clone(), shard_permit);

    let proof_data = ProofData { task_id, range, proof: proof_artifact };
    Ok(SpawnProveOutput { deferred_message, proof_data })
}

// A failed splicer leaves its chunk's shards unsent, so the attempt must not complete.
fn spliced_chunk(
    chunk_count: usize,
    result: Result<Result<(), TaskError>, TaskJoinError>,
) -> Result<usize, TaskError> {
    match result {
        Ok(result) => result.map(|()| chunk_count),
        Err(e) => Err(TaskError::Fatal(anyhow::anyhow!("splicing task panicked: {e}"))),
    }
}

/// Classifies a chunk-execution failure for the task retry policy.
///
/// A monitor kill acts on one host-dependent RSS sample and an external SIGKILL on host
/// memory pressure — neither proves the program is over budget, so both are retryable
/// (the scheduler bounds attempts). Everything else, including the in-process
/// [`ExecutionError::TooMuchMemory`] budget check, is deterministic for the program and
/// fails the proof immediately.
fn classify_chunk_error(e: ExecutionError) -> TaskError {
    let err = anyhow::anyhow!("failed to execute chunk: {e}");
    match e {
        ExecutionError::KilledByMemoryMonitor(_) | ExecutionError::ChildKilled() => {
            TaskError::Retryable(err)
        }
        _ => TaskError::Fatal(err),
    }
}

// Bincode encodes byte buffers identically to Vec<u8>, but copies them in bulk.
mod trace_bytes {
    use serde::{de::Visitor, Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(bytes: &[u8], serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_bytes(bytes)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Vec<u8>, D::Error> {
        struct Bytes;
        impl<'de> Visitor<'de> for Bytes {
            type Value = Vec<u8>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a byte buffer")
            }

            fn visit_byte_buf<E: serde::de::Error>(self, bytes: Vec<u8>) -> Result<Vec<u8>, E> {
                Ok(bytes)
            }

            fn visit_bytes<E: serde::de::Error>(self, bytes: &[u8]) -> Result<Vec<u8>, E> {
                Ok(bytes.to_vec())
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(self, seq: A) -> Result<Vec<u8>, A::Error> {
                Vec::deserialize(serde::de::value::SeqAccessDeserializer::new(seq))
            }
        }
        deserializer.deserialize_byte_buf(Bytes)
    }

    #[cfg(test)]
    mod tests {
        use super::super::TraceData;
        use serde::{Deserialize, Serialize};

        #[test]
        fn preserves_core_trace_encoding() {
            #[derive(Serialize, Deserialize)]
            enum LegacyTraceData {
                Core(Vec<u8>),
            }
            for payload in [vec![], (0..=255).collect::<Vec<u8>>()] {
                let old = LegacyTraceData::Core(payload.clone());
                let new = TraceData::Core(payload.clone());
                let bytes = bincode::serialize(&new).unwrap();
                assert_eq!(bytes, bincode::serialize(&old).unwrap());
                let LegacyTraceData::Core(decoded) = bincode::deserialize(&bytes).unwrap();
                assert_eq!(decoded, payload);
                let TraceData::Core(decoded) = bincode::deserialize(&bytes).unwrap() else {
                    panic!("wrong trace variant");
                };
                assert_eq!(decoded, payload);
                let json = serde_json::to_string(&new).unwrap();
                assert_eq!(json, serde_json::to_string(&old).unwrap());
                let TraceData::Core(decoded) = serde_json::from_str(&json).unwrap() else {
                    panic!("wrong trace variant");
                };
                assert_eq!(decoded, payload);
            }
        }
    }
}

#[cfg(test)]
mod message_sender_tests {
    use sp1_prover_types::InMemoryArtifactClient;

    use super::*;
    use crate::worker::TrivialWorkerClient;

    // A copy of the message shape that readers decoded before stamps. The copy keeps the test
    // on the old shape if `ProofData` changes.
    #[derive(Serialize, Deserialize)]
    struct UnstampedProofData {
        task_id: TaskId,
        range: ShardRange,
        proof: Artifact,
    }

    fn proof_data(task_id: &str) -> ProofData {
        ProofData {
            task_id: TaskId::new(task_id),
            range: ShardRange::precompile(),
            proof: Artifact::from(task_id.to_string()),
        }
    }

    fn sent(payloads: &mut mpsc::UnboundedReceiver<Vec<u8>>) -> Vec<(ProofData, Stamp)> {
        std::iter::from_fn(|| payloads.try_recv().ok())
            .map(|payload| bincode::deserialize(&payload).unwrap())
            .collect()
    }

    #[tokio::test]
    async fn a_stamped_payload_reads_as_the_old_shape() {
        let worker_client = TrivialWorkerClient::new(1, InMemoryArtifactClient::new());
        let task_id = TaskId::new("core-execute");
        let mut payloads = worker_client.subscribe_task_messages(&task_id).await.unwrap();
        let message = proof_data("t1");

        MessageSender::new(worker_client, task_id).send(message.clone()).await.unwrap();
        let payload = payloads.try_recv().unwrap();

        let decoded: UnstampedProofData = bincode::deserialize(&payload).unwrap();
        assert_eq!(decoded.task_id, message.task_id);
        assert_eq!(decoded.range, message.range);
        assert_eq!(decoded.proof, message.proof);
        let stamp_len = bincode::serialized_size(&Stamp::Running(AttemptId::random())).unwrap();
        assert_eq!(payload.len() as u64, bincode::serialized_size(&decoded).unwrap() + stamp_len);
    }

    #[tokio::test]
    async fn finish_replays_an_acked_payload_as_the_marker() {
        let worker_client = TrivialWorkerClient::new(1, InMemoryArtifactClient::new());
        let task_id = TaskId::new("core-execute");
        let mut payloads = worker_client.subscribe_task_messages(&task_id).await.unwrap();
        let sender = MessageSender::new(worker_client.clone(), task_id.clone());

        sender.clone().send(proof_data("t1")).await.unwrap();
        sender.clone().send(proof_data("t2")).await.unwrap();
        sender.finish().await.unwrap();

        let [(first, first_stamp), (_, second_stamp), (marker, marker_stamp)] =
            sent(&mut payloads).try_into().unwrap();
        let Stamp::Running(attempt) = first_stamp else {
            panic!("a sent message was stamped {first_stamp:?}");
        };
        assert_eq!(second_stamp, Stamp::Running(attempt));
        assert_eq!(marker.task_id, first.task_id);
        assert_eq!(marker_stamp, Stamp::Completed(attempt));

        let rerun = MessageSender::new(worker_client, task_id);
        rerun.send(proof_data("t3")).await.unwrap();
        let [(_, rerun_stamp)] = sent(&mut payloads).try_into().unwrap();
        assert_ne!(rerun_stamp, Stamp::Running(attempt));
    }
}

#[cfg(test)]
mod final_vm_state_tests {
    use super::*;

    #[test]
    fn a_missing_final_state_is_retryable() {
        let lock = FinalVmStateLock::new();
        assert!(matches!(lock.final_state_or_stopped(), Err(TaskError::Retryable(_))));

        lock.set(FinalVmState { timestamp: 7, ..Default::default() }).unwrap();
        assert_eq!(lock.final_state_or_stopped().unwrap().timestamp, 7);
    }
}

#[cfg(test)]
mod spliced_chunk_tests {
    use super::*;

    #[test]
    fn a_failed_splicer_fails_the_attempt_with_its_own_class() {
        let retryable = TaskError::Retryable(anyhow::anyhow!("upload timed out"));
        let fatal = TaskError::Fatal(anyhow::anyhow!("final vm state already set"));

        assert!(matches!(spliced_chunk(3, Ok(Err(retryable))), Err(TaskError::Retryable(_))));
        assert!(matches!(spliced_chunk(3, Ok(Err(fatal))), Err(TaskError::Fatal(_))));
        assert!(matches!(spliced_chunk(3, Ok(Ok(()))), Ok(3)));
    }
}

#[cfg(test)]
mod classify_chunk_error_tests {
    use super::*;

    fn is_retryable(e: ExecutionError) -> bool {
        matches!(classify_chunk_error(e), TaskError::Retryable(_))
    }

    #[test]
    fn monitor_and_external_kills_are_retryable() {
        assert!(is_retryable(ExecutionError::KilledByMemoryMonitor(25600)));
        assert!(is_retryable(ExecutionError::ChildKilled()));
    }

    #[test]
    fn deterministic_errors_stay_fatal() {
        assert!(!is_retryable(ExecutionError::TooMuchMemory()));
        assert!(!is_retryable(ExecutionError::Other("boom".to_string())));
        assert!(!is_retryable(ExecutionError::Unimplemented()));
    }
}

#[cfg(test)]
mod shard_input_tests {
    use super::*;
    use sp1_prover_types::InMemoryArtifactClient;
    use tokio::sync::Semaphore;

    #[tokio::test]
    async fn probing_for_a_fused_record_preserves_a_typed_chunk() {
        let client = InMemoryArtifactClient::new();
        let artifact = client.create_artifact().unwrap();
        let chunk = sp1_jit::TraceChunk { pc_start: 128, ..Default::default() };
        let input = ShardInput::from(TraceData::CoreChunk(Box::new(chunk.clone())));
        input.upload(&client, &artifact).await.unwrap();

        assert!(client.take_if_typed::<ShardInput>(&artifact).await.is_none());
        let ShardInput::Trace(TraceData::CoreChunk(received)) =
            ShardInput::take(&client, &artifact, true).await.unwrap()
        else {
            panic!("expected the original typed chunk");
        };
        assert_eq!(*received, chunk);
    }

    #[tokio::test]
    async fn local_record_keeps_its_permit_until_consumed() {
        let client = InMemoryArtifactClient::new();
        let artifact = client.create_artifact().unwrap();
        let slots = Arc::new(Semaphore::new(1));
        let permit = slots.clone().acquire_owned().await.unwrap();
        let input = ShardInput::Record(Box::default(), Arc::new(permit));
        assert!(bincode::serialize(&input).is_err());

        input.upload(&client, &artifact).await.unwrap();
        assert_eq!(slots.available_permits(), 0);
        let record = client.take_if_typed::<ShardInput>(&artifact).await.unwrap();
        assert_eq!(slots.available_permits(), 0);
        drop(record);
        assert_eq!(slots.available_permits(), 1);
    }
}
