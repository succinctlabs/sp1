use std::{
    io::Write,
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

use anyhow::anyhow;
use sha2::{Digest, Sha256};
use slop_air::BaseAir;
use slop_futures::pipeline::{AsyncEngine, AsyncWorker, Pipeline, SubmitError, SubmitHandle};
use sp1_core_executor::{
    events::{PrecompileEvent, SyscallEvent},
    ExecutionRecord, Program, SP1CoreOpts, SplitOpts,
};
use sp1_core_machine::executor::trace_chunk;
use sp1_core_machine::riscv::RiscvAir;
use sp1_hypercube::{
    air::MachineAir,
    prover::{shape_from_record, CoreProofShape, ProverSemaphore, ProvingKey},
    Chip, InnerSC, Machine, MachineRecord, MachineVerifier, MachineVerifyingKey, SP1VerifyingKey,
};
use sp1_jit::TraceChunk;
use sp1_primitives::{SP1Field, SP1GlobalContext};
use sp1_prover_types::{
    await_scoped_vec, network_base_types::ProofMode, Artifact, ArtifactClient, ArtifactType,
};
use sp1_recursion_circuit::shard::RecursiveShardVerifier;
use sp1_recursion_compiler::{circuit::AsmConfig, config::InnerConfig};
use sp1_recursion_executor::RecursionProgram;
use tokio::sync::{OnceCell, Semaphore};
use tracing::Instrument;

use crate::{
    components::CoreSC,
    recursion::{normalize_program_from_input, recursive_verifier},
    shapes::{SP1NormalizeCache, SP1NormalizeInputShape, SP1RecursionProofShape},
    worker::{
        AirProverWorker, CommonProverInput, DeferredEvents, GlobalMemoryShard,
        PrecompileArtifactSlice, ProofId, ProverMetrics, RawTaskRequest, SP1RecursionProver,
        TaskContext, TaskError, TaskId, TaskMetadata, TraceData, WorkerClient,
    },
    SP1CircuitWitness, SP1ProverComponents,
};

pub struct SetupTask {
    pub id: TaskId,
    pub elf: Artifact,
    pub output: Artifact,
}

pub struct ProveShardTaskRequest {
    /// The elf artifact.
    pub elf: Artifact,
    /// The common input artifact.
    pub common_input: Artifact,
    /// The record artifact.
    pub record: Artifact,
    /// The traces output artifact.
    pub output: Artifact,
    /// The deferred marker task id.
    pub deferred_marker_task: Artifact,
    /// The deferred output artifact.
    pub deferred_output: Option<Artifact>,
    /// The task context.
    pub context: TaskContext,
}

impl ProveShardTaskRequest {
    pub fn from_raw(request: RawTaskRequest) -> Result<Self, TaskError> {
        let RawTaskRequest { inputs, outputs, context } = request;
        let elf = inputs[0].clone();
        let common_input = inputs[1].clone();
        let record = inputs[2].clone();
        let deferred_marker_task = inputs[3].clone();

        let output = outputs[0].clone();
        let deferred_output = outputs.get(1).cloned();

        Ok(ProveShardTaskRequest {
            elf,
            common_input,
            record,
            output,
            deferred_marker_task,
            deferred_output,
            context,
        })
    }

    pub fn into_raw(self) -> Result<RawTaskRequest, TaskError> {
        let ProveShardTaskRequest {
            elf,
            common_input,
            record,
            output,
            deferred_marker_task,
            deferred_output,
            context,
        } = self;

        let inputs = vec![elf, common_input, record, deferred_marker_task];
        let mut outputs = vec![output];
        outputs.extend(deferred_output);
        let raw_task_request = RawTaskRequest { inputs, outputs, context };
        Ok(raw_task_request)
    }

    // An earlier run finished if the proof exists and either the deferred
    // output exists or the record is gone. The controller deletes the deferred
    // output after it reads it. The worker deletes the record last.
    async fn prior_run_finished(&self, artifact_client: &impl ArtifactClient) -> bool {
        let proof_exists = artifact_client
            .exists(&self.output, ArtifactType::UnspecifiedArtifactType)
            .await
            .unwrap_or(false);
        if !proof_exists {
            return false;
        }
        let Some(deferred_output) = &self.deferred_output else {
            return true;
        };
        if artifact_client
            .exists(deferred_output, ArtifactType::UnspecifiedArtifactType)
            .await
            .unwrap_or(false)
        {
            return true;
        }
        // If the check fails, treat the record as present.
        !artifact_client
            .exists(&self.record, ArtifactType::UnspecifiedArtifactType)
            .await
            .unwrap_or(true)
    }
}

impl RawTaskRequest {
    // Returns success when this run failed but an earlier run finished the
    // shard. `recover_if_complete` fails for core shards because the
    // controller deletes their deferred output.
    pub async fn recover_prove_shard_if_complete(
        &self,
        result: Result<TaskMetadata, TaskError>,
        artifact_client: &impl ArtifactClient,
    ) -> Result<TaskMetadata, TaskError> {
        match result {
            Err(_)
                if ProveShardTaskRequest::from_raw(self.clone())?
                    .prior_run_finished(artifact_client)
                    .await =>
            {
                tracing::info!(
                    "task already completed by a prior execution; skipping re-execution"
                );
                Ok(TaskMetadata { gpu_ms: None })
            }
            other => other,
        }
    }
}

/// Generates traces and optionally deferred records for a core shard.
pub struct CoreProvingTask {
    /// The proof id.
    pub proof_id: ProofId,
    /// The elf artifact.
    pub elf: Artifact,
    /// The common input artifact.
    pub common_input: Artifact,
    /// The record artifact.
    pub record: Artifact,
    /// The traces output artifact.
    pub output: Artifact,
    /// The deferred marker task id.
    pub deferred_marker_task: Artifact,
    /// The deferred output artifact.
    pub deferred_output: Option<Artifact>,
    /// The metrics for the prover.
    pub metrics: ProverMetrics,
}

struct NormalizeProgramCompiler {
    cache: SP1NormalizeCache,
    recursive_verifier: RecursiveShardVerifier<SP1GlobalContext, RiscvAir<SP1Field>, InnerConfig>,
    reduce_shape: SP1RecursionProofShape,
    verifier: MachineVerifier<SP1GlobalContext, CoreSC>,
}

impl NormalizeProgramCompiler {
    pub fn new(
        cache: SP1NormalizeCache,
        recursive_verifier: RecursiveShardVerifier<
            SP1GlobalContext,
            RiscvAir<SP1Field>,
            InnerConfig,
        >,

        reduce_shape: SP1RecursionProofShape,
        machine_verifier: MachineVerifier<SP1GlobalContext, CoreSC>,
    ) -> Self {
        Self { cache, recursive_verifier, reduce_shape, verifier: machine_verifier }
    }

    pub fn machine(&self) -> &Machine<SP1Field, RiscvAir<SP1Field>> {
        self.verifier.machine()
    }

    pub fn get_program(
        &self,
        vk: SP1VerifyingKey,
        proof_shape: &CoreProofShape<SP1Field, RiscvAir<SP1Field>>,
    ) -> Arc<RecursionProgram<SP1Field>> {
        get_normalize_program(
            vk,
            &self.verifier,
            &self.recursive_verifier,
            proof_shape,
            &self.reduce_shape,
            Some(&self.cache),
        )
    }
}

pub fn get_normalize_program(
    vk: SP1VerifyingKey,
    verifier: &MachineVerifier<SP1GlobalContext, InnerSC<RiscvAir<SP1Field>>>,
    recursive_verifier: &RecursiveShardVerifier<SP1GlobalContext, RiscvAir<SP1Field>, AsmConfig>,
    proof_shape: &CoreProofShape<SP1Field, RiscvAir<SP1Field>>,
    reduce_shape: &SP1RecursionProofShape,
    cache: Option<&SP1NormalizeCache>,
) -> Arc<RecursionProgram<SP1Field>> {
    let shape = SP1NormalizeInputShape {
        proof_shapes: vec![proof_shape.clone()],
        max_log_row_count: verifier.max_log_row_count(),
        log_blowup: verifier.fri_config().log_blowup,
        log_stacking_height: verifier.log_stacking_height() as usize,
    };
    let compile = || {
        let input = shape.dummy_input(vk);
        let mut program = normalize_program_from_input(recursive_verifier, &input);
        program.shape = Some(reduce_shape.shape.clone());
        Arc::new(program)
    };
    match cache {
        Some(cache) => cache.get_or_compile(&shape, compile),
        None => compile(),
    }
}

/// Unified worker that combines tracing, core proving, and normalize proving.
pub struct CoreWorker<A, W, C: SP1ProverComponents> {
    normalize_program_compiler: Arc<NormalizeProgramCompiler>,
    opts: SP1CoreOpts,
    artifact_client: A,
    worker_client: W,
    core_prover: Arc<C::CoreProver>,
    recursion_prover: SP1RecursionProver<A, C>,
    permits: ProverSemaphore,
    /// Optional fixed PK cache shared across workers.
    pk: Option<CoreProvingKeyCache<C>>,
    last_setup: LastSetup<C>,
    verify_intermediates: bool,
    record_write_dir_and_frequency: Option<(String, usize)>,
    /// Bounds the shards that hold an execution record, from tracing to their core proof.
    record_slots: Arc<Semaphore>,
    retained_rows: Arc<RetainedRows>,
}

/// The trace cells that a shard keeps in host memory from its dependencies until it has the
/// device, for one record.
const RETAINED_CELLS: usize = 64 << 20;

/// The trace cells that shards keep from their dependencies until they have the device. The
/// workers share the room for them, so a proof of few shards keeps most of a shard's rows where a
/// long one keeps a part of each.
struct RetainedRows {
    cells: AtomicUsize,
    limit: usize,
}

/// What one shard holds of the [`RetainedRows`], which get it back when this is dropped.
struct RetainedCells {
    rows: Arc<RetainedRows>,
    held: AtomicUsize,
}

impl RetainedCells {
    fn new(rows: Arc<RetainedRows>) -> Self {
        Self { rows, held: AtomicUsize::new(0) }
    }

    fn has_room(&self, cells: usize) -> bool {
        self.rows.cells.load(Ordering::Relaxed) + cells <= self.rows.limit
    }

    fn take(&self, cells: usize) -> bool {
        if self.rows.cells.fetch_add(cells, Ordering::Relaxed) + cells > self.rows.limit {
            self.rows.cells.fetch_sub(cells, Ordering::Relaxed);
            return false;
        }
        self.held.fetch_add(cells, Ordering::Relaxed);
        true
    }
}

impl Drop for RetainedCells {
    fn drop(&mut self) {
        self.rows.cells.fetch_sub(*self.held.get_mut(), Ordering::Relaxed);
    }
}

impl<A, W, C: SP1ProverComponents> CoreWorker<A, W, C> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        normalize_program_compiler: Arc<NormalizeProgramCompiler>,
        opts: SP1CoreOpts,
        artifact_client: A,
        worker_client: W,
        core_prover: Arc<C::CoreProver>,
        recursion_prover: SP1RecursionProver<A, C>,
        permits: ProverSemaphore,
        pk: Option<CoreProvingKeyCache<C>>,
        last_setup: LastSetup<C>,
        verify_intermediates: bool,
        record_write_dir_and_frequency: Option<(String, usize)>,
        record_slots: Arc<Semaphore>,
        retained_rows: Arc<RetainedRows>,
    ) -> Self {
        Self {
            normalize_program_compiler,
            opts,
            artifact_client,
            worker_client,
            core_prover,
            recursion_prover,
            permits,
            pk,
            last_setup,
            verify_intermediates,
            record_write_dir_and_frequency,
            record_slots,
            retained_rows,
        }
    }

    fn machine(&self) -> &Machine<SP1Field, RiscvAir<SP1Field>> {
        self.normalize_program_compiler.machine()
    }
}

static SHARD_IDX: AtomicUsize = AtomicUsize::new(0);

impl<A, W, C> AsyncWorker<CoreProvingTask, Result<TaskMetadata, TaskError>> for CoreWorker<A, W, C>
where
    A: ArtifactClient,
    W: WorkerClient,
    C: SP1ProverComponents,
{
    async fn call(&self, input: CoreProvingTask) -> Result<TaskMetadata, TaskError> {
        // A record takes more memory than anything else a shard needs. The workers past this
        // limit trace nothing, but keep the others from waiting on a shard's normalize proof
        // before they start on the next record.
        let record_slot = self
            .record_slots
            .clone()
            .acquire_owned()
            .await
            .map_err(|e| TaskError::Fatal(e.into()))?;
        let record_slot = Arc::new(Mutex::new(Some(record_slot)));

        // === Phase 1: Tracing ===
        // Keep the record id for reclamation after the proof is uploaded (below).
        let record_artifact = input.record.clone();
        let metrics = input.metrics.clone();

        // On a re-delivery these inputs can be gone.
        // `recover_prove_shard_if_complete` handles that case.
        let (elf, common_input, record) = tokio::try_join!(
            self.artifact_client.download_program(&input.elf),
            self.artifact_client.download::<CommonProverInput>(&input.common_input),
            self.artifact_client.download::<TraceData>(&input.record),
        )?;

        if matches!(common_input.mode, ProofMode::Groth16 | ProofMode::Plonk) {
            self.recursion_prover.prepare_wrap();
        }

        if let Some((dir, _)) = self.record_write_dir_and_frequency.as_ref() {
            let dir = PathBuf::from(dir);
            let mut file = std::fs::File::create(dir.join("program.bin"))
                .expect("failed to create program.bin");
            file.write_all(&elf).expect("failed to write program.bin");
        }
        // Extract precompile artifacts before moving input
        let precompile_artifacts = if let TraceData::Precompile(ref artifacts, _) = record {
            Some(artifacts.clone())
        } else {
            None
        };

        let digest: [u8; 32] = Sha256::digest(&elf).into();
        let (cached_program, cached_pk) = self
            .last_setup
            .lock()
            .unwrap()
            .as_ref()
            .filter(|entry| entry.digest == digest && entry.vk == common_input.vk.vk)
            .map(|entry| (Some(entry.program.clone()), entry.pk.clone()))
            .unwrap_or_default();
        let span = tracing::debug_span!("into_record");
        let (program, mut record, deferred_record, is_precompile) = tokio::task::spawn_blocking({
            let artifact_client = self.artifact_client.clone();
            let opts = self.opts.clone();
            move || {
                let _guard = span.enter();
                {
                    let program = match cached_program {
                        Some(program) => program,
                        None => Arc::new(Program::from(&elf).map_err(|e| {
                            TaskError::Fatal(anyhow!("failed to disassemble program: {e}"))
                        })?),
                    };
                    let (record, deferred_record, is_precompile) = match record {
                        TraceData::Core(chunk_bytes) => {
                            let chunk: TraceChunk =
                                bincode::deserialize(&chunk_bytes).map_err(|e| {
                                    TaskError::Fatal(anyhow::anyhow!(
                                        "failed to deserialize chunk: {}",
                                        e
                                    ))
                                })?;
                            tracing::debug!(
                                "tracing chunk at clk range: {}..{}",
                                chunk.clk_start,
                                chunk.clk_end
                            );
                            // Size the event vectors for this trace. A short final shard can
                            // contain far fewer instructions than the configured maximum.
                            let cycles = chunk.clk_end.saturating_sub(chunk.clk_start)
                                / u64::from(sp1_core_executor::CLK_INC);
                            let reserve = cycles.min(opts.shard_size as u64) as usize >> 3;
                            let record = tracing::debug_span!("allocating record").in_scope(|| {
                                ExecutionRecord::new_preallocated(
                                    program.clone(),
                                    common_input.nonce,
                                    opts.global_dependencies_opt,
                                    reserve,
                                )
                            });
                            let (_, mut record, _) = trace_chunk::<SP1Field>(
                                program.clone(),
                                opts.clone(),
                                chunk,
                                common_input.nonce,
                                record,
                            )
                            .map_err(|e| {
                                TaskError::Fatal(anyhow::anyhow!("failed to trace chunk: {}", e))
                            })?;

                            let deferred_record = record.defer(&opts.retained_events_presets);

                            (record, Some(deferred_record), false)
                        }
                        TraceData::Memory(shard) => {
                            tracing::debug!("global memory shard");
                            let GlobalMemoryShard {
                                final_state,
                                initialize_events,
                                finalize_events,
                                page_prot_initialize_events,
                                page_prot_finalize_events,
                                previous_init_addr,
                                previous_finalize_addr,
                                previous_init_page_idx,
                                previous_finalize_page_idx,
                                last_init_addr,
                                last_finalize_addr,
                                last_init_page_idx,
                                last_finalize_page_idx,
                            } = *shard;
                            let mut record = ExecutionRecord::new(
                                program.clone(),
                                common_input.nonce,
                                opts.global_dependencies_opt,
                            );
                            record.global_memory_initialize_events = initialize_events;
                            record.global_memory_finalize_events = finalize_events;
                            record.global_page_prot_initialize_events = page_prot_initialize_events;
                            record.global_page_prot_finalize_events = page_prot_finalize_events;

                            let enable_untrusted_programs = program.enable_untrusted_programs;
                            let enable_trap_handler = program.trap_context.is_some() as u32;
                            let trap_context = program
                                .trap_context
                                .map_or([0, 0, 0], |addr| [addr, addr + 8, addr + 16]);
                            let untrusted_memory = program
                                .untrusted_memory
                                .map_or([0, 0], |(start, end)| [start, end]);

                            // Update the public values
                            record.public_values.update_finalized_state(
                                final_state.timestamp,
                                final_state.pc,
                                final_state.exit_code,
                                enable_untrusted_programs as u32,
                                enable_trap_handler,
                                trap_context,
                                untrusted_memory,
                                final_state.public_value_digest,
                                common_input.deferred_digest,
                                final_state.proof_nonce,
                            );
                            // Update previous init and finalize addresses and page indices from the
                            // oracle values received from the controller.
                            record.public_values.previous_init_addr = previous_init_addr;
                            record.public_values.previous_finalize_addr = previous_finalize_addr;
                            record.public_values.previous_init_page_idx = previous_init_page_idx;
                            record.public_values.previous_finalize_page_idx =
                                previous_finalize_page_idx;

                            // Update last init and finalize addresses and page indices from the
                            // events of the shard.
                            record.public_values.last_init_addr = last_init_addr;
                            record.public_values.last_finalize_addr = last_finalize_addr;
                            record.public_values.last_init_page_idx = last_init_page_idx;
                            record.public_values.last_finalize_page_idx = last_finalize_page_idx;

                            record.finalize_public_values::<SP1Field>(false);
                            (record, None, false)
                        }
                        TraceData::Precompile(artifacts, code) => {
                            tracing::debug!("precompile events: code {}", code);
                            let mut main_record = ExecutionRecord::new(
                                program.clone(),
                                common_input.nonce,
                                opts.global_dependencies_opt,
                            );

                            // [start, end)
                            let mut total_events = 0;
                            let mut indices = Vec::new();
                            for artifact_slice in artifacts.iter() {
                                let PrecompileArtifactSlice { start_idx, end_idx, .. } =
                                    artifact_slice;
                                indices.push(total_events);
                                total_events += end_idx - start_idx;
                            }

                            main_record
                                .precompile_events
                                .events
                                .insert(code, Vec::with_capacity(total_events));

                            // Download all artifacts at once.
                            let mut futures = Vec::new();
                            for artifact_slice in &artifacts {
                                let PrecompileArtifactSlice { artifact, .. } = artifact_slice;
                                let client = artifact_client.clone();
                                futures.push(async move {
                                    client
                                        .download::<Vec<(SyscallEvent, PrecompileEvent)>>(artifact)
                                        .await
                                });
                            }

                            // TODO: Better error handling here?
                            let results = futures::executor::block_on(await_scoped_vec(futures))
                                .map_err(|e| {
                                    TaskError::Fatal(anyhow::anyhow!(
                                        "failed to download precompile events: {}",
                                        e
                                    ))
                                })?;

                            for (i, events) in results.into_iter().enumerate() {
                                // TODO: unwrap
                                let events = events.unwrap();
                                let PrecompileArtifactSlice { start_idx, end_idx, .. } =
                                    artifacts[i];
                                main_record
                                    .precompile_events
                                    .events
                                    .get_mut(&code)
                                    .unwrap()
                                    .extend(
                                        events
                                            .into_iter()
                                            .skip(start_idx)
                                            .take(end_idx - start_idx),
                                    );
                            }

                            // Set the precompile shard's public values to the initialized state.
                            main_record.public_values.update_initialized_state(
                                program.pc_start_abs,
                                program.enable_untrusted_programs,
                                program.trap_context,
                                program.untrusted_memory,
                            );

                            (main_record, None, true)
                        }
                    };

                    Ok::<_, TaskError>((program, record, deferred_record, is_precompile))
                }
            }
        })
        .await
        .map_err(|e| TaskError::Fatal(e.into()))??;

        // Asynchronously upload the deferred record
        let deferred_upload_handle = deferred_record.map(|deferred_record| {
            let artifact_client = self.artifact_client.clone();
            let worker_client = self.worker_client.clone();
            let output_artifact =
                input.deferred_output.clone().expect("core shard must have a deferred output");
            let deferred_marker_task = TaskId::new(input.deferred_marker_task.clone().to_id());
            let opts = self.opts.clone();
            let program = program.clone();
            tokio::spawn(
                async move {
                    // SplitOpts::new() parses JSON and builds lookup tables - run in spawn_blocking
                    let program_len = program.instructions.len();
                    let enable_untrusted_programs = program.enable_untrusted_programs;
                    let split_opts = tokio::task::spawn_blocking(move || {
                        SplitOpts::new(&opts, program_len, enable_untrusted_programs)
                    })
                    .await
                    .map_err(|e| TaskError::Fatal(e.into()))?;
                    let deferred_data =
                        DeferredEvents::defer_record(deferred_record, &artifact_client, split_opts)
                            .await?;

                    artifact_client.upload(&output_artifact, &deferred_data).await?;
                    worker_client
                        .complete_task(
                            input.proof_id,
                            deferred_marker_task,
                            TaskMetadata::default(),
                        )
                        .await?;
                    Ok::<(), TaskError>(())
                }
                .instrument(tracing::debug_span!("deferred upload")),
            )
        });

        // Generate dependencies on the main record.
        let span = tracing::debug_span!("generate dependencies");
        let machine_clone = self.machine().clone();
        let retain_traces = cached_pk.is_some() && self.pk.is_none();
        let retained = RetainedCells::new(self.retained_rows.clone());
        let (record, host_traces, retained) = tokio::task::spawn_blocking(move || {
            let _guard = span.enter();
            let chips = machine_clone.chips();
            // RISC-V dependencies are byte multiplicities and global interactions. Only the global
            // chip reads what other chips add to the record: it counts their interactions. The
            // others read what the executor recorded, so they take the record together, each with
            // a table of its own. A chip merges a few million counts into its table on one core,
            // and the chips taking turns at that made up most of this stage.
            let waits = |chip: &Chip<SP1Field, RiscvAir<SP1Field>>| {
                matches!(*chip.air, RiscvAir::Global(_))
            };
            let outputs = std::thread::scope(|scope| {
                let handles = chips
                    .iter()
                    .map(|chip| {
                        let (record, retained) = (&record, &retained);
                        (!waits(chip)).then(|| {
                            scope.spawn(move || {
                                let mut output = ExecutionRecord::default();
                                // Reuse rows produced alongside their lookups, while the shards
                                // in flight have room for them in host memory. The rows go to
                                // the device once the shard is admitted.
                                let rows = (retain_traces
                                    && chip.included(record)
                                    && retained
                                        .has_room(chip.num_rows(record).unwrap() * chip.width()))
                                .then(|| chip.try_trace_with_dependencies(record, &mut output))
                                .flatten();
                                match rows {
                                    Some(rows) => {
                                        (output, Some(rows).filter(|r| retained.take(r.len())))
                                    }
                                    None => {
                                        chip.generate_dependencies(record, &mut output);
                                        (output, None)
                                    }
                                }
                            })
                        })
                    })
                    .collect::<Vec<_>>();
                handles
                    .into_iter()
                    .map(|handle| handle.map(|handle| handle.join().unwrap()))
                    .collect::<Vec<_>>()
            });
            // The byte and range AIRs read the completed table later, during trace generation.
            let mut host_traces = std::collections::BTreeMap::new();
            for (chip, output) in chips.iter().zip(outputs) {
                let mut output = match output {
                    Some((output, rows)) => {
                        if let Some(rows) = rows {
                            host_traces.insert(chip.name().to_owned(), rows);
                        }
                        output
                    }
                    None => {
                        // The table goes along instead of being rehashed.
                        let mut output = ExecutionRecord {
                            byte_lookups: std::mem::take(&mut record.byte_lookups),
                            ..Default::default()
                        };
                        chip.generate_dependencies(&record, &mut output);
                        output
                    }
                };
                record.append(&mut output);
            }
            (record, host_traces, retained)
        })
        .await
        .map_err(|e| TaskError::Fatal(e.into()))?;

        // Optionally dump the shard record and vk to disk for benchmarking/replay.
        if let Some((dir, frequency)) = self.record_write_dir_and_frequency.as_ref() {
            let idx = SHARD_IDX.fetch_add(1, Ordering::Relaxed);
            let path = std::path::PathBuf::from(&dir);
            std::fs::create_dir_all(&path).ok();

            if idx.is_multiple_of(*frequency) {
                let record_bytes = bincode::serialize(&record).expect("failed to serialize record");
                std::fs::write(path.join(format!("record_{idx:04}.bin")), &record_bytes)
                    .expect("failed to write record");

                if idx == 0 {
                    let vk_bytes =
                        bincode::serialize(&common_input.vk.vk).expect("failed to serialize vk");
                    std::fs::write(path.join("vk.bin"), &vk_bytes).expect("failed to write vk");
                }

                tracing::info!(
                    "Dumped shard {idx} record ({} bytes) and vk to {dir}",
                    record_bytes.len()
                );
            }
        }

        // If this is not a Core proof request, spawn a task to get the recursion program.
        let span = tracing::debug_span!("get recursion program");
        let recursion_program_handle = if common_input.mode != ProofMode::Core {
            let handle = tokio::task::spawn_blocking({
                let normalize_program_compiler = self.normalize_program_compiler.clone();
                let vk = common_input.vk.clone();
                let shape = shape_from_record(&normalize_program_compiler.verifier, &record)
                    .ok_or_else(|| {
                        TaskError::Fatal(anyhow::anyhow!("failed to get shape from record"))
                    })?;
                move || {
                    let _guard = span.enter();
                    normalize_program_compiler.get_program(vk, &shape)
                }
            });
            Some(handle)
        } else {
            None
        };

        // === Phase 2: Core Proving ===
        // The shard gives up its record once it has the device, and its slot with it.
        let permits = self.permits.clone().releasing(record_slot.clone());

        let (proof, permit) = if let Some(pk_cache) = &self.pk {
            let pk = pk_cache
                .get_or_init(|| async {
                    tracing::info!("Initializing fixed PK cache");
                    let (pk, _vk) = self
                        .core_prover
                        .setup(program.clone(), permits.clone())
                        .instrument(tracing::debug_span!("core setup"))
                        .await;
                    pk
                })
                .await;

            self.core_prover
                .prove_shard_with_pk(pk.clone(), record, permits)
                .instrument(tracing::debug_span!("core prove with pk"))
                .await
        } else if let Some(pk) = cached_pk {
            sp1_hypercube::prover::AirProver::prove_with_cached_setup(
                self.core_prover.as_ref(),
                program.clone(),
                pk,
                record,
                permits,
                host_traces,
            )
            .instrument(tracing::debug_span!("core prove with cached setup"))
            .await
        } else {
            let (_, proof, permit) = self
                .core_prover
                .setup_and_prove_shard(
                    program.clone(),
                    record,
                    Some(common_input.vk.vk.clone()),
                    permits,
                )
                .instrument(tracing::debug_span!("core setup and prove"))
                .await;
            (proof, permit)
        };
        // Release the permit and update the metrics
        let duration = permit.release();
        metrics.increment_permit_time(duration);
        record_slot.lock().unwrap().take();
        // The rows that the shard kept are on the device or gone.
        drop(retained);

        let verify = |proof| {
            let vk = common_input.vk.vk.clone();
            let compiler = self.normalize_program_compiler.clone();
            tokio::task::spawn_blocking(move || {
                let mut challenger = compiler.verifier.challenger();
                vk.observe_into(&mut challenger);
                compiler
                    .verifier
                    .verify_shard(&vk, &proof, &mut challenger)
                    .map_err(|e| TaskError::Retryable(anyhow!("shard verification failed: {e}")))?;
                Ok::<_, TaskError>(proof)
            })
            .instrument(tracing::debug_span!("verify shard"))
        };

        let output = input.output;
        if let Some(program_handle) = recursion_program_handle {
            let witness = SP1CircuitWitness::Core(self.recursion_prover.get_normalize_witness(
                &common_input,
                &proof,
                false,
                is_precompile,
            ));
            // The recursion executor can consume its witness while the host verifies the
            // same shard. The recursion prover waits for this result before producing output.
            let verification = self.verify_intermediates.then(|| {
                let task = verify(proof);
                tokio::spawn(async move {
                    task.await.map_err(|e| TaskError::Fatal(e.into()))?.map(drop)
                })
            });
            let program = program_handle.await.map_err(|e| TaskError::Fatal(e.into()))?;
            self.recursion_prover
                .submit_normalize(program, witness, output, metrics.clone(), verification)
                .instrument(tracing::debug_span!("normalize prove shard"))
                .await?
                .await
                .map_err(|e| TaskError::Fatal(e.into()))??;
        } else {
            let proof = if self.verify_intermediates {
                verify(proof).await.map_err(|e| TaskError::Fatal(e.into()))??
            } else {
                proof
            };
            self.artifact_client.upload(&output, proof).await?;
        }

        // Remove task reference for precompile artifacts only at successful completion
        if let Some(artifacts) = precompile_artifacts {
            for range in artifacts {
                let PrecompileArtifactSlice { artifact, start_idx, end_idx } = range;
                let _ = self
                    .artifact_client
                    .remove_ref(
                        &artifact,
                        ArtifactType::UnspecifiedArtifactType,
                        &format!("{}_{}", start_idx, end_idx),
                    )
                    .await;
            }
        }

        if let Some(deferred_upload_handle) = deferred_upload_handle {
            deferred_upload_handle.await.map_err(|e| TaskError::Fatal(e.into()))??;
        }

        // Reclaim the input record only after every output (`output` and the
        // deferred upload above) is durable. The re-run guard treats "record
        // gone" as "task fully complete", so the record must be deleted last.
        self.artifact_client
            .try_delete(&record_artifact, ArtifactType::UnspecifiedArtifactType)
            .await?;

        // Get the metadata
        let metadata = metrics.to_metadata();
        Ok(metadata)
    }
}

pub type CoreProvingKey<C> =
    ProvingKey<SP1GlobalContext, CoreSC, <C as SP1ProverComponents>::CoreProver>;

/// The Core Proving Key cache is initialized once and shared across all CoreAndNormalizeWorkers.
pub type CoreProvingKeyCache<C> = Arc<OnceCell<Arc<CoreProvingKey<C>>>>;

struct CachedSetup<C: SP1ProverComponents> {
    pk: Option<Arc<CoreProvingKey<C>>>,
    digest: [u8; 32],
    program: Arc<Program>,
    vk: MachineVerifyingKey<SP1GlobalContext>,
}

type LastSetup<C> = Arc<std::sync::Mutex<Option<CachedSetup<C>>>>;

/// Worker for handling setup tasks only.
pub struct CoreAndNormalizeWorker<A, C: SP1ProverComponents> {
    last_setup: LastSetup<C>,
    artifact_client: A,
    core_prover: Arc<C::CoreProver>,
    permits: ProverSemaphore,
    _marker: std::marker::PhantomData<C>,
}

impl<A, C: SP1ProverComponents> CoreAndNormalizeWorker<A, C> {
    pub fn new(
        artifact_client: A,
        core_prover: Arc<C::CoreProver>,
        permits: ProverSemaphore,
    ) -> Self {
        Self {
            artifact_client,
            core_prover,
            permits,
            last_setup: Default::default(),
            _marker: std::marker::PhantomData,
        }
    }
}

impl<A: ArtifactClient, C: SP1ProverComponents>
    AsyncWorker<SetupTask, Result<(TaskId, TaskMetadata), TaskError>>
    for CoreAndNormalizeWorker<A, C>
{
    async fn call(&self, input: SetupTask) -> Result<(TaskId, TaskMetadata), TaskError> {
        let SetupTask { id, elf, output } = input;

        let elf = self.artifact_client.download_program(&elf).await?;

        // The local controller uses a fresh artifact id for each request. Setup depends
        // only on the ELF and this worker's machine.
        let digest: [u8; 32] = Sha256::digest(&elf).into();
        let cached = self
            .last_setup
            .lock()
            .unwrap()
            .as_ref()
            .filter(|entry| entry.digest == digest)
            .map(|entry| entry.vk.clone());
        let vk = match cached {
            Some(vk) => vk,
            None => {
                let program = Arc::new(Program::from(&elf)?);
                let (pk, vk) = self.core_prover.setup(program.clone(), self.permits.clone()).await;
                let pk = self.permits.allows_concurrent_traces().then_some(pk);
                *self.last_setup.lock().unwrap() =
                    Some(CachedSetup { digest, program, pk, vk: vk.clone() });
                vk
            }
        };
        tracing::debug!("setup completed for task {}", id);

        // Upload the vk
        self.artifact_client.upload(&output, vk).await.expect("failed to upload vk");
        tracing::debug!("upload completed for artifact {}", output.to_id());

        // TODO: Add the busy time here.
        Ok((id, TaskMetadata::default()))
    }
}

pub type SetupEngine<A, P> = Arc<
    AsyncEngine<SetupTask, Result<(TaskId, TaskMetadata), TaskError>, CoreAndNormalizeWorker<A, P>>,
>;

/// Unified engine that handles both tracing and core proving in a single async task.
pub type SP1CoreEngine<A, W, C> =
    Arc<AsyncEngine<CoreProvingTask, Result<TaskMetadata, TaskError>, CoreWorker<A, W, C>>>;

pub type CoreProveSubmitHandle<A, W, C> = SubmitHandle<SP1CoreEngine<A, W, C>>;

pub type SetupSubmitHandle<A, C> = SubmitHandle<SetupEngine<A, C>>;

pub struct SP1CoreProver<A, W, C: SP1ProverComponents> {
    prove_shard_engine: SP1CoreEngine<A, W, C>,
    setup_engine: SetupEngine<A, C>,
}

impl<A: ArtifactClient, W: WorkerClient, C: SP1ProverComponents> Clone for SP1CoreProver<A, W, C> {
    fn clone(&self) -> Self {
        Self {
            prove_shard_engine: self.prove_shard_engine.clone(),
            setup_engine: self.setup_engine.clone(),
        }
    }
}

impl<A: ArtifactClient, W: WorkerClient, C: SP1ProverComponents> SP1CoreProver<A, W, C> {
    pub async fn submit_prove_shard(
        &self,
        task: RawTaskRequest,
    ) -> Result<CoreProveSubmitHandle<A, W, C>, TaskError> {
        let task = ProveShardTaskRequest::from_raw(task)?;
        let ProveShardTaskRequest {
            elf,
            common_input,
            record,
            output,
            deferred_marker_task,
            deferred_output,
            context,
        } = task;

        let metrics = ProverMetrics::new();
        let tracing_task = CoreProvingTask {
            proof_id: context.proof_id,
            elf,
            common_input,
            record,
            output,
            deferred_marker_task,
            deferred_output,
            metrics,
        };
        let handle = self.prove_shard_engine.submit(tracing_task).await?;
        Ok(handle)
    }

    pub async fn submit_setup(
        &self,
        task: SetupTask,
    ) -> Result<SetupSubmitHandle<A, C>, SubmitError> {
        self.setup_engine.submit(task).await
    }
}

/// Configuration for the core prover.
#[derive(Clone)]
pub struct SP1CoreProverConfig {
    /// The number of core workers (handles both tracing and proving).
    pub num_core_workers: usize,
    /// The number of shards that hold an execution record at once, from tracing to their core
    /// proof. With fewer than there are workers, the rest only normalize.
    pub num_record_slots: usize,
    /// The buffer size for the core engine.
    pub core_buffer_size: usize,
    /// The number of setup workers.
    pub num_setup_workers: usize,
    /// The buffer size for the setup.
    pub setup_buffer_size: usize,
    /// The size of the normalize program cache.
    pub normalize_program_cache_size: usize,
    /// Whether to use a fixed public key.
    pub use_fixed_pk: bool,
    /// Whether to verify intermediates.
    pub verify_intermediates: bool,
}

impl<A: ArtifactClient, W: WorkerClient, C: SP1ProverComponents> SP1CoreProver<A, W, C> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        config: SP1CoreProverConfig,
        opts: SP1CoreOpts,
        artifact_client: A,
        worker_client: W,
        air_prover: Arc<C::CoreProver>,
        permits: ProverSemaphore,
        recursion_prover: SP1RecursionProver<A, C>,
        machine: Machine<SP1Field, RiscvAir<SP1Field>>,
    ) -> Self {
        // Initialize the normalize program compiler
        let core_verifier = C::core_verifier(machine);

        let normalize_program_cache = SP1NormalizeCache::new(config.normalize_program_cache_size);

        let recursive_core_verifier =
            recursive_verifier::<SP1GlobalContext, _, InnerConfig>(core_verifier.shard_verifier());

        let reduce_shape = recursion_prover.reduce_shape().clone();
        let normalize_program_compiler = NormalizeProgramCompiler::new(
            normalize_program_cache,
            recursive_core_verifier,
            reduce_shape,
            core_verifier,
        );
        let normalize_program_compiler = Arc::new(normalize_program_compiler);

        // Create a shared fixed PK cache if enabled
        let pk_cache = if config.use_fixed_pk { Some(Arc::new(OnceCell::new())) } else { None };

        let record_write_dir = std::env::var("SP1_RECORD_WRITE_DIR").ok();
        let record_write_frequency =
            std::env::var("SP1_RECORD_WRITE_FREQUENCY").map_or(5, |v| v.parse().unwrap_or(5));
        let record_write_dir_and_frequency =
            record_write_dir.map(|dir| (dir, record_write_frequency));

        // Initialize the unified core engine (handles both tracing and proving)
        let last_setup = Arc::default();
        let record_slots = Arc::new(Semaphore::new(config.num_record_slots.max(1)));
        let retained_rows = Arc::new(RetainedRows {
            cells: AtomicUsize::new(0),
            limit: RETAINED_CELLS * config.num_record_slots.max(1),
        });
        let core_workers = (0..config.num_core_workers)
            .map(|_| {
                CoreWorker::new(
                    normalize_program_compiler.clone(),
                    opts.clone(),
                    artifact_client.clone(),
                    worker_client.clone(),
                    air_prover.clone(),
                    recursion_prover.clone(),
                    permits.clone(),
                    pk_cache.clone(),
                    Arc::clone(&last_setup),
                    config.verify_intermediates,
                    record_write_dir_and_frequency.clone(),
                    record_slots.clone(),
                    retained_rows.clone(),
                )
            })
            .collect::<Vec<_>>();
        let prove_shard_engine = Arc::new(AsyncEngine::new(core_workers, config.core_buffer_size));

        // Make the setup engine
        let setup_workers = (0..config.num_setup_workers)
            .map(|_| CoreAndNormalizeWorker {
                last_setup: Arc::clone(&last_setup),
                ..CoreAndNormalizeWorker::new(
                    artifact_client.clone(),
                    air_prover.clone(),
                    permits.clone(),
                )
            })
            .collect::<Vec<_>>();
        let setup_engine = Arc::new(AsyncEngine::new(setup_workers, config.setup_buffer_size));

        Self { prove_shard_engine, setup_engine }
    }
}

#[cfg(test)]
mod tests {
    use sp1_prover_types::{ArtifactClient, ArtifactType, InMemoryArtifactClient};

    use crate::worker::{
        ProofId, RawTaskRequest, RequesterId, TaskContext, TaskError, TaskMetadata,
    };

    use super::Artifact;

    fn ctx() -> TaskContext {
        TaskContext {
            proof_id: ProofId::new("test"),
            parent_id: None,
            parent_context: None,
            requester_id: RequesterId::new("test"),
        }
    }

    fn fatal() -> Result<TaskMetadata, TaskError> {
        Err(TaskError::Fatal(anyhow::anyhow!("missing input")))
    }

    async fn put(client: &InMemoryArtifactClient, name: &str) {
        client
            .upload_raw(
                &Artifact::from(name.to_string()),
                ArtifactType::UnspecifiedArtifactType,
                vec![1],
            )
            .await
            .unwrap();
    }

    async fn del(client: &InMemoryArtifactClient, name: &str) {
        client
            .delete(&Artifact::from(name.to_string()), ArtifactType::UnspecifiedArtifactType)
            .await
            .unwrap();
    }

    // The controller deletes a core shard's deferred output after it reads it.
    #[tokio::test]
    async fn a_core_shard_recovers_once_its_record_is_gone() {
        let client = InMemoryArtifactClient::new();
        let request = RawTaskRequest {
            inputs: ["elf", "common", "record", "marker"]
                .map(|n| Artifact::from(n.to_string()))
                .to_vec(),
            outputs: ["proof", "deferred"].map(|n| Artifact::from(n.to_string())).to_vec(),
            context: ctx(),
        };

        // Nothing uploaded.
        assert!(request.recover_prove_shard_if_complete(fatal(), &client).await.is_err());

        // Proof only. The deferred upload may have failed.
        put(&client, "record").await;
        put(&client, "proof").await;
        assert!(request.recover_prove_shard_if_complete(fatal(), &client).await.is_err());

        // Proof and deferred output.
        put(&client, "deferred").await;
        assert!(request.recover_prove_shard_if_complete(fatal(), &client).await.is_ok());

        // The controller deleted the deferred output. The record is still there.
        del(&client, "deferred").await;
        assert!(request.recover_prove_shard_if_complete(fatal(), &client).await.is_err());

        // The worker deleted the record, so the earlier run finished.
        del(&client, "record").await;
        assert!(request.recover_prove_shard_if_complete(fatal(), &client).await.is_ok());
    }

    // Precompile and memory shards have no deferred output.
    #[tokio::test]
    async fn a_precompile_shard_recovers_on_its_proof() {
        let client = InMemoryArtifactClient::new();
        let request = RawTaskRequest {
            inputs: ["elf", "common", "record", "marker"]
                .map(|n| Artifact::from(n.to_string()))
                .to_vec(),
            outputs: vec![Artifact::from("proof".to_string())],
            context: ctx(),
        };

        assert!(request.recover_prove_shard_if_complete(fatal(), &client).await.is_err());
        put(&client, "proof").await;
        assert!(request.recover_prove_shard_if_complete(fatal(), &client).await.is_ok());
    }
}
