mod compress;
mod core;
mod deferred;
mod gate;
mod global;
mod precompiles;
mod splicing;
mod vk_tree;

pub use compress::*;
pub use core::*;
pub use deferred::*;
pub use gate::*;
pub use global::*;
pub use precompiles::*;
pub use splicing::*;
pub use vk_tree::*;

use lru::LruCache;

use slop_algebra::PrimeField32;

use serde::{Deserialize, Serialize};
use sp1_core_executor::SP1CoreOpts;
use sp1_core_executor_runner::MinimalExecutorRunner;
use sp1_core_machine::{executor::ExecutionOutput, io::SP1Stdin};
use sp1_hypercube::{
    air::{PublicValues, ShardRange, PROOF_NONCE_NUM_WORDS},
    SP1PcsProofInner, SP1VerifyingKey, ShardProof,
};
use sp1_primitives::{io::SP1PublicValues, SP1GlobalContext};
use sp1_prover_types::{
    network_base_types::ProofMode, Artifact, ArtifactClient, ArtifactType, TaskStatus, TaskType,
};
use sp1_verifier::{ProofFromNetwork, SP1Proof};
use std::{
    borrow::Borrow,
    collections::{HashMap, HashSet, VecDeque},
    sync::Arc,
};
use tokio::{
    sync::{oneshot, Mutex},
    task::JoinSet,
};
use tracing::Instrument;

use crate::{
    verify::SP1Verifier,
    worker::{
        AttemptId, MessageReceiver, RawTaskRequest, Received, TaskContext, TaskError, TaskId,
        WorkerClient,
    },
    SP1_CIRCUIT_VERSION,
};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct MinimalExecutorKey {
    pub(crate) elf_digest: [u8; 32],
    pub(crate) minimal_trace_chunk_threshold: u64,
    pub(crate) memory_limit: u64,
    pub(crate) trace_chunk_slots: usize,
}

struct CachedMinimalExecutor {
    key: MinimalExecutorKey,
    program: Arc<sp1_core_executor::Program>,
    runner: Option<MinimalExecutorRunner>,
}

#[derive(Clone)]
pub struct MinimalExecutorCache(Arc<Mutex<Option<CachedMinimalExecutor>>>);

impl MinimalExecutorCache {
    pub fn empty() -> Self {
        Self(Arc::new(Mutex::new(None)))
    }

    pub(crate) async fn take_for(
        &self,
        key: MinimalExecutorKey,
    ) -> (Option<Arc<sp1_core_executor::Program>>, Option<MinimalExecutorRunner>) {
        let mut guard = self.0.lock().await;
        if let Some(entry) = guard.as_mut() {
            if entry.key == key {
                return (Some(entry.program.clone()), entry.runner.take());
            }
            if entry.key.elf_digest == key.elf_digest {
                let program = entry.program.clone();
                entry.runner = None;
                return (Some(program), None);
            }
            // Different ELF: drop stale runner immediately to avoid holding two runners in RAM.
            *guard = None;
        }
        (None, None)
    }

    pub(crate) async fn put_runner(
        &self,
        key: MinimalExecutorKey,
        program: Arc<sp1_core_executor::Program>,
        runner: MinimalExecutorRunner,
    ) {
        let mut guard = self.0.lock().await;
        *guard = Some(CachedMinimalExecutor { key, program, runner: Some(runner) });
    }
}

#[derive(Clone)]
pub struct SP1ControllerConfig {
    pub opts: SP1CoreOpts,
    pub num_splicing_workers: usize,
    pub splicing_buffer_size: usize,
    pub max_reduce_arity: usize,
    pub number_of_send_splice_workers_per_splice: usize,
    pub send_splice_input_buffer_size_per_splice: usize,
    pub use_fixed_pk: bool,
    pub global_memory_buffer_size: usize,
}

pub struct SP1Controller<A, W> {
    config: SP1ControllerConfig,
    setup_cache: Arc<Mutex<LruCache<Artifact, SP1VerifyingKey>>>,
    pub(crate) artifact_client: A,
    pub(crate) worker_client: W,
    pub(crate) verifier: SP1Verifier,
    minimal_executor_cache: Option<MinimalExecutorCache>,
}

impl<A, W> SP1Controller<A, W>
where
    A: ArtifactClient,
    W: WorkerClient,
{
    pub fn new(
        config: SP1ControllerConfig,
        artifact_client: A,
        worker_client: W,
        verifier: SP1Verifier,
    ) -> Self {
        let minimal_executor_cache = Some(MinimalExecutorCache::empty());

        Self {
            config,
            setup_cache: Arc::new(Mutex::new(LruCache::new(20.try_into().unwrap()))),
            artifact_client,
            worker_client,
            verifier,
            minimal_executor_cache,
        }
    }

    #[inline]
    pub const fn opts(&self) -> &SP1CoreOpts {
        &self.config.opts
    }

    #[inline]
    pub const fn max_reduce_arity(&self) -> usize {
        self.config.max_reduce_arity
    }

    #[inline]
    pub const fn global_memory_buffer_size(&self) -> usize {
        self.config.global_memory_buffer_size
    }

    pub fn initialize_splicing_engine(
        &self,
        gate: ProveShardGate<A, W>,
    ) -> Arc<SplicingEngine<A, W>> {
        // Bound both records under construction and queued in-memory artifacts across all
        // splicers. Zero slots preserves independent splicing and tracing.
        let fused_slots = core::fused_store(&self.artifact_client)
            .map(|(_, slots)| Arc::new(tokio::sync::Semaphore::new(slots)));
        let splicing_workers = (0..self.config.num_splicing_workers)
            .map(|_| {
                SplicingWorker::new(
                    self.artifact_client.clone(),
                    self.worker_client.clone(),
                    gate.clone(),
                    self.config.number_of_send_splice_workers_per_splice,
                    self.config.send_splice_input_buffer_size_per_splice,
                )
                .with_fused_slots(fused_slots.clone())
            })
            .collect();
        Arc::new(SplicingEngine::new(splicing_workers, self.config.splicing_buffer_size))
    }

    /// Runs the core executor and the deferred proof emitter for a `CoreExecute` task, and
    /// streams shard proofs on the task's message channel.
    ///
    /// If the execution output artifact already exists, an earlier delivery finished the task.
    /// This call then returns that output and does not execute again. A rerun, or a redelivery
    /// that overlaps the original, streams another set of shard proofs on the same channel. A
    /// run that succeeds sends a completion marker, and records the output after the marker.
    pub async fn execute(
        &self,
        task_id: TaskId,
        request: CoreExecuteTaskRequest,
    ) -> Result<ExecutionOutput, TaskError> {
        if let Some(output) =
            recorded_execution_output(&self.artifact_client, &task_id, &request.execution_output)
                .await?
        {
            return Ok(output);
        }

        let stdin_artifact_type =
            if request.stdin_private { ArtifactType::PrivateStdin } else { ArtifactType::Stdin };
        let stdin = self
            .artifact_client
            .download_with_type::<SP1Stdin>(&request.stdin, stdin_artifact_type)
            .await?;

        let deferred_proofs = stdin.proofs.iter().map(|(proof, _)| proof.clone());
        let deferred_inputs = DeferredInputs::new(deferred_proofs);

        // Per-proof backpressure gate; permit pool lives in the artifact store.
        let gate = ProveShardGate::new(
            self.artifact_client.clone(),
            self.worker_client.clone(),
            request.context.proof_id.clone(),
        )
        .await
        .map_err(TaskError::Fatal)?;

        let splicing_engine = self.initialize_splicing_engine(gate.clone());
        let proof_data_sender =
            MessageSender::<W, ProofData>::new(self.worker_client.clone(), task_id);
        let executor = SP1CoreExecutor::new(
            splicing_engine,
            self.global_memory_buffer_size(),
            request.elf,
            Arc::new(stdin),
            request.common_input.clone(),
            self.opts().clone(),
            request.num_deferred_proofs,
            request.context.clone(),
            proof_data_sender.clone(),
            self.artifact_client.clone(),
            self.worker_client.clone(),
            gate,
            self.minimal_executor_cache.clone(),
            request.cycle_limit,
            request.machine,
        );

        let mut join_set = JoinSet::<Result<(), TaskError>>::new();

        // Spawn the deferred proof emitter.
        {
            let deferred_sender = proof_data_sender.clone();
            let artifact_client = self.artifact_client.clone();
            let worker_client = self.worker_client.clone();
            let common_input_artifact = request.common_input.clone();
            let context = request.context.clone();
            join_set.spawn(async move {
                deferred_inputs
                    .emit_deferred_tasks(
                        common_input_artifact,
                        context,
                        deferred_sender,
                        artifact_client,
                        worker_client,
                    )
                    .await
            });
        }

        // Run the executor inline (not spawned — it uses self's executor cache).
        let output = executor.execute().await;

        // Wait for the deferred emitter to finish.
        while let Some(result) = join_set.join_next().await {
            result.map_err(|e| TaskError::Fatal(e.into()))??;
        }

        let output = output?;
        if let Some(limit) = request.cycle_limit {
            if limit > 0 && output.cycles > limit {
                return Err(TaskError::Fatal(anyhow::anyhow!(
                    "cycle limit exceeded: {} > {}",
                    output.cycles,
                    limit
                )));
            }
        }
        complete_and_record_output(
            &self.artifact_client,
            proof_data_sender,
            &request.execution_output,
            &output,
        )
        .await?;
        Ok(output)
    }

    pub async fn run(&self, request: RawTaskRequest) -> Result<ExecutionOutput, TaskError> {
        let RawTaskRequest { inputs, outputs, context } = request;
        let [output] = outputs.try_into().unwrap();
        let ControllerInputs { elf, stdin_artifact, mode, cycle_limit, proof_nonce, metadata } =
            ControllerInputs::try_from(inputs.as_slice())?;

        let stdin_download_handle = self
            .artifact_client
            .download_with_type::<SP1Stdin>(&stdin_artifact, metadata.stdin_artifact_type());

        let proof_nonce = match proof_nonce {
            Some(artifact) => self.artifact_client.download(&artifact).await?,
            None => [0u32; PROOF_NONCE_NUM_WORDS],
        };

        let vkey_download_handle = tokio::spawn({
            let artifact_client_clone = self.artifact_client.clone();
            let worker_client_clone = self.worker_client.clone();
            let elf_clone = elf.clone();
            let setup_cache = self.setup_cache.clone();
            let context = context.clone();
            async move {
                let mut lock = setup_cache.lock().await;
                let vkey = lock.get(&elf_clone).cloned();
                drop(lock);
                let vk = if let Some(vkey) = vkey {
                    tracing::debug!("setup cache hit");
                    vkey.clone()
                } else {
                    let vk_artifact = artifact_client_clone.create_artifact()?;
                    let setup_request = RawTaskRequest {
                        inputs: vec![elf_clone.clone()],
                        outputs: vec![vk_artifact.clone()],
                        context: context.clone(),
                    };

                    tracing::debug!("submitting setup task");
                    let setup_id =
                        worker_client_clone.submit_task(TaskType::SetupVkey, setup_request).await?;

                    let subscriber =
                        worker_client_clone.subscriber(context.proof_id.clone()).await?.per_task();
                    let status = subscriber
                        .wait_task(setup_id)
                        .instrument(tracing::debug_span!("setup task"))
                        .await
                        .map_err(|e| TaskError::Fatal(e.into()))?;
                    if status != TaskStatus::Succeeded {
                        return Err(TaskError::Fatal(anyhow::anyhow!("setup task failed")));
                    }
                    tracing::debug!("setup task succeeded");
                    let vk =
                        artifact_client_clone.download::<SP1VerifyingKey>(&vk_artifact).await?;
                    setup_cache.lock().await.put(elf_clone, vk.clone());
                    // The vk is now memory-cached for the lifetime of this worker;
                    let _ = artifact_client_clone
                        .try_delete(&vk_artifact, ArtifactType::UnspecifiedArtifactType)
                        .await;
                    vk
                };
                Ok(vk)
            }
            .instrument(tracing::debug_span!("setup vkey"))
        });

        let stdin: SP1Stdin = stdin_download_handle.await?;
        let vk = vkey_download_handle.await.map_err(|e| TaskError::Fatal(e.into()))??;

        let stdin = Arc::new(stdin);

        let deferred_proofs = stdin.proofs.iter().map(|(proof, _)| proof.clone());
        let deferred_inputs = DeferredInputs::new(deferred_proofs);

        let num_deferred_proofs = deferred_inputs.num_deferred_proofs();
        let deferred_digest = deferred_inputs.deferred_digest().map(|x| x.as_canonical_u32());
        let common_input = CommonProverInput {
            vk,
            mode,
            deferred_digest,
            num_deferred_proofs,
            nonce: proof_nonce,
        };
        let common_input_artifact = self.artifact_client.create_artifact()?;
        self.artifact_client.upload_owned(&common_input_artifact, common_input.clone()).await?;

        // Submit the executor as a CoreExecute task
        let execution_output_artifact = self.artifact_client.create_artifact()?;
        let executor_request = CoreExecuteTaskRequest {
            elf: elf.clone(),
            stdin: stdin_artifact.clone(),
            common_input: common_input_artifact.clone(),
            execution_output: execution_output_artifact.clone(),
            num_deferred_proofs,
            cycle_limit,
            context: context.clone(),
            // TODO: is this expensive?
            machine: self.verifier.core.machine().clone(),
            stdin_private: metadata.stdin_private,
        };
        let executor_task_id = self
            .worker_client
            .submit_task(TaskType::CoreExecute, executor_request.into_raw()?)
            .await?;

        let core_proof_rx = MessageReceiver::<ProofData>::new(
            self.worker_client.subscribe_task_messages(&executor_task_id).await?,
        );

        let mut join_set = JoinSet::<Result<(), TaskError>>::new();

        let mut core_proof_artifact = None;
        let mut compress_proof_artifact = None;
        let mut shrinkwrap_proof_artifact = None;
        let mut groth16_proof_artifact = None;
        let mut plonk_proof_artifact = None;

        let (compress_complete_tx, compress_complete_rx) = oneshot::channel();

        if mode == ProofMode::Core {
            core_proof_artifact = Some(self.artifact_client.create_artifact()?);
            join_set.spawn(collect_core_proofs(
                self.worker_client.clone(),
                self.artifact_client.clone(),
                core_proof_artifact.clone().unwrap(),
                context.clone(),
                core_proof_rx,
            ));
        } else {
            let mut tree = CompressTree::new(self.max_reduce_arity());
            let artifact_client = self.artifact_client.clone();
            let worker_client = self.worker_client.clone();
            let context = context.clone();
            compress_proof_artifact = Some(self.artifact_client.create_artifact()?);
            let compress_proof_artifact = compress_proof_artifact.clone().unwrap();
            join_set.spawn(
                async move {
                    tree.reduce_proofs(
                        context,
                        compress_proof_artifact.clone(),
                        core_proof_rx,
                        &artifact_client,
                        &worker_client,
                    )
                    .await?;
                    compress_complete_tx.send(()).unwrap();
                    Ok(())
                }
                .instrument(tracing::debug_span!("reduce")),
            );
        }

        match mode {
            ProofMode::Groth16 => {
                shrinkwrap_proof_artifact = Some(self.artifact_client.create_artifact()?);
                groth16_proof_artifact = Some(self.artifact_client.create_artifact()?);

                let shrinkwrap_task = RawTaskRequest {
                    inputs: vec![compress_proof_artifact.clone().unwrap()],
                    outputs: vec![shrinkwrap_proof_artifact.clone().unwrap()],
                    context: context.clone(),
                };

                let groth16_task = RawTaskRequest {
                    inputs: vec![shrinkwrap_proof_artifact.clone().unwrap()],
                    outputs: vec![groth16_proof_artifact.clone().unwrap()],
                    context: context.clone(),
                };

                let subscriber =
                    self.worker_client.subscriber(context.proof_id.clone()).await?.per_task();
                let worker_client = self.worker_client.clone();
                join_set.spawn(async move {
                    compression_completed(compress_complete_rx).await?;

                    let shrinkwrap_task_id =
                        worker_client.submit_task(TaskType::ShrinkWrap, shrinkwrap_task).await?;
                    subscriber.wait_task(shrinkwrap_task_id).await?;

                    let groth16_task_id =
                        worker_client.submit_task(TaskType::Groth16Wrap, groth16_task).await?;
                    subscriber.wait_task(groth16_task_id).await?;
                    Ok(())
                });
            }
            ProofMode::Plonk => {
                shrinkwrap_proof_artifact = Some(self.artifact_client.create_artifact()?);
                plonk_proof_artifact = Some(self.artifact_client.create_artifact()?);

                let shrinkwrap_task = RawTaskRequest {
                    inputs: vec![compress_proof_artifact.clone().unwrap()],
                    outputs: vec![shrinkwrap_proof_artifact.clone().unwrap()],
                    context: context.clone(),
                };
                let plonk_task = RawTaskRequest {
                    inputs: vec![shrinkwrap_proof_artifact.clone().unwrap()],
                    outputs: vec![plonk_proof_artifact.clone().unwrap()],
                    context: context.clone(),
                };

                let subscriber =
                    self.worker_client.subscriber(context.proof_id.clone()).await?.per_task();
                let worker_client = self.worker_client.clone();
                join_set.spawn(async move {
                    compression_completed(compress_complete_rx).await?;

                    let shrinkwrap_task_id =
                        worker_client.submit_task(TaskType::ShrinkWrap, shrinkwrap_task).await?;
                    subscriber.wait_task(shrinkwrap_task_id).await?;

                    let plonk_task_id =
                        worker_client.submit_task(TaskType::PlonkWrap, plonk_task).await?;
                    subscriber.wait_task(plonk_task_id).await?;
                    Ok(())
                });
            }
            _ => {}
        }

        // Spawn a task to wait for the executor CoreExecute task to complete
        {
            let subscriber =
                self.worker_client.subscriber(context.proof_id.clone()).await?.per_task();
            join_set.spawn(async move {
                let status = subscriber
                    .wait_task(executor_task_id)
                    .instrument(tracing::debug_span!("wait executor"))
                    .await?;
                if status != TaskStatus::Succeeded {
                    return Err(TaskError::Fatal(anyhow::anyhow!("CoreExecute task failed")));
                }
                Ok(())
            });
        }

        // Wait for all tasks to finish
        while let Some(result) = join_set.join_next().await {
            result.map_err(|e| TaskError::Fatal(e.into()))??;
        }

        // Download the execution output from the executor task's artifact
        let result: ExecutionOutput =
            self.artifact_client.download(&execution_output_artifact).await?;

        // Get the proof and wrap it if the mode is either groth16 or plonk.
        let inner_proof = match mode {
            ProofMode::Core => {
                let shard_proofs =
                    self.artifact_client.download(&core_proof_artifact.clone().unwrap()).await?;
                SP1Proof::Core(shard_proofs)
            }
            ProofMode::Compressed => {
                let proof = self
                    .artifact_client
                    .download(&compress_proof_artifact.clone().unwrap())
                    .await?;
                SP1Proof::Compressed(Box::new(proof))
            }
            ProofMode::Plonk => {
                let proof =
                    self.artifact_client.download(&plonk_proof_artifact.clone().unwrap()).await?;
                SP1Proof::Plonk(proof)
            }
            ProofMode::Groth16 => {
                let proof =
                    self.artifact_client.download(&groth16_proof_artifact.clone().unwrap()).await?;
                SP1Proof::Groth16(proof)
            }
            _ => unimplemented!("proof mode not supported: {:?}", mode),
        };

        // Pair with public values and version
        let public_values = SP1PublicValues::from(&result.public_value_stream);
        let proof = ProofFromNetwork {
            proof: inner_proof,
            public_values,
            sp1_version: SP1_CIRCUIT_VERSION.to_string(),
        };

        // Upload the proof
        self.artifact_client.upload_proof(&output, proof).await?;

        // Clean up artifacts
        let artifacts_to_cleanup = vec![
            Some(common_input_artifact),
            Some(stdin_artifact),
            Some(execution_output_artifact),
            core_proof_artifact,
            compress_proof_artifact,
            shrinkwrap_proof_artifact,
            groth16_proof_artifact,
            plonk_proof_artifact,
        ]
        .into_iter()
        .flatten()
        .collect::<Vec<_>>();

        self.artifact_client
            .delete_batch(&artifacts_to_cleanup, ArtifactType::UnspecifiedArtifactType)
            .await?;

        Ok(result)
    }
}

/// The output of a prior delivery of this task, if one already finished it.
///
/// The cluster delivers tasks at-least-once, and this artifact is uploaded last,
/// after every shard proof has been streamed — so its presence means re-executing
/// would stream a second set. A failed lookup re-executes rather than failing the
/// task: duplicates are recoverable, a lost proof is not.
async fn recorded_execution_output<A: ArtifactClient>(
    artifact_client: &A,
    task_id: &TaskId,
    execution_output: &Artifact,
) -> Result<Option<ExecutionOutput>, TaskError> {
    match artifact_client.exists(execution_output, ArtifactType::UnspecifiedArtifactType).await {
        Ok(true) => {
            tracing::info!(
                "CoreExecute task {} already completed by a prior delivery; \
                 returning recorded output without re-executing",
                task_id
            );
            Ok(Some(artifact_client.download::<ExecutionOutput>(execution_output).await?))
        }
        Ok(false) => Ok(None),
        Err(e) => {
            tracing::warn!(
                "failed to check for a prior execution output of task {}: {:?}; \
                 falling back to re-execution",
                task_id,
                e
            );
            Ok(None)
        }
    }
}

async fn complete_and_record_output<A: ArtifactClient, W: WorkerClient>(
    artifact_client: &A,
    proof_data_sender: MessageSender<W, ProofData>,
    execution_output: &Artifact,
    output: &ExecutionOutput,
) -> Result<(), TaskError> {
    // A redelivery that finds the recorded output returns early and sends nothing, so the
    // output must not exist before the completion marker is sent.
    proof_data_sender.finish().await?;
    artifact_client.upload(execution_output, output).await?;
    Ok(())
}

/// The shard proofs streamed for one proof, with duplicates dropped.
///
/// One stream can carry several attempts of `CoreExecute`. A retryable failure reruns it under
/// the same task id, and a redelivery can run alongside the original. The consumers assume one
/// proof per range, so the stream yields a ranged shard the first time its range arrives.
///
/// All precompile shards share the range `ShardRange::precompile()`, so the range cannot tell
/// two attempts apart. Each attempt also packs the precompile events differently, so the sets of
/// two attempts cannot be mixed. The stream holds precompile shards per attempt. It yields the
/// set of the first attempt whose completion marker arrives, and drops every other precompile
/// shard. A sender that predates attempt stamps sends no marker. Its set is yielded when the
/// stream ends, unless a stamped attempt completed. Two overlapping attempts from such a sender
/// still get mixed. The stream fails if it ends while only stamped attempts that never completed
/// hold precompile shards.
///
/// A stamped attempt that succeeds ends with its completion marker. A stream that ends with no
/// marker and no unstamped message was cut short, so the stream fails. A stream cut short after
/// an unstamped message cannot be told from a complete one.
///
/// Holding a set delays the reductions of its shards until the attempt completes. Releasing the
/// set earlier could put a failed attempt's shards in the tree, where they cannot be taken out.
struct ShardStream {
    rx: MessageReceiver<ProofData>,
    task_ids: HashSet<TaskId>,
    ranges: HashSet<ShardRange>,
    precompiles: Precompiles,
    ready: VecDeque<ProofData>,
}

enum Precompiles {
    Held(HeldPrecompiles),
    // An attempt completed or the stream ended. Later precompile shards are dropped.
    Settled,
}

#[derive(Default)]
struct HeldPrecompiles {
    stamped: HashMap<AttemptId, Vec<ProofData>>,
    // From senders that predate stamps.
    unstamped: Vec<ProofData>,
    // Set by any unstamped message, precompile or not.
    unstamped_seen: bool,
}

impl HeldPrecompiles {
    // The stream ended and no attempt completed.
    fn settle_at_end(self) -> Result<Vec<ProofData>, TaskError> {
        // The consumers would otherwise take a prefix for the whole proof, or wait forever on an
        // empty stream.
        if !self.unstamped_seen {
            return Err(TaskError::Fatal(anyhow::anyhow!(
                "core proof stream ended before an attempt completed"
            )));
        }
        if !self.stamped.is_empty() {
            // A proof without its precompile shards fails only at the final reduce or in the
            // verifier, with an error that hides this cause.
            if self.unstamped.is_empty() {
                return Err(TaskError::Fatal(anyhow::anyhow!(
                    "core proof stream ended before an attempt with precompile shards completed"
                )));
            }
            tracing::warn!(
                "dropping the precompile shards of {} attempt(s) that never completed",
                self.stamped.len()
            );
        }
        Ok(self.unstamped)
    }
}

impl ShardStream {
    fn new(rx: MessageReceiver<ProofData>) -> Self {
        Self {
            rx,
            task_ids: HashSet::new(),
            ranges: HashSet::new(),
            precompiles: Precompiles::Held(HeldPrecompiles::default()),
            ready: VecDeque::new(),
        }
    }

    async fn next(&mut self) -> Result<Option<ProofData>, TaskError> {
        loop {
            if let Some(proof_data) = self.ready.pop_front() {
                return Ok(Some(proof_data));
            }
            let received = self.rx.recv_stamped().await.map_err(|e| {
                TaskError::Fatal(anyhow::anyhow!("failed to decode a core proof message: {e}"))
            })?;
            let Some(received) = received else {
                let precompiles = std::mem::replace(&mut self.precompiles, Precompiles::Settled);
                if let Precompiles::Held(held) = precompiles {
                    self.ready.extend(held.settle_at_end()?);
                }
                // A successful execution streams at least one ranged shard, so a stream with
                // none lost messages.
                if self.ranges.is_empty() {
                    return Err(TaskError::Fatal(anyhow::anyhow!(
                        "core proof stream ended without a core shard"
                    )));
                }
                return Ok(self.ready.pop_front());
            };
            let (proof_data, attempt) = match received {
                Received::Message { message, attempt } => (message, attempt),
                Received::Completed(attempt) => {
                    let precompiles =
                        std::mem::replace(&mut self.precompiles, Precompiles::Settled);
                    if let Precompiles::Held(mut held) = precompiles {
                        self.ready.extend(held.stamped.remove(&attempt).unwrap_or_default());
                    }
                    continue;
                }
            };
            if let (None, Precompiles::Held(held)) = (attempt, &mut self.precompiles) {
                held.unstamped_seen = true;
            }
            // The sender retries a send that the coordinator may already hold, so one message
            // can arrive twice.
            if !self.task_ids.insert(proof_data.task_id.clone()) {
                tracing::warn!("skipping duplicate proof message for task {}", proof_data.task_id);
                continue;
            }
            if proof_data.range == ShardRange::precompile() {
                if let Precompiles::Held(held) = &mut self.precompiles {
                    match attempt {
                        Some(attempt) => held.stamped.entry(attempt).or_default().push(proof_data),
                        None => held.unstamped.push(proof_data),
                    }
                }
                continue;
            }
            if !self.ranges.insert(proof_data.range) {
                tracing::warn!(
                    "skipping duplicate proof for range {:?} (task {})",
                    proof_data.range,
                    proof_data.task_id
                );
                continue;
            }
            return Ok(Some(proof_data));
        }
    }
}

// The sender is dropped when the reduction fails. The reduction reports that cause itself, so
// the task that waits on it must not fail the proof first.
async fn compression_completed(completed: oneshot::Receiver<()>) -> Result<(), TaskError> {
    completed.await.map_err(|e| splicing::disconnected("compression did not complete", e))
}

async fn collect_core_proofs(
    worker_client: impl WorkerClient,
    artifact_client: impl ArtifactClient,
    result_artifact: Artifact,
    context: TaskContext,
    core_proof_rx: MessageReceiver<ProofData>,
) -> Result<(), TaskError> {
    let subscriber = worker_client.subscriber(context.proof_id.clone()).await?.per_task();
    let mut shard_proofs = Vec::new();
    // Here a duplicate lands in the core proof itself, which the verifier rejects.
    let mut shards = ShardStream::new(core_proof_rx);
    while let Some(ProofData { task_id, proof, .. }) = shards.next().await? {
        let status = subscriber.wait_task(task_id.clone()).await?;
        if status != TaskStatus::Succeeded {
            tracing::error!("core proof task failed: {:?}", task_id);
            return Err(TaskError::Fatal(anyhow::anyhow!("core proof task failed: {:?}", task_id)));
        }
        let proof = artifact_client
            .download::<ShardProof<SP1GlobalContext, SP1PcsProofInner>>(&proof)
            .await?;
        shard_proofs.push(proof);
    }
    let range = |shard_proof: &ShardProof<SP1GlobalContext, SP1PcsProofInner>| {
        let public_values: &PublicValues<[_; 4], [_; 3], [_; 4], _> =
            shard_proof.public_values.as_slice().borrow();
        public_values.range()
    };
    shard_proofs.sort_by_key(range);
    check_shard_chain(&shard_proofs.iter().map(range).collect::<Vec<_>>())?;

    artifact_client.upload(&result_artifact, shard_proofs).await?;

    Ok(())
}

// Two attempts that cut their shards at different places stream ranges that overlap, and exact
// range dedup lets both through. The verifier requires each shard to start where the previous
// one ends, so such a proof must not be reported as complete.
fn check_shard_chain(sorted: &[ShardRange]) -> Result<(), TaskError> {
    for pair in sorted.windows(2) {
        if pair[0].end() != pair[1].start() {
            return Err(TaskError::Fatal(anyhow::anyhow!(
                "core shards are not contiguous: {:?} is followed by {:?}",
                pair[0],
                pair[1]
            )));
        }
    }
    Ok(())
}

#[derive(Clone)]
pub struct ControllerInputs {
    pub elf: Artifact,
    pub stdin_artifact: Artifact,
    pub mode: ProofMode,
    pub cycle_limit: Option<u64>,
    pub proof_nonce: Option<Artifact>,
    pub metadata: ControllerInputMetadata,
}

impl TryFrom<&[String]> for ControllerInputs {
    type Error = TaskError;

    fn try_from(inputs: &[String]) -> Result<Self, Self::Error> {
        let inputs = inputs.iter().map(|x| Artifact(x.clone())).collect::<Vec<_>>();
        Self::try_from(inputs.as_slice())
    }
}

impl TryFrom<&[Artifact]> for ControllerInputs {
    type Error = TaskError;

    fn try_from(inputs: &[Artifact]) -> Result<Self, Self::Error> {
        #[allow(clippy::get_first)]
        let elf = inputs.get(0).cloned().ok_or_else(|| {
            TaskError::Fatal(anyhow::anyhow!("ControllerInputs inputs[0] (elf) is required"))
        })?;
        let stdin_artifact = inputs.get(1).cloned().ok_or_else(|| {
            TaskError::Fatal(anyhow::anyhow!("ControllerInputs inputs[1] (stdin) is required"))
        })?;
        let mode = {
            let input = inputs.get(2).cloned().ok_or_else(|| {
                TaskError::Fatal(anyhow::anyhow!("ControllerInputs inputs[2] (mode) is required"))
            })?;
            let parsed = input.to_id().parse::<i32>().map_err(|e| TaskError::Fatal(e.into()))?;
            ProofMode::try_from(parsed).map_err(|e| TaskError::Fatal(e.into()))?
        };
        let cycle_limit = inputs.get(3).and_then(|a| a.clone().to_id().parse::<u64>().ok());
        let proof_nonce = match inputs.get(4) {
            Some(Artifact(s)) if !s.is_empty() => Some(Artifact(s.clone())),
            _ => None,
        };
        let metadata = match inputs.get(5) {
            Some(Artifact(s)) if !s.is_empty() => serde_json::from_str(s),
            _ => Ok(Default::default()),
        }
        .map_err(|e| {
            TaskError::Fatal(anyhow::anyhow!(
                "failed to deserialize ControllerTaskMetadata from inputs[5]: {e}"
            ))
        })?;
        Ok(Self { elf, stdin_artifact, mode, cycle_limit, proof_nonce, metadata })
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ControllerInputMetadata {
    #[serde(default)]
    pub stdin_private: bool,
    // TODO: Consider moving cycle_limit and other fields in here in the future
}

impl ControllerInputMetadata {
    pub fn stdin_artifact_type(&self) -> ArtifactType {
        if self.stdin_private {
            ArtifactType::PrivateStdin
        } else {
            ArtifactType::Stdin
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::worker::{
        test_utils::{completion, stamped},
        TrivialWorkerClient,
    };
    use futures::FutureExt;
    use sp1_prover_types::InMemoryArtifactClient;
    use tokio::sync::mpsc;

    #[tokio::test]
    async fn a_first_delivery_executes() {
        let artifact_client = InMemoryArtifactClient::new();
        let execution_output = artifact_client.create_artifact().unwrap();

        let recorded =
            recorded_execution_output(&artifact_client, &TaskId::new("t1"), &execution_output)
                .await
                .unwrap();

        assert!(recorded.is_none());
    }

    #[tokio::test]
    async fn a_redelivery_returns_the_recorded_output() {
        let artifact_client = InMemoryArtifactClient::new();
        let execution_output = artifact_client.create_artifact().unwrap();
        // Uploaded last by the run that finished, after every shard proof was streamed.
        artifact_client
            .upload(&execution_output, ExecutionOutput { public_value_stream: vec![7], cycles: 42 })
            .await
            .unwrap();

        let recorded =
            recorded_execution_output(&artifact_client, &TaskId::new("t1"), &execution_output)
                .await
                .unwrap()
                .expect("a finished delivery's output was not reused");

        assert_eq!(recorded.cycles, 42);
    }

    fn proof_data(task_id: &str, range: ShardRange) -> ProofData {
        ProofData {
            task_id: TaskId::new(task_id),
            range,
            proof: Artifact::from(task_id.to_string()),
        }
    }

    fn shard(timestamp: u64) -> ShardRange {
        ShardRange { timestamp_range: (timestamp, timestamp + 1), ..Default::default() }
    }

    #[tokio::test]
    async fn the_output_is_not_recorded_unless_the_marker_was_sent() {
        let artifact_client = InMemoryArtifactClient::new();
        let execution_output = artifact_client.create_artifact().unwrap();
        let worker_client = TrivialWorkerClient::new(1, artifact_client.clone());
        let task_id = TaskId::new("core-execute");
        let messages = worker_client.subscribe_task_messages(&task_id).await.unwrap();
        let sender = MessageSender::new(worker_client, task_id.clone());
        sender.send(proof_data("t1", shard(1))).await.unwrap();
        // The trivial client rejects a send once the subscriber is gone.
        drop(messages);

        let output = ExecutionOutput { public_value_stream: vec![7], cycles: 42 };
        complete_and_record_output(&artifact_client, sender, &execution_output, &output)
            .await
            .expect_err("the marker was not sent before recording the output");

        let recorded =
            recorded_execution_output(&artifact_client, &task_id, &execution_output).await.unwrap();
        assert!(recorded.is_none());
    }

    fn unstamped(proof_data: &ProofData) -> Vec<u8> {
        bincode::serialize(proof_data).unwrap()
    }

    fn shard_stream() -> (mpsc::UnboundedSender<Vec<u8>>, ShardStream) {
        let (tx, rx) = mpsc::unbounded_channel();
        (tx, ShardStream::new(MessageReceiver::new(rx)))
    }

    async fn yielded(mut shards: ShardStream) -> Vec<String> {
        let mut task_ids = Vec::new();
        while let Some(proof_data) = shards.next().await.unwrap() {
            task_ids.push(proof_data.task_id.to_string());
        }
        task_ids
    }

    type Case = (&'static str, Vec<Vec<u8>>, &'static [&'static str]);

    async fn yielded_from(payloads: Vec<Vec<u8>>) -> Vec<String> {
        let (tx, shards) = shard_stream();
        for payload in payloads {
            tx.send(payload).unwrap();
        }
        drop(tx);
        yielded(shards).await
    }

    #[tokio::test]
    async fn each_range_is_yielded_once() {
        let cases: [Case; 3] = [
            (
                "distinct shards pass through",
                vec![
                    stamped(&proof_data("t1", shard(1)), 1),
                    stamped(&proof_data("t2", shard(2)), 1),
                    completion(&proof_data("t1", shard(1)), 1),
                ],
                &["t1", "t2"],
            ),
            // Re-execution proves the same range under a new task id, so the range
            // identifies the shard.
            (
                "a re-executed shard is dropped",
                vec![
                    stamped(&proof_data("t1", shard(1)), 1),
                    stamped(&proof_data("t2", shard(1)), 2),
                    completion(&proof_data("t2", shard(1)), 2),
                ],
                &["t1"],
            ),
            (
                "a redelivered message is dropped",
                vec![
                    stamped(&proof_data("t1", shard(1)), 1),
                    stamped(&proof_data("t1", shard(1)), 1),
                    completion(&proof_data("t1", shard(1)), 1),
                ],
                &["t1"],
            ),
        ];
        for (case, payloads, expected) in cases {
            assert_eq!(yielded_from(payloads).await, expected, "{case}");
        }
    }

    #[tokio::test]
    async fn precompile_shards_wait_for_their_attempt_to_complete() {
        let (tx, mut shards) = shard_stream();
        let first = proof_data("t1", shard(1));
        tx.send(stamped(&first, 1)).unwrap();
        tx.send(stamped(&proof_data("t2", ShardRange::precompile()), 1)).unwrap();

        assert_eq!(shards.next().await.unwrap().unwrap().task_id, first.task_id);
        assert!(shards.next().now_or_never().is_none());

        tx.send(completion(&first, 1)).unwrap();
        drop(tx);

        assert_eq!(yielded(shards).await, ["t2"]);
    }

    #[tokio::test]
    async fn the_first_completed_attempts_precompile_shards_are_yielded() {
        let precompile = |task_id| proof_data(task_id, ShardRange::precompile());
        // A stream without a core shard fails, so each case sends one. It is yielded first.
        let core = || unstamped(&proof_data("core", shard(1)));
        let cases: [Case; 4] = [
            (
                "only the completed attempt's shards are released",
                vec![
                    core(),
                    stamped(&precompile("a1"), 1),
                    stamped(&precompile("b1"), 2),
                    stamped(&precompile("b2"), 2),
                    completion(&precompile("b1"), 2),
                ],
                &["core", "b1", "b2"],
            ),
            (
                "a later attempt does not change the choice",
                vec![
                    core(),
                    stamped(&precompile("a1"), 1),
                    completion(&precompile("a1"), 1),
                    stamped(&precompile("b1"), 2),
                    stamped(&precompile("b2"), 2),
                    completion(&precompile("b1"), 2),
                ],
                &["core", "a1"],
            ),
            (
                "an attempt that never completes is dropped",
                vec![core(), unstamped(&precompile("old1")), stamped(&precompile("new1"), 1)],
                &["core", "old1"],
            ),
            (
                "unstamped shards are dropped once an attempt completes",
                vec![
                    core(),
                    unstamped(&precompile("old1")),
                    stamped(&precompile("new1"), 1),
                    completion(&precompile("new1"), 1),
                    unstamped(&precompile("old2")),
                ],
                &["core", "new1"],
            ),
        ];
        for (case, payloads, expected) in cases {
            assert_eq!(yielded_from(payloads).await, expected, "{case}");
        }
    }

    #[tokio::test]
    async fn an_empty_stream_fails() {
        let (tx, mut shards) = shard_stream();
        drop(tx);

        assert!(matches!(shards.next().await, Err(TaskError::Fatal(_))));
    }

    #[test]
    fn a_core_proof_must_be_a_chain_of_shards() {
        let memory = ShardRange {
            timestamp_range: (9, 9),
            initialized_address_range: (0, 4),
            ..Default::default()
        };
        let span = |start, end| ShardRange { timestamp_range: (start, end), ..Default::default() };
        let cases = [
            (
                "precompile, core and memory shards in order",
                vec![
                    ShardRange::precompile(),
                    ShardRange::precompile(),
                    span(1, 5),
                    span(5, 9),
                    memory,
                ],
                true,
            ),
            ("two attempts cut differently", vec![span(1, 5), span(1, 6), span(5, 9)], false),
            ("a shard is missing", vec![span(1, 5), span(6, 9)], false),
        ];
        for (case, mut ranges, valid) in cases {
            ranges.sort();
            assert_eq!(check_shard_chain(&ranges).is_ok(), valid, "{case}");
        }
    }

    #[tokio::test]
    async fn a_stream_without_a_core_shard_fails() {
        let (tx, mut shards) = shard_stream();
        tx.send(unstamped(&proof_data("t1", ShardRange::precompile()))).unwrap();
        drop(tx);

        assert!(matches!(shards.next().await, Err(TaskError::Fatal(_))));
    }

    #[tokio::test]
    async fn a_failed_compression_does_not_fail_the_proof_first() {
        let (completed_tx, completed_rx) = oneshot::channel::<()>();
        drop(completed_tx);

        assert!(matches!(compression_completed(completed_rx).await, Err(TaskError::Retryable(_))));
    }

    #[tokio::test]
    async fn a_stamped_stream_without_a_completion_marker_fails() {
        let (tx, mut shards) = shard_stream();
        tx.send(stamped(&proof_data("t1", shard(1)), 1)).unwrap();
        drop(tx);

        assert_eq!(shards.next().await.unwrap().unwrap().task_id, TaskId::new("t1"));
        assert!(matches!(shards.next().await, Err(TaskError::Fatal(_))));
    }

    #[tokio::test]
    async fn stamped_precompile_shards_without_a_completed_attempt_fail() {
        let (tx, mut shards) = shard_stream();
        // The unstamped shard rules out the missing marker as the cause.
        tx.send(unstamped(&proof_data("t1", shard(1)))).unwrap();
        tx.send(stamped(&proof_data("t2", ShardRange::precompile()), 1)).unwrap();
        drop(tx);

        assert_eq!(shards.next().await.unwrap().unwrap().task_id, TaskId::new("t1"));
        assert!(matches!(shards.next().await, Err(TaskError::Fatal(_))));
    }

    #[tokio::test]
    async fn unstamped_precompile_shards_are_released_when_the_stream_ends() {
        let (tx, mut shards) = shard_stream();
        tx.send(unstamped(&proof_data("t1", ShardRange::precompile()))).unwrap();
        tx.send(unstamped(&proof_data("t2", ShardRange::precompile()))).unwrap();
        tx.send(unstamped(&proof_data("t3", shard(1)))).unwrap();

        assert_eq!(shards.next().await.unwrap().unwrap().task_id, TaskId::new("t3"));
        assert!(shards.next().now_or_never().is_none());

        drop(tx);

        assert_eq!(yielded(shards).await, ["t1", "t2"]);
    }
}
