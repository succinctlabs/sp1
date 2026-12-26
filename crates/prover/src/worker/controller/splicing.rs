use std::sync::Arc;

use futures::{stream::FuturesUnordered, StreamExt};
use slop_futures::pipeline::{AsyncEngine, AsyncWorker, Pipeline};
use sp1_core_executor::{
    CompressedMemory, CompressedPages, CycleResult, ExecutionRecord, Program, SP1CoreOpts,
    SplicedMinimalTrace, SplicingVMEnum, SupervisorMode, TracingVM, TracingVMEnum,
};
use sp1_core_machine::executor::finish_chunk;
use sp1_hypercube::air::{ShardBoundary, ShardRange};
use sp1_jit::{MinimalTrace, TraceChunkRaw};
use sp1_primitives::SP1Field;
use sp1_prover_types::{await_blocking, Artifact, ArtifactClient};
use tokio::{
    sync::{mpsc, Semaphore},
    task::JoinSet,
};
use tracing::Instrument;

use crate::worker::{
    controller::{create_core_proving_task, ProveShardGate},
    CommonProverInput, DeferredMessage, FinalVmState, FinalVmStateLock, MessageSender, ProofData,
    ShardInput, SpawnProveOutput, TaskContext, TaskError, TouchedAddresses, TouchedPages,
    TraceData, WorkerClient,
};

// The task on the other side already stopped and reports the cause itself. Whichever error
// arrives first decides the class. A needless retry is bounded, but a wrong fatal fails the proof.
pub(super) fn disconnected(what: &str, e: impl std::fmt::Display) -> TaskError {
    TaskError::Retryable(anyhow::anyhow!("{what}: {e}"))
}

pub type SplicingEngine<A, W> =
    AsyncEngine<SplicingTask<W>, Result<(), TaskError>, SplicingWorker<A, W>>;

/// A task for splicing a trace into single shard chunks.
pub struct SplicingTask<W: WorkerClient> {
    pub program: Arc<Program>,
    pub chunk: TraceChunkRaw,
    pub elf_artifact: Artifact,
    pub num_deferred_proofs: usize,
    pub common_input_artifact: Artifact,
    pub all_touched_addresses: TouchedAddresses,
    pub all_touched_pages: TouchedPages,
    pub final_vm_state: FinalVmStateLock,
    pub prove_shard_tx: MessageSender<W, ProofData>,
    pub context: TaskContext,
    pub opts: SP1CoreOpts,
    pub deferred_marker_tx: mpsc::UnboundedSender<DeferredMessage>,
}

#[derive(Debug, Clone)]
pub struct SplicingWorker<A: ArtifactClient, W: WorkerClient> {
    artifact_client: A,
    worker_client: W,
    gate: ProveShardGate<A, W>,
    number_of_send_splice_workers: usize,
    send_splice_input_buffer_size: usize,
    fused_slots: Option<Arc<Semaphore>>,
}

fn trace_supervisor_shard<T: MinimalTrace>(
    chunk: &T,
    mut vm: TracingVM<'_, SupervisorMode>,
) -> Result<(FinalVmState, Option<SplicedMinimalTrace<T>>), TaskError> {
    let status = vm.execute()?;
    // COMMIT replay may advance the tracer beyond the raw chunk boundary.
    // Its continuation contributes to the record, never to the splice range.
    let state = FinalVmState::new(&vm.core);
    let next = if status.is_done() || vm.core.is_trace_end() {
        None
    } else {
        let mut trace = SplicedMinimalTrace::new(
            chunk.clone(),
            state.registers.map(|r| r.value),
            state.pc,
            state.timestamp,
            chunk.num_mem_reads() as usize - vm.core.mem_reads.len(),
        );
        trace.set_last_clk(chunk.clk_end());
        Some(trace)
    };
    finish_chunk::<SP1Field>(&mut TracingVMEnum::Supervisor(vm), status)?;
    Ok((state, next))
}

impl<A, W> SplicingWorker<A, W>
where
    A: ArtifactClient,
    W: WorkerClient,
{
    pub fn new(
        artifact_client: A,
        worker_client: W,
        gate: ProveShardGate<A, W>,
        number_of_send_splice_workers: usize,
        send_splice_input_buffer_size: usize,
    ) -> Self {
        Self {
            artifact_client,
            worker_client,
            gate,
            number_of_send_splice_workers,
            send_splice_input_buffer_size,
            fused_slots: None,
        }
    }

    pub(super) fn with_fused_slots(mut self, slots: Option<Arc<Semaphore>>) -> Self {
        self.fused_slots = slots;
        self
    }

    async fn trace_supervisor(
        &self,
        input: SplicingTask<W>,
        slots: &Arc<Semaphore>,
    ) -> Result<(), TaskError> {
        let common = self
            .artifact_client
            .download::<CommonProverInput>(&input.common_input_artifact)
            .await?;
        let mut touched = CompressedMemory::new();
        let mut remaining = SplicedMinimalTrace::new_full_trace(input.chunk.clone());
        remaining.set_last_clk(input.chunk.clk_end());
        let mut start = ShardBoundary {
            timestamp: input.chunk.clk_start(),
            initialized_address: 0,
            finalized_address: 0,
            initialized_page_index: 0,
            finalized_page_index: 0,
            deferred_proof: input.num_deferred_proofs as u64,
        };

        loop {
            let slot =
                slots.clone().acquire_owned().await.map_err(|e| TaskError::Fatal(e.into()))?;
            let (record, end_state, next) = await_blocking(|| {
                let mut record = ExecutionRecord::new_preallocated(
                    input.program.clone(),
                    common.nonce,
                    input.opts.global_dependencies_opt,
                    input.opts.shard_size >> 3,
                );
                let mut vm = TracingVM::<SupervisorMode>::new(
                    &remaining,
                    input.program.clone(),
                    input.opts.clone(),
                    common.nonce,
                    &mut record,
                );
                vm.enable_splicing(&mut touched);
                let (state, next) = trace_supervisor_shard(&input.chunk, vm)?;
                Ok::<_, TaskError>((Box::new(record), state, next))
            })
            .await
            .map_err(|e| TaskError::Fatal(anyhow::anyhow!("tracing shard panicked: {e}")))??;

            if end_state.pc == sp1_core_executor::HALT_PC {
                input.final_vm_state.set(end_state)?;
            }
            let end = ShardBoundary { timestamp: end_state.timestamp, ..start };
            let SpawnProveOutput { deferred_message, proof_data } = create_core_proving_task(
                input.elf_artifact.clone(),
                input.common_input_artifact.clone(),
                input.context.clone(),
                (start..end).into(),
                ShardInput::Record(record, Arc::new(slot)),
                self.worker_client.clone(),
                self.artifact_client.clone(),
                &self.gate,
            )
            .await?;
            input.prove_shard_tx.send(proof_data).await?;
            input
                .deferred_marker_tx
                .send(deferred_message.expect("execution shards have deferred markers"))
                .map_err(|e| disconnected("error in send deferred message", e))?;
            let Some(next) = next else { break };
            remaining = next;
            start = end;
        }
        input.all_touched_addresses.extend(touched).await?;
        input.all_touched_pages.extend(CompressedPages::new()).await?;
        Ok(())
    }

    fn initialize_send_splice_engine(
        &self,
        elf_artifact: Artifact,
        common_input_artifact: Artifact,
        context: TaskContext,
        prove_shard_tx: MessageSender<W, ProofData>,
        deferred_marker_tx: mpsc::UnboundedSender<DeferredMessage>,
    ) -> SendSpliceEngine<A, W> {
        let workers = (0..self.number_of_send_splice_workers)
            .map(|_| SendSpliceWorker {
                artifact_client: self.artifact_client.clone(),
                worker_client: self.worker_client.clone(),
                gate: self.gate.clone(),
                elf_artifact: elf_artifact.clone(),
                common_input_artifact: common_input_artifact.clone(),
                context: context.clone(),
                prove_shard_tx: prove_shard_tx.clone(),
                deferred_marker_tx: deferred_marker_tx.clone(),
            })
            .collect();
        let input_buffer_size = self.send_splice_input_buffer_size;
        SendSpliceEngine::new(workers, input_buffer_size)
    }
}

impl<A, W> AsyncWorker<SplicingTask<W>, Result<(), TaskError>> for SplicingWorker<A, W>
where
    A: ArtifactClient,
    W: WorkerClient,
{
    async fn call(&self, input: SplicingTask<W>) -> Result<(), TaskError> {
        if let Some(slots) = &self.fused_slots {
            if !input.program.enable_untrusted_programs {
                return self.trace_supervisor(input, slots).await;
            }
        }
        let SplicingTask {
            program,
            chunk,
            all_touched_addresses,
            all_touched_pages,
            final_vm_state,
            elf_artifact,
            common_input_artifact,
            num_deferred_proofs,
            prove_shard_tx,
            context,
            deferred_marker_tx,
            opts,
        } = input;
        let (splicing_tx, mut splicing_rx) = mpsc::channel::<SendSpliceTask>(2);

        let mut join_set = JoinSet::<Result<(), TaskError>>::new();
        // Spawn the task to spawn the prove shard tasks.
        let (send_handle_tx, mut send_handle_rx) = mpsc::unbounded_channel();
        join_set.spawn(
            {
                let send_splice_engine = self.initialize_send_splice_engine(
                    elf_artifact.clone(),
                    common_input_artifact.clone(),
                    context.clone(),
                    prove_shard_tx.clone(),
                    deferred_marker_tx,
                );
                async move {
                    while let Some(task) = splicing_rx.recv().await {
                        let handle = send_splice_engine
                            .submit(task)
                            .instrument(tracing::debug_span!("send splice"))
                            .await
                            .map_err(|e| disconnected("failed to submit send splice task", e))?;
                        send_handle_tx
                            .send(handle)
                            .map_err(|e| disconnected("error sending to send handle tx", e))?;
                    }
                    Ok(())
                }
            }
            .instrument(tracing::debug_span!("get splices to serialize")),
        );

        // This task waits for prove shard tasks to be sent.
        join_set.spawn(
            {
                async move {
                    let mut handles = FuturesUnordered::new();
                    loop {
                        tokio::select! {
                            Some(handle) = send_handle_rx.recv() => {
                                handles.push(handle);
                            }
                            Some(result) = handles.next() => {
                                result.map_err(|e| TaskError::Fatal(anyhow::anyhow!("send splice task panicked: {e}")))??;
                            }
                            else => {
                                break;
                            }
                        }
                    }
                    Ok::<_, TaskError>(())
                }
            }
            .instrument(tracing::debug_span!("spawn prove shard tasks")),
        );

        let common_prover_input =
            self.artifact_client.download::<CommonProverInput>(&common_input_artifact).await?;

        // Spawn the task that splices the trace.
        let span = tracing::debug_span!("splicing trace chunk");
        join_set.spawn_blocking(
            move || {
            let _guard = span.enter();
            let mut touched_addresses = CompressedMemory::new();
            let mut touched_pages = CompressedPages::new();
            let mut vm = SplicingVMEnum::new(&chunk, program.clone(), &mut touched_addresses, &mut touched_pages, common_prover_input.nonce, opts);

            let start_num_mem_reads = chunk.num_mem_reads();
            let start_clk = vm.clk();
            let mut end_clk : u64;
            let mut last_splice = SplicedMinimalTrace::new_full_trace(chunk.clone());
                let mut boundary = ShardBoundary {
                    timestamp: start_clk,
                    initialized_address: 0,
                    finalized_address: 0,
                    initialized_page_index: 0,
                    finalized_page_index: 0,
                    deferred_proof: num_deferred_proofs as u64,
                };
            loop {
                tracing::debug!("starting new shard at clk: {} at pc: {}", vm.clk(), vm.pc());
                match vm.execute()? {
                    CycleResult::ShardBoundary => {
                        // Note: Chunk implentations should always be cheap to clone.
                        if let Some(spliced) = vm.splice(chunk.clone()) {
                            tracing::debug!(global_clk = vm.global_clk(), pc = vm.pc(), num_mem_reads_left = vm.mem_reads_len(), clk = vm.clk(), "shard boundary");
                            // Get the end boundary of the shard.
                            end_clk = vm.clk();
                            let end = ShardBoundary {
                                timestamp: end_clk,
                                initialized_address: 0,
                                finalized_address: 0,
                                initialized_page_index: 0,
                                finalized_page_index: 0,
                                deferred_proof: num_deferred_proofs as u64,
                            };
                            // Get the range of the shard.
                            let range = (boundary..end).into();
                            // Update the boundary to the end of the shard.
                            boundary = end;

                            // Set the last splice clk.
                            last_splice.set_last_clk(vm.clk());
                            last_splice.set_last_mem_reads_idx(
                                start_num_mem_reads as usize - vm.mem_reads_len(),
                            );
                            let splice_to_send = std::mem::replace(&mut last_splice, spliced);
                            tracing::debug!(global_clk = vm.global_clk(), "sending spliced trace to splicing tx");
                            splicing_tx.blocking_send(SendSpliceTask { chunk: splice_to_send, range })
                                .map_err(|e| disconnected("error sending to splicing tx", e))?;
                            tracing::debug!(global_clk = vm.global_clk(), "spliced trace sent to splicing tx");
                        } else {
                            tracing::debug!(global_clk = vm.global_clk(), pc = vm.pc(), num_mem_reads_left = vm.mem_reads_len(), "trace ended");
                            // Get the end boundary of the shard.
                            end_clk = vm.clk();
                            let end = ShardBoundary {
                                timestamp: end_clk,
                                initialized_address: 0,
                                finalized_address: 0,
                                initialized_page_index: 0,
                                finalized_page_index: 0,
                                deferred_proof: num_deferred_proofs as u64,
                            };
                            // Get the range of the shard.
                            let range = (boundary..end).into();

                            last_splice.set_last_clk(vm.clk());
                            last_splice.set_last_mem_reads_idx(
                                start_num_mem_reads as usize - vm.mem_reads_len(),
                            );
                            tracing::debug!(global_clk = vm.global_clk(), "sending last splice to splicing tx");
                            splicing_tx.blocking_send(SendSpliceTask { chunk: last_splice, range })
                                .map_err(|e| disconnected("error sending to splicing tx", e))?;
                            tracing::debug!(global_clk = vm.global_clk(), "last splice sent to splicing tx");
                            break;
                        }
                    }
                    CycleResult::Done(true) => {
                        tracing::debug!(global_clk = vm.global_clk(), "done cycle result");
                        last_splice.set_last_clk(vm.clk());
                        last_splice.set_last_mem_reads_idx(chunk.num_mem_reads() as usize);

                        // Get the end boundary of the shard.
                        end_clk = vm.clk();
                        let end = ShardBoundary {
                            timestamp: end_clk,
                            initialized_address: 0,
                            finalized_address: 0,
                            initialized_page_index: 0,
                            finalized_page_index: 0,
                            deferred_proof: num_deferred_proofs as u64,
                        };
                        // Get the range of the shard.
                        let range = (boundary..end).into();

                        // Get the last state of the vm execution and set the global final vm state to
                        // this value.
                        let final_state = FinalVmState {
                            registers: vm.registers(),
                            timestamp: vm.clk(),
                            pc: vm.pc(),
                            exit_code: vm.exit_code(),
                            public_value_digest: vm.public_value_digest(),
                            proof_nonce: vm.proof_nonce(),
                        };
                        final_vm_state.set(final_state)?;

                        tracing::debug!(global_clk = vm.global_clk(), "sending last splice to splicing tx");
                        // Send the last splice.
                        splicing_tx.blocking_send(SendSpliceTask { chunk: last_splice, range })
                            .map_err(|e| disconnected("error sending to splicing tx", e))?;
                        tracing::debug!(global_clk = vm.global_clk(), "last splice sent to splicing tx");
                        break;
                    }
                    CycleResult::Done(false) | CycleResult::TraceEnd => {
                        // Note: Trace ends get mapped to shard boundaries.
                        unreachable!("The executor should never return an imcomplete program without a shard boundary");
                    }
                }
            }
            // Release the &mut borrows on touched_addresses/touched_pages so we can move them.
            drop(vm);
            // Send per-chunk bitmaps to the global memory handler; it will OR them together
            // and resolve final memory values from the live SHM at drain time.
            tracing::debug_span!("collecting touched addresses and sending to global memory").in_scope(|| {
            all_touched_addresses.blocking_extend(touched_addresses)
                .map_err(|e| disconnected("error sending touched addresses", e))})?;
            all_touched_pages.blocking_extend(touched_pages)
                .map_err(|e| disconnected("error sending touched pages", e))?;
            Ok(())
           });

        // Wait for the tasks to finish and collect the errors.
        while let Some(result) = join_set.join_next().await {
            result
                .map_err(|e| TaskError::Fatal(anyhow::anyhow!("splicer task panicked: {e}")))??;
        }

        Ok(())
    }
}

pub struct SendSpliceTask {
    pub chunk: SplicedMinimalTrace<TraceChunkRaw>,
    pub range: ShardRange,
}

struct SendSpliceWorker<A: ArtifactClient, W: WorkerClient> {
    artifact_client: A,
    worker_client: W,
    gate: ProveShardGate<A, W>,
    context: TaskContext,
    elf_artifact: Artifact,
    common_input_artifact: Artifact,
    prove_shard_tx: MessageSender<W, ProofData>,
    deferred_marker_tx: mpsc::UnboundedSender<DeferredMessage>,
}

impl<A, W> AsyncWorker<SendSpliceTask, Result<(), TaskError>> for SendSpliceWorker<A, W>
where
    A: ArtifactClient,
    W: WorkerClient,
{
    async fn call(&self, input: SendSpliceTask) -> Result<(), TaskError> {
        let SendSpliceTask { chunk, range } = input;
        let data = if self.artifact_client.is_in_memory() {
            let trace_chunk = await_blocking(move || chunk.to_trace_chunk())
                .await
                .map_err(|e| TaskError::Fatal(anyhow::anyhow!("chunk copy panicked: {e}")))?;
            TraceData::CoreChunk(Box::new(trace_chunk))
        } else {
            let chunk_bytes = await_blocking(|| bincode::serialize(&chunk))
                .await
                .map_err(|e| {
                    TaskError::Fatal(anyhow::anyhow!("chunk serialization panicked: {e}"))
                })?
                .map_err(|e| {
                    TaskError::Fatal(anyhow::anyhow!("chunk serialization failed: {e}"))
                })?;
            TraceData::Core(chunk_bytes)
        };

        let SpawnProveOutput { deferred_message, proof_data } = create_core_proving_task(
            self.elf_artifact.clone(),
            self.common_input_artifact.clone(),
            self.context.clone(),
            range,
            data,
            self.worker_client.clone(),
            self.artifact_client.clone(),
            &self.gate,
        )
        .await?;

        self.prove_shard_tx.send(proof_data).await?;
        if let Some(deferred_message) = deferred_message {
            self.deferred_marker_tx
                .send(deferred_message)
                .map_err(|e| disconnected("error in send deferred message", e))?;
        }
        Ok(())
    }
}

type SendSpliceEngine<A, W> =
    AsyncEngine<SendSpliceTask, Result<(), TaskError>, SendSpliceWorker<A, W>>;

#[cfg(test)]
mod tests {
    use super::*;
    use sp1_core_executor::{
        events::MemoryRecord, Instruction, Opcode, ShardingThreshold, SyscallCode, CLK_INC, HALT_PC,
    };
    use sp1_jit::{MemValue, TraceChunk};

    const PC: u64 = 0x1000;
    const ECALL_EXTRA: u64 = 256;

    fn trace(instructions: Vec<Instruction>, chunk: TraceChunk) -> (FinalVmState, ExecutionRecord) {
        let program = Arc::new(Program::new(instructions, PC, PC));
        let opts = SP1CoreOpts {
            retained_events_presets: Default::default(),
            sharding_threshold: ShardingThreshold {
                element_threshold: 1 << 28,
                height_threshold: 1 << 22,
            },
            ..Default::default()
        };
        let mut record = ExecutionRecord::default();
        let mut touched = CompressedMemory::new();
        let mut vm = TracingVM::<SupervisorMode>::new(
            &chunk,
            program,
            opts,
            Default::default(),
            &mut record,
        );
        vm.enable_splicing(&mut touched);
        let (state, next) = trace_supervisor_shard(&chunk, vm).unwrap();
        assert!(next.is_none());
        (state, record)
    }

    #[test]
    fn commit_replay_keeps_the_original_splice_boundary() {
        use SyscallCode::{COMMIT, COMMIT_DEFERRED_PROOFS, HALT};

        let mut instructions = Vec::new();
        for (i, code) in [COMMIT, COMMIT_DEFERRED_PROOFS, COMMIT, HALT].into_iter().enumerate() {
            let index = if code == HALT { 0 } else { i as u64 };
            for (reg, value) in [(5, code as u64), (10, index), (11, 42 + i as u64)] {
                instructions.push(Instruction::new(Opcode::ADDI, reg, 0, value, false, true));
            }
            instructions.push(Instruction::new(Opcode::ECALL, 5, 10, 11, false, false));
        }

        for cut in 1..=3 {
            let clk_end = 1 + cut * (4 * CLK_INC as u64 + ECALL_EXTRA);
            let chunk = TraceChunk { pc_start: PC, clk_start: 1, clk_end, ..Default::default() };
            let (state, record) = trace(instructions.clone(), chunk);
            assert_eq!(state.timestamp, clk_end);
            assert_eq!(state.pc, PC + 16 * cut);
            assert_eq!(record.next_pc, HALT_PC);
            assert_eq!(record.public_values.committed_value_digest[2], 44);
            assert_eq!(record.public_values.deferred_proofs_digest[1], 43);
        }
    }

    #[test]
    fn deferred_precompile_splits_cpu_register_accesses() {
        // x12 is both an ADDI operand and the precompile's third input pointer.
        let add = Instruction::new(Opcode::ADDI, 12, 12, 8, false, true);
        let ecall = Instruction::new(Opcode::ECALL, 5, 10, 11, false, false);
        let mut start_registers = [0; 32];
        start_registers[5] = SyscallCode::UINT256_ADD_CARRY as u64;
        start_registers[10..15].copy_from_slice(&[0x200, 0x220, 0x230, 0x260, 0x280]);
        let clk_end = 1 + 4 * CLK_INC as u64 + ECALL_EXTRA;
        let chunk = TraceChunk {
            start_registers,
            pc_start: PC,
            clk_start: 1,
            clk_end,
            // Three four-word inputs, then old and new values for two four-word outputs.
            mem_reads: Arc::from([MemValue::default(); 12 + 2 * 8]),
        };
        let (_, record) = trace(vec![add, add, ecall, add], chunk);
        let mut accesses = record.cpu_local_memory_access.iter().filter(|e| e.addr == 12);
        let before = accesses.next().unwrap();
        let after = accesses.next().unwrap();
        assert!(accesses.next().is_none());
        assert_eq!(before.initial_mem_access, MemoryRecord { value: 0x230, timestamp: 0 });
        assert_eq!(before.final_mem_access, MemoryRecord { value: 0x240, timestamp: 13 });
        assert_eq!(after.initial_mem_access, MemoryRecord { value: 0x240, timestamp: 17 });
        assert_eq!(after.final_mem_access, MemoryRecord { value: 0x248, timestamp: clk_end - 1 });
    }
}
