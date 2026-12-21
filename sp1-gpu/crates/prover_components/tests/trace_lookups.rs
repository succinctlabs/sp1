//! Exact lookup-table equivalence and verified proofs, including concurrent buffer reuse.
use slop_futures::queue::WorkerQueue;
use sp1_core_executor::{
    events::PrecompileEvent, ExecutionRecord, Instruction, Opcode, Program, SP1CoreOpts,
    SyscallCode,
};
use sp1_core_machine::{io::SP1Stdin, riscv::RiscvAir, utils::generate_records_with_prepare};
use sp1_gpu_cudart::{DeviceBuffer, PinnedBuffer};
use sp1_gpu_prover::{new_cuda_prover, CudaProverCoreComponents, SP1CudaProverComponents};
use sp1_hypercube::{
    prover::{AirProver, ProverSemaphore},
    MachineProof,
};
use sp1_primitives::{SP1Field as F, SP1GlobalContext};
use sp1_prover::{SP1ProverComponents, CORE_LOG_STACKING_HEIGHT, CORE_MAX_LOG_ROW_COUNT};
use std::sync::Arc;

type TraceFields = std::collections::BTreeMap<String, Vec<F>>;

fn raw_records(
    n: usize,
    memory: bool,
    pattern: &str,
    elf: Option<sp1_primitives::Elf>,
) -> (Arc<Program>, Vec<ExecutionRecord>) {
    let mut instrs = vec![
        Instruction::new(Opcode::ADDI, 29, 0, 123, false, true),
        Instruction::new(Opcode::ADDI, 30, 0, 7, false, true),
    ];
    if memory {
        instrs.push(Instruction::new(Opcode::LUI, 28, 0x10000, 0x10000, true, true));
    }
    let mut seed = 42u64;
    for i in 0..n {
        if memory {
            instrs.extend([
                Instruction::new(Opcode::SD, 29, 28, 0, false, true),
                Instruction::new(Opcode::LD, 31, 28, 0, false, true),
                Instruction::new(Opcode::ADDI, 28, 28, 8, false, true),
            ]);
        } else {
            if pattern != "mixed" {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let mut value = if pattern == "random" { seed & 2047 } else { 123 };
                if i % 3 == 0 {
                    value = value.wrapping_neg();
                }
                instrs.push(Instruction::new(Opcode::ADDI, 29, 0, value, false, true));
                let divisor = [0, 7, u64::MAX][(i / 16) % 3];
                instrs.push(Instruction::new(Opcode::ADDI, 30, 0, divisor, false, true));
            }
            let op = [
                Opcode::ADD,
                Opcode::MUL,
                Opcode::DIVU,
                Opcode::DIV,
                Opcode::REM,
                Opcode::REMU,
                Opcode::DIVW,
                Opcode::DIVUW,
                Opcode::REMW,
                Opcode::REMUW,
                Opcode::XOR,
                Opcode::SLL,
                Opcode::SLTU,
                Opcode::SUB,
                Opcode::SRL,
            ][i % 15];
            instrs.push(Instruction::new(op, 29, 29, 30, false, false));
        }
    }
    instrs.extend([
        Instruction::new(Opcode::ADD, 5, 0, 0, false, false),
        Instruction::new(Opcode::ADD, 10, 0, 0, false, false),
        Instruction::new(Opcode::ECALL, 5, 10, 11, false, false),
    ]);
    let program = Arc::new(match elf {
        Some(elf) => Program::from(&elf).unwrap(),
        None => Program::new(instrs, 0, 0),
    });
    let (records, _) = generate_records_with_prepare::<F>(
        program.clone(),
        SP1Stdin::new(),
        SP1CoreOpts { global_dependencies_opt: true, ..Default::default() },
        [0; 4],
        |_| {},
    )
    .unwrap();
    if pattern == "ed-decompress" {
        // This guest embeds a valid compressed key and checks the decompressed point.
        let events: Vec<_> = records
            .iter()
            .flat_map(|record| {
                record
                    .precompile_events
                    .get_events(SyscallCode::ED_DECOMPRESS)
                    .into_iter()
                    .flatten()
            })
            .collect();
        assert_eq!(events.len(), 4, "the guest must execute all four decompressions");
        assert!(events.iter().all(|(_, event)| matches!(event, PrecompileEvent::EdDecompress(_))));
    }
    (program, records)
}

#[test]
fn decompression_records_contain_expected_events() {
    raw_records(0, false, "ed-decompress", Some(test_artifacts::ED_DECOMPRESS_ELF));
}

#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires NVIDIA GPU"]
#[allow(clippy::print_stdout)]
async fn trace_lookup_equivalence_and_proofs() {
    assert_ne!(std::env::var("SP1_GPU_TRACE_LOOKUPS").as_deref(), Ok("0"));
    let cases = [
        (0, false, "random", None),
        (1, false, "random", None),
        (1025, false, "random", None),
        (8192, false, "concentrated", None),
        (4096, true, "mixed", None),
        (0, false, "sha-extend", Some(test_artifacts::SHA_EXTEND_ELF)),
        (0, false, "sha-compress", Some(test_artifacts::SHA_COMPRESS_ELF)),
        (0, false, "keccak", Some(test_artifacts::KECCAK_PERMUTE_ELF)),
        (0, false, "secp-double", Some(test_artifacts::SECP256K1_DOUBLE_ELF)),
        (0, false, "secp-add", Some(test_artifacts::SECP256K1_ADD_ELF)),
        // The legacy SECP256K1_DECOMPRESS syscall is deprecated and has no registered AIR.
        (0, false, "ed-decompress", Some(test_artifacts::ED_DECOMPRESS_ELF)),
    ];
    for (n, memory, pattern, elf) in cases {
        let (program, records) = raw_records(n, memory, pattern, elf);
        let mut workers = Vec::new();
        for worker in 0..2 {
            let (program, records) = (program.clone(), records.clone());
            workers.push(sp1_gpu_cudart::spawn(move |scope| async move {
                let machine = RiscvAir::<F>::machine();
                let permits = ProverSemaphore::new(1);
                let capacity = 1 << 26;
                let pool = Arc::new(WorkerQueue::new(vec![PinnedBuffer::<F>::with_capacity(capacity)]));
                let buffer = pool.pop().await.unwrap();
                let verifier = SP1CudaProverComponents::core_verifier(machine.clone());
                let prover = new_cuda_prover::<SP1GlobalContext, CudaProverCoreComponents>(
                    &verifier, capacity, 1, false, false, scope.clone(),
                ).await;
                let (preprocessed, vk) = prover.setup_from_vk(program.clone(), None, permits.clone()).await;
                let pk = preprocessed.pk.clone();
                drop(preprocessed);
                for raw in &records {
                    assert!(raw.byte_lookups.is_empty());
                    assert!(raw.global_interaction_events.is_empty());
                    // Repeat with the same stream and pool after freeing previous accumulators.
                    for repeat in 0..2 {
                        let mut reference: Option<(TraceFields, Vec<F>)> = None;
                        for deferred in [false, true] {
                            let mut record = raw.clone();
                            record.global_cumulative_sum = Default::default();
                            if deferred {
                                prover.prepare_record(&mut record);
                                assert!(record.byte_lookups_deferred);
                                // Replay preserves the marker; it must not silently lose counts.
                                record = ExecutionRecord::from_replay_bytes(&bincode::serialize(&record).unwrap()).unwrap();
                                assert!(record.byte_lookups_deferred);
                            } else {
                                machine.generate_dependencies(std::iter::once(&mut record), None);
                            }
                            let (pv, trace, _, permit) = sp1_gpu_jagged_tracegen::full_tracegen(
                                &machine, program.clone(), Arc::new(record.clone()), &buffer,
                                capacity, CORE_LOG_STACKING_HEIGHT, CORE_MAX_LOG_ROW_COUNT as u32,
                                &scope, permits.clone(), true,
                            ).await;
                            scope.synchronize().await.unwrap();
                            let host = DeviceBuffer::from_raw(trace.dense().dense.clone()).to_host().unwrap();
                            let mut fields = std::collections::BTreeMap::new();
                            for (name, offset) in &trace.dense().main_table_index {
                                fields.insert(name.clone(), host.as_slice()[offset.dense_offset.clone()].to_vec());
                            }
                            if let Some((expected, expected_pv)) = &reference {
                                assert_eq!(&pv, expected_pv, "public values {pattern}");
                                assert_eq!(fields.keys().collect::<Vec<_>>(), expected.keys().collect::<Vec<_>>());
                                for (name, values) in &fields {
                                    assert!(values == &expected[name], "trace {name}: {pattern}, {n}, worker {worker}, repeat {repeat}");
                                }
                            } else {
                                reference = Some((fields, pv));
                            }
                            drop(permit);
                            if deferred {
                                record.global_cumulative_sum = Default::default();
                                let (proof, permit) = prover.prove_shard_with_pk(pk.clone(), record, permits.clone()).await;
                                drop(permit);
                                verifier.verify(&vk, &MachineProof { shard_proofs: vec![proof] }).unwrap();
                            }
                        }
                    }
                }
            }));
        }
        // spawn starts both Tokio tasks immediately; join their running handles.
        for worker in workers {
            worker.await.unwrap();
        }
        println!("verified exact traces and concurrent repeated proofs: {pattern} n={n}");
    }
}
