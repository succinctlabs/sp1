//! Arithmetic traces must be identical when the caller owns byte dependencies.
use std::sync::Arc;

use sp1_core_executor::{
    add_halt, ExecutionRecord, Instruction, MinimalExecutorEnum, Opcode, Program, SP1CoreOpts,
    SupervisorMode, SyscallCode,
};
use sp1_core_machine::{
    executor::trace_chunk,
    syscall::precompiles::{
        fptower::{Fp2AddSubAssignChip, Fp2MulAssignChip, FpOpChip},
        uint256::Uint256MulChip,
        uint256_ops::Uint256OpsChip,
    },
};
use sp1_curves::weierstrass::{bls12_381::Bls12381BaseField, bn254::Bn254BaseField};
use sp1_hypercube::air::MachineAir;
use sp1_primitives::SP1Field;

fn check(chip: impl MachineAir<SP1Field, Record = ExecutionRecord>, input: &mut ExecutionRecord) {
    assert!(chip.included(input), "{}", chip.name());
    input.byte_lookups_deferred = false;
    let mut normal = ExecutionRecord::default();
    let expected = chip.generate_trace(input, &mut normal);
    assert!(!normal.byte_lookups.is_empty(), "{}", chip.name());

    input.byte_lookups_deferred = true;
    let mut deferred = ExecutionRecord::default();
    let actual = chip.generate_trace(input, &mut deferred);
    assert_eq!(actual.width, expected.width, "{}", chip.name());
    assert!(actual.values == expected.values, "{}", chip.name());
    assert!(deferred.byte_lookups.is_empty(), "{}", chip.name());
}

#[test]
fn deferred_arithmetic_traces() {
    use SyscallCode::*;
    let mut instructions = Vec::new();
    // x10..x14 hold distinct input and output pointers for the carry operations.
    for reg in 10..=14 {
        let ptr = (reg - 9) as u64 * 0x10000;
        instructions.push(Instruction::new(Opcode::LUI, reg, ptr, ptr, true, true));
    }
    for code in [
        BN254_FP_ADD,
        BN254_FP_SUB,
        BN254_FP_MUL,
        BN254_FP2_ADD,
        BN254_FP2_SUB,
        BN254_FP2_MUL,
        BLS12381_FP_ADD,
        BLS12381_FP_SUB,
        BLS12381_FP_MUL,
        BLS12381_FP2_ADD,
        BLS12381_FP2_SUB,
        BLS12381_FP2_MUL,
        UINT256_MUL,
        UINT256_ADD_CARRY,
        UINT256_MUL_CARRY,
    ] {
        let high = code as u64 & !0xfff;
        instructions.push(Instruction::new(Opcode::LUI, 5, high, high, true, true));
        instructions.push(Instruction::new(Opcode::ADDI, 5, 5, code as u64 & 0xfff, false, true));
        instructions.push(Instruction::new(Opcode::ECALL, 5, 10, 11, false, false));
    }
    add_halt(&mut instructions);
    let mut program = Program::new(instructions, 0x60000, 0x60000);
    Arc::make_mut(&mut program.memory_image).extend([(0x10000, 7), (0x20000, 11), (0x30000, 13)]);
    let program = Arc::new(program);
    let mut executor = MinimalExecutorEnum::new(program.clone(), false, Some(1 << 16));
    let chunk = executor.try_execute_chunk().unwrap().unwrap();
    assert!(executor.is_done());
    assert_eq!(executor.exit_code(), 0);
    let record = ExecutionRecord::new(program.clone(), [0; 4], true);
    let (done, mut record, _) =
        trace_chunk::<SP1Field>(program, SP1CoreOpts::default(), chunk, [0; 4], record).unwrap();
    assert!(done);

    check(FpOpChip::<Bn254BaseField, SupervisorMode>::new(), &mut record);
    check(FpOpChip::<Bls12381BaseField, SupervisorMode>::new(), &mut record);
    check(Fp2AddSubAssignChip::<Bn254BaseField, SupervisorMode>::new(), &mut record);
    check(Fp2AddSubAssignChip::<Bls12381BaseField, SupervisorMode>::new(), &mut record);
    check(Fp2MulAssignChip::<Bn254BaseField, SupervisorMode>::new(), &mut record);
    check(Fp2MulAssignChip::<Bls12381BaseField, SupervisorMode>::new(), &mut record);
    check(Uint256MulChip::<SupervisorMode>::new(), &mut record);
    check(Uint256OpsChip::<SupervisorMode>::new(), &mut record);
}
