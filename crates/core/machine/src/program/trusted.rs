use core::{
    borrow::{Borrow, BorrowMut},
    mem::{size_of, MaybeUninit},
};

use crate::{air::ProgramAirBuilder, program::InstructionCols, utils::next_multiple_of_32};
use slop_air::{Air, BaseAir, PairBuilder};
use slop_algebra::PrimeField32;
use slop_matrix::Matrix;
use slop_maybe_rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use sp1_core_executor::{ExecutionRecord, Program};
use sp1_derive::AlignedBorrow;
use sp1_hypercube::air::{MachineAir, SP1AirBuilder};

/// The number of preprocessed program columns.
pub const NUM_PROGRAM_PREPROCESSED_COLS: usize = size_of::<ProgramPreprocessedCols<u8>>();

/// The number of columns for the program multiplicities.
pub const NUM_PROGRAM_MULT_COLS: usize = size_of::<ProgramMultiplicityCols<u8>>();

/// The column layout for the chip.
#[derive(AlignedBorrow, Clone, Copy, Default)]
#[repr(C)]
pub struct ProgramPreprocessedCols<T> {
    pub pc: [T; 3],
    pub instruction: InstructionCols<T>,
}

/// The column layout for the chip.
#[derive(AlignedBorrow, Clone, Copy, Default)]
#[repr(C)]
pub struct ProgramMultiplicityCols<T> {
    pub multiplicity: T,
}

/// A chip that implements addition for the opcodes ADD and ADDI.
#[derive(Default)]
pub struct ProgramChip;

impl ProgramChip {
    pub const fn new() -> Self {
        Self {}
    }
}

impl<F: PrimeField32> MachineAir<F> for ProgramChip {
    type Record = ExecutionRecord;

    type Program = Program;

    fn name(&self) -> &'static str {
        "Program"
    }

    fn preprocessed_width(&self) -> usize {
        NUM_PROGRAM_PREPROCESSED_COLS
    }

    fn num_rows(&self, input: &Self::Record) -> Option<usize> {
        let nb_rows = input.program.instructions.len();
        let size_log2 = input.fixed_log2_rows::<F, _>(self);
        let padded_nb_rows = next_multiple_of_32(nb_rows, size_log2);
        Some(padded_nb_rows)
    }

    fn preprocessed_num_rows(&self, program: &Self::Program) -> Option<usize> {
        let instrs_len = program.instructions.len();
        Some(next_multiple_of_32(instrs_len, None))
    }

    fn preprocessed_num_rows_with_instrs_len(
        &self,
        _program: &Self::Program,
        instrs_len: usize,
    ) -> Option<usize> {
        Some(next_multiple_of_32(instrs_len, None))
    }

    fn generate_preprocessed_trace_into(
        &self,
        program: &Self::Program,
        buffer: &mut [MaybeUninit<F>],
    ) {
        debug_assert!(
            !program.instructions.is_empty() || program.preprocessed_shape.is_some(),
            "empty program"
        );
        // Generate the trace rows for each event.
        let nb_rows = program.instructions.len();
        let size_log2 = program.fixed_log2_rows::<F, _>(self);
        let padded_nb_rows = next_multiple_of_32(nb_rows, size_log2);
        assert!(matches!(
            padded_nb_rows.checked_mul(4),
            Some(last_idx) if last_idx < F::ORDER_U64 as usize,
        ));
        let buffer_ptr = buffer.as_mut_ptr() as *mut F;
        let values = unsafe {
            core::slice::from_raw_parts_mut(
                buffer_ptr,
                padded_nb_rows * NUM_PROGRAM_PREPROCESSED_COLS,
            )
        };
        let chunk_size = std::cmp::max((nb_rows + 1) / rayon::current_num_threads(), 256);

        values.par_chunks_mut(chunk_size * NUM_PROGRAM_PREPROCESSED_COLS).enumerate().for_each(
            |(i, rows)| {
                rows.chunks_mut(NUM_PROGRAM_PREPROCESSED_COLS).enumerate().for_each(|(j, row)| {
                    let mut idx = i * chunk_size + j;
                    if idx >= nb_rows {
                        idx = 0;
                    }
                    let cols: &mut ProgramPreprocessedCols<F> = row.borrow_mut();
                    let pc = program.pc_base + idx as u64 * 4;
                    assert!(pc < (1 << 48));
                    cols.pc = [
                        F::from_canonical_u16((pc & 0xFFFF) as u16),
                        F::from_canonical_u16(((pc >> 16) & 0xFFFF) as u16),
                        F::from_canonical_u16(((pc >> 32) & 0xFFFF) as u16),
                    ];
                    let instruction = program.instructions[idx];
                    cols.instruction.populate(&instruction);
                });
            },
        );
    }

    fn generate_dependencies(&self, _input: &ExecutionRecord, _output: &mut ExecutionRecord) {
        // Do nothing since this chip has no dependencies.
    }

    fn generate_trace_into(
        &self,
        input: &ExecutionRecord,
        _output: &mut ExecutionRecord,
        buffer: &mut [MaybeUninit<F>],
    ) {
        use core::sync::atomic::{AtomicU32, Ordering};
        use slop_maybe_rayon::prelude::ParallelSlice;

        let base = input.program.pc_base;
        let instructions = input.program.instructions.len();
        let counts: Vec<AtomicU32> = (0..instructions).map(|_| AtomicU32::new(0)).collect();
        let atomic_counts: &[AtomicU32] = &counts;
        let instr_len = instructions as u64;

        #[inline(always)]
        fn count_chunk<T>(
            chunk: &[T],
            pc_of: impl Fn(&T) -> u64,
            base: u64,
            instr_len: u64,
            counts: &[AtomicU32],
        ) {
            const CACHE_SIZE: usize = 512;
            const CACHE_MASK: usize = CACHE_SIZE - 1;
            let mut cache = [(u32::MAX, 0u32); CACHE_SIZE];
            for ev in chunk {
                let offset = pc_of(ev).wrapping_sub(base);
                if (offset & 3) == 0 {
                    let idx = offset >> 2;
                    if idx < instr_len {
                        let idx = idx as u32;
                        let slot = (idx as usize) & CACHE_MASK;
                        if cache[slot].0 == idx {
                            cache[slot].1 += 1;
                        } else {
                            let prev_cnt = cache[slot].1;
                            if prev_cnt != 0 {
                                counts[cache[slot].0 as usize]
                                    .fetch_add(prev_cnt, Ordering::Relaxed);
                            }
                            cache[slot] = (idx, 1);
                        }
                    }
                }
            }
            for &(idx, cnt) in &cache {
                if cnt != 0 {
                    counts[idx as usize].fetch_add(cnt, Ordering::Relaxed);
                }
            }
        }

        #[inline]
        fn count_slice<T: Sync>(
            slice: &[T],
            pc_of: impl Fn(&T) -> u64 + Sync,
            base: u64,
            instr_len: u64,
            counts: &[AtomicU32],
        ) {
            if slice.len() >= 8192 {
                slice.par_chunks(8192).for_each(|chunk| {
                    count_chunk(chunk, &pc_of, base, instr_len, counts);
                });
            } else if !slice.is_empty() {
                count_chunk(slice, &pc_of, base, instr_len, counts);
            }
        }

        macro_rules! count_events {
            ($($field:ident),+ $(,)?) => {
                $(count_slice(&input.$field, |event| event.0.pc, base, instr_len, atomic_counts);)+
            };
        }
        count_events!(
            alu_x0_events,
            add_events,
            addw_events,
            addi_events,
            sub_events,
            subw_events,
            bitwise_events,
            mul_events,
            divrem_events,
            lt_events,
            shift_left_events,
            shift_right_events,
            branch_events,
            memory_load_byte_events,
            memory_load_half_events,
            memory_load_word_events,
            memory_load_x0_events,
            memory_load_double_events,
            memory_store_byte_events,
            memory_store_half_events,
            memory_store_word_events,
            memory_store_double_events,
            jal_events,
            jalr_events,
            utype_events,
            syscall_events,
            trap_load_store_events,
        );

        let padded_rows = <Self as MachineAir<F>>::num_rows(self, input).unwrap();
        const _: () = assert!(NUM_PROGRAM_MULT_COLS == 1);
        let zero = F::zero();
        buffer[..instructions].par_chunks_mut(16384).zip(atomic_counts.par_chunks(16384)).for_each(
            |(rows, cnts)| {
                for (row, count) in rows.iter_mut().zip(cnts.iter()) {
                    let count = count.load(Ordering::Relaxed);
                    row.write(if count == 0 { zero } else { F::from_canonical_u32(count) });
                }
            },
        );
        if padded_rows > instructions {
            buffer[instructions..padded_rows].par_chunks_mut(16384).for_each(|chunk| {
                chunk.fill(MaybeUninit::new(zero));
            });
        }
    }

    fn included(&self, _: &Self::Record) -> bool {
        true
    }
}

impl<F> BaseAir<F> for ProgramChip {
    fn width(&self) -> usize {
        NUM_PROGRAM_MULT_COLS
    }
}

impl<AB> Air<AB> for ProgramChip
where
    AB: SP1AirBuilder + PairBuilder,
{
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let preprocessed = builder.preprocessed();

        let prep_local = preprocessed.row_slice(0);
        let prep_local: &ProgramPreprocessedCols<AB::Var> = (*prep_local).borrow();
        let mult_local = main.row_slice(0);
        let mult_local: &ProgramMultiplicityCols<AB::Var> = (*mult_local).borrow();

        // Constrain the interaction with CPU table
        builder.receive_program(prep_local.pc, prep_local.instruction, mult_local.multiplicity);
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::print_stdout)]

    use std::sync::Arc;

    use sp1_primitives::SP1Field;

    use slop_matrix::dense::RowMajorMatrix;
    use sp1_core_executor::{ExecutionRecord, Instruction, Opcode, Program};
    use sp1_hypercube::air::MachineAir;

    use crate::program::ProgramChip;

    #[test]
    fn generate_trace() {
        // main:
        //     addi x29, x0, 5
        //     addi x30, x0, 37
        //     add x31, x30, x29
        let instructions = vec![
            Instruction::new(Opcode::ADDI, 29, 0, 5, false, true),
            Instruction::new(Opcode::ADDI, 30, 0, 37, false, true),
            Instruction::new(Opcode::ADD, 31, 30, 29, false, false),
        ];
        let shard = ExecutionRecord {
            program: Arc::new(Program::new(instructions, 0, 0)),
            ..Default::default()
        };
        let chip = ProgramChip::new();
        let trace: RowMajorMatrix<SP1Field> =
            chip.generate_trace(&shard, &mut ExecutionRecord::default());
        println!("{:?}", trace.values)
    }
}
