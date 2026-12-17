use std::{borrow::BorrowMut, mem::MaybeUninit};

use slop_algebra::PrimeField32;
use slop_keccak_air::{generate_trace_rows, NUM_KECCAK_COLS, NUM_ROUNDS};
use slop_matrix::Matrix;
use slop_maybe_rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use sp1_core_executor::{
    events::{ByteLookupEvent, KeccakPermuteEvent, PrecompileEvent},
    ExecutionRecord, Program, SyscallCode,
};
use sp1_hypercube::air::MachineAir;

use crate::utils::next_multiple_of_32;

use super::{
    columns::{KeccakMemCols, NUM_KECCAK_MEM_COLS},
    KeccakPermuteChip, STATE_SIZE,
};

impl<F: PrimeField32> MachineAir<F> for KeccakPermuteChip {
    type Record = ExecutionRecord;
    type Program = Program;

    fn name(&self) -> &'static str {
        "KeccakPermute"
    }

    fn generate_dependencies(&self, _input: &Self::Record, _output: &mut Self::Record) {
        // KeccakPermuteChip emits no byte lookups; all Keccak byte lookups are produced by
        // Keccak256Controller.
    }

    fn num_rows(&self, input: &Self::Record) -> Option<usize> {
        let nb_rows = input.get_precompile_events(SyscallCode::KECCAK_PERMUTE).len() * NUM_ROUNDS;
        let size_log2 = input.fixed_log2_rows::<F, _>(self);
        let padded_nb_rows = next_multiple_of_32(nb_rows, size_log2);
        Some(padded_nb_rows)
    }

    fn generate_trace_into(
        &self,
        input: &ExecutionRecord,
        _output: &mut ExecutionRecord,
        buffer: &mut [MaybeUninit<F>],
    ) {
        let padded_nb_rows = <KeccakPermuteChip as MachineAir<F>>::num_rows(self, input).unwrap();
        let events = input.get_precompile_events(SyscallCode::KECCAK_PERMUTE);
        let num_events = events.len();
        // 21 * 24 = 504 <= 512 keeps power-of-2 padding inside `generate_trace_rows` to ~1.5%
        // while keeping each worker chunk L2/L3-cache-sized.
        let chunk_size = 21;
        let num_event_rows = events.len() * NUM_ROUNDS;

        unsafe {
            let padding_start = num_event_rows * NUM_KECCAK_MEM_COLS;
            let padding_size = (padded_nb_rows - num_event_rows) * NUM_KECCAK_MEM_COLS;
            if padding_size > 0 {
                core::ptr::write_bytes(buffer[padding_start..].as_mut_ptr(), 0, padding_size);
            }
        }

        let buffer_ptr = buffer.as_mut_ptr() as *mut F;
        let values = unsafe {
            core::slice::from_raw_parts_mut(buffer_ptr, padded_nb_rows * NUM_KECCAK_MEM_COLS)
        };

        let dummy_keccak_rows = generate_trace_rows::<F>(vec![[0; STATE_SIZE]]);
        let mut dummy_chunk = Vec::with_capacity(NUM_ROUNDS * NUM_KECCAK_MEM_COLS);
        for i in 0..NUM_ROUNDS {
            let dummy_row = dummy_keccak_rows.row_slice(i);
            let mut row = [F::zero(); NUM_KECCAK_MEM_COLS];
            row[..NUM_KECCAK_COLS].copy_from_slice(&dummy_row);
            dummy_chunk.extend_from_slice(&row);
        }

        values.par_chunks_mut(chunk_size * NUM_KECCAK_MEM_COLS * NUM_ROUNDS).enumerate().for_each(
            |(i, rows)| {
                let start_idx = i * chunk_size;
                let end_idx = (start_idx + chunk_size).min(num_events);
                let mut valid_states = Vec::with_capacity(end_idx.saturating_sub(start_idx));
                for event_pair in &events[start_idx..end_idx] {
                    if let PrecompileEvent::KeccakPermute(event) = &event_pair.1 {
                        if event_pair.0.trap_error.is_none() {
                            valid_states.push(event.pre_state);
                        }
                    } else {
                        unreachable!();
                    }
                }
                let p3_keccak_trace = if valid_states.is_empty() {
                    None
                } else {
                    Some(generate_trace_rows::<F>(valid_states))
                };

                let mut valid_pos = 0usize;
                for (j, rounds) in rows.chunks_mut(NUM_ROUNDS * NUM_KECCAK_MEM_COLS).enumerate() {
                    let idx = start_idx + j;
                    if idx < num_events {
                        if let PrecompileEvent::KeccakPermute(event) = &events[idx].1 {
                            if events[idx].0.trap_error.is_none() {
                                let trace = p3_keccak_trace.as_ref().unwrap();
                                let base_row = valid_pos * NUM_ROUNDS;
                                valid_pos += 1;
                                for r in 0..NUM_ROUNDS {
                                    let p3_keccak_row = trace.row_slice(base_row + r);
                                    let row = &mut rounds
                                        [r * NUM_KECCAK_MEM_COLS..(r + 1) * NUM_KECCAK_MEM_COLS];
                                    row[..NUM_KECCAK_COLS].copy_from_slice(&p3_keccak_row);
                                    let cols: &mut KeccakMemCols<F> = row.borrow_mut();
                                    cols.clk_high = F::from_canonical_u32((event.clk >> 24) as u32);
                                    cols.clk_low =
                                        F::from_canonical_u32((event.clk & 0xFFFFFF) as u32);
                                    cols.state_addr = [
                                        F::from_canonical_u16((event.state_addr & 0xFFFF) as u16),
                                        F::from_canonical_u16((event.state_addr >> 16) as u16),
                                        F::from_canonical_u16((event.state_addr >> 32) as u16),
                                    ];
                                    cols.index = F::from_canonical_u32(r as u32);
                                    cols.is_real = F::one();
                                }
                            } else {
                                rounds.copy_from_slice(&dummy_chunk[..rounds.len()]);
                            }
                        } else {
                            unreachable!();
                        }
                    } else {
                        rounds.copy_from_slice(&dummy_chunk[..rounds.len()]);
                    }
                }
            },
        );
    }

    fn included(&self, shard: &Self::Record) -> bool {
        if let Some(shape) = shard.shape.as_ref() {
            shape.included::<F, _>(self)
        } else {
            !shard.get_precompile_events(SyscallCode::KECCAK_PERMUTE).is_empty()
        }
    }
}

impl KeccakPermuteChip {
    pub fn populate_chunk<F: PrimeField32>(
        event: &KeccakPermuteEvent,
        chunk: &mut [F],
        _: &mut Vec<ByteLookupEvent>,
    ) {
        let p3_keccak_trace = generate_trace_rows::<F>(vec![event.pre_state]);

        // Create all the rows for the permutation.
        for i in 0..NUM_ROUNDS {
            let p3_keccak_row = p3_keccak_trace.row_slice(i);
            let row = &mut chunk[i * NUM_KECCAK_MEM_COLS..(i + 1) * NUM_KECCAK_MEM_COLS];
            // Copy p3_keccak_row into start of cols
            row[..NUM_KECCAK_COLS].copy_from_slice(&p3_keccak_row);
            let cols: &mut KeccakMemCols<F> = row.borrow_mut();
            cols.clk_high = F::from_canonical_u32((event.clk >> 24) as u32);
            cols.clk_low = F::from_canonical_u32((event.clk & 0xFFFFFF) as u32);
            cols.state_addr = [
                F::from_canonical_u16((event.state_addr & 0xFFFF) as u16),
                F::from_canonical_u16((event.state_addr >> 16) as u16),
                F::from_canonical_u16((event.state_addr >> 32) as u16),
            ];
            cols.index = F::from_canonical_u32(i as u32);
            cols.is_real = F::one();
        }
    }
}
