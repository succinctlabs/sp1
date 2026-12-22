use std::{array, borrow::BorrowMut, mem::MaybeUninit};

use slop_algebra::PrimeField32;
use slop_keccak_air::{generate_trace_rows, NUM_KECCAK_COLS, NUM_ROUNDS};
use slop_matrix::Matrix;
use slop_maybe_rayon::prelude::{
    IndexedParallelIterator, IntoParallelRefIterator, ParallelIterator, ParallelSlice,
    ParallelSliceMut,
};
use sp1_core_executor::{
    events::{ByteLookupEvent, KeccakPermuteEvent, PrecompileEvent, SyscallEvent},
    ExecutionRecord, Program, SyscallCode,
};
use sp1_hypercube::air::MachineAir;

use crate::utils::{next_multiple_of_32, zeroed_f_vec};

use super::{
    columns::{KeccakMemCols, NUM_KECCAK_MEM_COLS},
    constants::RC,
    KeccakPermuteChip, STATE_SIZE, SYSCALLS,
};
use sp1_core_executor::events::ByteRecord;

impl<F: PrimeField32> MachineAir<F> for KeccakPermuteChip {
    type Record = ExecutionRecord;
    type Program = Program;

    fn name(&self) -> &'static str {
        "KeccakPermute"
    }

    fn generate_dependencies(&self, input: &Self::Record, output: &mut Self::Record) {
        let chunk_size = 8;

        let blu_events: Vec<Vec<ByteLookupEvent>> = input
            .get_precompile_events(SyscallCode::KECCAK_PERMUTE)
            .par_chunks(chunk_size)
            .map(|ops: &[(SyscallEvent, PrecompileEvent)]| {
                // The blu map stores shard -> map(byte lookup event -> multiplicity).
                let mut blu = Vec::new();
                let mut chunk = zeroed_f_vec::<F>(NUM_KECCAK_MEM_COLS * NUM_ROUNDS);
                ops.iter().for_each(|(syscall_event, op)| {
                    if let PrecompileEvent::KeccakPermute(event) = op {
                        if syscall_event.trap_error.is_none() {
                            Self::populate_chunk(event, &mut chunk, &mut blu);
                        }
                    } else {
                        unreachable!();
                    }
                });
                blu
            })
            .collect();
        for blu in blu_events {
            output.add_byte_lookup_events(blu);
        }
    }

    fn num_rows(&self, input: &Self::Record) -> Option<usize> {
        let nb_rows = SYSCALLS
            .iter()
            .map(|code| input.get_precompile_events(*code).len() * code.rows_per_event())
            .sum();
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

        let buffer_ptr = buffer.as_mut_ptr() as *mut F;
        let mut values = unsafe {
            core::slice::from_raw_parts_mut(buffer_ptr, padded_nb_rows * NUM_KECCAK_MEM_COLS)
        };

        let dummy_keccak_rows = generate_trace_rows::<F>(vec![[0; STATE_SIZE]]);
        let mut dummy_chunk = Vec::new();
        for i in 0..NUM_ROUNDS {
            let dummy_row = dummy_keccak_rows.row(i);
            let mut row = [F::zero(); NUM_KECCAK_MEM_COLS];
            row[..NUM_KECCAK_COLS].copy_from_slice(dummy_row.collect::<Vec<_>>().as_slice());
            dummy_chunk.extend_from_slice(&row);
        }

        for code in SYSCALLS {
            let events = input.get_precompile_events(code);
            let event_len = code.rows_per_event() * NUM_KECCAK_MEM_COLS;
            let (rows, rest) = values.split_at_mut(events.len() * event_len);
            rows.par_chunks_mut(event_len).zip(events.par_iter()).for_each(|(rounds, event)| {
                let PrecompileEvent::KeccakPermute(keccak_event) = &event.1 else { unreachable!() };
                if event.0.trap_error.is_none() {
                    Self::populate_chunk(keccak_event, rounds, &mut Vec::new());
                } else {
                    rounds.copy_from_slice(&dummy_chunk[..rounds.len()]);
                }
            });
            values = rest;
        }
        values
            .par_chunks_mut(NUM_ROUNDS * NUM_KECCAK_MEM_COLS)
            .for_each(|rounds| rounds.copy_from_slice(&dummy_chunk[..rounds.len()]));
    }

    fn included(&self, shard: &Self::Record) -> bool {
        if let Some(shape) = shard.shape.as_ref() {
            shape.included::<F, _>(self)
        } else {
            SYSCALLS.iter().any(|code| !shard.get_precompile_events(*code).is_empty())
        }
    }
}

impl KeccakPermuteChip {
    /// Fills the rows of the last `chunk.len() / NUM_KECCAK_MEM_COLS` rounds.
    pub fn populate_chunk<F: PrimeField32>(
        event: &KeccakPermuteEvent,
        chunk: &mut [F],
        _: &mut Vec<ByteLookupEvent>,
    ) {
        let limbs =
            |lane: u64| array::from_fn(|i| F::from_canonical_u16((lane >> (16 * i)) as u16));
        let bits = |lane: u64| array::from_fn(|z| F::from_bool((lane >> z) & 1 == 1));

        let first_round = NUM_ROUNDS - chunk.len() / NUM_KECCAK_MEM_COLS;
        let mut a = event.pre_state;
        for (round, row) in (first_round..NUM_ROUNDS).zip(chunk.chunks_mut(NUM_KECCAK_MEM_COLS)) {
            let c: [u64; 5] = array::from_fn(|x| (0..5).fold(0, |acc, y| acc ^ a[5 * y + x]));
            let c_prime: [u64; 5] =
                array::from_fn(|x| c[x] ^ c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));

            row.fill(F::zero());
            let cols: &mut KeccakMemCols<F> = row.borrow_mut();
            cols.keccak.step_flags[round] = F::one();
            for x in 0..5 {
                cols.keccak.c[x] = bits(c[x]);
                cols.keccak.c_prime[x] = bits(c_prime[x]);
                for y in 0..5 {
                    cols.keccak.a[y][x] = limbs(a[5 * y + x]);
                    cols.keccak.a_prime[y][x] = bits(a[5 * y + x] ^ c[x] ^ c_prime[x]);
                }
            }
            let b: [u64; STATE_SIZE] = array::from_fn(|i| {
                (0..64).fold(0, |acc, z| {
                    acc | (u64::from(cols.keccak.b(i % 5, i / 5, z) == F::one()) << z)
                })
            });
            a = array::from_fn(|i| {
                let (x, y) = (i % 5, 5 * (i / 5));
                b[i] ^ (!b[y + (x + 1) % 5] & b[y + (x + 2) % 5])
            });
            for y in 0..5 {
                for x in 0..5 {
                    cols.keccak.a_prime_prime[y][x] = limbs(a[5 * y + x]);
                }
            }
            cols.keccak.a_prime_prime_0_0_bits = bits(a[0]);
            a[0] ^= RC[round];
            cols.keccak.a_prime_prime_prime_0_0_limbs = limbs(a[0]);

            cols.clk_high = F::from_canonical_u32((event.clk >> 24) as u32);
            cols.clk_low = F::from_canonical_u32((event.clk & 0xFFFFFF) as u32);
            cols.state_addr = [
                F::from_canonical_u16((event.state_addr & 0xFFFF) as u16),
                F::from_canonical_u16((event.state_addr >> 16) as u16),
                F::from_canonical_u16((event.state_addr >> 32) as u16),
            ];
            cols.index = F::from_canonical_u32(round as u32);
            cols.is_real = F::one();
        }
    }
}
