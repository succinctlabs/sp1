use std::{borrow::BorrowMut, mem::MaybeUninit};

use slop_algebra::PrimeField32;
use slop_keccak_air::{NUM_ROUNDS, RC, U64_LIMBS};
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

const KECCAK_R: [[u32; 5]; 5] = [
    [0, 36, 3, 41, 18],
    [1, 44, 10, 45, 2],
    [62, 6, 43, 15, 61],
    [28, 55, 25, 21, 56],
    [27, 20, 39, 8, 14],
];

#[inline(always)]
fn write_u64_bits<F: PrimeField32>(dst: &mut [F; 64], mut word: u64, bit_lut: [F; 2]) {
    for slot in dst.iter_mut() {
        *slot = bit_lut[(word & 1) as usize];
        word >>= 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx512f")]
unsafe fn write_u64_bits_avx512(dst: *mut u32, word: u64, v_one: std::arch::x86_64::__m512i) {
    use std::arch::x86_64::*;
    _mm512_storeu_si512(dst.cast(), _mm512_maskz_mov_epi32(word as u16, v_one));
    _mm512_storeu_si512(dst.add(16).cast(), _mm512_maskz_mov_epi32((word >> 16) as u16, v_one));
    _mm512_storeu_si512(dst.add(32).cast(), _mm512_maskz_mov_epi32((word >> 32) as u16, v_one));
    _mm512_storeu_si512(dst.add(48).cast(), _mm512_maskz_mov_epi32((word >> 48) as u16, v_one));
}

#[inline(always)]
fn write_u64_limbs<F: PrimeField32>(dst: &mut [F; U64_LIMBS], word: u64) {
    dst[0] = F::from_canonical_u16((word & 0xFFFF) as u16);
    dst[1] = F::from_canonical_u16(((word >> 16) & 0xFFFF) as u16);
    dst[2] = F::from_canonical_u16(((word >> 32) & 0xFFFF) as u16);
    dst[3] = F::from_canonical_u16((word >> 48) as u16);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn populate_keccak_perm_in_place_avx512<F: PrimeField32>(
    rows: &mut [F],
    input: [u64; STATE_SIZE],
    event: Option<&KeccakPermuteEvent>,
) {
    use std::arch::x86_64::_mm512_set1_epi32;
    debug_assert_eq!(rows.len(), NUM_ROUNDS * NUM_KECCAK_MEM_COLS);
    let zero = F::zero();
    let one = F::one();
    let raw_one: u32 = core::mem::transmute_copy(&one);
    let v_one = _mm512_set1_epi32(raw_one as i32);

    let mut preimage_limbs = [[[zero; U64_LIMBS]; 5]; 5];
    let mut a = [[0u64; 5]; 5];
    for y in 0..5 {
        for x in 0..5 {
            let w = input[y * 5 + x];
            a[y][x] = w;
            write_u64_limbs(&mut preimage_limbs[y][x], w);
        }
    }

    let (clk_high, clk_low, state_addr, is_real) = if let Some(ev) = event {
        (
            F::from_canonical_u32((ev.clk >> 24) as u32),
            F::from_canonical_u32((ev.clk & 0xFFFFFF) as u32),
            [
                F::from_canonical_u16((ev.state_addr & 0xFFFF) as u16),
                F::from_canonical_u16((ev.state_addr >> 16) as u16),
                F::from_canonical_u16((ev.state_addr >> 32) as u16),
            ],
            one,
        )
    } else {
        (zero, zero, [zero; 3], zero)
    };

    for round in 0..NUM_ROUNDS {
        let row_slice = &mut rows[round * NUM_KECCAK_MEM_COLS..(round + 1) * NUM_KECCAK_MEM_COLS];
        let cols: &mut KeccakMemCols<F> = row_slice.borrow_mut();
        let k = &mut cols.keccak;

        k.step_flags = [zero; NUM_ROUNDS];
        k.step_flags[round] = one;
        k.export = zero;
        k.preimage = preimage_limbs;

        for y in 0..5 {
            for x in 0..5 {
                write_u64_limbs(&mut k.a[y][x], a[y][x]);
            }
        }

        let mut c = [0u64; 5];
        for x in 0..5 {
            let cx = a[0][x] ^ a[1][x] ^ a[2][x] ^ a[3][x] ^ a[4][x];
            c[x] = cx;
            write_u64_bits_avx512(k.c[x].as_mut_ptr().cast(), cx, v_one);
        }

        let mut d = [0u64; 5];
        for x in 0..5 {
            let dx = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            let cpx = c[x] ^ dx;
            d[x] = dx;
            write_u64_bits_avx512(k.c_prime[x].as_mut_ptr().cast(), cpx, v_one);
        }

        let mut a_prime = [[0u64; 5]; 5];
        for y in 0..5 {
            for x in 0..5 {
                let ap = a[y][x] ^ d[x];
                a_prime[y][x] = ap;
                write_u64_bits_avx512(k.a_prime[y][x].as_mut_ptr().cast(), ap, v_one);
            }
        }

        let mut b = [[0u64; 5]; 5];
        for y in 0..5 {
            for x in 0..5 {
                let a_idx = (x + 3 * y) % 5;
                let rot = KECCAK_R[a_idx][x];
                b[y][x] = a_prime[x][a_idx].rotate_left(rot);
            }
        }

        let mut a_pp = [[0u64; 5]; 5];
        for y in 0..5 {
            for x in 0..5 {
                let app = b[y][x] ^ ((!b[y][(x + 1) % 5]) & b[y][(x + 2) % 5]);
                a_pp[y][x] = app;
                write_u64_limbs(&mut k.a_prime_prime[y][x], app);
            }
        }

        write_u64_bits_avx512(k.a_prime_prime_0_0_bits.as_mut_ptr().cast(), a_pp[0][0], v_one);

        let a_ppp_00 = a_pp[0][0] ^ RC[round];
        write_u64_limbs(&mut k.a_prime_prime_prime_0_0_limbs, a_ppp_00);

        a = a_pp;
        a[0][0] = a_ppp_00;

        cols.clk_high = clk_high;
        cols.clk_low = clk_low;
        cols.state_addr = state_addr;
        cols.index = if event.is_some() { F::from_canonical_u32(round as u32) } else { zero };
        cols.is_real = is_real;
    }
}

/// Populate all 24 rows of a single Keccak-f[1600] permutation directly into `rows` using pure
/// `u64` bitwise arithmetic and `[F::zero(), F::one()]` lookup, eliminating `p3_keccak_air`'s
/// per-bit Montgomery reductions, per-round heap allocations, nested Rayon parallelism, and
/// intermediate matrix copies.
fn populate_keccak_perm_in_place<F: PrimeField32>(
    rows: &mut [F],
    input: [u64; STATE_SIZE],
    event: Option<&KeccakPermuteEvent>,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if core::mem::size_of::<F>() == 4
            && core::mem::align_of::<F>() == 4
            && std::is_x86_feature_detected!("avx512f")
        {
            let zero_raw: u32 = unsafe { core::mem::transmute_copy(&F::zero()) };
            if zero_raw == 0 {
                unsafe { populate_keccak_perm_in_place_avx512(rows, input, event) };
                return;
            }
        }
    }

    debug_assert_eq!(rows.len(), NUM_ROUNDS * NUM_KECCAK_MEM_COLS);
    let zero = F::zero();
    let one = F::one();
    let bit_lut = [zero, one];

    let mut preimage_limbs = [[[zero; U64_LIMBS]; 5]; 5];
    let mut a = [[0u64; 5]; 5];
    for y in 0..5 {
        for x in 0..5 {
            let w = input[y * 5 + x];
            a[y][x] = w;
            write_u64_limbs(&mut preimage_limbs[y][x], w);
        }
    }

    let (clk_high, clk_low, state_addr, is_real) = if let Some(ev) = event {
        (
            F::from_canonical_u32((ev.clk >> 24) as u32),
            F::from_canonical_u32((ev.clk & 0xFFFFFF) as u32),
            [
                F::from_canonical_u16((ev.state_addr & 0xFFFF) as u16),
                F::from_canonical_u16((ev.state_addr >> 16) as u16),
                F::from_canonical_u16((ev.state_addr >> 32) as u16),
            ],
            one,
        )
    } else {
        (zero, zero, [zero; 3], zero)
    };

    for round in 0..NUM_ROUNDS {
        let row_slice = &mut rows[round * NUM_KECCAK_MEM_COLS..(round + 1) * NUM_KECCAK_MEM_COLS];
        let cols: &mut KeccakMemCols<F> = row_slice.borrow_mut();
        let k = &mut cols.keccak;

        k.step_flags = [zero; NUM_ROUNDS];
        k.step_flags[round] = one;
        k.export = zero;
        k.preimage = preimage_limbs;

        for y in 0..5 {
            for x in 0..5 {
                write_u64_limbs(&mut k.a[y][x], a[y][x]);
            }
        }

        // Theta: C[x] = xor_y A[y][x], C'[x] = C[x] ^ C[x-1] ^ rotl(C[x+1], 1).
        let mut c = [0u64; 5];
        for x in 0..5 {
            let cx = a[0][x] ^ a[1][x] ^ a[2][x] ^ a[3][x] ^ a[4][x];
            c[x] = cx;
            write_u64_bits(&mut k.c[x], cx, bit_lut);
        }

        let mut c_prime = [0u64; 5];
        let mut d = [0u64; 5];
        for x in 0..5 {
            let dx = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            let cpx = c[x] ^ dx;
            d[x] = dx;
            c_prime[x] = cpx;
            write_u64_bits(&mut k.c_prime[x], cpx, bit_lut);
        }

        let mut a_prime = [[0u64; 5]; 5];
        for y in 0..5 {
            for x in 0..5 {
                let ap = a[y][x] ^ d[x];
                a_prime[y][x] = ap;
                write_u64_bits(&mut k.a_prime[y][x], ap, bit_lut);
            }
        }

        // Rho + Pi: B[y][x] = rotl(A'[x][(x + 3*y) % 5], R[(x + 3*y) % 5][x]).
        let mut b = [[0u64; 5]; 5];
        for y in 0..5 {
            for x in 0..5 {
                let a_idx = (x + 3 * y) % 5;
                let rot = KECCAK_R[a_idx][x];
                b[y][x] = a_prime[x][a_idx].rotate_left(rot);
            }
        }

        // Chi: A''[y][x] = B[y][x] ^ (!B[y][x+1] & B[y][x+2]).
        let mut a_pp = [[0u64; 5]; 5];
        for y in 0..5 {
            for x in 0..5 {
                let app = b[y][x] ^ ((!b[y][(x + 1) % 5]) & b[y][(x + 2) % 5]);
                a_pp[y][x] = app;
                write_u64_limbs(&mut k.a_prime_prime[y][x], app);
            }
        }

        write_u64_bits(&mut k.a_prime_prime_0_0_bits, a_pp[0][0], bit_lut);

        // Iota: A'''[0][0] = A''[0][0] ^ RC[round].
        let a_ppp_00 = a_pp[0][0] ^ RC[round];
        write_u64_limbs(&mut k.a_prime_prime_prime_0_0_limbs, a_ppp_00);

        a = a_pp;
        a[0][0] = a_ppp_00;

        cols.clk_high = clk_high;
        cols.clk_low = clk_low;
        cols.state_addr = state_addr;
        cols.index = if event.is_some() { F::from_canonical_u32(round as u32) } else { zero };
        cols.is_real = is_real;
    }
}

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
        let chunk_size = 16;

        let buffer_ptr = buffer.as_mut_ptr() as *mut F;
        let values = unsafe {
            core::slice::from_raw_parts_mut(buffer_ptr, padded_nb_rows * NUM_KECCAK_MEM_COLS)
        };

        let mut dummy_chunk = vec![F::zero(); NUM_ROUNDS * NUM_KECCAK_MEM_COLS];
        populate_keccak_perm_in_place(&mut dummy_chunk, [0; STATE_SIZE], None);

        values.par_chunks_mut(chunk_size * NUM_KECCAK_MEM_COLS * NUM_ROUNDS).enumerate().for_each(
            |(i, rows)| {
                let start_idx = i * chunk_size;
                for (j, rounds) in rows.chunks_mut(NUM_ROUNDS * NUM_KECCAK_MEM_COLS).enumerate() {
                    let idx = start_idx + j;
                    if idx < num_events {
                        if let PrecompileEvent::KeccakPermute(event) = &events[idx].1 {
                            if events[idx].0.trap_error.is_none() {
                                populate_keccak_perm_in_place(rounds, event.pre_state, Some(event));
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
        populate_keccak_perm_in_place(chunk, event.pre_state, Some(event));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slop_algebra::AbstractField;
    use slop_keccak_air::{generate_trace_rows, NUM_KECCAK_COLS};
    use slop_matrix::Matrix;
    use sp1_primitives::SP1Field;

    #[test]
    fn test_fast_keccak_matches_p3_keccak_air() {
        let mut pre_state = [0u64; STATE_SIZE];
        for (i, slot) in pre_state.iter_mut().enumerate() {
            *slot = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x1234_5678_9ABC);
        }
        let expected = generate_trace_rows::<SP1Field>(vec![pre_state]);
        let mut got = vec![SP1Field::from_canonical_u32(12345); NUM_ROUNDS * NUM_KECCAK_MEM_COLS];
        populate_keccak_perm_in_place(&mut got, pre_state, None);
        for r in 0..NUM_ROUNDS {
            let exp_row = expected.row_slice(r);
            let got_row = &got[r * NUM_KECCAK_MEM_COLS..r * NUM_KECCAK_MEM_COLS + NUM_KECCAK_COLS];
            assert_eq!(got_row, &*exp_row, "mismatch at round {r}");
        }
    }
}
