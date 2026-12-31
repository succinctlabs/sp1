use super::super::ml_dsa::{clock, generate_byte_lookup_counts, initialize};
use super::{
    controller::MlDsaNttControlCols, MlDsaNttChip, MlDsaNttCols, MlDsaNttControlChip, B, BIAS0,
    BIAS1, Q,
};
use crate::{utils::next_multiple_of_32, TrustMode, UserMode};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use slop_algebra::PrimeField32;
use sp1_core_executor::{
    events::{
        ml_dsa_forward, ByteRecord, MemoryRecordEnum, PrecompileEvent, SyscallEvent, ML_DSA_ZETAS,
    },
    ExecutionRecord, Program, SyscallCode,
};
use sp1_hypercube::{air::MachineAir, Word};
use sp1_primitives::consts::{PROT_READ, PROT_WRITE};
use std::{borrow::BorrowMut, mem::MaybeUninit};

impl<F: PrimeField32> MachineAir<F> for MlDsaNttChip {
    type Record = ExecutionRecord;

    type Program = Program;

    fn name(&self) -> &'static str {
        "MlDsaNtt"
    }

    fn num_rows(&self, input: &Self::Record) -> Option<usize> {
        let events = input.get_precompile_events(SyscallCode::ML_DSA_NTT);
        let nb_rows = events.len() * Self::ROWS_PER_EVENT;
        let size_log2 = input.fixed_log2_rows::<F, _>(self);
        let padded_nb_rows = next_multiple_of_32(nb_rows, size_log2);
        Some(padded_nb_rows)
    }

    fn generate_trace_into(
        &self,
        input: &ExecutionRecord,
        _: &mut ExecutionRecord,
        buffer: &mut [MaybeUninit<F>],
    ) {
        let events = input.get_precompile_events(SyscallCode::ML_DSA_NTT);
        let values = initialize(buffer);
        values.par_chunks_exact_mut(Self::NUM_COLS * Self::ROWS_PER_EVENT).zip(events).for_each(
            |(rows, (syscall_event, event))| {
                Self::event_to_rows(syscall_event, event, rows, &mut ());
            },
        );
    }

    fn generate_dependencies(&self, input: &Self::Record, output: &mut Self::Record) {
        let events = input.get_precompile_events(SyscallCode::ML_DSA_NTT);
        generate_byte_lookup_counts(
            events,
            output,
            Self::NUM_COLS * Self::ROWS_PER_EVENT,
            Self::event_to_rows::<F>,
        );
    }

    fn included(&self, shard: &Self::Record) -> bool {
        if let Some(shape) = shard.shape.as_ref() {
            shape.included::<F, _>(self)
        } else {
            !shard.get_precompile_events(SyscallCode::ML_DSA_NTT).is_empty()
        }
    }
}

impl MlDsaNttChip {
    const ROWS_PER_EVENT: usize = 256;
    const NUM_COLS: usize = size_of::<MlDsaNttCols<u8>>();

    fn event_to_rows<F: PrimeField32>(
        syscall_event: &SyscallEvent,
        event: &PrecompileEvent,
        rows: &mut [F],
        blu: &mut impl ByteRecord,
    ) {
        if syscall_event.trap_error.is_some() {
            return;
        }
        let PrecompileEvent::MlDsaNtt(event) = event else { unreachable!() };
        let mut poly = [0; 256];
        for (pair, memory) in poly.as_chunks_mut::<2>().0.iter_mut().zip(&event.memory_records) {
            let word = if syscall_event.arg2 == 0 { memory.prev_value } else { memory.value };
            pair[0] = word as u32;
            pair[1] = (word >> 32) as u32;
        }

        ml_dsa_forward(&mut poly, |k, j, x, y| {
            let stage = k.ilog2();
            let parent = k >> (stage % 2);
            let log = 6 - parent.ilog2();
            let len = 1usize << log;
            let row = stage as usize / 2 * 64 + (parent - (1 << parent.ilog2())) * len + j % len;
            let width = Self::NUM_COLS;
            let cols: &mut MlDsaNttCols<F> = rows[row * width..(row + 1) * width].borrow_mut();
            let lane = if stage % 2 == 0 { j / len } else { 2 + k % 2 };
            let gate = &mut cols.gates[lane];
            let z = ML_DSA_ZETAS[k];
            let product = u64::from(y) * u64::from(z) + u64::from(x);
            let d = (product / u64::from(Q)) as u32;
            let u = (product % u64::from(Q)) as u32;
            let v = (2 * x + Q - u) % Q;
            let c0 = (i64::from((y % B) * (z % B) + x) - i64::from(u + (d % B) * (Q % B)))
                / i64::from(B);
            let c1 = i64::from((d / B) * (Q / B)) - i64::from((y / B) * (z / B));
            let carries = [(c0 + i64::from(BIAS0)) as u16, (c1 + i64::from(BIAS1)) as u16];
            blu.add_bit_range_check(carries[0], 15);
            blu.add_bit_range_check(carries[1], 12);
            if lane == 0 {
                blu.add_bit_range_check(j as u16, log as u8);
                cols.real = F::one();
                cols.clk = clock(syscall_event.clk);
                cols.k = F::from_canonical_usize(k);
                cols.j = F::from_canonical_usize(j);
                cols.len = F::from_canonical_usize(len);
                cols.log_len = F::from_canonical_u32(log);
                cols.z = [k, 2 * k, 2 * k + 1].map(|idx| split(ML_DSA_ZETAS[idx], &mut ()));
            }
            if lane < 2 {
                cols.x[lane] = F::from_canonical_u32(x);
                cols.y[lane] = split(y, blu);
            }
            gate.quotient = split(d, blu);
            gate.u = split(u, blu);
            gate.v = split(v, blu);
            gate.carry = carries.map(F::from_canonical_u16);
            gate.wrap = match (u + v).cmp(&(2 * x)) {
                std::cmp::Ordering::Less => -F::one(),
                std::cmp::Ordering::Equal => F::zero(),
                std::cmp::Ordering::Greater => F::one(),
            };
        });
    }
}

impl<F: PrimeField32, M: TrustMode> MachineAir<F> for MlDsaNttControlChip<M> {
    type Record = ExecutionRecord;

    type Program = Program;

    fn name(&self) -> &'static str {
        if M::IS_TRUSTED {
            "MlDsaNttControl"
        } else {
            "MlDsaNttControlUser"
        }
    }

    fn num_rows(&self, input: &Self::Record) -> Option<usize> {
        if input.program.enable_untrusted_programs == M::IS_TRUSTED {
            return Some(0);
        }

        let events = input.get_precompile_events(SyscallCode::ML_DSA_NTT);
        let nb_rows = events.len() * Self::ROWS_PER_EVENT;
        let size_log2 = input.fixed_log2_rows::<F, _>(self);
        let padded_nb_rows = next_multiple_of_32(nb_rows, size_log2);
        Some(padded_nb_rows)
    }

    fn generate_trace_into(
        &self,
        input: &ExecutionRecord,
        _: &mut ExecutionRecord,
        buffer: &mut [MaybeUninit<F>],
    ) {
        if input.program.enable_untrusted_programs == M::IS_TRUSTED {
            return;
        }

        let events = input.get_precompile_events(SyscallCode::ML_DSA_NTT);
        let values = initialize(buffer);
        values.par_chunks_exact_mut(Self::NUM_COLS * Self::ROWS_PER_EVENT).zip(events).for_each(
            |(rows, (syscall_event, event))| {
                Self::event_to_rows(syscall_event, event, rows, &mut ());
            },
        );
    }

    fn generate_dependencies(&self, input: &Self::Record, output: &mut Self::Record) {
        if input.program.enable_untrusted_programs == M::IS_TRUSTED {
            return;
        }

        let events = input.get_precompile_events(SyscallCode::ML_DSA_NTT);
        generate_byte_lookup_counts(
            events,
            output,
            Self::NUM_COLS * Self::ROWS_PER_EVENT,
            Self::event_to_rows::<F>,
        );
    }

    fn included(&self, shard: &Self::Record) -> bool {
        if shard.program.enable_untrusted_programs == M::IS_TRUSTED {
            return false;
        }

        if let Some(shape) = shard.shape.as_ref() {
            shape.included::<F, _>(self)
        } else {
            !shard.get_precompile_events(SyscallCode::ML_DSA_NTT).is_empty()
        }
    }
}

impl<M: TrustMode> MlDsaNttControlChip<M> {
    const ROWS_PER_EVENT: usize = 128;
    const NUM_COLS: usize = size_of::<MlDsaNttControlCols<u8, M>>();

    fn event_to_rows<F: PrimeField32>(
        syscall_event: &SyscallEvent,
        event: &PrecompileEvent,
        rows: &mut [F],
        blu: &mut impl ByteRecord,
    ) {
        let PrecompileEvent::MlDsaNtt(event) = event else { unreachable!() };
        let ptr = syscall_event.arg1;
        for (idx, row) in rows.chunks_mut(Self::NUM_COLS).enumerate() {
            if idx == 0 && !M::IS_TRUSTED {
                let cols: &mut MlDsaNttControlCols<F, UserMode> = row.borrow_mut();
                let mut is_not_trap = true;
                cols.prot.populate(
                    blu,
                    ptr,
                    ptr + 1016,
                    syscall_event.clk,
                    PROT_READ | PROT_WRITE,
                    &event.page_prot_records,
                    &mut is_not_trap,
                    &mut 0,
                );
                assert_eq!(is_not_trap, syscall_event.trap_error.is_none());
            }
            let cols: &mut MlDsaNttControlCols<F, M> = row.borrow_mut();
            cols.real = F::one();
            cols.first = F::from_bool(idx == 0);
            cols.last = F::from_bool(idx == Self::ROWS_PER_EVENT - 1);
            cols.clk = clock(syscall_event.clk);
            cols.inverse = F::from_canonical_u64(syscall_event.arg2);
            if idx == 0 {
                cols.ptr.populate(blu, ptr, 1024);
            } else {
                cols.ptr.addr = sp1_hypercube::addr_to_limbs(ptr);
            }
            let word_idx = Self::ROWS_PER_EVENT - 1 - idx;
            cols.addr.populate(blu, ptr, 8 * word_idx as u64);
            if syscall_event.trap_error.is_some() {
                break;
            }
            cols.idx = F::from_canonical_usize(idx);
            cols.hi[idx / 16] = F::one();
            cols.lo[idx % 16] = F::one();
            cols.roots = [ML_DSA_ZETAS[idx], ML_DSA_ZETAS[idx + 128]].map(|root| split(root, blu));
            if idx != 0 {
                let log = 7 - idx.ilog2();
                cols.len = F::from_canonical_u32(1 << log);
                cols.log_len = F::from_canonical_u32(log);
            }
            let mem = event.memory_records[word_idx];
            cols.memory.populate(MemoryRecordEnum::Write(mem), blu);
            cols.output = Word::from(mem.value);
            for (side, word) in [mem.prev_value, mem.value].iter().enumerate() {
                for i in 0..2 {
                    let x = (word >> (32 * i)) as u32;
                    let complement = Q - 1 - x;
                    blu.add_u16_range_check(x as u16);
                    blu.add_bit_range_check((x >> 16) as u16, 7);
                    blu.add_u16_range_check(complement as u16);
                    blu.add_bit_range_check((complement >> 16) as u16, 7);
                    cols.diff_hi[side][i] = F::from_canonical_u32(complement >> 16);
                    if side as u64 == syscall_event.arg2 {
                        cols.input_coeffs[i] = F::from_canonical_u32(x);
                    }
                }
            }
        }
    }
}

fn split<F: PrimeField32>(value: u32, blu: &mut impl ByteRecord) -> [F; 2] {
    blu.add_bit_range_check((value % B) as u16, 14);
    blu.add_bit_range_check((value / B) as u16, 9);
    [F::from_canonical_u32(value % B), F::from_canonical_u32(value / B)]
}
