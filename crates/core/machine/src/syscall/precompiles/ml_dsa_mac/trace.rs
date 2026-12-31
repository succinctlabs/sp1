use super::super::ml_dsa::{clock, generate_byte_lookup_counts, initialize};
use super::{MlDsaMacChip, MlDsaMacCols, MlDsaSampleChip, MlDsaSampleCols, Q};
use crate::{utils::next_multiple_of_32, TrustMode, UserMode};
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};
use slop_algebra::PrimeField32;
use sp1_core_executor::{
    events::{ByteRecord, MemoryRecordEnum, MlDsaMacEvent, PrecompileEvent, SyscallEvent},
    ExecutionRecord, Program, SyscallCode,
};
use sp1_hypercube::{air::MachineAir, Word};
use sp1_primitives::consts::{PROT_READ, PROT_WRITE};
use std::{borrow::BorrowMut, mem::MaybeUninit};

impl<F: PrimeField32> MachineAir<F> for MlDsaMacChip {
    type Record = ExecutionRecord;

    type Program = Program;

    fn name(&self) -> &'static str {
        "MlDsaMac"
    }

    fn num_rows(&self, input: &Self::Record) -> Option<usize> {
        let events = input.get_precompile_events(SyscallCode::ML_DSA_MAC);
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
        let events = input.get_precompile_events(SyscallCode::ML_DSA_MAC);
        let values = initialize(buffer);
        values.par_chunks_exact_mut(Self::NUM_COLS * Self::ROWS_PER_EVENT).zip(events).for_each(
            |(rows, (syscall_event, event))| {
                Self::event_to_rows(syscall_event, event, rows, &mut ());
            },
        );
    }

    fn generate_dependencies(&self, input: &Self::Record, output: &mut Self::Record) {
        let events = input.get_precompile_events(SyscallCode::ML_DSA_MAC);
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
            !shard.get_precompile_events(SyscallCode::ML_DSA_MAC).is_empty()
        }
    }
}

impl MlDsaMacChip {
    const ROWS_PER_EVENT: usize = 128;
    const NUM_COLS: usize = size_of::<MlDsaMacCols<u8>>();

    fn event_to_rows<F: PrimeField32>(
        syscall_event: &SyscallEvent,
        event: &PrecompileEvent,
        rows: &mut [F],
        blu: &mut impl ByteRecord,
    ) {
        if syscall_event.trap_error.is_some() {
            return;
        }
        let PrecompileEvent::MlDsaMac(event) = event else { unreachable!() };
        let mut samples = (0..256).map(|i| candidate(event, i) & 0x7fffff).filter(|&x| x < Q);
        for (idx, row) in rows.chunks_mut(Self::NUM_COLS).enumerate() {
            let cols: &mut MlDsaMacCols<F> = row.borrow_mut();
            cols.real = F::one();
            cols.last = F::from_bool(idx == Self::ROWS_PER_EVENT - 1);
            cols.clk = clock(syscall_event.clk);
            cols.idx = F::from_canonical_usize(idx);
            cols.ptr = sp1_hypercube::addr_to_limbs(syscall_event.arg1);
            blu.add_bit_range_check(idx as u16, 7);
            let z_pair = event.inputs[96 + idx];
            cols.z.populate(MemoryRecordEnum::Read(z_pair), blu);
            for (i, lane) in cols.lanes.iter_mut().enumerate() {
                let mem = event.outputs[2 * idx + i];
                lane.acc.populate(MemoryRecordEnum::Write(mem), blu);
                lane.out = Word::from(mem.value);
                let sample = samples.next();
                lane.used = F::from_bool(sample.is_some());
                let x = u64::from(sample.unwrap_or(0));
                let z = (z_pair.value >> (32 * i)) & 0xffff_ffff;
                let (x0, x1) = (x as i64 & 4095, x as i64 >> 12);
                let (z0, z1) = (z as i64 & 4095, z as i64 >> 12);
                lane.x = [x0, x1].map(|v| F::from_canonical_u16(v as u16));
                lane.z_lo = F::from_canonical_u16(z0 as u16);

                let delta = |j: usize| {
                    let limb = |w: u64| ((w >> (16 * j)) & 65535) as i64;
                    limb(mem.prev_value) - limb(mem.value)
                };
                let c0 = (delta(0) + x0 * z0) >> 12;
                let c1 = (delta(1) * 16 + x0 * z1 + x1 * z0 + c0) >> 12;
                let c2 = (delta(2) * 256 + x1 * z1 + c1) >> 24;
                lane.carry = [c0 + 16, c1 + 256, c2].map(|v| F::from_canonical_u16(v as u16));
                for (value, bits) in [
                    ((z >> 16) as i64, 7),
                    (x0, 12),
                    (x1, 11),
                    (z0, 12),
                    (z1, 11),
                    (c0 + 16, 13),
                    (c1 + 256, 13),
                ] {
                    blu.add_bit_range_check(value as u16, bits);
                }
                for j in 0..4 {
                    blu.add_u16_range_check((mem.value >> (16 * j)) as u16);
                }
            }
        }
    }
}

impl<F: PrimeField32, M: TrustMode> MachineAir<F> for MlDsaSampleChip<M> {
    type Record = ExecutionRecord;

    type Program = Program;

    fn name(&self) -> &'static str {
        if M::IS_TRUSTED {
            "MlDsaSample"
        } else {
            "MlDsaSampleUser"
        }
    }

    fn num_rows(&self, input: &Self::Record) -> Option<usize> {
        if input.program.enable_untrusted_programs == M::IS_TRUSTED {
            return Some(0);
        }

        let events = input.get_precompile_events(SyscallCode::ML_DSA_MAC);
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

        let events = input.get_precompile_events(SyscallCode::ML_DSA_MAC);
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

        let events = input.get_precompile_events(SyscallCode::ML_DSA_MAC);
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
            !shard.get_precompile_events(SyscallCode::ML_DSA_MAC).is_empty()
        }
    }
}

impl<M: TrustMode> MlDsaSampleChip<M> {
    const ROWS_PER_EVENT: usize = 32;
    const NUM_COLS: usize = size_of::<MlDsaSampleCols<u8, M>>();

    fn event_to_rows<F: PrimeField32>(
        syscall_event: &SyscallEvent,
        event: &PrecompileEvent,
        rows: &mut [F],
        blu: &mut impl ByteRecord,
    ) {
        let PrecompileEvent::MlDsaMac(event) = event else { unreachable!() };
        let ptr = syscall_event.arg1;
        let mut num_accepted = 0;
        for (idx, row) in rows.chunks_mut(Self::NUM_COLS).enumerate() {
            if idx == 0 && !M::IS_TRUSTED {
                let cols: &mut MlDsaSampleCols<F, UserMode> = row.borrow_mut();
                let mut is_not_trap = true;
                cols.prot.populate(
                    blu,
                    ptr,
                    ptr + 3840,
                    syscall_event.clk,
                    PROT_READ | PROT_WRITE,
                    &event.page_prot_records,
                    &mut is_not_trap,
                    &mut 0,
                );
                assert_eq!(is_not_trap, syscall_event.trap_error.is_none());
            }
            let cols: &mut MlDsaSampleCols<F, M> = row.borrow_mut();
            cols.real = F::one();
            cols.first = F::from_bool(idx == 0);
            cols.last = F::from_bool(idx == Self::ROWS_PER_EVENT - 1);
            cols.clk = clock(syscall_event.clk);
            if idx == 0 {
                cols.ptr.populate(blu, ptr, 3848);
                blu.add_bit_range_check((ptr as u16) >> 12, 4);
            } else {
                cols.ptr.addr = sp1_hypercube::addr_to_limbs(ptr);
            }
            if syscall_event.trap_error.is_some() {
                break;
            }
            cols.idx = F::from_canonical_usize(idx);
            blu.add_bit_range_check(idx as u16, 5);
            cols.prefix = F::from_canonical_usize(num_accepted);
            for i in 0..3 {
                cols.random[i].populate(MemoryRecordEnum::Read(event.inputs[3 * idx + i]), blu);
            }
            for (j, c) in cols.candidates.iter_mut().enumerate() {
                let raw = candidate(event, idx * 8 + j);
                let x = raw & 0x7fffff;
                let d = (x + (1 << 23) - Q) & 0x7fffff;
                c.lo = F::from_canonical_u16(x as u16);
                c.hi = F::from_canonical_u32(x >> 16);
                c.top = F::from_bool(raw >> 23 != 0);
                c.accept = F::from_bool(x < Q);
                c.diff_hi = F::from_canonical_u32(d >> 16);
                num_accepted += usize::from(x < Q);
                if j % 2 == 1 {
                    blu.add_bit_range_check((x & 255) as u16, 8);
                }
                for v in [x, d] {
                    blu.add_u16_range_check(v as u16);
                    blu.add_bit_range_check((v >> 16) as u16, 7);
                }
            }
            if idx == Self::ROWS_PER_EVENT - 1 {
                cols.count.populate(MemoryRecordEnum::Write(event.outputs[256]), blu);
            }
        }
    }
}

fn candidate(event: &MlDsaMacEvent, i: usize) -> u32 {
    let bit = i * 24;
    let mut bits = event.inputs[bit / 64].value >> (bit % 64);
    if bit % 64 > 40 {
        bits |= event.inputs[bit / 64 + 1].value << (64 - bit % 64);
    }
    bits as u32 & 0xffffff
}
