use super::super::ml_dsa::{clock, dependencies, initialize};
use super::{MlDsaMacChip, MlDsaMacCols, MlDsaSampleChip, MlDsaSampleCols, Q};
use crate::{utils::next_multiple_of_32, TrustMode, UserMode};
use rayon::prelude::*;
use slop_algebra::PrimeField32;
use sp1_core_executor::{
    events::{ByteRecord, MemoryRecordEnum, MlDsaMacEvent, PrecompileEvent, SyscallEvent},
    ExecutionRecord, Program, SyscallCode,
};
use sp1_hypercube::{air::MachineAir, Word};
use sp1_primitives::consts::{PROT_READ, PROT_WRITE};
use std::{borrow::BorrowMut, mem::MaybeUninit};

const CODE: SyscallCode = SyscallCode::ML_DSA_MAC;

fn event(op: &PrecompileEvent) -> &MlDsaMacEvent {
    let PrecompileEvent::MlDsaMac(e) = op else { unreachable!() };
    e
}

fn candidate(e: &MlDsaMacEvent, i: usize) -> u32 {
    let bit = i * 24;
    let mut bits = e.inputs[bit / 64].value >> (bit % 64);
    if bit % 64 > 40 {
        bits |= e.inputs[bit / 64 + 1].value << (64 - bit % 64);
    }
    bits as u32 & 0xffffff
}

fn products<F: PrimeField32>(
    sys: &SyscallEvent,
    op: &PrecompileEvent,
    rows: &mut [F],
    record: &mut impl ByteRecord,
) {
    if sys.trap_error.is_some() {
        return;
    }
    let e = event(op);
    let mut samples = (0..256).map(|i| candidate(e, i) & 0x7fffff).filter(|&x| x < Q);
    for (idx, row) in rows.chunks_mut(size_of::<MlDsaMacCols<u8>>()).enumerate() {
        let local: &mut MlDsaMacCols<F> = row.borrow_mut();
        local.real = F::one();
        local.last = F::from_bool(idx == 127);
        local.clk = clock(sys.clk);
        local.idx = F::from_canonical_usize(idx);
        local.ptr = sp1_hypercube::addr_to_limbs(sys.arg1);
        record.add_bit_range_check(idx as u16, 7);
        let z_pair = e.inputs[96 + idx];
        local.z.populate(MemoryRecordEnum::Read(z_pair), record);
        for (i, lane) in local.lanes.iter_mut().enumerate() {
            let mem = e.outputs[2 * idx + i];
            lane.acc.populate(MemoryRecordEnum::Write(mem), record);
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
                record.add_bit_range_check(value as u16, bits);
            }
            for j in 0..4 {
                record.add_u16_range_check((mem.value >> (16 * j)) as u16);
            }
        }
    }
}

fn sample<F: PrimeField32, M: TrustMode>(
    sys: &SyscallEvent,
    op: &PrecompileEvent,
    rows: &mut [F],
    record: &mut impl ByteRecord,
) {
    let e = event(op);
    let ptr = sys.arg1;
    let mut n = 0;
    for (idx, row) in rows.chunks_mut(size_of::<MlDsaSampleCols<u8, M>>()).enumerate() {
        if idx == 0 && !M::IS_TRUSTED {
            let local: &mut MlDsaSampleCols<F, UserMode> = row.borrow_mut();
            let mut ok = true;
            local.prot.populate(
                record,
                ptr,
                ptr + 3840,
                sys.clk,
                PROT_READ | PROT_WRITE,
                &e.page_prot_records,
                &mut ok,
                &mut 0,
            );
            assert_eq!(ok, sys.trap_error.is_none());
        }
        let local: &mut MlDsaSampleCols<F, M> = row.borrow_mut();
        local.real = F::one();
        local.first = F::from_bool(idx == 0);
        local.last = F::from_bool(idx == 31);
        local.clk = clock(sys.clk);
        if idx == 0 {
            local.ptr.populate(record, ptr, 3848);
            record.add_bit_range_check((ptr as u16) >> 12, 4);
        } else {
            local.ptr.addr = sp1_hypercube::addr_to_limbs(ptr);
        }
        if sys.trap_error.is_some() {
            break;
        }
        local.idx = F::from_canonical_usize(idx);
        record.add_bit_range_check(idx as u16, 5);
        local.prefix = F::from_canonical_usize(n);
        for i in 0..3 {
            local.random[i].populate(MemoryRecordEnum::Read(e.inputs[3 * idx + i]), record);
        }
        for (j, c) in local.candidates.iter_mut().enumerate() {
            let raw = candidate(e, idx * 8 + j);
            let x = raw & 0x7fffff;
            let d = (x + (1 << 23) - Q) & 0x7fffff;
            c.lo = F::from_canonical_u16(x as u16);
            c.hi = F::from_canonical_u32(x >> 16);
            c.top = F::from_bool(raw >> 23 != 0);
            c.accept = F::from_bool(x < Q);
            c.diff_hi = F::from_canonical_u32(d >> 16);
            n += usize::from(x < Q);
            if j % 2 == 1 {
                record.add_bit_range_check((x & 255) as u16, 8);
            }
            for v in [x, d] {
                record.add_u16_range_check(v as u16);
                record.add_bit_range_check((v >> 16) as u16, 7);
            }
        }
        if idx == 31 {
            local.count.populate(MemoryRecordEnum::Write(e.outputs[256]), record);
        }
    }
}

impl<F: PrimeField32> MachineAir<F> for MlDsaMacChip {
    type Record = ExecutionRecord;
    type Program = Program;

    fn name(&self) -> &'static str {
        "MlDsaMac"
    }

    fn num_rows(&self, input: &ExecutionRecord) -> Option<usize> {
        Some(next_multiple_of_32(
            input.get_precompile_events(CODE).len() * 128,
            input.fixed_log2_rows::<F, _>(self),
        ))
    }

    fn included(&self, input: &ExecutionRecord) -> bool {
        input.shape.as_ref().map_or_else(
            || !input.get_precompile_events(CODE).is_empty(),
            |s| s.included::<F, _>(self),
        )
    }

    fn generate_dependencies(&self, input: &ExecutionRecord, output: &mut ExecutionRecord) {
        dependencies::<F>(CODE, input, output, 128 * size_of::<MlDsaMacCols<u8>>(), products);
    }

    fn generate_trace_into(
        &self,
        input: &ExecutionRecord,
        _: &mut ExecutionRecord,
        buffer: &mut [MaybeUninit<F>],
    ) {
        initialize(buffer)
            .par_chunks_exact_mut(128 * size_of::<MlDsaMacCols<u8>>())
            .zip(input.get_precompile_events(CODE))
            .for_each(|(rows, (sys, op))| products(sys, op, rows, &mut ()));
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

    fn num_rows(&self, input: &ExecutionRecord) -> Option<usize> {
        if input.program.enable_untrusted_programs == M::IS_TRUSTED {
            return Some(0);
        }
        Some(next_multiple_of_32(
            input.get_precompile_events(CODE).len() * 32,
            input.fixed_log2_rows::<F, _>(self),
        ))
    }

    fn included(&self, input: &ExecutionRecord) -> bool {
        input.program.enable_untrusted_programs != M::IS_TRUSTED
            && input.shape.as_ref().map_or_else(
                || !input.get_precompile_events(CODE).is_empty(),
                |s| s.included::<F, _>(self),
            )
    }

    fn generate_dependencies(&self, input: &ExecutionRecord, output: &mut ExecutionRecord) {
        if input.program.enable_untrusted_programs == M::IS_TRUSTED {
            return;
        }
        dependencies::<F>(
            CODE,
            input,
            output,
            32 * size_of::<MlDsaSampleCols<u8, M>>(),
            sample::<F, M>,
        );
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
        initialize(buffer)
            .par_chunks_exact_mut(32 * size_of::<MlDsaSampleCols<u8, M>>())
            .zip(input.get_precompile_events(CODE))
            .for_each(|(rows, (sys, op))| sample::<F, M>(sys, op, rows, &mut ()));
    }
}
