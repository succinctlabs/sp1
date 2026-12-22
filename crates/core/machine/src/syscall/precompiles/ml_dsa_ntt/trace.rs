use super::super::ml_dsa::{clock, dependencies, initialize};
use super::{
    controller::MlDsaNttControlCols, MlDsaNttChip, MlDsaNttCols, MlDsaNttControlChip, B, BIAS0,
    BIAS1, Q,
};
use crate::{utils::next_multiple_of_32, TrustMode, UserMode};
use rayon::prelude::*;
use slop_algebra::PrimeField32;
use sp1_core_executor::{
    events::{
        ml_dsa_forward, ByteRecord, MemoryRecordEnum, MlDsaNttEvent, PrecompileEvent, SyscallEvent,
        ML_DSA_ZETAS,
    },
    ExecutionRecord, Program, SyscallCode,
};
use sp1_hypercube::{air::MachineAir, Word};
use sp1_primitives::consts::{PROT_READ, PROT_WRITE};
use std::{borrow::BorrowMut, mem::MaybeUninit};

const CODE: SyscallCode = SyscallCode::ML_DSA_NTT;

fn split<F: PrimeField32>(value: u32, record: &mut impl ByteRecord) -> [F; 2] {
    record.add_bit_range_check((value % B) as u16, 14);
    record.add_bit_range_check((value / B) as u16, 9);
    [F::from_canonical_u32(value % B), F::from_canonical_u32(value / B)]
}

fn event(op: &PrecompileEvent) -> &MlDsaNttEvent {
    let PrecompileEvent::MlDsaNtt(event) = op else { unreachable!() };
    event
}

fn butterflies<F: PrimeField32>(
    sys: &SyscallEvent,
    op: &PrecompileEvent,
    rows: &mut [F],
    record: &mut impl ByteRecord,
) {
    if sys.trap_error.is_some() {
        return;
    }
    let mut poly = [0; 256];
    for (pair, memory) in poly.as_chunks_mut::<2>().0.iter_mut().zip(&event(op).memory_records) {
        let word = if sys.arg2 == 0 { memory.prev_value } else { memory.value };
        pair[0] = word as u32;
        pair[1] = (word >> 32) as u32;
    }

    ml_dsa_forward(&mut poly, |k, j, x, y| {
        let stage = k.ilog2();
        let parent = k >> (stage % 2);
        let log = 6 - parent.ilog2();
        let len = 1usize << log;
        let row = stage as usize / 2 * 64 + (parent - (1 << parent.ilog2())) * len + j % len;
        let width = size_of::<MlDsaNttCols<u8>>();
        let local: &mut MlDsaNttCols<F> = rows[row * width..(row + 1) * width].borrow_mut();
        let lane = if stage % 2 == 0 { j / len } else { 2 + k % 2 };
        let gate = &mut local.gates[lane];
        let z = ML_DSA_ZETAS[k];
        let product = u64::from(y) * u64::from(z) + u64::from(x);
        let d = (product / u64::from(Q)) as u32;
        let u = (product % u64::from(Q)) as u32;
        let v = (2 * x + Q - u) % Q;
        let c0 =
            (i64::from((y % B) * (z % B) + x) - i64::from(u + (d % B) * (Q % B))) / i64::from(B);
        let c1 = i64::from((d / B) * (Q / B)) - i64::from((y / B) * (z / B));
        let carries = [(c0 + i64::from(BIAS0)) as u16, (c1 + i64::from(BIAS1)) as u16];
        record.add_bit_range_check(carries[0], 15);
        record.add_bit_range_check(carries[1], 12);
        if lane == 0 {
            record.add_bit_range_check(j as u16, log as u8);
            local.real = F::one();
            local.clk = clock(sys.clk);
            local.k = F::from_canonical_usize(k);
            local.j = F::from_canonical_usize(j);
            local.len = F::from_canonical_usize(len);
            local.log_len = F::from_canonical_u32(log);
            local.z = [k, 2 * k, 2 * k + 1].map(|idx| split(ML_DSA_ZETAS[idx], &mut ()));
        }
        if lane < 2 {
            local.x[lane] = F::from_canonical_u32(x);
            local.y[lane] = split(y, record);
        }
        gate.quotient = split(d, record);
        gate.u = split(u, record);
        gate.v = split(v, record);
        gate.carry = carries.map(F::from_canonical_u16);
        gate.wrap = match (u + v).cmp(&(2 * x)) {
            std::cmp::Ordering::Less => -F::one(),
            std::cmp::Ordering::Equal => F::zero(),
            std::cmp::Ordering::Greater => F::one(),
        };
    });
}

impl<F: PrimeField32> MachineAir<F> for MlDsaNttChip {
    type Record = ExecutionRecord;
    type Program = Program;

    fn name(&self) -> &'static str {
        "MlDsaNtt"
    }

    fn num_rows(&self, input: &ExecutionRecord) -> Option<usize> {
        Some(next_multiple_of_32(
            input.get_precompile_events(CODE).len() * 256,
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
        dependencies::<F>(CODE, input, output, 256 * size_of::<MlDsaNttCols<u8>>(), butterflies);
    }

    fn generate_trace_into(
        &self,
        input: &ExecutionRecord,
        _: &mut ExecutionRecord,
        buffer: &mut [MaybeUninit<F>],
    ) {
        initialize(buffer)
            .par_chunks_exact_mut(256 * size_of::<MlDsaNttCols<u8>>())
            .zip(input.get_precompile_events(CODE))
            .for_each(|(rows, (sys, op))| butterflies(sys, op, rows, &mut ()));
    }
}

fn control<F: PrimeField32, M: TrustMode>(
    sys: &SyscallEvent,
    op: &PrecompileEvent,
    rows: &mut [F],
    record: &mut impl ByteRecord,
) {
    let e = event(op);
    let ptr = sys.arg1;
    for (idx, row) in rows.chunks_mut(size_of::<MlDsaNttControlCols<u8, M>>()).enumerate() {
        if idx == 0 && !M::IS_TRUSTED {
            let local: &mut MlDsaNttControlCols<F, UserMode> = row.borrow_mut();
            let mut ok = true;
            local.prot.populate(
                record,
                ptr,
                ptr + 1016,
                sys.clk,
                PROT_READ | PROT_WRITE,
                &e.page_prot_records,
                &mut ok,
                &mut 0,
            );
            assert_eq!(ok, sys.trap_error.is_none());
        }
        let local: &mut MlDsaNttControlCols<F, M> = row.borrow_mut();
        local.real = F::one();
        local.first = F::from_bool(idx == 0);
        local.last = F::from_bool(idx == 127);
        local.clk = clock(sys.clk);
        local.inverse = F::from_canonical_u64(sys.arg2);
        if idx == 0 {
            local.ptr.populate(record, ptr, 1024);
        } else {
            local.ptr.addr = sp1_hypercube::addr_to_limbs(ptr);
        }
        let word_idx = 127 - idx;
        local.addr.populate(record, ptr, 8 * word_idx as u64);
        if sys.trap_error.is_some() {
            break;
        }
        local.idx = F::from_canonical_usize(idx);
        local.hi[idx / 16] = F::one();
        local.lo[idx % 16] = F::one();
        local.roots = [ML_DSA_ZETAS[idx], ML_DSA_ZETAS[idx + 128]].map(|root| split(root, record));
        if idx != 0 {
            let log = 7 - idx.ilog2();
            local.len = F::from_canonical_u32(1 << log);
            local.log_len = F::from_canonical_u32(log);
        }
        let mem = e.memory_records[word_idx];
        local.memory.populate(MemoryRecordEnum::Write(mem), record);
        local.output = Word::from(mem.value);
        for (side, word) in [mem.prev_value, mem.value].iter().enumerate() {
            for i in 0..2 {
                let x = (word >> (32 * i)) as u32;
                let complement = Q - 1 - x;
                record.add_u16_range_check(x as u16);
                record.add_bit_range_check((x >> 16) as u16, 7);
                record.add_u16_range_check(complement as u16);
                record.add_bit_range_check((complement >> 16) as u16, 7);
                local.diff_hi[side][i] = F::from_canonical_u32(complement >> 16);
                if side as u64 == sys.arg2 {
                    local.input_coeffs[i] = F::from_canonical_u32(x);
                }
            }
        }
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

    fn num_rows(&self, input: &ExecutionRecord) -> Option<usize> {
        if input.program.enable_untrusted_programs == M::IS_TRUSTED {
            return Some(0);
        }
        Some(next_multiple_of_32(
            input.get_precompile_events(CODE).len() * 128,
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
            128 * size_of::<MlDsaNttControlCols<u8, M>>(),
            control::<F, M>,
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
            .par_chunks_exact_mut(128 * size_of::<MlDsaNttControlCols<u8, M>>())
            .zip(input.get_precompile_events(CODE))
            .for_each(|(rows, (sys, op))| control::<F, M>(sys, op, rows, &mut ()));
    }
}
