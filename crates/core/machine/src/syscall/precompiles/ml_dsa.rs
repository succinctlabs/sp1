//! Helpers shared by the ML-DSA precompiles.
use rayon::prelude::*;
use slop_algebra::PrimeField32;
use sp1_core_executor::{
    events::{ByteLookupCounts, PrecompileEvent, SyscallEvent},
    ExecutionRecord, SyscallCode,
};
use std::mem::MaybeUninit;

pub(super) fn clock<F: PrimeField32>(clk: u64) -> [F; 2] {
    [F::from_canonical_u64(clk >> 24), F::from_canonical_u64(clk & 0xffffff)]
}

pub(super) fn initialize<F: PrimeField32>(buffer: &mut [MaybeUninit<F>]) -> &mut [F] {
    buffer.fill(MaybeUninit::new(F::zero()));
    // SAFETY: the entire buffer was initialized above, including padding rows.
    unsafe { std::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast(), buffer.len()) }
}

// Aggregate range checks in bounded batches. Each worker reuses its scratch
// buffer across transforms and only merges nonzero counters into the record.
pub(super) fn dependencies<F: PrimeField32>(
    code: SyscallCode,
    input: &ExecutionRecord,
    output: &mut ExecutionRecord,
    size: usize,
    populate: impl Fn(&SyscallEvent, &PrecompileEvent, &mut [F], &mut ByteLookupCounts) + Sync,
) {
    let events = input.get_precompile_events(code);
    let batches = events
        .par_chunks(events.len().div_ceil(8).max(8))
        .map(|batch| {
            let mut rows = vec![F::zero(); size];
            let mut counts = ByteLookupCounts::default();
            for (sys, op) in batch {
                populate(sys, op, &mut rows, &mut counts);
            }
            counts.finish()
        })
        .collect::<Vec<_>>();
    output.add_byte_lookup_counts(batches.into_iter().flatten());
}

#[cfg(test)]
#[tokio::test]
async fn test_ml_dsa_program_prove() {
    use crate::{io::SP1Stdin, utils};
    use sp1_core_executor::{events::ML_DSA_Q, Program};
    use std::sync::Arc;
    use test_artifacts::ML_DSA_ELF;

    let program = Arc::new(Program::from(&ML_DSA_ELF).unwrap());
    let mut output = utils::run_test(program, SP1Stdin::new()).await.unwrap();
    assert_eq!(output.read::<u64>(), 255);
    let acc = output.read::<Vec<u64>>();
    assert_eq!(acc.len(), 256);
    // Evaluate X directly in FIPS 204 bit-reversed order, independently of the NTT.
    for (i, &value) in acc.iter().enumerate() {
        let exponent = 2 * u32::from((i as u8).reverse_bits()) + 1;
        let root = (0..exponent).fold(1u64, |x, _| x * 1753 % u64::from(ML_DSA_Q));
        let sample = match i {
            0 => 2,
            255 => 0, // The rejected candidate leaves the last accumulator untouched.
            _ => 0x010101,
        };
        assert_eq!(value, 7 + sample * root);
    }
}
