pub mod concurrency;
mod logger;
mod prove;
mod span;
#[cfg(test)]
mod test;
mod zerocheck_unit_test;

pub use logger::*;
pub use prove::*;
use slop_algebra::{AbstractField, Field};
pub use span::*;
#[cfg(test)]
pub use test::*;
pub use zerocheck_unit_test::*;

use sp1_hypercube::{air::SP1AirBuilder, Word};
pub use sp1_primitives::consts::{
    bytes_to_words_le, bytes_to_words_le_vec, num_to_comma_separated, words_to_bytes_le,
    words_to_bytes_le_vec,
};
use sp1_primitives::{consts::WORD_BYTE_SIZE, utils::reverse_bits_len};

pub use sp1_hypercube::{indices_arr, next_multiple_of_32, pad_rows_fixed};

pub fn limbs_to_words<AB: SP1AirBuilder>(limbs: Vec<AB::Var>) -> Vec<Word<AB::Expr>> {
    let base = AB::Expr::from_canonical_u32(1 << 8);
    let result_words: Vec<Word<AB::Expr>> = limbs
        .as_chunks::<WORD_BYTE_SIZE>()
        .0
        .iter()
        .map(|l| {
            Word([
                l[0] + l[1] * base.clone(),
                l[2] + l[3] * base.clone(),
                l[4] + l[5] * base.clone(),
                l[6] + l[7] * base.clone(),
            ])
        })
        .collect();
    result_words
}

pub fn u32_to_half_word<F: Field>(value: u32) -> [F; 2] {
    [F::from_canonical_u16((value & 0xFFFF) as u16), F::from_canonical_u16((value >> 16) as u16)]
}

#[inline]
pub fn log2_strict_usize(n: usize) -> usize {
    let res = n.trailing_zeros();
    assert_eq!(n.wrapping_shr(res), 1, "Not a power of two: {n}");
    res as usize
}

/// Returns a vector of zeros of the given length. This is faster than vec![F::zero(); len] which
/// requires copying.
///
/// This function is safe to use only for fields that can be transmuted from 0u32.
pub fn zeroed_f_vec<F: Field>(len: usize) -> Vec<F> {
    debug_assert!(std::mem::size_of::<F>() == 4);

    let vec = vec![0u32; len];
    unsafe { std::mem::transmute::<Vec<u32>, Vec<F>>(vec) }
}

/// Maximum value supported by [`small_inv`]: covers sums of two `u16` limbs (`0..=131_070`).
pub const SMALL_INV_MAX: usize = 2 * (u16::MAX as usize);

fn sp1_small_inv_table() -> &'static [sp1_primitives::SP1Field] {
    use sp1_primitives::SP1Field;
    static TABLE: std::sync::OnceLock<Vec<SP1Field>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let len = SMALL_INV_MAX + 1;
        let mut prefix = Vec::with_capacity(len);
        prefix.push(SP1Field::one());
        let mut acc = SP1Field::one();
        for i in 1..len {
            acc *= SP1Field::from_canonical_u32(i as u32);
            prefix.push(acc);
        }
        let mut inv_acc = acc.inverse();
        let mut invs = vec![SP1Field::zero(); len];
        for i in (1..len).rev() {
            invs[i] = inv_acc * prefix[i - 1];
            inv_acc *= SP1Field::from_canonical_u32(i as u32);
        }
        invs
    })
}

/// Fast multiplicative inverse for small canonical integers `n <= SMALL_INV_MAX` (returns `0` for `0`).
/// Uses a 512 KiB precomputed lookup table for `SP1Field` (`KoalaBear`), avoiding per-row Fermat
/// exponentiation during core trace generation.
#[inline]
pub fn small_inv<F: Field>(n: u32) -> F {
    use sp1_primitives::SP1Field;
    if std::any::TypeId::of::<F>() == std::any::TypeId::of::<SP1Field>() {
        let idx = n as usize;
        if idx <= SMALL_INV_MAX {
            let val = sp1_small_inv_table()[idx];
            // SAFETY: `F` and `SP1Field` have identical `TypeId` (same type).
            return unsafe { std::mem::transmute_copy::<SP1Field, F>(&val) };
        }
    }
    if n == 0 {
        F::zero()
    } else {
        F::from_canonical_u32(n).inverse()
    }
}

/// Reverse the order of elements in a slice using bit-reversed indices.
///
/// This function reorders the elements of a slice such that the element at index `i`
/// is moved to index `reverse_bits_len(i, log2(len))`.
pub fn reverse_slice_index_bits<T>(slice: &mut [T]) {
    let n = slice.len();
    assert!(n.is_power_of_two(), "Slice length must be a power of two");
    let log_n = log2_strict_usize(n);

    for i in 0..n {
        let j = reverse_bits_len(i, log_n);
        if i < j {
            slice.swap(i, j);
        }
    }
}

/// Executes `f(chunk_idx, start, end)` in parallel over chunks of `0..len` of size `chunk_len`.
///
/// Non-generic and `#[inline(never)]` so Rayon's parallel-iterator machinery is only monomorphized
/// once across the crate instead of once per chip or event type.
#[inline(never)]
pub fn par_chunk_ranges(len: usize, chunk_len: usize, f: &(dyn Fn(usize, usize, usize) + Sync)) {
    use slop_maybe_rayon::prelude::*;
    assert!(chunk_len > 0);
    let num_chunks = len.div_ceil(chunk_len);
    (0..num_chunks).into_par_iter().for_each(|i| {
        let start = i * chunk_len;
        let end = (start + chunk_len).min(len);
        f(i, start, end);
    });
}

/// Executes `f(chunk_idx, chunk)` in parallel over mutable chunks of `slice` of size `chunk_len`.
///
/// Type-erases the closure and marks `#[inline(never)]` so Rayon's `ChunksMut`/`Enumerate`/
/// `ForEach` machinery is only monomorphized once per element type `T` instead of once per chip.
#[inline(never)]
pub fn par_chunks_mut_enumerate<T: Send>(
    slice: &mut [T],
    chunk_len: usize,
    f: &(dyn Fn(usize, &mut [T]) + Sync),
) {
    use slop_maybe_rayon::prelude::*;
    slice.par_chunks_mut(chunk_len).enumerate().for_each(|(i, chunk)| f(i, chunk));
}

/// Maps `f(chunk_idx, chunk)` in parallel over mutable chunks of `slice` of size `chunk_len`,
/// collecting results in chunk order.
///
/// Type-erases the closure and marks `#[inline(never)]` so Rayon's `ChunksMut`/`Enumerate`/
/// `Map`/`Collect` machinery is only monomorphized once per `(T, R)` pair instead of once per chip.
#[inline(never)]
pub fn par_chunks_mut_enumerate_map<T: Send, R: Send>(
    slice: &mut [T],
    chunk_len: usize,
    f: &(dyn Fn(usize, &mut [T]) -> R + Sync),
) -> Vec<R> {
    use slop_maybe_rayon::prelude::*;
    slice.par_chunks_mut(chunk_len).enumerate().map(|(i, chunk)| f(i, chunk)).collect()
}
