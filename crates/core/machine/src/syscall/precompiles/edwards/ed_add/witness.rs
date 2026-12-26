//! Produce the existing EdAdd arithmetic columns from the recorded operands and writes.
//! The deferred GPU path counts lookups from these columns after generation.
use super::{
    Ed25519BaseField, EdAddAssignCols, EllipticCurveAddEvent, FieldLtCols, FieldParameters,
    PrimeField32, TrustMode,
};

type Bytes = [u8; 32];
const MODULUS: &[u8] = Ed25519BaseField::MODULUS;

// The quotient calculation below is specific to p = 2^255 - 19.
const _: () = {
    assert!(MODULUS.len() == 32 && MODULUS[0] == 237 && MODULUS[31] == 127);
    let mut i = 1;
    while i < 31 {
        assert!(MODULUS[i] == 255);
        i += 1;
    }
};

fn canonical(x: &Bytes) -> bool {
    x.iter().rev().cmp(MODULUS.iter().rev()).is_lt()
}

fn add_small(x: &mut Bytes, mut increment: u32) {
    for digit in x {
        increment += u32::from(*digit);
        *digit = increment as u8;
        increment >>= 8;
        if increment == 0 {
            return;
        }
    }
    assert_eq!(increment, 0);
}

/// Return quotient and remainder while retaining the original polynomial coefficients.
/// Two products of canonical operands sum to less than 2p², so bit 511 stays clear.
fn div_rem(coefficients: &[i32; 63]) -> (Bytes, Bytes) {
    let mut wide = [0u8; 64];
    let mut carry = 0u32;
    for (digit, &coefficient) in wide.iter_mut().zip(coefficients) {
        carry += coefficient as u32;
        *digit = carry as u8;
        carry >>= 8;
    }
    assert!(carry < 128);
    wide[63] = carry as u8;

    // N = high * p + (low + 19 * high). Fold the high bits of the parenthesis once more.
    let mut quotient = [0u8; 32];
    for i in 0..32 {
        quotient[i] = (wide[31 + i] >> 7) | (wide[32 + i] << 1);
    }
    wide[31] &= 127;
    let mut result = [0u8; 32];
    carry = 0;
    for i in 0..32 {
        carry += u32::from(wide[i]) + 19 * u32::from(quotient[i]);
        result[i] = carry as u8;
        carry >>= 8;
    }
    let mut extra = (carry << 1) + u32::from(result[31] >> 7);
    result[31] &= 127;
    add_small(&mut result, 19 * extra);
    // At this point result < 2^255 + 19 * 39, so one subtraction suffices.
    if !canonical(&result) {
        add_small(&mut result, 19);
        result[31] &= 127;
        extra += 1;
    }
    add_small(&mut quotient, extra);
    (quotient, result)
}

struct Product([i32; 63]);

impl Product {
    fn mul(a: &Bytes, b: &Bytes) -> Self {
        let mut product = Self([0; 63]);
        product.add_product(a, b);
        product
    }

    fn add_product(&mut self, a: &Bytes, b: &Bytes) {
        for i in 0..32 {
            for j in 0..32 {
                self.0[i + j] += i32::from(a[i]) * i32::from(b[j]);
            }
        }
    }

    fn add(&mut self, x: &Bytes) {
        for (c, &byte) in self.0.iter_mut().zip(x) {
            *c += i32::from(byte);
        }
    }

    fn finish(mut self) -> Witness {
        let (carry, result) = div_rem(&self.0);
        for i in 0..32 {
            self.0[i] -= i32::from(result[i]);
            for j in 0..32 {
                self.0[i + j] -= i32::from(carry[i]) * i32::from(MODULUS[j]);
            }
        }
        let mut witness = [0u16; 62];
        let mut residual = self.0[62];
        for i in (0..62).rev() {
            let shifted = residual + Ed25519BaseField::WITNESS_OFFSET as i32;
            debug_assert!(u16::try_from(shifted).is_ok());
            witness[i] = shifted as u16;
            residual = self.0[i] + residual * 256;
        }
        assert_eq!(residual, 0);
        Witness { result, carry, witness }
    }
}

struct Witness {
    result: Bytes,
    carry: Bytes,
    witness: [u16; 62],
}

impl Witness {
    fn write<F: PrimeField32>(&self, result: &mut [F], carry: &mut [F], witness: &mut [F]) {
        for i in 0..32 {
            result[i] = F::from_canonical_u8(self.result[i]);
            carry[i] = F::from_canonical_u8(self.carry[i]);
        }
        for (digit, &value) in witness.iter_mut().zip(&self.witness) {
            *digit = F::from_canonical_u16(value);
        }
    }
}

fn range<F: PrimeField32>(cols: &mut FieldLtCols<F, Ed25519BaseField>, value: &Bytes) {
    let i = (0..32).rev().find(|&i| value[i] != MODULUS[i]).unwrap();
    assert!(value[i] < MODULUS[i]);
    cols.byte_flags.0.fill(F::zero());
    cols.byte_flags[i] = F::one();
    cols.lhs_comparison_byte = F::from_canonical_u8(value[i]);
    cols.rhs_comparison_byte = F::from_canonical_u8(MODULUS[i]);
}

fn coordinate(words: &[u64]) -> Bytes {
    let mut bytes = [0u8; 32];
    for (chunk, word) in bytes.as_chunks_mut::<8>().0.iter_mut().zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

/// Return false before writing any column if the scalar path is needed.
pub(super) fn populate<F: PrimeField32, M: TrustMode>(
    event: &EllipticCurveAddEvent,
    cols: &mut EdAddAssignCols<F, M>,
    d: &Bytes,
) -> bool {
    if event.p.len() != 8 || event.q.len() != 8 || event.p_memory_records.len() != 8 {
        return false;
    }
    let write: [u64; 8] = std::array::from_fn(|i| event.p_memory_records[i].value);
    let (px, py) = (coordinate(&event.p), coordinate(&event.p[4..]));
    let (qx, qy) = (coordinate(&event.q), coordinate(&event.q[4..]));
    let (x, y) = (coordinate(&write), coordinate(&write[4..]));
    if ![&px, &py, &qx, &qy, &x, &y, d].into_iter().all(canonical) {
        return false;
    }
    let mut x_num = Product::mul(&px, &qy);
    x_num.add_product(&qx, &py);
    let x_num = x_num.finish();
    let mut y_num = Product::mul(&py, &qy);
    y_num.add_product(&px, &qx);
    let y_num = y_num.finish();
    let pxy = Product::mul(&px, &py).finish();
    let qxy = Product::mul(&qx, &qy).finish();
    let f = Product::mul(&pxy.result, &qxy.result).finish();
    let df = Product::mul(&f.result, d).finish();

    // Each denominator must be nonzero before the recorded write is a unique solution.
    let mut one = [0u8; 32];
    one[0] = 1;
    let mut minus_one: Bytes = MODULUS.try_into().unwrap();
    minus_one[0] -= 1;
    if df.result == one || df.result == minus_one {
        return false;
    }
    let mut x_equation = Product::mul(&df.result, &x);
    x_equation.add(&x);
    let mut dx = x_equation.finish();
    let mut y_equation = Product::mul(&df.result, &y);
    y_equation.add(&y_num.result);
    let dy = y_equation.finish();
    if dx.result != x_num.result || dy.result != y {
        return false;
    }
    // FieldDen stores the coordinate even though its positive equation subtracts the numerator.
    dx.result = x;
    macro_rules! write {
        ($name:ident, $w:expr) => {
            $w.write(&mut cols.$name.result.0, &mut cols.$name.carry.0, &mut cols.$name.witness.0)
        };
    }
    write!(x3_numerator, x_num);
    write!(y3_numerator, y_num);
    write!(x1_mul_y1, pxy);
    write!(x2_mul_y2, qxy);
    write!(f, f);
    write!(d_mul_f, df);
    write!(x3_ins, dx);
    write!(y3_ins, dy);
    range(&mut cols.x3_range, &x);
    range(&mut cols.y3_range, &y);
    true
}

#[cfg(test)]
mod tests {
    use super::super::{EdAddAssignChip, NUM_ED_ADD_COLS_SUPERVISOR};
    use super::*;
    use crate::SupervisorMode;
    use core::borrow::BorrowMut;
    use num::{BigUint, Integer};
    use slop_algebra::AbstractField;
    use sp1_core_executor::events::{MemoryReadRecord, MemoryWriteRecord};
    use sp1_curves::{
        edwards::{ed25519::Ed25519, EdwardsParameters},
        AffinePoint, EllipticCurve,
    };
    use sp1_primitives::SP1Field;

    type Point = AffinePoint<Ed25519>;
    type Chip = EdAddAssignChip<Ed25519, SupervisorMode>;
    type Cols = EdAddAssignCols<SP1Field, SupervisorMode>;

    fn event(p: &Point, q: &Point, sum: &Point) -> EllipticCurveAddEvent {
        let clk = 16;
        let p = p.to_words_le();
        let q = q.to_words_le();
        EllipticCurveAddEvent {
            clk,
            p_ptr: 0x1_0000,
            q_ptr: 0x1_0040,
            p_memory_records: sum
                .to_words_le()
                .into_iter()
                .zip(&p)
                .map(|(value, &prev_value)| MemoryWriteRecord {
                    value,
                    prev_value,
                    timestamp: clk + 1,
                    ..Default::default()
                })
                .collect(),
            q_memory_records: q
                .iter()
                .map(|&value| MemoryReadRecord { value, timestamp: clk, ..Default::default() })
                .collect(),
            p,
            q,
            ..Default::default()
        }
    }

    fn row() -> Vec<SP1Field> {
        vec![SP1Field::from_canonical_u32(123456); NUM_ED_ADD_COLS_SUPERVISOR]
    }

    fn cols(row: &mut [SP1Field]) -> &mut Cols {
        row.borrow_mut()
    }

    #[test]
    fn checked_columns_match_scalar_additions_and_doublings() {
        let d = limbs(&Ed25519::d_biguint());
        let generator = Ed25519::ec_generator();
        let mut p = Ed25519::ec_neutral().unwrap();
        for i in 0..64 {
            let (q, sum) = if i == 2 {
                let q = -&p;
                let sum = &p + &q;
                (q, sum)
            } else if i % 3 == 1 {
                (p.clone(), Ed25519::ec_double(&p))
            } else {
                (generator.clone(), &p + &generator)
            };
            let input = event(&p, &q, &sum);
            let mut checked = row();
            let mut scalar = row();
            assert!(populate(&input, cols(&mut checked), &d), "case {i}");
            Chip::populate_field_ops(&mut (), cols(&mut scalar), p.x, p.y, q.x, q.y);
            assert_eq!(checked, scalar, "case {i}");
            p = sum;
        }
    }

    #[test]
    fn corrupt_writes_leave_columns_untouched_and_use_the_scalar_path() {
        let d = limbs(&Ed25519::d_biguint());
        let p = Ed25519::ec_generator();
        let q = Ed25519::ec_double(&p);
        let valid = event(&p, &q, &(&p + &q));
        assert!(populate(&valid, cols(&mut row()), &d));
        let chip = Chip::new();
        let corruptions = (0..8).map(|word| (word, 1)).chain([(3, 1 << 63), (7, 1 << 63)]);
        for (word, mask) in corruptions {
            let mut input = valid.clone();
            input.p_memory_records[word].value ^= mask;
            let mut checked = row();
            assert!(!populate(&input, cols(&mut checked), &d), "word {word}, mask {mask:#x}");
            assert_eq!(checked, row(), "partial write for word {word}, mask {mask:#x}");
            let mut scalar = row();
            chip.event_to_row(&input, cols(&mut checked), &mut (), Some(&d));
            chip.event_to_row(&input, cols(&mut scalar), &mut (), None);
            assert_eq!(checked, scalar, "fallback for word {word}, mask {mask:#x}");
        }
    }

    fn limbs(value: &BigUint) -> Bytes {
        let mut result = [0u8; 32];
        let bytes = value.to_bytes_le();
        result[..bytes.len()].copy_from_slice(&bytes);
        result
    }

    #[test]
    fn compare_products_against_integer_division() {
        let p = Ed25519BaseField::modulus();
        let mut state = 537192u64;
        let mut sample = || {
            let mut x = [0u8; 32];
            for chunk in x.chunks_exact_mut(8) {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                chunk.copy_from_slice(&state.to_le_bytes());
            }
            BigUint::from_bytes_le(&x) % &p
        };
        let edges = [0u32.into(), 1u32.into(), &p / 2u32, &p - 19u32, &p - 2u32, &p - 1u32];
        let check = |a: &BigUint, b: &BigUint, c: &BigUint, d: &BigUint| {
            let mut product = Product::mul(&limbs(a), &limbs(b));
            product.add_product(&limbs(c), &limbs(d));
            let got = product.finish();
            let (q, r) = (a * b + c * d).div_rem(&p);
            assert_eq!(got.carry, limbs(&q));
            assert_eq!(got.result, limbs(&r));

            let mut product = Product::mul(&limbs(a), &limbs(b));
            product.add(&limbs(c));
            let got = product.finish();
            let (q, r) = (a * b + c).div_rem(&p);
            assert_eq!(got.carry, limbs(&q));
            assert_eq!(got.result, limbs(&r));
        };
        for a in &edges {
            for b in &edges {
                for c in &edges {
                    for d in &edges {
                        check(a, b, c, d);
                    }
                }
            }
        }
        for _ in 0..4096 {
            check(&sample(), &sample(), &sample(), &sample());
        }
    }
}
