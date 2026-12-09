//! Extension field arithmetic for the Global curve.
pub use crate::global_curve_constants::GLOBAL_EXT_DEGREE;
use crate::global_curve_constants::{
    DOUBLE_FROBENIUS, FROBENIUS, GLOBAL_REDUCTION_CONSTANT, GLOBAL_REDUCTION_LINEAR,
};
use num_bigint::BigUint;
use num_traits::One;
use serde::{Deserialize, Serialize};
use slop_algebra::{
    AbstractExtensionField, AbstractField, ExtensionField, Field, Packable, PrimeField32,
};
use std::{
    array,
    fmt::Display,
    iter::{Product, Sum},
    ops::{Add, AddAssign, Div, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign},
};

use crate::air::{GlobalExtensionAirBuilder, SP1AirBuilder};

/// An extension field element for the Global curve.
///
/// The modulus is `z^D - GLOBAL_REDUCTION_LINEAR*z - GLOBAL_REDUCTION_CONSTANT`.
#[derive(
    Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash, deepsize2::DeepSizeOf,
)]
#[repr(C)]
pub struct GlobalExtension<F>(pub [F; GLOBAL_EXT_DEGREE]);

impl<F: AbstractField> AbstractField for GlobalExtension<F> {
    type F = GlobalExtension<F::F>;
    fn zero() -> Self {
        Self::from_base(F::zero())
    }
    fn one() -> Self {
        Self::from_base(F::one())
    }
    fn two() -> Self {
        Self::from_base(F::two())
    }
    fn neg_one() -> Self {
        Self::from_base(F::neg_one())
    }
    fn from_bool(n: bool) -> Self {
        Self::from_base(F::from_bool(n))
    }
    fn from_canonical_u8(n: u8) -> Self {
        Self::from_base(F::from_canonical_u8(n))
    }
    fn from_canonical_u16(n: u16) -> Self {
        Self::from_base(F::from_canonical_u16(n))
    }
    fn from_canonical_u32(n: u32) -> Self {
        Self::from_base(F::from_canonical_u32(n))
    }
    fn from_canonical_u64(n: u64) -> Self {
        Self::from_base(F::from_canonical_u64(n))
    }
    fn from_canonical_usize(n: usize) -> Self {
        Self::from_base(F::from_canonical_usize(n))
    }
    fn from_wrapped_u32(n: u32) -> Self {
        Self::from_base(F::from_wrapped_u32(n))
    }
    fn from_wrapped_u64(n: u64) -> Self {
        Self::from_base(F::from_wrapped_u64(n))
    }
    fn from_f(f: Self::F) -> Self {
        Self(f.0.map(F::from_f))
    }
    fn generator() -> Self {
        Self::from_base_fn(|i| if i == 1 { F::one() } else { F::zero() })
    }
}

impl<F: Field> Field for GlobalExtension<F> {
    type Packing = Self;

    fn try_inverse(&self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        Some(self.inv())
    }

    fn order() -> BigUint {
        F::order().pow(GLOBAL_EXT_DEGREE as u32)
    }
}

impl<F: AbstractField> AbstractExtensionField<F> for GlobalExtension<F> {
    const D: usize = GLOBAL_EXT_DEGREE;

    fn from_base(b: F) -> Self {
        let mut result = Self(array::from_fn(|_| F::zero()));
        result.0[0] = b;
        result
    }
    fn from_base_slice(bs: &[F]) -> Self {
        assert_eq!(bs.len(), GLOBAL_EXT_DEGREE);
        Self(array::from_fn(|i| bs[i].clone()))
    }

    fn from_base_fn<G: FnMut(usize) -> F>(f: G) -> Self {
        Self(array::from_fn(f))
    }

    fn as_base_slice(&self) -> &[F] {
        self.0.as_slice()
    }
}

impl<F: Field> ExtensionField<F> for GlobalExtension<F> {
    type ExtensionPacking = GlobalExtension<F::Packing>;
}

impl<F: Field> Packable for GlobalExtension<F> {}

impl<F: AbstractField> Add for GlobalExtension<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let mut res = self.0;
        for (r, rhs_val) in res.iter_mut().zip(rhs.0) {
            *r = (*r).clone() + rhs_val;
        }
        Self(res)
    }
}

impl<F: AbstractField> AddAssign for GlobalExtension<F> {
    fn add_assign(&mut self, rhs: Self) {
        for (a, b) in self.0.iter_mut().zip(rhs.0) {
            *a += b;
        }
    }
}

impl<F: AbstractField> Sub for GlobalExtension<F> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut res = self.0;
        for (r, rhs_val) in res.iter_mut().zip(rhs.0) {
            *r = (*r).clone() - rhs_val;
        }
        Self(res)
    }
}

impl<F: AbstractField> SubAssign for GlobalExtension<F> {
    fn sub_assign(&mut self, rhs: Self) {
        for (a, b) in self.0.iter_mut().zip(rhs.0) {
            *a -= b;
        }
    }
}

impl<F: AbstractField> Neg for GlobalExtension<F> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        let mut res = self.0;
        for r in res.iter_mut() {
            *r = -r.clone();
        }
        Self(res)
    }
}

impl<F: AbstractField> Mul for GlobalExtension<F> {
    type Output = Self;

    /// Polynomial multiplication reduced by the configured sparse modulus.
    fn mul(self, rhs: Self) -> Self::Output {
        let mut res: [F; 2 * GLOBAL_EXT_DEGREE - 1] = core::array::from_fn(|_| F::zero());
        for i in 0..GLOBAL_EXT_DEGREE {
            for j in 0..GLOBAL_EXT_DEGREE {
                res[i + j] = res[i + j].clone() + self.0[i].clone() * rhs.0[j].clone();
            }
        }
        let mut ret: [F; GLOBAL_EXT_DEGREE] = core::array::from_fn(|i| res[i].clone());
        for i in GLOBAL_EXT_DEGREE..2 * GLOBAL_EXT_DEGREE - 1 {
            ret[i - GLOBAL_EXT_DEGREE] = ret[i - GLOBAL_EXT_DEGREE].clone()
                + res[i].clone() * F::from_canonical_u32(GLOBAL_REDUCTION_CONSTANT);
            ret[i + 1 - GLOBAL_EXT_DEGREE] = ret[i + 1 - GLOBAL_EXT_DEGREE].clone()
                + res[i].clone() * F::from_canonical_u32(GLOBAL_REDUCTION_LINEAR);
        }
        Self(ret)
    }
}

impl<F: AbstractField> MulAssign for GlobalExtension<F> {
    fn mul_assign(&mut self, rhs: Self) {
        let res = self.clone() * rhs;
        *self = res;
    }
}

impl<F: AbstractField> Product for GlobalExtension<F> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        let one = Self::one();
        iter.fold(one, |acc, x| acc * x)
    }
}

impl<F: AbstractField> Sum for GlobalExtension<F> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let zero = Self::zero();
        iter.fold(zero, |acc, x| acc + x)
    }
}

impl<F: AbstractField> From<F> for GlobalExtension<F> {
    fn from(f: F) -> Self {
        Self::from_base(f)
    }
}

impl<F: AbstractField> Add<F> for GlobalExtension<F> {
    type Output = Self;

    fn add(mut self, rhs: F) -> Self::Output {
        self.0[0] += rhs;
        self
    }
}

impl<F: AbstractField> AddAssign<F> for GlobalExtension<F> {
    fn add_assign(&mut self, rhs: F) {
        self.0[0] += rhs;
    }
}

impl<F: AbstractField> Sub<F> for GlobalExtension<F> {
    type Output = Self;

    fn sub(self, rhs: F) -> Self::Output {
        self + (-rhs)
    }
}

impl<F: AbstractField> SubAssign<F> for GlobalExtension<F> {
    fn sub_assign(&mut self, rhs: F) {
        self.0[0] -= rhs;
    }
}

impl<F: AbstractField> Mul<F> for GlobalExtension<F> {
    type Output = Self;

    fn mul(self, rhs: F) -> Self::Output {
        Self(self.0.map(|x| x * rhs.clone()))
    }
}

impl<F: AbstractField> MulAssign<F> for GlobalExtension<F> {
    fn mul_assign(&mut self, rhs: F) {
        for i in 0..GLOBAL_EXT_DEGREE {
            self.0[i] *= rhs.clone();
        }
    }
}

impl<F: Field> Div for GlobalExtension<F> {
    type Output = Self;

    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self::Output {
        self * rhs.inverse()
    }
}

impl<F: AbstractField> Display for GlobalExtension<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

impl<F: Field> GlobalExtension<F> {
    /// Apply Frobenius using the generated basis images.
    fn frobenius_with(&self, table: &[[u32; GLOBAL_EXT_DEGREE]; GLOBAL_EXT_DEGREE]) -> Self {
        debug_assert_eq!(F::order(), BigUint::from(2130706433u32));
        Self::from_base_fn(|j| {
            (0..GLOBAL_EXT_DEGREE)
                .map(|i| self.0[i] * F::from_canonical_u32(table[i][j]))
                .sum::<F>()
        })
    }
    fn frobenius(&self) -> Self {
        self.frobenius_with(&FROBENIUS)
    }
    fn double_frobenius(&self) -> Self {
        self.frobenius_with(&DOUBLE_FROBENIUS)
    }

    #[must_use]
    fn pow_r_1(&self) -> Self {
        // Computes a^(p + ... + p^(D-1)).
        let mut pair = self.frobenius() * self.double_frobenius();
        let mut result = pair;
        for _ in 1..GLOBAL_EXT_DEGREE / 2 {
            pair = pair.double_frobenius();
            result *= pair;
        }
        result
    }

    #[must_use]
    fn inv(&self) -> Self {
        let pow_r_1 = self.pow_r_1();
        let pow_r = pow_r_1 * *self;
        pow_r_1 * pow_r.0[0].inverse()
    }

    fn is_square(&self) -> (F, bool) {
        let pow_r_1 = self.pow_r_1();
        let pow_r = pow_r_1 * *self;
        let exp = (F::order() - BigUint::one()) / BigUint::from(2u8);
        let exp = exp.to_u64_digits()[0];

        (pow_r.0[0], pow_r.0[0].exp_u64(exp) == F::one())
    }

    /// Computes the square root of the Global field extension element.
    /// Returns None if the element is not a square, and Some(result) if it is a square.
    pub fn sqrt(&self) -> Option<Self> {
        let n = *self;

        if n == Self::zero() || n == Self::one() {
            return Some(n);
        }

        let (numerator, is_square) = n.is_square();

        if !is_square {
            return None;
        }

        let mut n_iter = n;
        let mut n_power = n;
        for i in 1..30 {
            n_iter *= n_iter;
            if i >= 23 {
                n_power *= n_iter;
            }
        }

        let mut n_frobenius = n_power.frobenius();
        let mut denominator = n_frobenius;

        for _ in 1..GLOBAL_EXT_DEGREE / 2 {
            n_frobenius = n_frobenius.double_frobenius();
            denominator *= n_frobenius;
        }
        denominator *= n;

        let base = numerator.inverse();
        let g = F::generator();
        let mut a = F::one();
        let mut nonresidue = F::one() - base;
        let legendre_exp = (F::order() - BigUint::one()) / BigUint::from(2u8);

        while nonresidue.exp_u64(legendre_exp.to_u64_digits()[0]) == F::one() {
            a *= g;
            nonresidue = a.square() - base;
        }

        let order = F::order();
        let cipolla_pow = (&order + BigUint::one()) / BigUint::from(2u8);
        let mut x = CipollaExtension::new(a, F::one());
        x = x.pow(&cipolla_pow, nonresidue);

        Some(denominator * x.real)
    }
}

impl<F: PrimeField32> GlobalExtension<F> {
    /// Returns whether the extension field element viewed as an y-coordinate of a digest represents
    /// a receive interaction.
    pub fn is_receive(&self) -> bool {
        1 <= self.0[GLOBAL_EXT_DEGREE - 1].as_canonical_u32()
            && self.0[GLOBAL_EXT_DEGREE - 1].as_canonical_u32() <= 63 * (1 << 24)
    }

    /// Returns whether the extension field element viewed as an y-coordinate of a digest represents
    /// a send interaction.
    pub fn is_send(&self) -> bool {
        F::ORDER_U32 - 63 * (1 << 24) <= self.0[GLOBAL_EXT_DEGREE - 1].as_canonical_u32()
            && self.0[GLOBAL_EXT_DEGREE - 1].as_canonical_u32() <= (F::ORDER_U32 - 1)
    }

    /// Returns whether the extension field element viewed as an y-coordinate of a digest cannot
    /// represent anything.
    pub fn is_exception(&self) -> bool {
        self.0[GLOBAL_EXT_DEGREE - 1].as_canonical_u32() == 0
            || (63 * (1 << 24) < self.0[GLOBAL_EXT_DEGREE - 1].as_canonical_u32()
                && self.0[GLOBAL_EXT_DEGREE - 1].as_canonical_u32() < F::ORDER_U32 - 63 * (1 << 24))
    }
}

/// Extension field for Cipolla's algorithm, taken from <https://github.com/Plonky3/Plonky3/pull/439/files>.
#[derive(Clone, Copy, Debug)]
struct CipollaExtension<F: Field> {
    real: F,
    imag: F,
}

impl<F: Field> CipollaExtension<F> {
    fn new(real: F, imag: F) -> Self {
        Self { real, imag }
    }

    fn one() -> Self {
        Self::new(F::one(), F::zero())
    }

    fn mul_ext(&self, other: Self, nonresidue: F) -> Self {
        Self::new(
            self.real * other.real + nonresidue * self.imag * other.imag,
            self.real * other.imag + self.imag * other.real,
        )
    }

    fn pow(&self, exp: &BigUint, nonresidue: F) -> Self {
        let mut result = Self::one();
        let mut base = *self;
        let bits = exp.bits();

        for i in 0..bits {
            if exp.bit(i) {
                result = result.mul_ext(base, nonresidue);
            }
            base = base.mul_ext(base, nonresidue);
        }
        result
    }
}

/// A block of columns for the configured Global extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(C)]
pub struct GlobalBlock<T>(pub [T; GLOBAL_EXT_DEGREE]);

impl<T> GlobalBlock<T> {
    /// Maps a `GlobalBlock<T>` to `GlobalBlock<U>` based on a map from `T` to `U`.
    pub fn map<F, U>(self, f: F) -> GlobalBlock<U>
    where
        F: FnMut(T) -> U,
    {
        GlobalBlock(self.0.map(f))
    }

    /// A function similar to `core:array::from_fn`.
    pub fn from_base_fn<G: FnMut(usize) -> T>(f: G) -> Self {
        Self(array::from_fn(f))
    }
}

impl<T: Clone> GlobalBlock<T> {
    /// Takes a `GlobalBlock` into a `GlobalExtension` of expressions.
    pub fn as_extension<AB: GlobalExtensionAirBuilder<Var = T>>(
        &self,
    ) -> GlobalExtension<AB::Expr> {
        let arr: [AB::Expr; GLOBAL_EXT_DEGREE] = self.0.clone().map(|x| AB::Expr::zero() + x);
        GlobalExtension(arr)
    }

    /// Takes a single expression into a `GlobalExtension` of expressions.
    pub fn as_extension_from_base<AB: SP1AirBuilder<Var = T>>(
        &self,
        base: AB::Expr,
    ) -> GlobalExtension<AB::Expr> {
        let mut arr: [AB::Expr; GLOBAL_EXT_DEGREE] = self.0.clone().map(|_| AB::Expr::zero());
        arr[0] = base;

        GlobalExtension(arr)
    }
}

impl<T> From<[T; GLOBAL_EXT_DEGREE]> for GlobalBlock<T> {
    fn from(arr: [T; GLOBAL_EXT_DEGREE]) -> Self {
        Self(arr)
    }
}

impl<T: AbstractField> From<T> for GlobalBlock<T> {
    fn from(value: T) -> Self {
        Self(array::from_fn(|i| if i == 0 { value.clone() } else { T::zero() }))
    }
}

impl<T: Copy> From<&[T]> for GlobalBlock<T> {
    fn from(slice: &[T]) -> Self {
        let arr: [T; GLOBAL_EXT_DEGREE] = slice.try_into().unwrap();
        Self(arr)
    }
}

impl<T, I> Index<I> for GlobalBlock<T>
where
    [T]: Index<I>,
{
    type Output = <[T] as Index<I>>::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        Index::index(&self.0, index)
    }
}

impl<T, I> IndexMut<I> for GlobalBlock<T>
where
    [T]: IndexMut<I>,
{
    #[inline]
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        IndexMut::index_mut(&mut self.0, index)
    }
}

impl<T> IntoIterator for GlobalBlock<T> {
    type Item = T;
    type IntoIter = std::array::IntoIter<T, GLOBAL_EXT_DEGREE>;

    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::print_stdout)]

    use sp1_primitives::SP1Field;

    use super::*;

    #[test]
    fn test_global_extension_reduction_and_frobenius() {
        let z = GlobalExtension::<SP1Field>::generator();
        assert_eq!(
            z.exp_u64(GLOBAL_EXT_DEGREE as u64),
            z * SP1Field::from_canonical_u32(GLOBAL_REDUCTION_LINEAR)
                + SP1Field::from_canonical_u32(GLOBAL_REDUCTION_CONSTANT)
        );
        let a = GlobalExtension::<SP1Field>::from_base_fn(|i| {
            SP1Field::from_canonical_usize(123 + i * i)
        });
        // Exponentiation does not use the Frobenius tables.
        assert_eq!(a.frobenius(), a.exp_u64(SP1Field::ORDER_U32 as u64));
        assert_eq!(a.double_frobenius(), a.frobenius().frobenius());
        let mut conjugate = a;
        for _ in 0..GLOBAL_EXT_DEGREE {
            conjugate = conjugate.frobenius();
        }
        assert_eq!(conjugate, a);
        assert_eq!(GlobalExtension::<SP1Field>::zero().sqrt(), Some(GlobalExtension::zero()));
        assert!(GlobalExtension::<SP1Field>::zero().try_inverse().is_none());
    }

    #[test]
    fn test_mul() {
        let a =
            GlobalExtension::<SP1Field>::from_base_fn(|i| SP1Field::from_canonical_usize(i + 1));
        let b = GlobalExtension::<SP1Field>::from_base_fn(|i| {
            SP1Field::from_canonical_usize(i * i + 5)
        });
        let mut c = a;
        c += b;
        assert_eq!(c, a + b);
        c -= b;
        assert_eq!(c, a);
        c *= b;
        assert_eq!(c, a * b);
        assert_eq!(a * (b + a), a * b + a * a);
    }

    #[test]
    fn test_inv() {
        for i in 0..256 {
            let a: GlobalExtension<SP1Field> = GlobalExtension::from_base_fn(|j| {
                SP1Field::from_canonical_u32((i + 3) * (j as u32 + 1) + 17)
            });
            let b = a.inv();
            assert_eq!(a * b, GlobalExtension::<SP1Field>::one());
        }
    }

    #[test]
    fn test_legendre() {
        let a: GlobalExtension<SP1Field> = GlobalExtension::from_base(SP1Field::generator());
        let mut b = GlobalExtension::<SP1Field>::one();
        for i in 1..256 {
            b *= a;
            let (_, c) = b.is_square();
            assert_eq!(c, (i % 2 == 0));
        }
    }

    #[test]
    fn test_sqrt() {
        for i in 0..256 {
            let a: GlobalExtension<SP1Field> = GlobalExtension::from_base_fn(|j| {
                SP1Field::from_canonical_u32((i + 3) * (j as u32 + 1) + 17)
            });
            let b = a * a;
            let recovered_a = b.sqrt().unwrap();
            assert_eq!(recovered_a * recovered_a, b);
        }
        let mut b = GlobalExtension::<SP1Field>::one();
        for i in 1..256 {
            let a: GlobalExtension<SP1Field> = GlobalExtension::from_base(SP1Field::generator());
            b *= a;
            let c = b.sqrt();
            if i % 2 == 1 {
                assert!(c.is_none());
            } else {
                let c = c.unwrap();
                assert_eq!(c * c, b);
            }
        }
    }
}
