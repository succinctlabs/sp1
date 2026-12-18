use std::{
    fmt::{self, Debug, Display, Formatter},
    hash::{Hash, Hasher},
    iter::{Product, Sum},
    ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign},
};

use ff::{Field as FFField, PrimeField as FFPrimeField};
use num_bigint::BigUint;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use slop_algebra::{AbstractField, Field, Packable, PrimeField};

#[derive(FFPrimeField)]
#[PrimeFieldModulus = "52435875175126190479447740508185965837690552500527637822603658699938581184513"]
#[PrimeFieldGenerator = "7"]
#[PrimeFieldReprEndianness = "little"]
pub struct FFBls12381Fr([u64; 4]);

/// The scalar field of the BLS12-381 curve.
#[derive(Copy, Clone, Default, Eq, PartialEq)]
pub struct Bls12381Fr {
    pub value: FFBls12381Fr,
}

impl Bls12381Fr {
    const fn new(value: FFBls12381Fr) -> Self {
        Self { value }
    }
}

impl Serialize for Bls12381Fr {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.value.to_repr().as_ref().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Bls12381Fr {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let bytes: [u8; 32] = Vec::<u8>::deserialize(d)?
            .try_into()
            .map_err(|_| serde::de::Error::custom("Invalid field element length"))?;
        Option::from(FFBls12381Fr::from_repr(FFBls12381FrRepr(bytes)))
            .map(Self::new)
            .ok_or_else(|| serde::de::Error::custom("Invalid field element"))
    }
}

impl Packable for Bls12381Fr {}

impl Hash for Bls12381Fr {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write(self.value.to_repr().as_ref());
    }
}

impl Ord for Bls12381Fr {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.value.cmp(&other.value)
    }
}

impl PartialOrd for Bls12381Fr {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Display for Bls12381Fr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.value, f)
    }
}

impl Debug for Bls12381Fr {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        Debug::fmt(&self.value, f)
    }
}

impl AbstractField for Bls12381Fr {
    type F = Self;

    fn zero() -> Self {
        Self::new(FFBls12381Fr::ZERO)
    }

    fn one() -> Self {
        Self::new(FFBls12381Fr::ONE)
    }

    fn two() -> Self {
        Self::new(FFBls12381Fr::from(2u64))
    }

    fn neg_one() -> Self {
        Self::new(-FFBls12381Fr::ONE)
    }

    #[inline]
    fn from_f(f: Self::F) -> Self {
        f
    }

    fn from_bool(b: bool) -> Self {
        Self::new(FFBls12381Fr::from(b as u64))
    }

    fn from_canonical_u8(n: u8) -> Self {
        Self::new(FFBls12381Fr::from(n as u64))
    }

    fn from_canonical_u16(n: u16) -> Self {
        Self::new(FFBls12381Fr::from(n as u64))
    }

    fn from_canonical_u32(n: u32) -> Self {
        Self::new(FFBls12381Fr::from(n as u64))
    }

    fn from_canonical_u64(n: u64) -> Self {
        Self::new(FFBls12381Fr::from(n))
    }

    fn from_canonical_usize(n: usize) -> Self {
        Self::new(FFBls12381Fr::from(n as u64))
    }

    fn from_wrapped_u32(n: u32) -> Self {
        Self::new(FFBls12381Fr::from(n as u64))
    }

    fn from_wrapped_u64(n: u64) -> Self {
        Self::new(FFBls12381Fr::from(n))
    }

    fn generator() -> Self {
        Self::new(FFBls12381Fr::MULTIPLICATIVE_GENERATOR)
    }
}

impl Field for Bls12381Fr {
    type Packing = Self;

    fn is_zero(&self) -> bool {
        self.value.is_zero().into()
    }

    fn try_inverse(&self) -> Option<Self> {
        Option::from(self.value.invert()).map(Self::new)
    }

    fn order() -> BigUint {
        Self::neg_one().as_canonical_biguint() + 1u32
    }
}

impl PrimeField for Bls12381Fr {
    fn as_canonical_biguint(&self) -> BigUint {
        BigUint::from_bytes_le(self.value.to_repr().as_ref())
    }
}

impl Add for Bls12381Fr {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.value + rhs.value)
    }
}

impl AddAssign for Bls12381Fr {
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;
    }
}

impl Sum for Bls12381Fr {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.reduce(|x, y| x + y).unwrap_or(Self::zero())
    }
}

impl Sub for Bls12381Fr {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.value - rhs.value)
    }
}

impl SubAssign for Bls12381Fr {
    fn sub_assign(&mut self, rhs: Self) {
        self.value -= rhs.value;
    }
}

impl Neg for Bls12381Fr {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.value)
    }
}

impl Mul for Bls12381Fr {
    type Output = Self;

    fn mul(self, rhs: Self) -> Self {
        Self::new(self.value * rhs.value)
    }
}

impl MulAssign for Bls12381Fr {
    fn mul_assign(&mut self, rhs: Self) {
        self.value *= rhs.value;
    }
}

impl Product for Bls12381Fr {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.reduce(|x, y| x * y).unwrap_or(Self::one())
    }
}

impl Div for Bls12381Fr {
    type Output = Self;

    fn div(self, rhs: Self) -> Self {
        self.mul(rhs.inverse())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_is_the_bls12_381_scalar_modulus() {
        let modulus = BigUint::parse_bytes(
            b"73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000001",
            16,
        )
        .unwrap();
        assert_eq!(Bls12381Fr::order(), modulus);
        assert_eq!(Bls12381Fr::bits(), 255);
    }

    #[test]
    fn field_axioms_hold_on_samples() {
        let a = Bls12381Fr::from_canonical_u64(0xdead_beef_0123_4567).exp_u64(977);
        let b = Bls12381Fr::generator().exp_u64(u64::MAX);
        assert_eq!(a + b - b, a);
        assert_eq!(a * b / b, a);
        assert_eq!(a + (-a), Bls12381Fr::zero());
        assert_eq!(a * a.inverse(), Bls12381Fr::one());
        assert_eq!(Bls12381Fr::neg_one() + Bls12381Fr::one(), Bls12381Fr::zero());
        assert_eq!(Bls12381Fr::two(), Bls12381Fr::one() + Bls12381Fr::one());
        assert!(Bls12381Fr::zero().try_inverse().is_none());
    }

    fn deserialize(bytes: Vec<u8>) -> Result<Bls12381Fr, serde::de::value::Error> {
        Bls12381Fr::deserialize(serde::de::value::SeqDeserializer::new(bytes.into_iter()))
    }

    #[test]
    fn deserialize_accepts_only_canonical_32_byte_encodings() {
        let a = Bls12381Fr::neg_one();
        assert_eq!(deserialize(a.as_canonical_biguint().to_bytes_le()), Ok(a));
        assert!(deserialize(Bls12381Fr::order().to_bytes_le()).is_err());
        assert!(deserialize(vec![1u8; 31]).is_err());
    }
}
