//! Native Ed25519 addition for canonical affine inputs using Fiat Crypto field operations.

use super::{AffinePoint, Ed25519, Ed25519BaseField, Ed25519Parameters, EdwardsParameters};
use crate::{params::FieldParameters, utils::biguint_to_limbs};
use fiat_crypto::curve25519_64::{
    fiat_25519_add, fiat_25519_carry, fiat_25519_carry_mul, fiat_25519_carry_square,
    fiat_25519_from_bytes, fiat_25519_loose_field_element as Loose, fiat_25519_relax,
    fiat_25519_sub, fiat_25519_tight_field_element as Tight, fiat_25519_to_bytes,
};
use num::BigUint;
use std::{cmp::Ordering, sync::LazyLock};

#[derive(Clone, Copy)]
struct Fe(Tight);

impl Fe {
    const ONE: Self = Self(Tight([1, 0, 0, 0, 0]));

    #[inline]
    fn from_bytes(bytes: &[u8; 32]) -> Self {
        let mut out = Tight([0; 5]);
        fiat_25519_from_bytes(&mut out, bytes);
        Self(out)
    }

    #[inline]
    fn from_canonical_biguint(value: &BigUint) -> Option<Self> {
        if value.bits() > 255 {
            return None;
        }
        let bytes = biguint_to_limbs::<32>(value);
        if bytes.iter().rev().cmp(Ed25519BaseField::MODULUS.iter().rev()) != Ordering::Less {
            return None;
        }
        Some(Self::from_bytes(&bytes))
    }

    #[inline]
    fn to_bytes(self) -> [u8; 32] {
        let mut out = [0; 32];
        fiat_25519_to_bytes(&mut out, &self.0);
        out
    }

    #[inline]
    fn to_biguint(self) -> BigUint {
        BigUint::from_bytes_le(&self.to_bytes())
    }

    #[inline(always)]
    fn loose(self) -> Loose {
        let mut out = Loose([0; 5]);
        fiat_25519_relax(&mut out, &self.0);
        out
    }

    #[inline(always)]
    fn carry(value: Loose) -> Self {
        let mut out = Tight([0; 5]);
        fiat_25519_carry(&mut out, &value);
        Self(out)
    }

    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        let mut loose = Loose([0; 5]);
        fiat_25519_add(&mut loose, &self.0, &rhs.0);
        Self::carry(loose)
    }

    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        let mut loose = Loose([0; 5]);
        fiat_25519_sub(&mut loose, &self.0, &rhs.0);
        Self::carry(loose)
    }

    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        let mut out = Tight([0; 5]);
        fiat_25519_carry_mul(&mut out, &self.loose(), &rhs.loose());
        Self(out)
    }

    #[inline(always)]
    fn square(self) -> Self {
        let mut out = Tight([0; 5]);
        fiat_25519_carry_square(&mut out, &self.loose());
        Self(out)
    }

    #[inline]
    fn square_n(mut self, count: usize) -> Self {
        for _ in 0..count {
            self = self.square();
        }
        self
    }

    // Fermat inverse in F_(2^255-19): exact exponent p-2=2^255-21.
    // Addition chain: 254 squares and 11 multiplications.
    #[inline]
    fn invert(self) -> Self {
        let z2 = self.square();
        let z8 = z2.square_n(2);
        let z9 = z8.mul(self);
        let z11 = z9.mul(z2);
        let z31 = z11.square().mul(z9);
        let z10 = z31.square_n(5).mul(z31); // 2^10 - 1
        let z20 = z10.square_n(10).mul(z10);
        let z40 = z20.square_n(20).mul(z20);
        let z50 = z40.square_n(10).mul(z10);
        let z100 = z50.square_n(50).mul(z50);
        let z200 = z100.square_n(100).mul(z100);
        let z250 = z200.square_n(50).mul(z50);
        z250.square_n(5).mul(z11)
    }
}

static D: LazyLock<Fe> = LazyLock::new(|| Fe::from_bytes(&Ed25519Parameters::D.into_array()));

#[inline]
fn canonical_on_curve(p: &AffinePoint<Ed25519>) -> Option<(Fe, Fe)> {
    let x = Fe::from_canonical_biguint(&p.x)?;
    let y = Fe::from_canonical_biguint(&p.y)?;
    let x2 = x.square();
    let y2 = y.square();
    // Dalek reconstructs x from y and a sign bit. Only use the supplied x if the
    // reduced coordinates satisfy -x² + y² = 1 + d·x²·y².
    if y2.sub(x2).to_bytes() != Fe::ONE.add(D.mul(x2).mul(y2)).to_bytes() {
        return None;
    }
    Some((x, y))
}

/// Returns None for all inputs outside the canonical on-curve fast path.
/// The caller preserves existing fallback behavior.
#[inline]
pub(super) fn add_checked(
    a: &AffinePoint<Ed25519>,
    b: &AffinePoint<Ed25519>,
) -> Option<AffinePoint<Ed25519>> {
    let (x, y) = canonical_on_curve(a)?;
    let (u, v) = if core::ptr::eq(a, b) { (x, y) } else { canonical_on_curve(b)? };
    let xx = x.mul(u);
    let yy = y.mul(v);
    let xn = x.mul(v).add(y.mul(u));
    let yn = xx.add(yy);
    let t = D.mul(xx).mul(yy);
    let dx = Fe::ONE.add(t);
    let dy = Fe::ONE.sub(t);
    // Invert both denominators with one field inversion.
    let den = dx.mul(dy);
    if den.to_bytes() == [0; 32] {
        return None;
    }
    let inv = den.invert();
    let x3 = xn.mul(dy).mul(inv).to_biguint();
    let y3 = yn.mul(dx).mul(inv).to_biguint();
    Some(AffinePoint::new(x3, y3))
}

#[cfg(test)]
mod tests {
    use super::super::dalek_to_affine;
    use super::*;
    use ::curve25519_dalek::constants::{ED25519_BASEPOINT_POINT, EIGHT_TORSION};

    #[test]
    fn addition_matches_dalek_for_doubles_inverses_and_torsion() {
        let base = ED25519_BASEPOINT_POINT;
        let mut points = EIGHT_TORSION.to_vec();
        points.extend(EIGHT_TORSION.iter().map(|t| base + t));
        let mut point = base;
        for _ in 0..16 {
            point = point + point;
            points.push(point);
        }
        let affine: Vec<_> = points.iter().map(dalek_to_affine).collect();
        for (p, a) in points.iter().zip(&affine) {
            let inverse = dalek_to_affine(&-p);
            assert_eq!(add_checked(a, &inverse), Some(Ed25519::neutral()));
            for (q, b) in points.iter().zip(&affine) {
                let expected = dalek_to_affine(&(p + q));
                assert_eq!(add_checked(a, b), Some(expected.clone()));
                assert_eq!(a.ed_add(b), expected);
            }
            assert_eq!(add_checked(a, &a.clone()), Some(a.ed_double()));
        }
    }

    #[test]
    fn noncanonical_or_off_curve_inputs_keep_the_original_path() {
        let base = dalek_to_affine(&ED25519_BASEPOINT_POINT);
        let p = Ed25519BaseField::modulus();
        for invalid in [
            AffinePoint::new(p.clone(), 1u32.into()),
            AffinePoint::new(0u32.into(), &p + 1u32),
            AffinePoint::new(1u32.into(), 1u32.into()),
            AffinePoint::new(0u32.into(), BigUint::from(1u32) << 256),
        ] {
            assert!(add_checked(&base, &invalid).is_none());
            assert!(add_checked(&invalid, &base).is_none());
            assert!(add_checked(&invalid, &invalid).is_none());
        }
        // A different x with the same parity still decodes to the basepoint in Dalek.
        let malformed = AffinePoint::new(&base.x + 2u32, base.y.clone());
        assert!(add_checked(&malformed, &base).is_none());
        let expected = dalek_to_affine(&(ED25519_BASEPOINT_POINT + ED25519_BASEPOINT_POINT));
        assert_eq!(malformed.ed_add(&base), expected);
        assert_eq!(malformed.ed_double(), expected);
    }

    #[test]
    fn field_boundaries_and_differential() {
        let p = Ed25519BaseField::modulus();
        let zero = BigUint::from(0u32);
        let one = BigUint::from(1u32);
        let two = BigUint::from(2u32);
        let pm1 = &p - &one;
        for value in [&zero, &one, &two, &pm1] {
            assert_eq!(Fe::from_canonical_biguint(value).unwrap().to_biguint(), *value);
        }
        for value in [
            &p,
            &(&p + &one),
            &(BigUint::from(1u32) << 255),
            &((BigUint::from(1u32) << 256) - &one),
            &(BigUint::from(1u32) << 512),
        ] {
            assert!(Fe::from_canonical_biguint(value).is_none());
        }
        let edge = Fe::from_canonical_biguint(&pm1).unwrap();
        assert_eq!(edge.mul(edge).to_biguint(), one);
        assert_eq!(edge.add(Fe::ONE).to_biguint(), zero);
        assert_eq!(Fe::ONE.sub(Fe::ONE).to_biguint(), zero);
        assert_eq!(edge.invert().to_biguint(), pm1);
        let mut state: u64 = 0x2d95_1fa0_5337_913b;
        let mut random = || {
            let mut bytes = [0u8; 32];
            for j in 0..4 {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                bytes[8 * j..8 * j + 8].copy_from_slice(&state.to_le_bytes());
            }
            BigUint::from_bytes_le(&bytes) % &p
        };
        for i in 0..2048 {
            let a = random();
            let b = random();
            let ar = Fe::from_canonical_biguint(&a).unwrap();
            let br = Fe::from_canonical_biguint(&b).unwrap();
            assert_eq!(ar.add(br).to_biguint(), (&a + &b) % &p);
            assert_eq!(ar.sub(br).to_biguint(), (&a + &p - &b) % &p);
            assert_eq!(ar.mul(br).to_biguint(), (&a * &b) % &p);
            assert_eq!(ar.square().to_biguint(), (&a * &a) % &p);
            if a != zero {
                let inv = ar.invert();
                assert_eq!(ar.mul(inv).to_biguint(), one);
                if i < 128 {
                    assert_eq!(inv.to_biguint(), a.modpow(&(&p - 2u32), &p));
                }
            }
        }
    }
}
