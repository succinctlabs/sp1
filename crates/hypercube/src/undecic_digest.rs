//! Elliptic Curve digests with a starting point to avoid weierstrass addition exceptions.
use crate::{undecic_curve::UndecicCurve, undecic_extension::UndecicExtension};
use deepsize2::DeepSizeOf;
use serde::{Deserialize, Serialize};
use slop_algebra::{AbstractExtensionField, AbstractField, Field};
use std::{iter::Sum, ops::Add};

/// The x-coordinate for a curve point used as a starting cumulative sum for global permutation
/// trace generation, derived from `sqrt(2)`.
pub const CURVE_CUMULATIVE_SUM_START_X: [u32; 11] = [
    0x1414213, 0x5623730, 0x9504880, 0x1688724, 0x2096980, 0x7856967, 0x1875376, 0x9480731,
    0x7667973, 0x7990732, 0x4784621,
];

/// The y-coordinate for a curve point used as a starting cumulative sum for global permutation
/// trace generation, derived from `sqrt(2)`.
pub const CURVE_CUMULATIVE_SUM_START_Y: [u32; 11] = [
    491114466, 530998485, 730807471, 1090550908, 883153419, 697213721, 1412361308, 14526345,
    2047891173, 1845228327, 1530060591,
];

/// The x-coordinate for a curve point used as a starting random point for digest accumulation,
/// derived from `sqrt(3)`.
pub const DIGEST_SUM_START_X: [u32; 11] = [
    0x1732050, 0x8075688, 0x7729352, 0x7446341, 0x5058723, 0x6694280, 0x5253810, 0x3806280,
    0x5580697, 0x9451933, 0x0169088,
];

/// The y-coordinate for a curve point used as a starting random point for digest accumulation,
/// derived from `sqrt(3)`.
pub const DIGEST_SUM_START_Y: [u32; 11] = [
    1507262526, 1518059844, 620848391, 1931531643, 327499105, 2113668591, 838565136, 1027620038,
    873405879, 1998089290, 1892929509,
];

/// A global cumulative sum digest, a point on the elliptic curve that `UndecicCurve<F>` represents.
/// As these digests start with the `CURVE_CUMULATIVE_SUM_START` point, they require special summing
/// logic.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash, DeepSizeOf)]
#[repr(C)]
pub struct UndecicDigest<F>(pub UndecicCurve<F>);

impl<F: AbstractField> UndecicDigest<F> {
    #[must_use]
    /// The zero digest, the starting point of the accumulation of curve points derived from the
    /// scheme.
    pub fn zero() -> Self {
        UndecicDigest(UndecicCurve {
            x: UndecicExtension::<F>::from_base_fn(|i| {
                F::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_X[i])
            }),
            y: UndecicExtension::<F>::from_base_fn(|i| {
                F::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_Y[i])
            }),
        })
    }

    #[must_use]
    /// The digest used for starting the accumulation of digests.
    pub fn starting_digest() -> Self {
        UndecicDigest(UndecicCurve {
            x: UndecicExtension::<F>::from_base_fn(|i| {
                F::from_canonical_u32(DIGEST_SUM_START_X[i])
            }),
            y: UndecicExtension::<F>::from_base_fn(|i| {
                F::from_canonical_u32(DIGEST_SUM_START_Y[i])
            }),
        })
    }
}

impl<F: Field> UndecicDigest<F> {
    /// Checks that the digest is zero, the starting point of the accumulation.
    pub fn is_zero(&self) -> bool {
        *self == UndecicDigest::<F>::zero()
    }

    /// Adds two digests, returning `None` if an incomplete curve addition is exceptional.
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        fn checked_add_incomplete<F: Field>(
            lhs: UndecicCurve<F>,
            rhs: UndecicCurve<F>,
        ) -> Option<UndecicCurve<F>> {
            if lhs.x == rhs.x {
                return None;
            }
            Some(lhs.add_incomplete(rhs))
        }

        let start = Self::starting_digest().0;
        let zero = Self::zero().0;

        let sum_a = checked_add_incomplete(start, self.0)?;
        let sum_a = checked_add_incomplete(sum_a, zero.neg())?;
        let sum_b = checked_add_incomplete(sum_a, rhs.0)?;
        let sum_b = checked_add_incomplete(sum_b, zero.neg())?;
        let result = checked_add_incomplete(sum_b, zero)?;
        let result = checked_add_incomplete(result, start.neg())?;

        Some(UndecicDigest(result))
    }
}

impl<F: Field> Add for UndecicDigest<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let start = Self::starting_digest().0;

        let sum_a = start.add_incomplete(self.0).sub_incomplete(Self::zero().0);
        let sum_b = sum_a.add_incomplete(rhs.0).sub_incomplete(Self::zero().0);

        let mut result = sum_b;
        result.add_assign(UndecicDigest::<F>::zero().0);
        result.sub_assign(start);

        UndecicDigest(result)
    }
}

impl<F: Field> Sum for UndecicDigest<F> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let start = UndecicDigest::<F>::starting_digest().0;

        // Computation order is start + (digest1 - offset) + (digest2 - offset) + ... + (digestN -
        // offset) + offset - start.
        let mut ret = iter.fold(start, |acc, x| {
            let sum_offset = acc.add_incomplete(x.0);
            sum_offset.sub_incomplete(UndecicDigest::<F>::zero().0)
        });

        ret.add_assign(UndecicDigest::<F>::zero().0);
        ret.sub_assign(start);
        UndecicDigest(ret)
    }
}

#[cfg(test)]
mod test {
    use crate::undecic_curve::{CURVE_WITNESS_DUMMY_POINT_X, CURVE_WITNESS_DUMMY_POINT_Y};

    use super::*;

    use sp1_primitives::SP1Field;
    #[test]
    fn test_const_points() {
        let x: UndecicExtension<SP1Field> = UndecicExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_X[i])
        });
        let y: UndecicExtension<SP1Field> = UndecicExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_Y[i])
        });
        let point = UndecicCurve { x, y };
        assert!(point.check_on_point());
        let x: UndecicExtension<SP1Field> =
            UndecicExtension::from_base_fn(|i| SP1Field::from_canonical_u32(DIGEST_SUM_START_X[i]));
        let y: UndecicExtension<SP1Field> =
            UndecicExtension::from_base_fn(|i| SP1Field::from_canonical_u32(DIGEST_SUM_START_Y[i]));
        let point = UndecicCurve { x, y };
        assert!(point.check_on_point());
        let x: UndecicExtension<SP1Field> = UndecicExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_WITNESS_DUMMY_POINT_X[i])
        });
        let y: UndecicExtension<SP1Field> = UndecicExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_WITNESS_DUMMY_POINT_Y[i])
        });
        let point = UndecicCurve { x, y };
        assert!(point.check_on_point());
    }

    #[test]
    fn test_checked_add_rejects_exceptional_intermediate() {
        let lhs = UndecicDigest::<SP1Field>::zero();
        let intermediate = UndecicDigest::<SP1Field>::starting_digest()
            .0
            .add_incomplete(lhs.0)
            .sub_incomplete(UndecicDigest::zero().0);

        // This is a valid curve point, but adding it next would use equal x-coordinates and divide
        // by zero in the incomplete addition formula.
        assert!(intermediate.check_on_point());
        assert_eq!(lhs.checked_add(UndecicDigest(intermediate)), None);
    }

    #[test]
    fn test_checked_add_matches_add() {
        let lhs = UndecicDigest::<SP1Field>::zero();
        let rhs = UndecicDigest::<SP1Field>::zero();

        assert_eq!(lhs.checked_add(rhs), Some(lhs + rhs));
    }
}
