//! Elliptic Curve digests with a starting point to avoid weierstrass addition exceptions.
use crate::{global_curve::GlobalCurve, global_extension::GlobalExtension};
use deepsize2::DeepSizeOf;
use serde::{Deserialize, Serialize};
use slop_algebra::{AbstractExtensionField, AbstractField, Field};
use std::{iter::Sum, ops::Add};

pub use crate::global_curve_constants::{
    CURVE_CUMULATIVE_SUM_START_X, CURVE_CUMULATIVE_SUM_START_Y, DIGEST_SUM_START_X,
    DIGEST_SUM_START_Y,
};

/// A global cumulative sum digest, a point on the elliptic curve that `GlobalCurve<F>` represents.
/// As these digests start with the `CURVE_CUMULATIVE_SUM_START` point, they require special summing
/// logic.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash, DeepSizeOf)]
#[repr(C)]
pub struct GlobalDigest<F>(pub GlobalCurve<F>);

impl<F: AbstractField> GlobalDigest<F> {
    #[must_use]
    /// The zero digest, the starting point of the accumulation of curve points derived from the
    /// scheme.
    pub fn zero() -> Self {
        GlobalDigest(GlobalCurve {
            x: GlobalExtension::<F>::from_base_fn(|i| {
                F::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_X[i])
            }),
            y: GlobalExtension::<F>::from_base_fn(|i| {
                F::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_Y[i])
            }),
        })
    }

    #[must_use]
    /// The digest used for starting the accumulation of digests.
    pub fn starting_digest() -> Self {
        GlobalDigest(GlobalCurve {
            x: GlobalExtension::<F>::from_base_fn(|i| F::from_canonical_u32(DIGEST_SUM_START_X[i])),
            y: GlobalExtension::<F>::from_base_fn(|i| F::from_canonical_u32(DIGEST_SUM_START_Y[i])),
        })
    }
}

impl<F: Field> GlobalDigest<F> {
    /// Checks that the digest is zero, the starting point of the accumulation.
    pub fn is_zero(&self) -> bool {
        *self == GlobalDigest::<F>::zero()
    }

    /// Adds two digests, returning `None` if an incomplete curve addition is exceptional.
    pub fn checked_add(self, rhs: Self) -> Option<Self> {
        fn checked_add_incomplete<F: Field>(
            lhs: GlobalCurve<F>,
            rhs: GlobalCurve<F>,
        ) -> Option<GlobalCurve<F>> {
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

        Some(GlobalDigest(result))
    }
}

impl<F: Field> Add for GlobalDigest<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        let start = Self::starting_digest().0;

        let sum_a = start.add_incomplete(self.0).sub_incomplete(Self::zero().0);
        let sum_b = sum_a.add_incomplete(rhs.0).sub_incomplete(Self::zero().0);

        let mut result = sum_b;
        result.add_assign(GlobalDigest::<F>::zero().0);
        result.sub_assign(start);

        GlobalDigest(result)
    }
}

impl<F: Field> Sum for GlobalDigest<F> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let start = GlobalDigest::<F>::starting_digest().0;

        // Computation order is start + (digest1 - offset) + (digest2 - offset) + ... + (digestN -
        // offset) + offset - start.
        let mut ret = iter.fold(start, |acc, x| {
            let sum_offset = acc.add_incomplete(x.0);
            sum_offset.sub_incomplete(GlobalDigest::<F>::zero().0)
        });

        ret.add_assign(GlobalDigest::<F>::zero().0);
        ret.sub_assign(start);
        GlobalDigest(ret)
    }
}

#[cfg(test)]
mod test {
    use crate::global_curve::{CURVE_WITNESS_DUMMY_POINT_X, CURVE_WITNESS_DUMMY_POINT_Y};

    use super::*;

    use sp1_primitives::SP1Field;
    #[test]
    fn test_const_points() {
        let x: GlobalExtension<SP1Field> = GlobalExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_X[i])
        });
        let y: GlobalExtension<SP1Field> = GlobalExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_CUMULATIVE_SUM_START_Y[i])
        });
        let point = GlobalCurve { x, y };
        assert!(point.check_on_point());
        let x: GlobalExtension<SP1Field> =
            GlobalExtension::from_base_fn(|i| SP1Field::from_canonical_u32(DIGEST_SUM_START_X[i]));
        let y: GlobalExtension<SP1Field> =
            GlobalExtension::from_base_fn(|i| SP1Field::from_canonical_u32(DIGEST_SUM_START_Y[i]));
        let point = GlobalCurve { x, y };
        assert!(point.check_on_point());
        let x: GlobalExtension<SP1Field> = GlobalExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_WITNESS_DUMMY_POINT_X[i])
        });
        let y: GlobalExtension<SP1Field> = GlobalExtension::from_base_fn(|i| {
            SP1Field::from_canonical_u32(CURVE_WITNESS_DUMMY_POINT_Y[i])
        });
        let point = GlobalCurve { x, y };
        assert!(point.check_on_point());
    }

    #[test]
    fn test_checked_add_rejects_exceptional_intermediate() {
        let lhs = GlobalDigest::<SP1Field>::zero();
        let intermediate = GlobalDigest::<SP1Field>::starting_digest()
            .0
            .add_incomplete(lhs.0)
            .sub_incomplete(GlobalDigest::zero().0);

        // This is a valid curve point, but adding it next would use equal x-coordinates and divide
        // by zero in the incomplete addition formula.
        assert!(intermediate.check_on_point());
        assert_eq!(lhs.checked_add(GlobalDigest(intermediate)), None);
    }

    #[test]
    fn test_checked_add_matches_add() {
        let lhs = GlobalDigest::<SP1Field>::zero();
        let rhs = GlobalDigest::<SP1Field>::zero();

        assert_eq!(lhs.checked_add(rhs), Some(lhs + rhs));
    }
}
