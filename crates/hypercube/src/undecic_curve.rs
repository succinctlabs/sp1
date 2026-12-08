//! Elliptic Curve `y^2 = x^3 + x + 19z` over the `F_{p^11} = F_p[z]/(z^11 - 5z - 5)` extension
//! field.
use crate::{inner_perm, undecic_extension::UndecicExtension};
use deepsize2::DeepSizeOf;
use serde::{Deserialize, Serialize};
use slop_algebra::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use slop_symmetric::Permutation;
use sp1_primitives::SP1Field;
use std::ops::Add;

/// An undecic elliptic curve point on y^2 = x^3 + x + 19z over field
/// `F_{p^11} = F_p[z]/(z^11 - 5z - 5)`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash, DeepSizeOf)]
#[repr(C)]
pub struct UndecicCurve<F> {
    /// The x-coordinate of an elliptic curve point.
    pub x: UndecicExtension<F>,
    /// The y-coordinate of an elliptic curve point.
    pub y: UndecicExtension<F>,
}

/// The x-coordinate for a curve point used as a witness for padding interactions, derived from `e`.
pub const CURVE_WITNESS_DUMMY_POINT_X: [u32; 11] = [
    0x2718281, 0x8284590, 0x4523536, 0x0287471, 0x3526624, 0x9775724, 0x7093699, 0x9595749,
    0x6696762, 0x7724076, 0x6303535,
];

/// The y-coordinate for a curve point used as a witness for padding interactions, derived from `e`.
pub const CURVE_WITNESS_DUMMY_POINT_Y: [u32; 11] = [
    508122638, 443397504, 360417450, 748654000, 1189835647, 1060578106, 168373229, 1302701213,
    974128092, 50439427, 1771066359,
];

impl<F: Field> UndecicCurve<F> {
    /// Returns the dummy point.
    #[must_use]
    pub fn dummy() -> Self {
        Self {
            x: UndecicExtension::from_base_fn(|i| {
                F::from_canonical_u32(CURVE_WITNESS_DUMMY_POINT_X[i])
            }),
            y: UndecicExtension::from_base_fn(|i| {
                F::from_canonical_u32(CURVE_WITNESS_DUMMY_POINT_Y[i])
            }),
        }
    }

    /// Check if an `UndecicCurve` struct is on the elliptic curve.
    pub fn check_on_point(&self) -> bool {
        self.y.square() == Self::curve_formula(self.x)
    }

    /// Negates an `UndecicCurve` point.
    #[must_use]
    pub fn neg(&self) -> Self {
        UndecicCurve { x: self.x, y: -self.y }
    }

    #[must_use]
    /// Adds two elliptic curve points, assuming that the addition doesn't lead to the exception
    /// cases of weierstrass addition.
    pub fn add_incomplete(&self, other: UndecicCurve<F>) -> Self {
        let slope = (other.y - self.y) / (other.x - self.x);
        let result_x = slope.square() - self.x - other.x;
        let result_y = slope * (self.x - result_x) - self.y;
        Self { x: result_x, y: result_y }
    }

    /// Add assigns an elliptic curve point, assuming that the addition doesn't lead to the
    /// exception cases of weierstrass addition.
    pub fn add_assign(&mut self, other: UndecicCurve<F>) {
        let result = self.add_incomplete(other);
        self.x = result.x;
        self.y = result.y;
    }

    #[must_use]
    /// Double the elliptic curve point.
    pub fn double(&self) -> Self {
        let slope = (self.x * self.x * F::from_canonical_u8(3u8) + F::one()) / (self.y * F::two());
        let result_x = slope.square() - self.x * F::two();
        let result_y = slope * (self.x - result_x) - self.y;
        Self { x: result_x, y: result_y }
    }

    /// Subtracts two elliptic curve points, assuming that the subtraction doesn't lead to the
    /// exception cases of weierstrass addition.
    #[must_use]
    pub fn sub_incomplete(&self, other: UndecicCurve<F>) -> Self {
        self.add_incomplete(other.neg())
    }

    /// Subtract assigns an elliptic curve point, assuming that the subtraction doesn't lead to the
    /// exception cases of weierstrass addition.
    pub fn sub_assign(&mut self, other: UndecicCurve<F>) {
        let result = self.add_incomplete(other.neg());
        self.x = result.x;
        self.y = result.y;
    }
}

impl<F: AbstractField> UndecicCurve<F> {
    /// Evaluates the curve formula x^3 + x + 19z
    pub fn curve_formula(x: UndecicExtension<F>) -> UndecicExtension<F> {
        let mut result = x.cube() + x;
        result.0[1] += F::from_canonical_u32(19);
        result
    }
}

impl<F: PrimeField32> UndecicCurve<F> {
    /// Lift an x coordinate into an elliptic curve.
    /// As an x-coordinate may not be a valid one, we allow an additional value in `[0, 256)` to the
    /// hash input. Also, we always return the curve point with y-coordinate within `[1,
    /// (p-1)/2]`, where p is the characteristic. The returned values are the curve point, the
    /// offset used, and the hash input and output.
    ///
    /// TODO: this function should maybe take a Perm argument or express the dependency in some way.
    pub fn lift_x(m: [F; 8]) -> (Self, u8, [F; 16], [F; 16]) {
        let perm = inner_perm();
        for offset in 0..=255 {
            let m_trial = [
                m[0],
                m[1],
                m[2],
                m[3],
                m[4],
                m[5],
                m[6],
                m[7] + F::from_canonical_u32(1 << 16) * F::from_canonical_u8(offset),
                F::zero(),
                F::zero(),
                F::zero(),
                F::zero(),
                F::zero(),
                F::zero(),
                F::zero(),
                F::zero(),
            ];

            let m_hash = perm
                .permute(m_trial.map(|x| SP1Field::from_canonical_u32(x.as_canonical_u32())))
                .map(|x| F::from_canonical_u32(x.as_canonical_u32()));
            let result = m_hash[..11].try_into().unwrap();
            let x_trial = UndecicExtension(result);

            let y_sq = Self::curve_formula(x_trial);
            if let Some(y) = y_sq.sqrt() {
                if y.is_exception() {
                    continue;
                }
                if y.is_send() {
                    return (Self { x: x_trial, y: -y }, offset, m_trial, m_hash);
                }
                return (Self { x: x_trial, y }, offset, m_trial, m_hash);
            }
        }
        panic!("curve point couldn't be found after 256 attempts");
    }
}

impl<F: AbstractField> UndecicCurve<F> {
    /// Given three points p1, p2, p3, the function is zero if and only if p3.x == (p1 + p2).x
    /// assuming that no weierstrass edge cases occur.
    pub fn sum_checker_x(
        p1: UndecicCurve<F>,
        p2: UndecicCurve<F>,
        p3: UndecicCurve<F>,
    ) -> UndecicExtension<F> {
        (p1.x.clone() + p2.x.clone() + p3.x) * (p2.x.clone() - p1.x.clone()).square()
            - (p2.y - p1.y).square()
    }

    /// Given three points p1, p2, p3, the function is zero if and only if p3.y == (p1 + p2).y
    /// assuming that no weierstrass edge cases occur.
    pub fn sum_checker_y(
        p1: UndecicCurve<F>,
        p2: UndecicCurve<F>,
        p3: UndecicCurve<F>,
    ) -> UndecicExtension<F> {
        (p1.y.clone() + p3.y.clone()) * (p2.x.clone() - p1.x.clone())
            - (p2.y - p1.y.clone()) * (p1.x - p3.x)
    }
}

impl<T> UndecicCurve<T> {
    /// Convert an `UndecicCurve<S>` into `UndecicCurve<T>`, with a map that implements `FnMut(S) ->
    /// T`.
    pub fn convert<S: Copy, G: FnMut(S) -> T>(point: UndecicCurve<S>, mut f: G) -> Self {
        UndecicCurve {
            x: UndecicExtension(point.x.0.map(&mut f)),
            y: UndecicExtension(point.y.0.map(&mut f)),
        }
    }
}

/// An undecic elliptic curve point on y^2 = x^3 + x + 19z over field
/// `F_{p^11} = F_p[z]/(z^11 - 5z - 5)`, including the point at infinity.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum UndecicCurveComplete<T> {
    /// The point at infinity.
    Infinity,
    /// The affine point which can be represented with an `UndecicCurve<T>` structure.
    Affine(UndecicCurve<T>),
}

impl<F: Field> Add for UndecicCurveComplete<F> {
    type Output = Self;
    fn add(self, rhs: Self) -> Self::Output {
        if self.is_infinity() {
            return rhs;
        }
        if rhs.is_infinity() {
            return self;
        }
        let point1 = self.point();
        let point2 = rhs.point();
        if point1.x != point2.x {
            return Self::Affine(point1.add_incomplete(point2));
        }
        if point1.y == point2.y {
            return Self::Affine(point1.double());
        }
        Self::Infinity
    }
}

impl<F: Field> UndecicCurveComplete<F> {
    /// Returns whether or not the point is a point at infinity.
    pub fn is_infinity(&self) -> bool {
        match self {
            Self::Infinity => true,
            Self::Affine(_) => false,
        }
    }

    /// Asserts that the point is not a point at infinity, and returns the `UndecicCurve` value.
    pub fn point(&self) -> UndecicCurve<F> {
        match self {
            Self::Infinity => panic!("point() called for point at infinity"),
            Self::Affine(point) => *point,
        }
    }
}

#[cfg(test)]
mod tests {
    use rayon::prelude::*;
    use rayon_scan::ScanParallelIterator;
    use sp1_primitives::SP1Field;
    use std::time::Instant;

    use super::*;

    #[test]
    fn test_lift_x() {
        let x = [
            SP1Field::from_canonical_u32(0x2013),
            SP1Field::from_canonical_u32(0x2015),
            SP1Field::from_canonical_u32(0x2016),
            SP1Field::from_canonical_u32(0x2023),
            SP1Field::from_canonical_u32(0x2024),
            SP1Field::from_canonical_u32(0x2016),
            SP1Field::from_canonical_u32(0x2017),
            SP1Field::from_canonical_u32(0),
        ];
        let (curve_point, _, _, _) = UndecicCurve::<SP1Field>::lift_x(x);
        assert!(curve_point.check_on_point());
        assert!(curve_point.y.is_receive());
    }

    #[test]
    fn test_double() {
        let x = [
            SP1Field::from_canonical_u32(0x2013),
            SP1Field::from_canonical_u32(0x2015),
            SP1Field::from_canonical_u32(0x2016),
            SP1Field::from_canonical_u32(0x2023),
            SP1Field::from_canonical_u32(0x2024),
            SP1Field::from_canonical_u32(0x2016),
            SP1Field::from_canonical_u32(0x2017),
            SP1Field::from_canonical_u32(0x2018),
        ];
        let (curve_point, _, _, _) = UndecicCurve::<SP1Field>::lift_x(x);
        let double_point = curve_point.double();
        assert!(double_point.check_on_point());
    }

    #[test]
    fn test_curve_order() {
        let order = "4109223735958498767327749237445279581763589078874651570404758141213533283837441480626998806132134289947"
            .parse::<num_bigint::BigUint>()
            .unwrap();
        let point = UndecicCurveComplete::Affine(UndecicCurve::<SP1Field>::dummy());
        let mut multiple = UndecicCurveComplete::Infinity;
        for i in (0..order.bits()).rev() {
            multiple = multiple + multiple;
            if order.bit(i) {
                multiple = multiple + point;
            }
        }
        assert!(multiple.is_infinity());
    }

    #[test]
    #[ignore = "benchmarking purposes only"]
    #[allow(clippy::print_stdout)]
    fn test_simple_bench() {
        const D: u32 = 1 << 16;
        let mut vec = Vec::with_capacity(D as usize);
        let mut sum = Vec::with_capacity(D as usize);
        let start = Instant::now();
        for i in 0..D {
            let x = [
                SP1Field::from_canonical_u32(i + 25),
                SP1Field::from_canonical_u32(2 * i + 376),
                SP1Field::from_canonical_u32(4 * i + 23),
                SP1Field::from_canonical_u32(8 * i + 531),
                SP1Field::from_canonical_u32(16 * i + 542),
                SP1Field::from_canonical_u32(32 * i + 196),
                SP1Field::from_canonical_u32(64 * i + 667),
                SP1Field::from_canonical_u32(128 * i + 123),
            ];
            let (curve_point, _, _, _) = UndecicCurve::<SP1Field>::lift_x(x);
            vec.push(curve_point);
        }
        println!("Time elapsed: {:?}", start.elapsed());
        let start = Instant::now();
        for i in 0..D {
            sum.push(vec[i as usize].add_incomplete(vec[((i + 1) % D) as usize]));
        }
        println!("Time elapsed: {:?}", start.elapsed());
        let start = Instant::now();
        for i in 0..(D as usize) {
            assert_eq!(
                UndecicCurve::<SP1Field>::sum_checker_x(vec[i], vec[(i + 1) % D as usize], sum[i]),
                UndecicExtension::<SP1Field>::zero()
            );
            assert_eq!(
                UndecicCurve::<SP1Field>::sum_checker_y(vec[i], vec[(i + 1) % D as usize], sum[i]),
                UndecicExtension::<SP1Field>::zero()
            );
        }
        println!("Time elapsed: {:?}", start.elapsed());
    }

    #[test]
    #[ignore = "benchmarking purposes only"]
    #[allow(clippy::print_stdout)]
    fn test_parallel_bench() {
        const D: u32 = 1 << 20;
        let mut vec = Vec::with_capacity(D as usize);
        let start = Instant::now();
        for i in 0..D {
            let x = [
                SP1Field::from_canonical_u32(i + 25),
                SP1Field::from_canonical_u32(2 * i + 376),
                SP1Field::from_canonical_u32(4 * i + 23),
                SP1Field::from_canonical_u32(8 * i + 531),
                SP1Field::from_canonical_u32(16 * i + 542),
                SP1Field::from_canonical_u32(32 * i + 196),
                SP1Field::from_canonical_u32(64 * i + 667),
                SP1Field::from_canonical_u32(128 * i + 123),
            ];
            let (curve_point, _, _, _) = UndecicCurve::<SP1Field>::lift_x(x);
            vec.push(UndecicCurveComplete::Affine(curve_point));
        }
        println!("Time elapsed: {:?}", start.elapsed());

        let mut cum_sum = UndecicCurveComplete::Infinity;
        let start = Instant::now();
        for point in &vec {
            cum_sum = cum_sum + *point;
        }
        println!("Time elapsed: {:?}", start.elapsed());
        let start = Instant::now();
        let par_sum = vec
            .into_par_iter()
            .with_min_len(1 << 16)
            .scan(|a, b| *a + *b, UndecicCurveComplete::Infinity)
            .collect::<Vec<UndecicCurveComplete<SP1Field>>>();
        println!("Time elapsed: {:?}", start.elapsed());
        assert_eq!(cum_sum, *par_sum.last().unwrap());
    }
}
