pub mod ed25519;

use generic_array::GenericArray;
use num::{BigUint, Zero};
use serde::{Deserialize, Serialize};
use std::sync::LazyLock;

use ::curve25519_dalek::edwards::{CompressedEdwardsY, EdwardsPoint};

use super::CurveType;
use crate::{
    params::{FieldParameters, NumLimbs},
    AffinePoint, EllipticCurve, EllipticCurveParameters,
};

use crate::{
    edwards::ed25519::{Ed25519, Ed25519BaseField, Ed25519Parameters},
    params::NumWords,
};
use typenum::Unsigned;

pub type Limbs = <Ed25519BaseField as NumLimbs>::Limbs;
pub const NUM_LIMBS: usize = Limbs::USIZE;

pub type WordsFieldElement = <Ed25519BaseField as NumWords>::WordsFieldElement;
pub const WORDS_FIELD_ELEMENT: usize = WordsFieldElement::USIZE;

#[allow(unused)]
pub type WordsCurvePoint = <Ed25519BaseField as NumWords>::WordsCurvePoint;
pub const WORDS_CURVE_POINT: usize = WordsCurvePoint::USIZE;

pub trait EdwardsParameters: EllipticCurveParameters {
    const D: GenericArray<u8, <Self::BaseField as NumLimbs>::Limbs>;

    fn generator() -> (BigUint, BigUint);

    fn prime_group_order() -> BigUint;

    fn d_biguint() -> BigUint {
        let mut modulus = BigUint::zero();
        for (i, limb) in Self::D.iter().enumerate() {
            modulus += BigUint::from(*limb) << (8 * i);
        }
        modulus
    }

    fn neutral() -> (BigUint, BigUint) {
        (BigUint::from(0u32), BigUint::from(1u32))
    }
}

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize)]
#[serde(bound = "")]
pub struct EdwardsCurve<E: EdwardsParameters>(pub E);

impl EdwardsParameters for EdwardsCurve<Ed25519Parameters> {
    const D: GenericArray<u8, <Self::BaseField as NumLimbs>::Limbs> = Ed25519Parameters::D;

    fn generator() -> (BigUint, BigUint) {
        Ed25519Parameters::generator()
    }

    fn prime_group_order() -> BigUint {
        Ed25519Parameters::prime_group_order()
    }

    fn d_biguint() -> BigUint {
        Ed25519Parameters::d_biguint()
    }

    fn neutral() -> (BigUint, BigUint) {
        Ed25519Parameters::neutral()
    }
}

impl<E: EdwardsParameters> EllipticCurveParameters for EdwardsCurve<E> {
    type BaseField = E::BaseField;
    const CURVE_TYPE: CurveType = E::CURVE_TYPE;
}

impl<E: EdwardsParameters> EdwardsCurve<E> {
    pub fn prime_group_order() -> BigUint {
        E::prime_group_order()
    }

    pub fn neutral() -> AffinePoint<Self> {
        let (x, y) = E::neutral();
        AffinePoint::new(x, y)
    }
}

impl EllipticCurve for EdwardsCurve<Ed25519Parameters> {
    fn ec_add(p: &AffinePoint<Self>, q: &AffinePoint<Self>) -> AffinePoint<Self> {
        p.ed_add(q)
    }

    fn ec_double(p: &AffinePoint<Self>) -> AffinePoint<Self> {
        p.ed_double()
    }

    fn ec_generator() -> AffinePoint<Self> {
        let (x, y) = Ed25519Parameters::generator();
        AffinePoint::new(x, y)
    }

    fn ec_neutral() -> Option<AffinePoint<Self>> {
        Some(Self::neutral())
    }

    fn ec_neg(p: &AffinePoint<Self>) -> AffinePoint<Self> {
        let modulus = Ed25519BaseField::modulus();
        AffinePoint::new(&modulus - &p.x, p.y.clone())
    }
}

impl AffinePoint<Ed25519> {
    pub(crate) fn ed_add(&self, other: &Self) -> Self {
        if self.x == other.x && self.y == other.y {
            return self.ed_double();
        }

        match (affine_to_dalek(self), affine_to_dalek(other)) {
            (Some(point), Some(other_point)) => dalek_to_affine(&(point + other_point)),
            _ => self.ed_add_biguint(other),
        }
    }

    pub(crate) fn ed_double(&self) -> Self {
        match affine_to_dalek(self) {
            Some(point) => dalek_to_affine(&(point + point)),
            None => self.ed_add_biguint(self),
        }
    }

    fn ed_add_biguint(&self, other: &Self) -> Self {
        let p = Ed25519BaseField::modulus();
        let x_3n = (&self.x * &other.y + &self.y * &other.x) % &p;
        let y_3n = (&self.y * &other.y + &self.x * &other.x) % &p;

        let all_xy = (&self.x * &self.y * &other.x * &other.y) % &p;
        let dxy = (Ed25519Parameters::d_biguint() * all_xy) % &p;
        let den_x = (1u32 + &dxy) % &p;
        let den_y = (1u32 + &p - dxy) % &p;
        let den_product_inv = (&den_x * &den_y % &p).modpow(&(&p - 2u32), &p);

        AffinePoint::new(
            x_3n * &den_y * &den_product_inv % &p,
            y_3n * &den_x * den_product_inv % &p,
        )
    }
}

fn affine_to_dalek(point: &AffinePoint<Ed25519>) -> Option<EdwardsPoint> {
    // Inputs with unreduced coordinates (y >= p) or off-curve coordinates
    // will not match the reconstructed canonical point and fall back to biguint.
    let mut compressed = [0u8; 32];
    let y = point.y.to_bytes_le();
    if y.len() > 32 {
        return None;
    }
    compressed[..y.len()].copy_from_slice(&y);
    compressed[31] |= u8::from(point.x.bit(0)) << 7;

    let dalek_point = CompressedEdwardsY(compressed).decompress()?;
    let reconstructed = dalek_to_affine(&dalek_point);
    if reconstructed.x == point.x && reconstructed.y == point.y {
        Some(dalek_point)
    } else {
        None
    }
}

fn dalek_to_affine(point: &EdwardsPoint) -> AffinePoint<Ed25519> {
    static SQRT_M1_TORSION_POINT: LazyLock<EdwardsPoint> = LazyLock::new(|| {
        CompressedEdwardsY([0u8; 32]).decompress().expect("(sqrt(-1), 0) must be valid")
    });

    const NEG_SQRT_M1: [u8; 32] = [
        61, 95, 241, 181, 216, 228, 17, 59, 135, 27, 208, 82, 249, 231, 188, 208, 88, 40, 4, 194,
        102, 255, 178, 212, 244, 32, 62, 176, 127, 219, 124, 84,
    ];

    let mut y_bytes = point.compress().to_bytes();
    y_bytes[31] &= 0x7f;

    // Adding (sqrt(-1), 0) maps (x, y) to (sqrt(-1) * y, sqrt(-1) * x).
    // This gives access to x through Dalek's compressed point interface.
    let mut x_times_sqrt_m1_bytes = (point + *SQRT_M1_TORSION_POINT).compress().to_bytes();
    x_times_sqrt_m1_bytes[31] &= 0x7f;

    let modulus = Ed25519BaseField::modulus();
    let x = (BigUint::from_bytes_le(&x_times_sqrt_m1_bytes) * BigUint::from_bytes_le(&NEG_SQRT_M1))
        % modulus;
    let y = BigUint::from_bytes_le(&y_bytes);

    AffinePoint::new(x, y)
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use num::bigint::RandBigInt;
    use rand::thread_rng;

    use super::*;
    use crate::edwards::ed25519::{Ed25519, Ed25519Parameters};

    #[test]
    fn test_bigint_ed_add() {
        type E = Ed25519;
        let neutral = E::neutral();
        let base = E::ec_generator();

        assert_eq!(&base + &neutral, base);
        assert_eq!(&neutral + &base, base);
        assert_eq!(&neutral + &neutral, neutral);
    }

    #[test]
    fn test_biguint_scalar_mul() {
        type E = Ed25519;
        let base = E::ec_generator();

        let d = Ed25519Parameters::d_biguint();
        let p = <E as EllipticCurveParameters>::BaseField::modulus();
        assert_eq!((d * 121666u32) % &p, (&p - 121665u32) % &p);

        let mut rng = thread_rng();
        for _ in 0..10 {
            let x = rng.gen_biguint(24);
            let y = rng.gen_biguint(25);

            let x_base = &base * &x;
            let y_x_base = &x_base * &y;
            let xy = &x * &y;
            let xy_base = &base * &xy;
            assert_eq!(y_x_base, xy_base);
        }

        let order = BigUint::from(2u32).pow(252)
            + BigUint::from(27742317777372353535851937790883648493u128);
        assert_eq!(base, &base + &(&base * &order));
    }

    #[test]
    fn test_dalek_ed_add_matches_affine_formula() {
        type E = Ed25519;
        let base = E::ec_generator();
        let modulus = <E as EllipticCurveParameters>::BaseField::modulus();
        let d = Ed25519Parameters::d_biguint();
        let mut rng = thread_rng();

        for _ in 0..10 {
            let p = &base * &rng.gen_biguint(64);
            let q = &base * &rng.gen_biguint(64);
            let all_xy = (&p.x * &p.y * &q.x * &q.y) % &modulus;
            let dxy = (&d * all_xy) % &modulus;
            let den_x = ((1u32 + &dxy) % &modulus).modpow(&(&modulus - 2u32), &modulus);
            let den_y = ((1u32 + &modulus - dxy) % &modulus).modpow(&(&modulus - 2u32), &modulus);
            let expected_x = (&p.x * &q.y + &p.y * &q.x) * den_x % &modulus;
            let expected_y = (&p.y * &q.y + &p.x * &q.x) * den_y % &modulus;

            assert_eq!(&p + &q, AffinePoint::new(expected_x, expected_y));
            assert_eq!(E::ec_double(&p), &p + &p);
            assert_eq!(p.ed_double(), p.ed_add_biguint(&p));
        }
    }

    #[test]
    fn test_biguint_ed_add_accepts_invalid_points() {
        type E = Ed25519;
        let p = AffinePoint::new(
            BigUint::from_str(
                "90393249858788985237231628593243673548167146579814268721945474994541877372611",
            )
            .unwrap(),
            BigUint::from_str(
                "33321104029277118100578831462130550309254424135206412570121538923759338004303",
            )
            .unwrap(),
        );
        let q = AffinePoint::new(
            BigUint::from_str(
                "61717728572175158701898635111983295176935961585742968051419350619945173564869",
            )
            .unwrap(),
            BigUint::from_str(
                "28137966556353620208933066709998005335145594788896528644015312259959272398451",
            )
            .unwrap(),
        );
        let expected = AffinePoint::<E>::new(
            BigUint::from_str(
                "36213413123116753589144482590359479011148956763279542162278577842046663495729",
            )
            .unwrap(),
            BigUint::from_str(
                "17093345531692682197799066694073110060588941459686871373458223451938707761683",
            )
            .unwrap(),
        );

        assert_eq!(p.ed_add_biguint(&q), expected);
        assert_eq!(&p + &q, expected);
        assert_eq!(p.ed_double(), p.ed_add_biguint(&p));
        assert_eq!(q.ed_double(), q.ed_add_biguint(&q));

        // undecompressible y must fall back to ed_add_biguint, not panic
        let p_undecomp = AffinePoint::<E>::new(BigUint::from(7u32), BigUint::from(2u32));
        let q_undecomp = AffinePoint::<E>::new(BigUint::from(9u32), BigUint::from(102u32));
        assert_eq!(&p_undecomp + &q_undecomp, p_undecomp.ed_add_biguint(&q_undecomp));

        // coordinates wider than 32 bytes must be caught by length guard and fall back
        let wide = AffinePoint::<E>::new(BigUint::from(1u32), BigUint::from(1u32) << 300u32);
        assert_eq!(wide.ed_double(), wide.ed_add_biguint(&wide));

        // verified valid points must take the dalek fast path
        let base = E::ec_generator();
        assert!(affine_to_dalek(&base).is_some());
        let g2 = E::ec_double(&base);
        assert!(affine_to_dalek(&g2).is_some());
        let g3 = &base + &g2;
        assert!(affine_to_dalek(&g3).is_some());
    }
}
