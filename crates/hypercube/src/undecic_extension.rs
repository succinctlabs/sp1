//! A degree 11 extension with an irreducible polynomial `z^11 - 5z - 5`.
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

use crate::air::{SP1AirBuilder, UndecicExtensionAirBuilder};

/// A degree 11 extension with an irreducible polynomial `z^11 - 5z - 5`.
///
/// The field can be constructed as `F_{p^11} = F_p[z]/(z^11 - 5z - 5)`.
#[derive(
    Debug, Clone, Copy, Default, Serialize, Deserialize, PartialEq, Eq, Hash, deepsize2::DeepSizeOf,
)]
#[repr(C)]
pub struct UndecicExtension<F>(pub [F; 11]);

impl<F: AbstractField> AbstractField for UndecicExtension<F> {
    type F = UndecicExtension<F::F>;

    fn zero() -> Self {
        UndecicExtension([
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn one() -> Self {
        UndecicExtension([
            F::one(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn two() -> Self {
        UndecicExtension([
            F::two(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn neg_one() -> Self {
        UndecicExtension([
            F::neg_one(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_f(f: Self::F) -> Self {
        UndecicExtension([
            F::from_f(f.0[0]),
            F::from_f(f.0[1]),
            F::from_f(f.0[2]),
            F::from_f(f.0[3]),
            F::from_f(f.0[4]),
            F::from_f(f.0[5]),
            F::from_f(f.0[6]),
            F::from_f(f.0[7]),
            F::from_f(f.0[8]),
            F::from_f(f.0[9]),
            F::from_f(f.0[10]),
        ])
    }

    fn from_bool(b: bool) -> Self {
        UndecicExtension([
            F::from_bool(b),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_canonical_u8(n: u8) -> Self {
        UndecicExtension([
            F::from_canonical_u8(n),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_canonical_u16(n: u16) -> Self {
        UndecicExtension([
            F::from_canonical_u16(n),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_canonical_u32(n: u32) -> Self {
        UndecicExtension([
            F::from_canonical_u32(n),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_canonical_u64(n: u64) -> Self {
        UndecicExtension([
            F::from_canonical_u64(n),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_canonical_usize(n: usize) -> Self {
        UndecicExtension([
            F::from_canonical_usize(n),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_wrapped_u32(n: u32) -> Self {
        UndecicExtension([
            F::from_wrapped_u32(n),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn from_wrapped_u64(n: u64) -> Self {
        UndecicExtension([
            F::from_wrapped_u64(n),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }

    fn generator() -> Self {
        UndecicExtension([
            F::zero(),
            F::one(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }
}

impl<F: Field> Field for UndecicExtension<F> {
    type Packing = Self;

    fn try_inverse(&self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }
        Some(self.inv())
    }

    fn order() -> BigUint {
        F::order().pow(11)
    }
}

impl<F: AbstractField> AbstractExtensionField<F> for UndecicExtension<F> {
    const D: usize = 11;

    fn from_base(b: F) -> Self {
        Self::from(b)
    }

    fn from_base_slice(bs: &[F]) -> Self {
        UndecicExtension([
            bs[0].clone(),
            bs[1].clone(),
            bs[2].clone(),
            bs[3].clone(),
            bs[4].clone(),
            bs[5].clone(),
            bs[6].clone(),
            bs[7].clone(),
            bs[8].clone(),
            bs[9].clone(),
            bs[10].clone(),
        ])
    }

    fn from_base_fn<G: FnMut(usize) -> F>(f: G) -> Self {
        Self(array::from_fn(f))
    }

    fn as_base_slice(&self) -> &[F] {
        self.0.as_slice()
    }
}

impl<F: Field> ExtensionField<F> for UndecicExtension<F> {
    type ExtensionPacking = UndecicExtension<F::Packing>;
}

impl<F: Field> Packable for UndecicExtension<F> {}

impl<F: AbstractField> Add for UndecicExtension<F> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        let mut res = self.0;
        for (r, rhs_val) in res.iter_mut().zip(rhs.0) {
            *r = (*r).clone() + rhs_val;
        }
        Self(res)
    }
}

impl<F: AbstractField> AddAssign for UndecicExtension<F> {
    fn add_assign(&mut self, rhs: Self) {
        self.0[0] += rhs.0[0].clone();
        self.0[1] += rhs.0[1].clone();
        self.0[2] += rhs.0[2].clone();
        self.0[3] += rhs.0[3].clone();
        self.0[4] += rhs.0[4].clone();
        self.0[5] += rhs.0[5].clone();
        self.0[6] += rhs.0[6].clone();
        self.0[7] += rhs.0[7].clone();
        self.0[8] += rhs.0[8].clone();
        self.0[9] += rhs.0[9].clone();
        self.0[10] += rhs.0[10].clone();
    }
}

impl<F: AbstractField> Sub for UndecicExtension<F> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        let mut res = self.0;
        for (r, rhs_val) in res.iter_mut().zip(rhs.0) {
            *r = (*r).clone() - rhs_val;
        }
        Self(res)
    }
}

impl<F: AbstractField> SubAssign for UndecicExtension<F> {
    fn sub_assign(&mut self, rhs: Self) {
        self.0[0] -= rhs.0[0].clone();
        self.0[1] -= rhs.0[1].clone();
        self.0[2] -= rhs.0[2].clone();
        self.0[3] -= rhs.0[3].clone();
        self.0[4] -= rhs.0[4].clone();
        self.0[5] -= rhs.0[5].clone();
        self.0[6] -= rhs.0[6].clone();
        self.0[7] -= rhs.0[7].clone();
        self.0[8] -= rhs.0[8].clone();
        self.0[9] -= rhs.0[9].clone();
        self.0[10] -= rhs.0[10].clone();
    }
}

impl<F: AbstractField> Neg for UndecicExtension<F> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        let mut res = self.0;
        for r in res.iter_mut() {
            *r = -r.clone();
        }
        Self(res)
    }
}

impl<F: AbstractField> Mul for UndecicExtension<F> {
    type Output = Self;

    /// The multiplication rule for `F_{p^11} = F_p[z]/(z^11 - 5z - 5)`.
    fn mul(self, rhs: Self) -> Self::Output {
        let mut res: [F; 21] = core::array::from_fn(|_| F::zero());
        for i in 0..11 {
            for j in 0..11 {
                res[i + j] = res[i + j].clone() + self.0[i].clone() * rhs.0[j].clone();
            }
        }
        let mut ret: [F; 11] = core::array::from_fn(|i| res[i].clone());
        for i in 11..21 {
            ret[i - 11] = ret[i - 11].clone() + res[i].clone() * F::from_canonical_u32(5);
            ret[i - 10] = ret[i - 10].clone() + res[i].clone() * F::from_canonical_u32(5);
        }
        Self(ret)
    }
}

impl<F: AbstractField> MulAssign for UndecicExtension<F> {
    fn mul_assign(&mut self, rhs: Self) {
        let res = self.clone() * rhs;
        *self = res;
    }
}

impl<F: AbstractField> Product for UndecicExtension<F> {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        let one = Self::one();
        iter.fold(one, |acc, x| acc * x)
    }
}

impl<F: AbstractField> Sum for UndecicExtension<F> {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        let zero = Self::zero();
        iter.fold(zero, |acc, x| acc + x)
    }
}

impl<F: AbstractField> From<F> for UndecicExtension<F> {
    fn from(f: F) -> Self {
        UndecicExtension([
            f,
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
            F::zero(),
        ])
    }
}

impl<F: AbstractField> Add<F> for UndecicExtension<F> {
    type Output = Self;

    fn add(self, rhs: F) -> Self::Output {
        UndecicExtension([
            self.0[0].clone() + rhs,
            self.0[1].clone(),
            self.0[2].clone(),
            self.0[3].clone(),
            self.0[4].clone(),
            self.0[5].clone(),
            self.0[6].clone(),
            self.0[7].clone(),
            self.0[8].clone(),
            self.0[9].clone(),
            self.0[10].clone(),
        ])
    }
}

impl<F: AbstractField> AddAssign<F> for UndecicExtension<F> {
    fn add_assign(&mut self, rhs: F) {
        self.0[0] += rhs;
    }
}

impl<F: AbstractField> Sub<F> for UndecicExtension<F> {
    type Output = Self;

    fn sub(self, rhs: F) -> Self::Output {
        self + (-rhs)
    }
}

impl<F: AbstractField> SubAssign<F> for UndecicExtension<F> {
    fn sub_assign(&mut self, rhs: F) {
        self.0[0] -= rhs;
    }
}

impl<F: AbstractField> Mul<F> for UndecicExtension<F> {
    type Output = Self;

    fn mul(self, rhs: F) -> Self::Output {
        UndecicExtension([
            self.0[0].clone() * rhs.clone(),
            self.0[1].clone() * rhs.clone(),
            self.0[2].clone() * rhs.clone(),
            self.0[3].clone() * rhs.clone(),
            self.0[4].clone() * rhs.clone(),
            self.0[5].clone() * rhs.clone(),
            self.0[6].clone() * rhs.clone(),
            self.0[7].clone() * rhs.clone(),
            self.0[8].clone() * rhs.clone(),
            self.0[9].clone() * rhs.clone(),
            self.0[10].clone() * rhs.clone(),
        ])
    }
}

impl<F: AbstractField> MulAssign<F> for UndecicExtension<F> {
    fn mul_assign(&mut self, rhs: F) {
        for i in 0..11 {
            self.0[i] *= rhs.clone();
        }
    }
}

impl<F: Field> Div for UndecicExtension<F> {
    type Output = Self;

    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, rhs: Self) -> Self::Output {
        self * rhs.inverse()
    }
}

impl<F: AbstractField> Display for UndecicExtension<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

const Z_POW_P: [[u32; 11]; 11] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [
        2025417383, 893097478, 1055628524, 371097743, 783080652, 551873919, 975447372, 1911661058,
        1120315597, 725228131, 23163591,
    ],
    [
        1581543646, 158092737, 1489596180, 1551471068, 926804122, 63707281, 23346543, 1116413767,
        591320917, 2072388627, 1015712515,
    ],
    [
        1194804571, 1884532305, 1292303215, 1269684825, 485809967, 833633853, 1448191035,
        846994740, 264429532, 1662837346, 35441895,
    ],
    [
        994447934, 165371227, 580730238, 17145763, 240115926, 349032602, 385905187, 853195904,
        1460929421, 1361533526, 974417057,
    ],
    [
        2056095028, 123127816, 425767134, 1252524114, 1835872568, 220048765, 344782800, 1024718680,
        15294755, 1415857220, 655626439,
    ],
    [
        1850160005, 1744716748, 545496542, 1311482111, 12507445, 1362334873, 33338483, 1388623653,
        738392811, 1542688575, 1084459302,
    ],
    [
        1029086899, 1337633126, 1073803597, 1187824848, 705027526, 1457533425, 1039188683,
        548260143, 964943025, 33651000, 1179867128,
    ],
    [
        2120592496, 87575077, 380995787, 128216660, 1730135007, 1805601091, 1018987890, 2055795483,
        1026497087, 1542823442, 897121768,
    ],
    [
        1797271125, 912911343, 262587762, 1446298999, 181334878, 2087063105, 689086289, 1912172147,
        1547638578, 645142558, 669953569,
    ],
    [
        848785415, 694072094, 1139523815, 1933098011, 1598720436, 515058844, 496240222, 818022721,
        655305502, 1334631360, 26337853,
    ],
];

const Z_POW_P2: [[u32; 11]; 11] = [
    [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
    [
        1685847051, 904261052, 1066803015, 1261406095, 1249273408, 1447572554, 1611478278,
        1401311083, 1385924318, 1799228379, 353553836,
    ],
    [
        329189335, 2051178854, 1390642111, 494827536, 1204941833, 1786481666, 391804141,
        1067725549, 662907792, 1502462486, 1845214136,
    ],
    [
        2122821423, 1177996308, 620064637, 625695425, 1245042992, 1731524106, 402468304, 216598991,
        395779808, 341569302, 1280158562,
    ],
    [
        1105364316, 204461167, 2074643605, 675373114, 927721260, 1631485925, 1769465918,
        1176959481, 993716862, 1476268228, 694330681,
    ],
    [
        1496260499, 151699437, 243757824, 1153263552, 2053857903, 1068907386, 432890653, 869988362,
        577483972, 241947554, 1077088936,
    ],
    [
        1278564639, 761580034, 369821183, 424492669, 734110974, 588519974, 1550896965, 122095219,
        1794200405, 344761547, 272699452,
    ],
    [
        1921261071, 1685734502, 1314948045, 1480167281, 627207716, 1920096430, 1643341432,
        321966147, 1002663787, 957594283, 2006327898,
    ],
    [
        478574217, 454330862, 1912239514, 1959193564, 1568968198, 85116580, 1778668643, 198536120,
        776401386, 743948149, 1556664690,
    ],
    [
        1249955830, 176929967, 786154713, 1228465848, 460163803, 1558478083, 1246749527, 82514981,
        839795418, 407666120, 151151004,
    ],
    [
        1767467966, 186950929, 1778575461, 957554328, 1199254557, 1502510162, 36309042, 725288782,
        589424479, 659954915, 548667879,
    ],
];

impl<F: Field> UndecicExtension<F> {
    /// Returns the value of z^{index * p} in the [`UndecicExtension`] field.
    fn z_pow_p(index: u32) -> Self {
        // The constants are specifically for the KoalaBear field.
        debug_assert_eq!(F::order(), BigUint::from(2130706433u32));
        Self(Z_POW_P[index as usize].map(F::from_canonical_u32))
    }

    /// Returns the value of z^{index * p^2} in the [`UndecicExtension`] field.
    fn z_pow_p2(index: u32) -> Self {
        // The constants are specifically for the KoalaBear field.
        debug_assert_eq!(F::order(), BigUint::from(2130706433u32));
        Self(Z_POW_P2[index as usize].map(F::from_canonical_u32))
    }

    #[must_use]
    fn frobenius(&self) -> Self {
        let mut result = Self::zero();
        result += self.0[0];
        result += Self::z_pow_p(1) * self.0[1];
        result += Self::z_pow_p(2) * self.0[2];
        result += Self::z_pow_p(3) * self.0[3];
        result += Self::z_pow_p(4) * self.0[4];
        result += Self::z_pow_p(5) * self.0[5];
        result += Self::z_pow_p(6) * self.0[6];
        result += Self::z_pow_p(7) * self.0[7];
        result += Self::z_pow_p(8) * self.0[8];
        result += Self::z_pow_p(9) * self.0[9];
        result += Self::z_pow_p(10) * self.0[10];
        result
    }

    #[must_use]
    fn double_frobenius(&self) -> Self {
        let mut result = Self::zero();
        result += self.0[0];
        result += Self::z_pow_p2(1) * self.0[1];
        result += Self::z_pow_p2(2) * self.0[2];
        result += Self::z_pow_p2(3) * self.0[3];
        result += Self::z_pow_p2(4) * self.0[4];
        result += Self::z_pow_p2(5) * self.0[5];
        result += Self::z_pow_p2(6) * self.0[6];
        result += Self::z_pow_p2(7) * self.0[7];
        result += Self::z_pow_p2(8) * self.0[8];
        result += Self::z_pow_p2(9) * self.0[9];
        result += Self::z_pow_p2(10) * self.0[10];
        result
    }

    #[must_use]
    fn pow_r_1(&self) -> Self {
        let base = self.frobenius() * self.double_frobenius();
        let base_p2 = base.double_frobenius();
        let base_p4 = base_p2.double_frobenius();
        let base_p6 = base_p4.double_frobenius();
        let base_p8 = base_p6.double_frobenius();
        base * base_p2 * base_p4 * base_p6 * base_p8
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

    /// Computes the square root of the undecic field extension element.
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

        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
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

impl<F: PrimeField32> UndecicExtension<F> {
    /// Returns whether the extension field element viewed as an y-coordinate of a digest represents
    /// a receive interaction.
    pub fn is_receive(&self) -> bool {
        1 <= self.0[6].as_canonical_u32() && self.0[6].as_canonical_u32() <= 63 * (1 << 24)
    }

    /// Returns whether the extension field element viewed as an y-coordinate of a digest represents
    /// a send interaction.
    pub fn is_send(&self) -> bool {
        F::ORDER_U32 - 63 * (1 << 24) <= self.0[6].as_canonical_u32()
            && self.0[6].as_canonical_u32() <= (F::ORDER_U32 - 1)
    }

    /// Returns whether the extension field element viewed as an y-coordinate of a digest cannot
    /// represent anything.
    pub fn is_exception(&self) -> bool {
        self.0[6].as_canonical_u32() == 0
            || (63 * (1 << 24) < self.0[6].as_canonical_u32()
                && self.0[6].as_canonical_u32() < F::ORDER_U32 - 63 * (1 << 24))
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

/// A block of columns for undecic extension.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[repr(C)]
pub struct UndecicBlock<T>(pub [T; 11]);

impl<T> UndecicBlock<T> {
    /// Maps an `UndecicBlock<T>` to `UndecicBlock<U>` based on a map from `T` to `U`.
    pub fn map<F, U>(self, f: F) -> UndecicBlock<U>
    where
        F: FnMut(T) -> U,
    {
        UndecicBlock(self.0.map(f))
    }

    /// A function similar to `core:array::from_fn`.
    pub fn from_base_fn<G: FnMut(usize) -> T>(f: G) -> Self {
        Self(array::from_fn(f))
    }
}

impl<T: Clone> UndecicBlock<T> {
    /// Takes an `UndecicBlock` into an `UndecicExtension` of expressions.
    pub fn as_extension<AB: UndecicExtensionAirBuilder<Var = T>>(
        &self,
    ) -> UndecicExtension<AB::Expr> {
        let arr: [AB::Expr; 11] = self.0.clone().map(|x| AB::Expr::zero() + x);
        UndecicExtension(arr)
    }

    /// Takes a single expression into an `UndecicExtension` of expressions.
    pub fn as_extension_from_base<AB: SP1AirBuilder<Var = T>>(
        &self,
        base: AB::Expr,
    ) -> UndecicExtension<AB::Expr> {
        let mut arr: [AB::Expr; 11] = self.0.clone().map(|_| AB::Expr::zero());
        arr[0] = base;

        UndecicExtension(arr)
    }
}

impl<T> From<[T; 11]> for UndecicBlock<T> {
    fn from(arr: [T; 11]) -> Self {
        Self(arr)
    }
}

impl<T: AbstractField> From<T> for UndecicBlock<T> {
    fn from(value: T) -> Self {
        Self(UndecicExtension::from(value).0)
    }
}

impl<T: Copy> From<&[T]> for UndecicBlock<T> {
    fn from(slice: &[T]) -> Self {
        let arr: [T; 11] = slice.try_into().unwrap();
        Self(arr)
    }
}

impl<T, I> Index<I> for UndecicBlock<T>
where
    [T]: Index<I>,
{
    type Output = <[T] as Index<I>>::Output;

    #[inline]
    fn index(&self, index: I) -> &Self::Output {
        Index::index(&self.0, index)
    }
}

impl<T, I> IndexMut<I> for UndecicBlock<T>
where
    [T]: IndexMut<I>,
{
    #[inline]
    fn index_mut(&mut self, index: I) -> &mut Self::Output {
        IndexMut::index_mut(&mut self.0, index)
    }
}

impl<T> IntoIterator for UndecicBlock<T> {
    type Item = T;
    type IntoIter = std::array::IntoIter<T, 11>;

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
    fn test_mul() {
        let a: UndecicExtension<SP1Field> = UndecicExtension::from_canonical_u32(1);
        let b: UndecicExtension<SP1Field> = UndecicExtension::from_canonical_u32(2);
        let c = a * b;
        println!("{c}");
    }

    #[test]
    fn test_inv() {
        for i in 0..256 {
            let a: UndecicExtension<SP1Field> = UndecicExtension([
                SP1Field::from_canonical_u32(i + 3),
                SP1Field::from_canonical_u32(2 * i + 6),
                SP1Field::from_canonical_u32(5 * i + 17),
                SP1Field::from_canonical_u32(6 * i + 91),
                SP1Field::from_canonical_u32(8 * i + 37),
                SP1Field::from_canonical_u32(11 * i + 35),
                SP1Field::from_canonical_u32(14 * i + 33),
                SP1Field::from_canonical_u32(15 * i + 31),
                SP1Field::from_canonical_u32(18 * i + 29),
                SP1Field::from_canonical_u32(21 * i + 27),
                SP1Field::from_canonical_u32(22 * i + 25),
            ]);
            let b = a.inv();
            assert_eq!(a * b, UndecicExtension::<SP1Field>::one());
        }
    }

    #[test]
    fn test_legendre() {
        let a: UndecicExtension<SP1Field> = UndecicExtension::generator();
        let mut b = UndecicExtension::<SP1Field>::one();
        for i in 1..256 {
            b *= a;
            let (_, c) = b.is_square();
            assert_eq!(c, (i % 2 == 0));
        }
    }

    #[test]
    fn test_sqrt() {
        for i in 0..256 {
            let a: UndecicExtension<SP1Field> = UndecicExtension([
                SP1Field::from_canonical_u32(i + 3),
                SP1Field::from_canonical_u32(2 * i + 6),
                SP1Field::from_canonical_u32(5 * i + 17),
                SP1Field::from_canonical_u32(6 * i + 91),
                SP1Field::from_canonical_u32(8 * i + 37),
                SP1Field::from_canonical_u32(11 * i + 35),
                SP1Field::from_canonical_u32(14 * i + 33),
                SP1Field::from_canonical_u32(15 * i + 31),
                SP1Field::from_canonical_u32(18 * i + 29),
                SP1Field::from_canonical_u32(21 * i + 27),
                SP1Field::from_canonical_u32(22 * i + 25),
            ]);
            let b = a * a;
            let recovered_a = b.sqrt().unwrap();
            assert_eq!(recovered_a * recovered_a, b);
        }
        let mut b = UndecicExtension::<SP1Field>::one();
        for i in 1..256 {
            let a: UndecicExtension<SP1Field> = UndecicExtension::generator();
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
