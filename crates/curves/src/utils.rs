use num::BigUint;

pub fn biguint_to_bits_le(integer: &BigUint, num_bits: usize) -> Vec<bool> {
    let byte_vec = integer.to_bytes_le();
    let mut bits = Vec::new();
    for byte in byte_vec {
        for i in 0..8 {
            bits.push(byte & (1 << i) != 0);
        }
    }
    debug_assert!(bits.len() <= num_bits, "Number too large to fit in {num_bits} digits");
    bits.resize(num_bits, false);
    bits
}

#[inline]
pub fn biguint_to_le_bytes_into(integer: &BigUint, dst: &mut [u8]) {
    dst.fill(0);
    for (i, digit) in integer.iter_u32_digits().enumerate() {
        let base = i * 4;
        if base >= dst.len() {
            break;
        }
        let bytes = digit.to_le_bytes();
        let copy_len = (dst.len() - base).min(4);
        dst[base..base + copy_len].copy_from_slice(&bytes[..copy_len]);
    }
}

#[inline]
pub fn biguint_to_limbs<const N: usize>(integer: &BigUint) -> [u8; N] {
    let mut limbs = [0u8; N];
    biguint_to_le_bytes_into(integer, &mut limbs);
    limbs
}

#[inline]
pub fn biguint_from_limbs(limbs: &[u8]) -> BigUint {
    BigUint::from_bytes_le(limbs)
}

#[inline(always)]
fn limb_is_one<const N: usize>(x: &[u64; N]) -> bool {
    if x[0] != 1 {
        return false;
    }
    let mut i = 1;
    while i < N {
        if x[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(always)]
fn limb_is_zero<const N: usize>(x: &[u64; N]) -> bool {
    let mut i = 0;
    while i < N {
        if x[i] != 0 {
            return false;
        }
        i += 1;
    }
    true
}

#[inline(always)]
fn limb_ge<const N: usize>(a: &[u64; N], b: &[u64; N]) -> bool {
    let mut i = N;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

#[inline(always)]
fn limb_shr1<const N: usize>(x: &mut [u64; N]) {
    let mut i = 0;
    while i + 1 < N {
        x[i] = (x[i] >> 1) | (x[i + 1] << 63);
        i += 1;
    }
    x[N - 1] >>= 1;
}

#[inline(always)]
fn limb_add_mod_shr1<const N: usize>(x: &mut [u64; N], m: &[u64; N]) {
    let mut carry = 0u64;
    let mut tmp = [0u64; N];
    let mut i = 0;
    while i < N {
        let (s1, c1) = x[i].overflowing_add(m[i]);
        let (s2, c2) = s1.overflowing_add(carry);
        tmp[i] = s2;
        carry = (c1 as u64) + (c2 as u64);
        i += 1;
    }
    let mut j = 0;
    while j + 1 < N {
        x[j] = (tmp[j] >> 1) | (tmp[j + 1] << 63);
        j += 1;
    }
    x[N - 1] = (tmp[N - 1] >> 1) | (carry << 63);
}

#[inline(always)]
fn limb_sub_inplace<const N: usize>(a: &mut [u64; N], b: &[u64; N]) {
    let mut borrow = 0u64;
    let mut i = 0;
    while i < N {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        a[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
        i += 1;
    }
}

#[inline(always)]
fn limb_sub_mod<const N: usize>(x: &mut [u64; N], y: &[u64; N], m: &[u64; N]) {
    let mut borrow = 0u64;
    let mut i = 0;
    while i < N {
        let (d1, b1) = x[i].overflowing_sub(y[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        x[i] = d2;
        borrow = (b1 as u64) + (b2 as u64);
        i += 1;
    }
    if borrow != 0 {
        let mut carry = 0u64;
        let mut j = 0;
        while j < N {
            let (s1, c1) = x[j].overflowing_add(m[j]);
            let (s2, c2) = s1.overflowing_add(carry);
            x[j] = s2;
            carry = (c1 as u64) + (c2 as u64);
            j += 1;
        }
    }
}

fn mod_inv_odd_fixed<const N: usize>(a: &BigUint, modulus: &BigUint) -> Option<BigUint> {
    let mut u = [0u64; N];
    for (i, d) in a.iter_u64_digits().enumerate() {
        u[i] = d;
    }
    if limb_is_zero(&u) {
        return Some(BigUint::ZERO);
    }

    let mut m = [0u64; N];
    for (i, d) in modulus.iter_u64_digits().enumerate() {
        m[i] = d;
    }
    let mut v = m;
    let mut x1 = [0u64; N];
    x1[0] = 1;
    let mut x2 = [0u64; N];

    while !limb_is_one(&u) && !limb_is_one(&v) {
        while (u[0] & 1) == 0 {
            limb_shr1(&mut u);
            if (x1[0] & 1) == 0 {
                limb_shr1(&mut x1);
            } else {
                limb_add_mod_shr1(&mut x1, &m);
            }
        }
        while (v[0] & 1) == 0 {
            limb_shr1(&mut v);
            if (x2[0] & 1) == 0 {
                limb_shr1(&mut x2);
            } else {
                limb_add_mod_shr1(&mut x2, &m);
            }
        }
        if limb_ge(&u, &v) {
            limb_sub_inplace(&mut u, &v);
            if limb_is_zero(&u) {
                return None;
            }
            limb_sub_mod(&mut x1, &x2, &m);
        } else {
            limb_sub_inplace(&mut v, &u);
            if limb_is_zero(&v) {
                return None;
            }
            limb_sub_mod(&mut x2, &x1, &m);
        }
    }

    let res = if limb_is_one(&u) { x1 } else { x2 };
    let mut digits = [0u32; 12];
    for (i, &w) in res.iter().enumerate() {
        digits[2 * i] = w as u32;
        digits[2 * i + 1] = (w >> 32) as u32;
    }
    Some(BigUint::from_slice(&digits[..2 * N]))
}

/// Fast modular inverse `a^{-1} mod modulus` for prime `modulus`.
///
/// Uses stack-allocated binary extended GCD for odd moduli up to 384 bits (covering BN254,
/// Secp256k1, Secp256r1, Ed25519, and BLS12-381), falling back to Fermat's little theorem
/// `a.modpow(modulus - 2, modulus)` otherwise.
#[inline]
pub fn fast_mod_inv(a: &BigUint, modulus: &BigUint) -> BigUint {
    let bits = modulus.bits();
    let is_odd = modulus.iter_u64_digits().next().is_some_and(|w| (w & 1) == 1);
    if is_odd && (2..=384).contains(&bits) {
        let reduced;
        let a_ref = if a >= modulus {
            reduced = a % modulus;
            &reduced
        } else {
            a
        };
        let inv = if bits <= 256 {
            mod_inv_odd_fixed::<4>(a_ref, modulus)
        } else {
            mod_inv_odd_fixed::<6>(a_ref, modulus)
        };
        if let Some(res) = inv {
            return res;
        }
    }
    a.modpow(&(modulus - 2u32), modulus)
}

cfg_if::cfg_if! {
    if #[cfg(feature = "bigint-rug")] {
        pub fn biguint_to_rug(integer: &BigUint) -> rug::Integer {
            let mut int = rug::Integer::new();
            unsafe {
                int.assign_bytes_radix_unchecked(integer.to_bytes_be().as_slice(), 256, false);
            }
            int
        }

        pub fn rug_to_biguint(integer: &rug::Integer) -> BigUint {
            let be_bytes = integer.to_digits::<u8>(rug::integer::Order::MsfBe);
            BigUint::from_bytes_be(&be_bytes)
        }
    }
}
