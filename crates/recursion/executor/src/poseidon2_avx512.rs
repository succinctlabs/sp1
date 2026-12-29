//! Runtime-detected AVX-512 width-16 KoalaBear Poseidon2 permutation.
//!
//! One `[KoalaBear; 16]` state occupies 64 bytes — a single `__m512i` register — allowing all 16
//! lanes of the external S-box, external MDS matrix, and internal linear layer to execute in SIMD
//! without requiring `-C target-cpu=native`. Callers verify exact equivalence against the generic
//! `Poseidon2` instance once before enabling this fast path.

#[cfg(target_arch = "x86_64")]
use std::any::TypeId;

#[cfg(target_arch = "x86_64")]
use slop_algebra::AbstractField;
use slop_algebra::PrimeField32;
use slop_poseidon2::{Poseidon2, Poseidon2ExternalMatrixGeneral};
use slop_symmetric::Permutation;
#[cfg(target_arch = "x86_64")]
use sp1_hypercube::operations::poseidon2::air::{
    external_linear_layer_mut, internal_linear_layer_mut,
};
#[cfg(target_arch = "x86_64")]
use sp1_primitives::SP1Field;

use crate::{PERMUTATION_WIDTH, POSEIDON2_SBOX_DEGREE};

#[cfg(target_arch = "x86_64")]
const KB_P: u32 = 0x7f00_0001;
#[cfg(target_arch = "x86_64")]
const KB_ONE: u32 = 0x01ff_fffe;

#[cfg(target_arch = "x86_64")]
mod imp {
    use std::arch::x86_64::*;

    use super::KB_P;

    const KB_MU: u32 = 0x7eff_ffff; // -P^{-1} mod 2^32 = P - 2

    const fn to_monty(x: u32) -> u32 {
        (((x as u64) << 32) % (KB_P as u64)) as u32
    }

    const fn map_monty_20(a: [u32; 20]) -> [u32; 20] {
        let mut out = [0u32; 20];
        let mut i = 0;
        while i < 20 {
            out[i] = to_monty(a[i]);
            i += 1;
        }
        out
    }

    const fn map_monty_8x16(a: [[u32; 16]; 8]) -> [[u32; 16]; 8] {
        let mut out = [[0u32; 16]; 8];
        let mut r = 0;
        while r < 8 {
            let mut c = 0;
            while c < 16 {
                out[r][c] = to_monty(a[r][c]);
                c += 1;
            }
            r += 1;
        }
        out
    }

    const INTERNAL_RC: [u32; 20] = map_monty_20([
        1423960925, 2101391318, 1915532054, 275400051, 1168624859, 1141248885, 356546469,
        1165250474, 1320543726, 932505663, 1204226364, 1452576828, 1774936729, 926808140,
        1184948056, 1186493834, 843181003, 185193011, 452207447, 510054082,
    ]);

    const EXTERNAL_RC: [[u32; 16]; 8] = map_monty_8x16([
        [
            2128964168, 288780357, 316938561, 2126233899, 426817493, 1714118888, 1045008582,
            1738510837, 889721787, 8866516, 681576474, 419059826, 1596305521, 1583176088,
            1584387047, 1529751136,
        ],
        [
            1863858111, 1072044075, 517831365, 1464274176, 1138001621, 428001039, 245709561,
            1641420379, 1365482496, 770454828, 693167409, 757905735, 136670447, 436275702,
            525466355, 1559174242,
        ],
        [
            1030087950, 869864998, 322787870, 267688717, 948964561, 740478015, 679816114,
            113662466, 2066544572, 1744924186, 367094720, 1380455578, 1842483872, 416711434,
            1342291586, 1692058446,
        ],
        [
            1493348999, 1113949088, 210900530, 1071655077, 610242121, 1136339326, 2020858841,
            1019840479, 678147278, 1678413261, 1361743414, 61132629, 1209546658, 64412292,
            1936878279, 1980661727,
        ],
        [
            1139268644, 630873441, 669538875, 462500858, 876500520, 1214043330, 383937013,
            375087302, 636912601, 307200505, 390279673, 1999916485, 1518476730, 1606686591,
            1410677749, 1581191572,
        ],
        [
            1004269969, 143426723, 1747283099, 1016118214, 1749423722, 66331533, 1177761275,
            1581069649, 1851371119, 852520128, 1499632627, 1820847538, 150757557, 884787840,
            619710451, 1651711087,
        ],
        [
            505263814, 212076987, 1482432120, 1458130652, 382871348, 417404007, 2066495280,
            1996518884, 902934924, 582892981, 1337064375, 1199354861, 2102596038, 1533193853,
            1436311464, 2012303432,
        ],
        [
            839997195, 1225781098, 2011967775, 575084315, 1309329169, 786393545, 995788880,
            1702925345, 1444525226, 908073383, 1811535085, 1531002367, 1635653662, 1585100155,
            867006515, 879151050,
        ],
    ]);

    const SHIFTS_EV: [u64; 8] = [0, 1, 3, 5, 7, 9, 11, 13];
    const SHIFTS_OD: [u64; 8] = [0, 2, 4, 6, 8, 10, 12, 15];

    #[inline(always)]
    fn kb_add_scalar(a: u32, b: u32) -> u32 {
        let s = a + b;
        let d = s.wrapping_sub(KB_P);
        if s < KB_P {
            s
        } else {
            d
        }
    }

    #[inline(always)]
    fn monty_mul_scalar(a: u32, b: u32) -> u32 {
        let prod = (a as u64) * (b as u64);
        let q = (prod as u32).wrapping_mul(KB_MU);
        let t = (prod + (q as u64) * (KB_P as u64)) >> 32;
        let r = t as u32;
        if r >= KB_P {
            r - KB_P
        } else {
            r
        }
    }

    #[inline(always)]
    fn sbox3_scalar(x: u32) -> u32 {
        let x2 = monty_mul_scalar(x, x);
        monty_mul_scalar(x2, x)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn kb_add_vec(a: __m512i, b: __m512i, v_p: __m512i) -> __m512i {
        let s = _mm512_add_epi32(a, b);
        _mm512_min_epu32(s, _mm512_sub_epi32(s, v_p))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn monty_reduce_pair_canonical(
        t_ev: __m512i,
        t_od: __m512i,
        v_p: __m512i,
        v_mu: __m512i,
    ) -> __m512i {
        let q_ev = _mm512_mul_epu32(t_ev, v_mu);
        let q_od = _mm512_mul_epu32(t_od, v_mu);
        let r_ev = _mm512_add_epi64(t_ev, _mm512_mul_epu32(q_ev, v_p));
        let r_od = _mm512_add_epi64(t_od, _mm512_mul_epu32(q_od, v_p));
        let merged = _mm512_mask_mov_epi32(_mm512_srli_epi64(r_ev, 32), 0xAAAA, r_od);
        _mm512_min_epu32(merged, _mm512_sub_epi32(merged, v_p))
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn monty_reduce_pair_unreduced(
        t_ev: __m512i,
        t_od: __m512i,
        v_p: __m512i,
        v_mu: __m512i,
    ) -> __m512i {
        let q_ev = _mm512_mul_epu32(t_ev, v_mu);
        let q_od = _mm512_mul_epu32(t_od, v_mu);
        let r_ev = _mm512_add_epi64(t_ev, _mm512_mul_epu32(q_ev, v_p));
        let r_od = _mm512_add_epi64(t_od, _mm512_mul_epu32(q_od, v_p));
        _mm512_mask_mov_epi32(_mm512_srli_epi64(r_ev, 32), 0xAAAA, r_od)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn sbox3_vec(x: __m512i, v_p: __m512i, v_mu: __m512i) -> __m512i {
        let x_od = _mm512_srli_epi64(x, 32);
        let sq_ev = _mm512_mul_epu32(x, x);
        let sq_od = _mm512_mul_epu32(x_od, x_od);
        // x2 < 1.5 * P, so x2 * x < 1.5 * P^2 and monty_reduce(x2 * x) < 1.75 * P < 2 * P.
        let x2 = monty_reduce_pair_unreduced(sq_ev, sq_od, v_p, v_mu);
        let x2_od = _mm512_srli_epi64(x2, 32);
        let cu_ev = _mm512_mul_epu32(x2, x);
        let cu_od = _mm512_mul_epu32(x2_od, x_od);
        monty_reduce_pair_canonical(cu_ev, cu_od, v_p, v_mu)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn external_linear_vec(v: __m512i, v_p: __m512i) -> __m512i {
        // Apply circulant M4 = circ(2, 3, 1, 1) to all four 4-element lanes simultaneously.
        let r1 = _mm512_shuffle_epi32::<0x39>(v); // [x1, x2, x3, x0]
        let s01 = kb_add_vec(v, r1, v_p);
        let s23 = _mm512_shuffle_epi32::<0x4E>(s01); // [x2+x3, x3+x0, x0+x1, x1+x2]
        let sum4 = kb_add_vec(s01, s23, v_p);
        let m4 = kb_add_vec(kb_add_vec(sum4, s01, v_p), r1, v_p);

        // Add column sums across the four 128-bit lanes.
        let t = kb_add_vec(m4, _mm512_shuffle_i32x4::<0x4E>(m4, m4), v_p);
        let s = kb_add_vec(t, _mm512_shuffle_i32x4::<0xB1>(t, t), v_p);
        kb_add_vec(m4, s, v_p)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn internal_linear_vec(
        state: __m512i,
        v0: u32,
        v_p: __m512i,
        v_mu: __m512i,
        v_lo32_mask: __m512i,
        v_shifts_ev: __m512i,
        v_shifts_od: __m512i,
    ) -> __m512i {
        let no_lane0 = _mm512_maskz_mov_epi32(0xFFFE, state);
        let ev = _mm512_and_si512(no_lane0, v_lo32_mask);
        let od = _mm512_srli_epi64(no_lane0, 32);

        // Horizontal 64-bit sum of lanes 1..15 broadcast to all 8 u64 lanes.
        let p = _mm512_add_epi64(ev, od);
        let q = _mm512_add_epi64(p, _mm512_shuffle_i64x2::<0x4E>(p, p));
        let r = _mm512_add_epi64(q, _mm512_shuffle_i64x2::<0xB1>(q, q));
        let lo_sum_vec = _mm512_add_epi64(r, _mm512_shuffle_epi32::<0x4E>(r));

        let sum64_vec = _mm512_add_epi64(lo_sum_vec, _mm512_set1_epi64(v0 as i64));

        let ev_shifted = _mm512_sllv_epi64(ev, v_shifts_ev);
        let t_ev = _mm512_mask_add_epi64(
            _mm512_add_epi64(sum64_vec, ev_shifted),
            0x01,
            lo_sum_vec,
            _mm512_set1_epi64((KB_P - v0) as i64),
        );

        let od_shifted = _mm512_sllv_epi64(od, v_shifts_od);
        let t_od = _mm512_add_epi64(sum64_vec, od_shifted);

        monty_reduce_pair_canonical(t_ev, t_od, v_p, v_mu)
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn permute_raw(input: [u32; 16]) -> [u32; 16] {
        let v_p = _mm512_set1_epi32(KB_P as i32);
        let v_mu = _mm512_set1_epi32(KB_MU as i32);
        let v_lo32_mask = _mm512_set1_epi64(0xFFFF_FFFFi64);
        let v_shifts_ev = _mm512_loadu_si512(SHIFTS_EV.as_ptr().cast());
        let v_shifts_od = _mm512_loadu_si512(SHIFTS_OD.as_ptr().cast());

        let mut state = _mm512_loadu_si512(input.as_ptr().cast());

        // Initial external linear layer.
        state = external_linear_vec(state, v_p);

        // First 4 external rounds.
        for rc in &EXTERNAL_RC[0..4] {
            let v_rc = _mm512_loadu_si512(rc.as_ptr().cast());
            state = kb_add_vec(state, v_rc, v_p);
            state = sbox3_vec(state, v_p, v_mu);
            state = external_linear_vec(state, v_p);
        }

        // 20 internal rounds.
        for &rc in &INTERNAL_RC {
            let s0 = _mm_cvtsi128_si32(_mm512_castsi512_si128(state)) as u32;
            let v0 = sbox3_scalar(kb_add_scalar(s0, rc));
            state =
                internal_linear_vec(state, v0, v_p, v_mu, v_lo32_mask, v_shifts_ev, v_shifts_od);
        }

        // Final 4 external rounds.
        for rc in &EXTERNAL_RC[4..8] {
            let v_rc = _mm512_loadu_si512(rc.as_ptr().cast());
            state = kb_add_vec(state, v_rc, v_p);
            state = sbox3_vec(state, v_p, v_mu);
            state = external_linear_vec(state, v_p);
        }

        let mut out = [0u32; 16];
        _mm512_storeu_si512(out.as_mut_ptr().cast(), state);
        out
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn external_linear_raw(input: [u32; 16]) -> [u32; 16] {
        let v_p = _mm512_set1_epi32(KB_P as i32);
        let state = _mm512_loadu_si512(input.as_ptr().cast());
        let out_v = external_linear_vec(state, v_p);
        let mut out = [0u32; 16];
        _mm512_storeu_si512(out.as_mut_ptr().cast(), out_v);
        out
    }

    #[target_feature(enable = "avx512f")]
    pub unsafe fn internal_linear_raw(input: [u32; 16]) -> [u32; 16] {
        let v_p = _mm512_set1_epi32(KB_P as i32);
        let v_mu = _mm512_set1_epi32(KB_MU as i32);
        let v_lo32_mask = _mm512_set1_epi64(0xFFFF_FFFFi64);
        let v_shifts_ev = _mm512_loadu_si512(SHIFTS_EV.as_ptr().cast());
        let v_shifts_od = _mm512_loadu_si512(SHIFTS_OD.as_ptr().cast());
        let state = _mm512_loadu_si512(input.as_ptr().cast());
        let v0 = input[0];
        let out_v =
            internal_linear_vec(state, v0, v_p, v_mu, v_lo32_mask, v_shifts_ev, v_shifts_od);
        let mut out = [0u32; 16];
        _mm512_storeu_si512(out.as_mut_ptr().cast(), out_v);
        out
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn kb_to_raw_u32(x: SP1Field) -> u32 {
    std::mem::transmute::<SP1Field, u32>(x)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn arr_to_raw<F: Copy + 'static>(a: [F; PERMUTATION_WIDTH]) -> [u32; PERMUTATION_WIDTH] {
    debug_assert_eq!(TypeId::of::<F>(), TypeId::of::<SP1Field>());
    let kb: [SP1Field; PERMUTATION_WIDTH] = std::mem::transmute_copy(&a);
    std::mem::transmute::<[SP1Field; PERMUTATION_WIDTH], [u32; PERMUTATION_WIDTH]>(kb)
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn raw_to_arr<F: Copy + 'static>(a: [u32; PERMUTATION_WIDTH]) -> [F; PERMUTATION_WIDTH] {
    debug_assert_eq!(TypeId::of::<F>(), TypeId::of::<SP1Field>());
    let kb: [SP1Field; PERMUTATION_WIDTH] =
        std::mem::transmute::<[u32; PERMUTATION_WIDTH], [SP1Field; PERMUTATION_WIDTH]>(a);
    std::mem::transmute_copy(&kb)
}

/// Checks CPU AVX-512 support, `F == SP1Field` (`KoalaBear`), KoalaBear Montgomery layout, and
/// exact output match against `perm`.
pub(crate) fn detect_and_verify<F, Diffusion>(
    perm: &Poseidon2<
        F,
        Poseidon2ExternalMatrixGeneral,
        Diffusion,
        PERMUTATION_WIDTH,
        POSEIDON2_SBOX_DEGREE,
    >,
) -> bool
where
    F: PrimeField32,
    Poseidon2<
        F,
        Poseidon2ExternalMatrixGeneral,
        Diffusion,
        PERMUTATION_WIDTH,
        POSEIDON2_SBOX_DEGREE,
    >: Permutation<[F; PERMUTATION_WIDTH]>,
{
    #[cfg(target_arch = "x86_64")]
    {
        if TypeId::of::<F>() != TypeId::of::<SP1Field>() {
            return false;
        }
        if !std::is_x86_feature_detected!("avx512f") || SP1Field::ORDER_U32 != KB_P {
            return false;
        }
        // SAFETY: `TypeId` check above guarantees `F` is `SP1Field` (`KoalaBear`), which is a
        // `#[repr(transparent)]` wrapper around a canonical Montgomery `u32` (`< KB_P`).
        // The checks below verify `SP1Field`'s Montgomery representation and that `perm`'s
        // constants/diffusion match the hardcoded AVX-512 implementation.
        unsafe {
            if kb_to_raw_u32(SP1Field::zero()) != 0 || kb_to_raw_u32(SP1Field::one()) != KB_ONE {
                return false;
            }
            let sample: [F; PERMUTATION_WIDTH] = std::array::from_fn(|i| {
                F::from_canonical_u32(((i as u32).wrapping_mul(0x0102_0305).wrapping_add(7)) % KB_P)
            });
            let expected_perm = perm.permute(sample);
            let actual_perm: [F; PERMUTATION_WIDTH] =
                raw_to_arr(imp::permute_raw(arr_to_raw(sample)));
            if expected_perm != actual_perm {
                return false;
            }

            let mut expected_ext = sample;
            external_linear_layer_mut(&mut expected_ext);
            let actual_ext: [F; PERMUTATION_WIDTH] =
                raw_to_arr(imp::external_linear_raw(arr_to_raw(sample)));
            if expected_ext != actual_ext {
                return false;
            }

            let mut expected_int = sample;
            internal_linear_layer_mut(&mut expected_int);
            let actual_int: [F; PERMUTATION_WIDTH] =
                raw_to_arr(imp::internal_linear_raw(arr_to_raw(sample)));
            expected_int == actual_int
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = perm;
        false
    }
}

/// # Safety
/// Caller must have verified [`detect_and_verify`] returned `true` for type `F` (guaranteeing
/// `F == SP1Field` and CPU AVX-512F support).
#[inline]
pub(crate) unsafe fn permute_generic<F: Copy + 'static>(
    input: [F; PERMUTATION_WIDTH],
) -> [F; PERMUTATION_WIDTH] {
    #[cfg(target_arch = "x86_64")]
    {
        raw_to_arr(imp::permute_raw(arr_to_raw(input)))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = input;
        unreachable!("AVX-512 Poseidon2 is only enabled on x86_64")
    }
}

/// # Safety
/// Caller must have verified [`detect_and_verify`] returned `true` for type `F` (guaranteeing
/// `F == SP1Field` and CPU AVX-512F support).
#[inline]
pub(crate) unsafe fn external_linear_generic<F: Copy + 'static>(
    state: &mut [F; PERMUTATION_WIDTH],
) {
    #[cfg(target_arch = "x86_64")]
    {
        *state = raw_to_arr(imp::external_linear_raw(arr_to_raw(*state)));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = state;
        unreachable!("AVX-512 Poseidon2 is only enabled on x86_64")
    }
}

/// # Safety
/// Caller must have verified [`detect_and_verify`] returned `true` for type `F` (guaranteeing
/// `F == SP1Field` and CPU AVX-512F support).
#[inline]
pub(crate) unsafe fn internal_linear_generic<F: Copy + 'static>(
    state: &mut [F; PERMUTATION_WIDTH],
) {
    #[cfg(target_arch = "x86_64")]
    {
        *state = raw_to_arr(imp::internal_linear_raw(arr_to_raw(*state)));
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = state;
        unreachable!("AVX-512 Poseidon2 is only enabled on x86_64")
    }
}

#[cfg(test)]
mod tests {
    use sp1_primitives::poseidon2_init;

    use super::*;

    #[test]
    fn test_detect_and_verify_sp1_field() {
        let perm = poseidon2_init();
        let enabled = detect_and_verify(&perm);

        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(enabled, std::is_x86_feature_detected!("avx512f"));
            if enabled {
                for seed in 0u32..16 {
                    let input: [SP1Field; PERMUTATION_WIDTH] = std::array::from_fn(|i| {
                        SP1Field::from_canonical_u32(
                            seed.wrapping_mul(0x9E37_79B9)
                                .wrapping_add((i as u32).wrapping_mul(0x0102_0305))
                                % KB_P,
                        )
                    });
                    unsafe {
                        assert_eq!(permute_generic(input), perm.permute(input));

                        let mut expected_ext = input;
                        external_linear_layer_mut(&mut expected_ext);
                        let mut actual_ext = input;
                        external_linear_generic(&mut actual_ext);
                        assert_eq!(actual_ext, expected_ext);

                        let mut expected_int = input;
                        internal_linear_layer_mut(&mut expected_int);
                        let mut actual_int = input;
                        internal_linear_generic(&mut actual_int);
                        assert_eq!(actual_int, expected_int);
                    }
                }
            }
        }

        #[cfg(not(target_arch = "x86_64"))]
        assert!(!enabled);
    }
}
