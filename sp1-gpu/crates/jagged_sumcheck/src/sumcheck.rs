use std::any::Any;

use sp1_gpu_challenger::KoalaBearDuplexChallenger;
use sp1_gpu_cudart::{
    args, cuda_sm_count,
    sys::kernels::{
        jagged_fold_eq_z_row_2, jagged_four_round_fix_and_sum,
        jagged_four_round_fix_and_two_round_sum, jagged_four_round_sum_as_poly_factored,
        jagged_short_blocks_after_two, jagged_step_two_round_duplex,
        jagged_sumcheck_fused_tail_duplex, jagged_sumcheck_fused_tail_duplex_from_state,
        jagged_two_round_fix_and_sum, jagged_two_round_sum_after_two,
        jagged_two_round_sum_after_two_factored, jagged_two_round_sum_as_poly,
        jagged_two_round_sum_as_poly_factored,
        mle_fix_last_variable_koala_bear_ext_ext_zero_padding,
        padded_hadamard_fix1_and_two_round_sum_dev_alpha,
        padded_hadamard_fix2_and_two_round_sum_dev_alpha, padded_hadamard_fix_and_sum,
        padded_hadamard_fix_one_dev_alpha,
    },
    DeviceBuffer, DeviceMle, DeviceTensor, TaskScope,
};

#[inline]
fn sm_wave_grid_cap(blocks_per_sm: usize) -> usize {
    cuda_sm_count().unwrap_or(128).saturating_mul(blocks_per_sm).max(1)
}

use itertools::Itertools;
use slop_algebra::{
    interpolate_univariate_polynomial, AbstractExtensionField, AbstractField, Field, PrimeField32,
    UnivariatePolynomial,
};
use slop_alloc::{Backend, Buffer, HasBackend};
use slop_challenger::FieldChallenger;
use slop_multilinear::Mle;
use slop_sumcheck::PartialSumcheckProof;
use slop_tensor::Tensor;

use sp1_gpu_utils::{DenseData, Ext, Felt, JaggedTraceMle};

use super::hadamard::fix_last_variable;

pub struct JaggedFirstRoundPoly<'a, A: Backend = TaskScope> {
    // pub base: Arc<Tensor<Felt, A>>,
    pub base: &'a JaggedTraceMle<Felt, A>,
    pub eq_z_col: Mle<Ext, A>,
    pub eq_z_row: Mle<Ext, A>,
    pub height: usize,
    pub total_number_of_variables: u32,
    pub z_row: Option<Vec<Ext>>,
}

impl<'a, A: Backend> JaggedFirstRoundPoly<'a, A> {
    #[inline]
    pub fn new(
        base: &'a JaggedTraceMle<Felt, A>,
        eq_z_col: Mle<Ext, A>,
        eq_z_row: Mle<Ext, A>,
        height: usize,
    ) -> Self {
        let total_number_of_variables = (base.dense().dense.len()).next_power_of_two().ilog2();
        Self { base, eq_z_col, eq_z_row, height, total_number_of_variables, z_row: None }
    }

    /// Attach the row evaluation point `z_row` so the first four sumcheck rounds can factor
    /// `eq_z_row` into tiny L2/SMEM tables instead of reading `eq_z_row` and `col_index` from DRAM.
    #[inline]
    pub fn with_z_row(mut self, z_row: Vec<Ext>) -> Self {
        self.z_row = Some(z_row);
        self
    }

    /// # Safety
    ///
    /// See [std::mem::MaybeUninit::assume_init].
    #[inline]
    pub unsafe fn assume_init(&mut self) {
        self.eq_z_col.assume_init();
        self.eq_z_row.assume_init();
    }
}

#[repr(C)]
pub struct JaggedFirstRoundPolyRaw {
    col_index: *const u32,
    start_indices: *const u32,
    base: *const Felt,
    eq_z_col: *const Ext,
    eq_z_row: *const Ext,
    height: usize,
}

#[repr(C)]
pub struct JaggedFirstRoundPolyMutRaw {
    base: *mut Felt,
    eq_z_col: *mut Ext,
    eq_z_row: *mut Ext,
    height: usize,
}

impl<'a, A: Backend> DenseData<A> for JaggedFirstRoundPoly<'a, A> {
    type DenseDataRaw = JaggedFirstRoundPolyRaw;
    fn as_ptr(&self) -> Self::DenseDataRaw {
        JaggedFirstRoundPolyRaw {
            col_index: self.base.col_index.as_ptr(),
            start_indices: self.base.start_indices.as_ptr(),
            base: self.base.dense().dense.as_ptr(),
            eq_z_col: self.eq_z_col.guts().as_ptr(),
            eq_z_row: self.eq_z_row.guts().as_ptr(),
            height: self.height,
        }
    }
}

/// TODO: document
pub fn generate_jagged_sumcheck_poly(
    traces: &'_ JaggedTraceMle<Felt, TaskScope>,
    eq_z_col: DeviceMle<Ext>,
    eq_z_row: DeviceMle<Ext>,
) -> JaggedFirstRoundPoly<'_> {
    let half_len = traces.dense().dense.len() >> 1;
    JaggedFirstRoundPoly::new(traces, eq_z_col.into(), eq_z_row.into(), half_len)
}

/// Computes big-endian partial Lagrange evaluations `eq(z, .)` on the host for small slices.
fn partial_lagrange_host(z: &[Ext]) -> Vec<Ext> {
    let mut evals = Vec::with_capacity(1 << z.len());
    evals.push(Ext::one());
    for &coord in z {
        let mut next = Vec::with_capacity(evals.len() * 2);
        for val in evals {
            let prod = val * coord;
            next.push(val - prod);
            next.push(prod);
        }
        evals = next;
    }
    evals
}

/// Packs a high-bits partial Lagrange table `eq(z, .)` in two-level factored form
/// `[lo[64], hi[...]]` so `eq(z, idx) = tbl[idx & 63] * tbl[64 + (idx >> 6)]`.
/// Keeps the entire `FactoredEqRow` upload <= ~8 KiB even for `d = 22` (4M rows),
/// avoiding the global large-H2D staging pool mutex and stream synchronizations.
fn push_factored_hi(packed: &mut Vec<Ext>, z_hi: &[Ext]) {
    let n = z_hi.len();
    if n <= 6 {
        let lo = partial_lagrange_host(z_hi);
        packed.extend_from_slice(&lo);
        packed.resize(packed.len() + (64 - lo.len()), Ext::zero());
        packed.push(Ext::one());
    } else {
        let lo = partial_lagrange_host(&z_hi[n - 6..n]);
        let hi = partial_lagrange_host(&z_hi[0..n - 6]);
        packed.extend_from_slice(&lo);
        packed.extend_from_slice(&hi);
    }
}

/// Factored `eq(z_row, .)` tables packed into a single device buffer for Passes 1–3.
///
/// For `z_row` of length `d >= 10` (big-endian: `z[0]` = MSB, `z[d-1]` = LSB):
/// - Pass 1 (`row = 4*r4 + k`): `eq_hi_p1(r4 >> 7) * eq_mid128[r4 & 127] * eq2[k]`
/// - Pass 2 (`row = 16*r16 + 4*k + m`): `eq_hi_p2(r16 >> 6) * eq_mid64[r16 & 63] * eq_next2[k] * eq2[m]`
/// - Pass 3 (`row = 16*r16 + m`): `eq_hi_p2(r16 >> 6) * eq_mid64[r16 & 63] * (eq_next2 * eq2)[m]`
/// where `eq_hi_*(h) = tbl[h & 63] * tbl[64 + (h >> 6)]`.
struct FactoredEqRow {
    buf: Buffer<Ext, TaskScope>,
    eq2_host: [Ext; 4],
    eq_next2_host: [Ext; 4],
    off_eq2: usize,
    off_mid128: usize,
    off_hi_p1: usize,
    off_next2: usize,
    off_mid64: usize,
    off_hi_p2: usize,
}

impl FactoredEqRow {
    fn build(z_row: &[Ext], eq_row_len: usize, backend: &TaskScope) -> Option<Self> {
        let d = z_row.len();
        if d < 10 || (1usize << d) != eq_row_len {
            return None;
        }
        let eq2 = partial_lagrange_host(&z_row[d - 2..d]);
        let eq_mid128 = partial_lagrange_host(&z_row[d - 9..d - 2]);
        let eq_next2 = partial_lagrange_host(&z_row[d - 4..d - 2]);
        let eq_mid64 = partial_lagrange_host(&z_row[d - 10..d - 4]);

        let hi_p1_len = 64 + (1usize << (d - 9).saturating_sub(6));
        let hi_p2_len = 64 + (1usize << (d - 10).saturating_sub(6));
        let total =
            eq2.len() + eq_mid128.len() + hi_p1_len + eq_next2.len() + eq_mid64.len() + hi_p2_len;
        let mut packed = Vec::with_capacity(total);
        let off_eq2 = packed.len();
        packed.extend_from_slice(&eq2);
        let off_mid128 = packed.len();
        packed.extend_from_slice(&eq_mid128);
        let off_hi_p1 = packed.len();
        push_factored_hi(&mut packed, &z_row[0..d - 9]);
        let off_next2 = packed.len();
        packed.extend_from_slice(&eq_next2);
        let off_mid64 = packed.len();
        packed.extend_from_slice(&eq_mid64);
        let off_hi_p2 = packed.len();
        push_factored_hi(&mut packed, &z_row[0..d - 10]);

        let buf = DeviceBuffer::from_host_slice(&packed, backend).ok()?.into_inner();
        Some(Self {
            buf,
            eq2_host: [eq2[0], eq2[1], eq2[2], eq2[3]],
            eq_next2_host: [eq_next2[0], eq_next2[1], eq_next2[2], eq_next2[3]],
            off_eq2,
            off_mid128,
            off_hi_p1,
            off_next2,
            off_mid64,
            off_hi_p2,
        })
    }

    #[inline]
    fn eq2_ptr(&self) -> *const Ext {
        unsafe { self.buf.as_ptr().add(self.off_eq2) }
    }

    #[inline]
    fn mid128_ptr(&self) -> *const Ext {
        unsafe { self.buf.as_ptr().add(self.off_mid128) }
    }

    #[inline]
    fn hi_p1_ptr(&self) -> *const Ext {
        unsafe { self.buf.as_ptr().add(self.off_hi_p1) }
    }

    #[inline]
    fn next2_ptr(&self) -> *const Ext {
        unsafe { self.buf.as_ptr().add(self.off_next2) }
    }

    #[inline]
    fn mid64_ptr(&self) -> *const Ext {
        unsafe { self.buf.as_ptr().add(self.off_mid64) }
    }

    #[inline]
    fn hi_p2_ptr(&self) -> *const Ext {
        unsafe { self.buf.as_ptr().add(self.off_hi_p2) }
    }

    #[inline]
    fn scale12(&self, alpha_1: Ext, alpha_2: Ext) -> Ext {
        let one_a1 = Ext::one() - alpha_1;
        let one_a2 = Ext::one() - alpha_2;
        (one_a2 * one_a1) * self.eq2_host[0]
            + (one_a2 * alpha_1) * self.eq2_host[1]
            + (alpha_2 * one_a1) * self.eq2_host[2]
            + (alpha_2 * alpha_1) * self.eq2_host[3]
    }

    #[inline]
    fn scale1234(&self, scale12: Ext, alpha_3: Ext, alpha_4: Ext) -> Ext {
        let one_a3 = Ext::one() - alpha_3;
        let one_a4 = Ext::one() - alpha_4;
        let s34 = (one_a4 * one_a3) * self.eq_next2_host[0]
            + (one_a4 * alpha_3) * self.eq_next2_host[1]
            + (alpha_4 * one_a3) * self.eq_next2_host[2]
            + (alpha_4 * alpha_3) * self.eq_next2_host[3];
        scale12 * s34
    }
}

/// One-pass evaluation of the two-round polynomial `h(X, Y) = Σ_i p(i, X, Y)·q(i, X, Y)`
/// on the grid `{0, 1, ½}²`, where `Y` is the round-1 variable and `X` the round-2
/// variable. Returns the 8 accumulated grid values in the kernel's order — `h(1, 1)` is
/// omitted, since the caller deduces it from the round claim. Midpoint entries carry the
/// unscaled pair sums (`4·h`, and `16·h` for the center); the caller descales.
fn two_round_sum_as_poly<'a>(
    poly: &JaggedFirstRoundPoly<'a>,
    factored: Option<&FactoredEqRow>,
) -> [Ext; 8] {
    let backend = poly.base.backend();
    let height = poly.height;
    // The kernel consumes two dense pairs per iteration with no bounds checks.
    assert_eq!(height % 2, 0, "the jagged poly height must be a multiple of 2");

    const BLOCK_SIZE: usize = 256;
    let half_height = height >> 1;
    let grid_size_x = half_height.div_ceil(BLOCK_SIZE * 2).clamp(1, sm_wave_grid_cap(4));
    let mut evaluations =
        Tensor::<Ext, TaskScope>::with_sizes_in([8, grid_size_x], backend.clone());

    let num_cols: u32 = poly.base.start_indices.len().saturating_sub(1) as u32;
    unsafe {
        evaluations.assume_init();
        if let Some(f) = factored.filter(|_| num_cols > 0) {
            let eq_mid128 = f.mid128_ptr();
            let eq_hi = f.hi_p1_ptr();
            let eq2_4 = f.eq2_ptr();
            let args =
                args!(evaluations.as_mut_ptr(), poly.as_ptr(), num_cols, eq_mid128, eq_hi, eq2_4);
            backend
                .launch_kernel(
                    jagged_two_round_sum_as_poly_factored(),
                    grid_size_x,
                    BLOCK_SIZE,
                    &args,
                    0,
                )
                .unwrap();
        } else {
            let args = args!(evaluations.as_mut_ptr(), poly.as_ptr());
            backend
                .launch_kernel(jagged_two_round_sum_as_poly(), grid_size_x, BLOCK_SIZE, &args, 0)
                .unwrap();
        }
    }

    // Copy the <= 512 per-block partial sums per grid point directly to host and reduce on CPU,
    // avoiding a second reduction kernel launch.
    let host_evals = unsafe { evaluations.storage.copy_into_host_vec() };
    let mut result = [Ext::zero(); 8];
    for (k, out) in result.iter_mut().enumerate() {
        let row = &host_evals[k * grid_size_x..(k + 1) * grid_size_x];
        *out = row.iter().copied().sum();
    }
    result
}

const GRID_MASKS: [u8; 8] = [1, 2, 3, 4, 12, 5, 10, 15];

#[inline]
fn grid_from_quad_sums(s: &[Ext; 4], eq2: &[Ext; 4]) -> [Ext; 8] {
    let mut grid = [Ext::zero(); 8];
    for (k, &mask) in GRID_MASKS.iter().enumerate() {
        let mut cs = Ext::zero();
        let mut es = Ext::zero();
        if (mask & 1) != 0 {
            cs += s[0];
            es += eq2[0];
        }
        if (mask & 2) != 0 {
            cs += s[1];
            es += eq2[1];
        }
        if (mask & 4) != 0 {
            cs += s[2];
            es += eq2[2];
        }
        if (mask & 8) != 0 {
            cs += s[3];
            es += eq2[3];
        }
        grid[k] = cs * es;
    }
    grid
}

struct FourRoundSinglePassState {
    m16: [Ext; 16],
    short_p1: [Ext; 8],
    short_blocks: Buffer<u32, TaskScope>,
    short_count: usize,
    short_cap: usize,
}

fn four_round_sum_as_poly_factored<'a>(
    poly: &JaggedFirstRoundPoly<'a>,
    factored: &FactoredEqRow,
) -> FourRoundSinglePassState {
    let backend = poly.base.backend();
    let height = poly.height;
    assert_eq!(height % 16, 0, "the jagged poly height must be a multiple of 16");

    const BLOCK_SIZE: usize = 256;
    let num_blocks_16 = height >> 3;
    let grid_size_x = num_blocks_16.div_ceil(BLOCK_SIZE).clamp(1, sm_wave_grid_cap(4));
    let mut evaluations =
        Tensor::<Ext, TaskScope>::with_sizes_in([25, grid_size_x], backend.clone());

    let short_cap = num_blocks_16.div_ceil(8).clamp(1, 65_536);
    let mut short_blocks = Buffer::<u32, TaskScope>::with_capacity_in(short_cap, backend.clone());
    let mut short_count_dev = DeviceBuffer::from_host_slice(&[0u32], backend).unwrap().into_inner();
    let num_cols: u32 = poly.base.start_indices.len().saturating_sub(1) as u32;

    unsafe {
        evaluations.assume_init();
        short_blocks.assume_init();
        let eq_mid64 = factored.mid64_ptr();
        let eq_hi = factored.hi_p2_ptr();
        let short_cap_u32 = short_cap as u32;
        let args = args!(
            evaluations.as_mut_ptr(),
            poly.as_ptr(),
            num_cols,
            eq_mid64,
            eq_hi,
            short_blocks.as_mut_ptr(),
            short_count_dev.as_mut_ptr(),
            short_cap_u32
        );
        backend
            .launch_kernel(
                jagged_four_round_sum_as_poly_factored(),
                grid_size_x,
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    }

    let host_evals = unsafe { evaluations.storage.copy_into_host_vec() };
    let mut m16 = [Ext::zero(); 16];
    for (m, out) in m16.iter_mut().enumerate() {
        let row = &host_evals[m * grid_size_x..(m + 1) * grid_size_x];
        *out = row.iter().copied().sum();
    }
    let mut short_p1 = [Ext::zero(); 8];
    for (k, out) in short_p1.iter_mut().enumerate() {
        let row = &host_evals[(16 + k) * grid_size_x..(17 + k) * grid_size_x];
        *out = row.iter().copied().sum();
    }
    let short_count: usize = host_evals[24 * grid_size_x..25 * grid_size_x]
        .iter()
        .map(|e| AbstractExtensionField::<Felt>::as_base_slice(e)[0].as_canonical_u32() as usize)
        .sum();

    FourRoundSinglePassState { m16, short_p1, short_blocks, short_count, short_cap }
}

fn short_blocks_after_two<'a>(
    poly: &JaggedFirstRoundPoly<'a>,
    alpha_1: Ext,
    alpha_2: Ext,
    short_blocks: &Buffer<u32, TaskScope>,
    num_short_chunks: usize,
) -> [Ext; 8] {
    let backend = poly.base.backend();
    const BLOCK_SIZE: usize = 256;
    let grid_size_x = num_short_chunks.div_ceil(8).clamp(1, sm_wave_grid_cap(4));
    let mut evaluations =
        Tensor::<Ext, TaskScope>::with_sizes_in([8, grid_size_x], backend.clone());
    let num_short_u32 = num_short_chunks as u32;
    unsafe {
        evaluations.assume_init();
        let args = args!(
            evaluations.as_mut_ptr(),
            poly.as_ptr(),
            alpha_1,
            alpha_2,
            short_blocks.as_ptr(),
            num_short_u32
        );
        backend
            .launch_kernel(jagged_short_blocks_after_two(), grid_size_x, BLOCK_SIZE, &args, 0)
            .unwrap();
    }
    let host_evals = unsafe { evaluations.storage.copy_into_host_vec() };
    let mut result = [Ext::zero(); 8];
    for (k, out) in result.iter_mut().enumerate() {
        let row = &host_evals[k * grid_size_x..(k + 1) * grid_size_x];
        *out = row.iter().copied().sum();
    }
    result
}

const JAGGED_FUSED_MAX_ROUNDS: usize = 32;
const JAGGED_FUSED_MAX_LEN: usize = 16384;
const JAGGED_FUSED_HALF_STRIDE: usize = 8192;

#[repr(C)]
#[derive(Clone, Copy)]
struct PackedDuplexState {
    sponge_state: [Felt; 16],
    input_buffer: [Felt; 8],
    output_buffer: [Felt; 8],
    in_len: u32,
    out_len: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct JaggedDuplexStateC {
    alpha0: Ext,
    alpha1: Ext,
    claim: Ext,
    ch: PackedDuplexState,
}

impl PackedDuplexState {
    fn from_challenger(ch: &KoalaBearDuplexChallenger) -> Self {
        let mut input_buffer = [Felt::zero(); 8];
        let in_len = ch.input_buffer.len();
        debug_assert!(in_len <= 8);
        input_buffer[..in_len].copy_from_slice(&ch.input_buffer);
        let mut output_buffer = [Felt::zero(); 8];
        let out_len = ch.output_buffer.len();
        debug_assert!(out_len <= 8);
        output_buffer[..out_len].copy_from_slice(&ch.output_buffer);
        Self {
            sponge_state: ch.sponge_state,
            input_buffer,
            output_buffer,
            in_len: in_len as u32,
            out_len: out_len as u32,
        }
    }

    fn write_back(&self, ch: &mut KoalaBearDuplexChallenger) {
        ch.sponge_state = self.sponge_state;
        ch.input_buffer.clear();
        ch.input_buffer.extend_from_slice(&self.input_buffer[..self.in_len as usize]);
        ch.output_buffer.clear();
        ch.output_buffer.extend_from_slice(&self.output_buffer[..self.out_len as usize]);
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct JaggedFusedTailOutputC {
    polys: [Ext; JAGGED_FUSED_MAX_ROUNDS * 3],
    alphas: [Ext; JAGGED_FUSED_MAX_ROUNDS],
    p_eval: Ext,
    q_eval: Ext,
    final_claim: Ext,
    snapshot_len: u32,
    _pad: u32,
    challenger: PackedDuplexState,
}

fn fold_eq_z_row_2(
    eq_in: *const Ext,
    in_len: usize,
    alpha_1: Ext,
    alpha_2: Ext,
    backend: &TaskScope,
) -> Option<Buffer<Ext, TaskScope>> {
    if in_len < 4 || !in_len.is_multiple_of(4) {
        return None;
    }
    let out_len = in_len >> 2;
    let mut out = Buffer::<Ext, TaskScope>::with_capacity_in(out_len, backend.clone());
    const BLOCK_SIZE: usize = 256;
    let grid_dim = out_len.div_ceil(BLOCK_SIZE).clamp(1, 512);
    unsafe {
        out.assume_init();
        let args = args!(eq_in, out.as_mut_ptr(), alpha_1, alpha_2, out_len);
        backend.launch_kernel(jagged_fold_eq_z_row_2(), grid_dim, BLOCK_SIZE, &args, 0).unwrap();
    }
    Some(out)
}

fn two_round_sum_after_two<'a>(
    poly: &JaggedFirstRoundPoly<'a>,
    alpha_1: Ext,
    alpha_2: Ext,
    eq_z_row_2: Option<&Buffer<Ext, TaskScope>>,
    factored: Option<&FactoredEqRow>,
) -> [Ext; 8] {
    let backend = poly.base.backend();
    let height = poly.height;
    assert_eq!(height % 8, 0, "the jagged poly height must be a multiple of 8");

    const BLOCK_SIZE: usize = 256;
    let num_blocks_16 = height >> 3;
    let grid_size_x = num_blocks_16.div_ceil(BLOCK_SIZE * 2).clamp(1, sm_wave_grid_cap(4));
    let mut evaluations =
        Tensor::<Ext, TaskScope>::with_sizes_in([8, grid_size_x], backend.clone());
    let num_cols: u32 = poly.base.start_indices.len().saturating_sub(1) as u32;
    unsafe {
        evaluations.assume_init();
        if let Some(f) = factored.filter(|_| num_cols > 0) {
            let eq_mid64 = f.mid64_ptr();
            let eq_hi = f.hi_p2_ptr();
            let eq_next2_4 = f.next2_ptr();
            let scale12 = f.scale12(alpha_1, alpha_2);
            let args = args!(
                evaluations.as_mut_ptr(),
                poly.as_ptr(),
                alpha_1,
                alpha_2,
                num_cols,
                eq_mid64,
                eq_hi,
                eq_next2_4,
                scale12
            );
            backend
                .launch_kernel(
                    jagged_two_round_sum_after_two_factored(),
                    grid_size_x,
                    BLOCK_SIZE,
                    &args,
                    0,
                )
                .unwrap();
        } else {
            let eq_z_row_2_ptr = eq_z_row_2.map_or(std::ptr::null(), |b| b.as_ptr());
            let args =
                args!(evaluations.as_mut_ptr(), poly.as_ptr(), alpha_1, alpha_2, eq_z_row_2_ptr);
            backend
                .launch_kernel(jagged_two_round_sum_after_two(), grid_size_x, BLOCK_SIZE, &args, 0)
                .unwrap();
        }
    }

    let host_evals = unsafe { evaluations.storage.copy_into_host_vec() };
    let mut result = [Ext::zero(); 8];
    for (k, out) in result.iter_mut().enumerate() {
        let row = &host_evals[k * grid_size_x..(k + 1) * grid_size_x];
        *out = row.iter().copied().sum();
    }
    result
}

fn fix_four_and_sum_fifth_round<'a>(
    poly: JaggedFirstRoundPoly<'a>,
    alphas: [Ext; 4],
    eq_z_row_4: Option<&Buffer<Ext, TaskScope>>,
    factored: Option<&FactoredEqRow>,
    claim: Ext,
) -> (UnivariatePolynomial<Ext>, Mle<Ext, TaskScope>, Mle<Ext, TaskScope>) {
    let [alpha_1, alpha_2, alpha_3, alpha_4] = alphas;
    let backend = poly.base.backend();
    let height = poly.height;
    assert_eq!(height % 16, 0, "the jagged poly height must be a multiple of 16");

    // Materialize (p, q) at 1/16th of the dense size (= height / 8 since height = dense / 2).
    let output_height = height >> 3;
    let mut output_p: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], backend.clone());
    let mut output_q: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], backend.clone());

    const BLOCK_SIZE: usize = 256;
    let total_iters = height >> 4;
    let grid_size_x = total_iters.div_ceil(BLOCK_SIZE * 2).clamp(1, sm_wave_grid_cap(4));
    let mut evaluations =
        Tensor::<Ext, TaskScope>::with_sizes_in([2, grid_size_x], backend.clone());
    let eq_z_row_4_ptr = eq_z_row_4.map_or(std::ptr::null(), |b| b.as_ptr());
    let num_cols: u32 = poly.base.start_indices.len().saturating_sub(1) as u32;
    let (eq_mid64, eq_hi, scale1234) =
        factored.map_or((std::ptr::null(), std::ptr::null(), Ext::zero()), |f| {
            let s12 = f.scale12(alpha_1, alpha_2);
            (f.mid64_ptr(), f.hi_p2_ptr(), f.scale1234(s12, alpha_3, alpha_4))
        });

    unsafe {
        output_p.assume_init();
        output_q.assume_init();
        evaluations.assume_init();
        let args = args!(
            evaluations.as_mut_ptr(),
            poly.as_ptr(),
            output_p.as_mut_ptr(),
            output_q.as_mut_ptr(),
            alpha_1,
            alpha_2,
            alpha_3,
            alpha_4,
            eq_z_row_4_ptr,
            num_cols,
            eq_mid64,
            eq_hi,
            scale1234
        );
        backend
            .launch_kernel(jagged_four_round_fix_and_sum(), grid_size_x, BLOCK_SIZE, &args, 0)
            .unwrap();
    }

    let host_evals = unsafe { evaluations.storage.copy_into_host_vec() };
    let eval_zero: Ext = host_evals[..grid_size_x].iter().copied().sum();
    let eval_half: Ext = host_evals[grid_size_x..].iter().copied().sum();
    let eval_one = claim - eval_zero;

    let uni_poly = interpolate_univariate_polynomial(
        &[
            Ext::from_canonical_u16(0),
            Ext::from_canonical_u16(1),
            Ext::from_canonical_u16(2).inverse(),
        ],
        &[eval_zero, eval_one, eval_half * Ext::from_canonical_u16(4).inverse()],
    );

    (uni_poly, Mle::new(output_p), Mle::new(output_q))
}

/// Fold the first two sumcheck challenges into the jagged first-round poly in a single
/// pass, materializing `(p, q)` at a quarter of the dense size, and compute the
/// third-round univariate polynomial from the folded values.
fn fix_two_and_sum_first_rounds<'a>(
    poly: JaggedFirstRoundPoly<'a>,
    alpha_1: Ext,
    alpha_2: Ext,
    claim: Ext,
) -> (UnivariatePolynomial<Ext>, Mle<Ext, TaskScope>, Mle<Ext, TaskScope>) {
    let backend = poly.base.backend();
    let height = poly.height;
    // The kernel folds four consecutive dense pairs per output pair with no bounds checks.
    assert_eq!(height % 4, 0, "the jagged poly height must be a multiple of 4");

    // Create the doubly-folded layer.
    let output_height = height >> 1;
    let mut output_p: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], backend.clone());
    let mut output_q: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], backend.clone());

    // populate the new layer
    const BLOCK_SIZE: usize = 256;
    let total_iters = height >> 2;
    let grid_size_x = total_iters.div_ceil(BLOCK_SIZE * 4).clamp(1, sm_wave_grid_cap(4));
    let mut evaluations =
        Tensor::<Ext, TaskScope>::with_sizes_in([2, grid_size_x], backend.clone());

    let num_tiles = BLOCK_SIZE / 32;
    let shared_mem = num_tiles * std::mem::size_of::<Ext>();

    unsafe {
        output_p.assume_init();
        output_q.assume_init();
        evaluations.assume_init();
        let args = args!(
            evaluations.as_mut_ptr(),
            poly.as_ptr(),
            output_p.as_mut_ptr(),
            output_q.as_mut_ptr(),
            alpha_1,
            alpha_2
        );
        backend
            .launch_kernel(
                jagged_two_round_fix_and_sum(),
                grid_size_x,
                BLOCK_SIZE,
                &args,
                shared_mem,
            )
            .unwrap();
    }

    let host_evals = unsafe { evaluations.storage.copy_into_host_vec() };
    let eval_zero: Ext = host_evals[..grid_size_x].iter().copied().sum();
    let eval_half: Ext = host_evals[grid_size_x..].iter().copied().sum();

    let eval_one = claim - eval_zero;

    let uni_poly = interpolate_univariate_polynomial(
        &[
            Ext::from_canonical_u16(0),
            Ext::from_canonical_u16(1),
            Ext::from_canonical_u16(2).inverse(),
        ],
        &[eval_zero, eval_one, eval_half * Ext::from_canonical_u16(4).inverse()],
    );

    (uni_poly, Mle::new(output_p), Mle::new(output_q))
}

fn padded_hadamard_fix_and_sum_round(
    base: Mle<Ext, TaskScope>,
    ext: Mle<Ext, TaskScope>,
    alpha: Ext,
    claim: Ext,
) -> (Mle<Ext, TaskScope>, Mle<Ext, TaskScope>, UnivariatePolynomial<Ext>) {
    let input_height = base.guts().sizes()[1];
    let output_height = input_height.div_ceil(2);
    let half_output_height = output_height.div_ceil(2);
    let backend = base.backend();
    let mut base_output: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], backend.clone());
    let mut ext_output: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], backend.clone());

    const BLOCK_SIZE: usize = 256;
    let grid_size_x = half_output_height.div_ceil(BLOCK_SIZE * 4).clamp(1, sm_wave_grid_cap(4));
    let num_tiles = BLOCK_SIZE / 32;
    let shared_mem = num_tiles * std::mem::size_of::<Ext>();

    let mut univariate_evals =
        Tensor::<Ext, TaskScope>::with_sizes_in([2, grid_size_x], backend.clone());

    unsafe {
        let args = args!(
            base.guts().as_ptr(),
            ext.guts().as_ptr(),
            base_output.as_mut_ptr(),
            ext_output.as_mut_ptr(),
            alpha,
            univariate_evals.as_mut_ptr(),
            input_height
        );
        univariate_evals.assume_init();
        base_output.assume_init();
        ext_output.assume_init();
        backend
            .launch_kernel(
                padded_hadamard_fix_and_sum(),
                grid_size_x,
                BLOCK_SIZE,
                &args,
                shared_mem,
            )
            .unwrap();
    }

    let host_evals = unsafe { univariate_evals.storage.copy_into_host_vec() };
    let eval_zero: Ext = host_evals[..grid_size_x].iter().copied().sum();
    let eval_half: Ext = host_evals[grid_size_x..].iter().copied().sum();
    let eval_one = claim - eval_zero;
    let uni_poly = interpolate_univariate_polynomial(
        &[
            Ext::from_canonical_u16(0),
            Ext::from_canonical_u16(1),
            Ext::from_canonical_u16(2).inverse(),
        ],
        &[eval_zero, eval_one, eval_half * Ext::from_canonical_u16(4).inverse()],
    );

    (Mle::new(base_output), Mle::new(ext_output), uni_poly)
}

/// Process a univariate polynomial by observing it with the challenger and sampling the next evaluation point
#[inline]
fn process_univariate_polynomial<C>(
    uni_poly: UnivariatePolynomial<Ext>,
    challenger: &mut C,
    univariate_poly_msgs: &mut Vec<UnivariatePolynomial<Ext>>,
    point: &mut Vec<Ext>,
) -> Ext
where
    C: FieldChallenger<Felt>,
{
    let coefficients =
        uni_poly.coefficients.iter().flat_map(|x| x.as_base_slice()).copied().collect_vec();
    challenger.observe_slice(&coefficients);
    univariate_poly_msgs.push(uni_poly);
    let alpha: Ext = challenger.sample_ext_element();
    point.insert(0, alpha);
    alpha
}

/// Derive two consecutive round challenges from the 8 accumulated bivariate grid values
/// `[h(0,0), h(0,1), 4*h(0,1/2), h(1,0), 4*h(1,1/2), 4*h(1/2,0), 4*h(1/2,1), 16*h(1/2,1/2)]`.
fn derive_two_rounds_from_grid<C: FieldChallenger<Felt>>(
    grid_vals: [Ext; 8],
    claim: Ext,
    challenger: &mut C,
    univariate_poly_msgs: &mut Vec<UnivariatePolynomial<Ext>>,
    point: &mut Vec<Ext>,
) -> (Ext, Ext, Ext) {
    let [h_0_0, h_0_1, h_0_half, h_1_0, h_1_half, h_half_0, h_half_1, h_half_half] = grid_vals;
    let quarter = Ext::from_canonical_u16(4).inverse();
    let h_0_half = h_0_half * quarter;
    let h_1_half = h_1_half * quarter;
    let h_half_0 = h_half_0 * quarter;
    let h_half_1 = h_half_1 * quarter;
    let h_half_half = h_half_half * quarter * quarter;
    let h_1_1 = claim - h_0_0 - h_0_1 - h_1_0;

    let grid_points = [
        Ext::from_canonical_u16(0),
        Ext::from_canonical_u16(1),
        Ext::from_canonical_u16(2).inverse(),
    ];

    // First of the pair: `g_a(Y) = h(0, Y) + h(1, Y)`.
    let uni_poly = interpolate_univariate_polynomial(
        &grid_points,
        &[h_0_0 + h_1_0, h_0_1 + h_1_1, h_0_half + h_1_half],
    );
    let alpha_a = process_univariate_polynomial(uni_poly, challenger, univariate_poly_msgs, point);

    // Second of the pair: `g_b(X) = h(X, α_a)`.
    let column_at_alpha_a = |h_x_0: Ext, h_x_1: Ext, h_x_half: Ext| {
        interpolate_univariate_polynomial(&grid_points, &[h_x_0, h_x_1, h_x_half])
            .eval_at_point(alpha_a)
    };
    let uni_poly = interpolate_univariate_polynomial(
        &grid_points,
        &[
            column_at_alpha_a(h_0_0, h_0_1, h_0_half),
            column_at_alpha_a(h_1_0, h_1_1, h_1_half),
            column_at_alpha_a(h_half_0, h_half_1, h_half_half),
        ],
    );
    let alpha_b = process_univariate_polynomial(uni_poly, challenger, univariate_poly_msgs, point);
    let next_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha_b);
    (alpha_a, alpha_b, next_claim)
}

/// Completes rounds `5..num_variables` entirely on device starting from the 4-round direct fold:
/// `jaggedFourRoundFixAndTwoRoundSum` folds `alpha_1..alpha_4` into `(p, q)` at 1/16th size and
/// accumulates 2-round lookahead sums for rounds 5 & 6; `jaggedStepTwoRoundDuplex` derives both
/// challenges on device; subsequent `paddedHadamardFixAndTwoRoundSumDevAlpha<2>` steps shrink 4×
/// per launch (skipping the `L/2` write completely!) until `cur_len <= 16384`; and
/// `jaggedSumcheckFusedTailDuplexFromState` finishes all remaining rounds in one block with a
/// single final D2H transfer.
struct FourRoundDuplexArgs<'a, 'b> {
    poly: JaggedFirstRoundPoly<'a>,
    alphas: [Ext; 4],
    eq_z_row_4: Option<&'b Buffer<Ext, TaskScope>>,
    factored: Option<&'b FactoredEqRow>,
    claim: Ext,
    claim_after_4: Ext,
    log_stacking_height: usize,
}

fn finish_from_four_round_duplex(
    cfg: FourRoundDuplexArgs<'_, '_>,
    duplex: &mut KoalaBearDuplexChallenger,
    mut univariate_poly_msgs: Vec<UnivariatePolynomial<Ext>>,
    mut point: Vec<Ext>,
) -> (PartialSumcheckProof<Ext>, Vec<Ext>, DeviceBuffer<Ext>) {
    let FourRoundDuplexArgs {
        poly,
        alphas,
        eq_z_row_4,
        factored,
        claim,
        claim_after_4,
        log_stacking_height,
    } = cfg;
    let [alpha_1, alpha_2, alpha_3, alpha_4] = alphas;
    let task = poly.base.backend().clone();
    let num_variables = poly.total_number_of_variables;
    let height = poly.height;
    assert_eq!(height % 16, 0, "the jagged poly height must be a multiple of 16");
    let total_rem = num_variables as usize - 4;

    let mut stacked_evals = DeviceBuffer::with_capacity_in(
        1 << (num_variables as usize - log_stacking_height),
        task.clone(),
    );

    let init_state = JaggedDuplexStateC {
        alpha0: Ext::zero(),
        alpha1: Ext::zero(),
        claim: claim_after_4,
        ch: PackedDuplexState::from_challenger(duplex),
    };
    let init_state_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            (&init_state as *const JaggedDuplexStateC) as *const u8,
            std::mem::size_of::<JaggedDuplexStateC>(),
        )
    };
    let mut d_state = DeviceBuffer::from_host_slice(init_state_bytes, &task).unwrap().into_inner();
    let mut out_bytes = Buffer::<u8, TaskScope>::with_capacity_in(
        std::mem::size_of::<JaggedFusedTailOutputC>(),
        task.clone(),
    );
    unsafe {
        out_bytes.assume_init();
    }
    let out_ptr = out_bytes.as_mut_ptr() as *mut JaggedFusedTailOutputC;
    let d_state_ptr = d_state.as_mut_ptr() as *mut JaggedDuplexStateC;

    const BLOCK_SIZE: usize = 256;
    let max_grid = sm_wave_grid_cap(4);
    let mut partials = Tensor::<Ext, TaskScope>::with_sizes_in([8, max_grid], task.clone());
    unsafe {
        partials.assume_init();
    }

    // Materialize (p, q) at 1/16th of dense size and accumulate 2-round lookahead sums (rounds 5 & 6).
    let output_height = height >> 3;
    let mut output_p: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], task.clone());
    let mut output_q: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([1, output_height], task.clone());
    let total_iters = height >> 4;
    let grid_x = total_iters.div_ceil(BLOCK_SIZE * 2).clamp(1, max_grid);
    let eq_z_row_4_ptr = eq_z_row_4.map_or(std::ptr::null(), |b| b.as_ptr());
    let num_cols: u32 = poly.base.start_indices.len().saturating_sub(1) as u32;
    let (eq_mid64, eq_hi, scale1234) =
        factored.map_or((std::ptr::null(), std::ptr::null(), Ext::zero()), |f| {
            let s12 = f.scale12(alpha_1, alpha_2);
            (f.mid64_ptr(), f.hi_p2_ptr(), f.scale1234(s12, alpha_3, alpha_4))
        });

    unsafe {
        output_p.assume_init();
        output_q.assume_init();
        let args = args!(
            partials.as_mut_ptr(),
            poly.as_ptr(),
            output_p.as_mut_ptr(),
            output_q.as_mut_ptr(),
            alpha_1,
            alpha_2,
            alpha_3,
            alpha_4,
            eq_z_row_4_ptr,
            num_cols,
            eq_mid64,
            eq_hi,
            scale1234
        );
        task.launch_kernel(jagged_four_round_fix_and_two_round_sum(), grid_x, BLOCK_SIZE, &args, 0)
            .unwrap();
        let num_blocks_u32 = grid_x as u32;
        let round_offset_0: u32 = 0;
        let step_args =
            args!(partials.as_ptr(), num_blocks_u32, round_offset_0, d_state_ptr, out_ptr);
        task.launch_kernel(jagged_step_two_round_duplex(), 1usize, BLOCK_SIZE, &step_args, 0)
            .unwrap();
    }

    let mut p = Mle::new(output_p);
    let mut q = Mle::new(output_q);
    let mut sc_round: usize = 6;
    let mut round_offset: u32 = 2;
    let mut stacked_snapshotted = false;

    // Repeated 4x shrink steps (FIX_ROUNDS = 2) until `cur_len <= 16384`.
    while p.guts().sizes()[1] > JAGGED_FUSED_MAX_LEN && (num_variables as usize - sc_round) >= 2 {
        let in_len = p.guts().sizes()[1];
        if !stacked_snapshotted && log_stacking_height + 1 == sc_round {
            let mid_len = in_len.div_ceil(2);
            let mut mid_p: Tensor<Ext, TaskScope> =
                Tensor::with_sizes_in([1, mid_len], task.clone());
            let mut mid_q: Tensor<Ext, TaskScope> =
                Tensor::with_sizes_in([1, mid_len], task.clone());
            let grid_mid = (in_len >> 6).div_ceil(8).clamp(1, max_grid);
            unsafe {
                mid_p.assume_init();
                mid_q.assume_init();
                let args = args!(
                    p.guts().as_ptr(),
                    q.guts().as_ptr(),
                    mid_p.as_mut_ptr(),
                    mid_q.as_mut_ptr(),
                    d_state_ptr as *const JaggedDuplexStateC,
                    in_len
                );
                task.launch_kernel(
                    padded_hadamard_fix_one_dev_alpha(),
                    grid_mid,
                    BLOCK_SIZE,
                    &args,
                    0,
                )
                .unwrap();
            }
            stacked_evals.extend_from_device_slice(mid_p.as_buffer()).unwrap();
            stacked_snapshotted = true;

            let out_len = mid_len.div_ceil(2);
            let mut next_p: Tensor<Ext, TaskScope> =
                Tensor::with_sizes_in([1, out_len], task.clone());
            let mut next_q: Tensor<Ext, TaskScope> =
                Tensor::with_sizes_in([1, out_len], task.clone());
            let grid_x = (mid_len >> 6).div_ceil(8).clamp(1, max_grid);
            let alpha_slot: u32 = 1;
            unsafe {
                next_p.assume_init();
                next_q.assume_init();
                let args = args!(
                    mid_p.as_ptr(),
                    mid_q.as_ptr(),
                    next_p.as_mut_ptr(),
                    next_q.as_mut_ptr(),
                    d_state_ptr as *const JaggedDuplexStateC,
                    alpha_slot,
                    partials.as_mut_ptr(),
                    mid_len
                );
                task.launch_kernel(
                    padded_hadamard_fix1_and_two_round_sum_dev_alpha(),
                    grid_x,
                    BLOCK_SIZE,
                    &args,
                    0,
                )
                .unwrap();
                let num_blocks_u32 = grid_x as u32;
                let step_args =
                    args!(partials.as_ptr(), num_blocks_u32, round_offset, d_state_ptr, out_ptr);
                task.launch_kernel(
                    jagged_step_two_round_duplex(),
                    1usize,
                    BLOCK_SIZE,
                    &step_args,
                    0,
                )
                .unwrap();
            }
            p = Mle::new(next_p);
            q = Mle::new(next_q);
        } else {
            let out_len = in_len.div_ceil(4);
            let mut next_p: Tensor<Ext, TaskScope> =
                Tensor::with_sizes_in([1, out_len], task.clone());
            let mut next_q: Tensor<Ext, TaskScope> =
                Tensor::with_sizes_in([1, out_len], task.clone());
            let grid_x = (in_len >> 7).div_ceil(8).clamp(1, max_grid);
            let alpha_slot: u32 = 0;
            unsafe {
                next_p.assume_init();
                next_q.assume_init();
                let args = args!(
                    p.guts().as_ptr(),
                    q.guts().as_ptr(),
                    next_p.as_mut_ptr(),
                    next_q.as_mut_ptr(),
                    d_state_ptr as *const JaggedDuplexStateC,
                    alpha_slot,
                    partials.as_mut_ptr(),
                    in_len
                );
                task.launch_kernel(
                    padded_hadamard_fix2_and_two_round_sum_dev_alpha(),
                    grid_x,
                    BLOCK_SIZE,
                    &args,
                    0,
                )
                .unwrap();
                let num_blocks_u32 = grid_x as u32;
                let step_args =
                    args!(partials.as_ptr(), num_blocks_u32, round_offset, d_state_ptr, out_ptr);
                task.launch_kernel(
                    jagged_step_two_round_duplex(),
                    1usize,
                    BLOCK_SIZE,
                    &step_args,
                    0,
                )
                .unwrap();
            }
            if !stacked_snapshotted && sc_round == log_stacking_height {
                stacked_evals.extend_from_device_slice(next_p.as_buffer()).unwrap();
                stacked_snapshotted = true;
            }
            p = Mle::new(next_p);
            q = Mle::new(next_q);
        }
        sc_round += 2;
        round_offset += 2;
    }

    // Finish all remaining rounds (<= 16384 elements) in one single-block kernel from `d_state`.
    let cur_len = p.guts().sizes()[1];
    debug_assert!(cur_len <= JAGGED_FUSED_MAX_LEN);
    let rem_rounds = num_variables as usize - sc_round;
    let prefix_snapshot: u32 =
        if !stacked_snapshotted && log_stacking_height + 1 == sc_round { 1 } else { 0 };
    let snapshot_round: i32 =
        if !stacked_snapshotted && prefix_snapshot == 0 && log_stacking_height >= sc_round {
            (log_stacking_height - sc_round) as i32
        } else {
            -1
        };
    let stacked_ptr = if prefix_snapshot != 0 || snapshot_round >= 0 {
        stacked_evals.as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };
    let mut scratch =
        Buffer::<Ext, TaskScope>::with_capacity_in(4 * JAGGED_FUSED_HALF_STRIDE, task.clone());
    unsafe {
        scratch.assume_init();
        let args = args!(
            p.guts().as_ptr(),
            q.guts().as_ptr(),
            cur_len as u32,
            rem_rounds as u32,
            round_offset,
            prefix_snapshot,
            snapshot_round,
            stacked_ptr,
            d_state_ptr as *const JaggedDuplexStateC,
            scratch.as_mut_ptr(),
            out_ptr
        );
        task.launch_kernel(
            jagged_sumcheck_fused_tail_duplex_from_state(),
            1usize,
            BLOCK_SIZE,
            &args,
            0,
        )
        .unwrap();
    }

    let host_bytes = unsafe { out_bytes.copy_into_host_vec() };
    let out: JaggedFusedTailOutputC =
        unsafe { std::ptr::read_unaligned(host_bytes.as_ptr() as *const JaggedFusedTailOutputC) };
    if prefix_snapshot != 0 || snapshot_round >= 0 {
        unsafe {
            stacked_evals.set_len(out.snapshot_len as usize);
        }
    }
    for r in 0..total_rem {
        univariate_poly_msgs.push(UnivariatePolynomial::new(vec![
            out.polys[r * 3],
            out.polys[r * 3 + 1],
            out.polys[r * 3 + 2],
        ]));
        point.insert(0, out.alphas[r]);
    }
    out.challenger.write_back(duplex);
    let proof = PartialSumcheckProof {
        univariate_polys: univariate_poly_msgs,
        claimed_sum: claim,
        point_and_eval: (point.into(), out.final_claim),
    };
    (proof, vec![out.p_eval, out.q_eval], stacked_evals)
}

/// Runs the jagged sumcheck. In addition to the sumcheck proof, also returns intermediately-computed
/// evals needed for the later stacked PCS. This requires passing in the log stacking height
pub fn jagged_sumcheck<C>(
    poly: JaggedFirstRoundPoly<'_>,
    challenger: &mut C,
    claim: Ext,
    log_stacking_height: usize,
) -> (PartialSumcheckProof<Ext>, Vec<Ext>, DeviceBuffer<Ext>)
where
    C: FieldChallenger<Felt> + 'static,
{
    let num_variables = poly.total_number_of_variables;
    let task = poly.base.backend().clone();

    // The first three rounds are handled by the fused jagged kernels; the loop below
    // handles the rest, including the `stacked_evals` snapshot.
    assert!(num_variables >= 3_u32);
    assert!(log_stacking_height >= 3, "stacked evals are snapshotted inside the round loop");

    // The point at which the reduced sumcheck proof should be evaluated.
    let mut point = vec![];

    // The univariate poly messages.  This will be a rlc of the polys' univariate polys.
    let mut univariate_poly_msgs: Vec<UnivariatePolynomial<Ext>> = vec![];

    // Build factored eq_z_row tables when z_row is provided (d >= 10), eliminating eq_z_row &
    // col_index DRAM reads in Passes 1–3 and avoiding the eq_z_row_2/eq_z_row_4 fold kernels.
    let eq_row_len = poly.eq_z_row.guts().sizes()[1];
    let factored = poly.z_row.as_deref().and_then(|z| FactoredEqRow::build(z, eq_row_len, &task));

    let can_four_round =
        num_variables >= 5 && log_stacking_height >= 5 && poly.height.is_multiple_of(16);
    let num_cols = poly.base.start_indices.len().saturating_sub(1);

    let (start_round, mut p, mut q, mut alpha) = if let Some(f) = factored
        .as_ref()
        .filter(|_| can_four_round && num_cols > 0 && (poly.height >> 3) < (1usize << 29))
    {
        // Single-pass 4-round factored path: computes M[0..15] for all 16-aligned blocks in ONE
        // pass over the base trace, deriving BOTH rounds 1-2 (`grid_12`) and rounds 3-4 (`grid_34`)
        // on CPU (plus a tiny sparse kernel on any unaligned/boundary short chunks).
        let state = four_round_sum_as_poly_factored(&poly, f);

        let mut s1 = [Ext::zero(); 4];
        for q2 in 0..4 {
            let eq_q2 = f.eq_next2_host[q2];
            for m2 in 0..4 {
                s1[m2] += eq_q2 * state.m16[q2 * 4 + m2];
            }
        }
        let mut grid_12 = grid_from_quad_sums(&s1, &f.eq2_host);
        for k in 0..8 {
            grid_12[k] += state.short_p1[k];
        }
        let (alpha_1, alpha_2, claim_after_2) = derive_two_rounds_from_grid(
            grid_12,
            claim,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );

        let grid_34 = if state.short_count > state.short_cap {
            // Overflow fallback if an adversarial trace had > short_cap unaligned chunks.
            two_round_sum_after_two(&poly, alpha_1, alpha_2, None, Some(f))
        } else {
            let one_a1 = Ext::one() - alpha_1;
            let one_a2 = Ext::one() - alpha_2;
            let w = [one_a2 * one_a1, one_a2 * alpha_1, alpha_2 * one_a1, alpha_2 * alpha_1];
            let scale12 = f.scale12(alpha_1, alpha_2);
            let mut s2 = [Ext::zero(); 4];
            for q2 in 0..4 {
                let mut acc = Ext::zero();
                for m2 in 0..4 {
                    acc += w[m2] * state.m16[q2 * 4 + m2];
                }
                s2[q2] = scale12 * acc;
            }
            let mut grid = grid_from_quad_sums(&s2, &f.eq_next2_host);
            if state.short_count > 0 {
                let short_p2 = short_blocks_after_two(
                    &poly,
                    alpha_1,
                    alpha_2,
                    &state.short_blocks,
                    state.short_count,
                );
                for k in 0..8 {
                    grid[k] += short_p2[k];
                }
            }
            grid
        };
        drop(state);

        let (alpha_3, alpha_4, claim_after_4) = derive_two_rounds_from_grid(
            grid_34,
            claim_after_2,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );

        // Pass 2 (only second pass over base trace!): fold all 4 challenges directly into (p, q)
        // at 1/16th of dense size and complete rounds 5..num_variables entirely on device.
        if num_variables >= 6 && (num_variables as usize - 4) <= JAGGED_FUSED_MAX_ROUNDS {
            if let Some(duplex) =
                (challenger as &mut dyn Any).downcast_mut::<KoalaBearDuplexChallenger>()
            {
                return finish_from_four_round_duplex(
                    FourRoundDuplexArgs {
                        poly,
                        alphas: [alpha_1, alpha_2, alpha_3, alpha_4],
                        eq_z_row_4: None,
                        factored: Some(f),
                        claim,
                        claim_after_4,
                        log_stacking_height,
                    },
                    duplex,
                    univariate_poly_msgs,
                    point,
                );
            }
        }
        let (uni_poly, p, q) = fix_four_and_sum_fifth_round(
            poly,
            [alpha_1, alpha_2, alpha_3, alpha_4],
            None,
            Some(f),
            claim_after_4,
        );
        let alpha_5 = process_univariate_polynomial(
            uni_poly,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );
        (5usize, p, q, alpha_5)
    } else {
        // Pass 1: rounds 1 & 2 from base trace.
        let grid_12 = two_round_sum_as_poly(&poly, factored.as_ref());
        let (alpha_1, alpha_2, claim_after_2) = derive_two_rounds_from_grid(
            grid_12,
            claim,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );

        if can_four_round {
            // Only pre-fold `eq_z_row` when factored tables aren't available.
            let eq_z_row_2 = if factored.is_none() {
                fold_eq_z_row_2(poly.eq_z_row.guts().as_ptr(), eq_row_len, alpha_1, alpha_2, &task)
            } else {
                None
            };

            // Pass 2: rounds 3 & 4 directly from base trace without writing H/4 to DRAM.
            let grid_34 = two_round_sum_after_two(
                &poly,
                alpha_1,
                alpha_2,
                eq_z_row_2.as_ref(),
                factored.as_ref(),
            );
            let (alpha_3, alpha_4, claim_after_4) = derive_two_rounds_from_grid(
                grid_34,
                claim_after_2,
                challenger,
                &mut univariate_poly_msgs,
                &mut point,
            );

            let eq_z_row_4 = eq_z_row_2
                .as_ref()
                .and_then(|b2| fold_eq_z_row_2(b2.as_ptr(), b2.len(), alpha_3, alpha_4, &task));

            // Pass 3: fold all 4 challenges directly into (p, q) at 1/16th of dense size and
            // complete rounds 5..num_variables entirely on device.
            if num_variables >= 6 && (num_variables as usize - 4) <= JAGGED_FUSED_MAX_ROUNDS {
                if let Some(duplex) =
                    (challenger as &mut dyn Any).downcast_mut::<KoalaBearDuplexChallenger>()
                {
                    return finish_from_four_round_duplex(
                        FourRoundDuplexArgs {
                            poly,
                            alphas: [alpha_1, alpha_2, alpha_3, alpha_4],
                            eq_z_row_4: eq_z_row_4.as_ref(),
                            factored: factored.as_ref(),
                            claim,
                            claim_after_4,
                            log_stacking_height,
                        },
                        duplex,
                        univariate_poly_msgs,
                        point,
                    );
                }
            }
            let (uni_poly, p, q) = fix_four_and_sum_fifth_round(
                poly,
                [alpha_1, alpha_2, alpha_3, alpha_4],
                eq_z_row_4.as_ref(),
                factored.as_ref(),
                claim_after_4,
            );
            let alpha_5 = process_univariate_polynomial(
                uni_poly,
                challenger,
                &mut univariate_poly_msgs,
                &mut point,
            );
            (5usize, p, q, alpha_5)
        } else {
            let (uni_poly, p, q) =
                fix_two_and_sum_first_rounds(poly, alpha_1, alpha_2, claim_after_2);
            let alpha_3 = process_univariate_polynomial(
                uni_poly,
                challenger,
                &mut univariate_poly_msgs,
                &mut point,
            );
            (3usize, p, q, alpha_3)
        }
    };

    let mut stacked_evals = DeviceBuffer::with_capacity_in(
        1 << (num_variables as usize - log_stacking_height),
        task.clone(),
    );

    let total_rem = num_variables as usize - start_round;
    if p.guts().sizes()[1] > JAGGED_FUSED_MAX_LEN
        && total_rem >= 2
        && total_rem <= JAGGED_FUSED_MAX_ROUNDS
    {
        if let Some(duplex) =
            (challenger as &mut dyn Any).downcast_mut::<KoalaBearDuplexChallenger>()
        {
            let init_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha);
            let init_state = JaggedDuplexStateC {
                alpha0: alpha,
                alpha1: Ext::zero(),
                claim: init_claim,
                ch: PackedDuplexState::from_challenger(duplex),
            };
            let init_state_bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(
                    (&init_state as *const JaggedDuplexStateC) as *const u8,
                    std::mem::size_of::<JaggedDuplexStateC>(),
                )
            };
            let mut d_state =
                DeviceBuffer::from_host_slice(init_state_bytes, &task).unwrap().into_inner();
            let mut out_bytes = Buffer::<u8, TaskScope>::with_capacity_in(
                std::mem::size_of::<JaggedFusedTailOutputC>(),
                task.clone(),
            );
            unsafe {
                out_bytes.assume_init();
            }
            let out_ptr = out_bytes.as_mut_ptr() as *mut JaggedFusedTailOutputC;
            let d_state_ptr = d_state.as_mut_ptr() as *mut JaggedDuplexStateC;

            const BLOCK_SIZE: usize = 256;
            let max_grid = sm_wave_grid_cap(4);
            let mut partials = Tensor::<Ext, TaskScope>::with_sizes_in([8, max_grid], task.clone());
            unsafe {
                partials.assume_init();
            }

            let mut sc_round = start_round;
            let mut round_offset: u32 = 0;
            let mut stacked_snapshotted = false;

            // Step 1 (FIX_ROUNDS = 1): fix `d_state.alpha0` (`cur_len -> out_len`) and compute
            // 2-round lookahead sums for rounds `sc_round` and `sc_round + 1` on device.
            {
                let in_len = p.guts().sizes()[1];
                let out_len = in_len.div_ceil(2);
                let mut next_p: Tensor<Ext, TaskScope> =
                    Tensor::with_sizes_in([1, out_len], task.clone());
                let mut next_q: Tensor<Ext, TaskScope> =
                    Tensor::with_sizes_in([1, out_len], task.clone());
                let grid_x = (in_len >> 6).div_ceil(8).clamp(1, max_grid);
                let alpha_slot: u32 = 0;
                unsafe {
                    next_p.assume_init();
                    next_q.assume_init();
                    let args = args!(
                        p.guts().as_ptr(),
                        q.guts().as_ptr(),
                        next_p.as_mut_ptr(),
                        next_q.as_mut_ptr(),
                        d_state_ptr as *const JaggedDuplexStateC,
                        alpha_slot,
                        partials.as_mut_ptr(),
                        in_len
                    );
                    task.launch_kernel(
                        padded_hadamard_fix1_and_two_round_sum_dev_alpha(),
                        grid_x,
                        BLOCK_SIZE,
                        &args,
                        0,
                    )
                    .unwrap();
                    let num_blocks_u32 = grid_x as u32;
                    let step_args = args!(
                        partials.as_ptr(),
                        num_blocks_u32,
                        round_offset,
                        d_state_ptr,
                        out_ptr
                    );
                    task.launch_kernel(
                        jagged_step_two_round_duplex(),
                        1usize,
                        BLOCK_SIZE,
                        &step_args,
                        0,
                    )
                    .unwrap();
                }
                if sc_round == log_stacking_height {
                    stacked_evals.extend_from_device_slice(next_p.as_buffer()).unwrap();
                    stacked_snapshotted = true;
                }
                p = Mle::new(next_p);
                q = Mle::new(next_q);
                sc_round += 2;
                round_offset += 2;
            }

            // Subsequent steps (FIX_ROUNDS = 2, 4x shrink per step) until `cur_len <= 16384`.
            while p.guts().sizes()[1] > JAGGED_FUSED_MAX_LEN
                && (num_variables as usize - sc_round) >= 2
            {
                let in_len = p.guts().sizes()[1];
                if !stacked_snapshotted && log_stacking_height + 1 == sc_round {
                    // `log_stacking_height == sc_round - 1` would be skipped by a 2-variable fold;
                    // fix `alpha0` first to snapshot `stacked_evals`, then fix `alpha1` + lookahead.
                    let mid_len = in_len.div_ceil(2);
                    let mut mid_p: Tensor<Ext, TaskScope> =
                        Tensor::with_sizes_in([1, mid_len], task.clone());
                    let mut mid_q: Tensor<Ext, TaskScope> =
                        Tensor::with_sizes_in([1, mid_len], task.clone());
                    let grid_mid = (in_len >> 6).div_ceil(8).clamp(1, max_grid);
                    unsafe {
                        mid_p.assume_init();
                        mid_q.assume_init();
                        let args = args!(
                            p.guts().as_ptr(),
                            q.guts().as_ptr(),
                            mid_p.as_mut_ptr(),
                            mid_q.as_mut_ptr(),
                            d_state_ptr as *const JaggedDuplexStateC,
                            in_len
                        );
                        task.launch_kernel(
                            padded_hadamard_fix_one_dev_alpha(),
                            grid_mid,
                            BLOCK_SIZE,
                            &args,
                            0,
                        )
                        .unwrap();
                    }
                    stacked_evals.extend_from_device_slice(mid_p.as_buffer()).unwrap();
                    stacked_snapshotted = true;

                    let out_len = mid_len.div_ceil(2);
                    let mut next_p: Tensor<Ext, TaskScope> =
                        Tensor::with_sizes_in([1, out_len], task.clone());
                    let mut next_q: Tensor<Ext, TaskScope> =
                        Tensor::with_sizes_in([1, out_len], task.clone());
                    let grid_x = (mid_len >> 6).div_ceil(8).clamp(1, max_grid);
                    let alpha_slot: u32 = 1;
                    unsafe {
                        next_p.assume_init();
                        next_q.assume_init();
                        let args = args!(
                            mid_p.as_ptr(),
                            mid_q.as_ptr(),
                            next_p.as_mut_ptr(),
                            next_q.as_mut_ptr(),
                            d_state_ptr as *const JaggedDuplexStateC,
                            alpha_slot,
                            partials.as_mut_ptr(),
                            mid_len
                        );
                        task.launch_kernel(
                            padded_hadamard_fix1_and_two_round_sum_dev_alpha(),
                            grid_x,
                            BLOCK_SIZE,
                            &args,
                            0,
                        )
                        .unwrap();
                        let num_blocks_u32 = grid_x as u32;
                        let step_args = args!(
                            partials.as_ptr(),
                            num_blocks_u32,
                            round_offset,
                            d_state_ptr,
                            out_ptr
                        );
                        task.launch_kernel(
                            jagged_step_two_round_duplex(),
                            1usize,
                            BLOCK_SIZE,
                            &step_args,
                            0,
                        )
                        .unwrap();
                    }
                    p = Mle::new(next_p);
                    q = Mle::new(next_q);
                } else {
                    let out_len = in_len.div_ceil(4);
                    let mut next_p: Tensor<Ext, TaskScope> =
                        Tensor::with_sizes_in([1, out_len], task.clone());
                    let mut next_q: Tensor<Ext, TaskScope> =
                        Tensor::with_sizes_in([1, out_len], task.clone());
                    let grid_x = (in_len >> 7).div_ceil(8).clamp(1, max_grid);
                    let alpha_slot: u32 = 0;
                    unsafe {
                        next_p.assume_init();
                        next_q.assume_init();
                        let args = args!(
                            p.guts().as_ptr(),
                            q.guts().as_ptr(),
                            next_p.as_mut_ptr(),
                            next_q.as_mut_ptr(),
                            d_state_ptr as *const JaggedDuplexStateC,
                            alpha_slot,
                            partials.as_mut_ptr(),
                            in_len
                        );
                        task.launch_kernel(
                            padded_hadamard_fix2_and_two_round_sum_dev_alpha(),
                            grid_x,
                            BLOCK_SIZE,
                            &args,
                            0,
                        )
                        .unwrap();
                        let num_blocks_u32 = grid_x as u32;
                        let step_args = args!(
                            partials.as_ptr(),
                            num_blocks_u32,
                            round_offset,
                            d_state_ptr,
                            out_ptr
                        );
                        task.launch_kernel(
                            jagged_step_two_round_duplex(),
                            1usize,
                            BLOCK_SIZE,
                            &step_args,
                            0,
                        )
                        .unwrap();
                    }
                    if !stacked_snapshotted && sc_round == log_stacking_height {
                        stacked_evals.extend_from_device_slice(next_p.as_buffer()).unwrap();
                        stacked_snapshotted = true;
                    }
                    p = Mle::new(next_p);
                    q = Mle::new(next_q);
                }
                sc_round += 2;
                round_offset += 2;
            }

            // Finish all remaining rounds (<= 16384 elements) in one single-block kernel from `d_state`.
            let cur_len = p.guts().sizes()[1];
            debug_assert!(cur_len <= JAGGED_FUSED_MAX_LEN);
            let rem_rounds = num_variables as usize - sc_round;
            let prefix_snapshot: u32 =
                if !stacked_snapshotted && log_stacking_height + 1 == sc_round { 1 } else { 0 };
            let snapshot_round: i32 = if !stacked_snapshotted
                && prefix_snapshot == 0
                && log_stacking_height >= sc_round
            {
                (log_stacking_height - sc_round) as i32
            } else {
                -1
            };
            let stacked_ptr = if prefix_snapshot != 0 || snapshot_round >= 0 {
                stacked_evals.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let mut scratch = Buffer::<Ext, TaskScope>::with_capacity_in(
                4 * JAGGED_FUSED_HALF_STRIDE,
                task.clone(),
            );
            unsafe {
                scratch.assume_init();
                let args = args!(
                    p.guts().as_ptr(),
                    q.guts().as_ptr(),
                    cur_len as u32,
                    rem_rounds as u32,
                    round_offset,
                    prefix_snapshot,
                    snapshot_round,
                    stacked_ptr,
                    d_state_ptr as *const JaggedDuplexStateC,
                    scratch.as_mut_ptr(),
                    out_ptr
                );
                task.launch_kernel(
                    jagged_sumcheck_fused_tail_duplex_from_state(),
                    1usize,
                    BLOCK_SIZE,
                    &args,
                    0,
                )
                .unwrap();
            }

            let host_bytes = unsafe { out_bytes.copy_into_host_vec() };
            let out: JaggedFusedTailOutputC = unsafe {
                std::ptr::read_unaligned(host_bytes.as_ptr() as *const JaggedFusedTailOutputC)
            };
            if prefix_snapshot != 0 || snapshot_round >= 0 {
                unsafe {
                    stacked_evals.set_len(out.snapshot_len as usize);
                }
            }
            for r in 0..total_rem {
                univariate_poly_msgs.push(UnivariatePolynomial::new(vec![
                    out.polys[r * 3],
                    out.polys[r * 3 + 1],
                    out.polys[r * 3 + 2],
                ]));
                point.insert(0, out.alphas[r]);
            }
            out.challenger.write_back(duplex);
            let proof = PartialSumcheckProof {
                univariate_polys: univariate_poly_msgs,
                claimed_sum: claim,
                point_and_eval: (point.into(), out.final_claim),
            };
            return (proof, vec![out.p_eval, out.q_eval], stacked_evals);
        }
    }

    let mut fused_done: Option<(Ext, Ext, Ext)> = None;
    for sc_round in start_round..num_variables as usize {
        // Get the round claims from the last round's univariate poly messages.
        let round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha);

        let cur_len = p.guts().sizes()[1];
        let rem_rounds = num_variables as usize - sc_round;
        if cur_len <= JAGGED_FUSED_MAX_LEN && rem_rounds <= JAGGED_FUSED_MAX_ROUNDS {
            if let Some(duplex) =
                (challenger as &mut dyn Any).downcast_mut::<KoalaBearDuplexChallenger>()
            {
                let snapshot_round: i32 = if log_stacking_height >= sc_round {
                    (log_stacking_height - sc_round) as i32
                } else {
                    -1
                };
                let stacked_ptr = if snapshot_round >= 0 {
                    stacked_evals.as_mut_ptr()
                } else {
                    std::ptr::null_mut()
                };
                let mut scratch = Buffer::<Ext, TaskScope>::with_capacity_in(
                    4 * JAGGED_FUSED_HALF_STRIDE,
                    task.clone(),
                );
                let mut out_bytes = Buffer::<u8, TaskScope>::with_capacity_in(
                    std::mem::size_of::<JaggedFusedTailOutputC>(),
                    task.clone(),
                );
                let packed_ch = PackedDuplexState::from_challenger(duplex);
                unsafe {
                    scratch.assume_init();
                    out_bytes.assume_init();
                    let out_ptr = out_bytes.as_mut_ptr() as *mut JaggedFusedTailOutputC;
                    let args = args!(
                        p.guts().as_ptr(),
                        q.guts().as_ptr(),
                        cur_len as u32,
                        rem_rounds as u32,
                        snapshot_round,
                        stacked_ptr,
                        alpha,
                        round_claim,
                        packed_ch,
                        scratch.as_mut_ptr(),
                        out_ptr
                    );
                    task.launch_kernel(
                        jagged_sumcheck_fused_tail_duplex(),
                        1usize,
                        256usize,
                        &args,
                        0,
                    )
                    .unwrap();
                }
                let host_bytes = unsafe { out_bytes.copy_into_host_vec() };
                let out: JaggedFusedTailOutputC = unsafe {
                    std::ptr::read_unaligned(host_bytes.as_ptr() as *const JaggedFusedTailOutputC)
                };
                if snapshot_round >= 0 {
                    unsafe {
                        stacked_evals.set_len(out.snapshot_len as usize);
                    }
                }
                for r in 0..rem_rounds {
                    univariate_poly_msgs.push(UnivariatePolynomial::new(vec![
                        out.polys[r * 3],
                        out.polys[r * 3 + 1],
                        out.polys[r * 3 + 2],
                    ]));
                    point.insert(0, out.alphas[r]);
                }
                out.challenger.write_back(duplex);
                fused_done = Some((out.p_eval, out.q_eval, out.final_claim));
                break;
            }
        }

        let uni_poly;
        (p, q, uni_poly) = padded_hadamard_fix_and_sum_round(p, q, alpha, round_claim);

        if sc_round == log_stacking_height {
            stacked_evals.extend_from_device_slice(p.guts().as_buffer()).unwrap();
        }

        alpha = process_univariate_polynomial(
            uni_poly,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );
    }

    if let Some((p_eval, q_eval, final_claim)) = fused_done {
        let proof = PartialSumcheckProof {
            univariate_polys: univariate_poly_msgs,
            claimed_sum: claim,
            point_and_eval: (point.into(), final_claim),
        };
        return (proof, vec![p_eval, q_eval], stacked_evals);
    }

    let (p, q) =
        fix_last_variable(p, q, alpha, mle_fix_last_variable_koala_bear_ext_ext_zero_padding);

    let proof = PartialSumcheckProof {
        univariate_polys: univariate_poly_msgs.clone(),
        claimed_sum: claim,
        point_and_eval: (
            point.clone().into(),
            univariate_poly_msgs.last().unwrap().eval_at_point(alpha),
        ),
    };
    let p_eval_tensor = DeviceTensor::copy_to_host(p.guts()).unwrap();
    let p_eval = Ext::from_base(p_eval_tensor.as_slice()[0]);
    let q_eval_tensor = DeviceTensor::copy_to_host(q.guts()).unwrap();
    let q_eval = q_eval_tensor.as_slice()[0];

    (proof, vec![p_eval, q_eval], stacked_evals)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_algebra::AbstractField;
    use slop_challenger::IopCtx;
    use slop_multilinear::Point;
    use sp1_gpu_cudart::{run_sync_in_place, DeviceBuffer, DevicePoint};
    use sp1_gpu_utils::{config::TestGC, Ext, Felt, JaggedTraceMle, TraceDenseData};

    use super::*;

    #[test]
    fn test_jagged_sumcheck_factored_matches_exact() {
        run_sync_in_place(|scope| {
            let mut rng = StdRng::seed_from_u64(0x5eed_cafe);
            let cases: &[(usize, usize, &[usize])] = &[
                // d = 12 (n_hi <= 6): aligned large cols, zero-height, odd-start, 4-pair-aligned.
                (12, 10, &[2048, 0, 1024, 50, 78, 3072, 1920]),
                // d = 12: 100% 16-aligned columns (short_count == 0, pure single-pass CPU Pass 2).
                (12, 10, &[4096, 2048, 2048]),
                // d = 17 (n_hi > 6): column of 98304 rows so r16 >> 6 reaches 95 (>= 64),
                // exercising the 2-level eq_hi factorization (idx >> 6 != 0).
                (17, 14, &[98304, 0, 16384, 50, 78, 16256]),
            ];
            for &(max_log_row_count, log_stacking_height, col_row_counts) in cases {
                let total_rows: usize = col_row_counts.iter().sum();
                assert_eq!(total_rows % (1 << log_stacking_height), 0);
                let total_pairs = total_rows / 2;

                let dense_host: Vec<Felt> = (0..total_rows).map(|_| rng.gen()).collect();
                let mut col_index_host = Vec::with_capacity(total_pairs);
                let mut start_indices_host = Vec::with_capacity(col_row_counts.len() + 1);
                let mut col_heights_host = Vec::with_capacity(col_row_counts.len());
                let mut pair_cursor = 0u32;
                for (c, &rows) in col_row_counts.iter().enumerate() {
                    assert_eq!(rows % 2, 0);
                    start_indices_host.push(pair_cursor);
                    let pairs = (rows / 2) as u32;
                    col_heights_host.push(pairs);
                    col_index_host.extend(std::iter::repeat_n(c as u32, pairs as usize));
                    pair_cursor += pairs;
                }
                start_indices_host.push(pair_cursor);

                let dense_dev =
                    DeviceBuffer::from_host_slice(&dense_host, &scope).unwrap().into_inner();
                let col_index_dev =
                    DeviceBuffer::from_host_slice(&col_index_host, &scope).unwrap().into_inner();
                let start_indices_dev = DeviceBuffer::from_host_slice(&start_indices_host, &scope)
                    .unwrap()
                    .into_inner();
                let col_heights_dev =
                    DeviceBuffer::from_host_slice(&col_heights_host, &scope).unwrap().into_inner();

                let trace_dense = TraceDenseData {
                    dense: dense_dev,
                    preprocessed_offset: 0,
                    preprocessed_cols: 0,
                    preprocessed_padding: 0,
                    main_padding: 0,
                    prep_padding_col_count: 0,
                    main_padding_col_count: 0,
                    prep_padding_heights: Vec::new(),
                    main_padding_heights: Vec::new(),
                    preprocessed_table_index: BTreeMap::new(),
                    main_table_index: BTreeMap::new(),
                };
                let jagged = JaggedTraceMle::new(
                    trace_dense,
                    col_index_dev,
                    start_indices_dev,
                    col_heights_dev,
                );

                let z_row: Point<Ext> = Point::rand(&mut rng, max_log_row_count as u32);
                let z_col: Point<Ext> =
                    Point::rand(&mut rng, col_row_counts.len().next_power_of_two().ilog2());

                let eq_z_row_host = partial_lagrange_host(&z_row.to_vec());
                let eq_z_col_host = partial_lagrange_host(&z_col.to_vec());

                // Compute exact claim on CPU.
                let mut claim = Ext::zero();
                let mut idx = 0usize;
                for (c, &rows) in col_row_counts.iter().enumerate() {
                    for r in 0..rows {
                        claim +=
                            Ext::from_base(dense_host[idx]) * eq_z_col_host[c] * eq_z_row_host[r];
                        idx += 1;
                    }
                }

                let z_row_dev = DevicePoint::from_host(&z_row, &scope).unwrap();
                let z_col_dev = DevicePoint::from_host(&z_col, &scope).unwrap();

                // Run reference exact path (z_row = None).
                let eq_col_ref = z_col_dev.partial_lagrange();
                let eq_row_ref = z_row_dev.partial_lagrange();
                let poly_ref = generate_jagged_sumcheck_poly(&jagged, eq_col_ref, eq_row_ref);
                let mut ch_ref = TestGC::default_challenger();
                let (proof_ref, evals_ref, stacked_ref) =
                    jagged_sumcheck(poly_ref, &mut ch_ref, claim, log_stacking_height);

                // Run factored path (with_z_row).
                let eq_col_opt = z_col_dev.partial_lagrange();
                let eq_row_opt = z_row_dev.partial_lagrange();
                let poly_opt = generate_jagged_sumcheck_poly(&jagged, eq_col_opt, eq_row_opt)
                    .with_z_row(z_row.to_vec());
                let mut ch_opt = TestGC::default_challenger();
                let (proof_opt, evals_opt, stacked_opt) =
                    jagged_sumcheck(poly_opt, &mut ch_opt, claim, log_stacking_height);

                assert_eq!(proof_opt.univariate_polys, proof_ref.univariate_polys);
                assert_eq!(proof_opt.point_and_eval, proof_ref.point_and_eval);
                assert_eq!(evals_opt, evals_ref);
                assert_eq!(stacked_opt.to_host().unwrap(), stacked_ref.to_host().unwrap());
            }
        })
        .unwrap();
    }

    #[test]
    fn test_jagged_sumcheck_two_round_duplex_matches_exact() {
        use slop_challenger::{CanObserve, CanSample, CanSampleBits};

        struct RefChallenger(KoalaBearDuplexChallenger);

        impl CanObserve<Felt> for RefChallenger {
            fn observe(&mut self, value: Felt) {
                self.0.observe(value);
            }
        }
        impl CanSample<Felt> for RefChallenger {
            fn sample(&mut self) -> Felt {
                self.0.sample()
            }
        }
        impl CanSampleBits<usize> for RefChallenger {
            fn sample_bits(&mut self, bits: usize) -> usize {
                self.0.sample_bits(bits)
            }
        }
        impl FieldChallenger<Felt> for RefChallenger {}

        run_sync_in_place(|scope| {
            let mut rng = StdRng::seed_from_u64(0x114b_face);
            // Each case has `total_rows / 16 > 16384` so the multi-block 2-round lookahead +
            // on-device duplex chain is exercised across all snapshot positions and remainders:
            //  - Case 1: `cur_len = 65536 -> 32768 -> 8192`, `log_stacking = 17` (inside tail)
            //  - Case 2: `cur_len = 65536 -> 32768 -> 8192`, `log_stacking = 8` (prefix_snapshot at sc_round=9)
            //  - Case 3: `cur_len = 65536 -> 32768 -> 8192`, `log_stacking = 7` (FIX_ROUNDS=2 snapshot)
            //  - Case 4: `cur_len = 65536 -> 32768 -> 8192`, `log_stacking = 5` (FIX_ROUNDS=1 snapshot)
            //  - Case 5: `cur_len = 32836 -> 16418 -> 4105` (non-pow2, non-mult-64/128 remainders!)
            //            with `log_stacking = 6` (intermediate round skipped by FIX_ROUNDS=2!)
            let cases: &[(usize, usize, &[usize])] = &[
                (19, 17, &[524_288, 262_144, 262_144]),
                (19, 8, &[524_288, 262_144, 262_144]),
                (19, 7, &[524_288, 262_144, 262_144]),
                (19, 5, &[524_288, 262_144, 262_144]),
                (19, 6, &[262_144, 131_072, 131_072, 1_088]),
            ];
            for &(max_log_row_count, log_stacking_height, col_row_counts) in cases {
                let total_rows: usize = col_row_counts.iter().sum();
                assert_eq!(total_rows % (1 << log_stacking_height), 0);
                let total_pairs = total_rows / 2;

                let dense_host: Vec<Felt> = (0..total_rows).map(|_| rng.gen()).collect();
                let mut col_index_host = Vec::with_capacity(total_pairs);
                let mut start_indices_host = Vec::with_capacity(col_row_counts.len() + 1);
                let mut col_heights_host = Vec::with_capacity(col_row_counts.len());
                let mut pair_cursor = 0u32;
                for (c, &rows) in col_row_counts.iter().enumerate() {
                    start_indices_host.push(pair_cursor);
                    let pairs = (rows / 2) as u32;
                    col_heights_host.push(pairs);
                    col_index_host.extend(std::iter::repeat_n(c as u32, pairs as usize));
                    pair_cursor += pairs;
                }
                start_indices_host.push(pair_cursor);

                let dense_dev =
                    DeviceBuffer::from_host_slice(&dense_host, &scope).unwrap().into_inner();
                let col_index_dev =
                    DeviceBuffer::from_host_slice(&col_index_host, &scope).unwrap().into_inner();
                let start_indices_dev = DeviceBuffer::from_host_slice(&start_indices_host, &scope)
                    .unwrap()
                    .into_inner();
                let col_heights_dev =
                    DeviceBuffer::from_host_slice(&col_heights_host, &scope).unwrap().into_inner();

                let trace_dense = TraceDenseData {
                    dense: dense_dev,
                    preprocessed_offset: 0,
                    preprocessed_cols: 0,
                    preprocessed_padding: 0,
                    main_padding: 0,
                    prep_padding_col_count: 0,
                    main_padding_col_count: 0,
                    prep_padding_heights: Vec::new(),
                    main_padding_heights: Vec::new(),
                    preprocessed_table_index: BTreeMap::new(),
                    main_table_index: BTreeMap::new(),
                };
                let jagged = JaggedTraceMle::new(
                    trace_dense,
                    col_index_dev,
                    start_indices_dev,
                    col_heights_dev,
                );

                let z_row: Point<Ext> = Point::rand(&mut rng, max_log_row_count as u32);
                let z_col: Point<Ext> =
                    Point::rand(&mut rng, col_row_counts.len().next_power_of_two().ilog2());

                let eq_z_row_host = partial_lagrange_host(&z_row.to_vec());
                let eq_z_col_host = partial_lagrange_host(&z_col.to_vec());

                let mut claim = Ext::zero();
                let mut idx = 0usize;
                for (c, &rows) in col_row_counts.iter().enumerate() {
                    for r in 0..rows {
                        claim +=
                            Ext::from_base(dense_host[idx]) * eq_z_col_host[c] * eq_z_row_host[r];
                        idx += 1;
                    }
                }

                let z_row_dev = DevicePoint::from_host(&z_row, &scope).unwrap();
                let z_col_dev = DevicePoint::from_host(&z_col, &scope).unwrap();

                // Reference round-by-round path (via RefChallenger, bypassing duplex chain).
                let eq_col_ref = z_col_dev.partial_lagrange();
                let eq_row_ref = z_row_dev.partial_lagrange();
                let poly_ref = generate_jagged_sumcheck_poly(&jagged, eq_col_ref, eq_row_ref)
                    .with_z_row(z_row.to_vec());
                let mut ch_ref = RefChallenger(TestGC::default_challenger());
                let (proof_ref, evals_ref, stacked_ref) =
                    jagged_sumcheck(poly_ref, &mut ch_ref, claim, log_stacking_height);

                // Optimized 2-round lookahead + on-device duplex chain.
                let eq_col_opt = z_col_dev.partial_lagrange();
                let eq_row_opt = z_row_dev.partial_lagrange();
                let poly_opt = generate_jagged_sumcheck_poly(&jagged, eq_col_opt, eq_row_opt)
                    .with_z_row(z_row.to_vec());
                let mut ch_opt = TestGC::default_challenger();
                let (proof_opt, evals_opt, stacked_opt) =
                    jagged_sumcheck(poly_opt, &mut ch_opt, claim, log_stacking_height);

                assert_eq!(proof_opt.univariate_polys, proof_ref.univariate_polys);
                assert_eq!(proof_opt.point_and_eval, proof_ref.point_and_eval);
                assert_eq!(evals_opt, evals_ref);
                assert_eq!(stacked_opt.to_host().unwrap(), stacked_ref.to_host().unwrap());
                assert_eq!(ch_opt.sample_ext_element::<Ext>(), ch_ref.sample_ext_element::<Ext>());
            }
        })
        .unwrap();
    }
}
