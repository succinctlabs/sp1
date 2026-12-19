//! Gkr is composed of rounds. Each round corresponds to a layer. Each round is a sumcheck.
//! For the first layer, the numerator is a base field element and the denominator over extension field elements, so it requires some special treatment.
use std::any::Any;
use std::sync::OnceLock;

use itertools::Itertools;
use slop_algebra::{
    interpolate_univariate_polynomial, AbstractExtensionField, AbstractField, Field,
    UnivariatePolynomial,
};
use slop_alloc::{Buffer, HasBackend};
use slop_challenger::{FieldChallenger, IopCtx};
use slop_multilinear::{Mle, Point};
use slop_sumcheck::PartialSumcheckProof;
use slop_tensor::Tensor;
use sp1_gpu_challenger::KoalaBearDuplexChallenger;
use sp1_gpu_cudart::DevicePoint;
use sp1_gpu_cudart::{
    args,
    sys::{
        kernels::{
            logup_gkr_first_sum_as_poly_circuit_layer as first_sum_as_poly_layer_circuit_layer_kernel,
            logup_gkr_fix_and_sum_circuit_layer as fix_and_sum_circuit_layer_kernel,
            logup_gkr_fix_and_sum_circuit_layer_dev_alpha_eq_smem as fix_and_sum_circuit_layer_dev_alpha_eq_smem_kernel,
            logup_gkr_fix_and_sum_first_layer as fix_and_sum_first_layer_kernel,
            logup_gkr_fix_and_sum_interactions_layer as fix_and_sum_interactions_layer_kernel,
            logup_gkr_fix_and_sum_last_circuit_layer as fix_and_sum_last_circuit_layer_kernel,
            logup_gkr_fix_last_variable_interactions_layer as fix_last_variable_interactions_layer_kernel,
            logup_gkr_fix_last_variable_last_circuit_layer as fix_last_row_last_circuit_layer_kernel,
            logup_gkr_fused_tail_from_state as fused_tail_from_state_kernel,
            logup_gkr_fused_tail_sumcheck_duplex as fused_tail_sumcheck_duplex_kernel,
            logup_gkr_step_two_round_duplex as step_two_round_duplex_kernel,
            logup_gkr_step_two_round_from_state_duplex as step_two_round_from_state_duplex_kernel,
            logup_gkr_step_univar_duplex as step_univar_duplex_kernel,
            logup_gkr_sum_as_poly_circuit_layer as sum_as_poly_circuit_layer_kernel,
            logup_gkr_sum_as_poly_first_layer as sum_as_poly_first_layer_kernel,
            logup_gkr_two_round_fix_and_sum_circuit_layer as two_round_fix_and_sum_circuit_layer_kernel,
            logup_gkr_two_round_fix_and_sum_circuit_layer_dev_alpha_eq_smem as two_round_fix_and_sum_circuit_layer_dev_alpha_eq_smem_kernel,
            logup_gkr_two_round_fix_and_sum_first_layer as two_round_fix_and_sum_first_layer_kernel,
            logup_gkr_two_round_fix_and_sum_first_layer_dev_alpha_eq_smem as two_round_fix_and_sum_first_layer_dev_alpha_eq_smem_kernel,
            logup_gkr_two_round_fix_and_sum_virtual_first_layer_dev_alpha_eq_smem as two_round_fix_and_sum_virtual_first_layer_dev_alpha_eq_smem_kernel,
            logup_gkr_two_round_fix_and_two_round_sum_circuit_layer_dev_alpha_eq_smem as two_round_fix_and_two_round_sum_circuit_layer_dev_alpha_eq_smem_kernel,
            logup_gkr_two_round_fix_and_two_round_sum_first_layer_dev_alpha_eq_smem as two_round_fix_and_two_round_sum_first_layer_dev_alpha_eq_smem_kernel,
            logup_gkr_two_round_fix_and_two_round_sum_virtual_first_layer_dev_alpha_eq_smem as two_round_fix_and_two_round_sum_virtual_first_layer_dev_alpha_eq_smem_kernel,
            logup_gkr_two_round_sum_circuit_layer as two_round_sum_circuit_layer_kernel,
            logup_gkr_two_round_sum_circuit_layer_eq_smem as two_round_sum_circuit_layer_eq_smem_kernel,
            logup_gkr_two_round_sum_first_layer as two_round_sum_first_layer_kernel,
            logup_gkr_two_round_sum_first_layer_eq_smem as two_round_sum_first_layer_eq_smem_kernel,
            logup_gkr_two_round_sum_virtual_first_layer_eq_smem as two_round_sum_virtual_first_layer_eq_smem_kernel,
        },
        runtime::KernelPtr,
    },
    DeviceBuffer, DeviceMle, DeviceTensor, TaskScope,
};

use crate::{
    layer::{JaggedGkrLayer, JaggedGkrLayerMutRaw, JaggedGkrLayerRaw},
    tracegen::{build_virtual_first_descs, can_use_virtual_first_layer},
    utils::{
        generate_test_data, jagged_gkr_layer_to_device, FirstLayerPolynomial, GkrInputData,
        GkrLayer, GkrTestData, LogupRoundPolynomial, PolynomialLayer,
    },
};
use rayon::prelude::*;
use slop_sumcheck::partially_verify_sumcheck_proof;
use sp1_gpu_utils::{
    fold_jagged_metadata_n_dev, DenseData, DenseDataMut, Ext, Felt, JaggedMle, JaggedMleMutRaw,
    JaggedMleRaw,
};

pub(crate) const LOGUP_FUSED_MAX_ROW_VARS: usize = 16;
pub(crate) const LOGUP_FUSED_MAX_INT_VARS: usize = 12;
pub(crate) const LOGUP_FUSED_MAX_TOTAL_VARS: usize = 28;
pub(crate) const LOGUP_FUSED_MAX_PAIRS: usize = 2560;
pub(crate) const LOGUP_EQ_MAX_ROW_VARS: usize = 24;
pub(crate) const LOGUP_ASYNC_MAX_TOTAL_VARS: usize = 36;
pub(crate) const LOGUP_FUSED_WORKSPACE_EXTS: usize =
    2 * (LOGUP_FUSED_MAX_PAIRS * 8) + 2 * (1 << LOGUP_FUSED_MAX_INT_VARS);
const MAX_GKR_REDUCE_BLOCKS_10: usize = 510;
const MAX_GKR_REDUCE_BLOCKS_3: usize = 510;
const ASYNC_PARTIALS_EXTS: usize = 10 * MAX_GKR_REDUCE_BLOCKS_10;

/// Exact 1-wave block cap for `__launch_bounds__(256, 2)` fused two-round fix+sum kernels
/// (124-128 regs/thread -> max 2 blocks/SM). Avoids the 50%-idle wave-2 tail from launching
/// `510` blocks (`3 * 170`) on a 2-block/SM kernel while cutting downstream partial reduction work.
#[inline]
fn max_gkr_blocks_2_per_sm() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let sm = sp1_gpu_cudart::cuda_sm_count().unwrap_or(170);
        (sm * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_10)
    })
}

/// Exact 1-wave block cap for `__launch_bounds__(256, 3)` sumcheck kernels (~79 regs/thread).
#[inline]
fn max_gkr_blocks_3_per_sm() -> usize {
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        let sm = sp1_gpu_cudart::cuda_sm_count().unwrap_or(170);
        (sm * 3).clamp(1, MAX_GKR_REDUCE_BLOCKS_10)
    })
}

fn fused_handoff_max_pairs() -> usize {
    static MAX_PAIRS: OnceLock<usize> = OnceLock::new();
    *MAX_PAIRS.get_or_init(|| {
        std::env::var("SP1_LOGUP_FUSED_MAX_PAIRS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, LOGUP_FUSED_MAX_PAIRS))
            .unwrap_or(512)
    })
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EqRowPointArgC {
    coords: [Ext; LOGUP_EQ_MAX_ROW_VARS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PackedDuplexState {
    sponge_state: [Felt; 16],
    input_buffer: [Felt; 8],
    output_buffer: [Felt; 8],
    in_len: u32,
    out_len: u32,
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
struct FusedDepthMetaC {
    col_idx: [*const u32; LOGUP_FUSED_MAX_ROW_VARS + 1],
    start_idx: [*const u32; LOGUP_FUSED_MAX_ROW_VARS + 1],
    heights: [u32; LOGUP_FUSED_MAX_ROW_VARS + 1],
    _pad: u32,
}

impl Default for FusedDepthMetaC {
    fn default() -> Self {
        Self {
            col_idx: [std::ptr::null(); LOGUP_FUSED_MAX_ROW_VARS + 1],
            start_idx: [std::ptr::null(); LOGUP_FUSED_MAX_ROW_VARS + 1],
            heights: [0; LOGUP_FUSED_MAX_ROW_VARS + 1],
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FusedPointArgC {
    coords: [Ext; LOGUP_FUSED_MAX_TOTAL_VARS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FusedTailOutputC {
    polys: [Ext; LOGUP_FUSED_MAX_TOTAL_VARS * 4],
    alphas: [Ext; LOGUP_FUSED_MAX_TOTAL_VARS],
    evals: [Ext; 4],
    final_claim: Ext,
    challenger: PackedDuplexState,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct AsyncGkrHeaderC {
    challenger: PackedDuplexState,
    _pad: [u32; 2],
    claim: Ext,
    eq_adjustment: Ext,
    padding_adjustment: Ext,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct AsyncGkrStateC {
    challenger: PackedDuplexState,
    _pad: [u32; 2],
    claim: Ext,
    eq_adjustment: Ext,
    padding_adjustment: Ext,
    cur_alpha: Ext,
    prev_alpha: Ext,
    evals: [Ext; 4],
    polys: [Ext; LOGUP_ASYNC_MAX_TOTAL_VARS * 4],
    alphas: [Ext; LOGUP_ASYNC_MAX_TOTAL_VARS],
}

const _: () = assert!(std::mem::size_of::<EqRowPointArgC>() == 384);
const _: () = assert!(std::mem::size_of::<PackedDuplexState>() == 136);
const _: () = assert!(std::mem::size_of::<FusedDepthMetaC>() == 344);
const _: () = assert!(std::mem::size_of::<AsyncGkrHeaderC>() == 192);
const _: () = assert!(std::mem::size_of::<AsyncGkrStateC>() == 3168);
const _: () = assert!(std::mem::offset_of!(AsyncGkrStateC, cur_alpha) % 16 == 0);
const _: () = assert!(std::mem::offset_of!(AsyncGkrStateC, prev_alpha) % 16 == 0);

pub(crate) struct CachedDepthMeta {
    pub col_index: Buffer<u32, TaskScope>,
    pub start_indices: Buffer<u32, TaskScope>,
    pub column_heights: Buffer<u32, TaskScope>,
    pub height: usize,
}

pub(crate) struct FusedTailWorkspace {
    pub scratch: Buffer<Ext, TaskScope>,
    pub output_bytes: Buffer<u8, TaskScope>,
    pub async_state: Buffer<u8, TaskScope>,
    pub partials: Buffer<Ext, TaskScope>,
    pub ping_a: Buffer<Ext, TaskScope>,
    pub ping_b: Buffer<Ext, TaskScope>,
}

impl FusedTailWorkspace {
    pub(crate) fn new(backend: &TaskScope) -> Self {
        let mut scratch =
            Buffer::<Ext, TaskScope>::with_capacity_in(LOGUP_FUSED_WORKSPACE_EXTS, backend.clone());
        let mut output_bytes = Buffer::<u8, TaskScope>::with_capacity_in(
            std::mem::size_of::<FusedTailOutputC>(),
            backend.clone(),
        );
        let mut async_state = Buffer::<u8, TaskScope>::with_capacity_in(
            std::mem::size_of::<AsyncGkrStateC>(),
            backend.clone(),
        );
        let mut partials =
            Buffer::<Ext, TaskScope>::with_capacity_in(ASYNC_PARTIALS_EXTS, backend.clone());
        let ping_a = Buffer::<Ext, TaskScope>::with_capacity_in(0, backend.clone());
        let ping_b = Buffer::<Ext, TaskScope>::with_capacity_in(0, backend.clone());
        unsafe {
            scratch.assume_init();
            output_bytes.assume_init();
            async_state.assume_init();
            partials.assume_init();
        }
        Self { scratch, output_bytes, async_state, partials, ping_a, ping_b }
    }
}

fn ensure_ext_buf(buf: &mut Buffer<Ext, TaskScope>, needed: usize, backend: &TaskScope) {
    if buf.len() < needed {
        let mut next = Buffer::<Ext, TaskScope>::with_capacity_in(needed, backend.clone());
        unsafe { next.assume_init() };
        *buf = next;
    }
}

fn can_handoff_fused_tail_async(
    cur_d: usize,
    k: usize,
    cur_height: usize,
    cached_meta: &[Option<CachedDepthMeta>],
) -> bool {
    if cur_d == 0 || cur_d > LOGUP_FUSED_MAX_ROW_VARS || k > LOGUP_FUSED_MAX_INT_VARS {
        return false;
    }
    if cur_d == 1 {
        (cur_height >> 1) <= (1 << LOGUP_FUSED_MAX_INT_VARS)
    } else {
        cached_meta[cur_d - 1].as_ref().is_some_and(|m| m.height <= fused_handoff_max_pairs())
    }
}

/// Zero-sync device-challenger async GKR sumcheck for any circuit or first layer with `d > 2`.
/// Uses SMEM-factored `eq_row` tables (zero global `eq_row` allocation/reads) and queues the
/// entire layer (two-round lookahead, two-round fold, middle circuit folds, and single-block
/// fused tail) back-to-back on the GPU stream, synchronizing only once at the end.
#[allow(clippy::too_many_arguments)]
fn try_prove_async_layer_duplex<D: DenseData<TaskScope>, C: FieldChallenger<Felt> + 'static>(
    backend: &TaskScope,
    raw_in: JaggedMleRaw<D, TaskScope>,
    in_height: usize,
    num_row_vars: u32,
    num_int_vars: u32,
    eq_int: *const Ext,
    lambda: Ext,
    claim: Ext,
    eq_adjustment: Ext,
    padding_adjustment: Ext,
    eval_point: &Point<Ext>,
    two_round_sum_eq_smem_kernel: unsafe extern "C" fn() -> KernelPtr,
    two_round_fix_and_sum_dev_eq_smem_kernel: unsafe extern "C" fn() -> KernelPtr,
    two_round_fix_and_two_round_sum_dev_eq_smem_kernel: unsafe extern "C" fn() -> KernelPtr,
    cached_meta: &[Option<CachedDepthMeta>],
    challenger: &mut C,
    ws: &mut FusedTailWorkspace,
) -> Option<(PartialSumcheckProof<Ext>, Vec<Ext>)> {
    let d = num_row_vars as usize;
    let k = num_int_vars as usize;
    let total_vars = d + k;
    if d <= 2
        || d > LOGUP_EQ_MAX_ROW_VARS
        || k > LOGUP_FUSED_MAX_INT_VARS
        || total_vars > LOGUP_ASYNC_MAX_TOTAL_VARS
        || padding_adjustment != Ext::one()
        || !(1..=(d - 2)).all(|depth| cached_meta.get(depth).is_some_and(Option::is_some))
    {
        return None;
    }
    let duplex = downcast_duplex_mut(challenger)?;

    const BLOCK_SIZE: usize = 256;
    let state_ptr = ws.async_state.as_mut_ptr() as *mut AsyncGkrStateC;
    let cur_alpha_ptr = unsafe { std::ptr::addr_of!((*state_ptr).cur_alpha) };
    let prev_alpha_ptr = unsafe { std::ptr::addr_of!((*state_ptr).prev_alpha) };

    let mut row_pt_arg = EqRowPointArgC { coords: [Ext::zero(); LOGUP_EQ_MAX_ROW_VARS] };
    for (dst, &src) in row_pt_arg.coords[..d].iter_mut().zip(eval_point.iter().skip(k).take(d)) {
        *dst = src;
    }

    let header = AsyncGkrHeaderC {
        challenger: PackedDuplexState::from_challenger(duplex),
        _pad: [0, 0],
        claim,
        eq_adjustment,
        padding_adjustment,
    };

    // 1. Two-round lookahead on input layer (rounds 0 & 1) with SMEM-factored eq_row.
    let num_quads = in_height >> 1;
    let grid_dim_10 = num_quads.div_ceil(64).clamp(1, max_gkr_blocks_3_per_sm());
    let z_y = eval_point[total_vars - 1];
    let z_x = eval_point[total_vars - 2];
    unsafe {
        let sum_args =
            args!(ws.partials.as_mut_ptr(), raw_in, row_pt_arg, (d - 2) as u32, eq_int, lambda);
        backend
            .launch_kernel(two_round_sum_eq_smem_kernel(), grid_dim_10, BLOCK_SIZE, &sum_args, 0)
            .unwrap();

        let step_args =
            args!(state_ptr, header, ws.partials.as_ptr(), grid_dim_10 as u32, z_y, z_x);
        backend
            .launch_kernel(step_two_round_duplex_kernel(), 1usize, 288usize, &step_args, 0)
            .unwrap();
    }

    // 2. Two-round fold from `raw_in` into `ping_a` (`d -> d - 2`), fused with either:
    //    - 2-round lookahead on `d - 2` (if `cur_d >= 3` and not ready for fused-tail handoff), or
    //    - 1-round lookahead on `d - 2` (ready to hand off to fused tail / depth-2 fallback).
    let cur_d = d - 2;
    let cur_meta_0 = cached_meta[cur_d].as_ref().unwrap();
    let cur_height = cur_meta_0.height;
    ensure_ext_buf(&mut ws.ping_a, cur_height * 8, backend);

    let two_pending =
        cur_d >= 3 && !can_handoff_fused_tail_async(cur_d, k, cur_height, cached_meta);
    let rounds_processed: usize;
    unsafe {
        if two_pending {
            let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                col_index: cur_meta_0.col_index.as_ptr() as *mut u32,
                start_indices: cur_meta_0.start_indices.as_ptr() as *mut u32,
                dense_data: JaggedGkrLayerMutRaw {
                    layer: ws.ping_a.as_mut_ptr(),
                    height: cur_height,
                },
            };
            let out_num_quads = cur_height >> 1;
            let grid_dim = out_num_quads.div_ceil(64).clamp(1, max_gkr_blocks_2_per_sm());
            let z_y2 = eval_point[cur_d + k - 1];
            let z_x2 = eval_point[cur_d + k - 2];
            let fix_args = args!(
                ws.partials.as_mut_ptr(),
                raw_in,
                output_raw,
                prev_alpha_ptr,
                cur_alpha_ptr,
                row_pt_arg,
                (cur_d - 2) as u32,
                eq_int,
                lambda
            );
            backend
                .launch_kernel(
                    two_round_fix_and_two_round_sum_dev_eq_smem_kernel(),
                    (grid_dim, 1, 1),
                    BLOCK_SIZE,
                    &fix_args,
                    0,
                )
                .unwrap();

            let step_args =
                args!(state_ptr, ws.partials.as_ptr(), grid_dim as u32, 2u32, z_y2, z_x2);
            backend
                .launch_kernel(
                    step_two_round_from_state_duplex_kernel(),
                    1usize,
                    288usize,
                    &step_args,
                    0,
                )
                .unwrap();
            rounds_processed = 4;
        } else {
            let grid_dim_3 = num_quads.div_ceil(BLOCK_SIZE).clamp(1, max_gkr_blocks_3_per_sm());
            let z_2 = eval_point[total_vars - 3];
            let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                col_index: std::ptr::null_mut(),
                start_indices: cur_meta_0.start_indices.as_ptr() as *mut u32,
                dense_data: JaggedGkrLayerMutRaw {
                    layer: ws.ping_a.as_mut_ptr(),
                    height: cur_height,
                },
            };
            let fix_args = args!(
                ws.partials.as_mut_ptr(),
                raw_in,
                output_raw,
                prev_alpha_ptr,
                cur_alpha_ptr,
                row_pt_arg,
                (cur_d - 1) as u32,
                eq_int,
                lambda
            );
            backend
                .launch_kernel(
                    two_round_fix_and_sum_dev_eq_smem_kernel(),
                    (grid_dim_3, 1, 1),
                    BLOCK_SIZE,
                    &fix_args,
                    0,
                )
                .unwrap();

            let step_args = args!(
                state_ptr,
                ws.partials.as_ptr(),
                grid_dim_3 as u32,
                2u32,
                z_2,
                0u32,
                Ext::zero()
            );
            backend
                .launch_kernel(step_univar_duplex_kernel(), 1usize, 96usize, &step_args, 0)
                .unwrap();
            rounds_processed = 3;
        }
    }

    finish_async_layer_duplex(
        AsyncFinishCtx {
            backend,
            cur_d,
            k,
            total_vars,
            cur_height,
            two_pending,
            rounds_processed,
            eq_int,
            lambda,
            claim,
            row_pt_arg,
            eval_point,
            cached_meta,
        },
        duplex,
        ws,
    )
}

struct AsyncFinishCtx<'a> {
    backend: &'a TaskScope,
    cur_d: usize,
    k: usize,
    total_vars: usize,
    cur_height: usize,
    two_pending: bool,
    rounds_processed: usize,
    eq_int: *const Ext,
    lambda: Ext,
    claim: Ext,
    row_pt_arg: EqRowPointArgC,
    eval_point: &'a Point<Ext>,
    cached_meta: &'a [Option<CachedDepthMeta>],
}

fn finish_async_layer_duplex(
    ctx: AsyncFinishCtx<'_>,
    duplex: &mut KoalaBearDuplexChallenger,
    ws: &mut FusedTailWorkspace,
) -> Option<(PartialSumcheckProof<Ext>, Vec<Ext>)> {
    const BLOCK_SIZE: usize = 256;
    let AsyncFinishCtx {
        backend,
        mut cur_d,
        k,
        total_vars,
        mut cur_height,
        mut two_pending,
        mut rounds_processed,
        eq_int,
        lambda,
        claim,
        row_pt_arg,
        eval_point,
        cached_meta,
    } = ctx;

    let state_ptr = ws.async_state.as_mut_ptr() as *mut AsyncGkrStateC;
    let cur_alpha_ptr = unsafe { std::ptr::addr_of!((*state_ptr).cur_alpha) };
    let prev_alpha_ptr = unsafe { std::ptr::addr_of!((*state_ptr).prev_alpha) };

    // 2b. Two-round folds on ping-pong `JaggedGkrLayer` buffers (`cur_d -> cur_d - 2`), never
    //     materializing intermediate odd depths until handoff to fused tail or depth < 3.
    let mut ping_is_a = true;
    while two_pending {
        let next_d = cur_d - 2;
        let cur_meta = cached_meta[cur_d].as_ref().unwrap();
        let nxt_meta = cached_meta[next_d].as_ref().unwrap();
        let next_height = nxt_meta.height;

        if ping_is_a {
            ensure_ext_buf(&mut ws.ping_b, next_height * 8, backend);
        } else {
            ensure_ext_buf(&mut ws.ping_a, next_height * 8, backend);
        }

        let (cur_layer_ptr, nxt_layer_ptr) = if ping_is_a {
            (ws.ping_a.as_ptr(), ws.ping_b.as_mut_ptr())
        } else {
            (ws.ping_b.as_ptr(), ws.ping_a.as_mut_ptr())
        };

        let continue_two =
            next_d >= 3 && !can_handoff_fused_tail_async(next_d, k, next_height, cached_meta);

        let input_raw = JaggedMleRaw::<JaggedGkrLayer, TaskScope> {
            col_index: cur_meta.col_index.as_ptr(),
            start_indices: cur_meta.start_indices.as_ptr(),
            dense_data: JaggedGkrLayerRaw { layer: cur_layer_ptr, height: cur_height },
        };

        unsafe {
            if continue_two {
                let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                    col_index: nxt_meta.col_index.as_ptr() as *mut u32,
                    start_indices: nxt_meta.start_indices.as_ptr() as *mut u32,
                    dense_data: JaggedGkrLayerMutRaw { layer: nxt_layer_ptr, height: next_height },
                };
                let out_num_quads = next_height >> 1;
                let grid_dim = out_num_quads.div_ceil(64).clamp(1, max_gkr_blocks_2_per_sm());
                let z_yn = eval_point[next_d + k - 1];
                let z_xn = eval_point[next_d + k - 2];
                let fix_args = args!(
                    ws.partials.as_mut_ptr(),
                    input_raw,
                    output_raw,
                    prev_alpha_ptr,
                    cur_alpha_ptr,
                    row_pt_arg,
                    (next_d - 2) as u32,
                    eq_int,
                    lambda
                );
                backend
                    .launch_kernel(
                        two_round_fix_and_two_round_sum_circuit_layer_dev_alpha_eq_smem_kernel(),
                        (grid_dim, 1, 1),
                        BLOCK_SIZE,
                        &fix_args,
                        0,
                    )
                    .unwrap();

                let step_args = args!(
                    state_ptr,
                    ws.partials.as_ptr(),
                    grid_dim as u32,
                    rounds_processed as u32,
                    z_yn,
                    z_xn
                );
                backend
                    .launch_kernel(
                        step_two_round_from_state_duplex_kernel(),
                        1usize,
                        288usize,
                        &step_args,
                        0,
                    )
                    .unwrap();
                rounds_processed += 2;
            } else {
                let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                    col_index: std::ptr::null_mut(),
                    start_indices: nxt_meta.start_indices.as_ptr() as *mut u32,
                    dense_data: JaggedGkrLayerMutRaw { layer: nxt_layer_ptr, height: next_height },
                };
                let in_num_quads = cur_height >> 1;
                let grid_dim =
                    in_num_quads.div_ceil(BLOCK_SIZE).clamp(1, max_gkr_blocks_3_per_sm());
                let z_cur = eval_point[next_d + k - 1];
                let fix_args = args!(
                    ws.partials.as_mut_ptr(),
                    input_raw,
                    output_raw,
                    prev_alpha_ptr,
                    cur_alpha_ptr,
                    row_pt_arg,
                    (next_d - 1) as u32,
                    eq_int,
                    lambda
                );
                backend
                    .launch_kernel(
                        two_round_fix_and_sum_circuit_layer_dev_alpha_eq_smem_kernel(),
                        (grid_dim, 1, 1),
                        BLOCK_SIZE,
                        &fix_args,
                        0,
                    )
                    .unwrap();

                let step_args = args!(
                    state_ptr,
                    ws.partials.as_ptr(),
                    grid_dim as u32,
                    rounds_processed as u32,
                    z_cur,
                    0u32,
                    Ext::zero()
                );
                backend
                    .launch_kernel(step_univar_duplex_kernel(), 1usize, 96usize, &step_args, 0)
                    .unwrap();
                rounds_processed += 1;
            }
        }

        ping_is_a = !ping_is_a;
        cur_d = next_d;
        cur_height = next_height;
        two_pending = continue_two;
    }

    // 3. Single-round folds (only reachable if `cur_d == 2` and still too large for fused tail).
    while cur_d >= 2 && !can_handoff_fused_tail_async(cur_d, k, cur_height, cached_meta) {
        let next_d = cur_d - 1;
        let next_height = cached_meta[next_d].as_ref().unwrap().height;

        if ping_is_a {
            ensure_ext_buf(&mut ws.ping_b, next_height * 8, backend);
        } else {
            ensure_ext_buf(&mut ws.ping_a, next_height * 8, backend);
        }

        let (cur_layer_ptr, nxt_layer_ptr) = if ping_is_a {
            (ws.ping_a.as_ptr(), ws.ping_b.as_mut_ptr())
        } else {
            (ws.ping_b.as_ptr(), ws.ping_a.as_mut_ptr())
        };

        let cur_meta = cached_meta[cur_d].as_ref().unwrap();
        let nxt_meta = cached_meta[next_d].as_ref().unwrap();
        let work = cur_height >> 1;
        let grid_dim = work.div_ceil(BLOCK_SIZE).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
        let z_prev = eval_point[cur_d + k - 1];
        let z_cur = eval_point[cur_d + k - 2];

        unsafe {
            let input_raw = JaggedMleRaw::<JaggedGkrLayer, TaskScope> {
                col_index: cur_meta.col_index.as_ptr(),
                start_indices: cur_meta.start_indices.as_ptr(),
                dense_data: JaggedGkrLayerRaw { layer: cur_layer_ptr, height: cur_height },
            };
            let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                col_index: std::ptr::null_mut(),
                start_indices: nxt_meta.start_indices.as_ptr() as *mut u32,
                dense_data: JaggedGkrLayerMutRaw { layer: nxt_layer_ptr, height: next_height },
            };
            let fix_args = args!(
                ws.partials.as_mut_ptr(),
                input_raw,
                output_raw,
                cur_alpha_ptr,
                row_pt_arg,
                (next_d - 1) as u32,
                eq_int,
                lambda
            );
            backend
                .launch_kernel(
                    fix_and_sum_circuit_layer_dev_alpha_eq_smem_kernel(),
                    (grid_dim, 1, 1),
                    BLOCK_SIZE,
                    &fix_args,
                    0,
                )
                .unwrap();

            let step_args = args!(
                state_ptr,
                ws.partials.as_ptr(),
                grid_dim as u32,
                rounds_processed as u32,
                z_cur,
                1u32,
                z_prev
            );
            backend
                .launch_kernel(step_univar_duplex_kernel(), 1usize, 96usize, &step_args, 0)
                .unwrap();
        }

        ping_is_a = !ping_is_a;
        cur_d = next_d;
        cur_height = next_height;
        rounds_processed += 1;
    }

    // 4. Single-block fused tail for all remaining row + interaction variables.
    debug_assert!(can_handoff_fused_tail_async(cur_d, k, cur_height, cached_meta));
    let rem_vars = cur_d + k;
    debug_assert!(rem_vars <= LOGUP_FUSED_MAX_TOTAL_VARS);

    let mut point_arg = FusedPointArgC { coords: [Ext::zero(); LOGUP_FUSED_MAX_TOTAL_VARS] };
    for (dst, &src) in point_arg.coords[..rem_vars].iter_mut().zip(eval_point.iter().take(rem_vars))
    {
        *dst = src;
    }

    let mut meta_c = FusedDepthMetaC::default();
    for (depth, m) in cached_meta.iter().enumerate().take(cur_d + 1).skip(1) {
        let m = m.as_ref().expect("cached GKR depth metadata missing");
        meta_c.col_idx[depth] = m.col_index.as_ptr();
        meta_c.start_idx[depth] = m.start_indices.as_ptr();
        meta_c.heights[depth] = m.height as u32;
    }

    let cur_layer_ptr = if ping_is_a { ws.ping_a.as_ptr() } else { ws.ping_b.as_ptr() };
    let cur_eq_ptr: *const Ext = std::ptr::null();

    unsafe {
        let tail_args = args!(
            cur_layer_ptr,
            cur_eq_ptr,
            eq_int,
            cur_height as u32,
            cur_d as u32,
            k as u32,
            lambda,
            point_arg,
            meta_c,
            rounds_processed as u32,
            ws.scratch.as_mut_ptr(),
            state_ptr
        );
        backend
            .launch_kernel(fused_tail_from_state_kernel(), 1usize, BLOCK_SIZE, &tail_args, 0)
            .unwrap();
    }

    // Single D2H sync for the entire layer sumcheck.
    let host_bytes: Vec<u8> = unsafe { ws.async_state.copy_into_host_vec() };
    let out: AsyncGkrStateC =
        unsafe { std::ptr::read_unaligned(host_bytes.as_ptr() as *const AsyncGkrStateC) };

    let mut univariate_poly_msgs = Vec::with_capacity(total_vars);
    let mut point = Vec::with_capacity(total_vars);
    for r in 0..total_vars {
        univariate_poly_msgs.push(UnivariatePolynomial::new(vec![
            out.polys[r * 4],
            out.polys[r * 4 + 1],
            out.polys[r * 4 + 2],
            out.polys[r * 4 + 3],
        ]));
        point.insert(0, out.alphas[r]);
    }
    out.challenger.write_back(duplex);

    Some((
        PartialSumcheckProof {
            univariate_polys: univariate_poly_msgs,
            claimed_sum: claim,
            point_and_eval: (point.into(), out.claim),
        },
        out.evals.to_vec(),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_prove_async_circuit_layer_duplex<C: FieldChallenger<Felt> + 'static>(
    layer: &ActiveCircuitLayer<'_>,
    eq_interaction: &DeviceMle<Ext>,
    lambda: Ext,
    claim: Ext,
    eval_point: &Point<Ext>,
    cached_meta: &[Option<CachedDepthMeta>],
    challenger: &mut C,
    ws: &mut FusedTailWorkspace,
) -> Option<(PartialSumcheckProof<Ext>, Vec<Ext>)> {
    try_prove_async_layer_duplex(
        layer.backend(),
        layer.as_raw(),
        layer.dense_data.height,
        layer.num_row_variables,
        layer.num_interaction_variables,
        eq_interaction.guts().as_ptr(),
        lambda,
        claim,
        Ext::one(),
        Ext::one(),
        eval_point,
        two_round_sum_circuit_layer_eq_smem_kernel,
        two_round_fix_and_sum_circuit_layer_dev_alpha_eq_smem_kernel,
        two_round_fix_and_two_round_sum_circuit_layer_dev_alpha_eq_smem_kernel,
        cached_meta,
        challenger,
        ws,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_prove_async_first_layer_duplex<C: FieldChallenger<Felt> + 'static>(
    layer: &crate::utils::FirstGkrLayer,
    eq_interaction: &DeviceMle<Ext>,
    lambda: Ext,
    claim: Ext,
    eval_point: &Point<Ext>,
    cached_meta: &[Option<CachedDepthMeta>],
    challenger: &mut C,
    ws: &mut FusedTailWorkspace,
) -> Option<(PartialSumcheckProof<Ext>, Vec<Ext>)> {
    try_prove_async_layer_duplex(
        layer.jagged_mle.backend(),
        layer.jagged_mle.as_raw(),
        layer.jagged_mle.dense_data.height,
        layer.num_row_variables,
        layer.num_interaction_variables,
        eq_interaction.guts().as_ptr(),
        lambda,
        claim,
        Ext::one(),
        Ext::one(),
        eval_point,
        two_round_sum_first_layer_eq_smem_kernel,
        two_round_fix_and_sum_first_layer_dev_alpha_eq_smem_kernel,
        two_round_fix_and_two_round_sum_first_layer_dev_alpha_eq_smem_kernel,
        cached_meta,
        challenger,
        ws,
    )
}

/// Zero-sync device-challenger async GKR sumcheck for `FirstLayer` computed virtually on-the-fly
/// from the L2-cached main and preprocessed traces (zero FirstLayer DRAM allocation/reads/writes).
pub(crate) fn try_prove_async_virtual_first_layer_duplex<C: FieldChallenger<Felt> + 'static>(
    input_data: &GkrInputData<'_>,
    eval_point: &Point<Ext>,
    numerator_eval: Ext,
    denominator_eval: Ext,
    cached_meta: &[Option<CachedDepthMeta>],
    challenger: &mut C,
    ws: &mut FusedTailWorkspace,
) -> Option<(PartialSumcheckProof<Ext>, Vec<Ext>)> {
    if !can_use_virtual_first_layer(input_data) {
        return None;
    }
    let d = (input_data.num_row_variables - 1) as usize;
    let (mut sum_descs, total_sum_tiles, num_interactions) =
        build_virtual_first_descs(input_data, false);
    if num_interactions == 0 || total_sum_tiles == 0 || sum_descs.is_empty() {
        return None;
    }
    let k = num_interactions.next_power_of_two().ilog2() as usize;
    let total_vars = d + k;
    if d <= 2
        || d > LOGUP_EQ_MAX_ROW_VARS
        || k > LOGUP_FUSED_MAX_INT_VARS
        || total_vars > LOGUP_ASYNC_MAX_TOTAL_VARS
        || !(1..=(d - 2)).all(|depth| cached_meta.get(depth).is_some_and(Option::is_some))
    {
        return None;
    }
    let duplex = downcast_duplex_mut(challenger)?;

    let (fix_descs, total_fix_tiles, _) = build_virtual_first_descs(input_data, true);
    if total_fix_tiles == 0 || fix_descs.len() != sum_descs.len() {
        return None;
    }

    // All preconditions verified: safe to sample `lambda` from `duplex`.
    let lambda = duplex.sample_ext_element::<Ext>();
    let claim = numerator_eval * lambda + denominator_eval;
    let backend = &input_data.backend;

    let (interaction_point, _) = eval_point.split_at(k);
    let interaction_point =
        DevicePoint::from_host(&interaction_point, backend).unwrap().into_inner();
    let eq_interaction = DevicePoint::new(interaction_point).partial_lagrange();
    let eq_int = eq_interaction.guts().as_ptr();

    let beta_dev = DevicePoint::from_host(&input_data.beta_seed, backend).unwrap().into_inner();
    let betas = DevicePoint::new(beta_dev).partial_lagrange();

    let num_chips = sum_descs.len() as u32;
    sum_descs.extend_from_slice(&fix_descs);
    let all_descs_dev = DeviceBuffer::from_host_slice(&sum_descs, backend).unwrap().into_inner();
    let sum_descs_ptr = all_descs_dev.as_ptr();
    let fix_descs_ptr = unsafe { all_descs_dev.as_ptr().add(num_chips as usize) };
    let mut work_counters_dev =
        DeviceBuffer::from_host_slice(&[0u32, 0u32], backend).unwrap().into_inner();
    let sum_counter_ptr = work_counters_dev.as_mut_ptr();
    let fix_counter_ptr = unsafe { work_counters_dev.as_mut_ptr().add(1) };

    const BLOCK_SIZE: usize = 256;
    let state_ptr = ws.async_state.as_mut_ptr() as *mut AsyncGkrStateC;
    let cur_alpha_ptr = unsafe { std::ptr::addr_of!((*state_ptr).cur_alpha) };
    let prev_alpha_ptr = unsafe { std::ptr::addr_of!((*state_ptr).prev_alpha) };

    let mut row_pt_arg = EqRowPointArgC { coords: [Ext::zero(); LOGUP_EQ_MAX_ROW_VARS] };
    for (dst, &src) in row_pt_arg.coords[..d].iter_mut().zip(eval_point.iter().skip(k).take(d)) {
        *dst = src;
    }

    let header = AsyncGkrHeaderC {
        challenger: PackedDuplexState::from_challenger(duplex),
        _pad: [0, 0],
        claim,
        eq_adjustment: Ext::one(),
        padding_adjustment: Ext::one(),
    };

    // 1. Virtual two-round lookahead on FirstLayer (rounds 0 & 1).
    let grid_dim_10 = (total_sum_tiles as usize).clamp(1, max_gkr_blocks_3_per_sm());
    let z_y = eval_point[total_vars - 1];
    let z_x = eval_point[total_vars - 2];
    unsafe {
        let sum_args = args!(
            ws.partials.as_mut_ptr(),
            sum_descs_ptr,
            num_chips,
            total_sum_tiles,
            sum_counter_ptr,
            input_data.alpha,
            betas.guts().as_ptr(),
            row_pt_arg,
            (d - 2) as u32,
            eq_int,
            lambda
        );
        backend
            .launch_kernel(
                two_round_sum_virtual_first_layer_eq_smem_kernel(),
                grid_dim_10,
                BLOCK_SIZE,
                &sum_args,
                0,
            )
            .unwrap();

        let step_args =
            args!(state_ptr, header, ws.partials.as_ptr(), grid_dim_10 as u32, z_y, z_x);
        backend
            .launch_kernel(step_two_round_duplex_kernel(), 1usize, 288usize, &step_args, 0)
            .unwrap();
    }

    // 2. Virtual two-round fold from traces into `ping_a` (`d -> d - 2`), fused with either
    //    2-round lookahead or 1-round lookahead on depth `d - 2`.
    let cur_d = d - 2;
    let cur_meta_0 = cached_meta[cur_d].as_ref().unwrap();
    let cur_height = cur_meta_0.height;
    ensure_ext_buf(&mut ws.ping_a, cur_height * 8, backend);

    let two_pending =
        cur_d >= 3 && !can_handoff_fused_tail_async(cur_d, k, cur_height, cached_meta);
    let rounds_processed: usize;
    unsafe {
        if two_pending {
            let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                col_index: cur_meta_0.col_index.as_ptr() as *mut u32,
                start_indices: cur_meta_0.start_indices.as_ptr() as *mut u32,
                dense_data: JaggedGkrLayerMutRaw {
                    layer: ws.ping_a.as_mut_ptr(),
                    height: cur_height,
                },
            };
            let grid_dim = (total_fix_tiles as usize).clamp(1, max_gkr_blocks_2_per_sm());
            let z_y2 = eval_point[cur_d + k - 1];
            let z_x2 = eval_point[cur_d + k - 2];
            let fix_args = args!(
                ws.partials.as_mut_ptr(),
                fix_descs_ptr,
                num_chips,
                total_fix_tiles,
                fix_counter_ptr,
                input_data.alpha,
                betas.guts().as_ptr(),
                output_raw,
                prev_alpha_ptr,
                cur_alpha_ptr,
                row_pt_arg,
                (cur_d - 2) as u32,
                eq_int,
                lambda
            );
            backend
                .launch_kernel(
                    two_round_fix_and_two_round_sum_virtual_first_layer_dev_alpha_eq_smem_kernel(),
                    (grid_dim, 1, 1),
                    BLOCK_SIZE,
                    &fix_args,
                    0,
                )
                .unwrap();

            let step_args =
                args!(state_ptr, ws.partials.as_ptr(), grid_dim as u32, 2u32, z_y2, z_x2);
            backend
                .launch_kernel(
                    step_two_round_from_state_duplex_kernel(),
                    1usize,
                    288usize,
                    &step_args,
                    0,
                )
                .unwrap();
            rounds_processed = 4;
        } else {
            let grid_dim_3 = (total_fix_tiles as usize).clamp(1, max_gkr_blocks_2_per_sm());
            let z_2 = eval_point[total_vars - 3];
            let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                col_index: std::ptr::null_mut(),
                start_indices: cur_meta_0.start_indices.as_ptr() as *mut u32,
                dense_data: JaggedGkrLayerMutRaw {
                    layer: ws.ping_a.as_mut_ptr(),
                    height: cur_height,
                },
            };
            let fix_args = args!(
                ws.partials.as_mut_ptr(),
                fix_descs_ptr,
                num_chips,
                total_fix_tiles,
                fix_counter_ptr,
                input_data.alpha,
                betas.guts().as_ptr(),
                output_raw,
                prev_alpha_ptr,
                cur_alpha_ptr,
                row_pt_arg,
                (cur_d - 1) as u32,
                eq_int,
                lambda
            );
            backend
                .launch_kernel(
                    two_round_fix_and_sum_virtual_first_layer_dev_alpha_eq_smem_kernel(),
                    (grid_dim_3, 1, 1),
                    BLOCK_SIZE,
                    &fix_args,
                    0,
                )
                .unwrap();

            let step_args = args!(
                state_ptr,
                ws.partials.as_ptr(),
                grid_dim_3 as u32,
                2u32,
                z_2,
                0u32,
                Ext::zero()
            );
            backend
                .launch_kernel(step_univar_duplex_kernel(), 1usize, 96usize, &step_args, 0)
                .unwrap();
            rounds_processed = 3;
        }
    }

    let res = finish_async_layer_duplex(
        AsyncFinishCtx {
            backend,
            cur_d,
            k,
            total_vars,
            cur_height,
            two_pending,
            rounds_processed,
            eq_int,
            lambda,
            claim,
            row_pt_arg,
            eval_point,
            cached_meta,
        },
        duplex,
        ws,
    );
    drop(work_counters_dev);
    drop(all_descs_dev);
    drop(betas);
    drop(eq_interaction);
    res
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_fused_tail_duplex(
    backend: &TaskScope,
    init_layer: *const Ext,
    init_eq_row: *const Ext,
    init_eq_int: *const Ext,
    init_height: usize,
    init_num_row_vars: u32,
    init_num_int_vars: u32,
    lambda: Ext,
    claim: Ext,
    eq_adjustment: Ext,
    padding_adjustment: Ext,
    pending_alpha: Option<Ext>,
    eval_point: &Point<Ext>,
    cached_meta: &[Option<CachedDepthMeta>],
    cur_depth_override: Option<(*const u32, *const u32, u32)>,
    challenger: &mut KoalaBearDuplexChallenger,
    ws: &mut FusedTailWorkspace,
    univariate_poly_msgs: &mut Vec<UnivariatePolynomial<Ext>>,
    point_out: &mut Vec<Ext>,
) -> (Ext, Vec<Ext>) {
    let total_vars = (init_num_row_vars + init_num_int_vars) as usize;
    debug_assert_eq!(eval_point.dimension(), total_vars);
    debug_assert!(total_vars <= LOGUP_FUSED_MAX_TOTAL_VARS);

    let mut point_arg = FusedPointArgC { coords: [Ext::zero(); LOGUP_FUSED_MAX_TOTAL_VARS] };
    for (i, &c) in eval_point.iter().enumerate() {
        point_arg.coords[i] = c;
    }

    let mut meta_c = FusedDepthMetaC::default();
    for (d, m) in cached_meta.iter().enumerate().take(init_num_row_vars as usize + 1).skip(1) {
        if d == init_num_row_vars as usize {
            if let Some((col_ptr, start_ptr, h)) = cur_depth_override {
                meta_c.col_idx[d] = col_ptr;
                meta_c.start_idx[d] = start_ptr;
                meta_c.heights[d] = h;
                continue;
            }
        }
        let m = m.as_ref().expect("cached GKR depth metadata missing");
        meta_c.col_idx[d] = m.col_index.as_ptr();
        meta_c.start_idx[d] = m.start_indices.as_ptr();
        meta_c.heights[d] = m.height as u32;
    }

    let packed_ch = PackedDuplexState::from_challenger(challenger);
    let has_pending: u32 = u32::from(pending_alpha.is_some());
    let pending_val = pending_alpha.unwrap_or_else(Ext::zero);
    let num_rounds = if pending_alpha.is_some() { total_vars - 1 } else { total_vars };

    unsafe {
        let out_ptr = ws.output_bytes.as_mut_ptr() as *mut FusedTailOutputC;
        let args = args!(
            init_layer,
            init_eq_row,
            init_eq_int,
            init_height as u32,
            init_num_row_vars,
            init_num_int_vars,
            lambda,
            claim,
            eq_adjustment,
            padding_adjustment,
            has_pending,
            pending_val,
            point_arg,
            meta_c,
            packed_ch,
            ws.scratch.as_mut_ptr(),
            out_ptr
        );
        backend
            .launch_kernel(fused_tail_sumcheck_duplex_kernel(), 1usize, 256usize, &args, 0)
            .unwrap();
    }

    let host_bytes: Vec<u8> = unsafe { ws.output_bytes.copy_into_host_vec() };
    let out: FusedTailOutputC =
        unsafe { std::ptr::read_unaligned(host_bytes.as_ptr() as *const FusedTailOutputC) };

    for r in 0..num_rounds {
        univariate_poly_msgs.push(UnivariatePolynomial::new(vec![
            out.polys[r * 4],
            out.polys[r * 4 + 1],
            out.polys[r * 4 + 2],
            out.polys[r * 4 + 3],
        ]));
        point_out.insert(0, out.alphas[r]);
    }
    out.challenger.write_back(challenger);
    (out.final_claim, out.evals.to_vec())
}

pub(crate) fn can_use_fused_fresh_layer(
    num_row_vars: u32,
    num_int_vars: u32,
    height: usize,
    cached_meta: &[Option<CachedDepthMeta>],
) -> bool {
    let d = num_row_vars as usize;
    let k = num_int_vars as usize;
    let max_pairs = if d > 2 { fused_handoff_max_pairs() } else { LOGUP_FUSED_MAX_PAIRS };
    if d == 0 || d > LOGUP_FUSED_MAX_ROW_VARS || k > LOGUP_FUSED_MAX_INT_VARS || height > max_pairs
    {
        return false;
    }
    (1..=d).all(|depth| cached_meta.get(depth).is_some_and(Option::is_some))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn try_prove_fused_fresh_layer<C: FieldChallenger<Felt> + 'static>(
    backend: &TaskScope,
    dense_data: &JaggedGkrLayer,
    num_row_vars: u32,
    num_int_vars: u32,
    eval_point: &Point<Ext>,
    lambda: Ext,
    claim: Ext,
    cached_meta: &[Option<CachedDepthMeta>],
    challenger: &mut C,
    ws: &mut FusedTailWorkspace,
) -> Option<(PartialSumcheckProof<Ext>, Vec<Ext>)> {
    if !can_use_fused_fresh_layer(num_row_vars, num_int_vars, dense_data.height, cached_meta) {
        return None;
    }
    let duplex = downcast_duplex_mut(challenger)?;
    let num_vars = (num_row_vars + num_int_vars) as usize;
    let mut univariate_poly_msgs = Vec::with_capacity(num_vars);
    let mut point = Vec::with_capacity(num_vars);
    let (final_claim, evals) = launch_fused_tail_duplex(
        backend,
        dense_data.layer.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        dense_data.height,
        num_row_vars,
        num_int_vars,
        lambda,
        claim,
        Ext::one(),
        Ext::one(),
        None,
        eval_point,
        cached_meta,
        None,
        duplex,
        ws,
        &mut univariate_poly_msgs,
        &mut point,
    );
    Some((
        PartialSumcheckProof {
            univariate_polys: univariate_poly_msgs,
            claimed_sum: claim,
            point_and_eval: (point.into(), final_claim),
        },
        evals,
    ))
}

pub(crate) fn downcast_duplex_mut<C: FieldChallenger<Felt> + 'static>(
    challenger: &mut C,
) -> Option<&mut KoalaBearDuplexChallenger> {
    (challenger as &mut dyn Any).downcast_mut::<KoalaBearDuplexChallenger>()
}

enum LayerMeta<'a> {
    Owned {
        col_index: Buffer<u32, TaskScope>,
        start_indices: Buffer<u32, TaskScope>,
        column_heights: Buffer<u32, TaskScope>,
    },
    Cached(&'a CachedDepthMeta),
}

impl<'a> LayerMeta<'a> {
    fn col_index_ptr(&self) -> *const u32 {
        match self {
            Self::Owned { col_index, .. } => col_index.as_ptr(),
            Self::Cached(m) => m.col_index.as_ptr(),
        }
    }

    fn start_indices_ptr(&self) -> *const u32 {
        match self {
            Self::Owned { start_indices, .. } => start_indices.as_ptr(),
            Self::Cached(m) => m.start_indices.as_ptr(),
        }
    }

    fn column_heights(&self) -> &Buffer<u32, TaskScope> {
        match self {
            Self::Owned { column_heights, .. } => column_heights,
            Self::Cached(m) => &m.column_heights,
        }
    }
}

pub(crate) struct ActiveCircuitLayer<'a> {
    pub(crate) dense_data: JaggedGkrLayer,
    meta: LayerMeta<'a>,
    pub(crate) num_row_variables: u32,
    pub(crate) num_interaction_variables: u32,
}

impl<'a> ActiveCircuitLayer<'a> {
    pub(crate) fn from_cached(
        dense_data: JaggedGkrLayer,
        meta: &'a CachedDepthMeta,
        num_row_variables: u32,
        num_interaction_variables: u32,
    ) -> Self {
        Self {
            dense_data,
            meta: LayerMeta::Cached(meta),
            num_row_variables,
            num_interaction_variables,
        }
    }

    fn from_gkr_layer(layer: GkrLayer) -> Self {
        let GkrLayer { jagged_mle, num_row_variables, num_interaction_variables } = layer;
        let JaggedMle { col_index, start_indices, column_heights, dense_data } = jagged_mle;
        Self {
            dense_data,
            meta: LayerMeta::Owned { col_index, start_indices, column_heights },
            num_row_variables,
            num_interaction_variables,
        }
    }

    fn as_raw(&self) -> JaggedMleRaw<JaggedGkrLayer, TaskScope> {
        JaggedMleRaw {
            col_index: self.meta.col_index_ptr(),
            start_indices: self.meta.start_indices_ptr(),
            dense_data: self.dense_data.as_ptr(),
        }
    }

    fn backend(&self) -> &TaskScope {
        self.dense_data.layer.backend()
    }
}

enum ActiveLayer<'a> {
    Circuit(ActiveCircuitLayer<'a>),
    Interactions(Tensor<Ext, TaskScope>),
}

pub(crate) struct ActiveRoundPoly<'a> {
    layer: ActiveLayer<'a>,
    eq_row: DeviceMle<Ext>,
    eq_interaction: DeviceMle<Ext>,
    lambda: Ext,
    point: Point<Ext>,
    eq_adjustment: Ext,
    padding_adjustment: Ext,
}

impl<'a> ActiveRoundPoly<'a> {
    pub(crate) fn new_circuit(
        layer: ActiveCircuitLayer<'a>,
        eq_row: DeviceMle<Ext>,
        eq_interaction: DeviceMle<Ext>,
        lambda: Ext,
        point: Point<Ext>,
    ) -> Self {
        Self {
            layer: ActiveLayer::Circuit(layer),
            eq_row,
            eq_interaction,
            lambda,
            point,
            eq_adjustment: Ext::one(),
            padding_adjustment: Ext::one(),
        }
    }

    fn from_logup_poly(poly: LogupRoundPolynomial) -> Self {
        let LogupRoundPolynomial {
            layer,
            eq_row,
            eq_interaction,
            lambda,
            point,
            eq_adjustment,
            padding_adjustment,
        } = poly;
        let layer = match layer {
            PolynomialLayer::CircuitLayer(c) => {
                ActiveLayer::Circuit(ActiveCircuitLayer::from_gkr_layer(c))
            }
            PolynomialLayer::InteractionsLayer(g) => ActiveLayer::Interactions(g),
        };
        Self { layer, eq_row, eq_interaction, lambda, point, eq_adjustment, padding_adjustment }
    }

    fn num_variables(&self) -> u32 {
        self.point.dimension() as u32
    }

    fn component_poly_evals(&self) -> Vec<Ext> {
        match &self.layer {
            ActiveLayer::Interactions(guts) => {
                debug_assert_eq!(guts.sizes(), [4, 1]);
                DeviceBuffer::from_raw(guts.as_buffer().clone()).to_host().unwrap().to_vec()
            }
            ActiveLayer::Circuit(_) => unreachable!(),
        }
    }
}

fn gkr_interpolator(z: Ext) -> impl Fn(Ext, Ext, Ext) -> UnivariatePolynomial<Ext> {
    let factored = z != Ext::zero() && z != Ext::one() && z.double() != Ext::one();
    let params = if factored {
        // g(t) = (a + bt) q(t). Share the inverse across a two-round grid's columns.
        let a = Ext::one() - z;
        let b = z.double() - Ext::one();
        let inverse = (z * a).inverse();
        [a, b, z * inverse, a * inverse]
    } else {
        let root = (Ext::one() - z) / (Ext::one() - z.double());
        [Ext::zero(), Ext::one(), Ext::two().inverse(), root]
    };
    move |y0: Ext, y1: Ext, yh: Ext| {
        if factored {
            let [a, b, inv_a, inv_z] = params;
            let q0 = y0 * inv_a;
            let q1 = y1 * inv_z;
            let qh = yh.double();
            let q2 = (q0 + q1 - qh.double()).double();
            let q_linear = q1 - q0 - q2;
            UnivariatePolynomial::new(vec![
                a * q0,
                a * q_linear + b * q0,
                a * q2 + b * q_linear,
                b * q2,
            ])
        } else {
            interpolate_univariate_polynomial(&params, &[y0, y1, yh, Ext::zero()])
        }
    }
}

fn interpolate_gkr(z: Ext, y0: Ext, y1: Ext, yh: Ext) -> UnivariatePolynomial<Ext> {
    gkr_interpolator(z)(y0, y1, yh)
}

fn reduce_gkr_evals(evals: Tensor<Ext, TaskScope>) -> Vec<Ext> {
    let rows = evals.sizes()[0];
    let cols = evals.sizes()[1];
    let host = DeviceTensor::from_raw(evals).to_host().unwrap();
    let slice = host.as_slice();
    if cols == 1 {
        slice.to_vec()
    } else {
        (0..rows).map(|r| slice[r * cols..(r + 1) * cols].iter().copied().sum()).collect()
    }
}

fn finalize_univariate_parts(
    point_last: Ext,
    eq_adjustment: Ext,
    padding_adjustment: Ext,
    univariate_evals: Tensor<Ext, TaskScope>,
    claim: Ext,
) -> UnivariatePolynomial<Ext> {
    let evals = reduce_gkr_evals(univariate_evals);
    let mut eval_zero: Ext = evals[0];
    let mut eval_half: Ext = evals[1];
    let eq_sum = evals[2];

    // Correct the evaluations by the sum of the eq polynomial, which accounts for the
    // contribution of padded row for the denominator expression
    // `\Sum_i eq * denominator_0 * denominator_1`.
    let eq_correction_term = padding_adjustment - eq_sum;
    // The evaluation at zero just gets the eq correction term.
    eval_zero += eq_correction_term * (Ext::one() - point_last);
    // The evaluation at 1/2 gets the eq correction term times 4, since the denominators
    // have a 1/2 in them for the rest of the evaluations (so we multiply by 2 twice).
    eval_half += eq_correction_term * Ext::from_canonical_u16(4);

    // Since the sumcheck polynomial is homogeneous of degree 3, we need to divide by
    // 8 = 2^3 to account for the evaluations at 1/2 to be double their true value.
    let eval_half = eval_half * Ext::from_canonical_u16(8).inverse();

    let eval_zero = eval_zero * eq_adjustment;
    let eval_half = eval_half * eq_adjustment;

    interpolate_gkr(point_last, eval_zero, claim - eval_zero, eval_half)
}

fn finalize_univariate_active(
    poly: &ActiveRoundPoly<'_>,
    univariate_evals: Tensor<Ext, TaskScope>,
    claim: Ext,
) -> UnivariatePolynomial<Ext> {
    finalize_univariate_parts(
        *poly.point.last().unwrap(),
        poly.eq_adjustment,
        poly.padding_adjustment,
        univariate_evals,
        claim,
    )
}

/// One pass over a circuit or leaf layer accumulating the two-round polynomial
/// `h(X, Y) = Σ_i eq·(λ·(n₀d₁ + n₁d₀) + d₀d₁)` on the grid `{0, 1, ½}²`, where `Y` is the
/// round-1 (last) row variable and `X` the round-2 variable.
#[allow(clippy::too_many_arguments)]
fn two_round_sum_as_poly_raw<D: DenseData<TaskScope>>(
    scope: &TaskScope,
    raw_mle: JaggedMleRaw<D, TaskScope>,
    height: usize,
    eq_row: &DeviceMle<Ext>,
    eq_interaction: &DeviceMle<Ext>,
    lambda: Ext,
    kernel: unsafe extern "C" fn() -> KernelPtr,
) -> [Ext; 10] {
    const BLOCK_SIZE: usize = 256;
    // Each iteration consumes one quad (two pairs).
    let num_quads = height >> 1;
    let grid_dim = num_quads.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_10);
    let mut output = Tensor::<Ext, TaskScope>::with_sizes_in([10, grid_dim], scope.clone());

    unsafe {
        output.assume_init();
        let args = args!(
            output.as_mut_ptr(),
            raw_mle,
            eq_row.guts().as_ptr(),
            eq_interaction.guts().as_ptr(),
            lambda
        );
        scope.launch_kernel(kernel(), grid_dim, BLOCK_SIZE, &args, 0).unwrap();
    }

    let evals = reduce_gkr_evals(output);
    evals.try_into().unwrap()
}

/// Derives the first two round messages from the two-round grid, mirroring
/// [`finalize_univariate`]'s corrections for each variable. The eq factor of each round's
/// variable vanishes at its root `b = (1−z)/(1−2z)`, so the grid row `h(·, b_Y)` and column
/// `h(b_X, ·)` are identically zero: round 1 interpolates the row sums `h(0, Y) + h(1, Y)`
/// over `[0, 1, ½, b_Y]`, and round 2 interpolates each grid column there and evaluates at
/// `α₁`, reproducing exactly the sums the skipped single-round kernel would have computed
/// over the `α₁`-folded layer. Returns `(α₁, α₂, g₂(α₂))`.
fn two_round_univariates<C: FieldChallenger<Felt>>(
    grid: [Ext; 10],
    z: (Ext, Ext),
    adjustments: (Ext, Ext),
    claim: Ext,
    challenger: &mut C,
    univariate_poly_msgs: &mut Vec<UnivariatePolynomial<Ext>>,
    point: &mut Vec<Ext>,
) -> (Ext, Ext, Ext) {
    let [h_0_0, h_0_1, h_0_half, h_1_0, h_1_half, h_half_0, h_half_1, h_half_half, eq_y0, eq_y1] =
        grid;
    let (z_y, z_x) = z;
    let (eq_adjustment, padding_adjustment) = adjustments;

    let inv_eight = Ext::from_canonical_u16(8).inverse();

    // Round 1: `g₁(Y) = h(0, Y) + h(1, Y)`, corrected by the eq mass of the virtual padded
    // rows (whose denominators are one) exactly as in `finalize_univariate`.
    let eq_correction = padding_adjustment - (eq_y0 + eq_y1);
    let eval_zero = (h_0_0 + h_1_0 + eq_correction * (Ext::one() - z_y)) * eq_adjustment;
    let eval_half = (h_0_half + h_1_half + eq_correction * Ext::from_canonical_u16(4))
        * inv_eight
        * eq_adjustment;
    let eval_one = claim - eval_zero;
    let interpolate_y = gkr_interpolator(z_y);
    let uni_poly = interpolate_y(eval_zero, eval_one, eval_half);
    let alpha_1 = process_univariate_polynomial(uni_poly, challenger, univariate_poly_msgs, point);
    let round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha_1);

    // Round 2: `g₂(X) = h(X, α₁)`. Every materialized summand of a grid column carries the
    // `Y`-eq factor, so the columns also vanish at `b_Y`. The `X = ½` column keeps its 2³
    // scale so the corrections below match `finalize_univariate` verbatim.
    let column_at_alpha_1 =
        |v_0: Ext, v_1: Ext, v_half: Ext| interpolate_y(v_0, v_1, v_half).eval_at_point(alpha_1);
    let folded_eval_zero = column_at_alpha_1(h_0_0, h_0_1, h_0_half * inv_eight);
    let folded_eval_half = column_at_alpha_1(h_half_0, h_half_1, h_half_half * inv_eight);

    // The state updates the skipped single round would have applied: the folded eq row's
    // mass over the materialized rows is the `α₁`-interpolation of the `Y = 0` / `Y = 1`
    // masses, and the padding adjustment picks up the `eq(z_y, α₁)` factor.
    let padding_adjustment =
        padding_adjustment * (z_y * alpha_1 + (Ext::one() - z_y) * (Ext::one() - alpha_1));
    let eq_sum = eq_y0 + alpha_1 * (eq_y1 - eq_y0);
    let eq_correction = padding_adjustment - eq_sum;
    let eval_zero = (folded_eval_zero + eq_correction * (Ext::one() - z_x)) * eq_adjustment;
    let eval_half =
        (folded_eval_half + eq_correction * Ext::from_canonical_u16(4)) * inv_eight * eq_adjustment;
    let eval_one = round_claim - eval_zero;
    let uni_poly = interpolate_gkr(z_x, eval_zero, eval_one, eval_half);
    let alpha_2 = process_univariate_polynomial(uni_poly, challenger, univariate_poly_msgs, point);
    let round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha_2);

    (alpha_1, alpha_2, round_claim)
}

/// Folds the first two sumcheck challenges into the layer in a single pass, materializing
/// the next circuit layer at a quarter of the input height (reusing cached metadata when
/// available), and accumulates the third-round univariate evaluations from the doubly-folded
/// values. `eq_row` must already be folded by both challenges.
#[allow(clippy::too_many_arguments)]
fn two_round_fix_and_sum_active<'a, D: DenseData<TaskScope>>(
    backend: &TaskScope,
    raw_in: JaggedMleRaw<D, TaskScope>,
    column_heights_in: &Buffer<u32, TaskScope>,
    height: usize,
    next_depth: usize,
    eq_row: &DeviceMle<Ext>,
    eq_interaction: &DeviceMle<Ext>,
    lambda: Ext,
    alphas: (Ext, Ext),
    kernel: unsafe extern "C" fn() -> KernelPtr,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
) -> (JaggedGkrLayer, LayerMeta<'a>, Tensor<Ext, TaskScope>) {
    let cached = cached_meta.get(next_depth).and_then(Option::as_ref);
    let (output_height, mut owned_col_index, mut owned_start_indices, owned_column_heights) =
        if let Some(meta) = cached {
            (meta.height, None, None, None)
        } else {
            let known_height = heights
                .get(next_depth)
                .copied()
                .flatten()
                .map(|h| u32::try_from(h).expect("GKR layer exceeds u32 height"));
            let (start_idx, col_heights, out_h) =
                fold_jagged_metadata_n_dev(column_heights_in, 2, known_height);
            let out_h = out_h as usize;
            let col_idx = Buffer::<u32, TaskScope>::with_capacity_in(out_h, backend.clone());
            (out_h, Some(col_idx), Some(start_idx), Some(col_heights))
        };

    // Create the doubly-folded dense layer.
    let output_layer: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([4, 1, output_height * 2], backend.clone());
    let mut output_dense = JaggedGkrLayer::new(output_layer, output_height);

    const BLOCK_SIZE: usize = 256;
    let num_quads = height >> 1;
    let grid_size_x = num_quads.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
    let grid_size = (grid_size_x, 1, 1);

    let mut univariate_evals =
        Tensor::<Ext, TaskScope>::with_sizes_in([3, grid_size_x], backend.clone());

    let (alpha_1, alpha_2) = alphas;
    unsafe {
        univariate_evals.assume_init();
        output_dense.assume_init();
        let (out_col_ptr, out_start_ptr) = if let Some(meta) = cached {
            (std::ptr::null_mut(), meta.start_indices.as_ptr() as *mut u32)
        } else {
            let ci = owned_col_index.as_mut().unwrap();
            ci.assume_init();
            (ci.as_mut_ptr(), owned_start_indices.as_mut().unwrap().as_mut_ptr())
        };
        let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
            col_index: out_col_ptr,
            start_indices: out_start_ptr,
            dense_data: output_dense.as_mut_ptr(),
        };
        let args = args!(
            univariate_evals.as_mut_ptr(),
            raw_in,
            output_raw,
            alpha_1,
            alpha_2,
            eq_row.guts().as_ptr(),
            eq_interaction.guts().as_ptr(),
            lambda
        );
        backend.launch_kernel(kernel(), grid_size, BLOCK_SIZE, &args, 0).unwrap();
    }

    let meta = if let Some(meta) = cached {
        LayerMeta::Cached(meta)
    } else {
        LayerMeta::Owned {
            col_index: owned_col_index.unwrap(),
            start_indices: owned_start_indices.unwrap(),
            column_heights: owned_column_heights.unwrap(),
        }
    };

    (output_dense, meta, univariate_evals)
}

// returns (round-3 univariate, next round polynomial)
fn two_round_fix_and_sum_circuit_active<'a>(
    poly: ActiveRoundPoly<'a>,
    alpha_1: Ext,
    alpha_2: Ext,
    claim: Ext,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
) -> (UnivariatePolynomial<Ext>, ActiveRoundPoly<'a>) {
    let ActiveRoundPoly {
        layer,
        eq_row,
        eq_interaction,
        lambda,
        mut point,
        eq_adjustment,
        padding_adjustment,
    } = poly;
    let ActiveLayer::Circuit(circuit) = layer else {
        unreachable!("the two-round lookahead only runs on circuit layers")
    };

    let z_y = point.remove_last_coordinate();
    let z_x = point.remove_last_coordinate();
    let padding_adjustment = padding_adjustment
        * (z_y * alpha_1 + (Ext::one() - z_y) * (Ext::one() - alpha_1))
        * (z_x * alpha_2 + (Ext::one() - z_x) * (Ext::one() - alpha_2));

    let eq_row = eq_row.fix_last_variable_constant_padding(alpha_1, Ext::zero());
    let eq_row = eq_row.fix_last_variable_constant_padding(alpha_2, Ext::zero());

    let next_depth = (circuit.num_row_variables - 2) as usize;
    let (output_dense, output_meta, univariate_evals) = two_round_fix_and_sum_active(
        circuit.backend(),
        circuit.as_raw(),
        circuit.meta.column_heights(),
        circuit.dense_data.height,
        next_depth,
        &eq_row,
        &eq_interaction,
        lambda,
        (alpha_1, alpha_2),
        two_round_fix_and_sum_circuit_layer_kernel,
        heights,
        cached_meta,
    );

    let output_layer = ActiveCircuitLayer {
        dense_data: output_dense,
        meta: output_meta,
        num_row_variables: circuit.num_row_variables - 2,
        num_interaction_variables: circuit.num_interaction_variables,
    };

    let poly = ActiveRoundPoly {
        layer: ActiveLayer::Circuit(output_layer),
        eq_row,
        eq_interaction,
        lambda,
        point,
        eq_adjustment,
        padding_adjustment,
    };

    let univariate = finalize_univariate_active(&poly, univariate_evals, claim);
    (univariate, poly)
}

// returns (round-3 univariate, next round polynomial)
fn two_round_fix_and_sum_first_active<'a>(
    poly: FirstLayerPolynomial,
    alpha_1: Ext,
    alpha_2: Ext,
    claim: Ext,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
) -> (UnivariatePolynomial<Ext>, ActiveRoundPoly<'a>) {
    let FirstLayerPolynomial { layer, eq_row, eq_interaction, lambda, mut point } = poly;

    let z_y = point.remove_last_coordinate();
    let z_x = point.remove_last_coordinate();
    let padding_adjustment = (z_y * alpha_1 + (Ext::one() - z_y) * (Ext::one() - alpha_1))
        * (z_x * alpha_2 + (Ext::one() - z_x) * (Ext::one() - alpha_2));

    let eq_row = eq_row.fix_last_variable_constant_padding(alpha_1, Ext::zero());
    let eq_row = eq_row.fix_last_variable_constant_padding(alpha_2, Ext::zero());

    let next_depth = (layer.num_row_variables - 2) as usize;
    let (output_dense, output_meta, univariate_evals) = two_round_fix_and_sum_active(
        layer.jagged_mle.backend(),
        layer.jagged_mle.as_raw(),
        layer.jagged_mle.column_heights(),
        layer.jagged_mle.dense_data.height,
        next_depth,
        &eq_row,
        &eq_interaction,
        lambda,
        (alpha_1, alpha_2),
        two_round_fix_and_sum_first_layer_kernel,
        heights,
        cached_meta,
    );

    let output_layer = ActiveCircuitLayer {
        dense_data: output_dense,
        meta: output_meta,
        num_row_variables: layer.num_row_variables - 2,
        num_interaction_variables: layer.num_interaction_variables,
    };

    let result_poly = ActiveRoundPoly {
        layer: ActiveLayer::Circuit(output_layer),
        eq_row,
        eq_interaction,
        lambda,
        point,
        eq_adjustment: Ext::one(),
        padding_adjustment,
    };

    let univariate = finalize_univariate_active(&result_poly, univariate_evals, claim);
    (univariate, result_poly)
}

/// Evaluates the first layer polynomial and eq polynomial at 0 and 1/2.
fn sum_as_poly_first_layer(poly: &FirstLayerPolynomial, claim: Ext) -> UnivariatePolynomial<Ext> {
    let circuit = &poly.layer.jagged_mle;
    let height = circuit.dense_data.height;
    let scope = circuit.backend();

    const BLOCK_SIZE: usize = 256;
    let grid_dim = height.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
    let mut output = Tensor::<Ext, TaskScope>::with_sizes_in([3, grid_dim], scope.clone());

    unsafe {
        output.assume_init();
        let args = args!(
            output.as_mut_ptr(),
            circuit.as_raw(),
            poly.eq_row.guts().as_ptr(),
            poly.eq_interaction.guts().as_ptr(),
            poly.lambda
        );
        scope
            .launch_kernel(sum_as_poly_first_layer_kernel(), grid_dim, BLOCK_SIZE, &args, 0)
            .unwrap();
    }
    finalize_univariate_parts(*poly.point.last().unwrap(), Ext::one(), Ext::one(), output, claim)
}

fn fix_last_variable_active<'a>(mut poly: ActiveRoundPoly<'a>, alpha: Ext) -> ActiveRoundPoly<'a> {
    let last_coordinate = poly.point.remove_last_coordinate();
    let padding_adjustment = poly.padding_adjustment
        * (last_coordinate * alpha + (Ext::one() - last_coordinate) * (Ext::one() - alpha));

    match &poly.layer {
        ActiveLayer::Interactions(guts) => {
            let height = guts.sizes()[1];
            let output_height = height.div_ceil(2);
            let backend = guts.backend();

            let mut output = Tensor::with_sizes_in([4, output_height], backend.clone());

            const BLOCK_SIZE: usize = 256;
            let grid_size_x = output_height.div_ceil(BLOCK_SIZE).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
            let grid_size = (grid_size_x, 1, 1);

            unsafe {
                let args = args!(guts.as_ptr(), output.as_mut_ptr(), alpha, height, output_height);
                output.assume_init();
                backend
                    .launch_kernel(
                        fix_last_variable_interactions_layer_kernel(),
                        grid_size,
                        BLOCK_SIZE,
                        &args,
                        0,
                    )
                    .unwrap();
            }

            let eq_interaction =
                poly.eq_interaction.fix_last_variable_constant_padding(alpha, Ext::zero());

            ActiveRoundPoly {
                layer: ActiveLayer::Interactions(output),
                eq_row: poly.eq_row,
                eq_interaction,
                lambda: poly.lambda,
                point: poly.point,
                eq_adjustment: poly.eq_adjustment,
                padding_adjustment,
            }
        }
        ActiveLayer::Circuit(circuit) => {
            let backend = circuit.backend();
            let height = circuit.dense_data.height;
            if circuit.num_row_variables == 1 {
                let height = height >> 1;
                let mut output: Tensor<Ext, TaskScope> =
                    Tensor::with_sizes_in([4, height], backend.clone());

                const BLOCK_SIZE: usize = 256;
                let grid_size_x = height.div_ceil(BLOCK_SIZE).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
                let grid_size = (grid_size_x, 1, 1);
                unsafe {
                    let args = args!(
                        circuit.dense_data.layer.as_ptr(),
                        alpha,
                        output.as_mut_ptr(),
                        height
                    );
                    output.assume_init();
                    backend
                        .launch_kernel(
                            fix_last_row_last_circuit_layer_kernel(),
                            grid_size,
                            BLOCK_SIZE,
                            &args,
                            0,
                        )
                        .unwrap();
                }
                let eq_row = poly.eq_row.fix_last_variable_constant_padding(alpha, Ext::zero());

                return ActiveRoundPoly {
                    layer: ActiveLayer::Interactions(output),
                    eq_row,
                    eq_interaction: poly.eq_interaction,
                    lambda: poly.lambda,
                    point: poly.point,
                    eq_adjustment: padding_adjustment,
                    padding_adjustment: Ext::one(),
                };
            }
            unreachable!();
        }
    }
}

fn fix_and_sum_first_active<'a>(
    mut poly: FirstLayerPolynomial,
    alpha: Ext,
    claim: Ext,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
) -> (UnivariatePolynomial<Ext>, ActiveRoundPoly<'a>) {
    let last_coordinate = poly.point.remove_last_coordinate();
    let padding_adjustment =
        last_coordinate * alpha + (Ext::one() - last_coordinate) * (Ext::one() - alpha);

    let backend = poly.layer.jagged_mle.backend();
    let height = poly.layer.jagged_mle.dense_data.height >> 1;
    let next_depth = (poly.layer.num_row_variables - 1) as usize;
    let cached = cached_meta.get(next_depth).and_then(Option::as_ref);

    let (output_height, mut owned_col_index, mut owned_start_indices, owned_column_heights) =
        if let Some(meta) = cached {
            (meta.height, None, None, None)
        } else {
            let known_height = heights
                .get(next_depth)
                .copied()
                .flatten()
                .map(|h| u32::try_from(h).expect("GKR layer exceeds u32 height"));
            let (start_idx, col_heights, out_h) =
                fold_jagged_metadata_n_dev(poly.layer.jagged_mle.column_heights(), 1, known_height);
            let out_h = out_h as usize;
            let col_idx = Buffer::<u32, TaskScope>::with_capacity_in(out_h, backend.clone());
            (out_h, Some(col_idx), Some(start_idx), Some(col_heights))
        };

    let output_layer: Tensor<Ext, TaskScope> =
        Tensor::with_sizes_in([4, 1, output_height * 2], backend.clone());
    let mut output_dense = JaggedGkrLayer::new(output_layer, output_height);

    let eq_row = poly.eq_row.fix_last_variable_constant_padding(alpha, Ext::zero());

    const BLOCK_SIZE: usize = 256;
    let grid_size_x = height.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
    let mut univariate_evals =
        Tensor::<Ext, TaskScope>::with_sizes_in([3, grid_size_x], backend.clone());
    let grid_size = (grid_size_x, 1, 1);

    unsafe {
        univariate_evals.assume_init();
        output_dense.assume_init();
        let (out_col_ptr, out_start_ptr) = if let Some(meta) = cached {
            (std::ptr::null_mut(), meta.start_indices.as_ptr() as *mut u32)
        } else {
            let ci = owned_col_index.as_mut().unwrap();
            ci.assume_init();
            (ci.as_mut_ptr(), owned_start_indices.as_mut().unwrap().as_mut_ptr())
        };
        let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
            col_index: out_col_ptr,
            start_indices: out_start_ptr,
            dense_data: output_dense.as_mut_ptr(),
        };
        let args = args!(
            univariate_evals.as_mut_ptr(),
            poly.layer.jagged_mle.as_raw(),
            output_raw,
            eq_row.guts().as_ptr(),
            poly.eq_interaction.guts().as_ptr(),
            poly.lambda,
            alpha
        );
        backend
            .launch_kernel(fix_and_sum_first_layer_kernel(), grid_size, BLOCK_SIZE, &args, 0)
            .unwrap();
    }

    let output_meta = if let Some(meta) = cached {
        LayerMeta::Cached(meta)
    } else {
        LayerMeta::Owned {
            col_index: owned_col_index.unwrap(),
            start_indices: owned_start_indices.unwrap(),
            column_heights: owned_column_heights.unwrap(),
        }
    };

    let output_layer = ActiveCircuitLayer {
        dense_data: output_dense,
        meta: output_meta,
        num_row_variables: poly.layer.num_row_variables - 1,
        num_interaction_variables: poly.layer.num_interaction_variables,
    };

    let result_poly = ActiveRoundPoly {
        layer: ActiveLayer::Circuit(output_layer),
        eq_row,
        eq_interaction: poly.eq_interaction,
        lambda: poly.lambda,
        point: poly.point,
        eq_adjustment: Ext::one(),
        padding_adjustment,
    };
    let univariate_evals = finalize_univariate_active(&result_poly, univariate_evals, claim);
    (univariate_evals, result_poly)
}

fn sum_as_poly_active(poly: &ActiveRoundPoly<'_>, claim: Ext) -> UnivariatePolynomial<Ext> {
    let univariate_evals = match &poly.layer {
        ActiveLayer::Circuit(circuit) => {
            let height = circuit.dense_data.height;
            let scope = circuit.backend();

            const BLOCK_SIZE: usize = 256;
            let is_first = poly.eq_row.guts().total_len() == 2;
            let work = if is_first { height >> 1 } else { height };
            let grid_dim = work.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
            let mut output = Tensor::<Ext, TaskScope>::with_sizes_in([3, grid_dim], scope.clone());
            unsafe {
                let kernel = if is_first {
                    first_sum_as_poly_layer_circuit_layer_kernel()
                } else {
                    sum_as_poly_circuit_layer_kernel()
                };
                output.assume_init();
                let args = args!(
                    output.as_mut_ptr(),
                    circuit.as_raw(),
                    poly.eq_row.guts().as_ptr(),
                    poly.eq_interaction.guts().as_ptr(),
                    poly.lambda
                );
                scope.launch_kernel(kernel, grid_dim, BLOCK_SIZE, &args, 0).unwrap();
            }
            output
        }
        ActiveLayer::Interactions(_guts) => {
            unreachable!("first sum_as_poly should always be circuit layer")
        }
    };

    finalize_univariate_active(poly, univariate_evals, claim)
}

// returns (next univariate, next round polynomial)
fn fix_and_sum_active<'a>(
    mut poly: ActiveRoundPoly<'a>,
    alpha: Ext,
    claim: Ext,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
) -> (UnivariatePolynomial<Ext>, ActiveRoundPoly<'a>) {
    let last_coordinate = poly.point.remove_last_coordinate();
    let padding_adjustment = poly.padding_adjustment
        * (last_coordinate * alpha + (Ext::one() - last_coordinate) * (Ext::one() - alpha));

    match &poly.layer {
        ActiveLayer::Interactions(guts) => {
            let eq_interaction =
                poly.eq_interaction.fix_last_variable_constant_padding(alpha, Ext::zero());
            let height = guts.sizes()[1];
            let output_height = height.div_ceil(2);
            let backend = guts.backend();

            let mut output = Tensor::with_sizes_in([4, output_height], backend.clone());

            const BLOCK_SIZE: usize = 256;
            let work = output_height.div_ceil(2);
            let grid_size_x = work.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
            let grid_size = (grid_size_x, 1, 1);
            let mut univariate_evals =
                Tensor::<Ext, TaskScope>::with_sizes_in([3, grid_size_x], backend.clone());

            unsafe {
                univariate_evals.assume_init();
                output.assume_init();
                let args = args!(
                    univariate_evals.as_mut_ptr(),
                    guts.as_ptr(),
                    output.as_mut_ptr(),
                    alpha,
                    height,
                    output_height,
                    eq_interaction.guts().as_ptr(),
                    poly.lambda
                );
                backend
                    .launch_kernel(
                        fix_and_sum_interactions_layer_kernel(),
                        grid_size,
                        BLOCK_SIZE,
                        &args,
                        0,
                    )
                    .unwrap();
            }

            let poly = ActiveRoundPoly {
                layer: ActiveLayer::Interactions(output),
                eq_row: poly.eq_row,
                eq_interaction,
                lambda: poly.lambda,
                point: poly.point,
                eq_adjustment: poly.eq_adjustment,
                padding_adjustment,
            };
            let univariate_evals = finalize_univariate_active(&poly, univariate_evals, claim);
            (univariate_evals, poly)
        }
        ActiveLayer::Circuit(circuit) => {
            let backend = circuit.backend();
            let height = circuit.dense_data.height;
            if circuit.num_row_variables == 1 {
                let height = height >> 1;
                let mut output: Tensor<Ext, TaskScope> =
                    Tensor::with_sizes_in([4, height], backend.clone());

                let eq_row = poly.eq_row.fix_last_variable_constant_padding(alpha, Ext::zero());

                const BLOCK_SIZE: usize = 256;
                let work = height.div_ceil(2);
                let grid_size_x = work.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
                let grid_size = (grid_size_x, 1, 1);
                let mut univariate_evals =
                    Tensor::<Ext, TaskScope>::with_sizes_in([3, grid_size_x], backend.clone());

                unsafe {
                    univariate_evals.assume_init();
                    output.assume_init();
                    let args = args!(
                        univariate_evals.as_mut_ptr(),
                        circuit.dense_data.as_ptr(),
                        alpha,
                        output.as_mut_ptr(),
                        poly.eq_interaction.guts().as_ptr(),
                        poly.lambda
                    );
                    backend
                        .launch_kernel(
                            fix_and_sum_last_circuit_layer_kernel(),
                            grid_size,
                            BLOCK_SIZE,
                            &args,
                            0,
                        )
                        .unwrap();
                }
                let poly = ActiveRoundPoly {
                    layer: ActiveLayer::Interactions(output),
                    eq_row,
                    eq_interaction: poly.eq_interaction,
                    lambda: poly.lambda,
                    point: poly.point,
                    eq_adjustment: padding_adjustment,
                    padding_adjustment: Ext::one(),
                };
                let univariate_evals = finalize_univariate_active(&poly, univariate_evals, claim);
                (univariate_evals, poly)
            } else {
                let eq_row = poly.eq_row.fix_last_variable_constant_padding(alpha, Ext::zero());
                let next_depth = (circuit.num_row_variables - 1) as usize;
                let cached = cached_meta.get(next_depth).and_then(Option::as_ref);

                let (
                    output_height,
                    mut owned_col_index,
                    mut owned_start_indices,
                    owned_column_heights,
                ) = if let Some(meta) = cached {
                    (meta.height, None, None, None)
                } else {
                    let known_height = heights
                        .get(next_depth)
                        .copied()
                        .flatten()
                        .map(|h| u32::try_from(h).expect("GKR layer exceeds u32 height"));
                    let (start_idx, col_heights, out_h) =
                        fold_jagged_metadata_n_dev(circuit.meta.column_heights(), 1, known_height);
                    let out_h = out_h as usize;
                    let col_idx =
                        Buffer::<u32, TaskScope>::with_capacity_in(out_h, backend.clone());
                    (out_h, Some(col_idx), Some(start_idx), Some(col_heights))
                };

                let output_layer: Tensor<Ext, TaskScope> =
                    Tensor::with_sizes_in([4, 1, output_height * 2], backend.clone());
                let mut output_dense = JaggedGkrLayer::new(output_layer, output_height);

                const BLOCK_SIZE: usize = 256;
                let work = height >> 1;
                let grid_size_x = work.div_ceil(BLOCK_SIZE * 2).clamp(1, MAX_GKR_REDUCE_BLOCKS_3);
                let grid_size = (grid_size_x, 1, 1);

                let mut univariate_evals =
                    Tensor::<Ext, TaskScope>::with_sizes_in([3, grid_size_x], backend.clone());

                unsafe {
                    univariate_evals.assume_init();
                    output_dense.assume_init();
                    let (out_col_ptr, out_start_ptr) = if let Some(meta) = cached {
                        (std::ptr::null_mut(), meta.start_indices.as_ptr() as *mut u32)
                    } else {
                        let ci = owned_col_index.as_mut().unwrap();
                        ci.assume_init();
                        (ci.as_mut_ptr(), owned_start_indices.as_mut().unwrap().as_mut_ptr())
                    };
                    let output_raw = JaggedMleMutRaw::<JaggedGkrLayer, TaskScope> {
                        col_index: out_col_ptr,
                        start_indices: out_start_ptr,
                        dense_data: output_dense.as_mut_ptr(),
                    };
                    let args = args!(
                        univariate_evals.as_mut_ptr(),
                        circuit.as_raw(),
                        output_raw,
                        alpha,
                        eq_row.guts().as_ptr(),
                        poly.eq_interaction.guts().as_ptr(),
                        poly.lambda
                    );
                    backend
                        .launch_kernel(
                            fix_and_sum_circuit_layer_kernel(),
                            grid_size,
                            BLOCK_SIZE,
                            &args,
                            0,
                        )
                        .unwrap();
                }

                let output_meta = if let Some(meta) = cached {
                    LayerMeta::Cached(meta)
                } else {
                    LayerMeta::Owned {
                        col_index: owned_col_index.unwrap(),
                        start_indices: owned_start_indices.unwrap(),
                        column_heights: owned_column_heights.unwrap(),
                    }
                };

                let output_layer = ActiveCircuitLayer {
                    dense_data: output_dense,
                    meta: output_meta,
                    num_row_variables: circuit.num_row_variables - 1,
                    num_interaction_variables: circuit.num_interaction_variables,
                };

                let poly = ActiveRoundPoly {
                    layer: ActiveLayer::Circuit(output_layer),
                    eq_row,
                    eq_interaction: poly.eq_interaction,
                    lambda: poly.lambda,
                    point: poly.point,
                    eq_adjustment: poly.eq_adjustment,
                    padding_adjustment,
                };

                let univariate = finalize_univariate_active(&poly, univariate_evals, claim);
                (univariate, poly)
            }
        }
    }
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

#[allow(clippy::too_many_arguments)]
fn try_handoff_fused_tail<C: FieldChallenger<Felt> + 'static>(
    poly: &ActiveRoundPoly<'_>,
    pending_alpha: Ext,
    round_claim: Ext,
    cached_meta: &[Option<CachedDepthMeta>],
    challenger: &mut C,
    ws: &mut FusedTailWorkspace,
    univariate_poly_msgs: &mut Vec<UnivariatePolynomial<Ext>>,
    point: &mut Vec<Ext>,
) -> Option<(Ext, Vec<Ext>)> {
    match &poly.layer {
        ActiveLayer::Circuit(c) => {
            let d = c.num_row_variables as usize;
            let k = c.num_interaction_variables as usize;
            if d == 0 || d > LOGUP_FUSED_MAX_ROW_VARS || k > LOGUP_FUSED_MAX_INT_VARS {
                return None;
            }
            if d == 1 {
                if (c.dense_data.height >> 1) > (1 << LOGUP_FUSED_MAX_INT_VARS) {
                    return None;
                }
            } else {
                if !(1..d).all(|depth| cached_meta.get(depth).is_some_and(Option::is_some)) {
                    return None;
                }
                if cached_meta[d - 1].as_ref().unwrap().height > fused_handoff_max_pairs() {
                    return None;
                }
            }
            let duplex = downcast_duplex_mut(challenger)?;
            let res = launch_fused_tail_duplex(
                c.backend(),
                c.dense_data.layer.as_ptr(),
                poly.eq_row.guts().as_ptr(),
                poly.eq_interaction.guts().as_ptr(),
                c.dense_data.height,
                c.num_row_variables,
                c.num_interaction_variables,
                poly.lambda,
                round_claim,
                poly.eq_adjustment,
                poly.padding_adjustment,
                Some(pending_alpha),
                &poly.point,
                cached_meta,
                Some((
                    c.meta.col_index_ptr(),
                    c.meta.start_indices_ptr(),
                    c.dense_data.height as u32,
                )),
                duplex,
                ws,
                univariate_poly_msgs,
                point,
            );
            Some(res)
        }
        ActiveLayer::Interactions(guts) => {
            let k = poly.point.dimension();
            let h = guts.sizes()[1];
            if k == 0
                || k > LOGUP_FUSED_MAX_INT_VARS
                || h.div_ceil(2) > (1 << LOGUP_FUSED_MAX_INT_VARS)
            {
                return None;
            }
            let duplex = downcast_duplex_mut(challenger)?;
            let res = launch_fused_tail_duplex(
                guts.backend(),
                guts.as_ptr(),
                std::ptr::null(),
                poly.eq_interaction.guts().as_ptr(),
                h,
                0,
                k as u32,
                poly.lambda,
                round_claim,
                poly.eq_adjustment,
                poly.padding_adjustment,
                Some(pending_alpha),
                &poly.point,
                cached_meta,
                None,
                duplex,
                ws,
                univariate_poly_msgs,
                point,
            );
            Some(res)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_active_round_loop<'a, C: FieldChallenger<Felt> + 'static>(
    mut poly: ActiveRoundPoly<'a>,
    initial_claim: Ext,
    mut round_claim: Ext,
    rounds_processed: usize,
    num_variables: usize,
    mut univariate_poly_msgs: Vec<UnivariatePolynomial<Ext>>,
    mut point: Vec<Ext>,
    challenger: &mut C,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
    mut fused_ws: Option<&mut FusedTailWorkspace>,
) -> (PartialSumcheckProof<Ext>, Vec<Ext>) {
    for _round in rounds_processed..num_variables {
        if let Some(ws) = fused_ws.as_deref_mut() {
            if let Some((final_claim, evals)) = try_handoff_fused_tail(
                &poly,
                point[0],
                round_claim,
                cached_meta,
                challenger,
                ws,
                &mut univariate_poly_msgs,
                &mut point,
            ) {
                return (
                    PartialSumcheckProof {
                        univariate_polys: univariate_poly_msgs,
                        claimed_sum: initial_claim,
                        point_and_eval: (point.into(), final_claim),
                    },
                    evals,
                );
            }
        }

        let (uni_poly, next_poly) =
            fix_and_sum_active(poly, point[0], round_claim, heights, cached_meta);
        poly = next_poly;

        let alpha = process_univariate_polynomial(
            uni_poly,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );
        round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha);
    }

    poly = fix_last_variable_active(poly, point[0]);

    let eval = univariate_poly_msgs.last().unwrap().eval_at_point(point[0]);
    let component_poly_evals = poly.component_poly_evals();

    (
        PartialSumcheckProof {
            univariate_polys: univariate_poly_msgs,
            claimed_sum: initial_claim,
            point_and_eval: (point.into(), eval),
        },
        component_poly_evals,
    )
}

pub fn first_round_sumcheck<C>(
    poly: FirstLayerPolynomial,
    challenger: &mut C,
    claim: Ext,
) -> (PartialSumcheckProof<Ext>, Vec<Ext>)
where
    C: FieldChallenger<Felt> + 'static,
{
    first_round_sumcheck_with_context(poly, challenger, claim, &[], &[], None)
}

pub(crate) fn first_round_sumcheck_with_context<C>(
    poly: FirstLayerPolynomial,
    challenger: &mut C,
    claim: Ext,
    heights: &[Option<usize>],
    cached_meta: &[Option<CachedDepthMeta>],
    mut fused_ws: Option<&mut FusedTailWorkspace>,
) -> (PartialSumcheckProof<Ext>, Vec<Ext>)
where
    C: FieldChallenger<Felt> + 'static,
{
    let num_variables = poly.num_variables();
    assert!(num_variables >= 1_u32);

    if let Some(ws) = fused_ws.as_deref_mut() {
        if let Some(res) = try_prove_async_layer_duplex(
            poly.layer.jagged_mle.backend(),
            poly.layer.jagged_mle.as_raw(),
            poly.layer.jagged_mle.dense_data.height,
            poly.layer.num_row_variables,
            poly.layer.num_interaction_variables,
            poly.eq_interaction.guts().as_ptr(),
            poly.lambda,
            claim,
            Ext::one(),
            Ext::one(),
            &poly.point,
            two_round_sum_first_layer_eq_smem_kernel,
            two_round_fix_and_sum_first_layer_dev_alpha_eq_smem_kernel,
            two_round_fix_and_two_round_sum_first_layer_dev_alpha_eq_smem_kernel,
            cached_meta,
            challenger,
            ws,
        ) {
            return res;
        }
    }

    let mut point = Vec::with_capacity(num_variables as usize);
    let mut univariate_poly_msgs: Vec<UnivariatePolynomial<Ext>> =
        Vec::with_capacity(num_variables as usize);

    let use_lookahead = poly.layer.num_row_variables > 2;

    if use_lookahead {
        let grid = two_round_sum_as_poly_raw(
            poly.layer.jagged_mle.backend(),
            poly.layer.jagged_mle.as_raw(),
            poly.layer.jagged_mle.dense_data.height,
            &poly.eq_row,
            &poly.eq_interaction,
            poly.lambda,
            two_round_sum_first_layer_kernel,
        );
        let mut last_coordinates = poly.point.iter().rev();
        let z_y = *last_coordinates.next().unwrap();
        let z_x = *last_coordinates.next().unwrap();
        let (alpha_1, alpha_2, claim_3) = two_round_univariates(
            grid,
            (z_y, z_x),
            (Ext::one(), Ext::one()),
            claim,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );
        let (uni_poly, next_poly) = two_round_fix_and_sum_first_active(
            poly,
            alpha_1,
            alpha_2,
            claim_3,
            heights,
            cached_meta,
        );
        let alpha = process_univariate_polynomial(
            uni_poly,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );
        let round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha);
        return finish_active_round_loop(
            next_poly,
            claim,
            round_claim,
            3,
            num_variables as usize,
            univariate_poly_msgs,
            point,
            challenger,
            heights,
            cached_meta,
            fused_ws,
        );
    }

    let uni_poly = sum_as_poly_first_layer(&poly, claim);
    let alpha =
        process_univariate_polynomial(uni_poly, challenger, &mut univariate_poly_msgs, &mut point);
    let round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(*point.first().unwrap());
    let (uni_poly, next_poly) =
        fix_and_sum_first_active(poly, alpha, round_claim, heights, cached_meta);
    let alpha =
        process_univariate_polynomial(uni_poly, challenger, &mut univariate_poly_msgs, &mut point);
    let round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha);
    finish_active_round_loop(
        next_poly,
        claim,
        round_claim,
        2,
        num_variables as usize,
        univariate_poly_msgs,
        point,
        challenger,
        heights,
        cached_meta,
        fused_ws,
    )
}

pub fn materialized_round_sumcheck<C: FieldChallenger<Felt> + 'static>(
    poly: LogupRoundPolynomial,
    challenger: &mut C,
    claim: Ext,
) -> (PartialSumcheckProof<Ext>, Vec<Ext>) {
    active_round_sumcheck_with_context(
        ActiveRoundPoly::from_logup_poly(poly),
        challenger,
        claim,
        &[],
        &[],
        None,
    )
}

pub(crate) fn active_round_sumcheck_with_context<'a, C: FieldChallenger<Felt> + 'static>(
    mut poly: ActiveRoundPoly<'a>,
    challenger: &mut C,
    claim: Ext,
    heights: &[Option<usize>],
    cached_meta: &'a [Option<CachedDepthMeta>],
    mut fused_ws: Option<&mut FusedTailWorkspace>,
) -> (PartialSumcheckProof<Ext>, Vec<Ext>) {
    let num_variables = poly.num_variables();
    assert!(num_variables >= 1_u32);

    if let (ActiveLayer::Circuit(circuit), Some(ws)) = (&poly.layer, fused_ws.as_deref_mut()) {
        if let Some(res) = try_prove_async_layer_duplex(
            circuit.backend(),
            circuit.as_raw(),
            circuit.dense_data.height,
            circuit.num_row_variables,
            circuit.num_interaction_variables,
            poly.eq_interaction.guts().as_ptr(),
            poly.lambda,
            claim,
            poly.eq_adjustment,
            poly.padding_adjustment,
            &poly.point,
            two_round_sum_circuit_layer_eq_smem_kernel,
            two_round_fix_and_sum_circuit_layer_dev_alpha_eq_smem_kernel,
            two_round_fix_and_two_round_sum_circuit_layer_dev_alpha_eq_smem_kernel,
            cached_meta,
            challenger,
            ws,
        ) {
            return res;
        }
    }

    let mut point = Vec::with_capacity(num_variables as usize);
    let mut univariate_poly_msgs = Vec::with_capacity(num_variables as usize);

    let use_lookahead = matches!(
        &poly.layer,
        ActiveLayer::Circuit(circuit) if circuit.num_row_variables > 2
    );

    if use_lookahead {
        let ActiveLayer::Circuit(circuit) = &poly.layer else { unreachable!() };
        let grid = two_round_sum_as_poly_raw(
            circuit.backend(),
            circuit.as_raw(),
            circuit.dense_data.height,
            &poly.eq_row,
            &poly.eq_interaction,
            poly.lambda,
            two_round_sum_circuit_layer_kernel,
        );
        let mut last_coordinates = poly.point.iter().rev();
        let z_y = *last_coordinates.next().unwrap();
        let z_x = *last_coordinates.next().unwrap();
        let (alpha_1, alpha_2, claim_3) = two_round_univariates(
            grid,
            (z_y, z_x),
            (poly.eq_adjustment, poly.padding_adjustment),
            claim,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );
        let (uni_poly, next_poly) = two_round_fix_and_sum_circuit_active(
            poly,
            alpha_1,
            alpha_2,
            claim_3,
            heights,
            cached_meta,
        );
        let alpha = process_univariate_polynomial(
            uni_poly,
            challenger,
            &mut univariate_poly_msgs,
            &mut point,
        );
        let round_claim = univariate_poly_msgs.last().unwrap().eval_at_point(alpha);
        return finish_active_round_loop(
            next_poly,
            claim,
            round_claim,
            3,
            num_variables as usize,
            univariate_poly_msgs,
            point,
            challenger,
            heights,
            cached_meta,
            fused_ws,
        );
    }

    let uni_poly = sum_as_poly_active(&poly, claim);
    let alpha =
        process_univariate_polynomial(uni_poly, challenger, &mut univariate_poly_msgs, &mut point);

    if num_variables == 1 {
        poly = fix_last_variable_active(poly, alpha);
        let eval = univariate_poly_msgs[0].eval_at_point(alpha);
        let component_poly_evals = poly.component_poly_evals();

        return (
            PartialSumcheckProof {
                univariate_polys: univariate_poly_msgs,
                claimed_sum: claim,
                point_and_eval: (point.into(), eval),
            },
            component_poly_evals,
        );
    }

    let round_claim = univariate_poly_msgs[0].eval_at_point(alpha);
    finish_active_round_loop(
        poly,
        claim,
        round_claim,
        1,
        num_variables as usize,
        univariate_poly_msgs,
        point,
        challenger,
        heights,
        cached_meta,
        fused_ws,
    )
}

pub fn bench_materialized_sumcheck<GC: IopCtx>(
    interaction_row_counts: Vec<u32>,
    rng: &mut impl rand::Rng,
    num_row_variables: Option<u32>,
) where
    GC::Challenger: FieldChallenger<Felt> + 'static,
{
    let get_challenger = move || GC::default_challenger();
    let now = std::time::Instant::now();

    let (layer, test_data) = generate_test_data(rng, interaction_row_counts, num_row_variables);

    println!("generate test data took {}s", now.elapsed().as_secs_f64());

    let GkrTestData { numerator_0, numerator_1, denominator_0, denominator_1 } = test_data;

    let GkrLayer { jagged_mle, num_interaction_variables, num_row_variables } = layer;

    println!("num_row_variables: {num_row_variables}");
    println!("num_interaction_variables: {num_interaction_variables}");
    let poly_point = Point::<Ext>::rand(rng, num_row_variables + num_interaction_variables);
    let (interaction_point, row_point) = poly_point.split_at(num_interaction_variables as usize);

    let lambda = rng.gen::<Ext>();

    sp1_gpu_cudart::run_sync_in_place(move |t| {
        let now = std::time::Instant::now();
        let jagged_mle = jagged_gkr_layer_to_device(jagged_mle, &t);

        let row_point = DevicePoint::from_host(&row_point, &t).unwrap().into_inner();
        let interaction_point =
            DevicePoint::from_host(&interaction_point, &t).unwrap().into_inner();

        let eq_row = DevicePoint::new(row_point).partial_lagrange();
        let eq_interaction = DevicePoint::new(interaction_point).partial_lagrange();

        println!("moving to device took {}s", now.elapsed().as_secs_f64());

        let layer = GkrLayer { jagged_mle, num_interaction_variables, num_row_variables };

        let polynomial = LogupRoundPolynomial {
            layer: PolynomialLayer::CircuitLayer(layer),
            eq_row,
            eq_interaction,
            lambda,
            eq_adjustment: Ext::one(),
            padding_adjustment: Ext::one(),
            point: poly_point.clone(),
        };

        let host_eq = Mle::blocking_partial_lagrange(&poly_point);
        let now = std::time::Instant::now();
        let claim = numerator_0
            .guts()
            .as_slice()
            .par_iter()
            .zip_eq(numerator_1.guts().as_slice().par_iter())
            .zip_eq(denominator_0.guts().as_slice().par_iter())
            .zip_eq(denominator_1.guts().as_slice().par_iter())
            .zip_eq(host_eq.guts().as_slice().par_iter())
            .map(|((((n_0, n_1), d_0), d_1), eq)| {
                let numerator_eval = *n_0 * *d_1 + *n_1 * *d_0;
                let denominator_eval = *d_0 * *d_1;
                *eq * (numerator_eval * lambda + denominator_eval)
            })
            .sum::<Ext>();

        let mut challenger = get_challenger();
        t.synchronize_blocking().unwrap();
        println!(
            "time for claim on host is {}, now starting sumcheck",
            now.elapsed().as_secs_f64()
        );

        let poly = polynomial.clone();
        let now = std::time::Instant::now();
        let (mut proof, mut evals) = materialized_round_sumcheck(poly, &mut challenger, claim);
        println!("time for sumcheck: {}", now.elapsed().as_secs_f64());

        for _ in 0..2 {
            let poly = polynomial.clone();
            let now = std::time::Instant::now();
            t.synchronize_blocking().unwrap();
            let mut challenger = get_challenger();
            (proof, evals) = materialized_round_sumcheck(poly, &mut challenger, claim);
            println!("time for sumcheck: {}", now.elapsed().as_secs_f64());
        }

        let mut challenger = get_challenger();
        partially_verify_sumcheck_proof(
            &proof,
            &mut challenger,
            (num_row_variables + num_interaction_variables) as usize,
            3,
        )
        .unwrap();

        let (point, expected_final_eval) = proof.point_and_eval;

        // Assert that the point has the expected dimension.
        assert_eq!(point.dimension() as u32, num_row_variables + num_interaction_variables);

        // Calculate the expected evaluations at the point.
        let [n_0, n_1, d_0, d_1] = evals.try_into().unwrap();
        let eq_eval = Mle::full_lagrange_eval(&poly_point, &point);

        let expected_numerator_eval = n_0 * d_1 + n_1 * d_0;
        let expected_denominator_eval = d_0 * d_1;
        let eval = expected_numerator_eval * lambda + expected_denominator_eval;
        let final_eval = eq_eval * eval;

        // Assert that the final eval is correct.
        assert_eq!(final_eval, expected_final_eval);
    })
    .unwrap();
}

#[cfg(test)]
mod tests {
    use crate::utils::{generate_test_data, GkrTestData};
    use slop_multilinear::Point;
    use sp1_gpu_cudart::DevicePoint;
    use sp1_gpu_utils::TestGC;

    use super::*;

    use rand::{rngs::StdRng, Rng, SeedableRng as _};

    #[test]
    fn test_gkr_interpolation_matches_generic() {
        let mut rng = StdRng::seed_from_u64(17);
        for _ in 0..64 {
            let z: Ext = rng.gen();
            let [y0, y1, yh] = std::array::from_fn(|_| rng.gen::<Ext>());
            let root = (Ext::one() - z) / (Ext::one() - z.double());
            let expected = interpolate_univariate_polynomial(
                &[Ext::zero(), Ext::one(), Ext::two().inverse(), root],
                &[y0, y1, yh, Ext::zero()],
            );
            assert_eq!(interpolate_gkr(z, y0, y1, yh), expected);
        }
    }

    /// Since we don't ever *only* fix last variable on a normal circuit layer, this unit test does fix_and_sum with a dummy claim.q
    #[test]
    fn test_logup_round_polynomial_fix_last_variable() {
        let mut rng = StdRng::seed_from_u64(0);

        let interaction_row_counts: Vec<u32> =
            vec![(1 << 8) + 2, (1 << 10) + 2, 1 << 8, 1 << 6, 1 << 10, 1 << 8, (1 << 6) + 2];
        let (layer, test_data) = generate_test_data(&mut rng, interaction_row_counts, None);
        let GkrTestData { numerator_0, numerator_1, denominator_0, denominator_1 } = test_data;

        let GkrLayer { jagged_mle, num_interaction_variables, num_row_variables } = layer;

        let poly_point =
            Point::<Ext>::rand(&mut rng, num_row_variables + num_interaction_variables + 1);
        let (interaction_point, row_point) =
            poly_point.split_at(num_interaction_variables as usize);

        let random_point =
            Point::<Ext>::rand(&mut rng, num_row_variables + num_interaction_variables);

        let lambda = rng.gen::<Ext>();

        sp1_gpu_cudart::run_sync_in_place(move |t| {
            let jagged_mle = jagged_gkr_layer_to_device(jagged_mle, &t);

            let row_point = DevicePoint::from_host(&row_point, &t).unwrap().into_inner();
            let interaction_point =
                DevicePoint::from_host(&interaction_point, &t).unwrap().into_inner();

            let eq_row = DevicePoint::new(row_point).partial_lagrange();
            let eq_interaction = DevicePoint::new(interaction_point).partial_lagrange();

            let layer = GkrLayer { jagged_mle, num_interaction_variables, num_row_variables };

            let mut polynomial = ActiveRoundPoly::from_logup_poly(LogupRoundPolynomial {
                layer: PolynomialLayer::CircuitLayer(layer),
                eq_row,
                eq_interaction,
                lambda,
                eq_adjustment: Ext::one(),
                padding_adjustment: Ext::one(),
                point: poly_point,
            });

            // Get the expected evaluations using host-side computation
            let numerator_0_eval = numerator_0.eval_at(&random_point)[0];
            let numerator_1_eval = numerator_1.eval_at(&random_point)[0];
            let denominator_0_eval = denominator_0.eval_at(&random_point)[0];
            let denominator_1_eval = denominator_1.eval_at(&random_point)[0];

            for alpha in random_point.iter().rev() {
                let _uni_poly;
                (_uni_poly, polynomial) =
                    fix_and_sum_active(polynomial, *alpha, Ext::zero(), &[], &[]);
            }
            let component_poly_evals = polynomial.component_poly_evals();

            // Get the values from the sumcheck polynomial
            let [n_0, n_1, d_0, d_1] = component_poly_evals.try_into().unwrap();
            assert_eq!(numerator_0_eval, n_0);
            assert_eq!(numerator_1_eval, n_1);
            assert_eq!(denominator_0_eval, d_0);
            assert_eq!(denominator_1_eval, d_1);
        })
        .unwrap();
    }

    #[test]
    fn test_logup_round_sumcheck_polynomial() {
        let mut rng = StdRng::seed_from_u64(0);
        let interaction_row_counts: Vec<u32> = vec![92, 100, 278, 220, 82, 82];

        bench_materialized_sumcheck::<TestGC>(interaction_row_counts, &mut rng, None);
    }
}
