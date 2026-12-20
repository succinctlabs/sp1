use std::{
    any::{Any, TypeId},
    marker::PhantomData,
    sync::Arc,
};

use slop_algebra::{AbstractExtensionField, AbstractField, ExtensionField, Field, TwoAdicField};
use slop_alloc::{Buffer, HasBackend};
use slop_basefold::{BasefoldProof, FriConfig, BATCH_GRINDING_BITS};
use slop_basefold_prover::BasefoldProverError;
use slop_challenger::{CanObserve, CanSampleBits, FieldChallenger, IopCtx};
use slop_commit::Rounds;
use slop_merkle_tree::{MerkleTreeOpeningAndProof, MerkleTreeTcsProof};
use slop_multilinear::{partial_lagrange_blocking, Mle, MultilinearPcsChallenger, Point};
use slop_symmetric::CryptographicHasher;
use slop_tensor::{Tensor, TensorView};
use sp1_primitives::{SP1ExtensionField, SP1Field, SP1GlobalContext};

use sp1_gpu_challenger::KoalaBearDuplexChallenger;
use sp1_gpu_cudart::{
    args,
    sys::{
        basefold::{
            basefold_batch_fri_query_openings_and_paths_kernel,
            basefold_fri_compress_top_and_step_duplex_kernel, basefold_fri_step_duplex_kernel,
            basefold_fused_fri_tail_duplex_from_state_kernel,
            basefold_fused_fri_tail_duplex_kernel, batch_and_flatten_koala_bear_base_ext_kernel,
            batch_koala_bear_base_ext_kernel, batch_koala_bear_base_ext_kernel_flattened,
            dot_even_ext_koala_bear_kernel, eval_dft_query_subtrees_256_koala_bear_kernel,
            eval_dft_query_subtrees_32_koala_bear_kernel,
            eval_dft_query_subtrees_generic_koala_bear_kernel,
            flatten_to_base_koala_bear_base_ext_kernel, fold_leaves_final_koala_bear_kernel,
            fold_leaves_to_leaves_dev_beta_koala_bear_kernel,
            fold_leaves_to_leaves_koala_bear_kernel,
            fold_mle_eq_and_dot_even_dev_beta_koala_bear_kernel,
            fold_mle_eq_and_dot_even_koala_bear_kernel,
            fri_fold_and_hash_bottom5_dev_beta_128_kernel,
            fri_fold_and_hash_bottom5_dev_beta_256_kernel,
            fri_fold_and_hash_bottom5_dev_beta_64_kernel,
            fri_transpose_and_hash_bottom5_128_kernel, fri_transpose_and_hash_bottom5_256_kernel,
            fri_transpose_and_hash_bottom5_64_kernel,
            transpose_even_odd_koala_bear_base_ext_kernel,
        },
        runtime::{Dim3, KernelPtr},
    },
    DeviceBuffer, DevicePoint, DeviceTensor, TaskScope,
};
use sp1_gpu_merkle_tree::{
    CudaTcsProver, MerkleTree, Poseidon2SP1Field16CudaProver, SingleLayerMerkleTreeProverError,
    MERKLE_TRUNCATED_LEVELS, MIN_TRUNCATED_HEIGHT,
};
use sp1_gpu_utils::{Ext, Felt, JaggedTraceMle, TraceDenseData};

use crate::{
    encode_batch, CudaDftKoalaBear, CudaStackedPcsProverData, DeviceGrindingChallenger,
    GrindingPowCudaProver,
};

/// # Safety
///
pub unsafe trait MleBatchKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn batch_mle_kernel() -> KernelPtr;
}

/// # Safety
///
pub unsafe trait RsCodeWordBatchKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn batch_rs_codeword_kernel() -> KernelPtr;
}

/// # Safety
pub unsafe trait RsCodeWordTransposeKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn transpose_even_odd_kernel() -> KernelPtr;
}

/// # Safety
pub unsafe trait MleFlattenKernel<F: TwoAdicField, EF: ExtensionField<F>> {
    fn flatten_to_base_kernel() -> KernelPtr;
}

#[cfg(test)]
fn fold_codeword(codeword: &Tensor<Felt, TaskScope>, beta: Ext) -> Tensor<Felt, TaskScope> {
    use sp1_gpu_cudart::sys::basefold::fold_codeword_koala_bear_kernel;
    assert_eq!(codeword.sizes().len(), 2);
    assert_eq!(codeword.sizes()[0], 4);
    let input_height = codeword.sizes()[1];
    assert!(input_height >= 2 && input_height.is_power_of_two());
    let output_height = input_height / 2;
    let log_output_height = output_height.ilog2();
    let inverse_generator = Felt::two_adic_generator(input_height.ilog2() as usize).inverse();
    let half_beta = beta * Felt::two().inverse();
    let scope = codeword.backend();
    let mut output = Tensor::with_sizes_in([4, output_height], scope.clone());
    const BLOCK_SIZE: usize = 256;
    let args = args!(
        codeword.as_ptr(),
        output.as_mut_ptr(),
        half_beta,
        inverse_generator,
        log_output_height
    );
    unsafe {
        output.assume_init();
        scope
            .launch_kernel(
                fold_codeword_koala_bear_kernel(),
                output_height.div_ceil(BLOCK_SIZE),
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    }
    output
}

fn fold_leaves_to_leaves(leaves: &Tensor<Felt, TaskScope>, beta: Ext) -> Tensor<Felt, TaskScope> {
    assert_eq!(leaves.sizes().len(), 2);
    assert_eq!(leaves.sizes()[0], 8);
    let in_half_h = leaves.sizes()[1];
    assert!(in_half_h >= 2 && in_half_h.is_power_of_two());
    let out_half_h = in_half_h / 2;
    let log_in_half_h = in_half_h.ilog2();
    let half_beta = beta * Felt::two().inverse();
    let scope = leaves.backend();
    let mut output = Tensor::with_sizes_in([8, out_half_h], scope.clone());
    const BLOCK_SIZE: usize = 256;
    let args = args!(leaves.as_ptr(), output.as_mut_ptr(), half_beta, log_in_half_h);
    unsafe {
        output.assume_init();
        scope
            .launch_kernel(
                fold_leaves_to_leaves_koala_bear_kernel(),
                out_half_h.div_ceil(BLOCK_SIZE),
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    }
    output
}

fn fold_leaves_final(leaves: &Tensor<Felt, TaskScope>, beta: Ext) -> Ext {
    let in_half_h = leaves.sizes()[1] as u32;
    let half_beta = beta * Felt::two().inverse();
    let scope = leaves.backend();
    let mut out = Buffer::<Ext, TaskScope>::with_capacity_in(1, scope.clone());
    unsafe {
        out.assume_init();
        let args = args!(leaves.as_ptr(), out.as_mut_ptr(), half_beta, in_half_h);
        scope
            .launch_kernel(fold_leaves_final_koala_bear_kernel(), 1usize, 1usize, &args, 0)
            .unwrap();
        out.copy_into_host_vec()[0]
    }
}

fn enqueue_dot_even_ext(
    mle: &Tensor<Ext, TaskScope>,
    eq: &Tensor<Ext, TaskScope>,
) -> Buffer<Ext, TaskScope> {
    let half_height = eq.total_len();
    assert_eq!(mle.total_len(), half_height * 2);
    let scope = mle.backend();
    const BLOCK_SIZE: usize = 256;
    let grid_dim = half_height.div_ceil(BLOCK_SIZE * 4).clamp(1, 128);
    let mut block_sums = Buffer::<Ext, TaskScope>::with_capacity_in(grid_dim, scope.clone());
    unsafe {
        block_sums.assume_init();
        let args = args!(mle.as_ptr(), eq.as_ptr(), block_sums.as_mut_ptr(), half_height);
        scope
            .launch_kernel(dot_even_ext_koala_bear_kernel(), grid_dim, BLOCK_SIZE, &args, 0)
            .unwrap();
    }
    block_sums
}

fn enqueue_fold_mle_eq_and_dot_even(
    mle_in: &Tensor<Ext, TaskScope>,
    eq_in: &Tensor<Ext, TaskScope>,
    beta: Ext,
) -> (Tensor<Ext, TaskScope>, Tensor<Ext, TaskScope>, Buffer<Ext, TaskScope>) {
    let in_eq_len = eq_in.total_len();
    assert!(in_eq_len >= 2 && in_eq_len.is_power_of_two());
    let out_eq_len = in_eq_len / 2;
    let scope = mle_in.backend();
    let mut mle_out = Tensor::<Ext, TaskScope>::with_sizes_in([1, out_eq_len * 2], scope.clone());
    let mut eq_out = Tensor::<Ext, TaskScope>::with_sizes_in([1, out_eq_len], scope.clone());
    const BLOCK_SIZE: usize = 256;
    let grid_dim = out_eq_len.div_ceil(BLOCK_SIZE * 4).clamp(1, 128);
    let mut block_sums = Buffer::<Ext, TaskScope>::with_capacity_in(grid_dim, scope.clone());
    unsafe {
        mle_out.assume_init();
        eq_out.assume_init();
        block_sums.assume_init();
        let args = args!(
            mle_in.as_ptr(),
            eq_in.as_ptr(),
            mle_out.as_mut_ptr(),
            eq_out.as_mut_ptr(),
            block_sums.as_mut_ptr(),
            beta,
            out_eq_len
        );
        scope
            .launch_kernel(
                fold_mle_eq_and_dot_even_koala_bear_kernel(),
                grid_dim,
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    }
    (mle_out, eq_out, block_sums)
}

const FRI_TAIL_MAX_ROUNDS: usize = 12;
const FRI_TAIL_MAX_LEAVES_H: usize = 2048;
const FRI_TAIL_MAX_EQ_LEN: usize = 1024;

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
struct FriTailRoundBufs {
    leaves_ptrs: [*mut Felt; FRI_TAIL_MAX_ROUNDS],
    digests_ptrs: [*mut Felt; FRI_TAIL_MAX_ROUNDS],
    inv_last_coords: [Ext; FRI_TAIL_MAX_ROUNDS],
    meta_hashes: [[Felt; 8]; FRI_TAIL_MAX_ROUNDS],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FriTailOutput {
    uni_zero: [Ext; FRI_TAIL_MAX_ROUNDS],
    uni_one: [Ext; FRI_TAIL_MAX_ROUNDS],
    fri_commitments: [[Felt; 8]; FRI_TAIL_MAX_ROUNDS],
    raw_roots: [[Felt; 8]; FRI_TAIL_MAX_ROUNDS],
    final_poly: Ext,
    challenger: PackedDuplexState,
}

const _: () = assert!(std::mem::size_of::<PackedDuplexState>() == 136);
const _: () = assert!(std::mem::size_of::<FriTailRoundBufs>() == 768);
const _: () = assert!(std::mem::size_of::<FriTailOutput>() == 1304);

const FRI_ASYNC_MAX_ROUNDS: usize = 28;

#[repr(C)]
#[derive(Clone, Copy)]
struct FriMetaHash {
    h: [Felt; 8],
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct FriAsyncHeader {
    challenger: PackedDuplexState,
    _pad: [u32; 2],
    claim: Ext,
}

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct FriAsyncState {
    challenger: PackedDuplexState,
    _pad: [u32; 2],
    claim: Ext,
    cur_beta: Ext,
    cur_half_beta: Ext,
    final_poly: Ext,
    uni_zero: [Ext; FRI_ASYNC_MAX_ROUNDS],
    uni_one: [Ext; FRI_ASYNC_MAX_ROUNDS],
    fri_commitments: [[Felt; 8]; FRI_ASYNC_MAX_ROUNDS],
    raw_roots: [[Felt; 8]; FRI_ASYNC_MAX_ROUNDS],
}

const _: () = assert!(std::mem::size_of::<FriAsyncHeader>() == 160);
const _: () = assert!(std::mem::size_of::<FriAsyncState>() == 2896);
const _: () = assert!(std::mem::offset_of!(FriAsyncState, cur_beta) == 160);
const _: () = assert!(std::mem::offset_of!(FriAsyncState, cur_half_beta) == 176);
const _: () = assert!(std::mem::offset_of!(FriAsyncState, final_poly) == 192);

#[repr(C)]
#[derive(Clone, Copy)]
struct FriBatchQueryBufs {
    leaves_ptrs: [*const Felt; FRI_ASYNC_MAX_ROUNDS],
    digests_ptrs: [*const [Felt; 8]; FRI_ASYNC_MAX_ROUNDS],
    heights: [u32; FRI_ASYNC_MAX_ROUNDS],
    stored_heights: [u32; FRI_ASYNC_MAX_ROUNDS],
    openings_offsets: [u32; FRI_ASYNC_MAX_ROUNDS],
    paths_offsets: [u32; FRI_ASYNC_MAX_ROUNDS],
}

const _: () = assert!(std::mem::size_of::<FriBatchQueryBufs>() == 896);

fn launch_fri_transpose_and_hash_bottom5<D: Copy + Send + Sync + 'static>(
    codeword_batch: &Tensor<Felt, TaskScope>,
    out_half_h: usize,
) -> (Tensor<Felt, TaskScope>, MerkleTree<D, TaskScope>) {
    let scope = codeword_batch.backend();
    let out_log_h = out_half_h.ilog2() as usize;
    let stored_height = out_log_h - MERKLE_TRUNCATED_LEVELS;
    let mut leaves = Tensor::<Felt, TaskScope>::with_sizes_in([8, out_half_h], scope.clone());
    let mut tree = MerkleTree::<D, TaskScope>::uninit_truncated(
        out_log_h,
        stored_height,
        scope.clone(),
    );
    unsafe {
        leaves.assume_init();
        tree.assume_init();
        let (kernel, block_dim, grid_dim, smem_bytes) = if out_log_h <= 15 {
            (
                fri_transpose_and_hash_bottom5_64_kernel(),
                64usize,
                (1usize << stored_height) / 2,
                0usize,
            )
        } else if out_log_h <= 18 {
            let warps_per_block = 2usize;
            (
                fri_transpose_and_hash_bottom5_128_kernel(),
                32usize * warps_per_block,
                (1usize << stored_height) / (4usize * warps_per_block),
                2048usize * warps_per_block,
            )
        } else {
            let warps_per_block = 4usize;
            (
                fri_transpose_and_hash_bottom5_256_kernel(),
                32usize * warps_per_block,
                (1usize << stored_height) / (8usize * warps_per_block),
                3072usize * warps_per_block,
            )
        };
        let args = args!(
            codeword_batch.as_ptr(),
            leaves.as_mut_ptr(),
            tree.digests.as_mut_ptr(),
            out_log_h
        );
        scope.launch_kernel(kernel, grid_dim, block_dim, &args, smem_bytes).unwrap();
    }
    (leaves, tree)
}

fn launch_fri_fold_and_hash_bottom5_dev_beta<D: Copy + Send + Sync + 'static>(
    leaves_in: &Tensor<Felt, TaskScope>,
    half_beta_ptr: *const Ext,
) -> (Tensor<Felt, TaskScope>, MerkleTree<D, TaskScope>) {
    let scope = leaves_in.backend();
    let in_half_h = leaves_in.sizes()[1];
    let log_in_half_h = in_half_h.ilog2();
    let out_half_h = in_half_h / 2;
    let out_log_h = (log_in_half_h - 1) as usize;
    let stored_height = out_log_h - MERKLE_TRUNCATED_LEVELS;
    let mut leaves_out = Tensor::<Felt, TaskScope>::with_sizes_in([8, out_half_h], scope.clone());
    let mut tree = MerkleTree::<D, TaskScope>::uninit_truncated(
        out_log_h,
        stored_height,
        scope.clone(),
    );
    unsafe {
        leaves_out.assume_init();
        tree.assume_init();
        let (kernel, block_dim, grid_dim, smem_bytes) = if out_log_h <= 15 {
            (
                fri_fold_and_hash_bottom5_dev_beta_64_kernel(),
                64usize,
                (1usize << stored_height) / 2,
                0usize,
            )
        } else if out_log_h <= 18 {
            let warps_per_block = 2usize;
            (
                fri_fold_and_hash_bottom5_dev_beta_128_kernel(),
                32usize * warps_per_block,
                (1usize << stored_height) / (4usize * warps_per_block),
                2048usize * warps_per_block,
            )
        } else {
            let warps_per_block = 4usize;
            (
                fri_fold_and_hash_bottom5_dev_beta_256_kernel(),
                32usize * warps_per_block,
                (1usize << stored_height) / (8usize * warps_per_block),
                3072usize * warps_per_block,
            )
        };
        let args = args!(
            leaves_in.as_ptr(),
            leaves_out.as_mut_ptr(),
            tree.digests.as_mut_ptr(),
            half_beta_ptr,
            log_in_half_h
        );
        scope.launch_kernel(kernel, grid_dim, block_dim, &args, smem_bytes).unwrap();
    }
    (leaves_out, tree)
}

fn enqueue_dot_even_ext_into(
    mle: &Tensor<Ext, TaskScope>,
    eq: &Tensor<Ext, TaskScope>,
    block_sums: &mut Buffer<Ext, TaskScope>,
) -> usize {
    let half_height = eq.total_len();
    assert_eq!(mle.total_len(), half_height * 2);
    let scope = mle.backend();
    const BLOCK_SIZE: usize = 256;
    let grid_dim = half_height.div_ceil(BLOCK_SIZE * 4).clamp(1, 128);
    debug_assert!(block_sums.len() >= grid_dim);
    unsafe {
        let args = args!(mle.as_ptr(), eq.as_ptr(), block_sums.as_mut_ptr(), half_height);
        scope
            .launch_kernel(dot_even_ext_koala_bear_kernel(), grid_dim, BLOCK_SIZE, &args, 0)
            .unwrap();
    }
    grid_dim
}

fn enqueue_fold_mle_eq_and_dot_even_dev_beta_into(
    mle_in: &Tensor<Ext, TaskScope>,
    eq_in: &Tensor<Ext, TaskScope>,
    beta_ptr: *const Ext,
    block_sums: &mut Buffer<Ext, TaskScope>,
) -> (Tensor<Ext, TaskScope>, Tensor<Ext, TaskScope>, usize) {
    let in_eq_len = eq_in.total_len();
    assert!(in_eq_len >= 2 && in_eq_len.is_power_of_two());
    let out_eq_len = in_eq_len / 2;
    let scope = mle_in.backend();
    let mut mle_out = Tensor::<Ext, TaskScope>::with_sizes_in([1, out_eq_len * 2], scope.clone());
    let mut eq_out = Tensor::<Ext, TaskScope>::with_sizes_in([1, out_eq_len], scope.clone());
    const BLOCK_SIZE: usize = 256;
    let grid_dim = out_eq_len.div_ceil(BLOCK_SIZE * 4).clamp(1, 128);
    debug_assert!(block_sums.len() >= grid_dim);
    unsafe {
        mle_out.assume_init();
        eq_out.assume_init();
        let args = args!(
            mle_in.as_ptr(),
            eq_in.as_ptr(),
            mle_out.as_mut_ptr(),
            eq_out.as_mut_ptr(),
            block_sums.as_mut_ptr(),
            beta_ptr,
            out_eq_len
        );
        scope
            .launch_kernel(
                fold_mle_eq_and_dot_even_dev_beta_koala_bear_kernel(),
                grid_dim,
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    }
    (mle_out, eq_out, grid_dim)
}

fn fold_leaves_to_leaves_dev_beta(
    leaves: &Tensor<Felt, TaskScope>,
    half_beta_ptr: *const Ext,
) -> Tensor<Felt, TaskScope> {
    assert_eq!(leaves.sizes().len(), 2);
    assert_eq!(leaves.sizes()[0], 8);
    let in_half_h = leaves.sizes()[1];
    assert!(in_half_h >= 2 && in_half_h.is_power_of_two());
    let out_half_h = in_half_h / 2;
    let log_in_half_h = in_half_h.ilog2();
    let scope = leaves.backend();
    let mut output = Tensor::with_sizes_in([8, out_half_h], scope.clone());
    const BLOCK_SIZE: usize = 256;
    let args = args!(leaves.as_ptr(), output.as_mut_ptr(), half_beta_ptr, log_in_half_h);
    unsafe {
        output.assume_init();
        scope
            .launch_kernel(
                fold_leaves_to_leaves_dev_beta_koala_bear_kernel(),
                out_half_h.div_ceil(BLOCK_SIZE),
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    }
    output
}

fn eval_dft_query_subtrees(
    virtual_tensor: TensorView<'_, Felt, TaskScope>,
    query_indices_host: &[usize],
    indices: &Buffer<usize, TaskScope>,
    log_height: u32,
    log_blowup: u32,
    bottom_levels: usize,
) -> Buffer<Felt, TaskScope> {
    let num_queries = indices.len();
    debug_assert_eq!(query_indices_host.len(), num_queries);
    let num_polys = virtual_tensor.sizes()[0];
    let subtree_leaves = 1usize << bottom_levels;
    let scope = indices.backend().clone();
    let mut subtrees = Buffer::<Felt, TaskScope>::with_capacity_in(
        num_queries * num_polys * subtree_leaves,
        scope.clone(),
    );
    unsafe {
        subtrees.assume_init();
    }
    if num_queries == 0 || num_polys == 0 {
        return subtrees;
    }

    // Selective 2-pass NTT: O(N log N) Pass 1 writing only the K <= num_queries distinct
    // R1-rows, followed by Pass 2 on only those K rows (25x faster than O(N * Q) direct DFT
    // on core/recursion shards, using ~150 MiB temporary scratch instead of ~6 GiB).
    #[cfg(not(feature = "nvidia-ntt"))]
    {
        let lg_ext = log_height + log_blowup;
        if (14..=24).contains(&lg_ext) {
            let r1_max = 12u32.min(10 + log_blowup);
            let r2 = (bottom_levels as u32).max(8).max(lg_ext.saturating_sub(r1_max));
            let r1 = lg_ext.saturating_sub(r2);
            if r2 <= 12
                && r1 <= 12
                && r1 >= log_blowup
                && r1 - log_blowup <= 10
                && (bottom_levels as u32) <= r2
            {
                let p_rows = 1usize << r1;
                let q_cols = 1usize << r2;
                let q_mask = q_cols - 1;
                let mut u_to_slot_host = vec![-1i32; p_rows];
                let mut query_slots_host = Vec::with_capacity(num_queries);
                let mut query_offs_host = Vec::with_capacity(num_queries);
                let mut num_slots = 0u32;
                for &idx in query_indices_host {
                    let base = (idx >> bottom_levels) << bottom_levels;
                    let u = base >> r2;
                    let off = (base & q_mask) as u32;
                    let slot = if u_to_slot_host[u] >= 0 {
                        u_to_slot_host[u] as u32
                    } else {
                        let s = num_slots;
                        u_to_slot_host[u] = s as i32;
                        num_slots += 1;
                        s
                    };
                    query_slots_host.push(slot);
                    query_offs_host.push(off);
                }

                // Append compact metadata for zeroPaddedCosetNttPass1_512<P_NZ, 1>:
                //   [p_rows .. p_rows + 16):               c64_mask[s] for s in 0..16
                //   [p_rows + 16 .. p_rows + 33):          s_off[0..=16] prefix sums
                //   [p_rows + 33 .. p_rows + 33 + slots):  packed (p << 16) | slot
                if log_blowup <= 4 {
                    let r1_nz = r1 - log_blowup;
                    let p_nz_mask = (1usize << r1_nz) - 1;
                    let mut c64_mask = [0u32; 16];
                    let mut per_s: [Vec<u32>; 16] = std::array::from_fn(|_| Vec::new());
                    for (u, &slot) in u_to_slot_host.iter().enumerate() {
                        if slot >= 0 {
                            let s = u >> r1_nz;
                            let p = u & p_nz_mask;
                            c64_mask[s] |= 1u32 << (p >> 6);
                            per_s[s].push(((p as u32) << 16) | (slot as u32));
                        }
                    }
                    u_to_slot_host.reserve(16 + 17 + num_slots as usize);
                    for m in c64_mask {
                        u_to_slot_host.push(m as i32);
                    }
                    let mut off = 0u32;
                    u_to_slot_host.push(0);
                    for v in &per_s {
                        off += v.len() as u32;
                        u_to_slot_host.push(off as i32);
                    }
                    for v in &per_s {
                        for &packed in v {
                            u_to_slot_host.push(packed as i32);
                        }
                    }
                }

                let mut d_u_to_slot =
                    Buffer::<i32, TaskScope>::with_capacity_in(u_to_slot_host.len(), scope.clone());
                d_u_to_slot.extend_from_host_slice(&u_to_slot_host).unwrap();
                let mut d_query_slots =
                    Buffer::<u32, TaskScope>::with_capacity_in(num_queries, scope.clone());
                d_query_slots.extend_from_host_slice(&query_slots_host).unwrap();
                let mut d_query_offs =
                    Buffer::<u32, TaskScope>::with_capacity_in(num_queries, scope.clone());
                d_query_offs.extend_from_host_slice(&query_offs_host).unwrap();
                let mut d_sel_scratch = Buffer::<Felt, TaskScope>::with_capacity_in(
                    num_polys * (num_slots as usize) * q_cols,
                    scope.clone(),
                );
                unsafe {
                    d_sel_scratch.assume_init();
                    sp1_gpu_cudart::CudaError::result_from_ffi(
                        sp1_gpu_cudart::sys::dft::batch_dft_query_subtrees(
                            subtrees.as_mut_ptr(),
                            d_sel_scratch.as_mut_ptr(),
                            virtual_tensor.as_ptr(),
                            d_u_to_slot.as_ptr(),
                            d_query_slots.as_ptr(),
                            d_query_offs.as_ptr(),
                            log_height,
                            log_blowup,
                            r1,
                            r2,
                            num_polys as u32,
                            num_slots,
                            num_queries as u32,
                            bottom_levels as u32,
                            scope.handle(),
                        ),
                    )
                    .unwrap();
                }
                return subtrees;
            }
        }
    }

    if bottom_levels == 5 {
        const Q_TILE: usize = 16;
        const WARPS_PER_BLOCK: usize = 8;
        let grid = (num_queries.div_ceil(Q_TILE), num_polys.div_ceil(WARPS_PER_BLOCK), 1usize);
        let block = 256usize;
        let args = args!(
            virtual_tensor.as_ptr(),
            subtrees.as_mut_ptr(),
            indices.as_ptr(),
            num_queries,
            num_polys,
            log_height,
            log_blowup
        );
        unsafe {
            scope
                .launch_kernel(
                    eval_dft_query_subtrees_32_koala_bear_kernel(),
                    grid,
                    block,
                    &args,
                    0,
                )
                .unwrap();
        }
    } else if bottom_levels == 8 {
        const Q_TILE: usize = 12;
        let grid = (num_queries.div_ceil(Q_TILE), num_polys, 1usize);
        let block = 256usize;
        let args = args!(
            virtual_tensor.as_ptr(),
            subtrees.as_mut_ptr(),
            indices.as_ptr(),
            num_queries,
            num_polys,
            log_height,
            log_blowup
        );
        unsafe {
            scope
                .launch_kernel(
                    eval_dft_query_subtrees_256_koala_bear_kernel(),
                    grid,
                    block,
                    &args,
                    0,
                )
                .unwrap();
        }
    } else {
        let grid = (num_queries, num_polys, 1usize);
        let block = subtree_leaves;
        let bottom_u32 = bottom_levels as u32;
        let args = args!(
            virtual_tensor.as_ptr(),
            subtrees.as_mut_ptr(),
            indices.as_ptr(),
            num_queries,
            num_polys,
            log_height,
            log_blowup,
            bottom_u32
        );
        unsafe {
            scope
                .launch_kernel(
                    eval_dft_query_subtrees_generic_koala_bear_kernel(),
                    grid,
                    block,
                    &args,
                    0,
                )
                .unwrap();
        }
    }
    subtrees
}
/// Target device scratch budget for chunked fused NTT + Merkle leaf-hashing (`d_chunk`) on 24 GiB
/// GPUs (e.g. RTX 4090). For `lg_ext = 23` (32 MiB/poly) this gives `chunk_cap = 48` (1.5 GiB
/// `d_chunk` + 0.5 GiB `d_sponge` = 2.0 GiB total vs 6.44 GiB full codeword).
pub const FUSED_COMMIT_CHUNK_BUDGET_BYTES: usize = 1536 << 20;

/// Returns the chunk budget for fused NTT + Merkle leaf hashing, dynamically scaling up on GPUs
/// with >= 30 GiB VRAM (e.g. RTX 5090 32 GiB) so large core shards commit in a single chunk with
/// zero `d_sponge` DRAM round-trip, while preserving the 1.5 GiB budget on 24 GiB GPUs.
pub fn fused_commit_chunk_budget_bytes() -> usize {
    static BUDGET: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *BUDGET.get_or_init(|| {
        if let Ok(val) = std::env::var("SP1_GPU_FUSED_COMMIT_BUDGET_MIB") {
            if let Ok(mib) = val.parse::<usize>() {
                if mib >= 256 {
                    return mib << 20;
                }
            }
        }
        let total_vram = sp1_gpu_cudart::cuda_memory_info().map_or(0, |(_, total)| total);
        if total_vram >= 30usize << 30 {
            6144 << 20
        } else {
            FUSED_COMMIT_CHUNK_BUDGET_BYTES
        }
    })
}

/// Device scratch bytes required by the fused chunked commit path for `num_polys` polynomials
/// of degree `1 << log_height` and blowup `1 << log_blowup`.
pub fn fused_commit_scratch_bytes(num_polys: usize, log_height: u32, log_blowup: u32) -> usize {
    if num_polys == 0 {
        return 0;
    }
    let lg_ext = log_height + log_blowup;
    let m = 1usize << lg_ext;
    let poly_bytes = m * std::mem::size_of::<Felt>();
    #[cfg(not(feature = "nvidia-ntt"))]
    {
        let r1_max = 12u32.min(10 + log_blowup);
        let r2 = 10u32.max(lg_ext.saturating_sub(r1_max));
        let r1 = lg_ext.saturating_sub(r2);
        if (lg_ext as usize) >= MIN_TRUNCATED_HEIGHT
            && MERKLE_TRUNCATED_LEVELS == 5
            && (r2 == 10 || r2 == 11)
            && r1 >= log_blowup
            && r1 <= 12
            && r1 - log_blowup <= 10
        {
            let max_chunk_polys =
                ((fused_commit_chunk_budget_bytes() / poly_bytes) & !7usize).max(8);
            if num_polys <= max_chunk_polys {
                let mid_bytes = m * 2 * std::mem::size_of::<Felt>();
                return num_polys * poly_bytes + mid_bytes;
            }
            let sponge_bytes = m * 16 * std::mem::size_of::<Felt>();
            return max_chunk_polys * poly_bytes + sponge_bytes;
        }
    }
    num_polys * poly_bytes
}

pub struct FriCudaProver<GC, P, F> {
    pub tcs_prover: P,
    pub config: FriConfig<F>,
    pub log_height: u32,
    _marker: PhantomData<GC>,
}

impl<GC: IopCtx<F = Felt, EF = Ext>, P> FriCudaProver<GC, P, GC::F>
where
    GC::F: TwoAdicField,
    GC::EF: ExtensionField<GC::F> + TwoAdicField,
    P: CudaTcsProver<GC>,

    TaskScope: MleBatchKernel<GC::F, GC::EF>
        + RsCodeWordBatchKernel<GC::F, GC::EF>
        + RsCodeWordTransposeKernel<GC::F, GC::EF>
        + MleFlattenKernel<GC::F, GC::EF>,
{
    pub fn new(tcs_prover: P, config: FriConfig<GC::F>, log_height: u32) -> Self {
        Self { tcs_prover, config, log_height, _marker: PhantomData }
    }

    pub fn encode_and_commit(
        &self,
        use_preprocessed: bool,
        drop_traces: bool,
        jagged_trace_mle: &JaggedTraceMle<Felt, TaskScope>,
    ) -> Result<
        (<GC as IopCtx>::Digest, CudaStackedPcsProverData<GC>),
        SingleLayerMerkleTreeProverError,
    > {
        let scope = jagged_trace_mle.dense().dense.backend().clone();

        let virtual_tensor = if use_preprocessed {
            jagged_trace_mle.preprocessed_virtual_tensor(self.log_height)
        } else {
            jagged_trace_mle.main_virtual_tensor(self.log_height)
        };
        let poly_count = virtual_tensor.sizes()[0];
        let log_blowup = self.config.log_blowup as u32;
        let lg_ext = self.log_height + log_blowup;

        // Fused chunked NTT Pass 2 + Poseidon2 leaf hashing + bottom-5 Merkle compression:
        // eliminates full codeword allocation, Pass 2 DRAM write/re-read, and power-of-2
        // stride bank camping during leaf hashing.
        #[cfg(not(feature = "nvidia-ntt"))]
        if drop_traces
            && poly_count > 0
            && MERKLE_TRUNCATED_LEVELS == 5
            && (lg_ext as usize) >= MIN_TRUNCATED_HEIGHT
            && TypeId::of::<GC>() == TypeId::of::<SP1GlobalContext>()
            && TypeId::of::<P>() == TypeId::of::<Poseidon2SP1Field16CudaProver>()
            && TypeId::of::<GC::Digest>() == TypeId::of::<[Felt; 8]>()
        {
            let r1_max = 12u32.min(10 + log_blowup);
            let r2 = 10u32.max(lg_ext.saturating_sub(r1_max));
            let r1 = lg_ext.saturating_sub(r2);
            if (r2 == 10 || r2 == 11) && r1 >= log_blowup && r1 <= 12 && r1 - log_blowup <= 10 {
                let height = lg_ext as usize;
                let stored_height = height - MERKLE_TRUNCATED_LEVELS;
                let m = 1usize << height;
                let poly_bytes = m * std::mem::size_of::<Felt>();
                let max_chunk_polys =
                    ((fused_commit_chunk_budget_bytes() / poly_bytes) & !7usize).max(8);
                let chunk_cap = poly_count.min(max_chunk_polys);
                let needs_sponge = poly_count > chunk_cap;

                let mut tree = MerkleTree::<GC::Digest, _>::uninit_truncated(
                    height,
                    stored_height,
                    scope.clone(),
                );
                let mut d_chunk =
                    Buffer::<Felt, TaskScope>::with_capacity_in(chunk_cap * m, scope.clone());
                // Multi-chunk allocates m*16 felts for sponge state (also reused for lvl-2 Merkle
                // digests); single-chunk allocates m*2 felts for the split lvl-2 Merkle scratch.
                let scratch_elems = if needs_sponge { m * 16 } else { m * 2 };
                let mut d_sponge =
                    Buffer::<Felt, TaskScope>::with_capacity_in(scratch_elems, scope.clone());

                unsafe {
                    tree.assume_init();
                    d_chunk.assume_init();
                    d_sponge.assume_init();
                    sp1_gpu_cudart::CudaError::result_from_ffi(
                        sp1_gpu_cudart::sys::dft::batch_dft_and_merkle_bottom5(
                            tree.digests.as_mut_ptr() as *mut Felt,
                            d_chunk.as_mut_ptr(),
                            d_sponge.as_mut_ptr(),
                            virtual_tensor.as_ptr(),
                            self.log_height,
                            log_blowup,
                            r1,
                            r2,
                            poly_count as u32,
                            chunk_cap as u32,
                            scope.handle(),
                        ),
                    )?;
                }
                drop(d_chunk);
                drop(d_sponge);

                let (commitment, tcs_data) =
                    self.tcs_prover.finalize_bottom5_tree(tree, poly_count)?;
                let prover_data =
                    CudaStackedPcsProverData { merkle_tree_tcs_data: tcs_data, codeword_mle: None };
                return Ok((commitment, prover_data));
            }
        }

        let encoder = CudaDftKoalaBear::default();
        let sizes = [poly_count, 1 << (lg_ext as usize)];

        let mut dst = Tensor::<GC::F, TaskScope>::with_sizes_in(sizes, scope);
        unsafe {
            dst.assume_init();
        }

        encode_batch(encoder, log_blowup, virtual_tensor, &mut dst).unwrap();

        // Commit to the tensors.
        let (commitment, tcs_data) = self.tcs_prover.commit_tensors(&dst)?;

        let codeword_mle = if drop_traces { None } else { Some(Arc::new(dst)) };
        let prover_data = CudaStackedPcsProverData { merkle_tree_tcs_data: tcs_data, codeword_mle };

        Ok((commitment, prover_data))
    }

    #[allow(clippy::type_complexity)]
    pub fn batch(
        &self,
        batching_coefficients: &Tensor<GC::EF>,
        mles: &TraceDenseData<GC::F, TaskScope>,
        evaluation_claims: Vec<GC::EF>,
    ) -> (Mle<GC::EF, TaskScope>, Tensor<GC::F, TaskScope>, GC::EF) {
        let log_stacking_height = self.log_height;
        // Compute all the batch challenge powers.
        let total_num_polynomials = mles.dense.len() >> log_stacking_height;

        // Compute the random linear combination of the MLEs of the columns of the matrices
        let num_variables = log_stacking_height;
        let codeword_size = 1 << (log_stacking_height as usize + self.config.log_blowup());
        let scope: TaskScope = mles.backend().clone();
        // All three buffers below are fully overwritten by the kernels, so skip the zero-init.
        let mut batch_mle = Mle::new(Tensor::<GC::EF, TaskScope>::with_sizes_in(
            [1, 1 << num_variables],
            scope.clone(),
        ));
        let mut batch_mle_flattened = Mle::new(Tensor::<GC::F, TaskScope>::with_sizes_in(
            [<GC::EF as AbstractExtensionField<GC::F>>::D, 1 << num_variables],
            scope.clone(),
        ));
        let mut batch_codeword = Tensor::<GC::F, TaskScope>::with_sizes_in(
            [<GC::EF as AbstractExtensionField<GC::F>>::D, codeword_size],
            scope.clone(),
        );

        unsafe {
            let block_dim = 256;
            let grid_dim = (1usize << num_variables).div_ceil(block_dim);
            let batch_size = total_num_polynomials;
            let powers_device = DeviceBuffer::from_host(batching_coefficients.as_buffer(), &scope)
                .unwrap()
                .into_inner();
            let args = args!(
                mles.dense.as_ptr(),
                batch_mle.guts_mut().as_mut_ptr(),
                batch_mle_flattened.guts_mut().as_mut_ptr(),
                powers_device.as_ptr(),
                (1 << num_variables) as usize,
                batch_size
            );
            batch_mle.assume_init();
            batch_mle_flattened.assume_init();
            batch_codeword.assume_init();
            scope
                .launch_kernel(
                    batch_and_flatten_koala_bear_base_ext_kernel(),
                    grid_dim,
                    block_dim,
                    &args,
                    0,
                )
                .unwrap();
        }
        let encoder = CudaDftKoalaBear::default();
        encode_batch(
            encoder,
            self.config.log_blowup as u32,
            batch_mle_flattened.guts().as_view(),
            &mut batch_codeword,
        )
        .unwrap();

        // Compute the batched evaluation claim.
        let batch_eval_claim = evaluation_claims
            .into_iter()
            .zip(batching_coefficients.as_slice())
            .map(|(eval, coeff)| eval * *coeff)
            .sum::<GC::EF>();

        (batch_mle, batch_codeword, batch_eval_claim)
    }

    fn final_poly(&self, final_codeword: Tensor<GC::F, TaskScope>) -> GC::EF {
        let final_codeword_host = DeviceTensor::from_raw(final_codeword).to_host().unwrap();
        let final_codeword_transposed = final_codeword_host.transpose();
        GC::EF::from_base_slice(
            &final_codeword_transposed.storage.as_slice()
                [0..(<GC::EF as AbstractExtensionField<GC::F>>::D)],
        )
    }

    #[inline]
    pub fn prove_trusted_evaluations_basefold(
        &self,
        mut eval_point: Point<GC::EF>,
        evaluation_claims: Vec<GC::EF>,
        mles: &JaggedTraceMle<GC::F, TaskScope>,
        prover_data: Rounds<&CudaStackedPcsProverData<GC>>,
        challenger: &mut GC::Challenger,
    ) -> Result<BasefoldProof<GC>, BasefoldProverError<SingleLayerMerkleTreeProverError>>
    where
        GC::Challenger: DeviceGrindingChallenger<Witness = GC::F>,
    {
        let scope = mles.dense().dense.backend().clone();
        let total_num_polynomials = mles.dense().dense.len() >> self.log_height;
        let num_batching_variables = total_num_polynomials.next_power_of_two().ilog2();

        // Grind for batch randomness.
        let batch_grinding_witness =
            GrindingPowCudaProver::grind(challenger, BATCH_GRINDING_BITS, &scope);

        let batching_point = challenger.sample_point::<GC::EF>(num_batching_variables);
        let batching_coefficients = partial_lagrange_blocking(&batching_point);

        // Batch the mles and codewords.
        let (mle_batch, codeword_batch, batched_eval_claim) =
            self.batch(&batching_coefficients, mles.dense(), evaluation_claims);

        // Initialize the vecs that go into a BaseFoldProof.
        let log_len = mle_batch.num_variables();
        let num_rounds = eval_point.dimension();
        assert_eq!(log_len, num_rounds as u32, "eval point dimension mismatch");

        let mut univariate_messages: Vec<[GC::EF; 2]> = Vec::with_capacity(num_rounds);
        let mut fri_commitments = Vec::with_capacity(num_rounds);
        let mut commit_phase_data = Vec::with_capacity(num_rounds);
        let mut commit_phase_values = Vec::with_capacity(num_rounds);
        let mut current_batched_eval_claim = batched_eval_claim;

        challenger.observe(Felt::from_canonical_usize(num_rounds));

        let can_fuse_tail_type = TypeId::of::<GC>() == TypeId::of::<SP1GlobalContext>()
            && TypeId::of::<P>() == TypeId::of::<Poseidon2SP1Field16CudaProver>()
            && TypeId::of::<GC::Digest>() == TypeId::of::<[Felt; 8]>();

        let final_poly = if num_rounds == 0 {
            self.final_poly(codeword_batch)
        } else {
            let batch_size = codeword_batch.sizes()[0];
            let output_codeword_size = codeword_batch.sizes()[1] / 2;

            // Compute eq_0 once for eval_point[0 .. num_rounds - 1] and enqueue round 0's zero_val dot.
            let mut current_mle = mle_batch.into_guts();
            let mut prefix_point = eval_point.clone();
            let _ = prefix_point.remove_last_coordinate();
            let device_prefix_point = DevicePoint::from_host(&prefix_point, &scope).unwrap();
            let mut current_eq = device_prefix_point.partial_lagrange().into_guts().into_inner();
            let starts_in_tail = can_fuse_tail_type
                && num_rounds <= FRI_TAIL_MAX_ROUNDS
                && output_codeword_size <= FRI_TAIL_MAX_LEAVES_H
                && current_eq.total_len() <= FRI_TAIL_MAX_EQ_LEN
                && (output_codeword_size.ilog2() as usize) < MIN_TRUNCATED_HEIGHT
                && batch_size * 2 == 8;

            // Zero-sync async BaseFold FRI path: chains all large rounds + Merkle commits +
            // warp-16 duplex steps + dev-beta folds directly into `basefoldFusedFriTailDuplexFromState`
            // with ONE host sync at the very end of the commit phase.
            let final_log_h = (output_codeword_size.ilog2() as usize).saturating_sub(num_rounds - 1);
            let async_inv_coords = if can_fuse_tail_type
                && !starts_in_tail
                && num_rounds <= FRI_ASYNC_MAX_ROUNDS
                && batch_size * 2 == 8
                && final_log_h < MIN_TRUNCATED_HEIGHT
                && (1usize << final_log_h) <= FRI_TAIL_MAX_LEAVES_H
                && (challenger as &dyn Any)
                    .downcast_ref::<KoalaBearDuplexChallenger>()
                    .is_some_and(|ch| ch.input_buffer.len() < 8 && ch.output_buffer.len() <= 8)
            {
                let mut tmp_point = eval_point.clone();
                (0..num_rounds)
                    .map(|_| tmp_point.remove_last_coordinate().try_inverse())
                    .collect::<Option<Vec<Ext>>>()
            } else {
                None
            };

            let (mut current_leaves, mut prehashed_tree) = if async_inv_coords.is_some()
                && batch_size == 4
                && MERKLE_TRUNCATED_LEVELS == 5
                && (output_codeword_size.ilog2() as usize) >= MIN_TRUNCATED_HEIGHT
            {
                let (leaves, tree) = launch_fri_transpose_and_hash_bottom5::<GC::Digest>(
                    &codeword_batch,
                    output_codeword_size,
                );
                (leaves, Some(tree))
            } else {
                // Prepare initial leaves_0 [8, codeword_size / 2] via a single transposeEvenOdd.
                let mut leaves =
                    Tensor::with_sizes_in([batch_size * 2, output_codeword_size], scope.clone());
                unsafe {
                    let block_dim = 256usize;
                    let grid_dim = output_codeword_size.div_ceil(block_dim);
                    let args = args!(
                        codeword_batch.as_ptr(),
                        leaves.as_mut_ptr(),
                        output_codeword_size
                    );
                    leaves.assume_init();
                    scope
                        .launch_kernel(
                            TaskScope::transpose_even_odd_kernel(),
                            grid_dim,
                            block_dim,
                            &args,
                            0,
                        )
                        .unwrap();
                }
                (leaves, None)
            };
            drop(codeword_batch);

            if let Some(inv_coords_all) = async_inv_coords {
                let duplex_ch = (challenger as &mut dyn Any)
                    .downcast_mut::<KoalaBearDuplexChallenger>()
                    .unwrap();
                let (hasher, _) = SP1GlobalContext::default_hasher_and_compressor();
                        let init_header = FriAsyncHeader {
                            challenger: PackedDuplexState::from_challenger(duplex_ch),
                            _pad: [0, 0],
                            claim: current_batched_eval_claim,
                        };
                        let mut state_dev =
                            Buffer::<FriAsyncState, TaskScope>::with_capacity_in(1, scope.clone());
                        let mut block_sums_buf =
                            Buffer::<Ext, TaskScope>::with_capacity_in(128, scope.clone());
                        unsafe {
                            state_dev.assume_init();
                            block_sums_buf.assume_init();
                        }
                        let state_ptr = state_dev.as_mut_ptr();
                        let cur_beta_ptr = unsafe { std::ptr::addr_of!((*state_ptr).cur_beta) };
                        let cur_half_beta_ptr =
                            unsafe { std::ptr::addr_of!((*state_ptr).cur_half_beta) };

                        let mut cur_grid_dim =
                            enqueue_dot_even_ext_into(&current_mle, &current_eq, &mut block_sums_buf);
                        let mut large_trees: Vec<(MerkleTree<GC::Digest, TaskScope>, usize)> =
                            Vec::new();
                        let mut tail_leaves: Vec<Tensor<Felt, TaskScope>> = Vec::new();
                        let mut tail_trees: Vec<(MerkleTree<GC::Digest, TaskScope>, usize)> =
                            Vec::new();

                        for round_idx in 0..num_rounds {
                            let rem_rounds = num_rounds - round_idx;
                            let in_half_h = current_leaves.sizes()[1];
                            let eq_len = current_eq.total_len();
                            let init_log_h = in_half_h.ilog2() as usize;
                            if rem_rounds <= FRI_TAIL_MAX_ROUNDS
                                && in_half_h <= FRI_TAIL_MAX_LEAVES_H
                                && eq_len <= FRI_TAIL_MAX_EQ_LEN
                                && init_log_h < MIN_TRUNCATED_HEIGHT
                            {
                                tail_leaves.reserve(rem_rounds);
                                tail_leaves.push(current_leaves);
                                for r in 1..rem_rounds {
                                    let mut t = Tensor::<Felt, TaskScope>::with_sizes_in(
                                        [8, in_half_h >> r],
                                        scope.clone(),
                                    );
                                    unsafe {
                                        t.assume_init();
                                    }
                                    tail_leaves.push(t);
                                }
                                tail_trees.reserve(rem_rounds);
                                for r in 0..rem_rounds {
                                    let log_h_r = init_log_h - r;
                                    let mut tree = MerkleTree::<GC::Digest, TaskScope>::uninit(
                                        log_h_r,
                                        scope.clone(),
                                    );
                                    unsafe {
                                        tree.assume_init();
                                    }
                                    tail_trees.push((tree, log_h_r));
                                }

                                let mut bufs = FriTailRoundBufs {
                                    leaves_ptrs: [std::ptr::null_mut(); FRI_TAIL_MAX_ROUNDS],
                                    digests_ptrs: [std::ptr::null_mut(); FRI_TAIL_MAX_ROUNDS],
                                    inv_last_coords: [Ext::zero(); FRI_TAIL_MAX_ROUNDS],
                                    meta_hashes: [[Felt::zero(); 8]; FRI_TAIL_MAX_ROUNDS],
                                };
                                for r in 0..rem_rounds {
                                    bufs.leaves_ptrs[r] = tail_leaves[r].as_mut_ptr();
                                    bufs.digests_ptrs[r] =
                                        tail_trees[r].0.digests.as_mut_ptr() as *mut Felt;
                                    bufs.inv_last_coords[r] = inv_coords_all[round_idx + r];
                                    bufs.meta_hashes[r] = hasher.hash_iter([
                                        Felt::from_canonical_usize(init_log_h - r),
                                        Felt::from_canonical_usize(8),
                                    ]);
                                }
                                unsafe {
                                    let init_eq_len_u32 = eq_len as u32;
                                    let init_log_h_u32 = init_log_h as u32;
                                    let num_rounds_u32 = rem_rounds as u32;
                                    let round_offset_u32 = round_idx as u32;
                                    let args = args!(
                                        bufs,
                                        current_mle.as_ptr(),
                                        current_eq.as_ptr(),
                                        init_eq_len_u32,
                                        init_log_h_u32,
                                        num_rounds_u32,
                                        round_offset_u32,
                                        state_ptr
                                    );
                                    scope
                                        .launch_kernel(
                                            basefold_fused_fri_tail_duplex_from_state_kernel(),
                                            1usize,
                                            512usize,
                                            &args,
                                            0,
                                        )
                                        .unwrap();
                                }
                                break;
                            }

                            let meta_hash = FriMetaHash {
                                h: hasher.hash_iter([
                                    Felt::from_canonical_usize(init_log_h),
                                    Felt::from_canonical_usize(8),
                                ]),
                            };
                            let tree = if let Some(mut tree) = prehashed_tree.take() {
                                let fused_top = self
                                    .tcs_prover
                                    .enqueue_compress_multi_to_top(&mut tree)
                                    .map_err(BasefoldProverError::CommitPhaseError)?;
                                debug_assert!(fused_top >= 1 && fused_top <= 10);
                                let start_layer = fused_top - 1;
                                let block_dim = if start_layer >= 7 {
                                    256usize
                                } else if start_layer >= 2 {
                                    128usize
                                } else {
                                    32usize << start_layer
                                };
                                unsafe {
                                    let start_layer_u32 = start_layer as u32;
                                    let num_blocks_u32 = cur_grid_dim as u32;
                                    let round_idx_u32 = round_idx as u32;
                                    let args = args!(
                                        tree.digests.as_mut_ptr(),
                                        start_layer_u32,
                                        block_sums_buf.as_ptr(),
                                        num_blocks_u32,
                                        inv_coords_all[round_idx],
                                        meta_hash,
                                        round_idx_u32,
                                        init_header,
                                        state_ptr
                                    );
                                    scope
                                        .launch_kernel(
                                            basefold_fri_compress_top_and_step_duplex_kernel(),
                                            1usize,
                                            block_dim,
                                            &args,
                                            0,
                                        )
                                        .unwrap();
                                }
                                tree
                            } else {
                                let tree = self
                                    .tcs_prover
                                    .enqueue_commit_tensors(&current_leaves)
                                    .map_err(BasefoldProverError::CommitPhaseError)?;
                                unsafe {
                                    let num_blocks_u32 = cur_grid_dim as u32;
                                    let round_idx_u32 = round_idx as u32;
                                    let raw_root_ptr = tree.digests.as_ptr() as *const Felt;
                                    let args = args!(
                                        block_sums_buf.as_ptr(),
                                        num_blocks_u32,
                                        raw_root_ptr,
                                        inv_coords_all[round_idx],
                                        meta_hash,
                                        round_idx_u32,
                                        init_header,
                                        state_ptr
                                    );
                                    scope
                                        .launch_kernel(
                                            basefold_fri_step_duplex_kernel(),
                                            1usize,
                                            128usize,
                                            &args,
                                            0,
                                        )
                                        .unwrap();
                                }
                                tree
                            };
                            large_trees.push((tree, init_log_h));

                            let (next_mle, next_eq, next_grid_dim) =
                                enqueue_fold_mle_eq_and_dot_even_dev_beta_into(
                                    &current_mle,
                                    &current_eq,
                                    cur_beta_ptr,
                                    &mut block_sums_buf,
                                );
                            let next_leaves = if round_idx + 1 < num_rounds
                                && MERKLE_TRUNCATED_LEVELS == 5
                                && init_log_h > MIN_TRUNCATED_HEIGHT
                            {
                                let (leaves_out, next_tree) =
                                    launch_fri_fold_and_hash_bottom5_dev_beta::<GC::Digest>(
                                        &current_leaves,
                                        cur_half_beta_ptr,
                                    );
                                prehashed_tree = Some(next_tree);
                                leaves_out
                            } else {
                                fold_leaves_to_leaves_dev_beta(&current_leaves, cur_half_beta_ptr)
                            };
                            commit_phase_values.push(current_leaves);
                            current_mle = next_mle;
                            current_eq = next_eq;
                            cur_grid_dim = next_grid_dim;
                            current_leaves = next_leaves;
                        }

                        let state = unsafe { state_dev.copy_into_host_vec() }[0];
                        state.challenger.write_back(duplex_ch);
                        let large_count = large_trees.len();
                        for (r, (tree_r, log_h_r)) in large_trees.into_iter().enumerate() {
                            univariate_messages.push([state.uni_zero[r], state.uni_one[r]]);
                            let comp_root: GC::Digest =
                                unsafe { std::mem::transmute_copy(&state.fri_commitments[r]) };
                            let raw_root: GC::Digest =
                                unsafe { std::mem::transmute_copy(&state.raw_roots[r]) };
                            fri_commitments.push(comp_root);
                            commit_phase_data.push((tree_r, raw_root, log_h_r, 8));
                        }
                        for (t_idx, (leaves_r, (tree_r, log_h_r))) in
                            tail_leaves.into_iter().zip(tail_trees).enumerate()
                        {
                            let r = large_count + t_idx;
                            univariate_messages.push([state.uni_zero[r], state.uni_one[r]]);
                            let comp_root: GC::Digest =
                                unsafe { std::mem::transmute_copy(&state.fri_commitments[r]) };
                            let raw_root: GC::Digest =
                                unsafe { std::mem::transmute_copy(&state.raw_roots[r]) };
                            fri_commitments.push(comp_root);
                            commit_phase_data.push((tree_r, raw_root, log_h_r, 8));
                            commit_phase_values.push(leaves_r);
                        }
                        state.final_poly
            } else {
            let mut pending_zero_sums = if starts_in_tail {
                None
            } else {
                Some(enqueue_dot_even_ext(&current_mle, &current_eq))
            };

            let mut final_poly_opt = None;
            for round_idx in 0..num_rounds {
                let rem_rounds = num_rounds - round_idx;
                let in_half_h = current_leaves.sizes()[1];
                let eq_len = current_eq.total_len();
                let init_log_h = in_half_h.ilog2() as usize;
                if can_fuse_tail_type
                    && rem_rounds <= FRI_TAIL_MAX_ROUNDS
                    && in_half_h <= FRI_TAIL_MAX_LEAVES_H
                    && eq_len <= FRI_TAIL_MAX_EQ_LEN
                    && init_log_h < MIN_TRUNCATED_HEIGHT
                    && current_leaves.sizes()[0] == 8
                {
                    let mut tmp_point = eval_point.clone();
                    let inv_coords_opt: Option<Vec<Ext>> = (0..rem_rounds)
                        .map(|_| tmp_point.remove_last_coordinate().try_inverse())
                        .collect();
                    if let (Some(inv_coords), Some(duplex_ch)) = (
                        inv_coords_opt,
                        (challenger as &mut dyn Any).downcast_mut::<KoalaBearDuplexChallenger>(),
                    ) {
                        if duplex_ch.input_buffer.len() < 8 && duplex_ch.output_buffer.len() <= 8 {
                            drop(pending_zero_sums.take());
                            let mut tail_leaves: Vec<Tensor<Felt, TaskScope>> =
                                Vec::with_capacity(rem_rounds);
                            tail_leaves.push(current_leaves);
                            for r in 1..rem_rounds {
                                let mut t = Tensor::<Felt, TaskScope>::with_sizes_in(
                                    [8, in_half_h >> r],
                                    scope.clone(),
                                );
                                unsafe {
                                    t.assume_init();
                                }
                                tail_leaves.push(t);
                            }
                            let mut tail_trees: Vec<MerkleTree<GC::Digest, TaskScope>> =
                                Vec::with_capacity(rem_rounds);
                            for r in 0..rem_rounds {
                                let mut tree = MerkleTree::<GC::Digest, TaskScope>::uninit(
                                    init_log_h - r,
                                    scope.clone(),
                                );
                                unsafe {
                                    tree.assume_init();
                                }
                                tail_trees.push(tree);
                            }

                            let (hasher, _) = SP1GlobalContext::default_hasher_and_compressor();
                            let mut bufs = FriTailRoundBufs {
                                leaves_ptrs: [std::ptr::null_mut(); FRI_TAIL_MAX_ROUNDS],
                                digests_ptrs: [std::ptr::null_mut(); FRI_TAIL_MAX_ROUNDS],
                                inv_last_coords: [Ext::zero(); FRI_TAIL_MAX_ROUNDS],
                                meta_hashes: [[Felt::zero(); 8]; FRI_TAIL_MAX_ROUNDS],
                            };
                            for r in 0..rem_rounds {
                                bufs.leaves_ptrs[r] = tail_leaves[r].as_mut_ptr();
                                bufs.digests_ptrs[r] =
                                    tail_trees[r].digests.as_mut_ptr() as *mut Felt;
                                bufs.inv_last_coords[r] = inv_coords[r];
                                bufs.meta_hashes[r] = hasher.hash_iter([
                                    Felt::from_canonical_usize(init_log_h - r),
                                    Felt::from_canonical_usize(8),
                                ]);
                            }

                            let init_ch = PackedDuplexState::from_challenger(duplex_ch);
                            let mut out_dev = Buffer::<FriTailOutput, TaskScope>::with_capacity_in(
                                1,
                                scope.clone(),
                            );
                            unsafe {
                                out_dev.assume_init();
                                let init_eq_len_u32 = eq_len as u32;
                                let init_log_h_u32 = init_log_h as u32;
                                let num_rounds_u32 = rem_rounds as u32;
                                let args = args!(
                                    bufs,
                                    current_mle.as_ptr(),
                                    current_eq.as_ptr(),
                                    init_eq_len_u32,
                                    init_log_h_u32,
                                    num_rounds_u32,
                                    current_batched_eval_claim,
                                    init_ch,
                                    out_dev.as_mut_ptr()
                                );
                                scope
                                    .launch_kernel(
                                        basefold_fused_fri_tail_duplex_kernel(),
                                        1usize,
                                        512usize,
                                        &args,
                                        0,
                                    )
                                    .unwrap();
                            }
                            let out = unsafe { out_dev.copy_into_host_vec() }[0];
                            out.challenger.write_back(duplex_ch);
                            for (r, (leaves_r, tree_r)) in
                                tail_leaves.into_iter().zip(tail_trees).enumerate()
                            {
                                univariate_messages.push([out.uni_zero[r], out.uni_one[r]]);
                                let comp_root: GC::Digest =
                                    unsafe { std::mem::transmute_copy(&out.fri_commitments[r]) };
                                let raw_root: GC::Digest =
                                    unsafe { std::mem::transmute_copy(&out.raw_roots[r]) };
                                fri_commitments.push(comp_root);
                                commit_phase_data.push((tree_r, raw_root, init_log_h - r, 8));
                                commit_phase_values.push(leaves_r);
                            }
                            final_poly_opt = Some(out.final_poly);
                            break;
                        }
                    }
                }

                let last_coord = eval_point.remove_last_coordinate();
                let cur_zero_sums = pending_zero_sums
                    .take()
                    .unwrap_or_else(|| enqueue_dot_even_ext(&current_mle, &current_eq));

                // Commit current_leaves first so its root readback serves as the single GPU sync
                // for both the Merkle commitment and cur_zero_sums.
                let (commitment, round_prover_data) = self
                    .tcs_prover
                    .commit_tensors(&current_leaves)
                    .map_err(BasefoldProverError::CommitPhaseError)?;

                let zero_val: GC::EF =
                    unsafe { cur_zero_sums.copy_into_host_vec() }.into_iter().sum();
                let one_val = (current_batched_eval_claim - zero_val) / last_coord + zero_val;
                let uni_poly = [zero_val, one_val];
                univariate_messages.push(uni_poly);

                // Observe univariate message first, then commitment, matching exact transcript order.
                uni_poly.iter().for_each(|elem| challenger.observe_ext_element(*elem));
                CanObserve::<GC::Digest>::observe(challenger, commitment);

                let beta: GC::EF = challenger.sample_ext_element();
                fri_commitments.push(commitment);
                commit_phase_data.push(round_prover_data);
                current_batched_eval_claim = zero_val + beta * one_val;

                if round_idx + 1 < num_rounds {
                    let (next_mle, next_eq, next_zero_sums) =
                        enqueue_fold_mle_eq_and_dot_even(&current_mle, &current_eq, beta);
                    let next_leaves = fold_leaves_to_leaves(&current_leaves, beta);
                    commit_phase_values.push(current_leaves);
                    current_mle = next_mle;
                    current_eq = next_eq;
                    pending_zero_sums = Some(next_zero_sums);
                    current_leaves = next_leaves;
                } else {
                    let fp = fold_leaves_final(&current_leaves, beta);
                    commit_phase_values.push(current_leaves);
                    final_poly_opt = Some(fp);
                    break;
                }
            }
            final_poly_opt.unwrap()
            }
        };

        challenger.observe_ext_element(final_poly);

        let fri_config = self.config;
        let pow_bits = fri_config.proof_of_work_bits;
        let pow_witness = GrindingPowCudaProver::grind(challenger, pow_bits, &scope);
        // FRI Query Phase.
        let query_indices: Vec<usize> = (0..fri_config.num_queries)
            .map(|_| challenger.sample_bits(log_len as usize + fri_config.log_blowup()))
            .collect();

        // Batch all component + FRI query openings and Merkle paths asynchronously with ONE
        // H2D upload of query_indices and ONE D2H sync at the end.
        let num_queries = query_indices.len();
        let mut indices_device =
            Buffer::<usize, TaskScope>::with_capacity_in(num_queries, scope.clone());
        indices_device.extend_from_host_slice(&query_indices).unwrap();

        let total_openings_elems: usize =
            prover_data.iter().map(|d| num_queries * d.merkle_tree_tcs_data.3).sum::<usize>()
                + commit_phase_values.iter().map(|l| num_queries * l.sizes()[0]).sum::<usize>();
        let total_paths_elems: usize = prover_data
            .iter()
            .map(|d| num_queries * d.merkle_tree_tcs_data.0.height)
            .sum::<usize>()
            + commit_phase_data.iter().map(|d| num_queries * d.0.height).sum::<usize>();

        let mut all_openings_dev =
            Buffer::<GC::F, TaskScope>::with_capacity_in(total_openings_elems, scope.clone());
        let mut all_paths_dev =
            Buffer::<GC::Digest, TaskScope>::with_capacity_in(total_paths_elems, scope.clone());
        unsafe {
            all_openings_dev.assume_init();
            all_paths_dev.assume_init();
        }

        let mut openings_offset = 0usize;
        let mut paths_offset = 0usize;
        let num_prover_rounds = prover_data.len();
        for (round_idx, data) in prover_data.iter().enumerate() {
            let width = data.merkle_tree_tcs_data.3;
            if let Some(ref codeword) = data.codeword_mle {
                self.tcs_prover.enqueue_openings_into(
                    codeword,
                    &indices_device,
                    0,
                    &mut all_openings_dev,
                    openings_offset,
                );
                self.tcs_prover
                    .enqueue_paths_into(
                        &data.merkle_tree_tcs_data,
                        codeword,
                        &indices_device,
                        0,
                        &mut all_paths_dev,
                        paths_offset,
                    )
                    .map_err(BasefoldProverError::TcsCommitError)?;
            } else {
                let virtual_tensor = if num_prover_rounds == 2 && round_idx == 0 {
                    mles.preprocessed_virtual_tensor(self.log_height)
                } else {
                    mles.main_virtual_tensor(self.log_height)
                };
                debug_assert_eq!(virtual_tensor.sizes()[0], width);
                let bottom_levels = data.merkle_tree_tcs_data.0.truncated_levels();
                let subtrees = eval_dft_query_subtrees(
                    virtual_tensor,
                    &query_indices,
                    &indices_device,
                    self.log_height,
                    self.config.log_blowup as u32,
                    bottom_levels,
                );
                self.tcs_prover.enqueue_openings_from_subtrees_into(
                    &data.merkle_tree_tcs_data,
                    &subtrees,
                    &indices_device,
                    0,
                    &mut all_openings_dev,
                    openings_offset,
                );
                self.tcs_prover
                    .enqueue_paths_from_subtrees_into(
                        &data.merkle_tree_tcs_data,
                        &subtrees,
                        &indices_device,
                        0,
                        &mut all_paths_dev,
                        paths_offset,
                    )
                    .map_err(BasefoldProverError::TcsCommitError)?;
            }
            openings_offset += num_queries * width;
            paths_offset += num_queries * data.merkle_tree_tcs_data.0.height;
        }

        let num_fri_layers = commit_phase_values.len();
        let can_batch_fri_queries = can_fuse_tail_type
            && num_queries > 0
            && num_fri_layers > 0
            && num_fri_layers <= FRI_ASYNC_MAX_ROUNDS
            && commit_phase_values.iter().zip(commit_phase_data.iter()).all(|(l, d)| {
                l.sizes()[0] == 8
                    && (d.0.truncated_levels() == 0 || d.0.truncated_levels() == 5)
            });

        if can_batch_fri_queries {
            let mut qbufs = FriBatchQueryBufs {
                leaves_ptrs: [std::ptr::null(); FRI_ASYNC_MAX_ROUNDS],
                digests_ptrs: [std::ptr::null(); FRI_ASYNC_MAX_ROUNDS],
                heights: [0; FRI_ASYNC_MAX_ROUNDS],
                stored_heights: [0; FRI_ASYNC_MAX_ROUNDS],
                openings_offsets: [0; FRI_ASYNC_MAX_ROUNDS],
                paths_offsets: [0; FRI_ASYNC_MAX_ROUNDS],
            };
            for (layer_idx, (leaves, data)) in
                commit_phase_values.iter().zip(commit_phase_data.iter()).enumerate()
            {
                qbufs.leaves_ptrs[layer_idx] = leaves.as_ptr();
                qbufs.digests_ptrs[layer_idx] = data.0.digests.as_ptr() as *const [Felt; 8];
                qbufs.heights[layer_idx] = data.0.height as u32;
                qbufs.stored_heights[layer_idx] = data.0.stored_height as u32;
                qbufs.openings_offsets[layer_idx] = openings_offset as u32;
                qbufs.paths_offsets[layer_idx] = paths_offset as u32;
                openings_offset += num_queries * 8;
                paths_offset += num_queries * data.0.height;
            }
            unsafe {
                let grid_dim: Dim3 =
                    (num_queries.div_ceil(4) as u32, num_fri_layers as u32, 1u32).into();
                let block_dim: Dim3 = (128u32, 1u32, 1u32).into();
                let num_queries_u32 = num_queries as u32;
                let openings_ptr = all_openings_dev.as_mut_ptr() as *mut Felt;
                let paths_ptr = all_paths_dev.as_mut_ptr() as *mut [Felt; 8];
                let args = args!(
                    qbufs,
                    indices_device.as_ptr(),
                    num_queries_u32,
                    openings_ptr,
                    paths_ptr
                );
                scope
                    .launch_kernel(
                        basefold_batch_fri_query_openings_and_paths_kernel(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )
                    .unwrap();
            }
        } else {
            for (layer_idx, (leaves, data)) in
                commit_phase_values.iter().zip(commit_phase_data.iter()).enumerate()
            {
                let shift = layer_idx + 1;
                self.tcs_prover.enqueue_openings_into(
                    leaves,
                    &indices_device,
                    shift,
                    &mut all_openings_dev,
                    openings_offset,
                );
                openings_offset += num_queries * leaves.sizes()[0];

                self.tcs_prover
                    .enqueue_paths_into(
                        data,
                        leaves,
                        &indices_device,
                        shift,
                        &mut all_paths_dev,
                        paths_offset,
                    )
                    .map_err(BasefoldProverError::TcsCommitError)?;
                paths_offset += num_queries * data.0.height;
            }
        }
        debug_assert_eq!(openings_offset, total_openings_elems);
        debug_assert_eq!(paths_offset, total_paths_elems);

        let all_openings_host = unsafe { all_openings_dev.copy_into_host_vec() };
        let all_paths_host = unsafe { all_paths_dev.copy_into_host_vec() };

        let mut openings_cursor = 0usize;
        let mut paths_cursor = 0usize;

        let mut component_polynomials_query_openings_and_proofs =
            Vec::with_capacity(num_prover_rounds);
        for data in prover_data.iter() {
            let width = data.merkle_tree_tcs_data.3;
            let open_len = num_queries * width;
            let values = Tensor::from(
                all_openings_host[openings_cursor..openings_cursor + open_len].to_vec(),
            )
            .reshape([num_queries, width]);
            openings_cursor += open_len;

            let height = data.merkle_tree_tcs_data.0.height;
            let path_len = num_queries * height;
            let paths =
                Tensor::from(all_paths_host[paths_cursor..paths_cursor + path_len].to_vec())
                    .reshape([num_queries, height]);
            paths_cursor += path_len;

            let proof = MerkleTreeTcsProof {
                paths,
                log_tensor_height: data.merkle_tree_tcs_data.2,
                width: data.merkle_tree_tcs_data.3,
                merkle_root: data.merkle_tree_tcs_data.1,
            };
            component_polynomials_query_openings_and_proofs
                .push(MerkleTreeOpeningAndProof::<GC> { values, proof });
        }

        let mut query_phase_openings_and_proofs = Vec::with_capacity(commit_phase_values.len());
        for (leaves, data) in commit_phase_values.into_iter().zip(commit_phase_data) {
            let width = leaves.sizes()[0];
            let open_len = num_queries * width;
            let values = Tensor::from(
                all_openings_host[openings_cursor..openings_cursor + open_len].to_vec(),
            )
            .reshape([num_queries, width]);
            openings_cursor += open_len;

            let height = data.0.height;
            let path_len = num_queries * height;
            let paths =
                Tensor::from(all_paths_host[paths_cursor..paths_cursor + path_len].to_vec())
                    .reshape([num_queries, height]);
            paths_cursor += path_len;

            let proof = MerkleTreeTcsProof {
                paths,
                log_tensor_height: data.2,
                width: data.3,
                merkle_root: data.1,
            };
            query_phase_openings_and_proofs.push(MerkleTreeOpeningAndProof { values, proof });
        }

        Ok(BasefoldProof {
            univariate_messages,
            fri_commitments,
            component_polynomials_query_openings_and_proofs,
            query_phase_openings_and_proofs,
            final_poly,
            pow_witness,
            batch_grinding_witness,
        })
    }
}

unsafe impl MleBatchKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn batch_mle_kernel() -> KernelPtr {
        unsafe { batch_koala_bear_base_ext_kernel() }
    }
}

unsafe impl RsCodeWordBatchKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn batch_rs_codeword_kernel() -> KernelPtr {
        unsafe { batch_koala_bear_base_ext_kernel_flattened() }
    }
}

unsafe impl RsCodeWordTransposeKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn transpose_even_odd_kernel() -> KernelPtr {
        unsafe { transpose_even_odd_koala_bear_base_ext_kernel() }
    }
}

unsafe impl MleFlattenKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn flatten_to_base_kernel() -> KernelPtr {
        unsafe { flatten_to_base_koala_bear_base_ext_kernel() }
    }
}

#[cfg(test)]
mod tests {
    use slop_basefold_prover::host_fold_even_odd;
    use std::sync::Arc;

    use slop_alloc::{CpuBackend, ToHost};
    use slop_basefold::BasefoldVerifier;
    use slop_basefold_prover::BasefoldProver;
    use slop_commit::Message;
    use slop_futures::queue::WorkerQueue;
    use slop_merkle_tree::Poseidon2KoalaBear16Prover;
    use slop_multilinear::{Evaluations, Mle, MleEval};
    use slop_stacked::interleave_multilinears_with_fixed_rate;
    use sp1_gpu_cudart::{run_sync_in_place, PinnedBuffer};
    use sp1_gpu_merkle_tree::{CudaTcsProver, Poseidon2SP1Field16CudaProver};
    use sp1_gpu_tracegen::CudaTraceGenerator;
    use sp1_hypercube::prover::{ProverSemaphore, TraceGenerator};

    use sp1_core_machine::io::SP1Stdin;
    use sp1_gpu_jagged_tracegen::test_utils::tracegen_setup::{
        self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT,
    };
    use sp1_gpu_jagged_tracegen::{full_tracegen, CORE_MAX_TRACE_SIZE};
    use sp1_gpu_utils::{Ext, Felt, TestGC};
    use sp1_primitives::fri_params::core_fri_config;
    use sp1_primitives::SP1GlobalContext;

    use super::*;

    #[test]
    fn test_direct_codeword_fold() {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(20261008);
        for log_height in [1, 2, 5, 9, 16, 20] {
            let height = 1usize << log_height;
            let input = Tensor::<Felt>::rand(&mut rng, [4, height]);
            let coefficients: Vec<Ext> = (0..height)
                .map(|i| Ext::from_base_fn(|k| input.as_slice()[k * height + i]))
                .collect();
            let beta: Ext = rng.gen();
            let expected = host_fold_even_odd(coefficients, beta);
            let actual = run_sync_in_place(|scope| {
                let device = DeviceTensor::from_host(&input, &scope).unwrap();
                DeviceTensor::from_raw(fold_codeword(device.view(), beta)).to_host().unwrap()
            })
            .unwrap();
            for (i, expected) in expected.into_iter().enumerate() {
                let actual = Ext::from_base_fn(|k| actual.as_slice()[k * (height / 2) + i]);
                assert_eq!(actual, expected, "log_height={log_height}, index={i}");
            }
        }
    }

    #[test]
    fn test_eval_dft_query_subtrees() {
        use crate::CudaB31Kernels;
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(20261217);
        run_sync_in_place(|scope| {
            CudaB31Kernels::initialize_twiddles(22, &scope).unwrap();
            for (log_height, log_blowup, bottom_levels, num_polys, num_queries) in [
                (4u32, 2u32, 0usize, 3usize, 7usize),
                (5, 3, 4, 5, 13),
                (6, 3, 8, 4, 15),
                (8, 2, 8, 3, 25),
                (9, 2, 8, 3, 25),
                (12, 3, 8, 4, 30),
                (14, 2, 5, 4, 40),
                (16, 2, 5, 3, 50),
                (17, 3, 5, 2, 60),
                (19, 2, 5, 2, 85),
                (20, 2, 5, 2, 100),
            ] {
                let domain_size = 1usize << log_height;
                let codeword_size = 1usize << (log_height + log_blowup);
                let subtree_leaves = 1usize << bottom_levels;
                let input = Tensor::<Felt>::rand(&mut rng, [num_polys, domain_size]);
                let query_indices: Vec<usize> =
                    (0..num_queries).map(|_| rng.gen_range(0..codeword_size)).collect();

                let input_dev = DeviceTensor::from_host(&input, &scope).unwrap();
                let mut full_cw_dev =
                    Tensor::<Felt, TaskScope>::with_sizes_in([num_polys, codeword_size], scope.clone());
                unsafe {
                    full_cw_dev.assume_init();
                }
                encode_batch(
                    CudaDftKoalaBear::default(),
                    log_blowup,
                    input_dev.view().as_view(),
                    &mut full_cw_dev,
                )
                .unwrap();
                let full_cw_host = DeviceTensor::from_raw(full_cw_dev).to_host().unwrap();

                let mut indices_dev = Buffer::with_capacity_in(num_queries, scope.clone());
                indices_dev.extend_from_host_slice(&query_indices).unwrap();
                let subtrees_dev = eval_dft_query_subtrees(
                    input_dev.view().as_view(),
                    &query_indices,
                    &indices_dev,
                    log_height,
                    log_blowup,
                    bottom_levels,
                );
                let subtrees_host = unsafe { subtrees_dev.copy_into_host_vec() };

                for (q, &idx) in query_indices.iter().enumerate() {
                    let base = (idx >> bottom_levels) << bottom_levels;
                    for p in 0..num_polys {
                        for t in 0..subtree_leaves {
                            let expected = full_cw_host.as_slice()[p * codeword_size + base + t];
                            let actual =
                                subtrees_host[(q * num_polys + p) * subtree_leaves + t];
                            assert_eq!(
                                actual, expected,
                                "mismatch at lh={log_height} lb={log_blowup} bl={bottom_levels} q={q} p={p} t={t}"
                            );
                        }
                    }
                }
            }
        })
        .unwrap();
    }

    #[test]
    fn test_basefold() {
        let rt = tokio::runtime::Runtime::new().unwrap();
        let (machine, record, program) =
            rt.block_on(tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()));

        run_sync_in_place(|scope| {
            let verifier = BasefoldVerifier::<SP1GlobalContext>::new(core_fri_config(), 2);
            let old_prover =
                BasefoldProver::<SP1GlobalContext, Poseidon2KoalaBear16Prover>::new(&verifier);

            let new_cuda_prover = FriCudaProver::<TestGC, _, Felt>::new(
                Poseidon2SP1Field16CudaProver::new(&scope),
                verifier.fri_config,
                LOG_STACKING_HEIGHT,
            );

            // Generate traces using the host tracegen.
            let semaphore = ProverSemaphore::new(1);
            let trace_generator = CudaTraceGenerator::new_in(machine.clone(), scope.clone());
            let old_traces = rt.block_on(trace_generator.generate_traces(
                program.clone(),
                record.clone(),
                CORE_MAX_LOG_ROW_COUNT as usize,
                semaphore.clone(),
            ));

            let preprocessed_traces = old_traces.preprocessed_traces.clone();

            let message = preprocessed_traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let host_message: Message<_> = message
                .clone()
                .into_iter()
                .map(|mle| {
                    let mle = Arc::unwrap_or_clone(mle);
                    let guts = mle.into_guts();
                    let device_mle = sp1_gpu_cudart::DeviceMle::from(guts);
                    device_mle.to_host().unwrap()
                })
                .collect();

            let interleaved_message =
                interleave_multilinears_with_fixed_rate(32, host_message, LOG_STACKING_HEIGHT);

            let interleaved_message =
                interleaved_message.into_iter().map(|x| x.as_ref().clone()).collect::<Message<_>>();

            let (old_preprocessed_commitment, old_preprocessed_prover_data) =
                old_prover.commit_mles(interleaved_message.clone()).unwrap();

            let new_semaphore = ProverSemaphore::new(1);
            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = rt.block_on(queue.pop()).unwrap();
            let (_, new_traces, _, _) = rt.block_on(full_tracegen(
                &machine,
                program,
                Arc::new(record),
                &buffer,
                CORE_MAX_TRACE_SIZE as usize,
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT,
                &scope,
                new_semaphore,
                false,
            ));

            let (new_preprocessed_commit, new_preprocessed_prover_data) =
                new_cuda_prover.encode_and_commit(true, false, &new_traces).unwrap();

            assert_eq!(new_preprocessed_commit, old_preprocessed_commitment);

            let (new_main_commit, new_main_prover_data) =
                new_cuda_prover.encode_and_commit(false, false, &new_traces).unwrap();
            let message = old_traces
                .main_trace_data
                .traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let mut host_message = Vec::new();
            for mle in message.into_iter() {
                let mle = Arc::unwrap_or_clone(mle);
                let guts = mle.into_guts();
                let device_mle = sp1_gpu_cudart::DeviceMle::from(guts);
                let mle_host = device_mle.to_host().unwrap();
                host_message.push(mle_host);
            }

            let host_message = host_message.into_iter().collect::<Message<Mle<Felt, CpuBackend>>>();

            let interleaved_message_2 =
                interleave_multilinears_with_fixed_rate(32, host_message, LOG_STACKING_HEIGHT);

            let (old_main_commitment, old_main_prover_data) =
                old_prover.commit_mles(interleaved_message_2.clone()).unwrap();

            assert_eq!(new_main_commit, old_main_commitment);

            let mut rng = rand::thread_rng();

            let eval_point_host = Point::<Ext>::rand(&mut rng, LOG_STACKING_HEIGHT);

            let evaluation_claims_1: Vec<_> = interleaved_message
                .clone()
                .into_iter()
                .map(|mle| mle.eval_at(&eval_point_host))
                .collect();

            let evaluation_claims_1 = Evaluations { round_evaluations: evaluation_claims_1 };

            let evaluation_claims_2: Vec<_> = interleaved_message_2
                .clone()
                .into_iter()
                .map(|mle| mle.eval_at(&eval_point_host))
                .collect();

            let host_evaluation_claims_1: Vec<MleEval<Ext, CpuBackend>> = evaluation_claims_1
                .round_evaluations
                .iter()
                .map(|mle| mle.to_host().unwrap())
                .collect();

            let host_evaluation_claims_2: Vec<MleEval<Ext, CpuBackend>> =
                evaluation_claims_2.iter().map(|mle| mle.to_host().unwrap()).collect();

            let flattened_evaluation_claims = vec![
                MleEval::new(
                    host_evaluation_claims_1
                        .into_iter()
                        .flat_map(|x: MleEval<Ext, CpuBackend>| x.evaluations().storage.to_vec())
                        .collect(),
                ),
                MleEval::new(
                    host_evaluation_claims_2
                        .into_iter()
                        .flat_map(|x: MleEval<Ext, CpuBackend>| x.evaluations().storage.to_vec())
                        .collect(),
                ),
            ];

            let evaluation_claims_2 = Evaluations { round_evaluations: evaluation_claims_2 };

            let mut challenger = SP1GlobalContext::default_challenger();

            scope.synchronize_blocking().unwrap();
            let now = std::time::Instant::now();

            let basefold_proof = old_prover
                .prove_trusted_mle_evaluations(
                    eval_point_host.clone(),
                    vec![interleaved_message, interleaved_message_2].into_iter().collect(),
                    vec![evaluation_claims_1.clone(), evaluation_claims_2.clone()]
                        .into_iter()
                        .collect(),
                    vec![old_preprocessed_prover_data, old_main_prover_data].into_iter().collect(),
                    &mut challenger,
                )
                .unwrap();

            scope.synchronize_blocking().unwrap();
            tracing::info!("Old proof time: {:?}", now.elapsed());

            let mut challenger = SP1GlobalContext::default_challenger();

            let flat_evaluation_claims: Vec<Ext> = evaluation_claims_1
                .round_evaluations
                .iter()
                .chain(evaluation_claims_2.round_evaluations.iter())
                .flat_map(|mle_eval| mle_eval.iter().copied())
                .collect();

            scope.synchronize_blocking().unwrap();

            let now = std::time::Instant::now();

            let new_basefold_proof = new_cuda_prover
                .prove_trusted_evaluations_basefold(
                    eval_point_host.clone(),
                    flat_evaluation_claims,
                    &new_traces,
                    [&new_preprocessed_prover_data, &new_main_prover_data].into_iter().collect(),
                    &mut challenger,
                )
                .unwrap();

            scope.synchronize_blocking().unwrap();
            tracing::info!("New proof time: {:?}", now.elapsed());

            // Because the batch grinding is non-deterministic between CPU and GPU, the
            // grinding witnesses may differ, causing all subsequent proof values (batching
            // point, univariate messages, etc.) to diverge. Instead of comparing proof
            // components directly, we verify both proofs independently.

            verifier
                .verify_mle_evaluations(
                    &[old_preprocessed_commitment, old_main_commitment],
                    eval_point_host.clone(),
                    &flattened_evaluation_claims,
                    &basefold_proof,
                    &mut SP1GlobalContext::default_challenger(),
                )
                .unwrap();

            verifier
                .verify_mle_evaluations(
                    &[new_preprocessed_commit, new_main_commit],
                    eval_point_host,
                    &flattened_evaluation_claims,
                    &new_basefold_proof,
                    &mut SP1GlobalContext::default_challenger(),
                )
                .unwrap();
        })
        .unwrap();
    }

    #[cfg(not(feature = "nvidia-ntt"))]
    #[test]
    fn test_fused_dft_and_merkle_bottom5_matches_unfused() {
        use rand::{rngs::StdRng, SeedableRng};
        use sp1_gpu_cudart::run_sync_in_place;

        run_sync_in_place(|scope| {
            let tcs_prover = Poseidon2SP1Field16CudaProver::new(&scope);
            let encoder = CudaDftKoalaBear::default();
            let mut rng = StdRng::seed_from_u64(0x501f_05ed);

            // (lg_domain, lg_blowup, poly_count, chunk_cap)
            let cases = [
                (12u32, 2u32, 13usize, 13usize), // R2=10, R1_nz=2, single-chunk, non-mult-8
                (12u32, 2u32, 29usize, 8usize),  // R2=10, R1_nz=2, multi-chunk + sponge, non-mult-8
                (15u32, 2u32, 24usize, 8usize),  // R2=10, R1_nz=5, multi-chunk + sponge, mult-8
                (20u32, 2u32, 16usize, 16usize), // R2=10, R1_nz=10, single-chunk (recursion height)
                (21u32, 2u32, 19usize, 8usize), // R2=11, R1_nz=10, multi-chunk + sponge (core height)
            ];

            for (lg_domain, lg_blowup, poly_count, chunk_cap) in cases {
                let n = 1usize << lg_domain;
                let lg_ext = lg_domain + lg_blowup;
                let m = 1usize << lg_ext;
                let host_in = Tensor::<Felt>::rand(&mut rng, [poly_count, n]);
                let d_in = DeviceTensor::from_host(&host_in, &scope).unwrap().into_inner();

                // Reference: encode_batch + commit_tensors
                let mut dst = Tensor::<Felt, _>::with_sizes_in([poly_count, m], scope.clone());
                unsafe {
                    dst.assume_init();
                }
                encode_batch(encoder, lg_blowup, d_in.as_view(), &mut dst).unwrap();
                let (ref_commit, ref_data) = tcs_prover.commit_tensors(&dst).unwrap();
                drop(dst);

                // Fused chunked NTT Pass 2 + Merkle bottom-5
                let r1_max = 12u32.min(10 + lg_blowup);
                let r2 = 10u32.max(lg_ext.saturating_sub(r1_max));
                let r1 = lg_ext - r2;
                let height = lg_ext as usize;
                let stored_height = height - MERKLE_TRUNCATED_LEVELS;
                let mut tree = MerkleTree::<[Felt; 8], _>::uninit_truncated(
                    height,
                    stored_height,
                    scope.clone(),
                );
                let mut d_chunk =
                    Buffer::<Felt, TaskScope>::with_capacity_in(chunk_cap * m, scope.clone());
                let scratch_elems = if poly_count > chunk_cap { m * 16 } else { m * 2 };
                let mut d_sponge =
                    Buffer::<Felt, TaskScope>::with_capacity_in(scratch_elems, scope.clone());
                unsafe {
                    tree.assume_init();
                    d_chunk.assume_init();
                    d_sponge.assume_init();
                    sp1_gpu_cudart::CudaError::result_from_ffi(
                        sp1_gpu_cudart::sys::dft::batch_dft_and_merkle_bottom5(
                            tree.digests.as_mut_ptr() as *mut Felt,
                            d_chunk.as_mut_ptr(),
                            d_sponge.as_mut_ptr(),
                            d_in.as_ptr(),
                            lg_domain,
                            lg_blowup,
                            r1,
                            r2,
                            poly_count as u32,
                            chunk_cap as u32,
                            scope.handle(),
                        ),
                    )
                    .unwrap();
                }
                let (fused_commit, fused_data) =
                    tcs_prover.finalize_bottom5_tree(tree, poly_count).unwrap();

                assert_eq!(
                    fused_commit, ref_commit,
                    "commitment mismatch for lg_domain={lg_domain}, lg_blowup={lg_blowup}, \
                     poly_count={poly_count}, chunk_cap={chunk_cap}"
                );
                assert_eq!(fused_data.1, ref_data.1, "raw root mismatch");
                let ref_digests = DeviceBuffer::from_raw(ref_data.0.digests).to_host().unwrap();
                let fused_digests = DeviceBuffer::from_raw(fused_data.0.digests).to_host().unwrap();
                assert_eq!(
                    fused_digests.as_slice(),
                    ref_digests.as_slice(),
                    "tree digests mismatch for lg_domain={lg_domain}, poly_count={poly_count}"
                );
            }
        })
        .unwrap();
    }
}
