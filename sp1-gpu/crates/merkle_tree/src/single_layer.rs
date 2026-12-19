use std::marker::PhantomData;

use slop_algebra::{AbstractField, Field};
use slop_alloc::CpuBackend;
use slop_alloc::{mem::CopyError, Buffer, HasBackend};
use slop_bn254::{bn254_poseidon2_rc3, Bn254Fr, BNGC};
use slop_challenger::IopCtx;
use slop_merkle_tree::MerkleTreeTcsProof;
use slop_symmetric::{CryptographicHasher, PseudoCompressionFunction};
use slop_tensor::Tensor;
use sp1_gpu_cudart::{
    args,
    sys::{
        merkle_tree::{
            compress_merkle_tree_bn254_kernel, compress_merkle_tree_koala_bear_16_kernel,
            compress_multi_levels_koala_bear_16_kernel, compress_top_levels_bn254_kernel,
            compress_top_levels_koala_bear_16_kernel, compute_openings_direct_merkle_tree_kernel,
            compute_openings_from_subtrees_merkle_tree_kernel,
            compute_openings_merkle_tree_bn254_kernel,
            compute_openings_merkle_tree_koala_bear_16_kernel,
            compute_paths_merkle_tree_bn254_kernel, compute_paths_merkle_tree_koala_bear_16_kernel,
            leaf_hash_compress_bottom5_koala_bear_16_kernel,
            leaf_hash_compress_bottom5_w8_128_koala_bear_16_kernel,
            leaf_hash_compress_bottom5_w8_256_koala_bear_16_kernel,
            leaf_hash_compress_bottom5_w8_64_koala_bear_16_kernel,
            leaf_hash_compress_full_koala_bear_16_kernel, leaf_hash_merkle_tree_bn254_kernel,
            leaf_hash_merkle_tree_koala_bear_16_kernel,
            recompute_bottom_paths_from_subtrees_merkle_tree_bn254_kernel,
            recompute_bottom_paths_from_subtrees_merkle_tree_koala_bear_16_kernel,
            recompute_bottom_paths_merkle_tree_bn254_kernel,
            recompute_bottom_paths_merkle_tree_koala_bear_16_kernel,
        },
        runtime::{Dim3, KernelPtr},
    },
    CudaError, DeviceTensor, TaskScope,
};
use sp1_primitives::{SP1ExtensionField, SP1Field, SP1GlobalContext};
use thiserror::Error;

use crate::{MerkleTree, MerkleTreeHasher, MERKLE_TRUNCATED_LEVELS, MIN_TRUNCATED_HEIGHT};

/// # Safety
///
/// The implementor must make sure that the kernel signatures are the same as the ones expected
/// by [`MerkleTreeSingleLayerProver`].
pub unsafe trait MerkleTreeSingleLayerKernels<GC: IopCtx>: 'static + Send + Sync {
    fn leaf_hash_kernel() -> KernelPtr;

    fn leaf_hash_compress_bottom5_kernel() -> Option<KernelPtr> {
        None
    }

    fn leaf_hash_compress_bottom5_w8_256_kernel() -> Option<KernelPtr> {
        None
    }

    fn leaf_hash_compress_bottom5_w8_128_kernel() -> Option<KernelPtr> {
        None
    }

    fn leaf_hash_compress_bottom5_w8_64_kernel() -> Option<KernelPtr> {
        None
    }

    fn leaf_hash_compress_full_kernel() -> Option<KernelPtr> {
        None
    }

    fn compress_layer_kernel() -> KernelPtr;

    fn compress_multi_levels_kernel() -> Option<KernelPtr> {
        None
    }

    fn compress_top_levels_kernel() -> KernelPtr;

    fn compress_top_levels_block_dim(start_layer: usize) -> usize {
        1usize << start_layer
    }

    fn compute_paths_kernel() -> KernelPtr;

    fn recompute_bottom_paths_kernel() -> KernelPtr;

    fn recompute_bottom_paths_block_dim(bottom: usize) -> usize {
        (1usize << bottom).min(256)
    }

    fn recompute_bottom_paths_smem(bottom: usize, digest_size: usize) -> usize {
        (2 * (1usize << bottom) - 2) * digest_size
    }

    fn recompute_bottom_paths_from_subtrees_kernel() -> KernelPtr;

    fn recompute_bottom_paths_from_subtrees_block_dim(bottom: usize) -> usize {
        (1usize << bottom).min(256)
    }

    fn compute_openings_kernel() -> KernelPtr;
}

pub trait Hasher<F: Field, const WIDTH: usize>: 'static + Send + Sync {
    fn hasher() -> MerkleTreeHasher<F, CpuBackend, WIDTH>;
}

pub struct MerkleTreeSingleLayerProver<GC, W: Field, K, H, const WIDTH: usize> {
    hasher_device: MerkleTreeHasher<W, TaskScope, WIDTH>,
    _marker: PhantomData<(GC, K, H)>,
}

#[derive(Debug, Clone, Copy, Error)]
pub enum SingleLayerMerkleTreeProverError {
    #[error("cuda error: {0}")]
    Cuda(#[from] CudaError),
    #[error("copy error: {0}")]
    Copy(#[from] CopyError),
}

type ProverError = SingleLayerMerkleTreeProverError;
pub type MerkleTreeProverData<Digest> = (MerkleTree<Digest, TaskScope>, Digest, usize, usize);

/// Because the single implementation of this trait is generic over many parameters that don't need
/// to be propagated up the stack, this trait defines the minimal API necessary to interact with the
/// Merkle tree prover and is generic only in the IopCtx.
pub trait CudaTcsProver<GC: IopCtx>: Send + Sync + 'static {
    fn new(scope: &TaskScope) -> Self
    where
        Self: Sized;

    fn enqueue_commit_tensors(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<MerkleTree<GC::Digest, TaskScope>, ProverError>;

    fn commit_tensors(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<(GC::Digest, MerkleTreeProverData<GC::Digest>), ProverError>;

    /// Compress the remaining stored levels (`stored_height - 1` down to `0`) of a truncated
    /// Merkle tree whose `stored_height` layer has already been populated, and compute the
    /// length/width-bound commitment.
    fn finalize_bottom5_tree(
        &self,
        tree: MerkleTree<GC::Digest, TaskScope>,
        total_width: usize,
    ) -> Result<(GC::Digest, MerkleTreeProverData<GC::Digest>), ProverError>;

    /// Enqueue parallel multi-level compression from `stored_height` down to `fused_top =
    /// stored_height.min(10)` without syncing, returning `fused_top` so a fused caller can
    /// finish the top `0..fused_top` levels in its own kernel.
    fn enqueue_compress_multi_to_top(
        &self,
        tree: &mut MerkleTree<GC::Digest, TaskScope>,
    ) -> Result<usize, ProverError>;

    /// `leaf_tensor` must hold the values the tree was committed from. Truncated trees rehash
    /// the queried leaves' subtrees from it to reproduce the bottom path siblings.
    fn prove_openings_at_indices(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Result<MerkleTreeTcsProof<GC::Digest>, ProverError>;

    fn compute_openings_at_indices(
        &self,
        tensors: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Tensor<GC::F>;

    /// Enqueue gathering openings for `tensor` at `(indices[i] >> index_shift)` into
    /// `out[out_offset .. out_offset + indices.len() * tensor.sizes()[0]]` without syncing.
    fn enqueue_openings_into(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::F, TaskScope>,
        out_offset: usize,
    );

    /// Enqueue computing Merkle paths for `data` / `leaf_tensor` at `(indices[i] >> index_shift)`
    /// into `out[out_offset .. out_offset + indices.len() * data.0.height]` without syncing.
    fn enqueue_paths_into(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::Digest, TaskScope>,
        out_offset: usize,
    ) -> Result<(), ProverError>;

    /// Enqueue gathering openings from a compact
    /// `[indices.len(), data.3, 1 << data.0.truncated_levels()]` subtrees buffer into
    /// `out[out_offset .. out_offset + indices.len() * data.3]` without syncing.
    fn enqueue_openings_from_subtrees_into(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        subtrees: &Buffer<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::F, TaskScope>,
        out_offset: usize,
    );

    /// Enqueue computing Merkle paths for `data` from a compact
    /// `[indices.len(), data.3, 1 << data.0.truncated_levels()]` subtrees buffer
    /// into `out[out_offset .. out_offset + indices.len() * data.0.height]` without syncing.
    fn enqueue_paths_from_subtrees_into(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        subtrees: &Buffer<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::Digest, TaskScope>,
        out_offset: usize,
    ) -> Result<(), ProverError>;
}

impl<GC: IopCtx, W, K, H, const WIDTH: usize> CudaTcsProver<GC>
    for MerkleTreeSingleLayerProver<GC, W, K, H, WIDTH>
where
    W: Field,
    K: MerkleTreeSingleLayerKernels<GC>,
    H: Hasher<W, WIDTH>,
{
    fn new(scope: &TaskScope) -> Self {
        let hasher = H::hasher();
        let hasher_device = hasher.to_device_sync(scope).unwrap();
        Self { hasher_device, _marker: PhantomData }
    }

    fn enqueue_commit_tensors(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<MerkleTree<GC::Digest, TaskScope>, ProverError> {
        let scope = tensor.backend();
        let hasher_device = &self.hasher_device;

        let height = tensor.sizes()[1].ilog2() as usize;
        let width = tensor.sizes()[0];

        assert_eq!(1 << height, tensor.sizes()[1], "Height must be a power of two");
        assert_eq!(tensor.sizes().len(), 2, "Tensor must be 2D");

        let tree = if height >= MIN_TRUNCATED_HEIGHT
            && MERKLE_TRUNCATED_LEVELS == 5
            && K::leaf_hash_compress_bottom5_kernel().is_some()
        {
            // Fused path: hash leaves and reduce bottom 5 levels in SMEM directly into
            // the truncated tree buffer (zero full-tree allocation, zero truncation D2D copy).
            let stored_height = height - MERKLE_TRUNCATED_LEVELS;
            let mut tree =
                MerkleTree::<GC::Digest, _>::uninit_truncated(height, stored_height, scope.clone());
            unsafe {
                tree.assume_init();
                let (kernel, block_dim, grid_dim, smem_bytes) = if width == 8
                    && height <= 15
                    && K::leaf_hash_compress_bottom5_w8_64_kernel().is_some()
                {
                    // 64 leaves -> 2 stored digests per block: high parallelism for small trees.
                    (
                        K::leaf_hash_compress_bottom5_w8_64_kernel().unwrap(),
                        64usize,
                        (1usize << stored_height) / 2,
                        0usize,
                    )
                } else if width == 8
                    && height <= 17
                    && K::leaf_hash_compress_bottom5_w8_128_kernel().is_some()
                {
                    // 128 leaves -> 4 stored digests per warp, 2 KiB dynamic SMEM per warp.
                    // 2 warps/CTA (64 threads, 4 KiB SMEM -> 16 CTAs/SM = 32 warps/SM) is
                    // 1.7x-2.1x faster than 512/warp on h=16..17 FRI trees.
                    let warps_per_block = 2usize;
                    let stored_per_block = 4usize * warps_per_block;
                    (
                        K::leaf_hash_compress_bottom5_w8_128_kernel().unwrap(),
                        32usize * warps_per_block,
                        (1usize << stored_height) / stored_per_block,
                        2048usize * warps_per_block,
                    )
                } else if width == 8
                    && K::leaf_hash_compress_bottom5_w8_256_kernel().is_some()
                {
                    // 256 leaves -> 8 stored digests per warp, 3 KiB dynamic SMEM per warp.
                    let warps_per_block = 2usize;
                    let stored_per_block = 8usize * warps_per_block;
                    (
                        K::leaf_hash_compress_bottom5_w8_256_kernel().unwrap(),
                        32usize * warps_per_block,
                        (1usize << stored_height) / stored_per_block,
                        3072usize * warps_per_block,
                    )
                } else {
                    // General-width CHUNKS=2: 128 leaves -> 4 stored digests per warp, 2 KiB SMEM/warp.
                    // Doubles grid parallelism and allows up to 20 CTAs/SM (40 warps/SM = 83% occ).
                    let warps_per_block = 2usize;
                    let stored_per_block = 4usize * warps_per_block;
                    (
                        K::leaf_hash_compress_bottom5_kernel().unwrap(),
                        32usize * warps_per_block,
                        (1usize << stored_height) / stored_per_block,
                        2048usize * warps_per_block,
                    )
                };
                let args = args!(
                    hasher_device.as_raw(),
                    tensor.as_ptr(),
                    tree.digests.as_mut_ptr(),
                    width,
                    height
                );
                scope.launch_kernel(kernel, grid_dim, block_dim, &args, smem_bytes)?;
            }

            // Compress remaining stored levels: multi-level fused down to layer 10, then top <= 10.
            let fused_top = stored_height.min(10);
            if K::compress_multi_levels_kernel().is_some() {
                let mut k = stored_height;
                while k > fused_top {
                    let top_layer = k - 1;
                    let num_levels = (k - fused_top).min(4);
                    let grid_dim: Dim3 = ((1u32 << top_layer) / 256u32, 1, 1).into();
                    let block_dim: Dim3 = (256u32, 1, 1).into();
                    let args = args!(
                        hasher_device.as_raw(),
                        tree.digests.as_mut_ptr(),
                        top_layer,
                        num_levels
                    );
                    unsafe {
                        scope.launch_kernel(
                            K::compress_multi_levels_kernel().unwrap(),
                            grid_dim,
                            block_dim,
                            &args,
                            0,
                        )?;
                    }
                    k -= num_levels;
                }
            } else {
                for k in (fused_top..stored_height).rev() {
                    let block_dim: Dim3 = (256u32, 1, 1).into();
                    let grid_dim: Dim3 = ((1u32 << k).div_ceil(block_dim.x), 1, 1).into();
                    let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), k);
                    unsafe {
                        scope.launch_kernel(
                            K::compress_layer_kernel(),
                            grid_dim,
                            block_dim,
                            &args,
                            0,
                        )?;
                    }
                }
            }
            if fused_top > 0 {
                let start_layer = fused_top - 1;
                let block_dim: Dim3 =
                    (K::compress_top_levels_block_dim(start_layer) as u32, 1, 1).into();
                let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), start_layer);
                unsafe {
                    scope.launch_kernel(
                        K::compress_top_levels_kernel(),
                        (1u32, 1, 1),
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }
            tree
        } else if height <= 9 && K::leaf_hash_compress_full_kernel().is_some() {
            // Single-block fused leaf hash + full compression for small trees (e.g. small FRI layers).
            let mut tree = MerkleTree::<GC::Digest, _>::uninit(height, scope.clone());
            unsafe {
                tree.assume_init();
                let block_dim = 1usize << height;
                let args = args!(
                    hasher_device.as_raw(),
                    tensor.as_ptr(),
                    tree.digests.as_mut_ptr(),
                    width,
                    height
                );
                scope.launch_kernel(
                    K::leaf_hash_compress_full_kernel().unwrap(),
                    1usize,
                    block_dim,
                    &args,
                    0,
                )?;
            }
            tree
        } else {
            let mut tree = MerkleTree::<GC::Digest, _>::uninit(height, scope.clone());
            unsafe {
                tree.assume_init();
                let block_dim = 256;
                let grid_dim = (1usize << height).div_ceil(block_dim);
                let args = args!(
                    hasher_device.as_raw(),
                    tensor.as_ptr(),
                    tree.digests.as_mut_ptr(),
                    width,
                    height
                );
                scope.launch_kernel(K::leaf_hash_kernel(), grid_dim, block_dim, &args, 0)?;
            }

            let fused_top = height.min(10);
            for k in (fused_top..height).rev() {
                let block_dim: Dim3 = (256u32, 1, 1).into();
                let grid_dim: Dim3 = ((1u32 << k).div_ceil(block_dim.x), 1, 1).into();
                let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), k);
                unsafe {
                    scope.launch_kernel(
                        K::compress_layer_kernel(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }
            if fused_top > 0 {
                let start_layer = fused_top - 1;
                let block_dim: Dim3 =
                    (K::compress_top_levels_block_dim(start_layer) as u32, 1, 1).into();
                let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), start_layer);
                unsafe {
                    scope.launch_kernel(
                        K::compress_top_levels_kernel(),
                        (1u32, 1, 1),
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }

            if height >= MIN_TRUNCATED_HEIGHT {
                let stored_height = height - MERKLE_TRUNCATED_LEVELS;
                let stored_len = (1usize << (stored_height + 1)) - 1;
                let mut digests = Buffer::with_capacity_in(stored_len, scope.clone());
                digests.extend_from_device_slice(&tree.digests[..stored_len])?;
                tree = MerkleTree { digests, height, stored_height };
            }
            tree
        };

        Ok(tree)
    }

    fn commit_tensors(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
    ) -> Result<(GC::Digest, MerkleTreeProverData<GC::Digest>), ProverError> {
        let scope = tensor.backend();
        let height = tensor.sizes()[1].ilog2() as usize;
        let tree = self.enqueue_commit_tensors(tensor)?;

        let (hasher, compressor) = GC::default_hasher_and_compressor();

        // Copy root digest from device to host synchronously
        let root = unsafe {
            let digests = tree.digests.owned_unchecked();
            digests[0].copy_into_host(scope)
        };

        let total_width = tensor.sizes()[0];
        let hash = hasher.hash_iter([
            GC::F::from_canonical_usize(height),
            GC::F::from_canonical_usize(total_width),
        ]);
        let compressed_root = compressor.compress([root, hash]);
        Ok((compressed_root, (tree, root, height, total_width)))
    }

    fn finalize_bottom5_tree(
        &self,
        mut tree: MerkleTree<GC::Digest, TaskScope>,
        total_width: usize,
    ) -> Result<(GC::Digest, MerkleTreeProverData<GC::Digest>), ProverError> {
        let scope = tree.backend().clone();
        let hasher_device = &self.hasher_device;
        let height = tree.height;
        let stored_height = tree.stored_height;

        let fused_top = stored_height.min(10);
        if K::compress_multi_levels_kernel().is_some() {
            let mut k = stored_height;
            while k > fused_top {
                let top_layer = k - 1;
                let num_levels = (k - fused_top).min(4);
                let grid_dim: Dim3 = ((1u32 << top_layer) / 256u32, 1, 1).into();
                let block_dim: Dim3 = (256u32, 1, 1).into();
                let args =
                    args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), top_layer, num_levels);
                unsafe {
                    scope.launch_kernel(
                        K::compress_multi_levels_kernel().unwrap(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
                k -= num_levels;
            }
        } else {
            for k in (fused_top..stored_height).rev() {
                let block_dim: Dim3 = (256u32, 1, 1).into();
                let grid_dim: Dim3 = ((1u32 << k).div_ceil(block_dim.x), 1, 1).into();
                let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), k);
                unsafe {
                    scope.launch_kernel(
                        K::compress_layer_kernel(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }
        }
        if fused_top > 0 {
            let start_layer = fused_top - 1;
            let block_dim: Dim3 =
                (K::compress_top_levels_block_dim(start_layer) as u32, 1, 1).into();
            let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), start_layer);
            unsafe {
                scope.launch_kernel(
                    K::compress_top_levels_kernel(),
                    (1u32, 1, 1),
                    block_dim,
                    &args,
                    0,
                )?;
            }
        }

        let (hasher, compressor) = GC::default_hasher_and_compressor();
        let root = unsafe {
            let digests = tree.digests.owned_unchecked();
            digests[0].copy_into_host(&scope)
        };
        let hash = hasher.hash_iter([
            GC::F::from_canonical_usize(height),
            GC::F::from_canonical_usize(total_width),
        ]);
        let compressed_root = compressor.compress([root, hash]);
        Ok((compressed_root, (tree, root, height, total_width)))
    }

    fn enqueue_compress_multi_to_top(
        &self,
        tree: &mut MerkleTree<GC::Digest, TaskScope>,
    ) -> Result<usize, ProverError> {
        let scope = tree.backend().clone();
        let hasher_device = &self.hasher_device;
        let stored_height = tree.stored_height;
        let fused_top = stored_height.min(10);
        if K::compress_multi_levels_kernel().is_some() {
            let mut k = stored_height;
            while k > fused_top {
                let top_layer = k - 1;
                let num_levels = (k - fused_top).min(4);
                let grid_dim: Dim3 = ((1u32 << top_layer) / 256u32, 1, 1).into();
                let block_dim: Dim3 = (256u32, 1, 1).into();
                let args =
                    args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), top_layer, num_levels);
                unsafe {
                    scope.launch_kernel(
                        K::compress_multi_levels_kernel().unwrap(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
                k -= num_levels;
            }
        } else {
            for k in (fused_top..stored_height).rev() {
                let block_dim: Dim3 = (256u32, 1, 1).into();
                let grid_dim: Dim3 = ((1u32 << k).div_ceil(block_dim.x), 1, 1).into();
                let args = args!(hasher_device.as_raw(), tree.digests.as_mut_ptr(), k);
                unsafe {
                    scope.launch_kernel(
                        K::compress_layer_kernel(),
                        grid_dim,
                        block_dim,
                        &args,
                        0,
                    )?;
                }
            }
        }
        Ok(fused_top)
    }

    fn enqueue_paths_into(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::Digest, TaskScope>,
        out_offset: usize,
    ) -> Result<(), ProverError> {
        let tree = &data.0;
        let height = tree.height;
        let bottom = tree.truncated_levels();
        assert_eq!(leaf_tensor.sizes()[1], 1 << height, "leaf tensor does not match the tree");
        assert_eq!(leaf_tensor.sizes()[0], data.3, "leaf tensor does not match the tree");
        let count = indices.len() * height;
        assert!(out_offset + count <= out.capacity(), "paths output buffer too small");
        if count == 0 {
            return Ok(());
        }
        let scope = out.backend().clone();
        unsafe {
            let out_ptr = out.as_mut_ptr().add(out_offset);
            if bottom > 0 {
                let shared_mem =
                    K::recompute_bottom_paths_smem(bottom, std::mem::size_of::<GC::Digest>());
                let width = leaf_tensor.sizes()[0];
                let args = args!(
                    self.hasher_device.as_raw(),
                    leaf_tensor.as_ptr(),
                    out_ptr,
                    indices.as_ptr(),
                    index_shift,
                    indices.len(),
                    width,
                    height,
                    bottom
                );
                scope.launch_kernel(
                    K::recompute_bottom_paths_kernel(),
                    indices.len(),
                    K::recompute_bottom_paths_block_dim(bottom),
                    &args,
                    shared_mem,
                )?;
            }

            if tree.stored_height > 0 {
                let block_dim = 256;
                let grid_dim = indices.len().div_ceil(block_dim);
                let args = args!(
                    out_ptr,
                    height,
                    bottom,
                    indices.as_ptr(),
                    index_shift + bottom,
                    indices.len(),
                    tree.digests.as_ptr(),
                    tree.stored_height
                );
                scope.launch_kernel(K::compute_paths_kernel(), grid_dim, block_dim, &args, 0)?;
            }
        }
        Ok(())
    }

    fn enqueue_openings_into(
        &self,
        tensor: &Tensor<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::F, TaskScope>,
        out_offset: usize,
    ) {
        let width = tensor.sizes()[0];
        let tensor_height = tensor.sizes()[1];
        let total = indices.len() * width;
        assert!(out_offset + total <= out.capacity(), "openings output buffer too small");
        if total == 0 {
            return;
        }
        let scope = out.backend().clone();
        unsafe {
            let out_ptr = out.as_mut_ptr().add(out_offset);
            let block_dim = 256usize;
            let grid_dim = total.div_ceil(block_dim);
            let args = args!(
                tensor.as_ptr(),
                out_ptr,
                indices.as_ptr(),
                index_shift,
                indices.len(),
                width,
                tensor_height
            );
            scope
                .launch_kernel(
                    compute_openings_direct_merkle_tree_kernel(),
                    grid_dim,
                    block_dim,
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    fn enqueue_openings_from_subtrees_into(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        subtrees: &Buffer<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::F, TaskScope>,
        out_offset: usize,
    ) {
        let width = data.3;
        let bottom = data.0.truncated_levels();
        assert_eq!(
            subtrees.len(),
            indices.len() * width * (1usize << bottom),
            "subtrees buffer does not match the tree"
        );
        let total = indices.len() * width;
        assert!(out_offset + total <= out.capacity(), "openings output buffer too small");
        if total == 0 {
            return;
        }
        let scope = out.backend().clone();
        unsafe {
            let out_ptr = out.as_mut_ptr().add(out_offset);
            let block_dim = 256usize;
            let grid_dim = total.div_ceil(block_dim);
            let args = args!(
                subtrees.as_ptr(),
                out_ptr,
                indices.as_ptr(),
                index_shift,
                indices.len(),
                width,
                bottom
            );
            scope
                .launch_kernel(
                    compute_openings_from_subtrees_merkle_tree_kernel(),
                    grid_dim,
                    block_dim,
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    fn enqueue_paths_from_subtrees_into(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        subtrees: &Buffer<GC::F, TaskScope>,
        indices: &Buffer<usize, TaskScope>,
        index_shift: usize,
        out: &mut Buffer<GC::Digest, TaskScope>,
        out_offset: usize,
    ) -> Result<(), ProverError> {
        let tree = &data.0;
        let height = tree.height;
        let bottom = tree.truncated_levels();
        let width = data.3;
        assert_eq!(
            subtrees.len(),
            indices.len() * width * (1usize << bottom),
            "subtrees buffer does not match the tree"
        );
        let count = indices.len() * height;
        assert!(out_offset + count <= out.capacity(), "paths output buffer too small");
        if count == 0 {
            return Ok(());
        }
        let scope = out.backend().clone();
        unsafe {
            let out_ptr = out.as_mut_ptr().add(out_offset);
            if bottom > 0 {
                let shared_mem =
                    K::recompute_bottom_paths_smem(bottom, std::mem::size_of::<GC::Digest>());
                let args = args!(
                    self.hasher_device.as_raw(),
                    subtrees.as_ptr(),
                    out_ptr,
                    indices.as_ptr(),
                    index_shift,
                    indices.len(),
                    width,
                    height,
                    bottom
                );
                scope.launch_kernel(
                    K::recompute_bottom_paths_from_subtrees_kernel(),
                    indices.len(),
                    K::recompute_bottom_paths_from_subtrees_block_dim(bottom),
                    &args,
                    shared_mem,
                )?;
            }

            if tree.stored_height > 0 {
                let block_dim = 256;
                let grid_dim = indices.len().div_ceil(block_dim);
                let args = args!(
                    out_ptr,
                    height,
                    bottom,
                    indices.as_ptr(),
                    index_shift + bottom,
                    indices.len(),
                    tree.digests.as_ptr(),
                    tree.stored_height
                );
                scope.launch_kernel(K::compute_paths_kernel(), grid_dim, block_dim, &args, 0)?;
            }
        }
        Ok(())
    }

    fn prove_openings_at_indices(
        &self,
        data: &MerkleTreeProverData<GC::Digest>,
        leaf_tensor: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Result<MerkleTreeTcsProof<GC::Digest>, ProverError> {
        let tree = &data.0;
        let height = tree.height;
        let scope = tree.backend();
        let mut indices_buffer = Buffer::<usize, _>::with_capacity_in(indices.len(), scope.clone());
        indices_buffer.extend_from_host_slice(indices)?;

        let mut paths =
            Tensor::<GC::Digest, _>::with_sizes_in([indices.len(), height], scope.clone());
        unsafe {
            paths.assume_init();
        }
        self.enqueue_paths_into(data, leaf_tensor, &indices_buffer, 0, &mut paths.storage, 0)?;
        let paths = DeviceTensor::from_raw(paths).to_host().unwrap();

        Ok(MerkleTreeTcsProof {
            paths,
            log_tensor_height: data.2,
            width: data.3,
            merkle_root: data.1,
        })
    }

    fn compute_openings_at_indices(
        &self,
        tensors: &Tensor<GC::F, TaskScope>,
        indices: &[usize],
    ) -> Tensor<GC::F> {
        let num_opening_values = tensors.sizes()[0];
        let scope = tensors.backend();
        let mut indices_buffer = Buffer::<usize, _>::with_capacity_in(indices.len(), scope.clone());
        indices_buffer.extend_from_host_slice(indices).unwrap();

        let mut openings =
            Tensor::<GC::F, _>::with_sizes_in([indices.len(), num_opening_values], scope.clone());
        unsafe {
            openings.assume_init();
        }
        self.enqueue_openings_into(tensors, &indices_buffer, 0, &mut openings.storage, 0);
        DeviceTensor::from_raw(openings).to_host().unwrap()
    }
}

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2SP1Field16Kernels;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2Bn254Kernels;

pub type Poseidon2SP1Field16CudaProver = MerkleTreeSingleLayerProver<
    SP1GlobalContext,
    SP1Field,
    Poseidon2SP1Field16Kernels,
    Poseidon2SP1Field16Hasher,
    16,
>;

pub type Poseidon2Bn254CudaProver = MerkleTreeSingleLayerProver<
    BNGC<SP1Field, SP1ExtensionField>,
    Bn254Fr,
    Poseidon2Bn254Kernels,
    Poseidon2Bn254Hasher,
    3,
>;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2SP1Field16Hasher;

#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Poseidon2Bn254Hasher;

impl Hasher<SP1Field, 16> for Poseidon2SP1Field16Hasher {
    fn hasher() -> MerkleTreeHasher<SP1Field, CpuBackend, 16> {
        MerkleTreeHasher::default()
    }
}

impl Hasher<Bn254Fr, 3> for Poseidon2Bn254Hasher {
    fn hasher() -> MerkleTreeHasher<Bn254Fr, CpuBackend, 3> {
        let (internal_round_constants, external_round_constants, diffusion_matrix_m1) =
            poseidon2_bn254_3_constants();
        MerkleTreeHasher::new(
            internal_round_constants.into(),
            external_round_constants.into(),
            diffusion_matrix_m1.into(),
            Bn254Fr::one(),
        )
    }
}

pub fn poseidon2_bn254_3_constants() -> (Vec<Bn254Fr>, Vec<[Bn254Fr; 3]>, Vec<Bn254Fr>) {
    const ROUNDS_F: usize = 8;
    const ROUNDS_P: usize = 56;
    let mut round_constants = bn254_poseidon2_rc3();
    let internal_start = ROUNDS_F / 2;
    let internal_end = (ROUNDS_F / 2) + ROUNDS_P;
    let internal_round_constants =
        round_constants.drain(internal_start..internal_end).map(|vec| vec[0]).collect::<Vec<_>>();
    let external_round_constants = round_constants;
    let diffusion_matrix_m1 = [Bn254Fr::one(), Bn254Fr::one(), Bn254Fr::two()].to_vec();
    (internal_round_constants, external_round_constants, diffusion_matrix_m1)
}

unsafe impl MerkleTreeSingleLayerKernels<SP1GlobalContext> for Poseidon2SP1Field16Kernels {
    #[inline]
    fn leaf_hash_kernel() -> KernelPtr {
        unsafe { leaf_hash_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn leaf_hash_compress_bottom5_kernel() -> Option<KernelPtr> {
        Some(unsafe { leaf_hash_compress_bottom5_koala_bear_16_kernel() })
    }

    #[inline]
    fn leaf_hash_compress_bottom5_w8_256_kernel() -> Option<KernelPtr> {
        Some(unsafe { leaf_hash_compress_bottom5_w8_256_koala_bear_16_kernel() })
    }

    #[inline]
    fn leaf_hash_compress_bottom5_w8_128_kernel() -> Option<KernelPtr> {
        Some(unsafe { leaf_hash_compress_bottom5_w8_128_koala_bear_16_kernel() })
    }

    #[inline]
    fn leaf_hash_compress_bottom5_w8_64_kernel() -> Option<KernelPtr> {
        Some(unsafe { leaf_hash_compress_bottom5_w8_64_koala_bear_16_kernel() })
    }

    #[inline]
    fn leaf_hash_compress_full_kernel() -> Option<KernelPtr> {
        Some(unsafe { leaf_hash_compress_full_koala_bear_16_kernel() })
    }

    #[inline]
    fn compress_layer_kernel() -> KernelPtr {
        unsafe { compress_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn compress_multi_levels_kernel() -> Option<KernelPtr> {
        Some(unsafe { compress_multi_levels_koala_bear_16_kernel() })
    }

    #[inline]
    fn compress_top_levels_kernel() -> KernelPtr {
        unsafe { compress_top_levels_koala_bear_16_kernel() }
    }

    #[inline]
    fn compress_top_levels_block_dim(start_layer: usize) -> usize {
        (1usize << start_layer).min(256)
    }

    #[inline]
    fn compute_paths_kernel() -> KernelPtr {
        unsafe { compute_paths_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn recompute_bottom_paths_kernel() -> KernelPtr {
        unsafe { recompute_bottom_paths_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn recompute_bottom_paths_block_dim(bottom: usize) -> usize {
        if bottom == 5 {
            32
        } else {
            (1usize << bottom).min(256)
        }
    }

    #[inline]
    fn recompute_bottom_paths_smem(bottom: usize, digest_size: usize) -> usize {
        if bottom == 5 {
            0
        } else {
            (2 * (1usize << bottom) - 2) * digest_size
        }
    }

    #[inline]
    fn recompute_bottom_paths_from_subtrees_kernel() -> KernelPtr {
        unsafe { recompute_bottom_paths_from_subtrees_merkle_tree_koala_bear_16_kernel() }
    }

    #[inline]
    fn recompute_bottom_paths_from_subtrees_block_dim(bottom: usize) -> usize {
        if bottom == 5 {
            32
        } else {
            (1usize << bottom).min(256)
        }
    }

    #[inline]
    fn compute_openings_kernel() -> KernelPtr {
        unsafe { compute_openings_merkle_tree_koala_bear_16_kernel() }
    }
}

unsafe impl MerkleTreeSingleLayerKernels<BNGC<SP1Field, SP1ExtensionField>>
    for Poseidon2Bn254Kernels
{
    #[inline]
    fn leaf_hash_kernel() -> KernelPtr {
        unsafe { leaf_hash_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn compress_layer_kernel() -> KernelPtr {
        unsafe { compress_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn compress_top_levels_kernel() -> KernelPtr {
        unsafe { compress_top_levels_bn254_kernel() }
    }

    #[inline]
    fn compute_paths_kernel() -> KernelPtr {
        unsafe { compute_paths_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn recompute_bottom_paths_kernel() -> KernelPtr {
        unsafe { recompute_bottom_paths_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn recompute_bottom_paths_from_subtrees_kernel() -> KernelPtr {
        unsafe { recompute_bottom_paths_from_subtrees_merkle_tree_bn254_kernel() }
    }

    #[inline]
    fn compute_openings_kernel() -> KernelPtr {
        unsafe { compute_openings_merkle_tree_bn254_kernel() }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use slop_commit::Message;
    use slop_futures::queue::WorkerQueue;
    use slop_multilinear::Mle;
    use slop_stacked::interleave_multilinears_with_fixed_rate;
    use sp1_gpu_cudart::{run_in_place, PinnedBuffer};
    use sp1_hypercube::prover::{DefaultTraceGenerator, ProverSemaphore, TraceGenerator};

    use sp1_core_machine::io::SP1Stdin;
    use sp1_gpu_jagged_tracegen::test_utils::tracegen_setup::{
        self, CORE_MAX_LOG_ROW_COUNT, LOG_STACKING_HEIGHT,
    };
    use sp1_gpu_jagged_tracegen::{full_tracegen, CORE_MAX_TRACE_SIZE};
    use sp1_gpu_utils::Felt;

    use super::*;
    use slop_merkle_tree::{ComputeTcsOpenings, TensorCsProver};

    #[test]
    fn outer_poseidon2_matches_cpu_across_packed_limb_boundaries() {
        use slop_merkle_tree::BnProver;

        sp1_gpu_cudart::run_sync_in_place(|scope| {
            let cpu = BnProver::<SP1Field, SP1ExtensionField>::default();
            let gpu = Poseidon2Bn254CudaProver::new(&scope);
            for width in 1..=17 {
                // Four strided rows exercise zero, maximal, single-bit and mixed digits.
                let rows = (0..4 * width)
                    .map(|i| match i / width {
                        0 => SP1Field::zero(),
                        1 => -SP1Field::one(),
                        2 => SP1Field::from_canonical_u32(1 << ((i % width * 7) % 31)),
                        _ => -SP1Field::from_canonical_usize(i + 1),
                    })
                    .collect::<Tensor<_>>()
                    .reshape([4, width]);
                let device = DeviceTensor::from_host(&rows.transpose(), &scope).unwrap();
                let (expected, _) = cpu.commit_tensors([rows].into_iter().collect()).unwrap();
                let (actual, _) = gpu.commit_tensors(&device.into_inner()).unwrap();
                assert_eq!(actual, expected, "row width {width}");
            }
        })
        .unwrap();
    }

    #[test]
    fn enqueued_openings_and_paths_run_on_the_stream_of_their_output() {
        use sp1_gpu_cudart::run_sync_in_place;

        run_sync_in_place(|scope| {
            let prover = Poseidon2SP1Field16CudaProver::new(&scope);
            let height = 1 << MIN_TRUNCATED_HEIGHT;
            let leaves = (1..=4 * height)
                .map(SP1Field::from_canonical_usize)
                .collect::<Tensor<_>>()
                .reshape([4, height]);
            let leaves = DeviceTensor::from_host(&leaves, &scope).unwrap().into_inner();
            let (_, data) = prover.commit_tensors(&leaves).unwrap();
            let indices = [5, height - 3];
            let openings = prover.compute_openings_at_indices(&leaves, &indices);
            let paths = prover.prove_openings_at_indices(&data, &leaves, &indices).unwrap().paths;

            scope.sleep(std::time::Duration::from_millis(100));
            run_sync_in_place(|other| {
                let mut device_indices = Buffer::with_capacity_in(indices.len(), other.clone());
                device_indices.extend_from_host_slice(&indices).unwrap();
                let mut device_openings =
                    Buffer::with_capacity_in(openings.total_len(), other.clone());
                let mut device_paths = Buffer::with_capacity_in(paths.total_len(), other);
                device_openings.write_bytes(0, size_of_val(openings.as_slice())).unwrap();
                device_paths.write_bytes(0, size_of_val(paths.as_slice())).unwrap();
                prover.enqueue_openings_into(&leaves, &device_indices, 0, &mut device_openings, 0);
                prover
                    .enqueue_paths_into(&data, &leaves, &device_indices, 0, &mut device_paths, 0)
                    .unwrap();
                unsafe {
                    assert_eq!(device_openings.copy_into_host_vec(), openings.as_slice());
                    assert_eq!(device_paths.copy_into_host_vec(), paths.as_slice());
                }
            })
            .unwrap();
        })
        .unwrap();
    }

    #[tokio::test]
    async fn test_poseidon2_koala_bear_16() {
        let (machine, record, program) =
            tracegen_setup::setup(&test_artifacts::FIBONACCI_ELF, SP1Stdin::new()).await;

        run_in_place(|scope| async move {
            let old_prover = slop_merkle_tree::Poseidon2KoalaBear16Prover::default();

            // Generate traces using the host tracegen.
            let semaphore = ProverSemaphore::new(1);
            let trace_generator = DefaultTraceGenerator::new_in(machine.clone(), CpuBackend);
            let old_traces = trace_generator
                .generate_traces(
                    program.clone(),
                    record.clone(),
                    CORE_MAX_LOG_ROW_COUNT as usize,
                    semaphore.clone(),
                )
                .await;

            let preprocessed_traces = old_traces.preprocessed_traces.clone();

            let message = preprocessed_traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let interleaved_message =
                interleave_multilinears_with_fixed_rate(32, message, LOG_STACKING_HEIGHT);

            let interleaved_message = interleaved_message
                .into_iter()
                .map(|x| x.as_ref().guts().clone())
                .collect::<Message<_>>();

            let (old_preprocessed_commitment, old_prover_data) =
                old_prover.commit_tensors(interleaved_message.clone()).unwrap();

            let new_semaphore = ProverSemaphore::new(1);
            let capacity = CORE_MAX_TRACE_SIZE as usize;
            let buffer = PinnedBuffer::<Felt>::with_capacity(capacity);
            let queue = Arc::new(WorkerQueue::new(vec![buffer]));
            let buffer = queue.pop().await.unwrap();

            let (_, new_traces, _, _) = full_tracegen(
                &machine,
                program,
                Arc::new(record),
                &buffer,
                CORE_MAX_TRACE_SIZE as usize,
                LOG_STACKING_HEIGHT,
                CORE_MAX_LOG_ROW_COUNT,
                &scope,
                new_semaphore.clone(),
                false,
            )
            .await;
            let new_traces = Arc::new(new_traces);

            let tensor_prover = Poseidon2SP1Field16CudaProver::new(&scope);

            let (new_preprocessed_commit, new_cuda_prover_data) = tensor_prover
                .commit_tensors(&new_traces.dense().preprocessed_tensor(LOG_STACKING_HEIGHT))
                .unwrap();

            assert_eq!(new_preprocessed_commit, old_preprocessed_commitment);

            let indices = vec![42, 7];

            let old_proof =
                old_prover.prove_openings_at_indices(old_prover_data.clone(), &indices).unwrap();

            let old_openings =
                old_prover.compute_openings_at_indices(interleaved_message, &indices);

            let new_openings = tensor_prover.compute_openings_at_indices(
                &new_traces.dense().preprocessed_tensor(LOG_STACKING_HEIGHT),
                &indices,
            );

            let new_proof = tensor_prover
                .prove_openings_at_indices(
                    &new_cuda_prover_data,
                    &new_traces.dense().preprocessed_tensor(LOG_STACKING_HEIGHT),
                    &indices,
                )
                .unwrap();

            assert_eq!(new_proof.merkle_root, old_proof.merkle_root);
            assert_eq!(new_proof.log_tensor_height, old_proof.log_tensor_height);
            assert_eq!(new_proof.width, old_proof.width);
            assert_eq!(new_proof.paths, old_proof.paths);
            assert_eq!(new_openings, old_openings);

            let (new_main_commit, new_cuda_prover_data) = tensor_prover
                .commit_tensors(&new_traces.dense().main_tensor(LOG_STACKING_HEIGHT))
                .unwrap();
            let message = old_traces
                .main_trace_data
                .traces
                .into_iter()
                .filter_map(|mle| mle.1.into_inner())
                .map(|x| Clone::clone(x.as_ref()))
                .collect::<Message<Mle<_, _>>>();

            let interleaved_message =
                interleave_multilinears_with_fixed_rate(32, message, LOG_STACKING_HEIGHT);

            let interleaved_message = interleaved_message
                .into_iter()
                .map(|x| x.as_ref().guts().clone())
                .collect::<Message<_>>();

            let (old_main_commitment, old_prover_data) =
                old_prover.commit_tensors(interleaved_message.clone()).unwrap();

            assert_eq!(new_main_commit, old_main_commitment);

            let old_proof =
                old_prover.prove_openings_at_indices(old_prover_data.clone(), &indices).unwrap();

            let old_openings =
                old_prover.compute_openings_at_indices(interleaved_message, &indices);

            let new_openings = tensor_prover.compute_openings_at_indices(
                &new_traces.dense().main_tensor(LOG_STACKING_HEIGHT),
                &indices,
            );

            let new_proof = tensor_prover
                .prove_openings_at_indices(
                    &new_cuda_prover_data,
                    &new_traces.dense().main_tensor(LOG_STACKING_HEIGHT),
                    &indices,
                )
                .unwrap();

            assert_eq!(new_proof.merkle_root, old_proof.merkle_root);
            assert_eq!(new_proof.log_tensor_height, old_proof.log_tensor_height);
            assert_eq!(new_proof.width, old_proof.width);
            assert_eq!(new_proof.paths, old_proof.paths);
            assert_eq!(new_openings, old_openings);
        })
        .await
        .await
        .unwrap();
    }
}
