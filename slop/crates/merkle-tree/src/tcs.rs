use std::error::Error;
use std::fmt::Debug;

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use slop_algebra::{AbstractField, PrimeField32};
use slop_alloc::Backend;
use slop_challenger::IopCtx;
use slop_commit::Message;
use slop_futures::OwnedBorrow;
use slop_symmetric::{CryptographicHasher, PseudoCompressionFunction};
use slop_tensor::Tensor;

/// Trait for tensor commitment scheme provers.
pub trait TensorCsProver<GC: IopCtx, A: Backend>: 'static + Send + Sync {
    type ProverData: 'static + Send + Sync + Debug + Clone;
    type ProverError: Error;

    /// Commit to a batch of tensors of the same shape.
    ///
    /// The prover is free to choose which dimension index is supported.
    #[allow(clippy::type_complexity)]
    fn commit_tensors<T>(
        &self,
        tensors: Message<T>,
    ) -> Result<(GC::Digest, Self::ProverData), Self::ProverError>
    where
        T: OwnedBorrow<Tensor<GC::F, A>>;

    /// Prove openings at a list of indices.
    fn prove_openings_at_indices(
        &self,
        data: Self::ProverData,
        indices: &[usize],
    ) -> Result<MerkleTreeTcsProof<GC::Digest>, Self::ProverError>;
}

/// Trait for computing openings at indices.
pub trait ComputeTcsOpenings<GC: IopCtx, A: Backend>: TensorCsProver<GC, A> {
    fn compute_openings_at_indices<T>(
        &self,
        tensors: Message<T>,
        indices: &[usize],
    ) -> Tensor<GC::F>
    where
        T: OwnedBorrow<Tensor<GC::F, A>>;
}

/// An opening of a tensor commitment scheme.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(bound(serialize = "", deserialize = ""))]
pub struct MerkleTreeOpeningAndProof<GC: IopCtx> {
    /// The claimed values of the opening.
    pub values: Tensor<GC::F>,
    /// The proof of the opening.
    pub proof: MerkleTreeTcsProof<GC::Digest>,
}

/// A merkle tree Tensor commitment scheme.
///
/// A tensor commitment scheme based on merkleizing the committed tensors at a given dimension,
/// which the prover is free to choose.
#[derive(Debug, Clone, Copy)]
pub struct MerkleTreeTcs<GC: IopCtx> {
    pub hasher: GC::Hasher,
    pub compressor: GC::Compressor,
}

#[derive(Debug, Clone, Copy, thiserror::Error)]
pub enum MerkleTreeTcsError {
    #[error("root mismatch")]
    RootMismatch,
    #[error("proof has incorrect shape")]
    IncorrectShape,
    #[error("width or height inconsistent with commitment")]
    InconsistentCommitmentShape,
    #[error("incorrect log height: expected {expected}, got {actual}")]
    IncorrectLogHeight { expected: usize, actual: usize },
    #[error("incorrect width: expected {expected}, got {actual}")]
    IncorrectWidth { expected: usize, actual: usize },
    #[error("base field overflow")]
    BaseFieldOverflow,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MerkleTreeTcsProof<T> {
    pub merkle_root: T,
    pub log_tensor_height: usize,
    pub width: usize,
    pub paths: Tensor<T>,
}

impl<GC: IopCtx> Default for MerkleTreeTcs<GC> {
    #[inline]
    fn default() -> Self {
        let (hasher, compressor) = GC::default_hasher_and_compressor();
        Self { hasher, compressor }
    }
}

impl<GC: IopCtx> MerkleTreeTcs<GC> {
    pub fn verify_tensor_openings(
        &self,
        commit: &GC::Digest,
        indices: &[usize],
        opening: &Tensor<GC::F>,
        expected_width: usize,
        expected_log_height: usize,
        proof: &MerkleTreeTcsProof<GC::Digest>,
    ) -> Result<(), MerkleTreeTcsError> {
        if proof.width != expected_width {
            return Err(MerkleTreeTcsError::IncorrectWidth {
                expected: expected_width,
                actual: proof.width,
            });
        }
        if proof.log_tensor_height != expected_log_height {
            return Err(MerkleTreeTcsError::IncorrectLogHeight {
                expected: expected_log_height,
                actual: proof.log_tensor_height,
            });
        }

        let expected_path_len = proof.log_tensor_height;
        if !proof.paths.has_valid_shape()
            || !opening.has_valid_shape()
            || proof.paths.dimensions.sizes().len() != 2
            || opening.dimensions.sizes().len() != 2
        {
            return Err(MerkleTreeTcsError::IncorrectShape);
        }
        if indices.len() != proof.paths.dimensions.sizes()[0] {
            return Err(MerkleTreeTcsError::IncorrectShape);
        }
        if indices.len() != opening.dimensions.sizes()[0] {
            return Err(MerkleTreeTcsError::IncorrectShape);
        }

        if !indices.is_empty()
            && (proof.paths.dimensions.sizes()[1] != expected_path_len
                || opening.dimensions.sizes()[1] != expected_width)
        {
            return Err(MerkleTreeTcsError::IncorrectShape);
        }

        // Adjacent leaves share the top of their Merkle paths. Keep the most recent
        // ordered child pair and its compression at each level, local to this batch.
        // Every sibling is still checked, even for duplicate indices.
        let mut order = (0..indices.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| indices[i]);
        // Keep enough batches to use wider pools while limiting each worker's serial work.
        let batch_size =
            indices.len().div_ceil(rayon::current_num_threads()).clamp(1, 32).next_power_of_two();
        order.par_chunks(batch_size).try_for_each(|batch| {
            let mut previous = vec![None; expected_path_len];
            for &i in batch {
                let values = opening.get(i).unwrap().as_slice();
                let path = proof.paths.get(i).unwrap().as_slice();
                let mut root = self.hasher.hash_iter_slices([values]);
                let mut index = indices[i];
                for (level, &sibling) in path.iter().enumerate() {
                    let cached = &mut previous[level];
                    let children = if index & 1 == 0 { [root, sibling] } else { [sibling, root] };
                    root = match *cached {
                        Some((pair, parent)) if pair == children => parent,
                        _ => {
                            let parent = self.compressor.compress(children);
                            *cached = Some((children, parent));
                            parent
                        }
                    };
                    index >>= 1;
                }
                if root != proof.merkle_root {
                    return Err(MerkleTreeTcsError::RootMismatch);
                }
                if index != 0 {
                    return Err(MerkleTreeTcsError::IncorrectShape);
                }
            }
            Ok(())
        })?;

        if proof.log_tensor_height >= GC::F::ORDER_U32 as usize
            || proof.width >= GC::F::ORDER_U32 as usize
        {
            return Err(MerkleTreeTcsError::BaseFieldOverflow);
        }

        // Hash the proof metadata in with the Merkle root to get the expected commitment.
        let hash = self.hasher.hash_slice(&[
            GC::F::from_canonical_usize(proof.log_tensor_height),
            GC::F::from_canonical_usize(proof.width),
        ]);
        let expected_commit = self.compressor.compress([proof.merkle_root, hash]);

        if expected_commit != *commit {
            return Err(MerkleTreeTcsError::InconsistentCommitmentShape);
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use slop_koala_bear::{KoalaBear as F, KoalaBearDegree4Duplex as GC};

    #[test]
    fn every_repeated_opening_and_sibling_must_match() {
        let tcs = MerkleTreeTcs::<GC>::default();
        let values = [F::zero(), F::one(), F::two(), F::from_canonical_u32(3)];
        let leaves = values.map(|v| tcs.hasher.hash_slice(&[v]));
        let parents = [
            tcs.compressor.compress([leaves[0], leaves[1]]),
            tcs.compressor.compress([leaves[2], leaves[3]]),
        ];
        let root = tcs.compressor.compress(parents);
        let metadata = tcs.hasher.hash_slice(&[F::two(), F::one()]);
        let commit = tcs.compressor.compress([root, metadata]);

        // Exercise both branch directions and a final short batch.
        let indices = (0..65).map(|i| (i * 3) % 4).collect::<Vec<_>>();
        let mut openings =
            Tensor::from(indices.iter().map(|&i| values[i]).collect::<Vec<_>>()).reshape([65, 1]);
        let paths = indices.iter().flat_map(|&i| [leaves[i ^ 1], parents[(i >> 1) ^ 1]]);
        let mut proof = MerkleTreeTcsProof {
            merkle_root: root,
            log_tensor_height: 2,
            width: 1,
            paths: Tensor::from(paths.collect::<Vec<_>>()).reshape([65, 2]),
        };
        tcs.verify_tensor_openings(&commit, &indices, &openings, 1, 2, &proof).unwrap();

        for row in [0, 4, 31, 32, 63, 64] {
            openings.storage.as_mut_slice()[row] += F::one();
            assert!(matches!(
                tcs.verify_tensor_openings(&commit, &indices, &openings, 1, 2, &proof),
                Err(MerkleTreeTcsError::RootMismatch)
            ));
            openings.storage.as_mut_slice()[row] -= F::one();
            for level in 0..2 {
                proof.paths.storage.as_mut_slice()[2 * row + level][0] += F::one();
                assert!(matches!(
                    tcs.verify_tensor_openings(&commit, &indices, &openings, 1, 2, &proof),
                    Err(MerkleTreeTcsError::RootMismatch)
                ));
                proof.paths.storage.as_mut_slice()[2 * row + level][0] -= F::one();
            }
        }
        let mut invalid = indices;
        invalid[64] += 4;
        assert!(matches!(
            tcs.verify_tensor_openings(&commit, &invalid, &openings, 1, 2, &proof),
            Err(MerkleTreeTcsError::IncorrectShape)
        ));
    }
}
