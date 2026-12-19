use crate::runtime::KernelPtr;

extern "C" {
    pub fn leaf_hash_merkle_tree_koala_bear_16_kernel() -> KernelPtr;
    pub fn leaf_hash_compress_bottom5_koala_bear_16_kernel() -> KernelPtr;
    pub fn leaf_hash_compress_bottom5_w8_256_koala_bear_16_kernel() -> KernelPtr;
    pub fn leaf_hash_compress_bottom5_w8_128_koala_bear_16_kernel() -> KernelPtr;
    pub fn leaf_hash_compress_bottom5_w8_64_koala_bear_16_kernel() -> KernelPtr;
    pub fn leaf_hash_compress_full_koala_bear_16_kernel() -> KernelPtr;
    pub fn compress_merkle_tree_koala_bear_16_kernel() -> KernelPtr;
    pub fn compress_multi_levels_koala_bear_16_kernel() -> KernelPtr;
    pub fn compress_top_levels_koala_bear_16_kernel() -> KernelPtr;
    pub fn compute_paths_merkle_tree_koala_bear_16_kernel() -> KernelPtr;
    pub fn recompute_bottom_paths_merkle_tree_koala_bear_16_kernel() -> KernelPtr;
    pub fn recompute_bottom_paths_from_subtrees_merkle_tree_koala_bear_16_kernel() -> KernelPtr;
    pub fn compute_openings_merkle_tree_koala_bear_16_kernel() -> KernelPtr;

    pub fn leaf_hash_merkle_tree_bn254_kernel() -> KernelPtr;
    pub fn compress_merkle_tree_bn254_kernel() -> KernelPtr;
    pub fn compress_top_levels_bn254_kernel() -> KernelPtr;
    pub fn compute_paths_merkle_tree_bn254_kernel() -> KernelPtr;
    pub fn recompute_bottom_paths_merkle_tree_bn254_kernel() -> KernelPtr;
    pub fn recompute_bottom_paths_from_subtrees_merkle_tree_bn254_kernel() -> KernelPtr;
    pub fn compute_openings_merkle_tree_bn254_kernel() -> KernelPtr;

    pub fn compute_openings_direct_merkle_tree_kernel() -> KernelPtr;
    pub fn compute_openings_from_subtrees_merkle_tree_kernel() -> KernelPtr;
}
