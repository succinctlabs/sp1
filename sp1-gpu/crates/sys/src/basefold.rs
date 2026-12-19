use crate::runtime::KernelPtr;

extern "C" {
    pub fn fold_codeword_koala_bear_kernel() -> KernelPtr;
    pub fn fold_leaves_to_leaves_koala_bear_kernel() -> KernelPtr;
    pub fn fold_leaves_to_leaves_dev_beta_koala_bear_kernel() -> KernelPtr;
    pub fn fold_leaves_final_koala_bear_kernel() -> KernelPtr;
    pub fn dot_even_ext_koala_bear_kernel() -> KernelPtr;
    pub fn fold_mle_eq_and_dot_even_koala_bear_kernel() -> KernelPtr;
    pub fn fold_mle_eq_and_dot_even_dev_beta_koala_bear_kernel() -> KernelPtr;
    pub fn basefold_fri_step_duplex_kernel() -> KernelPtr;
    pub fn basefold_fused_fri_tail_duplex_kernel() -> KernelPtr;
    pub fn basefold_fused_fri_tail_duplex_from_state_kernel() -> KernelPtr;
    pub fn batch_koala_bear_base_ext_kernel() -> KernelPtr;
    pub fn batch_koala_bear_base_ext_kernel_flattened() -> KernelPtr;
    pub fn batch_and_flatten_koala_bear_base_ext_kernel() -> KernelPtr;
    pub fn transpose_even_odd_koala_bear_base_ext_kernel() -> KernelPtr;
    pub fn flatten_to_base_koala_bear_base_ext_kernel() -> KernelPtr;
    pub fn eval_dft_query_subtrees_32_koala_bear_kernel() -> KernelPtr;
    pub fn eval_dft_query_subtrees_256_koala_bear_kernel() -> KernelPtr;
    pub fn eval_dft_query_subtrees_generic_koala_bear_kernel() -> KernelPtr;
    pub fn fri_transpose_and_hash_bottom5_256_kernel() -> KernelPtr;
    pub fn fri_transpose_and_hash_bottom5_128_kernel() -> KernelPtr;
    pub fn fri_transpose_and_hash_bottom5_64_kernel() -> KernelPtr;
    pub fn fri_fold_and_hash_bottom5_dev_beta_256_kernel() -> KernelPtr;
    pub fn fri_fold_and_hash_bottom5_dev_beta_128_kernel() -> KernelPtr;
    pub fn fri_fold_and_hash_bottom5_dev_beta_64_kernel() -> KernelPtr;
    pub fn basefold_fri_compress_top_and_step_duplex_kernel() -> KernelPtr;
    pub fn basefold_batch_fri_query_openings_and_paths_kernel() -> KernelPtr;
}
