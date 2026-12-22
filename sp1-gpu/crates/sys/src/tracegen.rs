use crate::runtime::KernelPtr;

extern "C" {
    pub fn riscv_global_generate_trace_decompress_kernel() -> KernelPtr;
    pub fn riscv_global_generate_trace_finalize_kernel() -> KernelPtr;
    pub fn riscv_keccak_permute_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_addi_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_add_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_bitwise_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_branch_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_load_store_double_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_load_byte_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_store_byte_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_sub_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_addw_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_lt_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_mul_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_shift_left_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_shift_right_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_sha_extend_generate_trace_kernel() -> KernelPtr;
    pub fn riscv_sha_compress_generate_trace_kernel() -> KernelPtr;
    pub fn recursion_base_alu_generate_preprocessed_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_base_alu_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_ext_alu_generate_preprocessed_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_ext_alu_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_mem_var_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_poseidon2_wide_generate_preprocessed_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_poseidon2_wide_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_select_generate_preprocessed_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_select_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_prefix_sum_checks_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_convert_generate_preprocessed_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_convert_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_linear_layer_generate_preprocessed_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_linear_layer_generate_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_sbox_generate_preprocessed_trace_koala_bear_kernel() -> KernelPtr;
    pub fn recursion_sbox_generate_trace_koala_bear_kernel() -> KernelPtr;
}
