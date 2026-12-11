use crate::runtime::{CudaRustError, CudaStreamHandle, KernelPtr};
use std::ffi::c_void;

extern "C" {
    pub fn jagged_koala_bear_extension_populate() -> KernelPtr;

    pub fn jagged_koala_bear_base_ext_sum_as_poly() -> KernelPtr;
    pub fn jagged_koala_bear_extension_virtual_fix_last_variable() -> KernelPtr;

    pub fn branching_program_kernel() -> KernelPtr;

    pub fn interpolateAndObserve_kernel_duplex() -> KernelPtr;

    pub fn interpolateAndObserve_kernel_multi_field_32() -> KernelPtr;

    pub fn transition_kernel() -> KernelPtr;

    pub fn fixLastVariable_kernel() -> KernelPtr;

    pub fn fused_jagged_eval_sumcheck_kernel_duplex() -> KernelPtr;

    pub fn fused_jagged_eval_sumcheck_kernel_multi_field_32() -> KernelPtr;

    pub fn launch_fused_jagged_eval_sumcheck_coop(
        kernel_ptr: KernelPtr,
        desired_blocks: u32,
        block_x: u32,
        kernel_args: *mut *mut c_void,
        stream: CudaStreamHandle,
    ) -> CudaRustError;
}
