add_library(tracegen_objs OBJECT
    jagged_tracegen/tracegen.cu
    recursion/alu_base.cu
    recursion/alu_ext.cu
    recursion/convert.cu
    recursion/linear_layer.cu
    recursion/mem_var.cu
    recursion/poseidon2_wide.cu
    recursion/prefix_sum_checks.cu
    recursion/sbox.cu
    recursion/select.cu
    riscv/core_ops.cu
    riscv/global.cu
    riscv/keccak_permute.cu
    riscv/sha256.cu
)
target_link_libraries(tracegen_objs PRIVATE sp1_gpu_common)
