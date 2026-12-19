#pragma once

extern "C" void* batch_koala_bear_base_ext_kernel();
extern "C" void* batch_koala_bear_base_ext_kernel_flattened();
extern "C" void* batch_and_flatten_koala_bear_base_ext_kernel();
extern "C" void* transpose_even_odd_koala_bear_base_ext_kernel();
extern "C" void* flatten_to_base_koala_bear_base_ext_kernel();
extern "C" void* fold_codeword_koala_bear_kernel();
extern "C" void* fold_leaves_to_leaves_koala_bear_kernel();
extern "C" void* fold_leaves_to_leaves_dev_beta_koala_bear_kernel();
extern "C" void* fold_leaves_final_koala_bear_kernel();
extern "C" void* dot_even_ext_koala_bear_kernel();
extern "C" void* fold_mle_eq_and_dot_even_koala_bear_kernel();
extern "C" void* fold_mle_eq_and_dot_even_dev_beta_koala_bear_kernel();
extern "C" void* basefold_fri_step_duplex_kernel();
extern "C" void* basefold_fused_fri_tail_duplex_kernel();
extern "C" void* basefold_fused_fri_tail_duplex_from_state_kernel();
