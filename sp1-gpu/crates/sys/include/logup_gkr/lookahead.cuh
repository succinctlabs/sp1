#pragma once

#include "config.cuh"

extern "C" void* logup_gkr_two_round_sum_circuit_layer();
extern "C" void* logup_gkr_two_round_sum_first_layer();
extern "C" void* logup_gkr_two_round_fix_and_sum_circuit_layer();
extern "C" void* logup_gkr_two_round_fix_and_sum_first_layer();
extern "C" void* logup_gkr_two_round_fix_and_sum_circuit_layer_dev_alpha();
extern "C" void* logup_gkr_two_round_fix_and_sum_first_layer_dev_alpha();
extern "C" void* logup_gkr_two_round_sum_circuit_layer_eq_smem();
extern "C" void* logup_gkr_two_round_sum_first_layer_eq_smem();
extern "C" void* logup_gkr_two_round_fix_and_sum_circuit_layer_dev_alpha_eq_smem();
extern "C" void* logup_gkr_two_round_fix_and_sum_first_layer_dev_alpha_eq_smem();
extern "C" void* logup_gkr_two_round_fix_and_two_round_sum_circuit_layer_dev_alpha_eq_smem();
extern "C" void* logup_gkr_two_round_fix_and_two_round_sum_first_layer_dev_alpha_eq_smem();
extern "C" void* logup_gkr_two_round_sum_virtual_first_layer_eq_smem();
extern "C" void* logup_gkr_two_round_fix_and_two_round_sum_virtual_first_layer_dev_alpha_eq_smem();
extern "C" void* logup_gkr_two_round_fix_and_sum_virtual_first_layer_dev_alpha_eq_smem();
