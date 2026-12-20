#pragma once

#include "config.cuh"
#include <stdio.h>

extern "C" void* jagged_two_round_sum_as_poly();
extern "C" void* jagged_two_round_sum_as_poly_factored();
extern "C" void* jagged_four_round_sum_as_poly_factored();
extern "C" void* jagged_short_blocks_after_two();
extern "C" void* jagged_two_round_fix_and_sum();
extern "C" void* jagged_two_round_sum_after_two();
extern "C" void* jagged_two_round_sum_after_two_factored();
extern "C" void* jagged_four_round_fix_and_sum();
extern "C" void* jagged_four_round_fix_and_two_round_sum();
extern "C" void* jagged_fold_eq_z_row_2();
extern "C" void* jagged_sumcheck_fused_tail_duplex();
extern "C" void* jagged_sumcheck_fused_tail_duplex_from_state();
extern "C" void* jagged_step_two_round_duplex();
extern "C" void* padded_hadamard_fix_one_dev_alpha();
extern "C" void* padded_hadamard_fix1_and_two_round_sum_dev_alpha();
extern "C" void* padded_hadamard_fix2_and_two_round_sum_dev_alpha();

struct Hadamard {
    ext_t* p;
    ext_t* q;
};

__device__ __forceinline__ Pair fixLastVariableInner(
    const ext_t* base_input,
    const ext_t* ext_input,
    ext_t alpha,
    size_t height,
    size_t i) {

    // The indices for the values at (i, 0) and (i, 1)
    size_t zeroIdx = i << 1;
    size_t oneIdx = (i << 1) + 1;

    ext_t baseZeroValue = ext_t::load(base_input, zeroIdx);
    ext_t baseOneValue;
    if (oneIdx >= height) {
        baseOneValue = ext_t::zero();
    } else {
        baseOneValue = ext_t::load(base_input, oneIdx);
    }
    // Compute value = zeroValue + alpha * (oneValue - zeroValue) (1 ext mul instead of 2)
    ext_t baseValue = baseZeroValue + alpha * (baseOneValue - baseZeroValue);

    ext_t extZeroValue = ext_t::load(ext_input, zeroIdx);
    ext_t extOneValue;
    if (oneIdx >= height) {
        extOneValue = ext_t::zero();
    } else {
        extOneValue = ext_t::load(ext_input, oneIdx);
    }
    ext_t extValue = extZeroValue + alpha * (extOneValue - extZeroValue);

    // Store the restricted values
    return Pair{baseValue, extValue};
}

/// Dense data for the jagged sumcheck.
struct JaggedSumcheckData {
    using OutputDenseData = Hadamard;

  public:
    /// Base values
    felt_t* base;
    /// eq_z_col values
    ext_t* eqZCol;
    /// eq_z_row values
    ext_t* eqZRow;
    /// Half of the length of the base vlaues.
    size_t height;

    // Fixes the last variable with no concern for padding, since the inputs are guaranteed
    // to be multiples of 16, returning the restricted (p, q) values instead of storing them.
    __forceinline__ __device__ Pair fixLastVariableValue(
        size_t baseZeroIdx,
        size_t eqZColIdx,
        size_t eqZRowZeroIdx,
        ext_t alpha) const {

        ext_t eqZCol = ext_t::load(this->eqZCol, eqZColIdx);
        ext_t eqZRowZero = ext_t::load(this->eqZRow, eqZRowZeroIdx);
        ext_t eqZRowOne = ext_t::load(this->eqZRow, eqZRowZeroIdx + 1);

        ext_t jaggedValZero = eqZCol * eqZRowZero;
        ext_t jaggedValOne = eqZCol * eqZRowOne;

        ext_t value_q = alpha.interpolateLinear(jaggedValOne, jaggedValZero);

        // TODO: these loads can technically be vectorized.
        felt_t baseZero = felt_t::load(this->base, baseZeroIdx);
        felt_t baseOne = felt_t::load(this->base, baseZeroIdx + 1);

        ext_t value_p = alpha.interpolateLinear(baseOne, baseZero);

        return Pair{value_p, value_q};
    }
};
