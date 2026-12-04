#include "jagged_assist/branching_program.cuh"
#include "fields/kb31_extension_t.cuh"
#include "fields/kb31_t.cuh"
#include "challenger/challenger.cuh"
#include <cstdio>

// The points are stored in column major order.
template<typename F>
__device__ static inline F getIthLeastSignificantValFromPoints(
    const F *points,
    size_t dim,
    size_t point_idx,
    size_t num_points,
    size_t i)
{
    if (dim <= i) {
        return F::zero();
    } else {
        return points[(dim - i - 1) * num_points + point_idx];
    }
}

template<typename EF>
__device__ static inline EF getIthLeastSignificantVal(
    const EF *point,
    size_t dim,
    size_t i)
{
    if (dim <= i) {
        return EF::zero();
    } else {
        return point[dim - i - 1];
    }
}

template<typename F, typename EF>
__device__ static inline EF getPrefixSumValue(
    int lambda_layer_idx,
    EF lambda,
    Range prefix_sum_layer_idx_range,
    Range rho_layer_idx_range,
    int layer_idx,
    size_t column_idx,
    size_t num_columns,
    const F *prefix_sum,
    size_t prefix_sum_length,
    const EF *rho,
    size_t rho_length)
{
    if (layer_idx == lambda_layer_idx) {
        return lambda;
    } else if (prefix_sum_layer_idx_range.in_range(layer_idx)) {
        return EF(getIthLeastSignificantValFromPoints<F>(
            prefix_sum,
            prefix_sum_length,
            column_idx,
            num_columns,
            layer_idx
        ));
    } else if (rho_layer_idx_range.in_range(layer_idx)) {
        return getIthLeastSignificantVal<EF>(
            rho,
            rho_length,
            layer_idx
        );
    }

    assert(false);
}

template<typename F, typename EF>
__device__ static inline EF getEqVal(
    size_t lambda_idx,
    size_t column_idx,
    size_t num_columns,
    const F* current_prefix_sums,
    const F* next_prefix_sums,
    size_t prefix_sum_length,
    int curr_prefix_eq_val_least_sig_bit,
    int next_prefix_eq_val_least_sig_bit,
    EF half)
{
    if (lambda_idx == 1) {
        return half;
    }

    assert(lambda_idx == 0);

    if (curr_prefix_eq_val_least_sig_bit != -1) {
        return EF(F::one() - getIthLeastSignificantValFromPoints(
            current_prefix_sums,
            prefix_sum_length,
            column_idx,
            num_columns,
            curr_prefix_eq_val_least_sig_bit));
    }

    if (next_prefix_eq_val_least_sig_bit != -1) {
        return EF(F::one() - getIthLeastSignificantValFromPoints(
            next_prefix_sums,
            prefix_sum_length,
            column_idx,
            num_columns,
            next_prefix_eq_val_least_sig_bit));
    }

    assert(false);
}

template<typename F, typename EF, typename Challenger>
__global__ void interpolateAndObserve(
    EF *results,
    Challenger challenger,
    EF *sampled_value,
    int8_t round_num,
    EF *sum_values,
    EF claim
){
    if (blockIdx.x == 0 && threadIdx.x == 0 && blockIdx.y == 0 && threadIdx.y == 0) {


    EF y_0 = results[0];
    EF y_half = results[1];
    EF y_1 = claim - y_0;
    sum_values[3 * round_num] = y_0;
    sum_values[3 * round_num + 1] = y_half;
    sum_values[3 * round_num + 2] = y_1;

    // The interpolation nodes are fixed at 0, 1/2, 1.
    EF quadratic = y_0 + y_1 - y_half - y_half;
    quadratic += quadratic;
    EF coefficients[3] = {y_0, y_1 - y_0 - quadratic, quadratic};

    challenger.observe_ext(&coefficients[0]);
    challenger.observe_ext(&coefficients[1]);
    challenger.observe_ext(&coefficients[2]);

    EF alpha = challenger.sample_ext();

    sampled_value[0] = alpha;

    // results[0] = coefficients[0] + coefficients[1] * alpha + coefficients[2] * alpha * alpha;

    EF t(coefficients[2]);
    t *= alpha;
    t += coefficients[1];
    t *= alpha;
    t += coefficients[0];
    results[0] = t;
    }
}

template<typename F, typename EF>
__global__ void fixLastVariable(
    F *merged_prefix_sums,
    EF *intermediate_eq_full_evals,
    EF *rho,
    size_t merged_prefix_sum_dim,
    size_t num_columns,
    size_t round_num,
    size_t randomness_point_length

)
{

    EF alpha = rho[0];

   for (size_t column_idx = blockDim.x * blockIdx.x + threadIdx.x; column_idx < num_columns; column_idx += blockDim.x * gridDim.x)
    {

        if (column_idx >= num_columns){
            return;
        }
        F value = merged_prefix_sums[ column_idx * merged_prefix_sum_dim + merged_prefix_sum_dim - 1 - round_num];

        // EF new_value = alpha * EF(value) + (EF::one() - alpha) * (EF::one() - EF(value));

        EF v(value);
        EF new_value = alpha * v;
        new_value += new_value;
        new_value -= alpha;
        new_value -= v;
        new_value += EF::one();

        intermediate_eq_full_evals[column_idx] *= new_value;
    }
}

// Unfixed prefix-sum coordinates are bits; sampled challenges are general field elements.
template<typename EF>
__device__ __forceinline__ EF interpolatePrefix(EF low, EF high, EF point, bool is_bit) {
    if (is_bit) return point != EF::zero() ? high : low;
    return low + point * (high - low);
}

template<typename F, typename EF>
__global__ void branchingProgram(
    // The prefix sums.  The current and next prefix sums must be the same length.
    // Note that the number of layers is prefix_sum_length.
    const F *current_prefix_sums,
    const F *next_prefix_sums,
    size_t prefix_sum_length,

    // The z_row and z_index points.
    const EF *z_row,
    size_t z_row_length,
    const EF *z_index,
    size_t z_index_length,

    // The rho values that is set from sumcheck's fix_last_point.
    const EF *current_prefix_sum_rho,
    size_t current_prefix_sum_rho_length,
    const EF *next_prefix_sum_rho,
    size_t next_prefix_sum_rho_length,

    // The total number of columns.
    size_t num_columns,

    // The sumcheck round number.  If this is -1, then that means that none of the prefix sums values
    // should be substituted with the rho or lambda values.
    int8_t round_num,

    // The lambda points.
    const EF *lambdas,

    // The z_col_eq_vals.  This has length num_columns.
    const EF *z_col_eq_vals,

    // The intermediate_eq_full_evals.  This has length num_columns.
    const EF *intermediate_eq_full_evals,

    // The output.
    EF *__restrict__ output

)
{
    int num_layers = static_cast<int>(max(z_index_length, z_row_length)) + 1;

    int curr_prefix_sum_lambda_layer_idx;
    int next_prefix_sum_lambda_layer_idx;
    Range curr_rho_layer_idx_range;
    Range next_rho_layer_idx_range;
    Range curr_prefix_sum_layer_idx_range;
    Range next_prefix_sum_layer_idx_range;
    int curr_prefix_eq_val_least_sig_bit;
    int next_prefix_eq_val_least_sig_bit;

    if (round_num == -1) {
        curr_prefix_eq_val_least_sig_bit = -1;
        next_prefix_eq_val_least_sig_bit = -1;
        curr_prefix_sum_lambda_layer_idx = -1;
        next_prefix_sum_lambda_layer_idx = -1;
        curr_rho_layer_idx_range = Range{-1, -1};
        next_rho_layer_idx_range = Range{-1, -1};
        curr_prefix_sum_layer_idx_range = Range{0, num_layers};
        next_prefix_sum_layer_idx_range = Range{0, num_layers};
    } else if (round_num < prefix_sum_length) {
        curr_prefix_eq_val_least_sig_bit = -1;
        next_prefix_eq_val_least_sig_bit = round_num;
        curr_prefix_sum_lambda_layer_idx = -1;
        next_prefix_sum_lambda_layer_idx = round_num;
        curr_rho_layer_idx_range = Range{-1, -1};
        next_rho_layer_idx_range = Range{0, next_prefix_sum_lambda_layer_idx};
        curr_prefix_sum_layer_idx_range = Range{0, num_layers};
        next_prefix_sum_layer_idx_range = Range{next_prefix_sum_lambda_layer_idx + 1, num_layers};
    } else {  // round_num >= prefix_sum_length
        curr_prefix_eq_val_least_sig_bit = round_num - prefix_sum_length;
        next_prefix_eq_val_least_sig_bit = -1;
        curr_prefix_sum_lambda_layer_idx = round_num - prefix_sum_length;
        next_prefix_sum_lambda_layer_idx = -1;
        curr_rho_layer_idx_range = Range{0, curr_prefix_sum_lambda_layer_idx};
        next_rho_layer_idx_range = Range{0, num_layers};
        curr_prefix_sum_layer_idx_range = Range{curr_prefix_sum_lambda_layer_idx + 1, num_layers};
        next_prefix_sum_layer_idx_range = Range{-1, -1};
    }

    for (size_t column_idx = blockDim.x * blockIdx.x + threadIdx.x; column_idx < num_columns; column_idx += blockDim.x * gridDim.x)
    {
        for (size_t lambda_idx = blockDim.y * blockIdx.y + threadIdx.y; lambda_idx < 2; lambda_idx += blockDim.y * gridDim.y) {
            EF lambda = lambdas[lambda_idx];
            EF state_by_state_results[MEMORY_STATE_COUNT] = {EF::zero(), EF::zero(), EF::zero(), EF::zero(), EF::zero()};
            state_by_state_results[SUCCESS_STATE] = EF::one();

            for (int layer_idx = num_layers - 1; layer_idx >= 0; layer_idx--)
            {
                EF point[4] = {
                    getIthLeastSignificantVal<EF>(z_row, z_row_length, layer_idx),
                    getIthLeastSignificantVal<EF>(z_index, z_index_length, layer_idx),
                    getPrefixSumValue<F, EF>(
                        curr_prefix_sum_lambda_layer_idx,
                        lambda,
                        curr_prefix_sum_layer_idx_range,
                        curr_rho_layer_idx_range,
                        layer_idx,
                        column_idx,
                        num_columns,
                        current_prefix_sums,
                        prefix_sum_length,
                        current_prefix_sum_rho,
                        current_prefix_sum_rho_length
                    ),
                    getPrefixSumValue<F, EF>(
                        next_prefix_sum_lambda_layer_idx,
                        lambda,
                        next_prefix_sum_layer_idx_range,
                        next_rho_layer_idx_range,
                        layer_idx,
                        column_idx,
                        num_columns,
                        next_prefix_sums,
                        prefix_sum_length,
                        next_prefix_sum_rho,
                        next_prefix_sum_rho_length
                    ),
                };

                // Evaluate the fixed transition table by successive linear interpolation.
                // Shared subexpressions replace the 16-entry weight table and matrix product.
                const EF r = point[0], i = point[1], c = point[2], n = point[3];
                const EF s0 = state_by_state_results[0];
                const EF s1 = state_by_state_results[1];
                const EF s2 = state_by_state_results[2];
                const EF s3 = state_by_state_results[3];
                const bool current_is_bit = curr_prefix_sum_layer_idx_range.in_range(layer_idx);
                const bool next_is_bit = next_prefix_sum_layer_idx_range.in_range(layer_idx);
                const EF next0 = interpolatePrefix(s0, s2, n, next_is_bit);
                const EF next1 = interpolatePrefix(s1, s3, n, next_is_bit);
                const EF a = next0 * (EF::one() - i);
                const EF b = s0 * i;
                const EF cc = next1 * (EF::one() - i);
                const EF d = s1 * i;
                const EF e = s2 * (EF::one() - i);
                const EF f = next0 * i;
                const EF g = s3 * (EF::one() - i);
                const EF h = next1 * i;
                const EF u0 = interpolatePrefix(a, b, c, current_is_bit);
                const EF u1 = interpolatePrefix(b, cc, c, current_is_bit);
                const EF u2 = interpolatePrefix(cc, d, c, current_is_bit);
                const EF v0 = interpolatePrefix(e, f, c, current_is_bit);
                const EF v1 = interpolatePrefix(f, g, c, current_is_bit);
                const EF v2 = interpolatePrefix(g, h, c, current_is_bit);
                state_by_state_results[0] = u0 + r * (u1 - u0);
                state_by_state_results[1] = u1 + r * (u2 - u1);
                state_by_state_results[2] = v0 + r * (v1 - v0);
                state_by_state_results[3] = v1 + r * (v2 - v1);
            }

            if (round_num != -1) {
                EF eq_eval = getEqVal<F, EF>(
                    lambda_idx,
                    column_idx,
                    num_columns,
                    current_prefix_sums,
                    next_prefix_sums,
                    prefix_sum_length,
                    curr_prefix_eq_val_least_sig_bit,
                    next_prefix_eq_val_least_sig_bit,
                    lambdas[1]) * intermediate_eq_full_evals[column_idx];
                EF z_col_eq_val = z_col_eq_vals[column_idx];
                EF::store(output, lambda_idx * num_columns + column_idx, state_by_state_results[INITIAL_MEMORY_STATE] * z_col_eq_val * eq_eval);
            } else {
                EF::store(output, lambda_idx * num_columns + column_idx, state_by_state_results[INITIAL_MEMORY_STATE]);
            }
        }
    }
}

__global__ void transition(
    size_t *__restrict__ output
) {
    for (size_t bit_state = 0; bit_state < BIT_STATE_COUNT; bit_state++) {
        for (size_t output_memory_state = 0; output_memory_state < MEMORY_STATE_COUNT; output_memory_state++) {
            output[bit_state * MEMORY_STATE_COUNT + output_memory_state] = TRANSITIONS[bit_state][output_memory_state];
        }
    }
}

extern "C" void *branching_program_kernel()
{
    return (void *)branchingProgram<kb31_t, kb31_extension_t>;
}


extern "C" void *transition_kernel()
{
    return (void *)transition<kb31_t, kb31_extension_t>;
}


extern "C" void *interpolateAndObserve_kernel_duplex()
{
    return (void *)interpolateAndObserve<kb31_t, kb31_extension_t, DuplexChallenger>;
}

extern "C" void *interpolateAndObserve_kernel_multi_field_32()
{
    return (void *)interpolateAndObserve<kb31_t, kb31_extension_t, MultiField32Challenger>;
}

extern "C" void *fixLastVariable_kernel()
{
    return (void *)fixLastVariable<kb31_t, kb31_extension_t>;
}
