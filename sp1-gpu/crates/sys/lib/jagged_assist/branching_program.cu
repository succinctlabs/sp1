#include "jagged_assist/branching_program.cuh"
#include "fields/kb31_extension_t.cuh"
#include "fields/kb31_t.cuh"
#include "challenger/challenger.cuh"
#include "poseidon2/duplex_challenger_warp16.cuh"
#include "runtime/exception.cuh"
#include <cooperative_groups.h>
#include <cstdio>
#include <type_traits>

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

struct State4 {
    kb31_extension_t s[4];
};

__device__ __forceinline__ State4 applyLayerForward(
    const State4& st,
    kb31_extension_t r,
    kb31_extension_t i,
    bool c_bit,
    kb31_extension_t n,
    bool n_is_bit,
    bool n_bit) {
    using EF = kb31_extension_t;
    const EF next0 = n_is_bit ? (n_bit ? st.s[2] : st.s[0]) : (st.s[0] + n * (st.s[2] - st.s[0]));
    const EF next1 = n_is_bit ? (n_bit ? st.s[3] : st.s[1]) : (st.s[1] + n * (st.s[3] - st.s[1]));

    EF u0, u1, u2, v0, v1, v2;
    if (!c_bit) {
        const EF next0_i = next0 * i;
        u0 = next0 - next0_i;                                         // a = next0 * (1 - i)
        v1 = next0_i;                                                 // f = next0 * i
        u1 = (n_is_bit && !n_bit) ? next0_i : (st.s[0] * i);          // b = s0 * i
        v0 = (n_is_bit && n_bit) ? u0 : (st.s[2] - st.s[2] * i);      // e = s2 * (1 - i)
        u2 = next1 - next1 * i;                                       // cc = next1 * (1 - i)
        v2 = (n_is_bit && n_bit) ? u2 : (st.s[3] - st.s[3] * i);      // g = s3 * (1 - i)
    } else {
        const EF next1_i = next1 * i;
        u1 = next1 - next1_i;                                         // cc = next1 * (1 - i)
        v2 = next1_i;                                                 // h = next1 * i
        u2 = (n_is_bit && !n_bit) ? next1_i : (st.s[1] * i);          // d = s1 * i
        v1 = (n_is_bit && n_bit) ? u1 : (st.s[3] - st.s[3] * i);      // g = s3 * (1 - i)
        u0 = st.s[0] * i;                                             // b = s0 * i
        v0 = (n_is_bit && !n_bit) ? u0 : (next0 * i);                 // f = next0 * i
    }

    State4 out;
    out.s[0] = u0 + r * (u1 - u0);
    out.s[1] = u1 + r * (u2 - u1);
    out.s[2] = v0 + r * (v1 - v0);
    out.s[3] = v1 + r * (v2 - v1);
    return out;
}

__device__ __forceinline__ State4 applyLayerBackwardFromDuDv(
    kb31_extension_t du0,
    kb31_extension_t du1,
    kb31_extension_t du2,
    kb31_extension_t dv0,
    kb31_extension_t dv1,
    kb31_extension_t dv2,
    kb31_extension_t i,
    kb31_extension_t c,
    bool c_is_bit,
    bool c_bit,
    kb31_extension_t n) {
    using EF = kb31_extension_t;
    EF da, db, dcc, dd, de, df, dg, dh;
    if (c_is_bit) {
        if (!c_bit) {
            da = du0;
            db = du1;
            dcc = du2;
            dd = EF::zero();
            de = dv0;
            df = dv1;
            dg = dv2;
            dh = EF::zero();
        } else {
            da = EF::zero();
            db = du0;
            dcc = du1;
            dd = du2;
            de = EF::zero();
            df = dv0;
            dg = dv1;
            dh = dv2;
        }
    } else {
        const EF q0 = du0 * c;
        const EF q1 = du1 * c;
        const EF q2 = du2 * c;
        const EF q3 = dv0 * c;
        const EF q4 = dv1 * c;
        const EF q5 = dv2 * c;
        da = du0 - q0;
        db = q0 + du1 - q1;
        dcc = q1 + du2 - q2;
        dd = q2;
        de = dv0 - q3;
        df = q3 + dv1 - q4;
        dg = q4 + dv2 - q5;
        dh = q5;
    }

    const EF dnext0 = da + (df - da) * i;
    const EF dnext1 = dcc + (dh - dcc) * i;
    const EF t0 = dnext0 * n;
    const EF t1 = dnext1 * n;

    State4 out;
    out.s[0] = db * i + (dnext0 - t0);
    out.s[1] = dd * i + (dnext1 - t1);
    out.s[2] = de - de * i + t0;
    out.s[3] = dg - dg * i + t1;
    return out;
}

__device__ __forceinline__ State4 applyLayerBackward(
    const State4& w,
    kb31_extension_t r,
    kb31_extension_t i,
    kb31_extension_t c,
    bool c_is_bit,
    bool c_bit,
    kb31_extension_t n) {
    using EF = kb31_extension_t;
    const EF p0 = w.s[0] * r;
    const EF p1 = w.s[1] * r;
    const EF p2 = w.s[2] * r;
    const EF p3 = w.s[3] * r;
    const EF du0 = w.s[0] - p0;
    const EF du1 = p0 + w.s[1] - p1;
    const EF du2 = p1;
    const EF dv0 = w.s[2] - p2;
    const EF dv1 = p2 + w.s[3] - p3;
    const EF dv2 = p3;
    return applyLayerBackwardFromDuDv(du0, du1, du2, dv0, dv1, dv2, i, c, c_is_bit, c_bit, n);
}

__device__ __forceinline__ kb31_extension_t warpReduceSumExt(kb31_extension_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        kb31_extension_t other;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            other.value[k].val = __shfl_down_sync(0xffffffffu, v.value[k].val, offset);
        }
        v += other;
    }
    return v;
}

__device__ __forceinline__ void blockReduceSum2(
    kb31_extension_t v0,
    kb31_extension_t v1,
    kb31_extension_t s_red[2][32],
    kb31_extension_t& out0,
    kb31_extension_t& out1) {
    v0 = warpReduceSumExt(v0);
    v1 = warpReduceSumExt(v1);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nwarps = blockDim.x >> 5;
    if (lane == 0) {
        s_red[0][warp] = v0;
        s_red[1][warp] = v1;
    }
    __syncthreads();
    if (warp == 0) {
        kb31_extension_t t0 = (lane < nwarps) ? s_red[0][lane] : kb31_extension_t::zero();
        kb31_extension_t t1 = (lane < nwarps) ? s_red[1][lane] : kb31_extension_t::zero();
        t0 = warpReduceSumExt(t0);
        t1 = warpReduceSumExt(t1);
        if (lane == 0) {
            out0 = t0;
            out1 = t1;
        }
    }
}

// Helper: compute Phase-1 linear vectors `v_n0` and `v_half2` for fixed `(b, r, i, c_bit)`.
// Note: all 6 backward intermediates are recoverable from `(v_n0, v_half2)` with 4 subtractions:
//   db_i = v_half2.s[0] - v_n0.s[0],   dnext0 = v_n0.s[0] - db_i,
//   dd_i = v_half2.s[1] - v_n0.s[1],   dnext1 = v_n0.s[1] - dd_i,
//   de_1mi = v_n0.s[2],                dg_1mi = v_n0.s[3].
template<typename EF>
__device__ __forceinline__ void phase1LinearVecs(
    const State4& b,
    const EF& r,
    const EF& i,
    bool c_bit,
    State4& v_n0,
    State4& v_half2) {
    const EF p0 = b.s[0] * r;
    const EF p1 = b.s[1] * r;
    const EF p2 = b.s[2] * r;
    const EF p3 = b.s[3] * r;
    const EF du0 = b.s[0] - p0;
    const EF du1 = p0 + b.s[1] - p1;
    const EF du2 = p1;
    const EF dv0 = b.s[2] - p2;
    const EF dv1 = p2 + b.s[3] - p3;
    const EF dv2 = p3;

    EF db_i, dd_i, de_1mi, dg_1mi, dnext0, dnext1;
    if (!c_bit) {
        db_i = du1 * i;
        dd_i = EF::zero();
        de_1mi = dv0 - dv0 * i;
        dg_1mi = dv2 - dv2 * i;
        dnext0 = du0 + (dv1 - du0) * i;
        dnext1 = du2 - du2 * i;
    } else {
        db_i = du0 * i;
        dd_i = du2 * i;
        de_1mi = EF::zero();
        dg_1mi = dv1 - dv1 * i;
        dnext0 = dv0 * i;
        dnext1 = du1 + (dv2 - du1) * i;
    }

    v_n0.s[0] = db_i + dnext0;
    v_n0.s[1] = dd_i + dnext1;
    v_n0.s[2] = de_1mi;
    v_n0.s[3] = dg_1mi;

    v_half2.s[0] = db_i + v_n0.s[0];
    v_half2.s[1] = dd_i + v_n0.s[1];
    v_half2.s[2] = (de_1mi + de_1mi) + dnext0;
    v_half2.s[3] = (dg_1mi + dg_1mi) + dnext1;
}

template<typename EF>
__device__ __forceinline__ State4 phase1AdvanceBotFromVecs(
    const State4& v_n0,
    const State4& v_half2,
    const EF& alpha) {
    const EF db_i = v_half2.s[0] - v_n0.s[0];
    const EF dd_i = v_half2.s[1] - v_n0.s[1];
    const EF dnext0 = v_n0.s[0] - db_i;
    const EF dnext1 = v_n0.s[1] - dd_i;
    const EF t0 = dnext0 * alpha;
    const EF t1 = dnext1 * alpha;
    State4 out;
    out.s[0] = db_i + (dnext0 - t0);
    out.s[1] = dd_i + (dnext1 - t1);
    out.s[2] = v_n0.s[2] + t0;
    out.s[3] = v_n0.s[3] + t1;
    return out;
}

__device__ __forceinline__ kb31_extension_t dotState4(const State4& a, const State4& b) {
    return a.s[0] * b.s[0] + a.s[1] * b.s[1] + a.s[2] * b.s[2] + a.s[3] * b.s[3];
}

// Fused O(L) jagged evaluation sumcheck kernel.
// Runs all 2 * prefix_sum_length rounds on device with one top-down pass per phase:
// - Phase 1 exploits trailing zeros of `curr_bits` (single shared `bot` + 4-mul accumulation),
//   followed by a 7-bit (128-entry) SMEM `bot` LUT (zero `bot_buf` traffic & zero per-column
//   `applyLayerBackward`), then fused single-pass `bot`/`weight` updates for deeper rounds.
// - Phase 2 exploits that `bot` is 100% column-independent (depends only on `z_row, z_index,
//   next_rho, alpha`), computing dual vectors `v0, v1` once on thread 0 and accumulating
//   `S0, S1` with only 4 EF muls/col and zero `bot_buf` traffic.
template<typename F, typename EF, typename Challenger, int MAX_THREADS = 512>
__global__ __launch_bounds__(MAX_THREADS, 1) void fusedJaggedEvalSumcheck(
    const uint64_t* __restrict__ curr_bits,
    const uint64_t* __restrict__ next_bits,
    const EF* __restrict__ z_row,
    size_t z_row_length,
    const EF* __restrict__ z_index,
    size_t z_index_length,
    const EF* __restrict__ z_col_eq_vals,
    size_t num_columns,
    size_t prefix_sum_length,
    EF claim,
    F half_base,
    Challenger challenger,
    EF* __restrict__ scratch, // size: (4 * num_layers + 5) * num_columns + 256
    EF* __restrict__ sum_values_out, // size: 6 * prefix_sum_length
    EF* __restrict__ rho_out         // size: 2 * prefix_sum_length
) {
    constexpr int MAX_LAYERS = 64;
    constexpr int MAX_COOP_BLOCKS = 64;
    constexpr int MAX_LUT_BITS = 7;              // up to 2^7 = 128 (bot, c_bit) entries
    constexpr int MAX_LUT_ENTRIES = 1 << MAX_LUT_BITS; // 128

    const int num_layers = static_cast<int>(max(z_index_length, z_row_length)) + 1;
    const int P = static_cast<int>(prefix_sum_length);
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const size_t gid = static_cast<size_t>(bid) * blockDim.x + tid;
    const size_t gstride = static_cast<size_t>(nblocks) * blockDim.x;
    const bool single_col = (num_columns <= gstride);

    __shared__ EF s_z_row[MAX_LAYERS];
    __shared__ EF s_z_index[MAX_LAYERS];
    __shared__ EF s_next_rho[MAX_LAYERS];
    __shared__ EF s_red[2][32];
    __shared__ EF s_coeffs[3];
    __shared__ EF s_alpha;
    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ uint64_t s_or_warp[32];
    __shared__ int s_tz_curr;

    // 24 KiB SMEM LUT for Phase 1 (reused in Phase 2 for shared `cur_b`, `v0`, `v1`, `v01`).
    __shared__ State4 s_bot[MAX_LUT_ENTRIES];
    __shared__ State4 s_v0[MAX_LUT_ENTRIES];
    __shared__ State4 s_vh[MAX_LUT_ENTRIES];

    kb31_t sponge_lane = kb31_t::zero();
    if constexpr (std::is_same_v<Challenger, DuplexChallenger>) {
        if (bid == 0 && tid < 16) {
            sponge_lane = challenger.raw_sponge()[tid];
            if (tid < 8) {
                s_ch.input_buffer[tid] = challenger.raw_input()[tid];
                s_ch.output_buffer[tid] = challenger.raw_output()[tid];
            }
            if (tid == 0) {
                s_ch.in_len = static_cast<uint32_t>(challenger.raw_sizes()[0]);
                s_ch.out_len = static_cast<uint32_t>(challenger.raw_sizes()[1]);
            }
        }
    }

    for (int l = tid; l < MAX_LAYERS; l += blockDim.x) {
        s_z_row[l] = (l < (int)z_row_length) ? EF::load(z_row, (int)z_row_length - 1 - l) : EF::zero();
        s_z_index[l] = (l < (int)z_index_length) ? EF::load(z_index, (int)z_index_length - 1 - l) : EF::zero();
        s_next_rho[l] = EF::zero();
    }

    // Compute `tz_curr` = trailing zero count of bitwise-OR of all `curr_bits` (for single-block).
    uint64_t local_or = 0ULL;
    if (nblocks == 1) {
        for (size_t col = tid; col < num_columns; col += blockDim.x) {
            local_or |= curr_bits[col];
        }
        uint32_t lo = static_cast<uint32_t>(local_or);
        uint32_t hi = static_cast<uint32_t>(local_or >> 32);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            lo |= __shfl_xor_sync(0xffffffffu, lo, off);
            hi |= __shfl_xor_sync(0xffffffffu, hi, off);
        }
        if ((tid & 31) == 0) {
            s_or_warp[tid >> 5] = (static_cast<uint64_t>(hi) << 32) | lo;
        }
    }
    __syncthreads();
    if (tid == 0) {
        if (nblocks == 1) {
            uint64_t all_or = 0ULL;
            const int nwarps = blockDim.x >> 5;
            for (int w = 0; w < nwarps; w++) {
                all_or |= s_or_warp[w];
            }
            s_tz_curr = (all_or == 0ULL) ? P : (__ffsll(static_cast<long long>(all_or)) - 1);
        } else {
            s_tz_curr = 0;
        }
        s_bot[0] = {EF::one(), EF::zero(), EF::zero(), EF::zero()};
    }
    __syncthreads();
    const int tz_curr = s_tz_curr;

    EF* top_buf = scratch;
    EF* bot_buf = top_buf + static_cast<size_t>(num_layers) * 4 * num_columns;
    EF* weight_buf = bot_buf + 4 * num_columns;
    EF* g_block_red0 = weight_buf + num_columns;              // [MAX_COOP_BLOCKS]
    EF* g_block_red1 = g_block_red0 + MAX_COOP_BLOCKS;        // [MAX_COOP_BLOCKS]
    EF* g_alpha = g_block_red1 + MAX_COOP_BLOCKS;             // [1]

    auto storeTop = [&](int layer, size_t col, const State4& st) {
        size_t base = (static_cast<size_t>(layer) * 4) * num_columns + col;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            EF::store(top_buf, base + k * num_columns, st.s[k]);
        }
    };
    auto loadTop = [&](int layer, size_t col) -> State4 {
        State4 st;
        size_t base = (static_cast<size_t>(layer) * 4) * num_columns + col;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            st.s[k] = EF::load(top_buf, base + k * num_columns);
        }
        return st;
    };
    auto storeBot = [&](size_t col, const State4& st) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            EF::store(bot_buf, k * num_columns + col, st.s[k]);
        }
    };
    auto loadBot = [&](size_t col) -> State4 {
        State4 st;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            st.s[k] = EF::load(bot_buf, k * num_columns + col);
        }
        return st;
    };

    auto reduce_and_sample = [&](int round, const EF& sum0, const EF& sumHalf, bool save_next_rho) {
        EF blk0, blkHalf;
        blockReduceSum2(sum0, sumHalf, s_red, blk0, blkHalf);
        if (nblocks > 1) {
            if (tid == 0) {
                EF::store(g_block_red0, bid, blk0);
                EF::store(g_block_red1, bid, blkHalf);
            }
            cooperative_groups::this_grid().sync();
        }

        if (bid == 0) {
            if (tid == 0) {
                EF total0 = blk0;
                EF totalHalf = blkHalf;
                if (nblocks > 1) {
                    total0 = EF::load(g_block_red0, 0);
                    totalHalf = EF::load(g_block_red1, 0);
                    for (int b = 1; b < nblocks; b++) {
                        total0 += EF::load(g_block_red0, b);
                        totalHalf += EF::load(g_block_red1, b);
                    }
                }
                const EF y_0 = total0;
                const EF y_half = totalHalf * half_base;
                const EF y_1 = claim - y_0;
                EF::store(sum_values_out, 3 * round + 0, y_0);
                EF::store(sum_values_out, 3 * round + 1, y_half);
                EF::store(sum_values_out, 3 * round + 2, y_1);

                EF quadratic = y_0 + y_1 - y_half - y_half;
                quadratic += quadratic;
                s_coeffs[0] = y_0;
                s_coeffs[1] = y_1 - y_0 - quadratic;
                s_coeffs[2] = quadratic;
            }
            if constexpr (std::is_same_v<Challenger, DuplexChallenger>) {
                if (tid < 32) {
                    __syncwarp();
                    sp1_duplex::duplex_observe_12_and_sample_ext_fullwarp32(
                        sponge_lane,
                        s_ch,
                        reinterpret_cast<const kb31_t*>(s_coeffs),
                        s_alpha,
                        static_cast<uint32_t>(tid));
                }
            } else {
                if (tid == 0) {
                    EF c0 = s_coeffs[0];
                    EF c1 = s_coeffs[1];
                    EF c2 = s_coeffs[2];
                    challenger.observe_ext(&c0);
                    challenger.observe_ext(&c1);
                    challenger.observe_ext(&c2);
                    s_alpha = challenger.sample_ext();
                }
            }
            if (tid == 0) {
                const EF alpha = s_alpha;
                if (nblocks > 1) {
                    EF::store(g_alpha, 0, alpha);
                }
                EF::store(rho_out, 2 * P - 1 - round, alpha);
                if (save_next_rho) {
                    s_next_rho[round] = alpha;
                }
                EF t(s_coeffs[2]);
                t *= alpha;
                t += s_coeffs[1];
                t *= alpha;
                t += s_coeffs[0];
                claim = t;
            }
        }

        if (nblocks > 1) {
            cooperative_groups::this_grid().sync();
            if (bid != 0 && tid == 0) {
                const EF alpha = EF::load(g_alpha, 0);
                s_alpha = alpha;
                if (save_next_rho) {
                    s_next_rho[round] = alpha;
                }
            }
        }
        __syncthreads();
    };

    // Register-resident column state when `single_col` is true (`num_columns <= gstride`).
    uint64_t reg_cb = 0ULL;
    uint64_t reg_nb = 0ULL;
    EF reg_w = EF::zero();
    State4 reg_b = {EF::one(), EF::zero(), EF::zero(), EF::zero()};

    // ==================== PHASE 1: rounds 0 .. P - 1 (varying next_prefix_sum) ====================
    if (single_col) {
        if (gid < num_columns) {
            reg_cb = curr_bits[gid];
            reg_nb = next_bits[gid];
            State4 st = {EF::zero(), EF::zero(), EF::one(), EF::zero()};
            for (int l = num_layers - 1; l >= 0; l--) {
                storeTop(l, gid, st);
                if (l > 0) {
                    const bool c_bit = (l < P) ? (((reg_cb >> l) & 1ULL) != 0) : false;
                    const bool n_bit = (l < P) ? (((reg_nb >> l) & 1ULL) != 0) : false;
                    st = applyLayerForward(st, s_z_row[l], s_z_index[l], c_bit, EF::zero(), true, n_bit);
                }
            }
            reg_w = EF::load(z_col_eq_vals, gid);
        }
    } else {
        for (size_t col = gid; col < num_columns; col += gstride) {
            const uint64_t cb = curr_bits[col];
            const uint64_t nb = next_bits[col];
            State4 st = {EF::zero(), EF::zero(), EF::one(), EF::zero()};
            for (int l = num_layers - 1; l >= 0; l--) {
                storeTop(l, col, st);
                if (l > 0) {
                    const bool c_bit = (l < P) ? (((cb >> l) & 1ULL) != 0) : false;
                    const bool n_bit = (l < P) ? (((nb >> l) & 1ULL) != 0) : false;
                    st = applyLayerForward(st, s_z_row[l], s_z_index[l], c_bit, EF::zero(), true, n_bit);
                }
            }
            EF::store(weight_buf, col, EF::load(z_col_eq_vals, col));
        }
    }
    __syncthreads();

    const int lut_end = tz_curr + MAX_LUT_BITS;
    EF prev_alpha = EF::zero();
    EF prev_1m_alpha = EF::one();

    for (int round = 0; round < P; round++) {
        EF sum0 = EF::zero();
        EF sumHalf = EF::zero();
        State4 reg_v0, reg_vh;

        if (round < num_layers) {
            const EF r = s_z_row[round];
            const EF i = s_z_index[round];

            if (round < tz_curr) {
                // All columns have c_bit == 0 -> single shared `s_bot[0]`, 4 EF muls/col!
                if (tid == 0) {
                    phase1LinearVecs(s_bot[0], r, i, false, s_v0[0], s_vh[0]);
                }
                __syncthreads();

                State4 S0 = {EF::zero(), EF::zero(), EF::zero(), EF::zero()};
                State4 S1 = {EF::zero(), EF::zero(), EF::zero(), EF::zero()};
                if (single_col) {
                    if (gid < num_columns) {
                        if (round > 0) {
                            const bool pn = ((reg_nb >> (round - 1)) & 1ULL) != 0;
                            reg_w *= pn ? prev_alpha : prev_1m_alpha;
                        }
                        const State4 s = loadTop(round, gid);
                        const bool n_bit = ((reg_nb >> round) & 1ULL) != 0;
                        State4& dst = n_bit ? S1 : S0;
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            dst.s[c] = s.s[c] * reg_w;
                        }
                    }
                } else {
                    for (size_t col = gid; col < num_columns; col += gstride) {
                        EF w = EF::load(weight_buf, col);
                        const uint64_t nb = next_bits[col];
                        if (round > 0) {
                            const bool pn = ((nb >> (round - 1)) & 1ULL) != 0;
                            w *= pn ? prev_alpha : prev_1m_alpha;
                            EF::store(weight_buf, col, w);
                        }
                        const State4 s = loadTop(round, col);
                        const bool n_bit = ((nb >> round) & 1ULL) != 0;
                        if (!n_bit) {
#pragma unroll
                            for (int c = 0; c < 4; c++) S0.s[c] += s.s[c] * w;
                        } else {
#pragma unroll
                            for (int c = 0; c < 4; c++) S1.s[c] += s.s[c] * w;
                        }
                    }
                }
                const State4 v0 = s_v0[0];
                const State4 vh = s_vh[0];
                State4 Stot;
#pragma unroll
                for (int c = 0; c < 4; c++) Stot.s[c] = S0.s[c] + S1.s[c];
                sum0 = dotState4(v0, S0);
                sumHalf = dotState4(vh, Stot) * half_base;

                reduce_and_sample(round, sum0, sumHalf, true);
                prev_alpha = s_alpha;
                prev_1m_alpha = EF::one() - prev_alpha;
                if (tid == 0) {
                    s_bot[0] = phase1AdvanceBotFromVecs(s_v0[0], s_vh[0], prev_alpha);
                }
                __syncthreads();
            } else if (round < lut_end) {
                // Parallel SMEM LUT: 2^(d+1) <= 128 entries, zero `bot_buf` traffic & zero per-col backward!
                const int d = round - tz_curr; // 0 .. MAX_LUT_BITS - 1
                const int n_pairs = 1 << (d + 1); // 2 .. 128
                const int idx_mask = (1 << d) - 1;
                if (tid < n_pairs) {
                    const int b_idx = tid & idx_mask;
                    const bool c_bit = ((tid >> d) & 1) != 0;
                    phase1LinearVecs(s_bot[b_idx], r, i, c_bit, s_v0[tid], s_vh[tid]);
                }
                __syncthreads();

                const uint64_t pair_mask = static_cast<uint64_t>(n_pairs - 1);
                if (single_col) {
                    if (gid < num_columns) {
                        if (round > 0) {
                            const bool pn = ((reg_nb >> (round - 1)) & 1ULL) != 0;
                            reg_w *= pn ? prev_alpha : prev_1m_alpha;
                        }
                        const int pidx = static_cast<int>((reg_cb >> tz_curr) & pair_mask);
                        const bool n_bit = ((reg_nb >> round) & 1ULL) != 0;
                        const State4 s = loadTop(round, gid);
                        if (!n_bit) {
                            sum0 = dotState4(s_v0[pidx], s) * reg_w;
                        }
                        sumHalf = dotState4(s_vh[pidx], s) * reg_w;
                    }
                } else {
                    for (size_t col = gid; col < num_columns; col += gstride) {
                        EF w = EF::load(weight_buf, col);
                        const uint64_t nb = next_bits[col];
                        if (round > 0) {
                            const bool pn = ((nb >> (round - 1)) & 1ULL) != 0;
                            w *= pn ? prev_alpha : prev_1m_alpha;
                            EF::store(weight_buf, col, w);
                        }
                        const int pidx = static_cast<int>((curr_bits[col] >> tz_curr) & pair_mask);
                        const bool n_bit = ((nb >> round) & 1ULL) != 0;
                        const State4 s = loadTop(round, col);
                        if (!n_bit) {
                            sum0 += dotState4(s_v0[pidx], s) * w;
                        }
                        sumHalf += dotState4(s_vh[pidx], s) * w;
                    }
                }
                sumHalf *= half_base;

                reduce_and_sample(round, sum0, sumHalf, true);
                prev_alpha = s_alpha;
                prev_1m_alpha = EF::one() - prev_alpha;
                if (tid < n_pairs) {
                    s_bot[tid] = phase1AdvanceBotFromVecs(s_v0[tid], s_vh[tid], prev_alpha);
                }
                __syncthreads();
            } else {
                // Deeper Phase 1 rounds (`round >= tz_curr + MAX_LUT_BITS`):
                if (single_col) {
                    if (gid < num_columns) {
                        if (round > 0) {
                            const bool pn = ((reg_nb >> (round - 1)) & 1ULL) != 0;
                            reg_w *= pn ? prev_alpha : prev_1m_alpha;
                        }
                        if (round == lut_end) {
                            reg_b = s_bot[(reg_cb >> tz_curr) & (MAX_LUT_ENTRIES - 1)];
                        }
                        const bool c_bit = ((reg_cb >> round) & 1ULL) != 0;
                        const bool n_bit = ((reg_nb >> round) & 1ULL) != 0;
                        const State4 s = loadTop(round, gid);
                        phase1LinearVecs(reg_b, r, i, c_bit, reg_v0, reg_vh);
                        if (!n_bit) {
                            sum0 = dotState4(reg_v0, s) * reg_w;
                        }
                        sumHalf = dotState4(reg_vh, s) * reg_w;
                    }
                } else {
                    const EF prev_r = (round > lut_end) ? s_z_row[round - 1] : EF::zero();
                    const EF prev_i = (round > lut_end) ? s_z_index[round - 1] : EF::zero();
                    for (size_t col = gid; col < num_columns; col += gstride) {
                        const uint64_t cb = curr_bits[col];
                        const uint64_t nb = next_bits[col];
                        EF w = EF::load(weight_buf, col);
                        if (round > 0) {
                            const bool pn = ((nb >> (round - 1)) & 1ULL) != 0;
                            w *= pn ? prev_alpha : prev_1m_alpha;
                            EF::store(weight_buf, col, w);
                        }
                        State4 b;
                        if (round == lut_end) {
                            b = s_bot[(cb >> tz_curr) & (MAX_LUT_ENTRIES - 1)];
                        } else {
                            b = (round == lut_end + 1)
                                    ? s_bot[(cb >> tz_curr) & (MAX_LUT_ENTRIES - 1)]
                                    : loadBot(col);
                            const bool pc = ((cb >> (round - 1)) & 1ULL) != 0;
                            b = applyLayerBackward(b, prev_r, prev_i, EF::zero(), true, pc, prev_alpha);
                            storeBot(col, b);
                        }
                        const bool c_bit = ((cb >> round) & 1ULL) != 0;
                        const bool n_bit = ((nb >> round) & 1ULL) != 0;
                        const State4 s = loadTop(round, col);
                        State4 v0, vh;
                        phase1LinearVecs(b, r, i, c_bit, v0, vh);
                        if (!n_bit) {
                            sum0 += dotState4(v0, s) * w;
                        }
                        sumHalf += dotState4(vh, s) * w;
                    }
                }
                sumHalf *= half_base;

                reduce_and_sample(round, sum0, sumHalf, true);
                prev_alpha = s_alpha;
                prev_1m_alpha = EF::one() - prev_alpha;
                if (single_col && gid < num_columns) {
                    reg_b = phase1AdvanceBotFromVecs(reg_v0, reg_vh, prev_alpha);
                }
            }
        } else {
            // round >= num_layers: `bot` no longer updates; only `bot.s[2]` is needed.
            if (single_col) {
                if (gid < num_columns) {
                    if (round > 0) {
                        const bool pn = ((reg_nb >> (round - 1)) & 1ULL) != 0;
                        reg_w *= pn ? prev_alpha : prev_1m_alpha;
                    }
                    EF bp;
                    if (num_layers <= tz_curr) {
                        bp = s_bot[0].s[2];
                    } else if (num_layers <= lut_end) {
                        const uint64_t mask = (1ULL << (num_layers - tz_curr)) - 1ULL;
                        bp = s_bot[(reg_cb >> tz_curr) & mask].s[2];
                    } else {
                        bp = reg_b.s[2];
                    }
                    const bool n_bit = ((reg_nb >> round) & 1ULL) != 0;
                    const EF term = bp * reg_w;
                    if (!n_bit) {
                        sum0 = term;
                    }
                    sumHalf = term;
                }
            } else {
                const bool need_final_bot_update = (round == num_layers && num_layers > lut_end);
                const EF prev_r = need_final_bot_update ? s_z_row[num_layers - 1] : EF::zero();
                const EF prev_i = need_final_bot_update ? s_z_index[num_layers - 1] : EF::zero();
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const uint64_t nb = next_bits[col];
                    EF w = EF::load(weight_buf, col);
                    if (round > 0) {
                        const bool pn = ((nb >> (round - 1)) & 1ULL) != 0;
                        w *= pn ? prev_alpha : prev_1m_alpha;
                        EF::store(weight_buf, col, w);
                    }
                    EF bp;
                    if (num_layers <= tz_curr) {
                        bp = s_bot[0].s[2];
                    } else if (num_layers <= lut_end) {
                        const uint64_t mask = (1ULL << (num_layers - tz_curr)) - 1ULL;
                        bp = s_bot[(curr_bits[col] >> tz_curr) & mask].s[2];
                    } else if (need_final_bot_update) {
                        const uint64_t cb = curr_bits[col];
                        State4 b = (num_layers - 1 == lut_end)
                                       ? s_bot[(cb >> tz_curr) & (MAX_LUT_ENTRIES - 1)]
                                       : loadBot(col);
                        const bool pc = ((cb >> (num_layers - 1)) & 1ULL) != 0;
                        b = applyLayerBackward(b, prev_r, prev_i, EF::zero(), true, pc, prev_alpha);
                        bp = b.s[2];
                        EF::store(bot_buf, 2 * num_columns + col, bp);
                    } else {
                        bp = EF::load(bot_buf, 2 * num_columns + col);
                    }
                    const bool n_bit = ((nb >> round) & 1ULL) != 0;
                    const EF term = bp * w;
                    if (!n_bit) {
                        sum0 += term;
                    }
                    sumHalf += term;
                }
            }

            reduce_and_sample(round, sum0, sumHalf, true);
            prev_alpha = s_alpha;
            prev_1m_alpha = EF::one() - prev_alpha;
        }
    }

    // ==================== PHASE 2: rounds P .. 2*P - 1 (varying curr_prefix_sum) ====================
    // In Phase 2, `next_prefix_sum` is fixed to `s_next_rho` (column-independent) and `curr_prefix_sum`
    // is fixed to `alpha` (column-independent), so `bot` is 100% IDENTICAL across all columns!
    // We store the single shared `cur_b` in `s_bot[0]`, dual vectors `v0, v1, v01` in `s_v0[0..2]`,
    // and fuse the final Phase 1 `w` update into the forward pass!
    if (single_col) {
        if (gid < num_columns) {
            if (P > 0) {
                const bool pn = ((reg_nb >> (P - 1)) & 1ULL) != 0;
                reg_w *= pn ? prev_alpha : prev_1m_alpha;
            }
            State4 st = {EF::zero(), EF::zero(), EF::one(), EF::zero()};
            for (int l = num_layers - 1; l >= 0; l--) {
                storeTop(l, gid, st);
                if (l > 0) {
                    const bool c_bit = (l < P) ? (((reg_cb >> l) & 1ULL) != 0) : false;
                    st = applyLayerForward(st, s_z_row[l], s_z_index[l], c_bit, s_next_rho[l], false, false);
                }
            }
        }
    } else {
        for (size_t col = gid; col < num_columns; col += gstride) {
            if (P > 0) {
                const bool pn = ((next_bits[col] >> (P - 1)) & 1ULL) != 0;
                EF w = EF::load(weight_buf, col);
                w *= pn ? prev_alpha : prev_1m_alpha;
                EF::store(weight_buf, col, w);
            }
            const uint64_t cb = curr_bits[col];
            State4 st = {EF::zero(), EF::zero(), EF::one(), EF::zero()};
            for (int l = num_layers - 1; l >= 0; l--) {
                storeTop(l, col, st);
                if (l > 0) {
                    const bool c_bit = (l < P) ? (((cb >> l) & 1ULL) != 0) : false;
                    st = applyLayerForward(st, s_z_row[l], s_z_index[l], c_bit, s_next_rho[l], false, false);
                }
            }
        }
    }
    if (tid == 0) {
        s_bot[0] = {EF::one(), EF::zero(), EF::zero(), EF::zero()};
    }
    __syncthreads();

    for (int k = 0; k < P; k++) {
        const int round = P + k;
        EF sum0 = EF::zero();
        EF sumHalf = EF::zero();

        if (k < num_layers) {
            if (tid == 0) {
                const State4 b = s_bot[0];
                const EF r = s_z_row[k];
                const EF i = s_z_index[k];
                const EF n_val = s_next_rho[k];
                const EF p0 = b.s[0] * r;
                const EF p1 = b.s[1] * r;
                const EF p2 = b.s[2] * r;
                const EF p3 = b.s[3] * r;
                const EF du0 = b.s[0] - p0;
                const EF du1 = p0 + b.s[1] - p1;
                const EF du2 = p1;
                const EF dv0 = b.s[2] - p2;
                const EF dv1 = p2 + b.s[3] - p3;
                const EF dv2 = p3;
                const State4 v0 = applyLayerBackwardFromDuDv(
                    du0, du1, du2, dv0, dv1, dv2, i, EF::zero(), true, false, n_val);
                const State4 v1 = applyLayerBackwardFromDuDv(
                    du0, du1, du2, dv0, dv1, dv2, i, EF::zero(), true, true, n_val);
                State4 v01;
#pragma unroll
                for (int c = 0; c < 4; c++) v01.s[c] = v0.s[c] + v1.s[c];
                s_v0[0] = v0;
                s_v0[1] = v1;
                s_v0[2] = v01;
            }
            __syncthreads();

            State4 S0 = {EF::zero(), EF::zero(), EF::zero(), EF::zero()};
            State4 S1 = {EF::zero(), EF::zero(), EF::zero(), EF::zero()};

            if (single_col) {
                if (gid < num_columns) {
                    if (k > 0) {
                        const bool pc = ((reg_cb >> (k - 1)) & 1ULL) != 0;
                        reg_w *= pc ? prev_alpha : prev_1m_alpha;
                    }
                    const bool c_bit = ((reg_cb >> k) & 1ULL) != 0;
                    const State4 s = loadTop(k, gid);
                    State4& dst = c_bit ? S1 : S0;
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        dst.s[c] = s.s[c] * reg_w;
                    }
                }
            } else {
                const bool store_w = (k + 1 < P);
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const uint64_t cb = curr_bits[col];
                    EF w = EF::load(weight_buf, col);
                    if (k > 0) {
                        const bool pc = ((cb >> (k - 1)) & 1ULL) != 0;
                        w *= pc ? prev_alpha : prev_1m_alpha;
                        if (store_w) {
                            EF::store(weight_buf, col, w);
                        }
                    }
                    const bool c_bit = ((cb >> k) & 1ULL) != 0;
                    const State4 s = loadTop(k, col);
                    if (!c_bit) {
#pragma unroll
                        for (int c = 0; c < 4; c++) S0.s[c] += s.s[c] * w;
                    } else {
#pragma unroll
                        for (int c = 0; c < 4; c++) S1.s[c] += s.s[c] * w;
                    }
                }
            }

            const State4 v0 = s_v0[0];
            const State4 v01 = s_v0[2];
            State4 Stot;
#pragma unroll
            for (int c = 0; c < 4; c++) Stot.s[c] = S0.s[c] + S1.s[c];
            sum0 = dotState4(v0, S0);
            sumHalf = dotState4(v01, Stot) * half_base;
        } else {
            EF w0 = EF::zero();
            EF w1 = EF::zero();
            if (single_col) {
                if (gid < num_columns) {
                    if (k > 0) {
                        const bool pc = ((reg_cb >> (k - 1)) & 1ULL) != 0;
                        reg_w *= pc ? prev_alpha : prev_1m_alpha;
                    }
                    const bool c_bit = ((reg_cb >> k) & 1ULL) != 0;
                    if (!c_bit) w0 = reg_w;
                    else w1 = reg_w;
                }
            } else {
                const bool store_w = (k + 1 < P);
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const uint64_t cb = curr_bits[col];
                    EF w = EF::load(weight_buf, col);
                    if (k > 0) {
                        const bool pc = ((cb >> (k - 1)) & 1ULL) != 0;
                        w *= pc ? prev_alpha : prev_1m_alpha;
                        if (store_w) {
                            EF::store(weight_buf, col, w);
                        }
                    }
                    const bool c_bit = ((cb >> k) & 1ULL) != 0;
                    if (!c_bit) w0 += w;
                    else w1 += w;
                }
            }
            const EF bp = s_bot[0].s[2];
            sum0 = bp * w0;
            sumHalf = bp * (w0 + w1);
        }

        reduce_and_sample(round, sum0, sumHalf, false);
        prev_alpha = s_alpha;
        prev_1m_alpha = EF::one() - prev_alpha;

        if (k + 1 < P && k < num_layers) {
            if (tid == 0) {
                const State4 v0 = s_v0[0];
                const State4 v1 = s_v0[1];
                State4 nb;
#pragma unroll
                for (int c = 0; c < 4; c++) {
                    nb.s[c] = v0.s[c] + prev_alpha * (v1.s[c] - v0.s[c]);
                }
                s_bot[0] = nb;
            }
            __syncthreads();
        }
    }

    if constexpr (std::is_same_v<Challenger, DuplexChallenger>) {
        if (bid == 0 && tid < 16) {
            challenger.raw_sponge()[tid] = sponge_lane;
            if (tid < 8) {
                challenger.raw_input()[tid] = s_ch.input_buffer[tid];
                challenger.raw_output()[tid] = s_ch.output_buffer[tid];
            }
            if (tid == 0) {
                challenger.raw_sizes()[0] = static_cast<size_t>(s_ch.in_len);
                challenger.raw_sizes()[1] = static_cast<size_t>(s_ch.out_len);
            }
        }
    }
}

extern "C" rustCudaError_t launch_fused_jagged_eval_sumcheck_coop(
    void* kernel_ptr,
    unsigned int desired_blocks,
    unsigned int block_x,
    void** kernel_args,
    cudaStream_t stream) {
    // For single-block launches (desired_blocks <= 1), skip cooperative launch overhead and
    // host occupancy/attribute queries; single-block non-cooperative launch runs concurrently
    // alongside other shard streams with zero grid-wide barriers.
    if (desired_blocks <= 1u &&
        (block_x <= 256u ||
         (block_x <= 512u &&
          kernel_ptr == (void *)fusedJaggedEvalSumcheck<kb31_t, kb31_extension_t, DuplexChallenger, 512>))) {
        dim3 grid(1, 1, 1);
        dim3 block(block_x, 1, 1);
        CUDA_OK(cudaLaunchKernel(kernel_ptr, grid, block, kernel_args, 0, stream));
        return CUDA_SUCCESS_CSL;
    }
    cudaFuncAttributes attr{};
    CUDA_OK(cudaFuncGetAttributes(&attr, kernel_ptr));
    if (attr.maxThreadsPerBlock > 0 && block_x > static_cast<unsigned int>(attr.maxThreadsPerBlock)) {
        block_x = static_cast<unsigned int>(attr.maxThreadsPerBlock);
    }
    if (desired_blocks <= 1u) {
        dim3 grid(1, 1, 1);
        dim3 block(block_x, 1, 1);
        CUDA_OK(cudaLaunchKernel(kernel_ptr, grid, block, kernel_args, 0, stream));
        return CUDA_SUCCESS_CSL;
    }
    int dev = 0;
    CUDA_OK(cudaGetDevice(&dev));
    int num_sms = 0;
    CUDA_OK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev));
    int max_blocks_per_sm = 0;
    CUDA_OK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &max_blocks_per_sm, kernel_ptr, static_cast<int>(block_x), 0));
    unsigned int max_coop = static_cast<unsigned int>(num_sms * max_blocks_per_sm);
    if (max_coop == 0u) max_coop = 1u;
    unsigned int grid_x = desired_blocks;
    if (grid_x > max_coop) grid_x = max_coop;
    if (grid_x > 64u) grid_x = 64u;
    if (grid_x == 0u) grid_x = 1u;
    dim3 grid(grid_x, 1, 1);
    dim3 block(block_x, 1, 1);
    CUDA_OK(cudaLaunchCooperativeKernel(kernel_ptr, grid, block, kernel_args, 0, stream));
    return CUDA_SUCCESS_CSL;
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

extern "C" void *fused_jagged_eval_sumcheck_kernel_duplex()
{
    return (void *)fusedJaggedEvalSumcheck<kb31_t, kb31_extension_t, DuplexChallenger, 512>;
}

extern "C" void *fused_jagged_eval_sumcheck_kernel_multi_field_32()
{
    return (void *)fusedJaggedEvalSumcheck<kb31_t, kb31_extension_t, MultiField32Challenger, 256>;
}
