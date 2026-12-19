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

// Fused O(L) jagged evaluation sumcheck kernel.
// Runs all 2 * prefix_sum_length rounds on device with one top-down pass per phase and O(1)
// factored dual bottom-vector updates per round. Launched with blockDim.x == 512 (single-block
// non-cooperative launch for num_columns <= 2048 to eliminate grid-wide cooperative barriers
// and allow concurrent execution alongside other shards; cooperative launch for larger grids).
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

    const int num_layers = static_cast<int>(max(z_index_length, z_row_length)) + 1;
    const int P = static_cast<int>(prefix_sum_length);
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int nblocks = gridDim.x;
    const size_t gid = static_cast<size_t>(bid) * blockDim.x + tid;
    const size_t gstride = static_cast<size_t>(nblocks) * blockDim.x;
    const bool single_col_per_thread = (num_columns <= gstride);

    __shared__ EF s_z_row[MAX_LAYERS];
    __shared__ EF s_z_index[MAX_LAYERS];
    __shared__ EF s_next_rho[MAX_LAYERS];
    __shared__ EF s_red[2][32];
    __shared__ EF s_coeffs[3];
    __shared__ EF s_alpha;
    __shared__ sp1_duplex::PackedDuplexState s_ch;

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
    __syncthreads();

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

    // Register-resident column state when `num_columns <= gstride` (zero bot/weight global traffic).
    uint64_t reg_cb = 0ULL;
    uint64_t reg_nb = 0ULL;
    State4 reg_b = {EF::one(), EF::zero(), EF::zero(), EF::zero()};
    EF reg_w = EF::zero();

    // ==================== PHASE 1: rounds 0 .. P - 1 (varying next_prefix_sum) ====================
    if (single_col_per_thread) {
        if (gid < num_columns) {
            reg_cb = curr_bits[gid];
            reg_nb = next_bits[gid];
            State4 st = {EF::zero(), EF::zero(), EF::one(), EF::zero()};
            for (int l = num_layers - 1; l >= 0; l--) {
                storeTop(l, gid, st);
                if (l > 0) {
                    bool c_bit = (l < P) ? (((reg_cb >> l) & 1ULL) != 0) : false;
                    bool n_bit = (l < P) ? (((reg_nb >> l) & 1ULL) != 0) : false;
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
                    bool c_bit = (l < P) ? (((cb >> l) & 1ULL) != 0) : false;
                    bool n_bit = (l < P) ? (((nb >> l) & 1ULL) != 0) : false;
                    st = applyLayerForward(st, s_z_row[l], s_z_index[l], c_bit, EF::zero(), true, n_bit);
                }
            }
            State4 init_bot = {EF::one(), EF::zero(), EF::zero(), EF::zero()};
            storeBot(col, init_bot);
            EF::store(weight_buf, col, EF::load(z_col_eq_vals, col));
        }
    }

    for (int round = 0; round < P; round++) {
        EF sum0 = EF::zero();
        EF sumHalf = EF::zero();

        // Cached backward intermediates for single-col-per-thread path (avoids recomputing
        // du0..dv2 and i-weights in applyLayerBackward after reduce_and_sample).
        EF c_db_i = EF::zero();
        EF c_dd_i = EF::zero();
        EF c_de_1mi = EF::zero();
        EF c_dg_1mi = EF::zero();
        EF c_dnext0 = EF::zero();
        EF c_dnext1 = EF::zero();

        if (round < num_layers) {
            const EF r = s_z_row[round];
            const EF i = s_z_index[round];

            if (single_col_per_thread) {
                if (gid < num_columns) {
                    const bool c_bit = ((reg_cb >> round) & 1ULL) != 0;
                    const bool n_bit = ((reg_nb >> round) & 1ULL) != 0;
                    const State4 s = loadTop(round, gid);

                    const EF p0 = reg_b.s[0] * r;
                    const EF p1 = reg_b.s[1] * r;
                    const EF p2 = reg_b.s[2] * r;
                    const EF p3 = reg_b.s[3] * r;
                    const EF du0 = reg_b.s[0] - p0;
                    const EF du1 = p0 + reg_b.s[1] - p1;
                    const EF du2 = p1;
                    const EF dv0 = reg_b.s[2] - p2;
                    const EF dv1 = p2 + reg_b.s[3] - p3;
                    const EF dv2 = p3;

                    EF base_term;
                    if (!c_bit) {
                        c_db_i = du1 * i;
                        c_dd_i = EF::zero();
                        c_de_1mi = dv0 - dv0 * i;
                        c_dg_1mi = dv2 - dv2 * i;
                        c_dnext0 = du0 + (dv1 - du0) * i;
                        c_dnext1 = du2 - du2 * i;
                        base_term = c_db_i * s.s[0] + c_de_1mi * s.s[2] + c_dg_1mi * s.s[3];
                    } else {
                        c_db_i = du0 * i;
                        c_dd_i = du2 * i;
                        c_de_1mi = EF::zero();
                        c_dg_1mi = dv1 - dv1 * i;
                        c_dnext0 = dv0 * i;
                        c_dnext1 = du1 + (dv2 - du1) * i;
                        base_term = c_db_i * s.s[0] + c_dd_i * s.s[1] + c_dg_1mi * s.s[3];
                    }

                    if (!n_bit) {
                        const EF bp0 = base_term + c_dnext0 * s.s[0] + c_dnext1 * s.s[1];
                        sum0 += bp0 * reg_w;
                    }
                    // Accumulate 2 * bpHalf * reg_w and scale by half_base once outside.
                    const EF two_bpHalf = (base_term + base_term) +
                                          c_dnext0 * (s.s[0] + s.s[2]) +
                                          c_dnext1 * (s.s[1] + s.s[3]);
                    sumHalf += two_bpHalf * reg_w;
                }
            } else {
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const bool c_bit = ((curr_bits[col] >> round) & 1ULL) != 0;
                    const bool n_bit = ((next_bits[col] >> round) & 1ULL) != 0;
                    const State4 s = loadTop(round, col);
                    const State4 b = loadBot(col);
                    const EF w = EF::load(weight_buf, col);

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

                    EF base_term, coeff_n0, coeff_n1;
                    if (!c_bit) {
                        const EF db_i = du1 * i;
                        const EF de_1mi = dv0 - dv0 * i;
                        const EF dg_1mi = dv2 - dv2 * i;
                        coeff_n0 = du0 + (dv1 - du0) * i;
                        coeff_n1 = du2 - du2 * i;
                        base_term = db_i * s.s[0] + de_1mi * s.s[2] + dg_1mi * s.s[3];
                    } else {
                        const EF db_i = du0 * i;
                        const EF dd_i = du2 * i;
                        const EF dg_1mi = dv1 - dv1 * i;
                        coeff_n0 = dv0 * i;
                        coeff_n1 = du1 + (dv2 - du1) * i;
                        base_term = db_i * s.s[0] + dd_i * s.s[1] + dg_1mi * s.s[3];
                    }

                    if (!n_bit) {
                        const EF bp0 = base_term + coeff_n0 * s.s[0] + coeff_n1 * s.s[1];
                        sum0 += bp0 * w;
                    }
                    const EF two_bpHalf = (base_term + base_term) +
                                          coeff_n0 * (s.s[0] + s.s[2]) +
                                          coeff_n1 * (s.s[1] + s.s[3]);
                    sumHalf += two_bpHalf * w;
                }
            }
            sumHalf *= half_base;
        } else {
            if (single_col_per_thread) {
                if (gid < num_columns) {
                    const bool n_bit = ((reg_nb >> round) & 1ULL) != 0;
                    const EF term = reg_b.s[2] * reg_w;
                    if (!n_bit) {
                        sum0 += term;
                    }
                    sumHalf += term;
                }
            } else {
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const bool n_bit = ((next_bits[col] >> round) & 1ULL) != 0;
                    const EF bp = EF::load(bot_buf, 2 * num_columns + col);
                    const EF term = bp * EF::load(weight_buf, col);
                    if (!n_bit) {
                        sum0 += term;
                    }
                    sumHalf += term;
                }
            }
        }

        reduce_and_sample(round, sum0, sumHalf, true);

        const EF alpha = s_alpha;
        const EF one_minus_alpha = EF::one() - alpha;
        const bool update_bot = (round < num_layers);

        if (single_col_per_thread) {
            if (gid < num_columns) {
                const bool n_bit = ((reg_nb >> round) & 1ULL) != 0;
                reg_w *= n_bit ? alpha : one_minus_alpha;
                if (update_bot) {
                    const EF t0 = c_dnext0 * alpha;
                    const EF t1 = c_dnext1 * alpha;
                    reg_b.s[0] = c_db_i + (c_dnext0 - t0);
                    reg_b.s[1] = c_dd_i + (c_dnext1 - t1);
                    reg_b.s[2] = c_de_1mi + t0;
                    reg_b.s[3] = c_dg_1mi + t1;
                }
            }
        } else {
            const EF r = update_bot ? s_z_row[round] : EF::zero();
            const EF i = update_bot ? s_z_index[round] : EF::zero();
            for (size_t col = gid; col < num_columns; col += gstride) {
                const bool n_bit = ((next_bits[col] >> round) & 1ULL) != 0;
                EF w = EF::load(weight_buf, col);
                w *= n_bit ? alpha : one_minus_alpha;
                EF::store(weight_buf, col, w);

                if (update_bot) {
                    const bool c_bit = ((curr_bits[col] >> round) & 1ULL) != 0;
                    State4 b = loadBot(col);
                    b = applyLayerBackward(b, r, i, EF::zero(), true, c_bit, alpha);
                    storeBot(col, b);
                }
            }
        }
    }

    // ==================== PHASE 2: rounds P .. 2*P - 1 (varying curr_prefix_sum) ====================
    if (single_col_per_thread) {
        if (gid < num_columns) {
            State4 st = {EF::zero(), EF::zero(), EF::one(), EF::zero()};
            for (int l = num_layers - 1; l >= 0; l--) {
                storeTop(l, gid, st);
                if (l > 0) {
                    const bool c_bit = (l < P) ? (((reg_cb >> l) & 1ULL) != 0) : false;
                    st = applyLayerForward(st, s_z_row[l], s_z_index[l], c_bit, s_next_rho[l], false, false);
                }
            }
            reg_b = {EF::one(), EF::zero(), EF::zero(), EF::zero()};
        }
    } else {
        for (size_t col = gid; col < num_columns; col += gstride) {
            const uint64_t cb = curr_bits[col];
            State4 st = {EF::zero(), EF::zero(), EF::one(), EF::zero()};
            for (int l = num_layers - 1; l >= 0; l--) {
                storeTop(l, col, st);
                if (l > 0) {
                    const bool c_bit = (l < P) ? (((cb >> l) & 1ULL) != 0) : false;
                    st = applyLayerForward(st, s_z_row[l], s_z_index[l], c_bit, s_next_rho[l], false, false);
                }
            }
            State4 init_bot = {EF::one(), EF::zero(), EF::zero(), EF::zero()};
            storeBot(col, init_bot);
        }
    }

    for (int k = 0; k < P; k++) {
        const int round = P + k;
        EF sum0 = EF::zero();
        EF sumHalf = EF::zero();

        EF c_du0 = EF::zero(), c_du1 = EF::zero(), c_du2 = EF::zero();
        EF c_dv0 = EF::zero(), c_dv1 = EF::zero(), c_dv2 = EF::zero();

        if (k < num_layers) {
            const EF r = s_z_row[k];
            const EF i = s_z_index[k];
            const EF n_val = s_next_rho[k];

            if (single_col_per_thread) {
                if (gid < num_columns) {
                    const bool c_bit = ((reg_cb >> k) & 1ULL) != 0;
                    const State4 s = loadTop(k, gid);

                    const EF next0 = s.s[0] + n_val * (s.s[2] - s.s[0]);
                    const EF next1 = s.s[1] + n_val * (s.s[3] - s.s[1]);
                    const EF next0_i = next0 * i;
                    const EF next1_i = next1 * i;
                    const EF a = next0 - next0_i;
                    const EF bv = s.s[0] * i;
                    const EF cc = next1 - next1_i;
                    const EF d = s.s[1] * i;
                    const EF e = s.s[2] - s.s[2] * i;
                    const EF f = next0_i;
                    const EF g = s.s[3] - s.s[3] * i;
                    const EF h = next1_i;

                    const EF p0 = reg_b.s[0] * r;
                    const EF p1 = reg_b.s[1] * r;
                    const EF p2 = reg_b.s[2] * r;
                    const EF p3 = reg_b.s[3] * r;
                    c_du0 = reg_b.s[0] - p0;
                    c_du1 = p0 + reg_b.s[1] - p1;
                    c_du2 = p1;
                    c_dv0 = reg_b.s[2] - p2;
                    c_dv1 = p2 + reg_b.s[3] - p3;
                    c_dv2 = p3;

                    if (!c_bit) {
                        const EF bp0 = c_du0 * a + c_du1 * bv + c_du2 * cc + c_dv0 * e + c_dv1 * f + c_dv2 * g;
                        const EF bp1 = c_du0 * bv + c_du1 * cc + c_du2 * d + c_dv0 * f + c_dv1 * g + c_dv2 * h;
                        sum0 += bp0 * reg_w;
                        sumHalf += (bp0 + bp1) * reg_w;
                    } else {
                        const EF two_bpHalf = c_du0 * (a + bv) + c_du1 * (bv + cc) + c_du2 * (cc + d) +
                                              c_dv0 * (e + f) + c_dv1 * (f + g) + c_dv2 * (g + h);
                        sumHalf += two_bpHalf * reg_w;
                    }
                }
            } else {
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const bool c_bit = ((curr_bits[col] >> k) & 1ULL) != 0;
                    const State4 s = loadTop(k, col);
                    const State4 b = loadBot(col);
                    const EF w = EF::load(weight_buf, col);

                    const EF next0 = s.s[0] + n_val * (s.s[2] - s.s[0]);
                    const EF next1 = s.s[1] + n_val * (s.s[3] - s.s[1]);
                    const EF next0_i = next0 * i;
                    const EF next1_i = next1 * i;
                    const EF a = next0 - next0_i;
                    const EF bv = s.s[0] * i;
                    const EF cc = next1 - next1_i;
                    const EF d = s.s[1] * i;
                    const EF e = s.s[2] - s.s[2] * i;
                    const EF f = next0_i;
                    const EF g = s.s[3] - s.s[3] * i;
                    const EF h = next1_i;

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

                    if (!c_bit) {
                        const EF bp0 = du0 * a + du1 * bv + du2 * cc + dv0 * e + dv1 * f + dv2 * g;
                        const EF bp1 = du0 * bv + du1 * cc + du2 * d + dv0 * f + dv1 * g + dv2 * h;
                        sum0 += bp0 * w;
                        sumHalf += (bp0 + bp1) * w;
                    } else {
                        const EF two_bpHalf = du0 * (a + bv) + du1 * (bv + cc) + du2 * (cc + d) +
                                              dv0 * (e + f) + dv1 * (f + g) + dv2 * (g + h);
                        sumHalf += two_bpHalf * w;
                    }
                }
            }
            sumHalf *= half_base;
        } else {
            if (single_col_per_thread) {
                if (gid < num_columns) {
                    const bool c_bit = ((reg_cb >> k) & 1ULL) != 0;
                    const EF term = reg_b.s[2] * reg_w;
                    if (!c_bit) {
                        sum0 += term;
                    }
                    sumHalf += term;
                }
            } else {
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const bool c_bit = ((curr_bits[col] >> k) & 1ULL) != 0;
                    const EF bp = EF::load(bot_buf, 2 * num_columns + col);
                    const EF term = bp * EF::load(weight_buf, col);
                    if (!c_bit) {
                        sum0 += term;
                    }
                    sumHalf += term;
                }
            }
        }

        reduce_and_sample(round, sum0, sumHalf, false);

        if (k + 1 < P) {
            const EF alpha = s_alpha;
            const EF one_minus_alpha = EF::one() - alpha;
            const bool update_bot = (k < num_layers);
            const EF i = update_bot ? s_z_index[k] : EF::zero();
            const EF n_val = update_bot ? s_next_rho[k] : EF::zero();

            if (single_col_per_thread) {
                if (gid < num_columns) {
                    const bool c_bit = ((reg_cb >> k) & 1ULL) != 0;
                    reg_w *= c_bit ? alpha : one_minus_alpha;
                    if (update_bot) {
                        reg_b = applyLayerBackwardFromDuDv(
                            c_du0, c_du1, c_du2, c_dv0, c_dv1, c_dv2, i, alpha, false, false, n_val);
                    }
                }
            } else {
                const EF r = update_bot ? s_z_row[k] : EF::zero();
                for (size_t col = gid; col < num_columns; col += gstride) {
                    const bool c_bit = ((curr_bits[col] >> k) & 1ULL) != 0;
                    EF w = EF::load(weight_buf, col);
                    w *= c_bit ? alpha : one_minus_alpha;
                    EF::store(weight_buf, col, w);

                    if (update_bot) {
                        State4 b = loadBot(col);
                        b = applyLayerBackward(b, r, i, alpha, false, false, n_val);
                        storeBot(col, b);
                    }
                }
            }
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
    if (desired_blocks <= 1u && block_x <= 256u) {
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
    return (void *)fusedJaggedEvalSumcheck<kb31_t, kb31_extension_t, DuplexChallenger, 256>;
}

extern "C" void *fused_jagged_eval_sumcheck_kernel_multi_field_32()
{
    return (void *)fusedJaggedEvalSumcheck<kb31_t, kb31_extension_t, MultiField32Challenger, 256>;
}
