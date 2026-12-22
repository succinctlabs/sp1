// Per-chip geq correction + per-round VirtualGeq state update.
//
// See `geq_corrections.cuh` for the full algorithm description.

#include "zerocheck/geq_corrections.cuh"
#include "zerocheck/bivariate.cuh"
#include "zerocheck/sequential.cuh"
#include "config.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

namespace {

__device__ __forceinline__ bool is_ext_zero(const ext_t& x) {
    return (x.value[0].val | x.value[1].val | x.value[2].val | x.value[3].val) == 0u;
}

// ============================================================================
// fix_geq_state — apply `VirtualGeq::fix_last_variable(alpha)` per chip.
// ============================================================================
__global__ void zerocheck_fix_geq_state(
    VirtualGeqState* __restrict__ state,
    uint32_t n_chips,
    ext_t alpha
) {
    uint32_t chip_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (chip_idx >= n_chips) {
        return;
    }
    VirtualGeqState s = state[chip_idx];
    if (s.num_vars == 0u) {
        __trap();
    }
    uint32_t new_threshold = s.threshold >> 1;
    ext_t new_eq;
    if ((s.threshold & 1u) == 0u) {
        new_eq = (ext_t::one() - alpha) * s.eq_coefficient;
    } else {
        new_eq = alpha * (s.eq_coefficient + s.geq_coefficient) - s.geq_coefficient;
    }
    state[chip_idx].threshold = new_threshold;
    state[chip_idx].eq_coefficient = new_eq;
    state[chip_idx].num_vars = s.num_vars - 1;
}

// ============================================================================
// geq_corrections — per-chip closed-form correction summed in one kernel.
//
// Rows with `row_idx < (threshold >> 1)` have both `2*row_idx` and `2*row_idx+1`
// strictly below `threshold`, contributing zero. Rows with `row_idx > (threshold >> 1)`
// have both strictly above `threshold`, contributing `lagr * geq_coefficient` to
// both `A_z` and `A_o`. We sum only `row_idx > start_row` (branchless, no mul
// inside loop) and add the single boundary row `start_row` on thread 0.
// ============================================================================
__global__ void zerocheck_geq_corrections(
    const uint32_t* __restrict__ geq_chip_indices,
    uint32_t n_geq_chips,
    const VirtualGeqState* __restrict__ geq_state,
    const ext_t* __restrict__ chip_pad_adj,
    const ext_t* __restrict__ powers_of_lambda,
    const ChipLayout* __restrict__ chip_layouts,
    const ext_t* __restrict__ partial_lagrange,
    uint32_t rest_point_dim,
    ext_t* __restrict__ partials  // 3 slots per geq chip, laid out as [idx][e]
) {
    (void)n_geq_chips;
    const uint32_t out_idx = blockIdx.x;
    const uint32_t chip_idx = geq_chip_indices[out_idx];
    const ext_t pad_adj = ext_t::load(chip_pad_adj, chip_idx);
    if (is_ext_zero(pad_adj)) {
        if (threadIdx.x < 3u) {
            ext_t::store(partials, out_idx * 3u + threadIdx.x, ext_t::zero());
        }
        return;
    }

    const VirtualGeqState s = geq_state[chip_idx];
    const ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);
    const ChipLayout lay = chip_layouts[chip_idx];

    const uint32_t row_limit = 1u << rest_point_dim;
    const uint32_t chip_row_count = lay.height / 2u;
    const uint32_t in_limit = chip_row_count < row_limit ? chip_row_count : row_limit;
    const uint32_t start_row = s.threshold >> 1;

    ext_t thread_both = ext_t::zero();
    for (uint32_t row_idx = start_row + 1u + threadIdx.x; row_idx < in_limit;
         row_idx += blockDim.x) {
        thread_both += ext_t::load(partial_lagrange, row_idx);
    }

    __shared__ ext_t s_warp[8];  // supports blockDim.x <= 256
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    ext_t w_sum = cg::reduce(tile, thread_both, cg::plus<ext_t>());
    if (lane == 0) {
        s_warp[warp_id] = w_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ext_t S_both = ext_t::zero();
        for (int w = 0; w < nwarps; w++) {
            S_both += s_warp[w];
        }
        ext_t A_z = S_both * s.geq_coefficient;
        ext_t A_o = A_z;
        if (start_row < in_limit) {
            ext_t lagr = ext_t::load(partial_lagrange, start_row);
            if ((s.threshold & 1u) == 0u) {
                A_z += lagr * (s.geq_coefficient + s.eq_coefficient);
                A_o += lagr * s.geq_coefficient;
            } else {
                A_o += lagr * (s.geq_coefficient + s.eq_coefficient);
            }
        }

        ext_t diff = A_o - A_z;
        ext_t d2 = diff + diff;
        ext_t S0 = A_z;
        ext_t S1 = A_z + d2;
        ext_t S2 = S1 + d2;

        ext_t coeff = lambda * pad_adj;
        const uint32_t base = out_idx * 3u;
        ext_t::store(partials, base + 0u, ext_t::zero() - coeff * S0);
        ext_t::store(partials, base + 1u, ext_t::zero() - coeff * S1);
        ext_t::store(partials, base + 2u, ext_t::zero() - coeff * S2);
    }
}

// ============================================================================
// geq_corrections_bivariate — padded-row correction for fused rounds 0-1.
//
// Same threshold-skip optimization over quadruples (`start_quad = threshold >> 2`).
// ============================================================================
__global__ void zerocheck_geq_corrections_bivariate(
    const uint32_t* __restrict__ geq_chip_indices,
    uint32_t n_geq_chips,
    const VirtualGeqState* __restrict__ geq_state,
    const ext_t* __restrict__ chip_pad_adj,
    const ext_t* __restrict__ powers_of_lambda,
    const ChipLayout* __restrict__ chip_layouts,
    const ext_t* __restrict__ partial_lagrange,
    uint32_t rest_point_dim,
    ext_t* __restrict__ partials  // 12 slots per geq chip, laid out as [idx][e]
) {
    (void)n_geq_chips;
    const uint32_t out_idx = blockIdx.x;
    const uint32_t chip_idx = geq_chip_indices[out_idx];
    const ext_t pad_adj = ext_t::load(chip_pad_adj, chip_idx);
    if (is_ext_zero(pad_adj)) {
        if (threadIdx.x < (uint32_t)BIVARIATE_NUM_NODES) {
            ext_t::store(
                partials, out_idx * (uint32_t)BIVARIATE_NUM_NODES + threadIdx.x, ext_t::zero());
        }
        return;
    }

    const VirtualGeqState s = geq_state[chip_idx];
    const ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);
    const ChipLayout lay = chip_layouts[chip_idx];

    const uint32_t quad_limit = 1u << rest_point_dim;
    const uint32_t chip_quad_count = (lay.height + 3u) / 4u;
    const uint32_t in_limit = chip_quad_count < quad_limit ? chip_quad_count : quad_limit;
    const uint32_t start_quad = s.threshold >> 2;

    ext_t thread_all = ext_t::zero();
    for (uint32_t quad_idx = start_quad + 1u + threadIdx.x; quad_idx < in_limit;
         quad_idx += blockDim.x) {
        thread_all += ext_t::load(partial_lagrange, quad_idx);
    }

    __shared__ ext_t s_warp[8];  // supports blockDim.x <= 256
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    ext_t w_sum = cg::reduce(tile, thread_all, cg::plus<ext_t>());
    if (lane == 0) {
        s_warp[warp_id] = w_sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ext_t S_all = ext_t::zero();
        for (int w = 0; w < nwarps; w++) {
            S_all += s_warp[w];
        }
        ext_t base_sum = S_all * s.geq_coefficient;
        ext_t a00 = base_sum;
        ext_t a01 = base_sum;
        ext_t a10 = base_sum;
        ext_t a11 = base_sum;
        if (start_quad < in_limit) {
            ext_t lagr = ext_t::load(partial_lagrange, start_quad);
            const uint32_t rem = s.threshold & 3u;
            const ext_t eq_plus_geq = lagr * (s.geq_coefficient + s.eq_coefficient);
            const ext_t geq_only = lagr * s.geq_coefficient;
            if (rem == 0u) {
                a00 += eq_plus_geq;
                a01 += geq_only;
                a10 += geq_only;
                a11 += geq_only;
            } else if (rem == 1u) {
                a01 += eq_plus_geq;
                a10 += geq_only;
                a11 += geq_only;
            } else if (rem == 2u) {
                a10 += eq_plus_geq;
                a11 += geq_only;
            } else {
                a11 += eq_plus_geq;
            }
        }

        const ext_t coeff = lambda * pad_adj;
        const ext_t ax = a10 - a00;
        const ext_t ay = a01 - a00;
        const ext_t axy = (a11 - a10) - ay;
        const uint32_t base = out_idx * (uint32_t)BIVARIATE_NUM_NODES;
        for (int e = 0; e < BIVARIATE_NUM_NODES; e++) {
            const BivariateNode nd = bivariate_node(e);
            ext_t S = a00 + mul_small_pow2(ax, nd.cx) + mul_small_pow2(ay, nd.cy)
                + mul_small_pow2(axy, nd.cxy);
            ext_t::store(partials, base + (uint32_t)e, ext_t::zero() - coeff * S);
        }
    }
}

}  // namespace

extern "C" void* zerocheck_fix_geq_state_kernel() {
    return (void*)zerocheck_fix_geq_state;
}

extern "C" void* zerocheck_geq_corrections_kernel() {
    return (void*)zerocheck_geq_corrections;
}

extern "C" void* zerocheck_geq_corrections_bivariate_kernel() {
    return (void*)zerocheck_geq_corrections_bivariate;
}
