// Per-chip GKR column sweep — see gkr_sweep.cuh for the algorithm overview.
//
// Exploits linearity of the GKR batch sum:
//   Σ_row eq[row] Σ_i g_i (z_{i,row} + ep * (o_{i,row} - z_{i,row}))
//   = S_z + ep * (S_o - S_z)  for ep ∈ {0, 2, 4}.
// Computing S_z and S_o in a single pass (`grid.z == 1`) cuts trace reads 2.5×,
// gkr_powers reads 3×, arithmetic 33%, and block launches 3×.

#include "zerocheck/gkr_sweep.cuh"
#include "zerocheck/bivariate.cuh"
#include "zerocheck/sequential.cuh"
#include "config.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <type_traits>

namespace cg = cooperative_groups;

namespace {

template <typename K>
__global__ void zerocheck_gkr_sweep(
    const BlockDispatch* __restrict__ dispatch,
    const ChipLayout* __restrict__ chip_layouts,
    const ChipGkrInfo* __restrict__ chip_gkr,
    const K* __restrict__ trace_data,
    const ext_t* __restrict__ gkr_powers,
    const ext_t* __restrict__ partial_lagrange,
    const ext_t* __restrict__ powers_of_lambda,
    uint32_t rest_point_dim,
    ext_t* __restrict__ partials
) {
    BlockDispatch disp = dispatch[blockIdx.x];
    uint32_t chip_idx = disp.chunk_id;
    ChipLayout lay = chip_layouts[chip_idx];
    ChipGkrInfo gkr = chip_gkr[chip_idx];

    const uint32_t row_limit = 1u << rest_point_dim;
    const uint32_t raw_end = disp.row_offset + disp.n_rows;
    const uint32_t row_end = raw_end < row_limit ? raw_end : row_limit;
    const ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);

    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = GKR_SWEEP_BLOCK_SIZE / WARP_SIZE;
    auto block = cg::this_thread_block();

    const uint32_t total_width = gkr.main_width + gkr.prep_width;
    const uint32_t eff_rows = row_end > disp.row_offset ? (row_end - disp.row_offset) : 0u;
    ext_t thread_z = ext_t::zero();
    ext_t thread_o = ext_t::zero();
    // Trace data is column-major: thread-per-row achieves 100% coalesced DRAM loads
    // and uniform L1 broadcast of `gkr_powers[i]`. Only fall back to warp-per-row on
    // tiny tail rounds (`eff_rows < 32`) with wide chips where 1 warp needs column parallelism.
    if (total_width <= (uint32_t)WARP_SIZE || eff_rows >= (uint32_t)WARP_SIZE) {
        // ---- Narrow path: thread-per-row, columns in inner loop ----
        for (uint32_t row_idx = disp.row_offset + threadIdx.x;
             row_idx < row_end;
             row_idx += blockDim.x)
        {
            ext_t gz = ext_t::zero();
            ext_t go = ext_t::zero();
            const size_t row_off = (size_t)row_idx << 1;
            for (uint32_t i = 0; i < gkr.main_width; i++) {
                const size_t idx0 = lay.main_ptr + (size_t)i * (size_t)lay.height + row_off;
                ext_t gp = ext_t::load(gkr_powers, i);
                gz += gp * K::load(trace_data, idx0);
                go += gp * K::load(trace_data, idx0 + 1);
            }
            for (uint32_t i = 0; i < gkr.prep_width; i++) {
                const size_t idx0 = lay.preprocessed_ptr + (size_t)i * (size_t)lay.height + row_off;
                ext_t gp = ext_t::load(gkr_powers, gkr.main_width + i);
                gz += gp * K::load(trace_data, idx0);
                go += gp * K::load(trace_data, idx0 + 1);
            }
            ext_t eq = ext_t::load(partial_lagrange, row_idx);
            thread_z += gz * eq;
            thread_o += go * eq;
        }
    } else {
        // ---- Wide path: warp-per-row, lane-strided columns ----
        const int warp_id = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        auto warp = cg::tiled_partition<WARP_SIZE>(block);
        for (uint32_t row_idx = disp.row_offset + warp_id; row_idx < row_end;
             row_idx += WARPS_PER_BLOCK)
        {
            ext_t lane_z = ext_t::zero();
            ext_t lane_o = ext_t::zero();
            const size_t row_off = (size_t)row_idx << 1;
            for (uint32_t col = (uint32_t)lane; col < gkr.main_width; col += WARP_SIZE) {
                const size_t idx0 = lay.main_ptr + (size_t)col * (size_t)lay.height + row_off;
                ext_t gp = ext_t::load(gkr_powers, col);
                lane_z += gp * K::load(trace_data, idx0);
                lane_o += gp * K::load(trace_data, idx0 + 1);
            }
            for (uint32_t col = (uint32_t)lane; col < gkr.prep_width; col += WARP_SIZE) {
                const size_t idx0 =
                    lay.preprocessed_ptr + (size_t)col * (size_t)lay.height + row_off;
                ext_t gp = ext_t::load(gkr_powers, gkr.main_width + col);
                lane_z += gp * K::load(trace_data, idx0);
                lane_o += gp * K::load(trace_data, idx0 + 1);
            }
            ext_t row_z = cg::reduce(warp, lane_z, cg::plus<ext_t>());
            ext_t row_o = cg::reduce(warp, lane_o, cg::plus<ext_t>());
            if (lane == 0) {
                ext_t eq = ext_t::load(partial_lagrange, row_idx);
                thread_z += row_z * eq;
                thread_o += row_o * eq;
            }
        }
    }

    __shared__ ext_t s_warp[2][8];  // supports blockDim.x <= 256
    auto tile_warp = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    ext_t wz = cg::reduce(tile_warp, thread_z, cg::plus<ext_t>());
    ext_t wo = cg::reduce(tile_warp, thread_o, cg::plus<ext_t>());
    if (lane == 0) {
        s_warp[0][warp_id] = wz;
        s_warp[1][warp_id] = wo;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ext_t sum_z = ext_t::zero();
        ext_t sum_o = ext_t::zero();
        for (int w = 0; w < nwarps; w++) {
            sum_z += s_warp[0][w];
            sum_o += s_warp[1][w];
        }
        ext_t diff = sum_o - sum_z;
        ext_t d2 = diff + diff;
        ext_t s1 = sum_z + d2;
        ext_t s2 = s1 + d2;
        const uint32_t out_base = blockIdx.x * 3u;
        ext_t::store(partials, out_base + 0u, sum_z * lambda);
        ext_t::store(partials, out_base + 1u, s1 * lambda);
        ext_t::store(partials, out_base + 2u, s2 * lambda);
    }
}

// ============================================================================
// Corner sweep — GKR opening batch for the fused first-two-rounds.
// ============================================================================

template <typename K>
__device__ __forceinline__ void corner_accumulate(
    const K* trace_data, size_t base, uint32_t col, uint32_t height,
    uint32_t quad_idx, bool full_quad, ext_t power, ext_t acc[BIVARIATE_NUM_CORNERS])
{
    const size_t col_off = (size_t)col * (size_t)height;
    const size_t quad_base = base + col_off + ((size_t)quad_idx << 2);
    if constexpr (std::is_same_v<K, felt_t>) {
        // height and base are always even, so quad_base is always 8-byte aligned.
        uint2 lo = *reinterpret_cast<const uint2*>(trace_data + quad_base);
        acc[0] += power * felt_t(lo.x);
        acc[1] += power * felt_t(lo.y);
        if (full_quad) {
            uint2 hi = *reinterpret_cast<const uint2*>(trace_data + quad_base + 2);
            acc[2] += power * felt_t(hi.x);
            acc[3] += power * felt_t(hi.y);
        }
    } else {
        acc[0] += power * K::load(trace_data, quad_base);
        acc[1] += power * K::load(trace_data, quad_base + 1);
        if (full_quad) {
            acc[2] += power * K::load(trace_data, quad_base + 2);
            acc[3] += power * K::load(trace_data, quad_base + 3);
        }
    }
}

template <typename K>
__global__ void zerocheck_gkr_corner_sweep(
    const BlockDispatch* __restrict__ dispatch,
    const ChipLayout* __restrict__ chip_layouts,
    const ChipGkrInfo* __restrict__ chip_gkr,
    const K* __restrict__ trace_data,
    const ext_t* __restrict__ gkr_powers,
    const ext_t* __restrict__ partial_lagrange,
    const ext_t* __restrict__ powers_of_lambda,
    uint32_t rest_point_dim,
    ext_t* __restrict__ partials
) {
    BlockDispatch disp = dispatch[blockIdx.x];
    uint32_t chip_idx = disp.chunk_id;
    ChipLayout lay = chip_layouts[chip_idx];
    ChipGkrInfo gkr = chip_gkr[chip_idx];

    const uint32_t quad_limit = 1u << rest_point_dim;
    const uint32_t raw_end = disp.row_offset + disp.n_rows;
    const uint32_t quad_end = raw_end < quad_limit ? raw_end : quad_limit;
    const ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);

    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = GKR_SWEEP_BLOCK_SIZE / WARP_SIZE;
    auto block = cg::this_thread_block();

    const uint32_t total_width = gkr.main_width + gkr.prep_width;
    const uint32_t eff_quads = quad_end > disp.row_offset ? (quad_end - disp.row_offset) : 0u;
    ext_t thread_acc[BIVARIATE_NUM_CORNERS] = {
        ext_t::zero(), ext_t::zero(), ext_t::zero(), ext_t::zero()};
    // Column-major trace: thread-per-quad gives 100% coalesced DRAM loads and uniform
    // `gkr_powers[i]` broadcast across the warp. Use warp-per-quad only on tiny tail grids.
    if (total_width <= (uint32_t)WARP_SIZE || eff_quads >= (uint32_t)WARP_SIZE) {
        for (uint32_t quad_idx = disp.row_offset + threadIdx.x;
             quad_idx < quad_end;
             quad_idx += blockDim.x)
        {
            const bool full_quad = ((quad_idx << 2) | 3u) < lay.height;
            ext_t acc[BIVARIATE_NUM_CORNERS] = {
                ext_t::zero(), ext_t::zero(), ext_t::zero(), ext_t::zero()};
            for (uint32_t i = 0; i < gkr.main_width; i++) {
                ext_t power = ext_t::load(gkr_powers, i);
                corner_accumulate(
                    trace_data, lay.main_ptr, i, lay.height, quad_idx, full_quad, power, acc);
            }
            for (uint32_t i = 0; i < gkr.prep_width; i++) {
                ext_t power = ext_t::load(gkr_powers, gkr.main_width + i);
                corner_accumulate(
                    trace_data, lay.preprocessed_ptr, i, lay.height, quad_idx, full_quad, power,
                    acc);
            }
            const ext_t eq = ext_t::load(partial_lagrange, quad_idx);
#pragma unroll
            for (int c = 0; c < BIVARIATE_NUM_CORNERS; c++) {
                thread_acc[c] += acc[c] * eq;
            }
        }
    } else {
        const int warp_id = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        auto warp = cg::tiled_partition<WARP_SIZE>(block);
        for (uint32_t quad_idx = disp.row_offset + warp_id; quad_idx < quad_end;
             quad_idx += WARPS_PER_BLOCK)
        {
            const bool full_quad = ((quad_idx << 2) | 3u) < lay.height;
            ext_t lane_sum[BIVARIATE_NUM_CORNERS] = {
                ext_t::zero(), ext_t::zero(), ext_t::zero(), ext_t::zero()};
            for (uint32_t col = (uint32_t)lane; col < gkr.main_width; col += WARP_SIZE) {
                ext_t power = ext_t::load(gkr_powers, col);
                corner_accumulate(
                    trace_data, lay.main_ptr, col, lay.height, quad_idx, full_quad, power,
                    lane_sum);
            }
            for (uint32_t col = (uint32_t)lane; col < gkr.prep_width; col += WARP_SIZE) {
                ext_t power = ext_t::load(gkr_powers, gkr.main_width + col);
                corner_accumulate(
                    trace_data, lay.preprocessed_ptr, col, lay.height, quad_idx, full_quad, power,
                    lane_sum);
            }
            const ext_t eq = ext_t::load(partial_lagrange, quad_idx);
#pragma unroll
            for (int c = 0; c < BIVARIATE_NUM_CORNERS; c++) {
                ext_t row_total = cg::reduce(warp, lane_sum[c], cg::plus<ext_t>());
                if (lane == 0) {
                    thread_acc[c] += row_total * eq;
                }
            }
        }
    }

    __shared__ ext_t s_warp[BIVARIATE_NUM_CORNERS][8];  // supports blockDim.x <= 256
    auto tile_warp = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

#pragma unroll
    for (int c = 0; c < BIVARIATE_NUM_CORNERS; c++) {
        ext_t w = cg::reduce(tile_warp, thread_acc[c], cg::plus<ext_t>());
        if (lane == 0) {
            s_warp[c][warp_id] = w;
        }
    }
    __syncthreads();

    if (threadIdx.x < (uint32_t)BIVARIATE_NUM_CORNERS) {
        ext_t sum = ext_t::zero();
        for (int w = 0; w < nwarps; w++) {
            sum += s_warp[threadIdx.x][w];
        }
        ext_t::store(
            partials, blockIdx.x * BIVARIATE_NUM_CORNERS + threadIdx.x, sum * lambda);
    }
}

}  // namespace

extern "C" void* zerocheck_gkr_sweep_kb_kernel() {
    return (void*)zerocheck_gkr_sweep<felt_t>;
}
extern "C" void* zerocheck_gkr_sweep_ext_kernel() {
    return (void*)zerocheck_gkr_sweep<ext_t>;
}
extern "C" void* zerocheck_gkr_corner_sweep_kb_kernel() {
    return (void*)zerocheck_gkr_corner_sweep<felt_t>;
}
