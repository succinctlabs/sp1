// Per-chip GKR column sweep — see gkr_sweep.cuh for the algorithm overview.
//
// Templated on K ∈ {felt_t, ext_t} so round 0 uses the base-field trace and
// rounds 1+ use the ext-field folded trace, matching the constraint kernel.

#include "zerocheck/gkr_sweep.cuh"
#include "zerocheck/bivariate.cuh"
#include "zerocheck/sequential.cuh"
#include "config.cuh"
#include "sum_and_reduce/reduce.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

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
    // Per-block uniform setup. `chunk_id` overloads as chip_idx.
    BlockDispatch disp = dispatch[blockIdx.x];
    uint32_t chip_idx = disp.chunk_id;
    ChipLayout lay = chip_layouts[chip_idx];
    ChipGkrInfo gkr = chip_gkr[chip_idx];

    const uint32_t row_limit = 1u << rest_point_dim;
    const uint32_t row_end = disp.row_offset + disp.n_rows;
    const uint32_t eff_row_end = row_end < row_limit ? row_end : row_limit;
    const uint32_t eff_rows = eff_row_end > disp.row_offset ? (eff_row_end - disp.row_offset) : 0u;
    const ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);
    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = GKR_SWEEP_BLOCK_SIZE / WARP_SIZE;
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<WARP_SIZE>(block);
    const uint32_t total_width = gkr.main_width + gkr.prep_width;
    ext_t acc0 = ext_t::zero(), acc1 = ext_t::zero();
    // Trace data is column-major (`col * height + row`), so thread-per-row achieves
    // 100% coalesced DRAM reads and uniform broadcast of `gkr_powers[col]` across
    // every warp. Only fall back to warp-per-row on tiny tail rounds (< 32 rows)
    // of wide chips where a single warp wouldn't saturate the block.
    if (eff_rows >= (uint32_t)WARP_SIZE || total_width <= (uint32_t)WARP_SIZE) {
        for (uint32_t row = disp.row_offset + threadIdx.x;
             row < eff_row_end; row += blockDim.x) {
            ext_t sum0 = ext_t::zero(), sum1 = ext_t::zero();
            const size_t row_off = (size_t)row << 1;
            const size_t h = (size_t)lay.height;
            size_t off = lay.main_ptr + row_off;
            for (uint32_t col = 0; col < gkr.main_width; col++, off += h) {
                ext_t power = ext_t::load(gkr_powers, col);
                sum0 += power * K::load(trace_data, off);
                sum1 += power * K::load(trace_data, off + 1);
            }
            off = lay.preprocessed_ptr + row_off;
            for (uint32_t col = 0; col < gkr.prep_width; col++, off += h) {
                ext_t power = ext_t::load(gkr_powers, gkr.main_width + col);
                sum0 += power * K::load(trace_data, off);
                sum1 += power * K::load(trace_data, off + 1);
            }
            ext_t eq = ext_t::load(partial_lagrange, row);
            acc0 += sum0 * eq;
            acc1 += sum1 * eq;
        }
    } else {
        const int lane = threadIdx.x % WARP_SIZE;
        const int warp_id = threadIdx.x / WARP_SIZE;
        for (uint32_t row = disp.row_offset + warp_id;
             row < eff_row_end; row += WARPS_PER_BLOCK) {
            ext_t sum0 = ext_t::zero(), sum1 = ext_t::zero();
            for (uint32_t col = lane; col < gkr.main_width; col += WARP_SIZE) {
                size_t off = lay.main_ptr + (size_t)col * lay.height + ((size_t)row << 1);
                ext_t power = ext_t::load(gkr_powers, col);
                sum0 += power * K::load(trace_data, off);
                sum1 += power * K::load(trace_data, off + 1);
            }
            for (uint32_t col = lane; col < gkr.prep_width; col += WARP_SIZE) {
                size_t off = lay.preprocessed_ptr + (size_t)col * lay.height + ((size_t)row << 1);
                ext_t power = ext_t::load(gkr_powers, gkr.main_width + col);
                sum0 += power * K::load(trace_data, off);
                sum1 += power * K::load(trace_data, off + 1);
            }
            sum0 = cg::reduce(warp, sum0, cg::plus<ext_t>());
            sum1 = cg::reduce(warp, sum1, cg::plus<ext_t>());
            if (lane == 0) {
                ext_t eq = ext_t::load(partial_lagrange, row);
                acc0 += sum0 * eq;
                acc1 += sum1 * eq;
            }
        }
    }
    extern __shared__ unsigned char smem[];
    ext_t* shared = reinterpret_cast<ext_t*>(smem);
    ext_t sum0 = partialBlockReduce(block, warp, acc0, shared);
    block.sync();
    ext_t sum1 = partialBlockReduce(block, warp, acc1, shared);
    if (threadIdx.x == 0) {
        sum0 = sum0 * lambda;
        sum1 = sum1 * lambda;
        // The column sweep is linear in the evaluation point. Reconstruct
        // A(2) = 2·sum1 - sum0 and A(-1) = 2·sum0 - sum1 from its endpoints.
        ext_t::store(partials, blockIdx.x * 3, sum0);
        ext_t::store(partials, blockIdx.x * 3 + 1, (sum1 + sum1) - sum0);
        ext_t::store(partials, blockIdx.x * 3 + 2, (sum0 + sum0) - sum1);
    }
}

// ============================================================================
// Corner sweep — the GKR opening batch for the fused first-two-rounds.
//
// The bivariate round polynomial's four boolean grid corners `(X, Y) ∈
// {0, 1}^2` need only the GKR opening batch (constraints vanish there); the
// corner value of row-quadruple `q` at corner `c = 2X + Y` is simply the raw
// trace row `4q + c` — no interpolation. Each block computes ALL four corner
// sums in one pass: per (quad, column), the four consecutive elements are
// loaded once (one cache line) and accumulated into their per-corner sums.
// Guarded against the column height: the last quadruple of a chip may have
// only two physical rows, and the missing rows are zero (which contribute
// zero to the sweep anyway, but an unguarded load would read the next
// column's data).
//
// One block per (chip, quad-tile); grid is (n_blocks, 1, 1); output stride 4.
// Runs for EVERY chip with non-zero width in the fused round — the inline
// carrier-chunk sweep is disabled there.
// ============================================================================

// Accumulate `gkr_power · element` into the four per-corner sums for one
// (quad, column) pair. The guard only fires on the chip's last quadruple.
template <typename K>
__device__ __forceinline__ void corner_accumulate(
    const K* trace_data, size_t base, uint32_t col, uint32_t height,
    uint32_t quad_idx, ext_t power, ext_t acc[BIVARIATE_NUM_CORNERS])
{
    const size_t col_off = (size_t)col * (size_t)height;
    const size_t quad_base = base + col_off + ((size_t)quad_idx << 2);
    const uint32_t elem0 = quad_idx << 2;
    if constexpr (sizeof(K) == sizeof(uint32_t)) {
        if ((elem0 | 3u) < height) {
            uint4 q = __ldg(reinterpret_cast<const uint4*>(trace_data + quad_base));
            acc[0] += power * felt_t(q.x);
            acc[1] += power * felt_t(q.y);
            acc[2] += power * felt_t(q.z);
            acc[3] += power * felt_t(q.w);
            return;
        }
    }
#pragma unroll
    for (int c = 0; c < BIVARIATE_NUM_CORNERS; c++) {
        if ((elem0 | (uint32_t)c) < height) {
            acc[c] += power * K::load(trace_data, quad_base + c);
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
    const uint32_t quad_end = disp.row_offset + disp.n_rows;
    const uint32_t eff_quad_end = quad_end < quad_limit ? quad_end : quad_limit;
    const uint32_t eff_quads =
        eff_quad_end > disp.row_offset ? (eff_quad_end - disp.row_offset) : 0u;
    const ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);

    constexpr int WARP_SIZE = 32;
    constexpr int WARPS_PER_BLOCK = GKR_SWEEP_BLOCK_SIZE / WARP_SIZE;
    auto block = cg::this_thread_block();

    const uint32_t total_width = gkr.main_width + gkr.prep_width;
    ext_t thread_acc[BIVARIATE_NUM_CORNERS] = {
        ext_t::zero(), ext_t::zero(), ext_t::zero(), ext_t::zero()};
    // Thread-per-quad gives 100% coalesced 128-bit reads along each column and
    // uniform warp-broadcast of `gkr_powers[col]`.
    if (eff_quads >= (uint32_t)WARP_SIZE || total_width <= (uint32_t)WARP_SIZE) {
        for (uint32_t quad_idx = disp.row_offset + threadIdx.x;
             quad_idx < eff_quad_end;
             quad_idx += blockDim.x)
        {
            ext_t acc[BIVARIATE_NUM_CORNERS] = {
                ext_t::zero(), ext_t::zero(), ext_t::zero(), ext_t::zero()};
            for (uint32_t i = 0; i < gkr.main_width; i++) {
                ext_t power = ext_t::load(gkr_powers, i);
                corner_accumulate(trace_data, lay.main_ptr, i, lay.height, quad_idx, power, acc);
            }
            for (uint32_t i = 0; i < gkr.prep_width; i++) {
                ext_t power = ext_t::load(gkr_powers, gkr.main_width + i);
                corner_accumulate(
                    trace_data, lay.preprocessed_ptr, i, lay.height, quad_idx, power, acc);
            }
            const ext_t w = ext_t::load(partial_lagrange, quad_idx) * lambda;
#pragma unroll
            for (int c = 0; c < BIVARIATE_NUM_CORNERS; c++) {
                thread_acc[c] += acc[c] * w;
            }
        }
    } else {
        // ---- Tiny-quad fallback: warp-per-quad, lane-strided columns ----
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane = threadIdx.x % WARP_SIZE;
        auto warp = cg::tiled_partition<WARP_SIZE>(block);
        for (uint32_t quad_idx = disp.row_offset + warp_id; quad_idx < eff_quad_end;
             quad_idx += WARPS_PER_BLOCK)
        {
            ext_t lane_sum[BIVARIATE_NUM_CORNERS] = {
                ext_t::zero(), ext_t::zero(), ext_t::zero(), ext_t::zero()};
            for (uint32_t col = (uint32_t)lane; col < gkr.main_width; col += WARP_SIZE) {
                ext_t power = ext_t::load(gkr_powers, col);
                corner_accumulate(
                    trace_data, lay.main_ptr, col, lay.height, quad_idx, power, lane_sum);
            }
            for (uint32_t col = (uint32_t)lane; col < gkr.prep_width; col += WARP_SIZE) {
                ext_t power = ext_t::load(gkr_powers, gkr.main_width + col);
                corner_accumulate(
                    trace_data, lay.preprocessed_ptr, col, lay.height, quad_idx, power, lane_sum);
            }
            const ext_t w = ext_t::load(partial_lagrange, quad_idx) * lambda;
#pragma unroll
            for (int c = 0; c < BIVARIATE_NUM_CORNERS; c++) {
                ext_t row_total = cg::reduce(warp, lane_sum[c], cg::plus<ext_t>());
                if (lane == 0) {
                    thread_acc[c] += row_total * w;
                }
            }
        }
    }

    extern __shared__ unsigned char smem[];
    ext_t* shared = reinterpret_cast<ext_t*>(smem);
    auto tile_warp = cg::tiled_partition<32>(block);
    for (int c = 0; c < BIVARIATE_NUM_CORNERS; c++) {
        ext_t block_sum = partialBlockReduce(block, tile_warp, thread_acc[c], shared);
        if (threadIdx.x == 0) {
            ext_t::store(partials, blockIdx.x * BIVARIATE_NUM_CORNERS + (uint32_t)c, block_sum);
        }
        block.sync();
    }
}

// ============================================================================
// Linear 1D GKR Pre-Collapse Kernels
//
// Because `gkr_powers[col]` and `powers_of_lambda[chip]` are constant across
// all zerocheck rounds and every chip zero-pads beyond its height with the
// exact same row-folding recurrence `r -> floor(r / 2)`, the per-row GKR
// contribution summed across all chips:
//   G_0[r] = Σ_c λ_c · (Σ_i gkr_powers[i] · main_c[i][r] + Σ_j gkr_powers[w_c + j] · prep_c[j][r])
// is strictly linear under variable folding:
//   G_{k+1}[r] = (1 - α) · G_k[2r] + α · G_k[2r + 1].
//
// Computing G_0 ONCE in round 0 (using 4-way batched 64-bit lazy accumulation)
// completely eliminates per-round `zerocheck_gkr_sweep` and inline GKR loops
// in `zc_uni_ext_g0` across all subsequent rounds.
// ============================================================================

__device__ __forceinline__ uint64_t gkr_kb_fold64(uint64_t x) {
    return (uint64_t)(uint32_t)x + (uint64_t)(uint32_t)(x >> 32) * (uint64_t)ext_t::MUL2_32;
}

__device__ __forceinline__ void gkr_accum_row_cols_kb(
    const felt_t* __restrict__ trace_data,
    size_t base_ptr,
    uint32_t width,
    size_t h64,
    uint32_t row,
    const ext_t* __restrict__ gkr_powers,
    uint32_t power_offset,
    uint64_t& a0,
    uint64_t& a1,
    uint64_t& a2,
    uint64_t& a3
) {
    const uint32_t* col_ptr =
        reinterpret_cast<const uint32_t*>(trace_data + base_ptr + (size_t)row);
    const uint4* p_ptr = reinterpret_cast<const uint4*>(gkr_powers + power_offset);
    uint32_t col = 0u;
    for (; col + 4u <= width; col += 4u) {
        const uint32_t q0 = __ldg(col_ptr);
        const uint32_t q1 = __ldg(col_ptr + h64);
        const uint32_t q2 = __ldg(col_ptr + 2ULL * h64);
        const uint32_t q3 = __ldg(col_ptr + 3ULL * h64);
        col_ptr += 4ULL * h64;
        const uint4 p0 = __ldg(p_ptr + col + 0u);
        const uint4 p1 = __ldg(p_ptr + col + 1u);
        const uint4 p2 = __ldg(p_ptr + col + 2u);
        const uint4 p3 = __ldg(p_ptr + col + 3u);
        a0 += (uint64_t)p0.x * q0 + (uint64_t)p1.x * q1 + (uint64_t)p2.x * q2 + (uint64_t)p3.x * q3;
        a1 += (uint64_t)p0.y * q0 + (uint64_t)p1.y * q1 + (uint64_t)p2.y * q2 + (uint64_t)p3.y * q3;
        a2 += (uint64_t)p0.z * q0 + (uint64_t)p1.z * q1 + (uint64_t)p2.z * q2 + (uint64_t)p3.z * q3;
        a3 += (uint64_t)p0.w * q0 + (uint64_t)p1.w * q1 + (uint64_t)p2.w * q2 + (uint64_t)p3.w * q3;
        a0 = gkr_kb_fold64(a0);
        a1 = gkr_kb_fold64(a1);
        a2 = gkr_kb_fold64(a2);
        a3 = gkr_kb_fold64(a3);
    }
    if (col < width) {
        for (; col < width; col++, col_ptr += h64) {
            const uint32_t q = __ldg(col_ptr);
            const uint4 p = __ldg(p_ptr + col);
            a0 += (uint64_t)p.x * q;
            a1 += (uint64_t)p.y * q;
            a2 += (uint64_t)p.z * q;
            a3 += (uint64_t)p.w * q;
        }
        a0 = gkr_kb_fold64(a0);
        a1 = gkr_kb_fold64(a1);
        a2 = gkr_kb_fold64(a2);
        a3 = gkr_kb_fold64(a3);
    }
}

__global__ __launch_bounds__(256, 4) void zerocheck_gkr_build_and_corners_kb(
    const uint32_t* __restrict__ chip_ids_sorted,
    const uint32_t* __restrict__ chip_eff_h,
    uint32_t n_active_chips,
    uint32_t n_elems,
    const ChipLayout* __restrict__ chip_layouts,
    const ChipGkrInfo* __restrict__ chip_gkr,
    const felt_t* __restrict__ trace_data,
    const ext_t* __restrict__ gkr_powers,
    const ext_t* __restrict__ partial_lagrange,
    const ext_t* __restrict__ powers_of_lambda,
    ext_t* __restrict__ gkr_out,
    unsigned long long* __restrict__ corner_accum_u64
) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    ext_t g = ext_t::zero();

    if (row < n_elems) {
        for (uint32_t ci = 0; ci < n_active_chips; ci++) {
            if (row >= __ldg(chip_eff_h + ci)) {
                break;
            }
            const uint32_t chip_idx = __ldg(chip_ids_sorted + ci);
            const ChipLayout lay = chip_layouts[chip_idx];
            const ChipGkrInfo gkr = chip_gkr[chip_idx];
            const size_t h64 = (size_t)lay.height;

            uint64_t a0 = 0ULL, a1 = 0ULL, a2 = 0ULL, a3 = 0ULL;
            if (gkr.main_width > 0u) {
                gkr_accum_row_cols_kb(
                    trace_data, lay.main_ptr, gkr.main_width, h64, row, gkr_powers, 0u, a0, a1, a2,
                    a3);
            }
            if (gkr.prep_width > 0u) {
                gkr_accum_row_cols_kb(
                    trace_data, lay.preprocessed_ptr, gkr.prep_width, h64, row, gkr_powers,
                    gkr.main_width, a0, a1, a2, a3);
            }

            ext_t c;
            c.value[0] = felt_t(felt_t::monty_reduce(a0));
            c.value[1] = felt_t(felt_t::monty_reduce(a1));
            c.value[2] = felt_t(felt_t::monty_reduce(a2));
            c.value[3] = felt_t(felt_t::monty_reduce(a3));
            const ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);
            g += c * lambda;
        }
        ext_t::store(gkr_out, row, g);
    }

    if (partial_lagrange != nullptr && corner_accum_u64 != nullptr) {
        ext_t t = ext_t::zero();
        if (row < n_elems) {
            const ext_t eq = ext_t::load(partial_lagrange, row >> 2);
            t = g * eq;
        }
        // Warp-parallel 4-corner reduction: lanes `c, c+4, ..., c+28` all belong to corner `c`.
#pragma unroll
        for (int offset = 16; offset >= 4; offset >>= 1) {
#pragma unroll
            for (int k = 0; k < 4; k++) {
                uint32_t other = __shfl_down_sync(0xffffffffu, t.value[k].val, offset);
                t.value[k] = t.value[k] + felt_t(other);
            }
        }
        __shared__ ext_t sh_corners[8][4];
        const uint32_t warp_id = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        if (lane < 4u) {
            sh_corners[warp_id][lane] = t;
        }
        __syncthreads();
        if (threadIdx.x < 4u) {
            const uint32_t c = threadIdx.x;
            ext_t sum = sh_corners[0][c];
#pragma unroll
            for (uint32_t w = 1u; w < 8u; w++) {
                sum += sh_corners[w][c];
            }
            unsigned long long* dst =
                corner_accum_u64 + ((size_t)(blockIdx.x & 31u) * 16u + (size_t)c * 4u);
#pragma unroll
            for (int k = 0; k < 4; k++) {
                atomicAdd(dst + k, (unsigned long long)sum.value[k].val);
            }
        }
    }
}

__global__ void zerocheck_gkr_1d_fold_two(
    const ext_t* __restrict__ gkr_in,
    ext_t* __restrict__ gkr_out,
    uint32_t n_quads,
    ext_t alpha_1,
    ext_t alpha_2
) {
    const ext_t one_m_a1 = ext_t::one() - alpha_1;
    const ext_t one_m_a2 = ext_t::one() - alpha_2;
    const ext_t w00 = one_m_a1 * one_m_a2;
    const ext_t w01 = alpha_1 * one_m_a2;
    const ext_t w10 = one_m_a1 * alpha_2;
    const ext_t w11 = alpha_1 * alpha_2;

    for (uint32_t q = blockIdx.x * blockDim.x + threadIdx.x; q < n_quads;
         q += blockDim.x * gridDim.x) {
        const size_t base = (size_t)q << 2;
        ext_t v0 = ext_t::load(gkr_in, base + 0);
        ext_t v1 = ext_t::load(gkr_in, base + 1);
        ext_t v2 = ext_t::load(gkr_in, base + 2);
        ext_t v3 = ext_t::load(gkr_in, base + 3);
        ext_t::store(gkr_out, q, w00 * v0 + w01 * v1 + w10 * v2 + w11 * v3);
    }
}

__global__ void zerocheck_gkr_1d_eval(
    const ext_t* __restrict__ gkr_in,
    uint32_t n_elems,
    const ext_t* __restrict__ partial_lagrange,
    uint32_t rest_point_dim,
    unsigned long long* __restrict__ accum_u64
) {
    const uint32_t row_limit = 1u << rest_point_dim;
    uint32_t n_pairs = (n_elems + 1u) >> 1;
    if (n_pairs > row_limit) {
        n_pairs = row_limit;
    }

    ext_t acc0 = ext_t::zero();
    ext_t acc1 = ext_t::zero();
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_pairs;
         i += blockDim.x * gridDim.x) {
        const ext_t eq = ext_t::load(partial_lagrange, i);
        const size_t idx0 = (size_t)i << 1;
        const ext_t v0 = ext_t::load(gkr_in, idx0);
        const ext_t v1 = (idx0 + 1u < (size_t)n_elems) ? ext_t::load(gkr_in, idx0 + 1u) : ext_t::zero();
        acc0 += v0 * eq;
        acc1 += v1 * eq;
    }

    __shared__ ext_t sh_red[8];
    auto block = cg::this_thread_block();
    auto tile_warp = cg::tiled_partition<32>(block);
    ext_t sum0 = partialBlockReduce(block, tile_warp, acc0, sh_red);
    block.sync();
    ext_t sum1 = partialBlockReduce(block, tile_warp, acc1, sh_red);
    if (threadIdx.x == 0) {
        const ext_t e0 = sum0;
        const ext_t e1 = (sum1 + sum1) - sum0;
        const ext_t e2 = (sum0 + sum0) - sum1;
        unsigned long long* base = accum_u64 + ((size_t)(blockIdx.x & 31u) * 12u);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            atomicAdd(base + 0u + k, (unsigned long long)e0.value[k].val);
            atomicAdd(base + 4u + k, (unsigned long long)e1.value[k].val);
            atomicAdd(base + 8u + k, (unsigned long long)e2.value[k].val);
        }
    }
}

__global__ void zerocheck_gkr_1d_fold_one(
    const ext_t* __restrict__ gkr_in,
    ext_t* __restrict__ gkr_out,
    uint32_t n_elems,
    ext_t alpha
) {
    const uint32_t n_out = (n_elems + 1u) >> 1;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_out;
         i += blockDim.x * gridDim.x) {
        const size_t idx0 = (size_t)i << 1;
        const ext_t v0 = ext_t::load(gkr_in, idx0);
        const ext_t v1 = (idx0 + 1u < (size_t)n_elems) ? ext_t::load(gkr_in, idx0 + 1u) : ext_t::zero();
        ext_t::store(gkr_out, i, alpha * (v1 - v0) + v0);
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
extern "C" void* zerocheck_gkr_build_and_corners_kb_kernel() {
    return (void*)zerocheck_gkr_build_and_corners_kb;
}
extern "C" void* zerocheck_gkr_1d_fold_two_kernel() {
    return (void*)zerocheck_gkr_1d_fold_two;
}
extern "C" void* zerocheck_gkr_1d_eval_kernel() {
    return (void*)zerocheck_gkr_1d_eval;
}
extern "C" void* zerocheck_gkr_1d_fold_one_kernel() {
    return (void*)zerocheck_gkr_1d_fold_one;
}
