// Device-side aggregation of per-block partials + partial-Lagrange folding.
// See `aggregate.cuh` for the contract.

#include "zerocheck/aggregate.cuh"
#include "config.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace cg = cooperative_groups;

namespace {

__global__ void zerocheck_aggregate_partials(
    const ext_t* __restrict__ partials,
    uint32_t total_slots,
    ext_t* __restrict__ totals  // 3 ext_t outputs
) {
    const uint32_t n_triples = total_slots / 3u;
    ext_t acc0 = ext_t::zero();
    ext_t acc1 = ext_t::zero();
    ext_t acc2 = ext_t::zero();
    for (uint32_t b = threadIdx.x; b < n_triples; b += blockDim.x) {
        acc0 += ext_t::load(partials, b * 3u + 0u);
        acc1 += ext_t::load(partials, b * 3u + 1u);
        acc2 += ext_t::load(partials, b * 3u + 2u);
    }

    __shared__ ext_t s_warp[3][8];  // supports blockDim.x <= 256
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    ext_t w0 = cg::reduce(tile, acc0, cg::plus<ext_t>());
    ext_t w1 = cg::reduce(tile, acc1, cg::plus<ext_t>());
    ext_t w2 = cg::reduce(tile, acc2, cg::plus<ext_t>());
    if (lane == 0) {
        s_warp[0][warp_id] = w0;
        s_warp[1][warp_id] = w1;
        s_warp[2][warp_id] = w2;
    }
    __syncthreads();

    if (threadIdx.x < 3) {
        ext_t sum = ext_t::zero();
        for (int w = 0; w < nwarps; w++) {
            sum += s_warp[threadIdx.x][w];
        }
        ext_t::store(totals, threadIdx.x, sum);
    }
}

// Strided variant for the fused first-two-rounds buffers: every producer
// writes `stride` consecutive slots per group ([group][e] layout), and block
// `e` of this kernel sums slot `e` of every group into `totals[e]`. Launched
// with gridDim.x == stride.
__global__ void zerocheck_aggregate_partials_strided(
    const ext_t* __restrict__ partials,
    uint32_t total_slots,
    uint32_t stride,
    ext_t* __restrict__ totals  // `stride` ext_t outputs
) {
    const uint32_t e = blockIdx.x;
    const uint32_t n_groups = total_slots / stride;
    ext_t acc = ext_t::zero();
    for (uint32_t b = threadIdx.x; b < n_groups; b += blockDim.x) {
        acc += ext_t::load(partials, b * stride + e);
    }

    __shared__ ext_t s_warp[8];  // supports blockDim.x <= 256
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    ext_t w = cg::reduce(tile, acc, cg::plus<ext_t>());
    if (lane == 0) {
        s_warp[warp_id] = w;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ext_t total = ext_t::zero();
        for (int i = 0; i < nwarps; i++) {
            total += s_warp[i];
        }
        ext_t::store(totals, e, total);
    }
}

// Pairwise sum halving a partial-Lagrange evaluation table on device:
//   dst[i] = src[2*i] + src[2*i + 1]
// Dropping the last coordinate of `zeta` sums out the LSB factor (1 - z) + z = 1.
__global__ void zerocheck_fold_partial_lagrange(
    const ext_t* __restrict__ src,
    ext_t* __restrict__ dst,
    uint32_t out_len
) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < out_len;
         i += blockDim.x * gridDim.x) {
        ext_t a = ext_t::load(src, i << 1);
        ext_t b = ext_t::load(src, (i << 1) | 1u);
        ext_t::store(dst, i, a + b);
    }
}

}  // namespace

extern "C" void* zerocheck_aggregate_partials_kernel() {
    return (void*)zerocheck_aggregate_partials;
}

extern "C" void* zerocheck_aggregate_partials_strided_kernel() {
    return (void*)zerocheck_aggregate_partials_strided;
}

extern "C" void* zerocheck_fold_partial_lagrange_kernel() {
    return (void*)zerocheck_fold_partial_lagrange;
}
