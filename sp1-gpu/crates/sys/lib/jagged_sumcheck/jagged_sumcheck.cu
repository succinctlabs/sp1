#include "jagged_sumcheck/jagged_sumcheck.cuh"
#include "poseidon2/duplex_challenger_warp16.cuh"
#include "sum_and_reduce/reduce.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"


#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace {
__device__ __forceinline__ ext_t shflDownExtJs(ext_t v, int offset) {
    ext_t other;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        other.value[k].val = __shfl_down_sync(0xffffffffu, v.value[k].val, offset);
    }
    return other;
}

__device__ __forceinline__ ext_t shflXorExtJs(ext_t v, int mask) {
    ext_t other;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        other.value[k].val = __shfl_xor_sync(0xffffffffu, v.value[k].val, mask);
    }
    return other;
}

__device__ __forceinline__ ext_t shflIdxExtJs(ext_t v, int srcLane) {
    ext_t other;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        other.value[k].val = __shfl_sync(0xffffffffu, v.value[k].val, srcLane);
    }
    return other;
}

__device__ __forceinline__ ext_t warpReduceSumJs(ext_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += shflDownExtJs(v, offset);
    }
    return v;
}
__device__ __forceinline__ uint32_t js_monty_reduce_4p2(uint64_t x) {
    uint32_t lo = static_cast<uint32_t>(x);
    uint32_t hi = static_cast<uint32_t>(x >> 32);
    hi = min(hi, hi - kb31_t::MOD);
    const uint32_t red = lo * 0x7effffffu;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(lo), "+r"(hi)
        : "r"(red), "r"(kb31_t::MOD));
    return min(hi, hi - kb31_t::MOD);
}

__device__ __forceinline__ ext_t dot4_ext_felt(
    const ext_t& w0,
    const ext_t& w1,
    const ext_t& w2,
    const ext_t& w3,
    uint4 f4) {
    ext_t r;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const uint64_t s = static_cast<uint64_t>(w0.value[c].val) * f4.x +
                           static_cast<uint64_t>(w1.value[c].val) * f4.y +
                           static_cast<uint64_t>(w2.value[c].val) * f4.z +
                           static_cast<uint64_t>(w3.value[c].val) * f4.w;
        r.value[c].val = js_monty_reduce_4p2(s);
    }
    return r;
}

__device__ __forceinline__ void acc64_add_felt_ext(uint64_t acc[4], uint32_t f, const ext_t& e) {
#pragma unroll
    for (int c = 0; c < 4; c++) {
        acc[c] += static_cast<uint64_t>(f) * e.value[c].val;
    }
}

__device__ __forceinline__ ext_t acc64_reduce(const uint64_t acc[4]) {
    ext_t r;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        r.value[c].val = js_monty_reduce_4p2(acc[c]);
    }
    return r;
}

__device__ __forceinline__ ext_t load_eq_hi_factored(const ext_t* __restrict__ eqHi, size_t idx) {
    return ext_t::load(eqHi, idx & 63u) * ext_t::load(eqHi, 64u + (idx >> 6));
}

__device__ __forceinline__ void accumulateTwoRoundLookahead(
    ext_t p,
    ext_t q,
    uint32_t lane,
    ext_t& accA,
    ext_t& accB) {
    const uint32_t k = lane & 3u;
    const ext_t p_x1 = p + shflXorExtJs(p, 1);
    const ext_t q_x1 = q + shflXorExtJs(q, 1);
    const ext_t p_x2 = p + shflXorExtJs(p, 2);
    const ext_t q_x2 = q + shflXorExtJs(q, 2);
    const ext_t p_all = p_x1 + shflXorExtJs(p_x1, 2);
    const ext_t q_all = q_x1 + shflXorExtJs(q_x1, 2);

    const bool odd = (k & 1u) != 0u;
    accA += (odd ? p_x1 : p) * (odd ? q_x1 : q);

    const ext_t lhsB = (k == 1u) ? p : ((k == 2u) ? p_all : p_x2);
    const ext_t rhsB = (k == 1u) ? q : ((k == 2u) ? q_all : q_x2);
    accB += lhsB * rhsB;
}

} // namespace

// Single-pass factored 4-round sumcheck kernel (`eqMid64 != nullptr && numCols > 0`, height % 16 == 0):
// For every 16-aligned same-column block `b`, `q(b, m) = C(b) * eqNext2[m >> 2] * eq2[m & 3]`
// where `C(b) = eqCol(c) * eqHi(r16 >> 6) * eqMid64[r16 & 63]` is independent of `m in 0..15`.
// Accumulating the 16 scalar sums `M[m] = sum_b C(b) * p(b, m)` in ONE pass over the base trace
// determines BOTH Pass 1 (`grid_12` for rounds 1-2) AND Pass 2 (`grid_34` for rounds 3-4) on CPU,
// completely eliminating the second full-trace DRAM pass (`jaggedTwoRoundSumAfterTwoFactored`).
// Any unaligned/boundary/short-column 8-block chunks accumulate their Pass-1 grid directly into
// `evaluations[16..23]` and record `(base << 3) | (count - 1)` into `shortBlocks[]` for a tiny
// sparse Pass-2 evaluation (`jaggedShortBlocksAfterTwo`).
// Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 4) void jaggedFourRoundSumAsPolyFactored(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    uint32_t numCols,
    const ext_t* __restrict__ eqMid64,
    const ext_t* __restrict__ eqHi,
    uint32_t* __restrict__ shortBlocks,
    uint32_t* __restrict__ shortCount,
    uint32_t shortCap) {

    constexpr uint32_t NO_COL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    __shared__ ext_t s_M[8][16];
    __shared__ ext_t s_short_p1[8][8];
    __shared__ ext_t s_eq_mid[64];
    __shared__ uint32_t s_short_cnt[8];
    if (threadIdx.x < 128) {
        s_M[threadIdx.x >> 4][threadIdx.x & 15] = ext_t::zero();
    }
    if (threadIdx.x < 64) {
        s_short_p1[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
        s_eq_mid[threadIdx.x] = ext_t::load(eqMid64, threadIdx.x);
    }
    if (threadIdx.x < 8) {
        s_short_cnt[threadIdx.x] = 0u;
    }
    __syncthreads();

    const size_t numBlocks16 = inputJaggedMle.denseData.height >> 3; // height / 8 (16 felts each)
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    constexpr size_t TILE_BLOCKS = 32; // 512 felts = 2 KiB per warp tile (16 KiB/block)

    const uint32_t* __restrict__ base1 =
        reinterpret_cast<const uint32_t*>(inputJaggedMle.denseData.base);

    ext_t colS = ext_t::zero();
    ext_t hiSum = ext_t::zero();
    uint32_t curCol = NO_COL;
    size_t curStartIdx = 0;
    size_t curColEnd = 0;
    ext_t curEqZCol = ext_t::zero();
    uint32_t curHi = NO_COL;
    ext_t curEqHi = ext_t::zero();
    bool hiDirty = false;

    auto flushHi = [&]() {
        if (hiDirty) {
            colS += curEqHi * hiSum;
            hiSum = ext_t::zero();
            hiDirty = false;
        }
    };

    auto flushCol = [&]() {
        flushHi();
        if (curCol != NO_COL) {
            ext_t v = colS;
            colS = ext_t::zero();
            v += shflDownExtJs(v, 16);
            if (lane < 16) {
                s_M[warp][lane] += curEqZCol * v;
            }
        }
    };

    const uint32_t laneGrp16 = static_cast<uint32_t>(lane >> 4); // 0..1
    const uint32_t laneGrp4 = static_cast<uint32_t>(lane >> 2);  // 0..7
    const uint32_t kLane4 = static_cast<uint32_t>(lane & 3);     // 0..3
    for (size_t tileBase = globalWarp * TILE_BLOCKS; tileBase < numBlocks16;
         tileBase += totalWarps * TILE_BLOCKS) {
        const size_t tileEnd = min(numBlocks16, tileBase + TILE_BLOCKS);
        for (size_t base = tileBase; base < tileEnd; base += 8) {
            const size_t last_i = min(base + 7, tileEnd - 1);
            const uint32_t pairFirst = static_cast<uint32_t>(base << 3);
            const uint32_t pairLast = static_cast<uint32_t>((last_i << 3) + 7);

            if (curCol == NO_COL || pairFirst >= curColEnd) {
                flushCol();
                const uint32_t u =
                    upper_bound_u32(inputJaggedMle.startIndices, numCols + 1u, pairFirst);
                curCol = (u > 0u) ? (u - 1u) : 0u;
                curStartIdx = inputJaggedMle.startIndices[curCol];
                curColEnd = inputJaggedMle.startIndices[curCol + 1u];
                curEqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, curCol);
                curHi = NO_COL;
            }

            const bool warpSameCol = (pairLast < curColEnd);

            if (warpSameCol && ((curStartIdx & 7u) == 0u)) {
                const size_t r16First = base - (curStartIdx >> 3);
                const size_t r16Last = last_i - (curStartIdx >> 3);
                const uint32_t hiFirst = static_cast<uint32_t>(r16First >> 6);
                const uint32_t hiLast = static_cast<uint32_t>(r16Last >> 6);

                if (hiFirst == hiLast) {
                    if (hiFirst != curHi) {
                        flushHi();
                        curHi = hiFirst;
                        curEqHi = load_eq_hi_factored(eqHi, hiFirst);
                    }
                    uint64_t acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                    if (base + 8 <= tileEnd) {
                        const uint32_t f0 = base1[(base << 4) + lane];
                        const uint32_t f1 = base1[((base + 2) << 4) + lane];
                        const uint32_t f2 = base1[((base + 4) << 4) + lane];
                        const uint32_t f3 = base1[((base + 6) << 4) + lane];
                        const uint32_t m0 = static_cast<uint32_t>((r16First + laneGrp16) & 63u);
                        acc64_add_felt_ext(acc, f0, s_eq_mid[m0]);
                        acc64_add_felt_ext(acc, f1, s_eq_mid[(m0 + 2u) & 63u]);
                        acc64_add_felt_ext(acc, f2, s_eq_mid[(m0 + 4u) & 63u]);
                        acc64_add_felt_ext(acc, f3, s_eq_mid[(m0 + 6u) & 63u]);
                    } else {
#pragma unroll 1
                        for (uint32_t s = 0; s < 4u; s++) {
                            const size_t blkBase = base + (s << 1);
                            if (blkBase + laneGrp16 < tileEnd) {
                                const uint32_t f = base1[(blkBase << 4) + lane];
                                const uint32_t mid = static_cast<uint32_t>(
                                    (r16First + (s << 1) + laneGrp16) & 63u);
                                acc64_add_felt_ext(acc, f, s_eq_mid[mid]);
                            }
                        }
                    }
                    hiSum += acc64_reduce(acc);
                    hiDirty = true;
                } else {
                    uint64_t a0[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                    uint64_t a1[4] = {0ULL, 0ULL, 0ULL, 0ULL};
#pragma unroll 1
                    for (uint32_t s = 0; s < 4u; s++) {
                        const size_t blkBase = base + (s << 1);
                        if (blkBase + laneGrp16 < tileEnd) {
                            const uint32_t f = base1[(blkBase << 4) + lane];
                            const size_t r16 = r16First + (s << 1) + laneGrp16;
                            const uint32_t mid = static_cast<uint32_t>(r16 & 63u);
                            if (static_cast<uint32_t>(r16 >> 6) == hiFirst) {
                                acc64_add_felt_ext(a0, f, s_eq_mid[mid]);
                            } else {
                                acc64_add_felt_ext(a1, f, s_eq_mid[mid]);
                            }
                        }
                    }
                    if (hiFirst == curHi) {
                        hiSum += acc64_reduce(a0);
                        hiDirty = true;
                        flushHi();
                    } else {
                        flushHi();
                        colS += load_eq_hi_factored(eqHi, hiFirst) * acc64_reduce(a0);
                    }
                    curHi = hiLast;
                    curEqHi = load_eq_hi_factored(eqHi, hiLast);
                    hiSum = acc64_reduce(a1);
                    hiDirty = true;
                }
            } else {
                // Record fallback chunk for sparse Pass-2 evaluation and accumulate Pass-1 grid.
                if (lane == 0) {
                    const uint32_t slot = atomicAdd(shortCount, 1u);
                    if (slot < shortCap) {
                        shortBlocks[slot] = (static_cast<uint32_t>(base) << 3) |
                                            static_cast<uint32_t>(last_i - base);
                    }
                    s_short_cnt[warp] += 1u;
                }
                const size_t quadBase = base << 2;
                const size_t quadEnd = (last_i + 1) << 2;
                ext_t acc0 = ext_t::zero();
                ext_t acc1 = ext_t::zero();
#pragma unroll 1
                for (uint32_t s = 0; s < 4u; s++) {
                    const size_t blkBase = quadBase + (s << 3);
                    const size_t idx = blkBase + laneGrp4;
                    felt_t my_f = felt_t::zero();
                    ext_t my_q = ext_t::zero();
                    if (idx < quadEnd) {
                        my_f.val = base1[(blkBase << 2) + lane];
                        const size_t pairIdx = (idx << 1) + (kLane4 >> 1);
                        const uint32_t col = inputJaggedMle.colIndex[pairIdx];
                        const size_t row =
                            ((pairIdx - inputJaggedMle.startIndices[col]) << 1) + (kLane4 & 1u);
                        my_q = ext_t::load(inputJaggedMle.denseData.eqZCol, col) *
                               ext_t::load(inputJaggedMle.denseData.eqZRow, row);
                    }
                    felt_t f_x1;
                    f_x1.val = __shfl_xor_sync(0xffffffffu, my_f.val, 1);
                    f_x1 += my_f;
                    felt_t f_all;
                    f_all.val = __shfl_xor_sync(0xffffffffu, f_x1.val, 2);
                    f_all += f_x1;
                    const ext_t q_x1 = my_q + shflXorExtJs(my_q, 1);
                    const ext_t q_all = q_x1 + shflXorExtJs(q_x1, 2);
                    acc0 += (kLane4 == 3u) ? (f_all * q_all) : (my_f * my_q);

                    felt_t f_x2;
                    f_x2.val = __shfl_xor_sync(0xffffffffu, my_f.val, 2);
                    f_x2 += my_f;
                    const ext_t q_x2 = my_q + shflXorExtJs(my_q, 2);
                    const bool use_x1 = (kLane4 == 0u || kLane4 == 3u);
                    acc1 += use_x1 ? (f_x1 * q_x1) : (f_x2 * q_x2);
                }
                acc0 += shflDownExtJs(acc0, 16);
                acc0 += shflDownExtJs(acc0, 8);
                acc0 += shflDownExtJs(acc0, 4);
                acc1 += shflDownExtJs(acc1, 16);
                acc1 += shflDownExtJs(acc1, 8);
                acc1 += shflDownExtJs(acc1, 4);
                if (lane < 4) {
                    constexpr uint8_t kMap0[4] = {0u, 1u, 3u, 7u};
                    constexpr uint8_t kMap1[4] = {2u, 6u, 5u, 4u};
                    s_short_p1[warp][kMap0[lane]] += acc0;
                    s_short_p1[warp][kMap1[lane]] += acc1;
                }
            }
        }
    }
    flushCol();
    __syncthreads();

    if (threadIdx.x < 16) {
        const int m = threadIdx.x;
        ext_t total = s_M[0][m];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_M[w][m];
        }
        ext_t::store(evaluations, m * gridDim.x + blockIdx.x, total);
    } else if (threadIdx.x < 24) {
        const int k = threadIdx.x - 16;
        ext_t total = s_short_p1[0][k];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_short_p1[w][k];
        }
        ext_t::store(evaluations, (16 + k) * gridDim.x + blockIdx.x, total);
    } else if (threadIdx.x == 24) {
        uint32_t totalCnt = s_short_cnt[0];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            totalCnt += s_short_cnt[w];
        }
        ext_t cntExt = ext_t::zero();
        cntExt.value[0] = kb31_t::from_canonical_u32(totalCnt);
        ext_t::store(evaluations, 24 * gridDim.x + blockIdx.x, cntExt);
    }
}

// Sparse Pass-2 evaluator for the unaligned/boundary 8-block chunks recorded by
// `jaggedFourRoundSumAsPolyFactored`. Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 4) void jaggedShortBlocksAfterTwo(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    ext_t alpha1,
    ext_t alpha2,
    const uint32_t* __restrict__ shortBlocks,
    uint32_t numShortChunks) {

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    __shared__ ext_t s_total[8][8];
    __shared__ ext_t s_w[4];
    if (threadIdx.x < 64) {
        s_total[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
    }
    if (threadIdx.x < 4) {
        const uint32_t m = threadIdx.x;
        const ext_t f1 = (m & 1u) ? alpha1 : (ext_t::one() - alpha1);
        const ext_t f2 = (m & 2u) ? alpha2 : (ext_t::one() - alpha2);
        s_w[m] = f2 * f1;
    }
    __syncthreads();

    const uint4* __restrict__ base4 = reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base);
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    const uint32_t laneGrp = static_cast<uint32_t>(lane >> 2); // 0..7
    const uint32_t kLane = static_cast<uint32_t>(lane & 3);

    for (size_t c = globalWarp; c < numShortChunks; c += totalWarps) {
        const uint32_t packed = shortBlocks[c];
        const size_t base = static_cast<size_t>(packed >> 3);
        const size_t chunkEnd = base + static_cast<size_t>((packed & 7u) + 1u);
        const size_t idx = base + laneGrp;

        ext_t my_p = ext_t::zero();
        ext_t my_q = ext_t::zero();
        if (idx < chunkEnd) {
            my_p = dot4_ext_felt(s_w[0], s_w[1], s_w[2], s_w[3], base4[(base << 2) + lane]);
            const size_t j0 = (idx << 3) + (kLane << 1);
            const uint32_t col0 = inputJaggedMle.colIndex[j0];
            const size_t rb0 = (j0 - inputJaggedMle.startIndices[col0]) << 1;
            const ext_t r00 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb0);
            const ext_t r01 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb0 + 1);
            const ext_t q0 =
                ext_t::load(inputJaggedMle.denseData.eqZCol, col0) * (r00 + alpha1 * (r01 - r00));

            const uint32_t col1 = inputJaggedMle.colIndex[j0 + 1];
            const size_t rb1 = (j0 + 1 - inputJaggedMle.startIndices[col1]) << 1;
            const ext_t r10 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb1);
            const ext_t r11 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb1 + 1);
            const ext_t q1 =
                ext_t::load(inputJaggedMle.denseData.eqZCol, col1) * (r10 + alpha1 * (r11 - r10));
            my_q = q0 + alpha2 * (q1 - q0);
        }
        const ext_t p_x1 = my_p + shflXorExtJs(my_p, 1);
        const ext_t q_x1 = my_q + shflXorExtJs(my_q, 1);
        const ext_t p_all = p_x1 + shflXorExtJs(p_x1, 2);
        const ext_t q_all = q_x1 + shflXorExtJs(q_x1, 2);
        ext_t acc0 = (kLane == 3u) ? (p_all * q_all) : (my_p * my_q);

        const ext_t p_x2 = my_p + shflXorExtJs(my_p, 2);
        const ext_t q_x2 = my_q + shflXorExtJs(my_q, 2);
        const bool use_x1 = (kLane == 0u || kLane == 3u);
        ext_t acc1 = use_x1 ? (p_x1 * q_x1) : (p_x2 * q_x2);

        acc0 += shflDownExtJs(acc0, 16);
        acc0 += shflDownExtJs(acc0, 8);
        acc0 += shflDownExtJs(acc0, 4);
        acc1 += shflDownExtJs(acc1, 16);
        acc1 += shflDownExtJs(acc1, 8);
        acc1 += shflDownExtJs(acc1, 4);
        if (lane < 4) {
            constexpr uint8_t kMap0[4] = {0u, 1u, 3u, 7u};
            constexpr uint8_t kMap1[4] = {2u, 6u, 5u, 4u};
            s_total[warp][kMap0[lane]] += acc0;
            s_total[warp][kMap1[lane]] += acc1;
        }
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        const int k = threadIdx.x;
        ext_t total = s_total[0][k];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_total[w][k];
        }
        ext_t::store(evaluations, k * gridDim.x + blockIdx.x, total);
    }
}

// Dedicated factored Pass-1 kernel (`eqMid128 != nullptr && numCols > 0`):
// Lane `k = lane & 3` accumulates exclusively for element `k` of each 4-felt block via coalesced
// `LDG.32` with 4-FMA `uint64_t[4]` accumulation and 1 `ext_mul` per 512-element hi-block.
// Boundary/short-column warps run fully warp-parallel via 4-lane-group xor shuffles, and flushCol
// runs parallel across lanes 0..7 to keep register usage <= 64 with zero local stack spilling.
// Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 4) void jaggedTwoRoundSumAsPolyFactored(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    uint32_t numCols,
    const ext_t* __restrict__ eqMid128,
    const ext_t* __restrict__ eqHi,
    const ext_t* __restrict__ eq2_4) {

    constexpr uint32_t NO_COL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    __shared__ ext_t s_total[8][8];
    __shared__ ext_t s_c[8][4];
    __shared__ ext_t s_eq_mid[128];
    __shared__ ext_t s_eq2[4];
    if (threadIdx.x < 64) {
        s_total[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
    }
    if (threadIdx.x < 128) {
        s_eq_mid[threadIdx.x] = ext_t::load(eqMid128, threadIdx.x);
    }
    if (threadIdx.x < 4) {
        s_eq2[threadIdx.x] = ext_t::load(eq2_4, threadIdx.x);
    }
    __syncthreads();

    const size_t halfHeight = inputJaggedMle.denseData.height >> 1;
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    constexpr size_t TILE_ITEMS = 128; // 512 felts = 2 KiB per warp tile (16 KiB/block)

    const uint32_t* __restrict__ base1 =
        reinterpret_cast<const uint32_t*>(inputJaggedMle.denseData.base);

    ext_t colS = ext_t::zero();
    ext_t hiSum = ext_t::zero();
    uint32_t curCol = NO_COL;
    size_t curStartIdx = 0;
    size_t curColEnd = 0;
    ext_t curEqZCol = ext_t::zero();
    uint32_t curHi = NO_COL;
    ext_t curEqHi = ext_t::zero();
    bool hiDirty = false;

    auto flushHi = [&]() {
        if (hiDirty) {
            colS += curEqHi * hiSum;
            hiSum = ext_t::zero();
            hiDirty = false;
        }
    };

    auto flushCol = [&]() {
        flushHi();
        if (curCol != NO_COL) {
            ext_t v = colS;
            colS = ext_t::zero();
            v += shflDownExtJs(v, 16);
            v += shflDownExtJs(v, 8);
            v += shflDownExtJs(v, 4);
            if (lane < 4) {
                s_c[warp][lane] = curEqZCol * v;
            }
            __syncwarp();
            if (lane < 8) {
                constexpr uint8_t kMask[8] = {1u, 2u, 3u, 4u, 12u, 5u, 10u, 15u};
                const uint8_t m = kMask[lane];
                ext_t cs = ext_t::zero();
                ext_t es = ext_t::zero();
                if (m & 1u) { cs += s_c[warp][0]; es += s_eq2[0]; }
                if (m & 2u) { cs += s_c[warp][1]; es += s_eq2[1]; }
                if (m & 4u) { cs += s_c[warp][2]; es += s_eq2[2]; }
                if (m & 8u) { cs += s_c[warp][3]; es += s_eq2[3]; }
                s_total[warp][lane] += cs * es;
            }
            __syncwarp();
        }
    };

    const uint32_t laneGrp = static_cast<uint32_t>(lane >> 2); // 0..7
    const uint32_t kLane = static_cast<uint32_t>(lane & 3);
    for (size_t tileBase = globalWarp * TILE_ITEMS; tileBase < halfHeight;
         tileBase += totalWarps * TILE_ITEMS) {
        const size_t tileEnd = min(halfHeight, tileBase + TILE_ITEMS);
        for (size_t base = tileBase; base < tileEnd; base += 32) {
            const size_t last_i = min(base + 31, tileEnd - 1);
            const uint32_t pairFirst = static_cast<uint32_t>(base << 1);
            const uint32_t pairLast = static_cast<uint32_t>((last_i << 1) + 1);

            if (curCol == NO_COL || pairFirst >= curColEnd) {
                flushCol();
                const uint32_t u =
                    upper_bound_u32(inputJaggedMle.startIndices, numCols + 1u, pairFirst);
                curCol = (u > 0u) ? (u - 1u) : 0u;
                curStartIdx = inputJaggedMle.startIndices[curCol];
                curColEnd = inputJaggedMle.startIndices[curCol + 1u];
                curEqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, curCol);
                curHi = NO_COL;
            }

            const bool warpSameCol = (pairLast < curColEnd);

            if (warpSameCol && ((curStartIdx & 1u) == 0u)) {
                const size_t r4First = base - (curStartIdx >> 1);
                const size_t r4Last = last_i - (curStartIdx >> 1);
                const uint32_t hiFirst = static_cast<uint32_t>(r4First >> 7);
                const uint32_t hiLast = static_cast<uint32_t>(r4Last >> 7);

                if (hiFirst == hiLast) {
                    if (hiFirst != curHi) {
                        flushHi();
                        curHi = hiFirst;
                        curEqHi = load_eq_hi_factored(eqHi, hiFirst);
                    }
                    uint64_t acc[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                    if (base + 32 <= tileEnd) {
                        const uint32_t f0 = base1[(base << 2) + lane];
                        const uint32_t f1 = base1[((base + 8) << 2) + lane];
                        const uint32_t f2 = base1[((base + 16) << 2) + lane];
                        const uint32_t f3 = base1[((base + 24) << 2) + lane];
                        const uint32_t m0 = static_cast<uint32_t>((r4First + laneGrp) & 127u);
                        acc64_add_felt_ext(acc, f0, s_eq_mid[m0]);
                        acc64_add_felt_ext(acc, f1, s_eq_mid[(m0 + 8u) & 127u]);
                        acc64_add_felt_ext(acc, f2, s_eq_mid[(m0 + 16u) & 127u]);
                        acc64_add_felt_ext(acc, f3, s_eq_mid[(m0 + 24u) & 127u]);
                    } else {
#pragma unroll 1
                        for (uint32_t s = 0; s < 4u; s++) {
                            const size_t blkBase = base + (s << 3);
                            if (blkBase + laneGrp < tileEnd) {
                                const uint32_t f = base1[(blkBase << 2) + lane];
                                const uint32_t mid =
                                    static_cast<uint32_t>((r4First + (s << 3) + laneGrp) & 127u);
                                acc64_add_felt_ext(acc, f, s_eq_mid[mid]);
                            }
                        }
                    }
                    hiSum += acc64_reduce(acc);
                    hiDirty = true;
                } else {
                    uint64_t a0[4] = {0ULL, 0ULL, 0ULL, 0ULL};
                    uint64_t a1[4] = {0ULL, 0ULL, 0ULL, 0ULL};
#pragma unroll 1
                    for (uint32_t s = 0; s < 4u; s++) {
                        const size_t blkBase = base + (s << 3);
                        if (blkBase + laneGrp < tileEnd) {
                            const uint32_t f = base1[(blkBase << 2) + lane];
                            const size_t r4 = r4First + (s << 3) + laneGrp;
                            const uint32_t mid = static_cast<uint32_t>(r4 & 127u);
                            if (static_cast<uint32_t>(r4 >> 7) == hiFirst) {
                                acc64_add_felt_ext(a0, f, s_eq_mid[mid]);
                            } else {
                                acc64_add_felt_ext(a1, f, s_eq_mid[mid]);
                            }
                        }
                    }
                    if (hiFirst == curHi) {
                        hiSum += acc64_reduce(a0);
                        hiDirty = true;
                        flushHi();
                    } else {
                        flushHi();
                        colS += load_eq_hi_factored(eqHi, hiFirst) * acc64_reduce(a0);
                    }
                    curHi = hiLast;
                    curEqHi = load_eq_hi_factored(eqHi, hiLast);
                    hiSum = acc64_reduce(a1);
                    hiDirty = true;
                }
            } else {
                // Warp-parallel 4-lane-group fallback for short columns, boundaries, or odd startIdx.
                ext_t acc0 = ext_t::zero();
                ext_t acc1 = ext_t::zero();
#pragma unroll 1
                for (uint32_t s = 0; s < 4u; s++) {
                    const size_t blkBase = base + (s << 3);
                    const size_t idx = blkBase + laneGrp;
                    felt_t my_f = felt_t::zero();
                    ext_t my_q = ext_t::zero();
                    if (idx < tileEnd) {
                        my_f.val = base1[(blkBase << 2) + lane];
                        const size_t pairIdx = (idx << 1) + (kLane >> 1);
                        const uint32_t col = inputJaggedMle.colIndex[pairIdx];
                        const size_t row =
                            ((pairIdx - inputJaggedMle.startIndices[col]) << 1) + (kLane & 1u);
                        my_q = ext_t::load(inputJaggedMle.denseData.eqZCol, col) *
                               ext_t::load(inputJaggedMle.denseData.eqZRow, row);
                    }
                    felt_t f_x1;
                    f_x1.val = __shfl_xor_sync(0xffffffffu, my_f.val, 1);
                    f_x1 += my_f;
                    felt_t f_all;
                    f_all.val = __shfl_xor_sync(0xffffffffu, f_x1.val, 2);
                    f_all += f_x1;
                    const ext_t q_x1 = my_q + shflXorExtJs(my_q, 1);
                    const ext_t q_all = q_x1 + shflXorExtJs(q_x1, 2);
                    acc0 += (kLane == 3u) ? (f_all * q_all) : (my_f * my_q);

                    felt_t f_x2;
                    f_x2.val = __shfl_xor_sync(0xffffffffu, my_f.val, 2);
                    f_x2 += my_f;
                    const ext_t q_x2 = my_q + shflXorExtJs(my_q, 2);
                    const bool use_x1 = (kLane == 0u || kLane == 3u);
                    acc1 += use_x1 ? (f_x1 * q_x1) : (f_x2 * q_x2);
                }
                acc0 += shflDownExtJs(acc0, 16);
                acc0 += shflDownExtJs(acc0, 8);
                acc0 += shflDownExtJs(acc0, 4);
                acc1 += shflDownExtJs(acc1, 16);
                acc1 += shflDownExtJs(acc1, 8);
                acc1 += shflDownExtJs(acc1, 4);
                if (lane < 4) {
                    constexpr uint8_t kMap0[4] = {0u, 1u, 3u, 7u};
                    constexpr uint8_t kMap1[4] = {2u, 6u, 5u, 4u};
                    s_total[warp][kMap0[lane]] += acc0;
                    s_total[warp][kMap1[lane]] += acc1;
                }
            }
        }
    }
    flushCol();
    __syncthreads();

    if (threadIdx.x < 8) {
        const int k = threadIdx.x;
        ext_t total = s_total[0][k];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_total[w][k];
        }
        ext_t::store(evaluations, k * gridDim.x + blockIdx.x, total);
    }
}

// Legacy unfactored Pass-1 kernel (used when z_row is not provided).
// Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 2) void jaggedTwoRoundSumAsPoly(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle) {

    constexpr uint32_t NO_COL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    __shared__ ext_t s_total[8][8];
    if (threadIdx.x < 64) {
        s_total[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
    }
    __syncthreads();

    const size_t halfHeight = inputJaggedMle.denseData.height >> 1;
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    const size_t chunk = (halfHeight + totalWarps - 1) / totalWarps;
    const size_t w_start = min(halfHeight, globalWarp * chunk);
    const size_t w_end = min(halfHeight, w_start + chunk);

    const uint2* __restrict__ colPairs = reinterpret_cast<const uint2*>(inputJaggedMle.colIndex);
    const uint4* __restrict__ base4 = reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base);
    const uint32_t* __restrict__ base1 =
        reinterpret_cast<const uint32_t*>(inputJaggedMle.denseData.base);

    ext_t colAcc[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        colAcc[k] = ext_t::zero();
    }
    uint32_t curCol = NO_COL;
    size_t curStartIdx = 0;
    ext_t curEqZCol = ext_t::zero();

    const uint32_t laneGrp = static_cast<uint32_t>(lane >> 2);
    const uint32_t kLane = static_cast<uint32_t>(lane & 3);
    for (size_t base = w_start; base < w_end; base += 32) {
        const size_t i = base + lane;
        const bool active = (i < w_end);
        const uint2 cols = active ? colPairs[i] : uint2{0u, 0u};
        const uint32_t leadCol = __shfl_sync(0xffffffffu, cols.x, 0);
        const bool warpSameCol =
            __all_sync(0xffffffffu, !active || (cols.x == leadCol && cols.y == leadCol));

        if (warpSameCol) {
            if (leadCol != curCol) {
                if (curCol != NO_COL) {
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const ext_t wsum = warpReduceSumJs(colAcc[k]);
                        if (lane == 0) {
                            s_total[warp][k] += curEqZCol * wsum;
                        }
                        colAcc[k] = ext_t::zero();
                    }
                }
                curCol = leadCol;
                curStartIdx = inputJaggedMle.startIndices[curCol];
                curEqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, curCol);
            }

            if (active) {
                const size_t rowBase = ((i << 1) - curStartIdx) << 1;
                const ext_t r00 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 0);
                const ext_t r01 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 1);
                const ext_t r10 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 2);
                const ext_t r11 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 3);

                const uint4 b4 = base4[i];
                felt_t b00, b01, b10, b11;
                b00.val = b4.x;
                b01.val = b4.y;
                b10.val = b4.z;
                b11.val = b4.w;

                const ext_t r0_sum = r00 + r01;
                const ext_t r1_sum = r10 + r11;
                colAcc[0] += b00 * r00;
                colAcc[1] += b01 * r01;
                colAcc[2] += (b00 + b01) * r0_sum;
                colAcc[3] += b10 * r10;
                colAcc[4] += (b10 + b11) * r1_sum;
                colAcc[5] += (b00 + b10) * (r00 + r10);
                colAcc[6] += (b01 + b11) * (r01 + r11);
                colAcc[7] += (b00 + b01 + b10 + b11) * (r0_sum + r1_sum);
            }
        } else {
            ext_t acc0 = ext_t::zero();
            ext_t acc1 = ext_t::zero();
#pragma unroll 1
            for (uint32_t s = 0; s < 4u; s++) {
                const size_t blkBase = base + (s << 3);
                const size_t idx = blkBase + laneGrp;
                felt_t my_f = felt_t::zero();
                ext_t my_q = ext_t::zero();
                if (idx < w_end) {
                    my_f.val = base1[(blkBase << 2) + lane];
                    const size_t pairIdx = (idx << 1) + (kLane >> 1);
                    const uint32_t col = inputJaggedMle.colIndex[pairIdx];
                    const size_t row =
                        ((pairIdx - inputJaggedMle.startIndices[col]) << 1) + (kLane & 1u);
                    my_q = ext_t::load(inputJaggedMle.denseData.eqZCol, col) *
                           ext_t::load(inputJaggedMle.denseData.eqZRow, row);
                }
                felt_t f_x1;
                f_x1.val = __shfl_xor_sync(0xffffffffu, my_f.val, 1);
                f_x1 += my_f;
                felt_t f_all;
                f_all.val = __shfl_xor_sync(0xffffffffu, f_x1.val, 2);
                f_all += f_x1;
                const ext_t q_x1 = my_q + shflXorExtJs(my_q, 1);
                const ext_t q_all = q_x1 + shflXorExtJs(q_x1, 2);
                acc0 += (kLane == 3u) ? (f_all * q_all) : (my_f * my_q);

                felt_t f_x2;
                f_x2.val = __shfl_xor_sync(0xffffffffu, my_f.val, 2);
                f_x2 += my_f;
                const ext_t q_x2 = my_q + shflXorExtJs(my_q, 2);
                const bool use_x1 = (kLane == 0u || kLane == 3u);
                acc1 += use_x1 ? (f_x1 * q_x1) : (f_x2 * q_x2);
            }
            acc0 += shflDownExtJs(acc0, 16);
            acc0 += shflDownExtJs(acc0, 8);
            acc0 += shflDownExtJs(acc0, 4);
            acc1 += shflDownExtJs(acc1, 16);
            acc1 += shflDownExtJs(acc1, 8);
            acc1 += shflDownExtJs(acc1, 4);
            if (lane < 4) {
                constexpr uint8_t kMap0[4] = {0u, 1u, 3u, 7u};
                constexpr uint8_t kMap1[4] = {2u, 6u, 5u, 4u};
                s_total[warp][kMap0[lane]] += acc0;
                s_total[warp][kMap1[lane]] += acc1;
            }
        }
    }

    if (curCol != NO_COL) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const ext_t wsum = warpReduceSumJs(colAcc[k]);
            if (lane == 0) {
                s_total[warp][k] += curEqZCol * wsum;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        const int k = threadIdx.x;
        ext_t total = s_total[0][k];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_total[w][k];
        }
        ext_t::store(evaluations, k * gridDim.x + blockIdx.x, total);
    }
}

// Dedicated factored Pass-2 kernel (`eqMid64 != nullptr && numCols > 0`):
// Processes 8 consecutive 16-element blocks per warp step (128 rows = 64 pairs) with lane `k = lane & 3`
// indexing the 4 quads and `lane >> 2` indexing the 8 blocks, so every `base4[(base << 2) + lane]` load
// is a coalesced 512B LDG.128. Both fast path and short-column/boundary fallback are 100% warp-parallel.
// Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 3) void jaggedTwoRoundSumAfterTwoFactored(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    ext_t alpha1,
    ext_t alpha2,
    uint32_t numCols,
    const ext_t* __restrict__ eqMid64,
    const ext_t* __restrict__ eqHi,
    const ext_t* __restrict__ eqNext2_4,
    ext_t scale12) {

    constexpr uint32_t NO_COL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    __shared__ ext_t s_total[8][8];
    __shared__ ext_t s_c[8][4];
    __shared__ ext_t s_ew[4][64];
    __shared__ ext_t s_eq2[4];
    __shared__ ext_t s_w[4];
    if (threadIdx.x < 64) {
        s_total[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
    }
    {
        const uint32_t m = threadIdx.x >> 6;
        const uint32_t mid = threadIdx.x & 63u;
        const ext_t f1 = (m & 1u) ? alpha1 : (ext_t::one() - alpha1);
        const ext_t f2 = (m & 2u) ? alpha2 : (ext_t::one() - alpha2);
        const ext_t wm = f2 * f1;
        s_ew[m][mid] = wm * ext_t::load(eqMid64, mid);
        if (mid == 0u) {
            s_w[m] = wm;
        }
    }
    if (threadIdx.x < 4) {
        s_eq2[threadIdx.x] = ext_t::load(eqNext2_4, threadIdx.x);
    }
    __syncthreads();

    const size_t numBlocks16 = inputJaggedMle.denseData.height >> 3; // height / 8 (16 elems each)
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    constexpr size_t TILE_BLOCKS = 32; // 512 felts = 2 KiB per warp tile (16 KiB/block)

    const uint4* __restrict__ base4 = reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base);

    ext_t colS = ext_t::zero();
    ext_t hiAcc = ext_t::zero();
    uint32_t curCol = NO_COL;
    size_t curStartIdx = 0;
    size_t curColEnd = 0;
    ext_t curEqZCol = ext_t::zero();
    uint32_t curHi = NO_COL;
    ext_t curEqHi = ext_t::zero();
    bool hiDirty = false;

    auto flushHi = [&]() {
        if (hiDirty) {
            colS += curEqHi * hiAcc;
            hiAcc = ext_t::zero();
            hiDirty = false;
        }
    };

    auto flushCol = [&]() {
        flushHi();
        if (curCol != NO_COL) {
            ext_t v = colS;
            colS = ext_t::zero();
            v += shflDownExtJs(v, 16);
            v += shflDownExtJs(v, 8);
            v += shflDownExtJs(v, 4);
            if (lane < 4) {
                s_c[warp][lane] = (curEqZCol * scale12) * v;
            }
            __syncwarp();
            if (lane < 8) {
                constexpr uint8_t kMask[8] = {1u, 2u, 3u, 4u, 12u, 5u, 10u, 15u};
                const uint8_t m = kMask[lane];
                ext_t cs = ext_t::zero();
                ext_t es = ext_t::zero();
                if (m & 1u) { cs += s_c[warp][0]; es += s_eq2[0]; }
                if (m & 2u) { cs += s_c[warp][1]; es += s_eq2[1]; }
                if (m & 4u) { cs += s_c[warp][2]; es += s_eq2[2]; }
                if (m & 8u) { cs += s_c[warp][3]; es += s_eq2[3]; }
                s_total[warp][lane] += cs * es;
            }
            __syncwarp();
        }
    };

    const uint32_t laneGrp = static_cast<uint32_t>(lane >> 2); // 0..7
    const uint32_t kLane = static_cast<uint32_t>(lane & 3);
    for (size_t tileBase = globalWarp * TILE_BLOCKS; tileBase < numBlocks16;
         tileBase += totalWarps * TILE_BLOCKS) {
        const size_t tileEnd = min(numBlocks16, tileBase + TILE_BLOCKS);
        for (size_t base = tileBase; base < tileEnd; base += 8) {
            const size_t last_i = min(base + 7, tileEnd - 1);
            const uint32_t pairFirst = static_cast<uint32_t>(base << 3);
            const uint32_t pairLast = static_cast<uint32_t>((last_i << 3) + 7);

            if (curCol == NO_COL || pairFirst >= curColEnd) {
                flushCol();
                const uint32_t u =
                    upper_bound_u32(inputJaggedMle.startIndices, numCols + 1u, pairFirst);
                curCol = (u > 0u) ? (u - 1u) : 0u;
                curStartIdx = inputJaggedMle.startIndices[curCol];
                curColEnd = inputJaggedMle.startIndices[curCol + 1u];
                curEqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, curCol);
                curHi = NO_COL;
            }

            const bool warpSameCol = (pairLast < curColEnd);

            if (warpSameCol && ((curStartIdx & 7u) == 0u)) {
                const size_t r16First = base - (curStartIdx >> 3);
                const size_t r16Last = last_i - (curStartIdx >> 3);
                const uint32_t hiFirst = static_cast<uint32_t>(r16First >> 6);
                const uint32_t hiLast = static_cast<uint32_t>(r16Last >> 6);
                const size_t idx = base + laneGrp;

                if (hiFirst == hiLast) {
                    if (hiFirst != curHi) {
                        flushHi();
                        curHi = hiFirst;
                        curEqHi = load_eq_hi_factored(eqHi, hiFirst);
                    }
                    if (idx < tileEnd) {
                        const uint4 val4 = base4[(base << 2) + lane];
                        const uint32_t mid = static_cast<uint32_t>((r16First + laneGrp) & 63u);
                        hiAcc += dot4_ext_felt(
                            s_ew[0][mid], s_ew[1][mid], s_ew[2][mid], s_ew[3][mid], val4);
                    }
                    hiDirty = true;
                } else {
                    ext_t term = ext_t::zero();
                    bool isFirst = true;
                    if (idx < tileEnd) {
                        const uint4 val4 = base4[(base << 2) + lane];
                        const size_t r16 = r16First + laneGrp;
                        const uint32_t mid = static_cast<uint32_t>(r16 & 63u);
                        term = dot4_ext_felt(
                            s_ew[0][mid], s_ew[1][mid], s_ew[2][mid], s_ew[3][mid], val4);
                        isFirst = (static_cast<uint32_t>(r16 >> 6) == hiFirst);
                    }
                    const ext_t a0 = isFirst ? term : ext_t::zero();
                    const ext_t a1 = isFirst ? ext_t::zero() : term;
                    if (hiFirst == curHi) {
                        hiAcc += a0;
                        hiDirty = true;
                        flushHi();
                    } else {
                        flushHi();
                        colS += load_eq_hi_factored(eqHi, hiFirst) * a0;
                    }
                    curHi = hiLast;
                    curEqHi = load_eq_hi_factored(eqHi, hiLast);
                    hiAcc = a1;
                    hiDirty = true;
                }
            } else {
                // Warp-parallel 4-lane-group fallback for short columns, boundaries, or unaligned startIdx.
                const size_t idx = base + laneGrp;
                ext_t my_p = ext_t::zero();
                ext_t my_q = ext_t::zero();
                if (idx < tileEnd) {
                    my_p = dot4_ext_felt(s_w[0], s_w[1], s_w[2], s_w[3], base4[(base << 2) + lane]);
                    const size_t j0 = (idx << 3) + (kLane << 1);
                    const uint32_t col0 = inputJaggedMle.colIndex[j0];
                    const size_t rb0 = (j0 - inputJaggedMle.startIndices[col0]) << 1;
                    const ext_t r00 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb0);
                    const ext_t r01 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb0 + 1);
                    const ext_t q0 = ext_t::load(inputJaggedMle.denseData.eqZCol, col0) *
                                     (r00 + alpha1 * (r01 - r00));

                    const uint32_t col1 = inputJaggedMle.colIndex[j0 + 1];
                    const size_t rb1 = (j0 + 1 - inputJaggedMle.startIndices[col1]) << 1;
                    const ext_t r10 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb1);
                    const ext_t r11 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb1 + 1);
                    const ext_t q1 = ext_t::load(inputJaggedMle.denseData.eqZCol, col1) *
                                     (r10 + alpha1 * (r11 - r10));
                    my_q = q0 + alpha2 * (q1 - q0);
                }
                const ext_t p_x1 = my_p + shflXorExtJs(my_p, 1);
                const ext_t q_x1 = my_q + shflXorExtJs(my_q, 1);
                const ext_t p_all = p_x1 + shflXorExtJs(p_x1, 2);
                const ext_t q_all = q_x1 + shflXorExtJs(q_x1, 2);
                ext_t acc0 = (kLane == 3u) ? (p_all * q_all) : (my_p * my_q);

                const ext_t p_x2 = my_p + shflXorExtJs(my_p, 2);
                const ext_t q_x2 = my_q + shflXorExtJs(my_q, 2);
                const bool use_x1 = (kLane == 0u || kLane == 3u);
                ext_t acc1 = use_x1 ? (p_x1 * q_x1) : (p_x2 * q_x2);

                acc0 += shflDownExtJs(acc0, 16);
                acc0 += shflDownExtJs(acc0, 8);
                acc0 += shflDownExtJs(acc0, 4);
                acc1 += shflDownExtJs(acc1, 16);
                acc1 += shflDownExtJs(acc1, 8);
                acc1 += shflDownExtJs(acc1, 4);
                if (lane < 4) {
                    constexpr uint8_t kMap0[4] = {0u, 1u, 3u, 7u};
                    constexpr uint8_t kMap1[4] = {2u, 6u, 5u, 4u};
                    s_total[warp][kMap0[lane]] += acc0;
                    s_total[warp][kMap1[lane]] += acc1;
                }
            }
        }
    }
    flushCol();
    __syncthreads();

    if (threadIdx.x < 8) {
        const int k = threadIdx.x;
        ext_t total = s_total[0][k];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_total[w][k];
        }
        ext_t::store(evaluations, k * gridDim.x + blockIdx.x, total);
    }
}

// Legacy unfactored Pass-2 kernel (used when z_row is not provided).
// Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 2) void jaggedTwoRoundSumAfterTwo(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t* __restrict__ eqZRow2) {

    constexpr uint32_t NO_COL = 0xffffffffu;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;

    const ext_t oneMinusA1 = ext_t::one() - alpha1;
    const ext_t oneMinusA2 = ext_t::one() - alpha2;
    const ext_t w00 = oneMinusA2 * oneMinusA1;
    const ext_t w01 = oneMinusA2 * alpha1;
    const ext_t w10 = alpha2 * oneMinusA1;
    const ext_t w11 = alpha2 * alpha1;

    __shared__ ext_t s_total[8][8];
    if (threadIdx.x < 64) {
        s_total[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
    }
    __syncthreads();

    const size_t numBlocks16 = inputJaggedMle.denseData.height >> 3;
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    const size_t chunk = (numBlocks16 + totalWarps - 1) / totalWarps;
    const size_t w_start = min(numBlocks16, globalWarp * chunk);
    const size_t w_end = min(numBlocks16, w_start + chunk);

    const uint4* __restrict__ col4 = reinterpret_cast<const uint4*>(inputJaggedMle.colIndex);
    const uint4* __restrict__ base4 = reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base);

    ext_t colAcc[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        colAcc[k] = ext_t::zero();
    }
    uint32_t curCol = NO_COL;
    size_t curStartIdx = 0;
    ext_t curEqZCol = ext_t::zero();

    const uint32_t laneGrp = static_cast<uint32_t>(lane >> 2);
    const uint32_t kLane = static_cast<uint32_t>(lane & 3);
    for (size_t base = w_start; base < w_end; base += 32) {
        const size_t i = base + lane;
        const bool active = (i < w_end);
        uint4 c_lo{0u, 0u, 0u, 0u}, c_hi{0u, 0u, 0u, 0u};
        bool sameCol = true;
        if (active) {
            c_lo = col4[i << 1];
            c_hi = col4[(i << 1) + 1];
            sameCol =
                (c_lo.x == c_lo.y) && (c_lo.x == c_lo.z) && (c_lo.x == c_lo.w) &&
                (c_lo.x == c_hi.x) && (c_lo.x == c_hi.y) && (c_lo.x == c_hi.z) &&
                (c_lo.x == c_hi.w);
        }
        const uint32_t leadCol = __shfl_sync(0xffffffffu, c_lo.x, 0);
        const bool warpSameCol =
            __all_sync(0xffffffffu, !active || (sameCol && c_lo.x == leadCol));

        if (warpSameCol) {
            if (leadCol != curCol) {
                if (curCol != NO_COL) {
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        const ext_t wsum = warpReduceSumJs(colAcc[k]);
                        if (lane == 0) {
                            s_total[warp][k] += curEqZCol * wsum;
                        }
                        colAcc[k] = ext_t::zero();
                    }
                }
                curCol = leadCol;
                curStartIdx = inputJaggedMle.startIndices[curCol];
                curEqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, curCol);
            }

            if (active) {
                ext_t p[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    p[k] = dot4_ext_felt(w00, w01, w10, w11, base4[(i << 2) + k]);
                }

                const size_t rowBase = ((i << 3) - curStartIdx) << 1;
                ext_t r[4];
                if (eqZRow2 != nullptr && (rowBase & 3u) == 0u) {
                    const size_t r2Base = rowBase >> 2;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        r[k] = ext_t::load(eqZRow2, r2Base + k);
                    }
                } else {
#pragma unroll 1
                    for (int k = 0; k < 4; k++) {
                        const size_t rb = rowBase + (k << 2);
                        const ext_t r0 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 0);
                        const ext_t r1 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 1);
                        const ext_t r2 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 2);
                        const ext_t r3 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 3);
                        const ext_t r01 = r0 + alpha1 * (r1 - r0);
                        const ext_t r23 = r2 + alpha1 * (r3 - r2);
                        r[k] = r01 + alpha2 * (r23 - r01);
                    }
                }

                const ext_t p01 = p[0] + p[1];
                const ext_t p23 = p[2] + p[3];
                const ext_t r01 = r[0] + r[1];
                const ext_t r23 = r[2] + r[3];
                colAcc[0] += p[0] * r[0];
                colAcc[1] += p[1] * r[1];
                colAcc[2] += p01 * r01;
                colAcc[3] += p[2] * r[2];
                colAcc[4] += p23 * r23;
                colAcc[5] += (p[0] + p[2]) * (r[0] + r[2]);
                colAcc[6] += (p[1] + p[3]) * (r[1] + r[3]);
                colAcc[7] += (p01 + p23) * (r01 + r23);
            }
        } else {
            ext_t acc0 = ext_t::zero();
            ext_t acc1 = ext_t::zero();
#pragma unroll 1
            for (uint32_t s = 0; s < 4u; s++) {
                const size_t blkBase = base + (s << 3);
                const size_t idx = blkBase + laneGrp;
                ext_t my_p = ext_t::zero();
                ext_t my_q = ext_t::zero();
                if (idx < w_end) {
                    my_p = dot4_ext_felt(w00, w01, w10, w11, base4[(blkBase << 2) + lane]);
                    const size_t j0 = (idx << 3) + (kLane << 1);
                    const uint32_t col0 = inputJaggedMle.colIndex[j0];
                    const size_t rb0 = (j0 - inputJaggedMle.startIndices[col0]) << 1;
                    const ext_t r00 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb0);
                    const ext_t r01 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb0 + 1);
                    const ext_t q0 = ext_t::load(inputJaggedMle.denseData.eqZCol, col0) *
                                     (r00 + alpha1 * (r01 - r00));

                    const uint32_t col1 = inputJaggedMle.colIndex[j0 + 1];
                    const size_t rb1 = (j0 + 1 - inputJaggedMle.startIndices[col1]) << 1;
                    const ext_t r10 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb1);
                    const ext_t r11 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb1 + 1);
                    const ext_t q1 = ext_t::load(inputJaggedMle.denseData.eqZCol, col1) *
                                     (r10 + alpha1 * (r11 - r10));
                    my_q = q0 + alpha2 * (q1 - q0);
                }
                const ext_t p_x1 = my_p + shflXorExtJs(my_p, 1);
                const ext_t q_x1 = my_q + shflXorExtJs(my_q, 1);
                const ext_t p_all = p_x1 + shflXorExtJs(p_x1, 2);
                const ext_t q_all = q_x1 + shflXorExtJs(q_x1, 2);
                acc0 += (kLane == 3u) ? (p_all * q_all) : (my_p * my_q);

                const ext_t p_x2 = my_p + shflXorExtJs(my_p, 2);
                const ext_t q_x2 = my_q + shflXorExtJs(my_q, 2);
                const bool use_x1 = (kLane == 0u || kLane == 3u);
                acc1 += use_x1 ? (p_x1 * q_x1) : (p_x2 * q_x2);
            }
            acc0 += shflDownExtJs(acc0, 16);
            acc0 += shflDownExtJs(acc0, 8);
            acc0 += shflDownExtJs(acc0, 4);
            acc1 += shflDownExtJs(acc1, 16);
            acc1 += shflDownExtJs(acc1, 8);
            acc1 += shflDownExtJs(acc1, 4);
            if (lane < 4) {
                constexpr uint8_t kMap0[4] = {0u, 1u, 3u, 7u};
                constexpr uint8_t kMap1[4] = {2u, 6u, 5u, 4u};
                s_total[warp][kMap0[lane]] += acc0;
                s_total[warp][kMap1[lane]] += acc1;
            }
        }
    }

    if (curCol != NO_COL) {
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const ext_t wsum = warpReduceSumJs(colAcc[k]);
            if (lane == 0) {
                s_total[warp][k] += curEqZCol * wsum;
            }
        }
    }
    __syncthreads();

    if (threadIdx.x < 8) {
        const int k = threadIdx.x;
        ext_t total = s_total[0][k];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_total[w][k];
        }
        ext_t::store(evaluations, k * gridDim.x + blockIdx.x, total);
    }
}

// Pass 3 of the 4-round direct fold: folds (alpha1, alpha2, alpha3, alpha4) directly from the
// base trace into (output_p, output_q) at 1/16th of the dense size, and accumulates round-5
// univariate evaluations (evalZero, evalHalf) in registers. Uses 4-FMA uint64_t for p_val,
// warp-chunked zero-colIndex tracking via startIndices, and factored SMEM eqMid64 + eqHi.
// Must be launched with blockDim.x == 256.
template <bool TWO_ROUND>
__global__ __launch_bounds__(256, 4) void jaggedFourRoundFixAndSumImpl(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    ext_t* __restrict__ output_p,
    ext_t* __restrict__ output_q,
    ext_t alpha1,
    ext_t alpha2,
    ext_t alpha3,
    ext_t alpha4,
    const ext_t* __restrict__ eqZRow4,
    uint32_t numCols,
    const ext_t* __restrict__ eqMid64,
    const ext_t* __restrict__ eqHi,
    ext_t scale1234) {

    constexpr uint32_t NO_COL = 0xffffffffu;
    __shared__ ext_t s_W[16];
    __shared__ ext_t s_eq_mid[64];
    __shared__ ext_t s_p[8][32];
    if (threadIdx.x < 16) {
        const int m = threadIdx.x;
        const ext_t f1 = (m & 1) ? alpha1 : (ext_t::one() - alpha1);
        const ext_t f2 = (m & 2) ? alpha2 : (ext_t::one() - alpha2);
        const ext_t f3 = (m & 4) ? alpha3 : (ext_t::one() - alpha3);
        const ext_t f4 = (m & 8) ? alpha4 : (ext_t::one() - alpha4);
        s_W[m] = (f4 * f3) * (f2 * f1);
    }
    if (eqMid64 != nullptr && threadIdx.x < 64) {
        s_eq_mid[threadIdx.x] = ext_t::load(eqMid64, threadIdx.x);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int q4 = lane & 3;
    const int sub = lane >> 2; // 0..7

    ext_t evalAcc = ext_t::zero();
    ext_t evalAccB = ext_t::zero();

    const size_t totalIters = inputJaggedMle.denseData.height >> 4; // height / 16 (32 elems each)
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    const size_t outEnd = totalIters << 1;

    const uint4* __restrict__ base4Ptr =
        reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base);

    uint32_t curCol = NO_COL;
    size_t curStartIdx = 0;
    size_t curColEnd = 0;
    ext_t curEqZColScaled = ext_t::zero();
    size_t curHi = ~0ull;
    ext_t curColHi = ext_t::zero();

    for (size_t base = globalWarp * 16; base < totalIters; base += totalWarps * 16) {
        const size_t last_i = min(base + 15, totalIters - 1);
        const size_t outBase = base << 1;
        bool warpFast = false;
        if (numCols > 0u) {
            const uint32_t pairFirst = static_cast<uint32_t>(base << 4);
            const uint32_t pairLast = static_cast<uint32_t>((last_i << 4) + 15);
            if (curCol == NO_COL || pairFirst >= curColEnd) {
                const uint32_t u =
                    upper_bound_u32(inputJaggedMle.startIndices, numCols + 1u, pairFirst);
                curCol = (u > 0u) ? (u - 1u) : 0u;
                curStartIdx = inputJaggedMle.startIndices[curCol];
                curColEnd = inputJaggedMle.startIndices[curCol + 1u];
                curEqZColScaled =
                    ext_t::load(inputJaggedMle.denseData.eqZCol, curCol) * scale1234;
                curHi = ~0ull;
            }
            warpFast = (pairLast < curColEnd);
        }

        // Step 1: 4 lanes cooperatively compute each of 32 consecutive p_vals in 4 coalesced groups of 8.
        {
            const ext_t w0 = s_W[(q4 << 2) + 0];
            const ext_t w1 = s_W[(q4 << 2) + 1];
            const ext_t w2 = s_W[(q4 << 2) + 2];
            const ext_t w3 = s_W[(q4 << 2) + 3];
#pragma unroll
            for (int g = 0; g < 4; g++) {
                const size_t gOutBase = outBase + (g << 3);
                const size_t outIdxP = gOutBase + sub;
                ext_t acc = ext_t::zero();
                if (outIdxP < outEnd) {
                    const uint4 val4 = base4Ptr[(gOutBase << 2) + lane];
                    acc = dot4_ext_felt(w0, w1, w2, w3, val4);
                }
                acc += shflDownExtJs(acc, 2);
                acc += shflDownExtJs(acc, 1);
                if (q4 == 0 && outIdxP < outEnd) {
                    s_p[warp][(g << 3) + sub] = acc;
                }
            }
        }
        __syncwarp();

        // Step 2: All 32 lanes compute 32 consecutive q_vals and write output_p & output_q coalesced.
        const size_t outIdx = outBase + lane;
        const bool activeOut = (outIdx < outEnd);
        ext_t my_p = ext_t::zero();
        ext_t my_q = ext_t::zero();
        if (activeOut) {
            my_p = s_p[warp][lane];
            if (warpFast && eqMid64 != nullptr && ((curStartIdx & 7u) == 0u)) {
                const size_t r16 = outIdx - (curStartIdx >> 3);
                const size_t hi = r16 >> 6;
                if (hi != curHi) {
                    curHi = hi;
                    curColHi = curEqZColScaled * load_eq_hi_factored(eqHi, hi);
                }
                my_q = curColHi * s_eq_mid[r16 & 63u];
            } else if (warpFast && eqZRow4 != nullptr && ((curStartIdx & 7u) == 0u)) {
                const size_t r16 = outIdx - (curStartIdx >> 3);
                my_q = ext_t::load(inputJaggedMle.denseData.eqZCol, curCol) *
                       ext_t::load(eqZRow4, r16);
            } else {
                ext_t q_acc = ext_t::zero();
                const size_t pairBase = outIdx << 3;
#pragma unroll 1
                for (int u = 0; u < 8; u++) {
                    const uint32_t colIdx = inputJaggedMle.colIndex[pairBase + u];
                    const size_t rb = (pairBase + u - inputJaggedMle.startIndices[colIdx]) << 1;
                    const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                    const ext_t r0 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb);
                    const ext_t r1 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 1);
                    q_acc += eqZCol * (s_W[2 * u] * r0 + s_W[2 * u + 1] * r1);
                }
                my_q = q_acc;
            }
            ext_t::store(output_p, outIdx, my_p);
            ext_t::store(output_q, outIdx, my_q);
        }

        // Step 3: Accumulate round-5 (or rounds 5 & 6 when TWO_ROUND) evaluations in registers.
        if constexpr (TWO_ROUND) {
            accumulateTwoRoundLookahead(my_p, my_q, static_cast<uint32_t>(lane), evalAcc, evalAccB);
        } else {
            const ext_t p_other = shflXorExtJs(my_p, 1);
            const ext_t q_other = shflXorExtJs(my_q, 1);
            if (activeOut) {
                if ((lane & 1) == 0) {
                    evalAcc += my_q * my_p;
                } else {
                    evalAcc += (my_q + q_other) * (my_p + p_other);
                }
            }
        }
    }

    if constexpr (TWO_ROUND) {
        evalAcc += shflDownExtJs(evalAcc, 16);
        evalAcc += shflDownExtJs(evalAcc, 8);
        evalAcc += shflDownExtJs(evalAcc, 4);
        evalAccB += shflDownExtJs(evalAccB, 16);
        evalAccB += shflDownExtJs(evalAccB, 8);
        evalAccB += shflDownExtJs(evalAccB, 4);
        __syncthreads();
        if (lane < 4) {
            s_p[warp][lane] = evalAcc;
            s_p[warp][4 + lane] = evalAccB;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            const int slot = threadIdx.x;
            ext_t total = s_p[0][slot];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                total += s_p[w][slot];
            }
            ext_t::store(evaluations, static_cast<size_t>(slot) * gridDim.x + blockIdx.x, total);
        }
    } else {
        __shared__ ext_t s_red0[8];
        __shared__ ext_t s_red1[8];
        // Reduce even lanes to lane 0 (evalZero) and odd lanes to lane 1 (evalHalf).
        evalAcc += shflDownExtJs(evalAcc, 16);
        evalAcc += shflDownExtJs(evalAcc, 8);
        evalAcc += shflDownExtJs(evalAcc, 4);
        evalAcc += shflDownExtJs(evalAcc, 2);
        if (lane == 0) {
            s_red0[warp] = evalAcc;
        }
        if (lane == 1) {
            s_red1[warp] = evalAcc;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            ext_t tz = s_red0[0], th = s_red1[0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                tz += s_red0[w];
                th += s_red1[w];
            }
            ext_t::store(evaluations, blockIdx.x, tz);
            ext_t::store(evaluations, gridDim.x + blockIdx.x, th);
        }
    }
}

// Folds the first two sumcheck challenges in one pass, materializing the (p, q) pair at a
// quarter of the dense size (instead of half after one fold), and accumulates the round-3
// univariate evaluations from the folded values while they are still in registers.
__global__ void jaggedTwoRoundFixAndSum(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    ext_t* __restrict__ output_p,
    ext_t* __restrict__ output_q,
    ext_t alpha1,
    ext_t alpha2) {

    const ext_t oneMinusA1 = ext_t::one() - alpha1;
    const ext_t oneMinusA2 = ext_t::one() - alpha2;
    const ext_t w00 = oneMinusA2 * oneMinusA1;
    const ext_t w01 = oneMinusA2 * alpha1;
    const ext_t w10 = alpha2 * oneMinusA1;
    const ext_t w11 = alpha2 * alpha1;

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();

    const size_t totalIters = inputJaggedMle.denseData.height >> 2;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < totalIters;
         i += blockDim.x * gridDim.x) {

        const uint4 b4_0 = reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base)[i << 1];
        const uint4 b4_1 =
            reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base)[(i << 1) + 1];
        felt_t f0, f1, f2, f3, f4, f5, f6, f7;
        f0.val = b4_0.x; f1.val = b4_0.y; f2.val = b4_0.z; f3.val = b4_0.w;
        f4.val = b4_1.x; f5.val = b4_1.y; f6.val = b4_1.z; f7.val = b4_1.w;

        const ext_t p0 = w00 * f0 + w01 * f1 + w10 * f2 + w11 * f3;
        const ext_t p1 = w00 * f4 + w01 * f5 + w10 * f6 + w11 * f7;

        ext_t q0, q1;
        const uint4 cols4 = reinterpret_cast<const uint4*>(inputJaggedMle.colIndex)[i];
        if (cols4.x == cols4.y && cols4.x == cols4.z && cols4.x == cols4.w) {
            const size_t colIdx = cols4.x;
            const size_t startIdx = inputJaggedMle.startIndices[colIdx];
            const size_t rowBase = ((i << 2) - startIdx) << 1;
            const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);

            const ext_t r0 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 0);
            const ext_t r1 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 1);
            const ext_t r2 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 2);
            const ext_t r3 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 3);
            const ext_t r01 = r0 + alpha1 * (r1 - r0);
            const ext_t r23 = r2 + alpha1 * (r3 - r2);
            q0 = eqZCol * (r01 + alpha2 * (r23 - r01));

            const ext_t r4 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 4);
            const ext_t r5 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 5);
            const ext_t r6 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 6);
            const ext_t r7 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 7);
            const ext_t r45 = r4 + alpha1 * (r5 - r4);
            const ext_t r67 = r6 + alpha1 * (r7 - r6);
            q1 = eqZCol * (r45 + alpha2 * (r67 - r45));
        } else {
            const uint32_t colArr[4] = {cols4.x, cols4.y, cols4.z, cols4.w};
            ext_t onceQ[4];
#pragma unroll
            for (int u = 0; u < 4; u++) {
                const size_t j = (i << 2) + u;
                const size_t colIdx = colArr[u];
                const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                const size_t rowBase = (j - startIdx) << 1;
                const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                const ext_t r0 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 0);
                const ext_t r1 = ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 1);
                onceQ[u] = eqZCol * (r0 + alpha1 * (r1 - r0));
            }
            q0 = onceQ[0] + alpha2 * (onceQ[1] - onceQ[0]);
            q1 = onceQ[2] + alpha2 * (onceQ[3] - onceQ[2]);
        }

        const size_t k0 = i << 1;
        ext_t::store(output_p, k0, p0);
        ext_t::store(output_q, k0, q0);
        ext_t::store(output_p, k0 + 1, p1);
        ext_t::store(output_q, k0 + 1, q1);

        evalZero += q0 * p0;
        evalHalf += (q0 + q1) * (p0 + p1);
    }

    // Allocate shared memory
    extern __shared__ unsigned char memory[];
    ext_t* shared = reinterpret_cast<ext_t*>(memory);

    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    ext_t evalZeroblockSum = partialBlockReduce(block, tile, evalZero, shared);
    ext_t evalHalfblockSum = partialBlockReduce(block, tile, evalHalf, shared);

    if (threadIdx.x == 0) {
        ext_t::store(evaluations, gridDim.x * blockIdx.y + blockIdx.x, evalZeroblockSum);
        ext_t::store(
            evaluations,
            gridDim.x * gridDim.y + gridDim.x * blockIdx.y + blockIdx.x,
            evalHalfblockSum);
    }
}

__global__ void paddedHadamardFixAndSum(
    const ext_t* __restrict__ base_input,
    const ext_t* __restrict__ ext_input,
    ext_t* __restrict__ base_output,
    ext_t* __restrict__ ext_output,
    ext_t alpha,
    ext_t* __restrict__ univariate_result,
    size_t inputHeight) {

    const size_t outputHeight = (inputHeight + 1) >> 1;
    const size_t halfOutputHeight = (outputHeight + 1) >> 1;
    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();

    size_t remStartPair = 0;
    if ((blockDim.x & 31u) == 0u) {
        const size_t fullWarpChunks = inputHeight >> 6;  // 64 inputs -> 32 outputs -> 16 pairs
        const uint32_t lane = threadIdx.x & 31u;
        const int dstSrcLane = static_cast<int>(((lane & 15u) << 1) | (lane >> 4));
        const size_t warpId =
            (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
        const size_t numWarps = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;

        auto loadExtLdg = [](const ext_t* __restrict__ ptr, size_t idx) -> ext_t {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr + idx));
            ext_t r;
            r.value[0].val = v.x;
            r.value[1].val = v.y;
            r.value[2].val = v.z;
            r.value[3].val = v.w;
            return r;
        };

        for (size_t chunk = warpId; chunk < fullWarpChunks; chunk += numWarps) {
            const size_t inBase = chunk << 6;
            const size_t outBase = chunk << 5;

            const ext_t ba = loadExtLdg(base_input, inBase + lane);
            const ext_t bb = loadExtLdg(base_input, inBase + 32 + lane);
            const ext_t bPeer = shflXorExtJs((lane & 1u) ? ba : bb, 1);
            const ext_t b0 = (lane & 1u) ? bPeer : ba;
            const ext_t b1 = (lane & 1u) ? bb : bPeer;
            const ext_t pRaw = b0 + alpha * (b1 - b0);
            const ext_t p = shflIdxExtJs(pRaw, dstSrcLane);
            ext_t::store(base_output, outBase + lane, p);

            const ext_t ea = loadExtLdg(ext_input, inBase + lane);
            const ext_t eb = loadExtLdg(ext_input, inBase + 32 + lane);
            const ext_t ePeer = shflXorExtJs((lane & 1u) ? ea : eb, 1);
            const ext_t e0 = (lane & 1u) ? ePeer : ea;
            const ext_t e1 = (lane & 1u) ? eb : ePeer;
            const ext_t qRaw = e0 + alpha * (e1 - e0);
            const ext_t q = shflIdxExtJs(qRaw, dstSrcLane);
            ext_t::store(ext_output, outBase + lane, q);

            // Even lanes compute pair1.p * pair1.q -> evalZero;
            // odd lanes compute (pair1.p + pair2.p) * (pair1.q + pair2.q) -> evalHalf.
            const ext_t pPeer = shflXorExtJs(p, 1);
            const ext_t qPeer = shflXorExtJs(q, 1);
            const ext_t lhs = (lane & 1u) ? (pPeer + p) : p;
            const ext_t rhs = (lane & 1u) ? (qPeer + q) : q;
            const ext_t prod = lhs * rhs;
            if (lane & 1u) {
                evalHalf += prod;
            } else {
                evalZero += prod;
            }
        }
        remStartPair = fullWarpChunks << 4;
    }

    for (size_t i = remStartPair + static_cast<size_t>(blockDim.x) * blockIdx.x + threadIdx.x;
         i < halfOutputHeight;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const size_t firstIdx = i << 1;
        const size_t secondIdx = firstIdx + 1;

        const Pair pair1 = fixLastVariableInner(base_input, ext_input, alpha, inputHeight, firstIdx);
        ext_t::store(base_output, firstIdx, pair1.p);
        ext_t::store(ext_output, firstIdx, pair1.q);

        Pair pair2;
        if (secondIdx < outputHeight) {
            pair2 = fixLastVariableInner(base_input, ext_input, alpha, inputHeight, secondIdx);
            ext_t::store(base_output, secondIdx, pair2.p);
            ext_t::store(ext_output, secondIdx, pair2.q);
        } else {
            pair2 = Pair{ext_t::zero(), ext_t::zero()};
        }

        evalZero += pair1.p * pair1.q;
        evalHalf += (pair1.p + pair2.p) * (pair1.q + pair2.q);
    }

    // Allocate shared memory
    extern __shared__ unsigned char memory[];
    ext_t* shared = reinterpret_cast<ext_t*>(memory);

    auto block = cg::this_thread_block();
    auto reduce_tile = cg::tiled_partition<32>(block);
    ext_t evalZeroblockSum = partialBlockReduce(block, reduce_tile, evalZero, shared);
    ext_t evalHalfblockSum = partialBlockReduce(block, reduce_tile, evalHalf, shared);

    if (threadIdx.x == 0) {
        ext_t::store(univariate_result, gridDim.x * blockIdx.y + blockIdx.x, evalZeroblockSum);
        ext_t::store(
            univariate_result,
            gridDim.x * gridDim.y + gridDim.x * blockIdx.y + blockIdx.x,
            evalHalfblockSum);
    }
}


// Pre-fold `eqZRow` by two consecutive sumcheck challenges `(alpha1, alpha2)`:
//   out[k] = (1-a2)(1-a1) in[4k] + (1-a2)a1 in[4k+1] + a2(1-a1) in[4k+2] + a2 a1 in[4k+3].
__global__ void jaggedFoldEqZRow2(
    const ext_t* __restrict__ eqZRowIn,
    ext_t* __restrict__ eqZRowOut,
    ext_t alpha1,
    ext_t alpha2,
    size_t outLen) {
    for (size_t k = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; k < outLen;
         k += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const size_t base = k << 2;
        const ext_t r0 = ext_t::load(eqZRowIn, base + 0);
        const ext_t r1 = ext_t::load(eqZRowIn, base + 1);
        const ext_t r2 = ext_t::load(eqZRowIn, base + 2);
        const ext_t r3 = ext_t::load(eqZRowIn, base + 3);
        const ext_t r01 = r0 + alpha1 * (r1 - r0);
        const ext_t r23 = r2 + alpha1 * (r3 - r2);
        ext_t::store(eqZRowOut, k, r01 + alpha2 * (r23 - r01));
    }
}

namespace {
constexpr uint32_t JAGGED_FUSED_MAX_ROUNDS = 32u;
constexpr uint32_t JAGGED_FUSED_HALF_STRIDE = 8192u; // supports init_len <= 16384

struct JaggedDuplexState {
    ext_t alpha0;
    ext_t alpha1;
    ext_t claim;
    sp1_duplex::PackedDuplexState ch;
};

struct JaggedFusedTailOutput {
    ext_t polys[JAGGED_FUSED_MAX_ROUNDS * 3];
    ext_t alphas[JAGGED_FUSED_MAX_ROUNDS];
    ext_t p_eval;
    ext_t q_eval;
    ext_t final_claim;
    uint32_t snapshot_len;
    uint32_t _pad;
    sp1_duplex::PackedDuplexState challenger;
};

__device__ __forceinline__ ext_t loadExtLdgJs(const ext_t* __restrict__ ptr, size_t idx) {
    const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr + idx));
    ext_t r;
    r.value[0].val = v.x;
    r.value[1].val = v.y;
    r.value[2].val = v.z;
    r.value[3].val = v.w;
    return r;
}

__device__ __forceinline__ Pair fixTwoVariablesInner(
    const ext_t* __restrict__ base_input,
    const ext_t* __restrict__ ext_input,
    ext_t alpha0,
    ext_t alpha1,
    size_t inputHeight,
    size_t outIdx) {
    const size_t baseIdx = outIdx << 2;
    const ext_t b0 = (baseIdx + 0 < inputHeight) ? loadExtLdgJs(base_input, baseIdx + 0) : ext_t::zero();
    const ext_t b1 = (baseIdx + 1 < inputHeight) ? loadExtLdgJs(base_input, baseIdx + 1) : ext_t::zero();
    const ext_t b2 = (baseIdx + 2 < inputHeight) ? loadExtLdgJs(base_input, baseIdx + 2) : ext_t::zero();
    const ext_t b3 = (baseIdx + 3 < inputHeight) ? loadExtLdgJs(base_input, baseIdx + 3) : ext_t::zero();
    const ext_t b01 = b0 + alpha0 * (b1 - b0);
    const ext_t b23 = b2 + alpha0 * (b3 - b2);
    const ext_t p = b01 + alpha1 * (b23 - b01);

    const ext_t e0 = (baseIdx + 0 < inputHeight) ? loadExtLdgJs(ext_input, baseIdx + 0) : ext_t::zero();
    const ext_t e1 = (baseIdx + 1 < inputHeight) ? loadExtLdgJs(ext_input, baseIdx + 1) : ext_t::zero();
    const ext_t e2 = (baseIdx + 2 < inputHeight) ? loadExtLdgJs(ext_input, baseIdx + 2) : ext_t::zero();
    const ext_t e3 = (baseIdx + 3 < inputHeight) ? loadExtLdgJs(ext_input, baseIdx + 3) : ext_t::zero();
    const ext_t e01 = e0 + alpha0 * (e1 - e0);
    const ext_t e23 = e2 + alpha0 * (e3 - e2);
    const ext_t q = e01 + alpha1 * (e23 - e01);
    return Pair{p, q};
}
} // namespace

// Simple 1-variable fix reading `d_state->alpha0`, used only when `log_stacking_height` lands
// on an intermediate round skipped by 2-variable folding while `cur_len > JAGGED_FUSED_MAX_LEN`.
__global__ __launch_bounds__(256, 4) void paddedHadamardFixOneDevAlpha(
    const ext_t* __restrict__ base_input,
    const ext_t* __restrict__ ext_input,
    ext_t* __restrict__ base_output,
    ext_t* __restrict__ ext_output,
    const JaggedDuplexState* __restrict__ d_state,
    size_t inputHeight) {

    const ext_t alpha = d_state->alpha0;
    const size_t outputHeight = (inputHeight + 1) >> 1;
    const size_t fullWarpChunks = inputHeight >> 6;
    const uint32_t lane = threadIdx.x & 31u;
    const int dstSrcLane = static_cast<int>(((lane & 15u) << 1) | (lane >> 4));
    const size_t warpId = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const size_t numWarps = (static_cast<size_t>(gridDim.x) * blockDim.x) >> 5;

    for (size_t chunk = warpId; chunk < fullWarpChunks; chunk += numWarps) {
        const size_t inBase = chunk << 6;
        const size_t outBase = chunk << 5;

        const ext_t ba = loadExtLdgJs(base_input, inBase + lane);
        const ext_t bb = loadExtLdgJs(base_input, inBase + 32 + lane);
        const ext_t bPeer = shflXorExtJs((lane & 1u) ? ba : bb, 1);
        const ext_t b0 = (lane & 1u) ? bPeer : ba;
        const ext_t b1 = (lane & 1u) ? bb : bPeer;
        const ext_t p = shflIdxExtJs(b0 + alpha * (b1 - b0), dstSrcLane);
        ext_t::store(base_output, outBase + lane, p);

        const ext_t ea = loadExtLdgJs(ext_input, inBase + lane);
        const ext_t eb = loadExtLdgJs(ext_input, inBase + 32 + lane);
        const ext_t ePeer = shflXorExtJs((lane & 1u) ? ea : eb, 1);
        const ext_t e0 = (lane & 1u) ? ePeer : ea;
        const ext_t e1 = (lane & 1u) ? eb : ePeer;
        const ext_t q = shflIdxExtJs(e0 + alpha * (e1 - e0), dstSrcLane);
        ext_t::store(ext_output, outBase + lane, q);
    }

    if (blockIdx.x == 0 && (threadIdx.x >> 5) == 0) {
        const size_t outIdx = (fullWarpChunks << 5) + lane;
        if (outIdx < outputHeight) {
            const Pair pr = fixLastVariableInner(base_input, ext_input, alpha, inputHeight, outIdx);
            ext_t::store(base_output, outIdx, pr.p);
            ext_t::store(ext_output, outIdx, pr.q);
        }
    }
}

// Warp-coalesced 1- or 2-variable padded Hadamard fold fused with 2-round sumcheck lookahead.
// Reads challenges from `d_state` (zero host sync) and writes 8 per-block partial sums:
//   slot 0: S0 = sum p0*q0,       slot 1: H0 = sum (p0+p1)*(q0+q1),
//   slot 2: S2 = sum p2*q2,       slot 3: H2 = sum (p2+p3)*(q2+q3),
//   slot 4: U0 = sum (p0+p2)*(q0+q2), slot 5: S1 = sum p1*q1,
//   slot 6: US = sum (p0+p1+p2+p3)*(q0+q1+q2+q3), slot 7: U1 = sum (p1+p3)*(q1+q3).
// Must be launched with blockDim.x == 256.
template <int FIX_ROUNDS>
__global__ __launch_bounds__(256, 4) void paddedHadamardFixAndTwoRoundSumDevAlpha(
    const ext_t* __restrict__ base_input,
    const ext_t* __restrict__ ext_input,
    ext_t* __restrict__ base_output,
    ext_t* __restrict__ ext_output,
    const JaggedDuplexState* __restrict__ d_state,
    uint32_t alphaSlot,
    ext_t* __restrict__ partials,
    size_t inputHeight) {

    const ext_t alpha0 = (FIX_ROUNDS == 1 && alphaSlot != 0u) ? d_state->alpha1 : d_state->alpha0;
    const ext_t alpha1 = (FIX_ROUNDS == 2) ? d_state->alpha1 : ext_t::zero();

    const size_t outputHeight =
        (FIX_ROUNDS == 1) ? ((inputHeight + 1) >> 1) : ((inputHeight + 3) >> 2);
    const size_t fullWarpChunks =
        (FIX_ROUNDS == 1) ? (inputHeight >> 6) : (inputHeight >> 7);

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const bool odd = (lane & 1u) != 0u;
    const bool b2 = (lane & 2u) != 0u;
    const int dstSrcLane = (FIX_ROUNDS == 1)
        ? static_cast<int>(((lane & 15u) << 1) | (lane >> 4))
        : static_cast<int>(((lane & 7u) << 2) | ((lane >> 4) << 1) | ((lane >> 3) & 1u));

    const size_t warpId = static_cast<size_t>(blockIdx.x) * 8 + warp;
    const size_t numWarps = static_cast<size_t>(gridDim.x) * 8;

    ext_t accA = ext_t::zero();
    ext_t accB = ext_t::zero();

    for (size_t chunk = warpId; chunk < fullWarpChunks; chunk += numWarps) {
        const size_t inBase = (FIX_ROUNDS == 1) ? (chunk << 6) : (chunk << 7);
        const size_t outBase = chunk << 5;

        ext_t p;
        if constexpr (FIX_ROUNDS == 1) {
            const ext_t ba = loadExtLdgJs(base_input, inBase + lane);
            const ext_t bb = loadExtLdgJs(base_input, inBase + 32 + lane);
            const ext_t bPeer = shflXorExtJs(odd ? ba : bb, 1);
            const ext_t b0 = odd ? bPeer : ba;
            const ext_t b1 = odd ? bb : bPeer;
            p = shflIdxExtJs(b0 + alpha0 * (b1 - b0), dstSrcLane);
        } else {
            const ext_t x0 = loadExtLdgJs(base_input, inBase + lane);
            const ext_t x1 = loadExtLdgJs(base_input, inBase + 32 + lane);
            const ext_t p01 = shflXorExtJs(odd ? x0 : x1, 1);
            const ext_t a0 = odd ? p01 : x0;
            const ext_t a1 = odd ? x1 : p01;
            const ext_t y01 = a0 + alpha0 * (a1 - a0);

            const ext_t x2 = loadExtLdgJs(base_input, inBase + 64 + lane);
            const ext_t x3 = loadExtLdgJs(base_input, inBase + 96 + lane);
            const ext_t p23 = shflXorExtJs(odd ? x2 : x3, 1);
            const ext_t b0 = odd ? p23 : x2;
            const ext_t b1 = odd ? x3 : p23;
            const ext_t y23 = b0 + alpha0 * (b1 - b0);

            const ext_t peer2 = shflXorExtJs(b2 ? y01 : y23, 2);
            const ext_t c0 = b2 ? peer2 : y01;
            const ext_t c1 = b2 ? y23 : peer2;
            p = shflIdxExtJs(c0 + alpha1 * (c1 - c0), dstSrcLane);
        }
        ext_t::store(base_output, outBase + lane, p);

        ext_t q;
        if constexpr (FIX_ROUNDS == 1) {
            const ext_t ea = loadExtLdgJs(ext_input, inBase + lane);
            const ext_t eb = loadExtLdgJs(ext_input, inBase + 32 + lane);
            const ext_t ePeer = shflXorExtJs(odd ? ea : eb, 1);
            const ext_t e0 = odd ? ePeer : ea;
            const ext_t e1 = odd ? eb : ePeer;
            q = shflIdxExtJs(e0 + alpha0 * (e1 - e0), dstSrcLane);
        } else {
            const ext_t x0 = loadExtLdgJs(ext_input, inBase + lane);
            const ext_t x1 = loadExtLdgJs(ext_input, inBase + 32 + lane);
            const ext_t p01 = shflXorExtJs(odd ? x0 : x1, 1);
            const ext_t a0 = odd ? p01 : x0;
            const ext_t a1 = odd ? x1 : p01;
            const ext_t y01 = a0 + alpha0 * (a1 - a0);

            const ext_t x2 = loadExtLdgJs(ext_input, inBase + 64 + lane);
            const ext_t x3 = loadExtLdgJs(ext_input, inBase + 96 + lane);
            const ext_t p23 = shflXorExtJs(odd ? x2 : x3, 1);
            const ext_t b0 = odd ? p23 : x2;
            const ext_t b1 = odd ? x3 : p23;
            const ext_t y23 = b0 + alpha0 * (b1 - b0);

            const ext_t peer2 = shflXorExtJs(b2 ? y01 : y23, 2);
            const ext_t c0 = b2 ? peer2 : y01;
            const ext_t c1 = b2 ? y23 : peer2;
            q = shflIdxExtJs(c0 + alpha1 * (c1 - c0), dstSrcLane);
        }
        ext_t::store(ext_output, outBase + lane, q);

        accumulateTwoRoundLookahead(p, q, lane, accA, accB);
    }

    // At most 32 output elements (8 quads) remain beyond `fullWarpChunks`.
    if (blockIdx.x == 0 && warp == 0 && (fullWarpChunks << 5) < outputHeight) {
        const size_t outIdx = (fullWarpChunks << 5) + lane;
        ext_t p = ext_t::zero();
        ext_t q = ext_t::zero();
        if (outIdx < outputHeight) {
            const Pair pr = (FIX_ROUNDS == 1)
                ? fixLastVariableInner(base_input, ext_input, alpha0, inputHeight, outIdx)
                : fixTwoVariablesInner(base_input, ext_input, alpha0, alpha1, inputHeight, outIdx);
            p = pr.p;
            q = pr.q;
            ext_t::store(base_output, outIdx, p);
            ext_t::store(ext_output, outIdx, q);
        }
        accumulateTwoRoundLookahead(p, q, lane, accA, accB);
    }

    accA += shflDownExtJs(accA, 16);
    accA += shflDownExtJs(accA, 8);
    accA += shflDownExtJs(accA, 4);
    accB += shflDownExtJs(accB, 16);
    accB += shflDownExtJs(accB, 8);
    accB += shflDownExtJs(accB, 4);

    __shared__ ext_t s_red[8][8];
    if (lane < 4u) {
        s_red[warp][lane] = accA;
        s_red[warp][4u + lane] = accB;
    }
    __syncthreads();

    if (threadIdx.x < 8u) {
        const uint32_t slot = threadIdx.x;
        ext_t total = s_red[0][slot];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            total += s_red[w][slot];
        }
        ext_t::store(partials, static_cast<size_t>(slot) * gridDim.x + blockIdx.x, total);
    }
}

// Single-block reduction + 2-round on-device KoalaBear DuplexChallenger stepper.
// Must be launched with gridDim.x == 1, blockDim.x == 256.
__global__ __launch_bounds__(256, 4) void jaggedStepTwoRoundDuplex(
    const ext_t* __restrict__ partials,
    uint32_t numBlocks,
    uint32_t roundOffset,
    JaggedDuplexState* __restrict__ d_state,
    JaggedFusedTailOutput* __restrict__ out) {

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    __shared__ ext_t s_sums[8];
    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ kb31_t s_poly_felts[12];
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_alpha0;
    __shared__ ext_t s_c0, s_c1, s_c2;

    // 8 warps reduce the 8 partial-sum slots in parallel.
    const ext_t* row = partials + static_cast<size_t>(warp) * numBlocks;
    ext_t acc = ext_t::zero();
    for (uint32_t b = lane; b < numBlocks; b += 32u) {
        acc += ext_t::load(row, b);
    }
    acc = warpReduceSumJs(acc);
    if (lane == 0u) {
        s_sums[warp] = acc;
    }
    if (tid == 0u) {
        s_ch = d_state->ch;
    }
    __syncthreads();

    if (tid < 32u) {
        kb31_t sponge_lane = (tid < 16u) ? s_ch.sponge_state[tid] : kb31_t::zero();

        // Round A: evalZero = S0 + S2, evalHalf = H0 + H2.
        if (tid == 0u) {
            const ext_t claim = d_state->claim;
            const ext_t evalZero = s_sums[0] + s_sums[2];
            const ext_t evalHalf = s_sums[1] + s_sums[3];
            const ext_t evalOne = claim - evalZero;
            const ext_t c0 = evalZero;
            const ext_t c2 = (claim + claim) - evalHalf;
            const ext_t c1 = evalOne - c0 - c2;
            s_c0 = c0;
            s_c1 = c1;
            s_c2 = c2;
            out->polys[roundOffset * 3u + 0u] = c0;
            out->polys[roundOffset * 3u + 1u] = c1;
            out->polys[roundOffset * 3u + 2u] = c2;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s_poly_felts[0 + k] = c0.value[k];
                s_poly_felts[4 + k] = c1.value[k];
                s_poly_felts[8 + k] = c2.value[k];
            }
        }
        __syncwarp();

        sp1_duplex::duplex_observe_12_and_sample_ext_fullwarp32(
            sponge_lane, s_ch, s_poly_felts, s_alpha, tid);

        // Round B: evaluate at x = alpha_a using S0, H0, U0, S1, US, U1.
        if (tid == 0u) {
            const ext_t alpha_a = s_alpha;
            s_alpha0 = alpha_a;
            out->alphas[roundOffset] = alpha_a;
            const ext_t claim_a = s_c0 + alpha_a * (s_c1 + alpha_a * s_c2);

            const ext_t one_m_x = ext_t::one() - alpha_a;
            const ext_t w0 = one_m_x * one_m_x;
            const ext_t w1 = alpha_a * one_m_x;
            const ext_t w2 = alpha_a * alpha_a;

            const ext_t S0 = s_sums[0];
            const ext_t H0 = s_sums[1];
            const ext_t U0 = s_sums[4];
            const ext_t S1 = s_sums[5];
            const ext_t US = s_sums[6];
            const ext_t U1 = s_sums[7];

            const ext_t evalZero = w0 * S0 + w1 * (H0 - S0 - S1) + w2 * S1;
            const ext_t evalHalf = w0 * U0 + w1 * (US - U0 - U1) + w2 * U1;
            const ext_t evalOne = claim_a - evalZero;
            const ext_t c0 = evalZero;
            const ext_t c2 = (claim_a + claim_a) - evalHalf;
            const ext_t c1 = evalOne - c0 - c2;
            s_c0 = c0;
            s_c1 = c1;
            s_c2 = c2;
            out->polys[(roundOffset + 1u) * 3u + 0u] = c0;
            out->polys[(roundOffset + 1u) * 3u + 1u] = c1;
            out->polys[(roundOffset + 1u) * 3u + 2u] = c2;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s_poly_felts[0 + k] = c0.value[k];
                s_poly_felts[4 + k] = c1.value[k];
                s_poly_felts[8 + k] = c2.value[k];
            }
        }
        __syncwarp();

        sp1_duplex::duplex_observe_12_and_sample_ext_fullwarp32(
            sponge_lane, s_ch, s_poly_felts, s_alpha, tid);

        if (tid < 16u) {
            s_ch.sponge_state[tid] = sponge_lane;
        }
        __syncwarp();
        if (tid == 0u) {
            const ext_t alpha_b = s_alpha;
            out->alphas[roundOffset + 1u] = alpha_b;
            d_state->alpha0 = s_alpha0;
            d_state->alpha1 = alpha_b;
            d_state->claim = s_c0 + alpha_b * (s_c1 + alpha_b * s_c2);
            d_state->ch = s_ch;
        }
    }
}

// Single-block fused jagged Hadamard sumcheck tail with on-device KoalaBear DuplexChallenger.
// Runs all remaining sumcheck rounds once `cur_len <= 16384`, snapshots `stacked_evals` at
// `snapshot_round` (if >= 0), and completes the final `fix_last_variable` in ONE launch.
// Must be launched with gridDim.x == 1, blockDim.x == 256.
__global__ void jaggedSumcheckFusedTailDuplex(
    const ext_t* __restrict__ init_p,
    const ext_t* __restrict__ init_q,
    uint32_t init_len,
    uint32_t num_rounds,
    int32_t snapshot_round,
    ext_t* __restrict__ stacked_evals_out,
    ext_t init_alpha,
    ext_t init_claim,
    sp1_duplex::PackedDuplexState init_ch,
    ext_t* __restrict__ scratch,
    JaggedFusedTailOutput* __restrict__ out) {

    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_red0[8];
    __shared__ ext_t s_red1[8];
    __shared__ kb31_t s_poly_felts[12];
    __shared__ ext_t s_c0, s_c1, s_c2;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    if (tid == 0u) {
        s_ch = init_ch;
        s_alpha = init_alpha;
        s_claim = init_claim;
        out->snapshot_len = 0u;
    }
    __syncthreads();

    kb31_t sponge_lane = kb31_t::zero();
    if (tid < 16u) {
        sponge_lane = s_ch.sponge_state[tid];
    }

    const ext_t* cur_p = init_p;
    const ext_t* cur_q = init_q;
    uint32_t cur_len = init_len;
    uint32_t toggle = 0u;

    for (uint32_t r = 0u; r < num_rounds; r++) {
        const ext_t alpha = s_alpha;
        const uint32_t out_len = (cur_len + 1u) >> 1;
        const uint32_t half_out = (out_len + 1u) >> 1;
        ext_t* nxt_p = scratch + static_cast<size_t>(toggle) * (2u * JAGGED_FUSED_HALF_STRIDE);
        ext_t* nxt_q = nxt_p + JAGGED_FUSED_HALF_STRIDE;
        const bool do_snapshot = (static_cast<int32_t>(r) == snapshot_round);

        ext_t evalZero = ext_t::zero();
        ext_t evalHalf = ext_t::zero();
        for (uint32_t i = tid; i < half_out; i += 256u) {
            const uint32_t idx0 = i << 1;
            const uint32_t idx1 = idx0 + 1u;

            const Pair pair1 = fixLastVariableInner(cur_p, cur_q, alpha, cur_len, idx0);
            ext_t::store(nxt_p, idx0, pair1.p);
            ext_t::store(nxt_q, idx0, pair1.q);
            if (do_snapshot) {
                ext_t::store(stacked_evals_out, idx0, pair1.p);
            }

            Pair pair2;
            if (idx1 < out_len) {
                pair2 = fixLastVariableInner(cur_p, cur_q, alpha, cur_len, idx1);
                ext_t::store(nxt_p, idx1, pair2.p);
                ext_t::store(nxt_q, idx1, pair2.q);
                if (do_snapshot) {
                    ext_t::store(stacked_evals_out, idx1, pair2.p);
                }
            } else {
                pair2 = Pair{ext_t::zero(), ext_t::zero()};
            }

            evalZero += pair1.p * pair1.q;
            evalHalf += (pair1.p + pair2.p) * (pair1.q + pair2.q);
        }

        const ext_t wz = warpReduceSumJs(evalZero);
        const ext_t wh = warpReduceSumJs(evalHalf);
        if (lane == 0u) {
            s_red0[warp] = wz;
            s_red1[warp] = wh;
        }
        __syncthreads();

        if (tid == 0u) {
            ext_t tz = s_red0[0];
            ext_t th = s_red1[0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                tz += s_red0[w];
                th += s_red1[w];
            }
            const ext_t claim = s_claim;
            const ext_t eval_one = claim - tz;
            const ext_t c0 = tz;
            const ext_t c2 = (claim + claim) - th;
            const ext_t c1 = eval_one - tz - c2;
            s_c0 = c0;
            s_c1 = c1;
            s_c2 = c2;
            out->polys[r * 3u + 0u] = c0;
            out->polys[r * 3u + 1u] = c1;
            out->polys[r * 3u + 2u] = c2;
            if (do_snapshot) {
                out->snapshot_len = out_len;
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s_poly_felts[0 + k] = c0.value[k];
                s_poly_felts[4 + k] = c1.value[k];
                s_poly_felts[8 + k] = c2.value[k];
            }
        }
        __syncthreads();

        if (tid < 32u) {
            sp1_duplex::duplex_observe_12_and_sample_ext_fullwarp32(
                sponge_lane, s_ch, s_poly_felts, s_alpha, tid);
            if (tid == 0u) {
                const ext_t a = s_alpha;
                out->alphas[r] = a;
                s_claim = s_c0 + a * (s_c1 + a * s_c2);
            }
        }
        __syncthreads();

        cur_p = nxt_p;
        cur_q = nxt_q;
        cur_len = out_len;
        toggle ^= 1u;
    }

    // Final fix_last_variable on the remaining length-2 (or length-1) pair.
    if (tid < 16u) {
        s_ch.sponge_state[tid] = sponge_lane;
    }
    __syncthreads();
    if (tid == 0u) {
        const Pair final_pair = fixLastVariableInner(cur_p, cur_q, s_alpha, cur_len, 0u);
        out->p_eval = final_pair.p;
        out->q_eval = final_pair.q;
        out->final_claim = s_claim;
        out->challenger = s_ch;
    }
}

// Resumes the fused tail directly from device `d_state` after 2-round lookahead steps.
// First fixes `d_state->alpha0` into `scratch[0]` (optionally snapshotting `stacked_evals`),
// then runs all `num_rounds` remaining rounds starting with `d_state->alpha1` and `d_state->claim`,
// appending polys/alphas at `round_offset`, and completes the final `fix_last_variable`.
// Must be launched with gridDim.x == 1, blockDim.x == 256.
__global__ void jaggedSumcheckFusedTailDuplexFromState(
    const ext_t* __restrict__ init_p,
    const ext_t* __restrict__ init_q,
    uint32_t init_len,
    uint32_t num_rounds,
    uint32_t round_offset,
    uint32_t prefix_snapshot,
    int32_t snapshot_round,
    ext_t* __restrict__ stacked_evals_out,
    const JaggedDuplexState* __restrict__ d_state,
    ext_t* __restrict__ scratch,
    JaggedFusedTailOutput* __restrict__ out) {

    __shared__ sp1_duplex::PackedDuplexState s_ch;
    __shared__ ext_t s_alpha0;
    __shared__ ext_t s_alpha;
    __shared__ ext_t s_claim;
    __shared__ ext_t s_red0[8];
    __shared__ ext_t s_red1[8];
    __shared__ kb31_t s_poly_felts[12];
    __shared__ ext_t s_c0, s_c1, s_c2;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    if (tid == 0u) {
        s_ch = d_state->ch;
        s_alpha0 = d_state->alpha0;
        s_alpha = d_state->alpha1;
        s_claim = d_state->claim;
        out->snapshot_len = 0u;
    }
    __syncthreads();

    // Pre-fix `d_state->alpha0` from `init_p/init_q` (<= 16384) into `scratch[0]` (<= 8192).
    const uint32_t pre_out_len = (init_len + 1u) >> 1;
    ext_t* pre_p = scratch;
    ext_t* pre_q = scratch + JAGGED_FUSED_HALF_STRIDE;
    const ext_t alpha0 = s_alpha0;
    for (uint32_t idx = tid; idx < pre_out_len; idx += 256u) {
        const Pair pr = fixLastVariableInner(init_p, init_q, alpha0, init_len, idx);
        ext_t::store(pre_p, idx, pr.p);
        ext_t::store(pre_q, idx, pr.q);
        if (prefix_snapshot != 0u) {
            ext_t::store(stacked_evals_out, idx, pr.p);
        }
    }
    if (tid == 0u && prefix_snapshot != 0u) {
        out->snapshot_len = pre_out_len;
    }
    __syncthreads();

    kb31_t sponge_lane = kb31_t::zero();
    if (tid < 16u) {
        sponge_lane = s_ch.sponge_state[tid];
    }

    const ext_t* cur_p = pre_p;
    const ext_t* cur_q = pre_q;
    uint32_t cur_len = pre_out_len;
    uint32_t toggle = 1u;

    for (uint32_t r = 0u; r < num_rounds; r++) {
        const ext_t alpha = s_alpha;
        const uint32_t out_len = (cur_len + 1u) >> 1;
        const uint32_t half_out = (out_len + 1u) >> 1;
        ext_t* nxt_p = scratch + static_cast<size_t>(toggle) * (2u * JAGGED_FUSED_HALF_STRIDE);
        ext_t* nxt_q = nxt_p + JAGGED_FUSED_HALF_STRIDE;
        const bool do_snapshot = (static_cast<int32_t>(r) == snapshot_round);

        ext_t evalZero = ext_t::zero();
        ext_t evalHalf = ext_t::zero();
        for (uint32_t i = tid; i < half_out; i += 256u) {
            const uint32_t idx0 = i << 1;
            const uint32_t idx1 = idx0 + 1u;

            const Pair pair1 = fixLastVariableInner(cur_p, cur_q, alpha, cur_len, idx0);
            ext_t::store(nxt_p, idx0, pair1.p);
            ext_t::store(nxt_q, idx0, pair1.q);
            if (do_snapshot) {
                ext_t::store(stacked_evals_out, idx0, pair1.p);
            }

            Pair pair2;
            if (idx1 < out_len) {
                pair2 = fixLastVariableInner(cur_p, cur_q, alpha, cur_len, idx1);
                ext_t::store(nxt_p, idx1, pair2.p);
                ext_t::store(nxt_q, idx1, pair2.q);
                if (do_snapshot) {
                    ext_t::store(stacked_evals_out, idx1, pair2.p);
                }
            } else {
                pair2 = Pair{ext_t::zero(), ext_t::zero()};
            }

            evalZero += pair1.p * pair1.q;
            evalHalf += (pair1.p + pair2.p) * (pair1.q + pair2.q);
        }

        const ext_t wz = warpReduceSumJs(evalZero);
        const ext_t wh = warpReduceSumJs(evalHalf);
        if (lane == 0u) {
            s_red0[warp] = wz;
            s_red1[warp] = wh;
        }
        __syncthreads();

        if (tid == 0u) {
            ext_t tz = s_red0[0];
            ext_t th = s_red1[0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                tz += s_red0[w];
                th += s_red1[w];
            }
            const ext_t claim = s_claim;
            const ext_t eval_one = claim - tz;
            const ext_t c0 = tz;
            const ext_t c2 = (claim + claim) - th;
            const ext_t c1 = eval_one - tz - c2;
            s_c0 = c0;
            s_c1 = c1;
            s_c2 = c2;
            const uint32_t out_r = round_offset + r;
            out->polys[out_r * 3u + 0u] = c0;
            out->polys[out_r * 3u + 1u] = c1;
            out->polys[out_r * 3u + 2u] = c2;
            if (do_snapshot) {
                out->snapshot_len = out_len;
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                s_poly_felts[0 + k] = c0.value[k];
                s_poly_felts[4 + k] = c1.value[k];
                s_poly_felts[8 + k] = c2.value[k];
            }
        }
        __syncthreads();

        if (tid < 32u) {
            sp1_duplex::duplex_observe_12_and_sample_ext_fullwarp32(
                sponge_lane, s_ch, s_poly_felts, s_alpha, tid);
            if (tid == 0u) {
                const ext_t a = s_alpha;
                out->alphas[round_offset + r] = a;
                s_claim = s_c0 + a * (s_c1 + a * s_c2);
            }
        }
        __syncthreads();

        cur_p = nxt_p;
        cur_q = nxt_q;
        cur_len = out_len;
        toggle ^= 1u;
    }

    // Final fix_last_variable on the remaining length-2 (or length-1) pair.
    if (tid < 16u) {
        s_ch.sponge_state[tid] = sponge_lane;
    }
    __syncthreads();
    if (tid == 0u) {
        const Pair final_pair = fixLastVariableInner(cur_p, cur_q, s_alpha, cur_len, 0u);
        out->p_eval = final_pair.p;
        out->q_eval = final_pair.q;
        out->final_claim = s_claim;
        out->challenger = s_ch;
    }
}

extern "C" void* jagged_two_round_sum_as_poly() { return (void*)jaggedTwoRoundSumAsPoly; }

extern "C" void* jagged_two_round_sum_as_poly_factored() {
    return (void*)jaggedTwoRoundSumAsPolyFactored;
}

extern "C" void* jagged_four_round_sum_as_poly_factored() {
    return (void*)jaggedFourRoundSumAsPolyFactored;
}

extern "C" void* jagged_short_blocks_after_two() { return (void*)jaggedShortBlocksAfterTwo; }

extern "C" void* jagged_two_round_fix_and_sum() { return (void*)jaggedTwoRoundFixAndSum; }

extern "C" void* jagged_two_round_sum_after_two() { return (void*)jaggedTwoRoundSumAfterTwo; }

extern "C" void* jagged_two_round_sum_after_two_factored() {
    return (void*)jaggedTwoRoundSumAfterTwoFactored;
}

extern "C" void* jagged_four_round_fix_and_sum() {
    return (void*)jaggedFourRoundFixAndSumImpl<false>;
}

extern "C" void* jagged_four_round_fix_and_two_round_sum() {
    return (void*)jaggedFourRoundFixAndSumImpl<true>;
}

extern "C" void* jagged_fold_eq_z_row_2() { return (void*)jaggedFoldEqZRow2; }

extern "C" void* jagged_sumcheck_fused_tail_duplex() {
    return (void*)jaggedSumcheckFusedTailDuplex;
}

extern "C" void* jagged_sumcheck_fused_tail_duplex_from_state() {
    return (void*)jaggedSumcheckFusedTailDuplexFromState;
}

extern "C" void* jagged_step_two_round_duplex() { return (void*)jaggedStepTwoRoundDuplex; }

extern "C" void* padded_hadamard_fix_one_dev_alpha() {
    return (void*)paddedHadamardFixOneDevAlpha;
}

extern "C" void* padded_hadamard_fix1_and_two_round_sum_dev_alpha() {
    return (void*)paddedHadamardFixAndTwoRoundSumDevAlpha<1>;
}

extern "C" void* padded_hadamard_fix2_and_two_round_sum_dev_alpha() {
    return (void*)paddedHadamardFixAndTwoRoundSumDevAlpha<2>;
}

extern "C" void* padded_hadamard_fix_and_sum() { return (void*)paddedHadamardFixAndSum; }
