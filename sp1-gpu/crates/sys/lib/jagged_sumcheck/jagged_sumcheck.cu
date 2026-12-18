#include "jagged_sumcheck/jagged_sumcheck.cuh"
#include "poseidon2/duplex_challenger_warp16.cuh"
#include "sum_and_reduce/reduce.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"


#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace {
__device__ __forceinline__ ext_t warpReduceSumJs(ext_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ext_t other;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            other.value[k].val = __shfl_down_sync(0xffffffffu, v.value[k].val, offset);
        }
        v += other;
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
} // namespace


// Computes the two-round polynomial h(X, Y) = sum_i p(i, X, Y) * q(i, X, Y) on the grid
// {0, 1, 1/2}^2 in a single pass over the trace, so the host can derive both the first- and
// second-round univariate messages without a second pass. Y is the round-1 (last) variable
// selecting within a dense pair; X is the round-2 variable selecting the pair.
//
// h(1, 1) is deducible from the round claim, so only 8 grid values are accumulated, in the
// order: h(0,0), h(0,1), h(0,1/2), h(1,0), h(1,1/2), h(1/2,0), h(1/2,1), h(1/2,1/2).
// Midpoint accumulators carry the unscaled pair sums: entries 2, 4, 5, 6 hold 4*h and
// entry 7 holds 16*h; the host descales.
//
// When eqMid128 != nullptr, eqZRow[row] = eqHi[row >> 9] * eqMid128[(row >> 2) & 127] * eq2[row & 3],
// enabling zero-colIndex, zero-eqZRow DRAM reads, 4-accumulator factoring, and 4-FMA uint64_t
// accumulation (zero Montgomery reductions inside the inner loop).
//
// Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 2) void jaggedTwoRoundSumAsPoly(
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
    __shared__ ext_t s_eq_mid[128];
    __shared__ ext_t s_eq2[4];
    if (threadIdx.x < 64) {
        s_total[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
    }
    if (eqMid128 != nullptr) {
        if (threadIdx.x < 128) {
            s_eq_mid[threadIdx.x] = ext_t::load(eqMid128, threadIdx.x);
        }
        if (threadIdx.x < 4) {
            s_eq2[threadIdx.x] = ext_t::load(eq2_4, threadIdx.x);
        }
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

    // Fast factored path: zero colIndex reads, zero eqZRow reads, 4 accumulators, 4-FMA uint64_t.
    if (eqMid128 != nullptr && numCols > 0u) {
        ext_t colS[4];
        uint64_t hiAcc[4][4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            colS[k] = ext_t::zero();
#pragma unroll
            for (int c = 0; c < 4; c++) {
                hiAcc[k][c] = 0ULL;
            }
        }
        uint32_t curCol = NO_COL;
        size_t curStartIdx = 0;
        size_t curColEnd = 0;
        ext_t curEqZCol = ext_t::zero();
        uint32_t curHi = NO_COL;
        ext_t curEqHi = ext_t::zero();
        int hiCount = 0;

        auto flushHi = [&]() {
            if (hiCount > 0) {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    colS[k] += curEqHi * acc64_reduce(hiAcc[k]);
#pragma unroll
                    for (int c = 0; c < 4; c++) {
                        hiAcc[k][c] = 0ULL;
                    }
                }
                hiCount = 0;
            }
        };

        auto flushCol = [&]() {
            flushHi();
            if (curCol != NO_COL) {
                ext_t ws[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    ws[k] = warpReduceSumJs(colS[k]);
                    colS[k] = ext_t::zero();
                }
                if (lane == 0) {
                    const ext_t c0 = curEqZCol * ws[0];
                    const ext_t c1 = curEqZCol * ws[1];
                    const ext_t c2 = curEqZCol * ws[2];
                    const ext_t c3 = curEqZCol * ws[3];
                    const ext_t e0 = s_eq2[0], e1 = s_eq2[1], e2 = s_eq2[2], e3 = s_eq2[3];
                    const ext_t e01 = e0 + e1;
                    const ext_t e23 = e2 + e3;
                    const ext_t c01 = c0 + c1;
                    const ext_t c23 = c2 + c3;
                    s_total[warp][0] += c0 * e0;
                    s_total[warp][1] += c1 * e1;
                    s_total[warp][2] += c01 * e01;
                    s_total[warp][3] += c2 * e2;
                    s_total[warp][4] += c23 * e23;
                    s_total[warp][5] += (c0 + c2) * (e0 + e2);
                    s_total[warp][6] += (c1 + c3) * (e1 + e3);
                    s_total[warp][7] += (c01 + c23) * (e01 + e23);
                }
            }
        };

        for (size_t base = w_start; base < w_end; base += 32) {
            const size_t last_i = min(base + 31, w_end - 1);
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

            const size_t i = base + lane;
            const bool active = (i < w_end);
            const bool warpSameCol = (pairLast < curColEnd);

            if (warpSameCol && ((curStartIdx & 1u) == 0u)) {
                const size_t r4First = base - (curStartIdx >> 1);
                const size_t r4Last = last_i - (curStartIdx >> 1);
                const uint32_t hiFirst = static_cast<uint32_t>(r4First >> 7);
                const uint32_t hiLast = static_cast<uint32_t>(r4Last >> 7);

                if (hiFirst == hiLast) {
                    if (hiFirst != curHi || hiCount == 4) {
                        flushHi();
                        curHi = hiFirst;
                        curEqHi = load_eq_hi_factored(eqHi, hiFirst);
                    }
                    if (active) {
                        const uint32_t mid = static_cast<uint32_t>((i - (curStartIdx >> 1)) & 127u);
                        const ext_t e = s_eq_mid[mid];
                        const uint4 b4 = base4[i];
                        acc64_add_felt_ext(hiAcc[0], b4.x, e);
                        acc64_add_felt_ext(hiAcc[1], b4.y, e);
                        acc64_add_felt_ext(hiAcc[2], b4.z, e);
                        acc64_add_felt_ext(hiAcc[3], b4.w, e);
                    }
                    hiCount++;
                } else {
                    flushHi();
                    curHi = NO_COL;
                    if (active) {
                        const size_t r4 = i - (curStartIdx >> 1);
                        const ext_t eq_r = load_eq_hi_factored(eqHi, r4 >> 7) * s_eq_mid[r4 & 127u];
                        const uint4 b4 = base4[i];
                        felt_t b00, b01, b10, b11;
                        b00.val = b4.x;
                        b01.val = b4.y;
                        b10.val = b4.z;
                        b11.val = b4.w;
                        colS[0] += b00 * eq_r;
                        colS[1] += b01 * eq_r;
                        colS[2] += b10 * eq_r;
                        colS[3] += b11 * eq_r;
                    }
                }
            } else {
                // Rare boundary warp or odd startIdx: exact fallback via colIndex + eqZRow.
                ext_t t[8];
                if (active) {
                    const uint2 cols = colPairs[i];
                    ext_t q00, q01, q10, q11;
                    if (cols.x == cols.y) {
                        const size_t colIdx = cols.x;
                        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                        const size_t rowBase = ((i << 1) - startIdx) << 1;
                        const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                        q00 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 0);
                        q01 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 1);
                        q10 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 2);
                        q11 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 3);
                    } else {
                        const size_t j0 = i << 1;
                        const size_t s0 = inputJaggedMle.startIndices[cols.x];
                        const ext_t c0 = ext_t::load(inputJaggedMle.denseData.eqZCol, cols.x);
                        const size_t r0 = (j0 - s0) << 1;
                        q00 = c0 * ext_t::load(inputJaggedMle.denseData.eqZRow, r0);
                        q01 = c0 * ext_t::load(inputJaggedMle.denseData.eqZRow, r0 + 1);

                        const size_t s1 = inputJaggedMle.startIndices[cols.y];
                        const ext_t c1 = ext_t::load(inputJaggedMle.denseData.eqZCol, cols.y);
                        const size_t r1 = (j0 + 1 - s1) << 1;
                        q10 = c1 * ext_t::load(inputJaggedMle.denseData.eqZRow, r1);
                        q11 = c1 * ext_t::load(inputJaggedMle.denseData.eqZRow, r1 + 1);
                    }
                    const uint4 b4 = base4[i];
                    felt_t b00, b01, b10, b11;
                    b00.val = b4.x;
                    b01.val = b4.y;
                    b10.val = b4.z;
                    b11.val = b4.w;

                    const ext_t q0_sum = q00 + q01;
                    const ext_t q1_sum = q10 + q11;
                    t[0] = b00 * q00;
                    t[1] = b01 * q01;
                    t[2] = (b00 + b01) * q0_sum;
                    t[3] = b10 * q10;
                    t[4] = (b10 + b11) * q1_sum;
                    t[5] = (b00 + b10) * (q00 + q10);
                    t[6] = (b01 + b11) * (q01 + q11);
                    t[7] = (b00 + b01 + b10 + b11) * (q0_sum + q1_sum);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        t[k] = ext_t::zero();
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const ext_t wsum = warpReduceSumJs(t[k]);
                    if (lane == 0) {
                        s_total[warp][k] += wsum;
                    }
                }
            }
        }
        flushCol();
    } else {
        ext_t colAcc[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            colAcc[k] = ext_t::zero();
        }
        uint32_t curCol = NO_COL;
        size_t curStartIdx = 0;
        ext_t curEqZCol = ext_t::zero();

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
                ext_t t[8];
                if (active) {
                    ext_t q00, q01, q10, q11;
                    if (cols.x == cols.y) {
                        const size_t colIdx = cols.x;
                        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                        const size_t rowBase = ((i << 1) - startIdx) << 1;
                        const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                        q00 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 0);
                        q01 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 1);
                        q10 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 2);
                        q11 = eqZCol * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + 3);
                    } else {
                        const size_t j0 = i << 1;
                        const size_t s0 = inputJaggedMle.startIndices[cols.x];
                        const ext_t c0 = ext_t::load(inputJaggedMle.denseData.eqZCol, cols.x);
                        const size_t r0 = (j0 - s0) << 1;
                        q00 = c0 * ext_t::load(inputJaggedMle.denseData.eqZRow, r0);
                        q01 = c0 * ext_t::load(inputJaggedMle.denseData.eqZRow, r0 + 1);

                        const size_t s1 = inputJaggedMle.startIndices[cols.y];
                        const ext_t c1 = ext_t::load(inputJaggedMle.denseData.eqZCol, cols.y);
                        const size_t r1 = (j0 + 1 - s1) << 1;
                        q10 = c1 * ext_t::load(inputJaggedMle.denseData.eqZRow, r1);
                        q11 = c1 * ext_t::load(inputJaggedMle.denseData.eqZRow, r1 + 1);
                    }
                    const uint4 b4 = base4[i];
                    felt_t b00, b01, b10, b11;
                    b00.val = b4.x;
                    b01.val = b4.y;
                    b10.val = b4.z;
                    b11.val = b4.w;

                    const ext_t q0_sum = q00 + q01;
                    const ext_t q1_sum = q10 + q11;
                    t[0] = b00 * q00;
                    t[1] = b01 * q01;
                    t[2] = (b00 + b01) * q0_sum;
                    t[3] = b10 * q10;
                    t[4] = (b10 + b11) * q1_sum;
                    t[5] = (b00 + b10) * (q00 + q10);
                    t[6] = (b01 + b11) * (q01 + q11);
                    t[7] = (b00 + b01 + b10 + b11) * (q0_sum + q1_sum);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        t[k] = ext_t::zero();
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const ext_t wsum = warpReduceSumJs(t[k]);
                    if (lane == 0) {
                        s_total[warp][k] += wsum;
                    }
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

// Pass 2 of the 4-round direct fold: folds (alpha1, alpha2) on the fly in registers from the
// compact base trace (writing nothing to DRAM) and accumulates the 8 bivariate grid values for
// rounds 3 & 4, letting the host derive both alpha3 and alpha4 before materializing (p, q).
// Uses 4-FMA uint64_t for p[0..3], zero-colIndex warp tracking via startIndices, and factored
// SMEM eqMid64 + eqHi + eqNext2_4 (4 ext*ext accumulators instead of 8, zero eqZRow DRAM reads).
// Must be launched with blockDim.x == 256.
__global__ __launch_bounds__(256, 2) void jaggedTwoRoundSumAfterTwo(
    ext_t* evaluations,
    const JaggedMle<JaggedSumcheckData> inputJaggedMle,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t* __restrict__ eqZRow2,
    uint32_t numCols,
    const ext_t* __restrict__ eqMid64,
    const ext_t* __restrict__ eqHi,
    const ext_t* __restrict__ eqNext2_4,
    ext_t scale12) {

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
    __shared__ ext_t s_eq_mid[64];
    __shared__ ext_t s_eq2[4];
    if (threadIdx.x < 64) {
        s_total[threadIdx.x >> 3][threadIdx.x & 7] = ext_t::zero();
    }
    if (eqMid64 != nullptr) {
        if (threadIdx.x < 64) {
            s_eq_mid[threadIdx.x] = ext_t::load(eqMid64, threadIdx.x);
        }
        if (threadIdx.x < 4) {
            s_eq2[threadIdx.x] = ext_t::load(eqNext2_4, threadIdx.x);
        }
    }
    __syncthreads();

    const size_t numBlocks16 = inputJaggedMle.denseData.height >> 3; // height / 8 (16 elems each)
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    const size_t chunk = (numBlocks16 + totalWarps - 1) / totalWarps;
    const size_t w_start = min(numBlocks16, globalWarp * chunk);
    const size_t w_end = min(numBlocks16, w_start + chunk);

    const uint4* __restrict__ col4 = reinterpret_cast<const uint4*>(inputJaggedMle.colIndex);
    const uint4* __restrict__ base4 = reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base);

    if (eqMid64 != nullptr && numCols > 0u) {
        ext_t colS[4];
        ext_t hiAcc[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            colS[k] = ext_t::zero();
            hiAcc[k] = ext_t::zero();
        }
        uint32_t curCol = NO_COL;
        size_t curStartIdx = 0;
        size_t curColEnd = 0;
        ext_t curEqZCol = ext_t::zero();
        uint32_t curHi = NO_COL;
        ext_t curEqHi = ext_t::zero();
        bool hiDirty = false;

        auto flushHi = [&]() {
            if (hiDirty) {
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    colS[k] += curEqHi * hiAcc[k];
                    hiAcc[k] = ext_t::zero();
                }
                hiDirty = false;
            }
        };

        auto flushCol = [&]() {
            flushHi();
            if (curCol != NO_COL) {
                ext_t ws[4];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    ws[k] = warpReduceSumJs(colS[k]);
                    colS[k] = ext_t::zero();
                }
                if (lane == 0) {
                    const ext_t colScale = curEqZCol * scale12;
                    const ext_t c0 = colScale * ws[0];
                    const ext_t c1 = colScale * ws[1];
                    const ext_t c2 = colScale * ws[2];
                    const ext_t c3 = colScale * ws[3];
                    const ext_t e0 = s_eq2[0], e1 = s_eq2[1], e2 = s_eq2[2], e3 = s_eq2[3];
                    const ext_t e01 = e0 + e1;
                    const ext_t e23 = e2 + e3;
                    const ext_t c01 = c0 + c1;
                    const ext_t c23 = c2 + c3;
                    s_total[warp][0] += c0 * e0;
                    s_total[warp][1] += c1 * e1;
                    s_total[warp][2] += c01 * e01;
                    s_total[warp][3] += c2 * e2;
                    s_total[warp][4] += c23 * e23;
                    s_total[warp][5] += (c0 + c2) * (e0 + e2);
                    s_total[warp][6] += (c1 + c3) * (e1 + e3);
                    s_total[warp][7] += (c01 + c23) * (e01 + e23);
                }
            }
        };

        for (size_t base = w_start; base < w_end; base += 32) {
            const size_t last_i = min(base + 31, w_end - 1);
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

            const size_t i = base + lane;
            const bool active = (i < w_end);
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
                    if (active) {
                        const uint32_t mid = static_cast<uint32_t>((i - (curStartIdx >> 3)) & 63u);
                        const ext_t e = s_eq_mid[mid];
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const ext_t pk =
                                dot4_ext_felt(w00, w01, w10, w11, base4[(i << 2) + k]);
                            hiAcc[k] += pk * e;
                        }
                    }
                    hiDirty = true;
                } else {
                    flushHi();
                    curHi = NO_COL;
                    if (active) {
                        const size_t r16 = i - (curStartIdx >> 3);
                        const ext_t eq_r = load_eq_hi_factored(eqHi, r16 >> 6) * s_eq_mid[r16 & 63u];
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const ext_t pk =
                                dot4_ext_felt(w00, w01, w10, w11, base4[(i << 2) + k]);
                            colS[k] += pk * eq_r;
                        }
                    }
                }
            } else {
                ext_t t[8];
                if (active) {
                    ext_t p[4];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        p[k] = dot4_ext_felt(w00, w01, w10, w11, base4[(i << 2) + k]);
                    }
                    const uint4 c_lo = col4[i << 1];
                    const uint4 c_hi = col4[(i << 1) + 1];
                    const bool sameCol =
                        (c_lo.x == c_lo.y) && (c_lo.x == c_lo.z) && (c_lo.x == c_lo.w) &&
                        (c_lo.x == c_hi.x) && (c_lo.x == c_hi.y) && (c_lo.x == c_hi.z) &&
                        (c_lo.x == c_hi.w);

                    ext_t q[4];
                    if (sameCol) {
                        const size_t colIdx = c_lo.x;
                        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                        const size_t rowBase = ((i << 3) - startIdx) << 1;
                        const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                        if (eqZRow2 != nullptr && (rowBase & 3u) == 0u) {
                            const size_t r2Base = rowBase >> 2;
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                q[k] = eqZCol * ext_t::load(eqZRow2, r2Base + k);
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const size_t rb = rowBase + (k << 2);
                                const ext_t r0 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 0);
                                const ext_t r1 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 1);
                                const ext_t r2 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 2);
                                const ext_t r3 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 3);
                                const ext_t r01 = r0 + alpha1 * (r1 - r0);
                                const ext_t r23 = r2 + alpha1 * (r3 - r2);
                                q[k] = eqZCol * (r01 + alpha2 * (r23 - r01));
                            }
                        }
                    } else {
                        const uint32_t colArr[8] = {
                            c_lo.x, c_lo.y, c_lo.z, c_lo.w, c_hi.x, c_hi.y, c_hi.z, c_hi.w};
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            ext_t onceQ[2];
#pragma unroll
                            for (int u = 0; u < 2; u++) {
                                const size_t j = (i << 3) + (k << 1) + u;
                                const size_t colIdx = colArr[(k << 1) + u];
                                const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                                const size_t rb = (j - startIdx) << 1;
                                const ext_t eqZCol =
                                    ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                                const ext_t r0 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb);
                                const ext_t r1 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 1);
                                onceQ[u] = eqZCol * (r0 + alpha1 * (r1 - r0));
                            }
                            q[k] = onceQ[0] + alpha2 * (onceQ[1] - onceQ[0]);
                        }
                    }

                    const ext_t p01 = p[0] + p[1];
                    const ext_t p23 = p[2] + p[3];
                    const ext_t q01 = q[0] + q[1];
                    const ext_t q23 = q[2] + q[3];
                    t[0] = p[0] * q[0];
                    t[1] = p[1] * q[1];
                    t[2] = p01 * q01;
                    t[3] = p[2] * q[2];
                    t[4] = p23 * q23;
                    t[5] = (p[0] + p[2]) * (q[0] + q[2]);
                    t[6] = (p[1] + p[3]) * (q[1] + q[3]);
                    t[7] = (p01 + p23) * (q01 + q23);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        t[k] = ext_t::zero();
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const ext_t wsum = warpReduceSumJs(t[k]);
                    if (lane == 0) {
                        s_total[warp][k] += wsum;
                    }
                }
            }
        }
        flushCol();
    } else {
        ext_t colAcc[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            colAcc[k] = ext_t::zero();
        }
        uint32_t curCol = NO_COL;
        size_t curStartIdx = 0;
        ext_t curEqZCol = ext_t::zero();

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
#pragma unroll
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
                ext_t t[8];
                if (active) {
                    ext_t p[4];
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        p[k] = dot4_ext_felt(w00, w01, w10, w11, base4[(i << 2) + k]);
                    }

                    ext_t q[4];
                    if (sameCol) {
                        const size_t colIdx = c_lo.x;
                        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                        const size_t rowBase = ((i << 3) - startIdx) << 1;
                        const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                        if (eqZRow2 != nullptr && (rowBase & 3u) == 0u) {
                            const size_t r2Base = rowBase >> 2;
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                q[k] = eqZCol * ext_t::load(eqZRow2, r2Base + k);
                            }
                        } else {
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const size_t rb = rowBase + (k << 2);
                                const ext_t r0 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 0);
                                const ext_t r1 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 1);
                                const ext_t r2 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 2);
                                const ext_t r3 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 3);
                                const ext_t r01 = r0 + alpha1 * (r1 - r0);
                                const ext_t r23 = r2 + alpha1 * (r3 - r2);
                                q[k] = eqZCol * (r01 + alpha2 * (r23 - r01));
                            }
                        }
                    } else {
                        const uint32_t colArr[8] = {
                            c_lo.x, c_lo.y, c_lo.z, c_lo.w, c_hi.x, c_hi.y, c_hi.z, c_hi.w};
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            ext_t onceQ[2];
#pragma unroll
                            for (int u = 0; u < 2; u++) {
                                const size_t j = (i << 3) + (k << 1) + u;
                                const size_t colIdx = colArr[(k << 1) + u];
                                const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                                const size_t rb = (j - startIdx) << 1;
                                const ext_t eqZCol =
                                    ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                                const ext_t r0 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb);
                                const ext_t r1 =
                                    ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 1);
                                onceQ[u] = eqZCol * (r0 + alpha1 * (r1 - r0));
                            }
                            q[k] = onceQ[0] + alpha2 * (onceQ[1] - onceQ[0]);
                        }
                    }

                    const ext_t p01 = p[0] + p[1];
                    const ext_t p23 = p[2] + p[3];
                    const ext_t q01 = q[0] + q[1];
                    const ext_t q23 = q[2] + q[3];
                    t[0] = p[0] * q[0];
                    t[1] = p[1] * q[1];
                    t[2] = p01 * q01;
                    t[3] = p[2] * q[2];
                    t[4] = p23 * q23;
                    t[5] = (p[0] + p[2]) * (q[0] + q[2]);
                    t[6] = (p[1] + p[3]) * (q[1] + q[3]);
                    t[7] = (p01 + p23) * (q01 + q23);
                } else {
#pragma unroll
                    for (int k = 0; k < 8; k++) {
                        t[k] = ext_t::zero();
                    }
                }
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const ext_t wsum = warpReduceSumJs(t[k]);
                    if (lane == 0) {
                        s_total[warp][k] += wsum;
                    }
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
__global__ __launch_bounds__(256, 3) void jaggedFourRoundFixAndSum(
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
    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();

    const size_t totalIters = inputJaggedMle.denseData.height >> 4; // height / 16 (32 elems each)
    const size_t totalWarps = static_cast<size_t>(gridDim.x) * 8;
    const size_t globalWarp = static_cast<size_t>(blockIdx.x) * 8 + warp;
    const size_t chunk = (totalIters + totalWarps - 1) / totalWarps;
    const size_t w_start = min(totalIters, globalWarp * chunk);
    const size_t w_end = min(totalIters, w_start + chunk);

    const uint4* __restrict__ base4Ptr =
        reinterpret_cast<const uint4*>(inputJaggedMle.denseData.base);
    const uint4* __restrict__ col4Ptr = reinterpret_cast<const uint4*>(inputJaggedMle.colIndex);

    uint32_t curCol = NO_COL;
    size_t curStartIdx = 0;
    size_t curColEnd = 0;
    ext_t curEqZCol = ext_t::zero();
    ext_t curEqZColScaled = ext_t::zero();
    size_t curHi = ~0ull;
    ext_t curColHi = ext_t::zero();

    for (size_t base = w_start; base < w_end; base += 32) {
        const size_t last_i = min(base + 31, w_end - 1);
        const size_t i = base + lane;
        const bool active = (i < w_end);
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
                curEqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, curCol);
                curEqZColScaled = curEqZCol * scale1234;
                curHi = ~0ull;
            }
            warpFast = (pairLast < curColEnd);
        }

        if (!active) {
            continue;
        }

        ext_t p_out[2], q_out[2];
#pragma unroll
        for (int t = 0; t < 2; t++) {
            const size_t outIdx = (i << 1) + t;
            const size_t base4 = outIdx << 2; // 4 uint4s = 16 felts

            ext_t p_val = ext_t::zero();
#pragma unroll
            for (int q4 = 0; q4 < 4; q4++) {
                const int m = q4 << 2;
                p_val += dot4_ext_felt(
                    s_W[m + 0], s_W[m + 1], s_W[m + 2], s_W[m + 3], base4Ptr[base4 + q4]);
            }

            ext_t q_val = ext_t::zero();
            if (warpFast && eqMid64 != nullptr && ((curStartIdx & 7u) == 0u)) {
                const size_t r16 = outIdx - (curStartIdx >> 3);
                const size_t hi = r16 >> 6;
                if (hi != curHi) {
                    curHi = hi;
                    curColHi = curEqZColScaled * load_eq_hi_factored(eqHi, hi);
                }
                q_val = curColHi * s_eq_mid[r16 & 63u];
            } else if (warpFast && eqZRow4 != nullptr && ((curStartIdx & 7u) == 0u)) {
                const size_t r16 = outIdx - (curStartIdx >> 3);
                q_val = curEqZCol * ext_t::load(eqZRow4, r16);
            } else {
                const size_t pairBase = outIdx << 3; // 8 pairs = 16 elems
                const uint4 c_lo = col4Ptr[outIdx << 1];
                const uint4 c_hi = col4Ptr[(outIdx << 1) + 1];
                const bool sameCol =
                    (c_lo.x == c_lo.y) && (c_lo.x == c_lo.z) && (c_lo.x == c_lo.w) &&
                    (c_lo.x == c_hi.x) && (c_lo.x == c_hi.y) && (c_lo.x == c_hi.z) &&
                    (c_lo.x == c_hi.w);

                if (sameCol) {
                    const size_t colIdx = c_lo.x;
                    const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                    const size_t rowBase = (pairBase - startIdx) << 1;
                    const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                    if (eqZRow4 != nullptr && (rowBase & 15u) == 0u) {
                        q_val = eqZCol * ext_t::load(eqZRow4, rowBase >> 4);
                    } else {
                        ext_t r_sum = ext_t::zero();
#pragma unroll 1
                        for (int m = 0; m < 16; m++) {
                            r_sum +=
                                s_W[m] * ext_t::load(inputJaggedMle.denseData.eqZRow, rowBase + m);
                        }
                        q_val = eqZCol * r_sum;
                    }
                } else {
                    const uint32_t colArr[8] = {
                        c_lo.x, c_lo.y, c_lo.z, c_lo.w, c_hi.x, c_hi.y, c_hi.z, c_hi.w};
#pragma unroll 1
                    for (int u = 0; u < 8; u++) {
                        const size_t colIdx = colArr[u];
                        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
                        const size_t rb = (pairBase + u - startIdx) << 1;
                        const ext_t eqZCol = ext_t::load(inputJaggedMle.denseData.eqZCol, colIdx);
                        const ext_t r0 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb);
                        const ext_t r1 = ext_t::load(inputJaggedMle.denseData.eqZRow, rb + 1);
                        q_val += eqZCol * (s_W[2 * u] * r0 + s_W[2 * u + 1] * r1);
                    }
                }
            }

            p_out[t] = p_val;
            q_out[t] = q_val;
            ext_t::store(output_p, outIdx, p_val);
            ext_t::store(output_q, outIdx, q_val);
        }

        evalZero += q_out[0] * p_out[0];
        evalHalf += (q_out[0] + q_out[1]) * (p_out[0] + p_out[1]);
    }

    __shared__ ext_t s_red0[8];
    __shared__ ext_t s_red1[8];
    const ext_t wz = warpReduceSumJs(evalZero);
    const ext_t wh = warpReduceSumJs(evalHalf);
    if (lane == 0) {
        s_red0[warp] = wz;
        s_red1[warp] = wh;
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

    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < halfOutputHeight;
         i += blockDim.x * gridDim.x) {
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
constexpr uint32_t JAGGED_FUSED_MAX_ROUNDS = 24u;
constexpr uint32_t JAGGED_FUSED_HALF_STRIDE = 8192u; // supports init_len <= 16384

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
} // namespace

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

        if (tid < 16u) {
            sp1_duplex::duplex_observe_12_and_sample_ext_warp16(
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

extern "C" void* jagged_two_round_sum_as_poly() { return (void*)jaggedTwoRoundSumAsPoly; }

extern "C" void* jagged_two_round_fix_and_sum() { return (void*)jaggedTwoRoundFixAndSum; }

extern "C" void* jagged_two_round_sum_after_two() { return (void*)jaggedTwoRoundSumAfterTwo; }

extern "C" void* jagged_four_round_fix_and_sum() { return (void*)jaggedFourRoundFixAndSum; }

extern "C" void* jagged_fold_eq_z_row_2() { return (void*)jaggedFoldEqZRow2; }

extern "C" void* jagged_sumcheck_fused_tail_duplex() {
    return (void*)jaggedSumcheckFusedTailDuplex;
}

extern "C" void* padded_hadamard_fix_and_sum() { return (void*)paddedHadamardFixAndSum; }
