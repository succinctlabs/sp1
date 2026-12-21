// Two-round lookahead kernels for the LogUp GKR sumchecks.
//
// Both kernels iterate over QUADS: four consecutive dense elements 4q .. 4q+3 of a layer,
// i.e. the (X, Y) boolean square of the round-1 variable Y (element parity) and the
// round-2 variable X (pair parity). Column pair-heights are even (element heights are
// multiples of 4 at the leaf and `h.div_ceil(4) * 2` keeps them even all the way down),
// so a quad never straddles a column.

#include "logup_gkr/eq_smem.cuh"
#include "logup_gkr/first_layer.cuh"
#include "logup_gkr/lookahead.cuh"
#include "logup_gkr/round.cuh"
#include "sum_and_reduce/reduce.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"

#include "config.cuh"

static __device__ __forceinline__ CircuitValues
loadLayerValues(const JaggedGkrLayer& denseData, size_t i) {
    return CircuitValues::load(denseData.layer, i, denseData.height);
}

static __device__ __forceinline__ FirstLayerCircuitValues
loadLayerValues(const JaggedFirstGkrLayer& denseData, size_t i) {
    return FirstLayerCircuitValues::load(
        denseData.numeratorValues,
        denseData.denominatorValues,
        i,
        denseData.height);
}

// Componentwise sum, used for the (unscaled) midpoint evaluations of the multilinear
// factors: values(1/2) * 2 = values(0) + values(1).
template <typename Values>
static __device__ __forceinline__ Values addValues(const Values& a, const Values& b) {
    Values values;
    values.numeratorZero = a.numeratorZero + b.numeratorZero;
    values.numeratorOne = a.numeratorOne + b.numeratorOne;
    values.denominatorZero = a.denominatorZero + b.denominatorZero;
    values.denominatorOne = a.denominatorOne + b.denominatorOne;
    return values;
}

// The composition of two `fix_last_variable` folds on one quad (elements
// baseIdx .. baseIdx+3), folding each component independently to keep peak
// live registers at ~12 instead of 64.
static __device__ __forceinline__ ext_t
twoRoundFoldExtPlane(const ext_t* plane, size_t baseIdx, ext_t alpha1, ext_t alpha2) {
    const ext_t lo =
        alpha1.interpolateLinear(ext_t::load(plane, baseIdx + 1u), ext_t::load(plane, baseIdx));
    const ext_t hi = alpha1.interpolateLinear(
        ext_t::load(plane, baseIdx + 3u),
        ext_t::load(plane, baseIdx + 2u));
    return alpha2.interpolateLinear(hi, lo);
}

static __device__ __forceinline__ ext_t
twoRoundFoldFeltPlaneW(const felt_t* plane, size_t baseIdx, const ext_t s_w[4]) {
    uint4 q;
    if (((reinterpret_cast<uintptr_t>(plane + baseIdx)) & 15u) == 0u) {
        q = *reinterpret_cast<const uint4*>(plane + baseIdx);
    } else {
        q.x = plane[baseIdx + 0u].val;
        q.y = plane[baseIdx + 1u].val;
        q.z = plane[baseIdx + 2u].val;
        q.w = plane[baseIdx + 3u].val;
    }
    const ext_t w0 = s_w[0];
    const ext_t w1 = s_w[1];
    const ext_t w2 = s_w[2];
    const ext_t w3 = s_w[3];
    ext_t out;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        uint64_t acc;
        mul_wide(acc, q.x, w0.value[k].val);
        mad_wide(acc, q.y, w1.value[k].val, acc);
        mad_wide(acc, q.z, w2.value[k].val, acc);
        mad_wide(acc, q.w, w3.value[k].val, acc);
        out.value[k].val = ext_t::monty_reduce_lt_4mod2(acc);
    }
    return out;
}

static __device__ __forceinline__ ext_t
twoRoundFoldFeltPlane(const felt_t* plane, size_t baseIdx, ext_t alpha1, ext_t alpha2) {
    const ext_t lo =
        alpha1.interpolateLinear(felt_t::load(plane, baseIdx + 1u), felt_t::load(plane, baseIdx));
    const ext_t hi = alpha1.interpolateLinear(
        felt_t::load(plane, baseIdx + 3u),
        felt_t::load(plane, baseIdx + 2u));
    return alpha2.interpolateLinear(hi, lo);
}

static __device__ __forceinline__ ext_t
shflExt(const ext_t& v, int srcLane) {
    ext_t out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.value[c].val = __shfl_sync(0xffffffffu, v.value[c].val, srcLane);
    }
    return out;
}

static __device__ __forceinline__ ext_t
shflXorExt(const ext_t& v, int mask) {
    ext_t out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.value[c].val = __shfl_xor_sync(0xffffffffu, v.value[c].val, mask);
    }
    return out;
}

#if __CUDA_ARCH__ >= 1000
static __device__ __forceinline__ void
loadExtPairLdg256(const ext_t* __restrict__ ptr, ext_t& a, ext_t& b) {
    uint64_t q0, q1, q2, q3;
    asm("ld.global.nc.v4.b64 {%0, %1, %2, %3}, [%4];"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
        : "l"(ptr));
    a.value[0].val = static_cast<uint32_t>(q0);
    a.value[1].val = static_cast<uint32_t>(q0 >> 32);
    a.value[2].val = static_cast<uint32_t>(q1);
    a.value[3].val = static_cast<uint32_t>(q1 >> 32);
    b.value[0].val = static_cast<uint32_t>(q2);
    b.value[1].val = static_cast<uint32_t>(q2 >> 32);
    b.value[2].val = static_cast<uint32_t>(q3);
    b.value[3].val = static_cast<uint32_t>(q3 >> 32);
}
#endif

// Warp-coalesced 100%-lane-utilization zero-SMEM two-round fold for 32 contiguous quads
// (128 contiguous `ext_t` starting at `warpInBase`). On SM100+, uses 2 coalesced 1024B LDG.256
// loads (eliminating both round-1 warp shuffles); on SM89, uses 4 coalesced 512B LDG.128 loads.
static __device__ __forceinline__ ext_t twoRoundFoldExtPlaneShuffle(
    const ext_t* __restrict__ plane,
    uint32_t warpInBase,
    uint32_t lane,
    ext_t alpha1,
    ext_t alpha2) {
#if __CUDA_ARCH__ >= 1000
    // All callers pass `plane = base_alloc + k * (height << 1)` and `warpInBase = (...) << 2`,
    // so `plane + warpInBase` is guaranteed 32-byte aligned (multiple of 2 ext_t from 256B alloc).
    const ext_t* __restrict__ base = plane + warpInBase;
    ext_t v0, v1, v2, v3;
    loadExtPairLdg256(base + (lane << 1), v0, v1);
    const ext_t f1_lo = alpha1.interpolateLinear(v1, v0);
    loadExtPairLdg256(base + 64u + (lane << 1), v2, v3);
    const ext_t f1_hi = alpha1.interpolateLinear(v3, v2);
    const bool is_odd = (lane & 1u) != 0u;
    const ext_t send = is_odd ? f1_lo : f1_hi;
    const ext_t peer = shflXorExt(send, 1);
    const ext_t u0 = is_odd ? peer : f1_lo;
    const ext_t u1 = is_odd ? f1_hi : peer;
    const ext_t folded = alpha2.interpolateLinear(u1, u0);
    const int src = static_cast<int>(((lane & 15u) << 1) | (lane >> 4));
    return shflExt(folded, src);
#else
    ext_t f1_lo;
    {
        const ext_t a = ext_t::load(plane, warpInBase + lane);
        const ext_t b = ext_t::load(plane, warpInBase + 32u + lane);
        const bool is_odd = (lane & 1u) != 0u;
        const ext_t send = is_odd ? a : b;
        const ext_t peer = shflXorExt(send, 1);
        const ext_t v0 = is_odd ? peer : a;
        const ext_t v1 = is_odd ? b : peer;
        f1_lo = alpha1.interpolateLinear(v1, v0);
    }
    ext_t f1_hi;
    {
        const ext_t c = ext_t::load(plane, warpInBase + 64u + lane);
        const ext_t d = ext_t::load(plane, warpInBase + 96u + lane);
        const bool is_odd = (lane & 1u) != 0u;
        const ext_t send = is_odd ? c : d;
        const ext_t peer = shflXorExt(send, 1);
        const ext_t v0 = is_odd ? peer : c;
        const ext_t v1 = is_odd ? d : peer;
        f1_hi = alpha1.interpolateLinear(v1, v0);
    }
    const bool hi_half = (lane & 2u) != 0u;
    const ext_t send2 = hi_half ? f1_lo : f1_hi;
    const ext_t peer2 = shflXorExt(send2, 2);
    const ext_t u0 = hi_half ? peer2 : f1_lo;
    const ext_t u1 = hi_half ? f1_hi : peer2;
    const ext_t folded = alpha2.interpolateLinear(u1, u0);
    const int src = static_cast<int>(((lane & 7u) << 2) | (lane >> 3));
    return shflExt(folded, src);
#endif
}

static __device__ __forceinline__ CircuitValues twoRoundFoldQuad(
    const JaggedGkrLayer& denseData,
    size_t baseIdx,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t /*s_w*/[4]) {
    const size_t h2 = denseData.height << 1;
    CircuitValues out;
    out.numeratorZero = twoRoundFoldExtPlane(denseData.layer, baseIdx, alpha1, alpha2);
    out.numeratorOne = twoRoundFoldExtPlane(denseData.layer + h2, baseIdx, alpha1, alpha2);
    out.denominatorZero =
        twoRoundFoldExtPlane(denseData.layer + (h2 << 1), baseIdx, alpha1, alpha2);
    out.denominatorOne =
        twoRoundFoldExtPlane(denseData.layer + h2 * 3u, baseIdx, alpha1, alpha2);
    return out;
}

static __device__ __forceinline__ CircuitValues twoRoundFoldQuad(
    const JaggedFirstGkrLayer& denseData,
    size_t baseIdx,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t s_w[4]) {
    const size_t h2 = denseData.height << 1;
    CircuitValues out;
    out.numeratorZero = twoRoundFoldFeltPlaneW(denseData.numeratorValues, baseIdx, s_w);
    out.numeratorOne = twoRoundFoldFeltPlaneW(denseData.numeratorValues + h2, baseIdx, s_w);
    out.denominatorZero =
        twoRoundFoldExtPlane(denseData.denominatorValues, baseIdx, alpha1, alpha2);
    out.denominatorOne =
        twoRoundFoldExtPlane(denseData.denominatorValues + h2, baseIdx, alpha1, alpha2);
    return out;
}

static __device__ __forceinline__ CircuitValues twoRoundFoldQuadCoalesced(
    const JaggedGkrLayer& denseData,
    uint32_t warpInBase,
    uint32_t lane,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t /*s_w*/[4]) {
    const size_t h2 = denseData.height << 1;
    CircuitValues out;
    out.numeratorZero =
        twoRoundFoldExtPlaneShuffle(denseData.layer, warpInBase, lane, alpha1, alpha2);
    out.numeratorOne =
        twoRoundFoldExtPlaneShuffle(denseData.layer + h2, warpInBase, lane, alpha1, alpha2);
    out.denominatorZero =
        twoRoundFoldExtPlaneShuffle(denseData.layer + (h2 << 1), warpInBase, lane, alpha1, alpha2);
    out.denominatorOne =
        twoRoundFoldExtPlaneShuffle(denseData.layer + h2 * 3u, warpInBase, lane, alpha1, alpha2);
    return out;
}

static __device__ __forceinline__ CircuitValues twoRoundFoldQuadCoalesced(
    const JaggedFirstGkrLayer& denseData,
    uint32_t warpInBase,
    uint32_t lane,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t s_w[4]) {
    const size_t h2 = denseData.height << 1;
    const size_t myBase = static_cast<size_t>(warpInBase) + (lane << 2);
    CircuitValues out;
    out.numeratorZero = twoRoundFoldFeltPlaneW(denseData.numeratorValues, myBase, s_w);
    out.numeratorOne = twoRoundFoldFeltPlaneW(denseData.numeratorValues + h2, myBase, s_w);
    out.denominatorZero =
        twoRoundFoldExtPlaneShuffle(denseData.denominatorValues, warpInBase, lane, alpha1, alpha2);
    out.denominatorOne = twoRoundFoldExtPlaneShuffle(
        denseData.denominatorValues + h2, warpInBase, lane, alpha1, alpha2);
    return out;
}

static __device__ __forceinline__ void
initTwoRoundFeltWeights(ext_t s_w[4], ext_t alpha1, ext_t alpha2) {
    const ext_t one = ext_t::one();
    const ext_t om1 = one - alpha1;
    const ext_t om2 = one - alpha2;
    s_w[0] = om1 * om2;
    s_w[1] = alpha1 * om2;
    s_w[2] = om1 * alpha2;
    s_w[3] = alpha1 * alpha2;
}

// Pre-scaled GKR values: n0_d0 = lambda * n0 + d0, n1_l = lambda * n1.
// Linearity is preserved under componentwise addition while reducing each sumAsPoly
// evaluation from 4 ext*ext muls (n0*d1, n1*d0, d0*d1, *lambda) to 2 (n0_d0*d1 + n1_l*d0).
struct ScaledGkrVal {
    ext_t n0_d0;
    ext_t n1_l;
    ext_t d0;
    ext_t d1;

    static __device__ __forceinline__ ScaledGkrVal
    loadScaled(const JaggedGkrLayer& denseData, size_t i, ext_t lambda) {
        CircuitValues v = CircuitValues::load(denseData.layer, i, denseData.height);
        ScaledGkrVal s;
        s.n0_d0 = lambda * v.numeratorZero + v.denominatorZero;
        s.n1_l = lambda * v.numeratorOne;
        s.d0 = v.denominatorZero;
        s.d1 = v.denominatorOne;
        return s;
    }

    static __device__ __forceinline__ ScaledGkrVal
    loadScaled(const JaggedFirstGkrLayer& denseData, size_t i, ext_t lambda) {
        FirstLayerCircuitValues v = FirstLayerCircuitValues::load(
            denseData.numeratorValues, denseData.denominatorValues, i, denseData.height);
        ScaledGkrVal s;
        s.n0_d0 = lambda * v.numeratorZero + v.denominatorZero;
        s.n1_l = lambda * v.numeratorOne;
        s.d0 = v.denominatorZero;
        s.d1 = v.denominatorOne;
        return s;
    }

    __device__ __forceinline__ ScaledGkrVal operator+(const ScaledGkrVal& o) const {
        return ScaledGkrVal{n0_d0 + o.n0_d0, n1_l + o.n1_l, d0 + o.d0, d1 + o.d1};
    }

    __device__ __forceinline__ ScaledGkrVal& operator+=(const ScaledGkrVal& o) {
        n0_d0 += o.n0_d0;
        n1_l += o.n1_l;
        d0 += o.d0;
        d1 += o.d1;
        return *this;
    }

    __device__ __forceinline__ ext_t eval(ext_t eqValue) const {
        return eqValue * ext_t::mul_add_pair(n0_d0, d1, n1_l, d0);
    }
};

// One pass over the layer accumulating the two-round polynomial
// h(X, Y) = sum_i eq * (lambda * (n0*d1 + n1*d0) + d0*d1) on the grid {0, 1, 1/2}^2.
// h(1, 1) is deducible from the round claim, so only 8 grid values are accumulated, in
// the order: h(0,0), h(0,1), h(0,1/2), h(1,0), h(1,1/2), h(1/2,0), h(1/2,1), h(1/2,1/2).
// Midpoint accumulators carry the unscaled sums (2^3 per half axis, 2^6 for the center);
// the host descales.
//
// Slots 8 and 9 accumulate the eq mass (eqRow * eqInteraction) of the materialized rows
// restricted to Y = 0 and Y = 1 respectively: the host needs eq[8] + eq[9] for round 1's
// padding correction and their alpha_1-interpolation for round 2's.
template <typename DenseData>
__global__ __launch_bounds__(256, 1) void logupGkrTwoRoundSumLayer(
    ext_t* __restrict__ result,
    const JaggedMle<DenseData> inputJaggedMle,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    constexpr size_t EMPTY_COL = ~static_cast<size_t>(0);
    constexpr size_t MIXED_COL = EMPTY_COL - 1u;

    __shared__ ext_t s_red[10][8];
    __shared__ ext_t s_tot[10];

    const uint32_t tid = threadIdx.x;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    const uint32_t lane = tile.thread_rank();
    const uint32_t warp = tile.meta_group_rank();

    if (tid < 10u) {
        s_tot[tid] = ext_t::zero();
    }

    ext_t acc[10];
#pragma unroll
    for (int k = 0; k < 10; k++) {
        acc[k] = ext_t::zero();
    }

    auto flush_acc = [&](size_t col) {
        if (col == EMPTY_COL) {
            return;
        }
#pragma unroll
        for (int k = 0; k < 10; k++) {
            const ext_t wsum = cg::reduce(tile, acc[k], cg::plus<ext_t>());
            if (lane == 0u) {
                s_red[k][warp] = wsum;
            }
            acc[k] = ext_t::zero();
        }
        __syncthreads();
        if (tid < 10u) {
            const ext_t scale =
                (col == MIXED_COL) ? ext_t::one() : ext_t::load(eqInteraction, col);
            ext_t bsum = s_red[tid][0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                bsum += s_red[tid][w];
            }
            s_tot[tid] += bsum * scale;
        }
        __syncthreads();
    };

    const size_t numQuads = inputJaggedMle.denseData.height >> 1;
    const size_t totalTiles = (numQuads + 255u) >> 8;
    const size_t tileStart = (static_cast<size_t>(blockIdx.x) * totalTiles) / gridDim.x;
    const size_t tileEnd = (static_cast<size_t>(blockIdx.x + 1u) * totalTiles) / gridDim.x;

    size_t curCol = EMPTY_COL;

    for (size_t t = tileStart; t < tileEnd; t++) {
        const size_t base = t << 8;
        const size_t qLimit = (base + 256u < numQuads) ? (base + 256u) : numQuads;
        const size_t colFirst = inputJaggedMle.colIndex[base << 1];
        const size_t colLast = inputJaggedMle.colIndex[(qLimit - 1u) << 1];
        const bool uniformTile = (colFirst == colLast);
        const size_t targetCol = uniformTile ? colFirst : MIXED_COL;
        if (curCol != targetCol) {
            flush_acc(curCol);
            curCol = targetCol;
        }

        const size_t q = base + tid;
        if (q < qLimit) {
            const size_t pairIdx = q << 1;
            const size_t colIdx = uniformTile ? colFirst : inputJaggedMle.colIndex[pairIdx];
            const size_t startIdx = inputJaggedMle.startIndices[colIdx];
            const size_t eqBase = ((pairIdx - startIdx) >> 1) << 2;

            ext_t e00 = ext_t::load(eqRow, eqBase);
            ext_t e01 = ext_t::load(eqRow, eqBase + 1u);
            ext_t eqInt = ext_t::one();
            if (!uniformTile) {
                eqInt = ext_t::load(eqInteraction, colIdx);
                e00 = e00 * eqInt;
                e01 = e01 * eqInt;
            }

            ScaledGkrVal v00 =
                ScaledGkrVal::loadScaled(inputJaggedMle.denseData, q << 2, lambda);
            ScaledGkrVal v01 =
                ScaledGkrVal::loadScaled(inputJaggedMle.denseData, (q << 2) + 1u, lambda);
            acc[0] += v00.eval(e00);
            acc[1] += v01.eval(e01);
            acc[2] += (v00 + v01).eval(e00 + e01);

            ext_t e10 = ext_t::load(eqRow, eqBase + 2u);
            if (!uniformTile) {
                e10 = e10 * eqInt;
            }
            ScaledGkrVal v10 =
                ScaledGkrVal::loadScaled(inputJaggedMle.denseData, (q << 2) + 2u, lambda);
            acc[3] += v10.eval(e10);
            const ext_t e00_10 = e00 + e10;
            acc[8] += e00_10;
            v00 += v10;
            acc[5] += v00.eval(e00_10);

            ext_t e11 = ext_t::load(eqRow, eqBase + 3u);
            if (!uniformTile) {
                e11 = e11 * eqInt;
            }
            ScaledGkrVal v11 =
                ScaledGkrVal::loadScaled(inputJaggedMle.denseData, (q << 2) + 3u, lambda);
            const ext_t e01_11 = e01 + e11;
            acc[9] += e01_11;
            v01 += v11;
            acc[6] += v01.eval(e01_11);

            v10 += v11;
            acc[4] += v10.eval(e10 + e11);

            v00 += v01;
            acc[7] += v00.eval(e00_10 + e01_11);
        }
    }

    flush_acc(curCol);

    if (tid < 10u) {
        ext_t::store(result, tid * gridDim.x + blockIdx.x, s_tot[tid]);
    }
}

static __device__ __forceinline__ ScaledGkrVal
scaleCircuitValues(const CircuitValues& v, ext_t lambda) {
    ScaledGkrVal s;
    s.n0_d0 = lambda * v.numeratorZero + v.denominatorZero;
    s.n1_l = lambda * v.numeratorOne;
    s.d0 = v.denominatorZero;
    s.d1 = v.denominatorOne;
    return s;
}

static __device__ __forceinline__ ScaledGkrVal
shflXorScaled(const ScaledGkrVal& v, int mask) {
    ScaledGkrVal out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.n0_d0.value[c].val = __shfl_xor_sync(0xffffffffu, v.n0_d0.value[c].val, mask);
        out.n1_l.value[c].val = __shfl_xor_sync(0xffffffffu, v.n1_l.value[c].val, mask);
        out.d0.value[c].val = __shfl_xor_sync(0xffffffffu, v.d0.value[c].val, mask);
        out.d1.value[c].val = __shfl_xor_sync(0xffffffffu, v.d1.value[c].val, mask);
    }
    return out;
}

static __device__ __forceinline__ ext_t
reduceExtStride4(ext_t v) {
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        ext_t o;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            o.value[c].val = __shfl_down_sync(0xffffffffu, v.value[c].val, off);
        }
        v += o;
    }
    return v;
}

// Evaluate all 8 two-round grid points across 4 lanes of a quad using warp shuffles
// (sub = lane & 3 holds v00, v01, v10, v11). Evaluates accA immediately after the ^1
// shuffle and computes accB one (n0_d0, d1) / (n1_l, d0) pair at a time so no 16-reg
// `peer2` or `b` struct is ever live simultaneously (~80 -> ~36 peak regs).
static __device__ __forceinline__ void accumulateTwoRoundQuadShuffle(
    const ScaledGkrVal& s,
    const ext_t& e_hi,
    uint32_t sub,
    bool valid,
    ext_t& accA,
    ext_t& accB) {
    const ScaledGkrVal s_y = s + shflXorScaled(s, 1);
    if (valid) {
        const ScaledGkrVal& a = (sub == 3u) ? s_y : s;
        accA += a.eval(e_hi);
    }
    auto combine_b_field = [&](const ext_t& f_s, const ext_t& f_sy) -> ext_t {
        const ext_t send = (sub == 1u) ? f_sy : f_s;
        const ext_t peer = shflXorExt(send, 2);
        if (sub == 0u) {
            return f_sy;
        }
        return ((sub == 3u) ? f_sy : f_s) + peer;
    };
    const ext_t b_n0_d0 = combine_b_field(s.n0_d0, s_y.n0_d0);
    const ext_t b_d1 = combine_b_field(s.d1, s_y.d1);
    const ext_t b_n1_l = combine_b_field(s.n1_l, s_y.n1_l);
    const ext_t b_d0 = combine_b_field(s.d0, s_y.d0);
    const ext_t b_prod = ext_t::mul_add_pair(b_n0_d0, b_d1, b_n1_l, b_d0);
    if (valid) {
        accB += e_hi * b_prod;
    }
}

// 4-lane-per-quad warp-shuffle SMEM-factored eq_row two-round sum kernel:
// 1 thread = 1 dense element (100% coalesced loads), 4 lanes form one quad, zero SMEM staging
// (~10.5 KiB SMEM -> 3 blocks/SM without register spills), 2 eval()/thread, 3 accumulators/thread, stride-4 warp reduce.
template <typename DenseData>
__global__ __launch_bounds__(256, 3) void logupGkrTwoRoundSumLayerEqSmem(
    ext_t* __restrict__ result,
    const JaggedMle<DenseData> inputJaggedMle,
    const ext_t* __restrict__ row_pt_ptr,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t* __restrict__ lambda_ptr) {

    constexpr uint32_t EMPTY_COL = ~0u;
    constexpr uint32_t MIXED_COL = EMPTY_COL - 1u;

    __shared__ ext_t s_eq_lo[256];
    __shared__ ext_t s_eq_mid[256];
    __shared__ ext_t s_eq_hi[64];
    __shared__ ext_t s_red[9][8];
    __shared__ ext_t s_tot[9];

    const uint32_t tid = threadIdx.x;
    build_eq_smem_tables(row_pt_ptr, eq_m, s_eq_lo, s_eq_mid, s_eq_hi, tid);
    const ext_t lambda = ext_t::load(lambda_ptr, 0);

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t sub = lane & 3u;
    const int quadHead = static_cast<int>(lane & ~3u);

    if (tid < 9u) {
        s_tot[tid] = ext_t::zero();
    }

    ext_t accA = ext_t::zero();
    ext_t accB = ext_t::zero();
    ext_t accEq = ext_t::zero();

    auto flush_acc = [&](uint32_t col) {
        if (col == EMPTY_COL) {
            return;
        }
        const ext_t wa = reduceExtStride4(accA);
        const ext_t wb = reduceExtStride4(accB);
        const ext_t we = reduceExtStride4(accEq);
        accA = ext_t::zero();
        accB = ext_t::zero();
        accEq = ext_t::zero();
        if (lane == 0u) {
            s_red[0][warp] = wa;
            s_red[2][warp] = wb;
            s_red[8][warp] = we;
        } else if (lane == 1u) {
            s_red[1][warp] = wa;
            s_red[6][warp] = wb;
        } else if (lane == 2u) {
            s_red[3][warp] = wa;
            s_red[5][warp] = wb;
        } else if (lane == 3u) {
            s_red[4][warp] = wa;
            s_red[7][warp] = wb;
        }
        __syncthreads();
        if (tid < 9u) {
            const ext_t scale =
                (col == MIXED_COL) ? ext_t::one() : ext_t::load(eqInteraction, col);
            ext_t bsum = s_red[tid][0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                bsum += s_red[tid][w];
            }
            s_tot[tid] += bsum * scale;
        }
        __syncthreads();
    };

    const uint32_t numQuads = static_cast<uint32_t>(inputJaggedMle.denseData.height >> 1);
    const uint32_t totalTiles = (numQuads + 63u) >> 6;
    const uint32_t tileStart = (blockIdx.x * totalTiles) / gridDim.x;
    const uint32_t tileEnd = ((blockIdx.x + 1u) * totalTiles) / gridDim.x;

    uint32_t curCol = EMPTY_COL;

    for (uint32_t t = tileStart; t < tileEnd; t++) {
        const uint32_t qBase = t << 6;
        const uint32_t qLimit = (qBase + 64u < numQuads) ? (qBase + 64u) : numQuads;
        const uint32_t colFirst = inputJaggedMle.colIndex[qBase << 1];
        const uint32_t colLast = inputJaggedMle.colIndex[(qLimit - 1u) << 1];
        const bool uniformTile = (colFirst == colLast);
        const uint32_t targetCol = uniformTile ? colFirst : MIXED_COL;
        if (curCol != targetCol) {
            flush_acc(curCol);
            curCol = targetCol;
        }

        const uint32_t uniformStartIdx = uniformTile ? inputJaggedMle.startIndices[colFirst] : 0u;
        const uint32_t q = qBase + (tid >> 2);
        const bool valid = (q < qLimit);

        ScaledGkrVal s{};
        ext_t e_hi = ext_t::zero();
        if (valid) {
            s = ScaledGkrVal::loadScaled(inputJaggedMle.denseData, (q << 2) | sub, lambda);
            if (sub == 0u) {
                const uint32_t pairIdx = q << 1;
                const uint32_t colIdx = uniformTile ? colFirst : inputJaggedMle.colIndex[pairIdx];
                const uint32_t startIdx =
                    uniformTile ? uniformStartIdx : inputJaggedMle.startIndices[colIdx];
                const uint32_t r = (pairIdx - startIdx) >> 1;
                e_hi = eval_eq_smem(r, eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                if (!uniformTile) {
                    e_hi = e_hi * ext_t::load(eqInteraction, colIdx);
                }
                accEq += e_hi;
            }
        }
        e_hi = shflExt(e_hi, quadHead);
        accumulateTwoRoundQuadShuffle(s, e_hi, sub, valid, accA, accB);
    }

    flush_acc(curCol);

    if (tid < 9u) {
        ext_t::store(result, tid * gridDim.x + blockIdx.x, s_tot[tid]);
    }
}

static __device__ __forceinline__ ScaledGkrVal foldStoreAndScaleCoalesced(
    const JaggedGkrLayer& inData,
    JaggedGkrLayer& outData,
    uint32_t warpInBase,
    uint32_t lane,
    uint32_t elemOut,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t /*s_w*/[4],
    ext_t lambda) {
    const size_t inH2 = inData.height << 1;
    const size_t outH2 = outData.height << 1;
    ScaledGkrVal s;
    {
        const ext_t n0 =
            twoRoundFoldExtPlaneShuffle(inData.layer, warpInBase, lane, alpha1, alpha2);
        ext_t::store(outData.layer, elemOut, n0);
        s.n0_d0 = lambda * n0;
    }
    {
        const ext_t n1 =
            twoRoundFoldExtPlaneShuffle(inData.layer + inH2, warpInBase, lane, alpha1, alpha2);
        ext_t::store(outData.layer, outH2 + elemOut, n1);
        s.n1_l = lambda * n1;
    }
    {
        const ext_t d0 = twoRoundFoldExtPlaneShuffle(
            inData.layer + (inH2 << 1), warpInBase, lane, alpha1, alpha2);
        ext_t::store(outData.layer, (outH2 << 1) + elemOut, d0);
        s.n0_d0 += d0;
        s.d0 = d0;
    }
    {
        const ext_t d1 =
            twoRoundFoldExtPlaneShuffle(inData.layer + inH2 * 3u, warpInBase, lane, alpha1, alpha2);
        ext_t::store(outData.layer, outH2 * 3u + elemOut, d1);
        s.d1 = d1;
    }
    return s;
}

static __device__ __forceinline__ ScaledGkrVal foldStoreAndScaleCoalesced(
    const JaggedFirstGkrLayer& inData,
    JaggedGkrLayer& outData,
    uint32_t warpInBase,
    uint32_t lane,
    uint32_t elemOut,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t s_w[4],
    ext_t lambda) {
    const size_t inH2 = inData.height << 1;
    const size_t outH2 = outData.height << 1;
    const size_t myBase = static_cast<size_t>(warpInBase) + (lane << 2);
    ScaledGkrVal s;
    {
        const ext_t n0 = twoRoundFoldFeltPlaneW(inData.numeratorValues, myBase, s_w);
        ext_t::store(outData.layer, elemOut, n0);
        s.n0_d0 = lambda * n0;
    }
    {
        const ext_t n1 = twoRoundFoldFeltPlaneW(inData.numeratorValues + inH2, myBase, s_w);
        ext_t::store(outData.layer, outH2 + elemOut, n1);
        s.n1_l = lambda * n1;
    }
    {
        const ext_t d0 = twoRoundFoldExtPlaneShuffle(
            inData.denominatorValues, warpInBase, lane, alpha1, alpha2);
        ext_t::store(outData.layer, (outH2 << 1) + elemOut, d0);
        s.n0_d0 += d0;
        s.d0 = d0;
    }
    {
        const ext_t d1 = twoRoundFoldExtPlaneShuffle(
            inData.denominatorValues + inH2, warpInBase, lane, alpha1, alpha2);
        ext_t::store(outData.layer, outH2 * 3u + elemOut, d1);
        s.d1 = d1;
    }
    return s;
}

// Fused two-round fold (`cur_d -> cur_d - 2`) + two-round lookahead on the output layer
// (`cur_d - 2 -> cur_d - 4`). Iterates over output elements (4 lanes = 1 output quad):
// each thread folds 1 input quad (or generates padding), stores coalesced to `outputJaggedMle`,
// and runs the 2-shuffle 4-lane-per-quad two-round lookahead directly from registers.
// `outputJaggedMle.colIndex` and `outputJaggedMle.startIndices` are precomputed read-only metadata.
template <typename DenseData>
__global__ __launch_bounds__(256, 2) void logupGkrTwoRoundFixAndTwoRoundSumLayerDevAlphaEqSmem(
    ext_t* __restrict__ result,
    const JaggedMle<DenseData> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ alpha1_ptr,
    const ext_t* __restrict__ alpha2_ptr,
    const ext_t* __restrict__ row_pt_ptr,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t* __restrict__ lambda_ptr) {

    constexpr uint32_t EMPTY_COL = ~0u;
    constexpr uint32_t MIXED_COL = EMPTY_COL - 1u;

    __shared__ ext_t s_eq_lo[256];
    __shared__ ext_t s_eq_mid[256];
    __shared__ ext_t s_eq_hi[64];
    __shared__ ext_t s_red[9][8];
    __shared__ ext_t s_tot[9];
    __shared__ ext_t s_alpha[2];
    __shared__ ext_t s_w[4];

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const ext_t a1 = ext_t::load(alpha1_ptr, 0);
        const ext_t a2 = ext_t::load(alpha2_ptr, 0);
        s_alpha[0] = a1;
        s_alpha[1] = a2;
        initTwoRoundFeltWeights(s_w, a1, a2);
    }
    build_eq_smem_tables(row_pt_ptr, eq_m, s_eq_lo, s_eq_mid, s_eq_hi, tid);
    const ext_t lambda = ext_t::load(lambda_ptr, 0);

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t sub = lane & 3u;
    const int quadHead = static_cast<int>(lane & ~3u);

    if (tid < 9u) {
        s_tot[tid] = ext_t::zero();
    }

    ext_t accA = ext_t::zero();
    ext_t accB = ext_t::zero();
    ext_t accEq = ext_t::zero();

    auto flush_acc = [&](uint32_t col) {
        if (col == EMPTY_COL) {
            return;
        }
        const ext_t wa = reduceExtStride4(accA);
        const ext_t wb = reduceExtStride4(accB);
        const ext_t we = reduceExtStride4(accEq);
        accA = ext_t::zero();
        accB = ext_t::zero();
        accEq = ext_t::zero();
        if (lane == 0u) {
            s_red[0][warp] = wa;
            s_red[2][warp] = wb;
            s_red[8][warp] = we;
        } else if (lane == 1u) {
            s_red[1][warp] = wa;
            s_red[6][warp] = wb;
        } else if (lane == 2u) {
            s_red[3][warp] = wa;
            s_red[5][warp] = wb;
        } else if (lane == 3u) {
            s_red[4][warp] = wa;
            s_red[7][warp] = wb;
        }
        __syncthreads();
        if (tid < 9u) {
            const ext_t scale =
                (col == MIXED_COL) ? ext_t::one() : ext_t::load(eqInteraction, col);
            ext_t bsum = s_red[tid][0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                bsum += s_red[tid][w];
            }
            s_tot[tid] += bsum * scale;
        }
        __syncthreads();
    };

    const uint32_t outNumQuads = static_cast<uint32_t>(outputJaggedMle.denseData.height >> 1);
    const uint32_t totalTiles = (outNumQuads + 63u) >> 6;
    const uint32_t tileStart = (blockIdx.x * totalTiles) / gridDim.x;
    const uint32_t tileEnd = ((blockIdx.x + 1u) * totalTiles) / gridDim.x;

    uint32_t curCol = EMPTY_COL;

    for (uint32_t t = tileStart; t < tileEnd; t++) {
        const uint32_t qBase = t << 6;
        const uint32_t qLimit = (qBase + 64u < outNumQuads) ? (qBase + 64u) : outNumQuads;
        const uint32_t colFirst = outputJaggedMle.colIndex[qBase << 1];
        const uint32_t colLast = outputJaggedMle.colIndex[(qLimit - 1u) << 1];
        const bool uniformTile = (colFirst == colLast);
        const uint32_t targetCol = uniformTile ? colFirst : MIXED_COL;
        if (curCol != targetCol) {
            flush_acc(curCol);
            curCol = targetCol;
        }

        uint32_t uOutStartPairs = 0u;
        uint32_t uInStartPairs = 0u;
        uint32_t uRealOutElems = 0u;
        if (uniformTile) {
            uOutStartPairs = outputJaggedMle.startIndices[colFirst];
            uInStartPairs = inputJaggedMle.startIndices[colFirst];
            uRealOutElems = (inputJaggedMle.startIndices[colFirst + 1u] - uInStartPairs) >> 1;
        }

        const uint32_t q = qBase + (tid >> 2);
        const bool valid = (q < qLimit);

        ScaledGkrVal s{};
        ext_t e_hi = ext_t::zero();
        const uint32_t warpOutRow0 = ((qBase << 2) + (warp << 5)) - (uOutStartPairs << 1);
        const bool warpCoalesced = uniformTile && (qBase + (warp << 3) + 8u <= qLimit) &&
            (warpOutRow0 + 32u <= uRealOutElems);
        if (warpCoalesced) {
            const uint32_t elemOut = (q << 2) | sub;
            const uint32_t outRow = warpOutRow0 + lane;
            const uint32_t warpInBase = (uInStartPairs << 1) + (warpOutRow0 << 2);
            s = foldStoreAndScaleCoalesced(
                inputJaggedMle.denseData,
                outputJaggedMle.denseData,
                warpInBase,
                lane,
                elemOut,
                s_alpha[0],
                s_alpha[1],
                s_w,
                lambda);

            if (sub == 0u) {
                const uint32_t r = outRow >> 2;
                e_hi = eval_eq_smem(r, eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                accEq += e_hi;
            }
        } else if (valid) {
            const uint32_t elemOut = (q << 2) | sub;
            const uint32_t colIdx = uniformTile ? colFirst : outputJaggedMle.colIndex[q << 1];
            const uint32_t outStartPairs =
                uniformTile ? uOutStartPairs : outputJaggedMle.startIndices[colIdx];
            const uint32_t inStartPairs =
                uniformTile ? uInStartPairs : inputJaggedMle.startIndices[colIdx];
            const uint32_t realOutElems = uniformTile
                ? uRealOutElems
                : ((inputJaggedMle.startIndices[colIdx + 1u] - inStartPairs) >> 1);
            const uint32_t outRow = elemOut - (outStartPairs << 1);

            CircuitValues myVal;
            if (outRow < realOutElems) {
                const uint32_t inElemBase = (inStartPairs << 1) + (outRow << 2);
                myVal = twoRoundFoldQuad(
                    inputJaggedMle.denseData, inElemBase, s_alpha[0], s_alpha[1], s_w);
            } else {
                myVal = CircuitValues::paddingValues();
            }
            myVal.store(
                outputJaggedMle.denseData.layer,
                elemOut,
                outputJaggedMle.denseData.height);

            s = scaleCircuitValues(myVal, lambda);

            if (sub == 0u) {
                const uint32_t r = outRow >> 2;
                e_hi = eval_eq_smem(r, eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                if (!uniformTile) {
                    e_hi = e_hi * ext_t::load(eqInteraction, colIdx);
                }
                accEq += e_hi;
            }
        }
        e_hi = shflExt(e_hi, quadHead);
        accumulateTwoRoundQuadShuffle(s, e_hi, sub, valid, accA, accB);
    }

    flush_acc(curCol);

    if (tid < 9u) {
        ext_t::store(result, tid * gridDim.x + blockIdx.x, s_tot[tid]);
    }
}

// Folds the first two challenges in one pass with 100% active warp threads: every thread
// folds one quad and stores coalesced to `outputJaggedMle`, exchanges its folded value via
// warp shuffles (and a 1 KiB ping-pong SMEM buffer only for warp-boundary lane 31) with a
// single __syncthreads() per tile. Uses block-contiguous tiling to elide per-thread colIndex
// loads and factor `eqInteraction` out of the inner loop on uniform tiles.
template <typename DenseData, bool UseEqSmem>
static __device__ __forceinline__ void twoRoundFixAndSumLayerBody(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<DenseData>& inputJaggedMle,
    JaggedMle<JaggedGkrLayer>& outputJaggedMle,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ s_eq_lo,
    const ext_t* __restrict__ s_eq_mid,
    const ext_t* __restrict__ s_eq_hi,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    constexpr uint32_t EMPTY_COL = ~0u;
    constexpr uint32_t MIXED_COL = EMPTY_COL - 1u;

    __shared__ CircuitValues s_warp_head[2][8];
    __shared__ ext_t s_red[3][8];
    __shared__ ext_t s_tot[3];
    __shared__ ext_t s_w[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    if (tid < 3u) {
        s_tot[tid] = ext_t::zero();
    }
    if (tid == 0u) {
        initTwoRoundFeltWeights(s_w, alpha1, alpha2);
    }
    __syncthreads();

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    auto flush_acc = [&](uint32_t col) {
        if (col == EMPTY_COL) {
            return;
        }
        const ext_t wz = cg::reduce(tile, evalZero, cg::plus<ext_t>());
        const ext_t wh = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
        const ext_t we = cg::reduce(tile, eqSum, cg::plus<ext_t>());
        evalZero = ext_t::zero();
        evalHalf = ext_t::zero();
        eqSum = ext_t::zero();
        if (lane == 0u) {
            s_red[0][warp] = wz;
            s_red[1][warp] = wh;
            s_red[2][warp] = we;
        }
        __syncthreads();
        if (tid < 3u) {
            const ext_t scale =
                (col == MIXED_COL) ? ext_t::one() : ext_t::load(eqInteraction, col);
            ext_t sum = s_red[tid][0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                sum += s_red[tid][w];
            }
            s_tot[tid] += sum * scale;
        }
        __syncthreads();
    };

    const uint32_t numQuads = static_cast<uint32_t>(inputJaggedMle.denseData.height >> 1);
    const uint32_t totalTiles = (numQuads + 255u) >> 8;
    const uint32_t tileStart = (blockIdx.x * totalTiles) / gridDim.x;
    const uint32_t tileEnd = ((blockIdx.x + 1u) * totalTiles) / gridDim.x;
    const bool writeColIdx = (outputJaggedMle.colIndex != nullptr);
    uint32_t buf = 0u;
    uint32_t curCol = EMPTY_COL;

    for (uint32_t t = tileStart; t < tileEnd; t++) {
        const uint32_t base = t << 8;
        const uint32_t qLimit = (base + 256u < numQuads) ? (base + 256u) : numQuads;
        const uint32_t colFirst = inputJaggedMle.colIndex[base << 1];
        const uint32_t colLast = inputJaggedMle.colIndex[(qLimit - 1u) << 1];
        const bool uniformTile = (colFirst == colLast);

        if (uniformTile) {
            if (curCol != colFirst) {
                flush_acc(curCol);
                curCol = colFirst;
            }
        } else {
            if (curCol != MIXED_COL) {
                flush_acc(curCol);
                curCol = MIXED_COL;
            }
        }

        const uint32_t q = base + tid;
        const bool valid = (q < qLimit);
        uint32_t colIdx = colFirst;
        uint32_t quadRow = 0;
        uint32_t realQuads = 0;
        uint32_t uniformStartIdx = 0;
        CircuitValues myVal = CircuitValues::paddingValues();

        if (uniformTile) {
            const uint32_t startIdx = inputJaggedMle.startIndices[colFirst];
            uniformStartIdx = startIdx;
            const uint32_t interactionHeight = inputJaggedMle.startIndices[colFirst + 1u] - startIdx;
            if (interactionHeight & 1u) {
                __trap();
            }
            realQuads = interactionHeight >> 1;
            const uint32_t outStartElems = outputJaggedMle.startIndices[colFirst] << 1;

            const bool warpFull = (base + (warp << 5) + 32u <= qLimit);
            if (warpFull) {
                myVal = twoRoundFoldQuadCoalesced(
                    inputJaggedMle.denseData,
                    (base + (warp << 5)) << 2,
                    lane,
                    alpha1,
                    alpha2,
                    s_w);
            } else if (valid) {
                myVal = twoRoundFoldQuad(inputJaggedMle.denseData, q << 2, alpha1, alpha2, s_w);
            }
            if (valid) {
                quadRow = ((q << 1) - startIdx) >> 1;
                const uint32_t restrictedIndex = outStartElems + quadRow;

                myVal.store(
                    outputJaggedMle.denseData.layer,
                    restrictedIndex,
                    outputJaggedMle.denseData.height);

                if (writeColIdx && (quadRow & 1u)) {
                    outputJaggedMle.colIndex[restrictedIndex >> 1] = colFirst;
                }

                if (quadRow == realQuads - 1u) {
                    const uint32_t hp1 = ((interactionHeight + 3u) >> 2) << 1;
                    const uint32_t hp2 = ((hp1 + 3u) >> 2) << 1;
                    const uint32_t totalElems = hp2 << 1;
                    for (uint32_t k = realQuads; k < totalElems; k++) {
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, outStartElems + k);
                        if (writeColIdx && ((outStartElems + k) & 1u)) {
                            outputJaggedMle.colIndex[(outStartElems + k) >> 1] = colFirst;
                        }
                    }
                }
            }
        } else if (valid) {
            const uint32_t pairIdx = q << 1;
            colIdx = inputJaggedMle.colIndex[pairIdx];
            const uint32_t startIdx = inputJaggedMle.startIndices[colIdx];
            const uint32_t interactionHeight = inputJaggedMle.startIndices[colIdx + 1u] - startIdx;
            if (interactionHeight & 1u) {
                __trap();
            }

            quadRow = (pairIdx - startIdx) >> 1;
            realQuads = interactionHeight >> 1;
            const uint32_t outStartElems = outputJaggedMle.startIndices[colIdx] << 1;
            const uint32_t restrictedIndex = outStartElems + quadRow;

            myVal = twoRoundFoldQuad(inputJaggedMle.denseData, q << 2, alpha1, alpha2, s_w);
            myVal.store(
                outputJaggedMle.denseData.layer,
                restrictedIndex,
                outputJaggedMle.denseData.height);

            if (writeColIdx && (quadRow & 1u)) {
                outputJaggedMle.colIndex[restrictedIndex >> 1] = colIdx;
            }

            if (quadRow == realQuads - 1u) {
                const uint32_t hp1 = ((interactionHeight + 3u) >> 2) << 1;
                const uint32_t hp2 = ((hp1 + 3u) >> 2) << 1;
                const uint32_t totalElems = hp2 << 1;
                for (uint32_t k = realQuads; k < totalElems; k++) {
                    inputJaggedMle.denseData.pad(outputJaggedMle.denseData, outStartElems + k);
                    if (writeColIdx && ((outStartElems + k) & 1u)) {
                        outputJaggedMle.colIndex[(outStartElems + k) >> 1] = colIdx;
                    }
                }
            }
        }

        // On uniform tiles with (startIdx & 2) == 0, quadRow & 1 == lane & 1, so lane 31 is odd
        // and never reads s_warp_head — eliminating the per-tile __syncthreads() barrier.
        const bool needWarpHead = !uniformTile || ((uniformStartIdx & 2u) != 0u);
        if (needWarpHead && lane == 0u) {
            s_warp_head[buf][warp] = myVal;
        }
        CircuitValues shflNext;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            shflNext.numeratorZero.value[k].val =
                __shfl_down_sync(0xffffffffu, myVal.numeratorZero.value[k].val, 1);
            shflNext.numeratorOne.value[k].val =
                __shfl_down_sync(0xffffffffu, myVal.numeratorOne.value[k].val, 1);
            shflNext.denominatorZero.value[k].val =
                __shfl_down_sync(0xffffffffu, myVal.denominatorZero.value[k].val, 1);
            shflNext.denominatorOne.value[k].val =
                __shfl_down_sync(0xffffffffu, myVal.denominatorOne.value[k].val, 1);
        }
        if (needWarpHead) {
            __syncthreads();
        }

        if (valid && ((quadRow & 1u) == 0u)) {
            CircuitValues valuesOne;
            if (quadRow + 1u < realQuads) {
                if (lane < 31u) {
                    valuesOne = shflNext;
                } else if (tid + 1u < blockDim.x) {
                    valuesOne = s_warp_head[buf][warp + 1u];
                } else {
                    valuesOne = twoRoundFoldQuad(
                        inputJaggedMle.denseData, (q + 1u) << 2, alpha1, alpha2, s_w);
                }
            } else {
                valuesOne = CircuitValues::paddingValues();
            }

            CircuitValues valuesHalf = addValues(myVal, valuesOne);
            if constexpr (UseEqSmem) {
                ext_t eqValueHalf =
                    eval_eq_smem(quadRow >> 1, eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                if (!uniformTile) {
                    eqValueHalf = eqValueHalf * ext_t::load(eqInteraction, colIdx);
                }
                eqSum += eqValueHalf;
                evalZero += myVal.sumAsPoly(lambda, eqValueHalf);
                evalHalf += valuesHalf.sumAsPoly(lambda, eqValueHalf);
            } else {
                ext_t eqValueZero = ext_t::load(eqRow, quadRow);
                ext_t eqValueOne = ext_t::load(eqRow, quadRow + 1u);
                if (!uniformTile) {
                    const ext_t eqInteractionValue = ext_t::load(eqInteraction, colIdx);
                    eqValueZero = eqValueZero * eqInteractionValue;
                    eqValueOne = eqValueOne * eqInteractionValue;
                }
                const ext_t eqValueHalf = eqValueZero + eqValueOne;

                eqSum += eqValueHalf;
                evalZero += myVal.sumAsPoly(lambda, eqValueZero);
                evalHalf += valuesHalf.sumAsPoly(lambda, eqValueHalf);
            }
        }

        if (needWarpHead) {
            buf ^= 1u;
        }
    }

    flush_acc(curCol);

    if (tid < 3u) {
        ext_t::store(univariate_result, tid * gridDim.x + blockIdx.x, s_tot[tid]);
    }
}

template <typename DenseData>
__global__ void logupGkrTwoRoundFixAndSumLayer(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<DenseData> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {
    twoRoundFixAndSumLayerBody<DenseData, false>(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha1,
        alpha2,
        eqRow,
        nullptr,
        nullptr,
        nullptr,
        0u,
        eqInteraction,
        lambda);
}

template <typename DenseData>
__global__ void logupGkrTwoRoundFixAndSumLayerDevAlpha(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<DenseData> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ alpha1_ptr,
    const ext_t* __restrict__ alpha2_ptr,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {
    const ext_t alpha1 = ext_t::load(alpha1_ptr, 0);
    const ext_t alpha2 = ext_t::load(alpha2_ptr, 0);
    twoRoundFixAndSumLayerBody<DenseData, false>(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha1,
        alpha2,
        eqRow,
        nullptr,
        nullptr,
        nullptr,
        0u,
        eqInteraction,
        lambda);
}

template <typename DenseData>
__global__ void logupGkrTwoRoundFixAndSumLayerDevAlphaEqSmem(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<DenseData> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ alpha1_ptr,
    const ext_t* __restrict__ alpha2_ptr,
    const ext_t* __restrict__ row_pt_ptr,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t* __restrict__ lambda_ptr) {
    __shared__ ext_t s_eq_lo[256];
    __shared__ ext_t s_eq_mid[256];
    __shared__ ext_t s_eq_hi[64];
    build_eq_smem_tables(row_pt_ptr, eq_m, s_eq_lo, s_eq_mid, s_eq_hi, threadIdx.x);

    const ext_t alpha1 = ext_t::load(alpha1_ptr, 0);
    const ext_t alpha2 = ext_t::load(alpha2_ptr, 0);
    const ext_t lambda = ext_t::load(lambda_ptr, 0);
    twoRoundFixAndSumLayerBody<DenseData, true>(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha1,
        alpha2,
        nullptr,
        s_eq_lo,
        s_eq_mid,
        s_eq_hi,
        eq_m,
        eqInteraction,
        lambda);
}

extern "C" void* logup_gkr_two_round_sum_circuit_layer() {
    return (void*)logupGkrTwoRoundSumLayer<JaggedGkrLayer>;
}

extern "C" void* logup_gkr_two_round_sum_first_layer() {
    return (void*)logupGkrTwoRoundSumLayer<JaggedFirstGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_sum_circuit_layer() {
    return (void*)logupGkrTwoRoundFixAndSumLayer<JaggedGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_sum_first_layer() {
    return (void*)logupGkrTwoRoundFixAndSumLayer<JaggedFirstGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_sum_circuit_layer_dev_alpha() {
    return (void*)logupGkrTwoRoundFixAndSumLayerDevAlpha<JaggedGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_sum_first_layer_dev_alpha() {
    return (void*)logupGkrTwoRoundFixAndSumLayerDevAlpha<JaggedFirstGkrLayer>;
}

extern "C" void* logup_gkr_two_round_sum_circuit_layer_eq_smem() {
    return (void*)logupGkrTwoRoundSumLayerEqSmem<JaggedGkrLayer>;
}

extern "C" void* logup_gkr_two_round_sum_first_layer_eq_smem() {
    return (void*)logupGkrTwoRoundSumLayerEqSmem<JaggedFirstGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_sum_circuit_layer_dev_alpha_eq_smem() {
    return (void*)logupGkrTwoRoundFixAndSumLayerDevAlphaEqSmem<JaggedGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_sum_first_layer_dev_alpha_eq_smem() {
    return (void*)logupGkrTwoRoundFixAndSumLayerDevAlphaEqSmem<JaggedFirstGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_two_round_sum_circuit_layer_dev_alpha_eq_smem() {
    return (void*)logupGkrTwoRoundFixAndTwoRoundSumLayerDevAlphaEqSmem<JaggedGkrLayer>;
}

extern "C" void* logup_gkr_two_round_fix_and_two_round_sum_first_layer_dev_alpha_eq_smem() {
    return (void*)logupGkrTwoRoundFixAndTwoRoundSumLayerDevAlphaEqSmem<JaggedFirstGkrLayer>;
}
