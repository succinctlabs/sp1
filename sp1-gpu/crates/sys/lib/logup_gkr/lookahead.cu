// Two-round lookahead kernels for the LogUp GKR sumchecks.
//
// Both kernels iterate over QUADS: four consecutive dense elements 4q .. 4q+3 of a layer,
// i.e. the (X, Y) boolean square of the round-1 variable Y (element parity) and the
// round-2 variable X (pair parity). Column pair-heights are even (element heights are
// multiples of 4 at the leaf and `h.div_ceil(4) * 2` keeps them even all the way down),
// so a quad never straddles a column.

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
// baseIdx .. baseIdx+3), without materializing the intermediate layer.
template <typename DenseData>
static __device__ __forceinline__ CircuitValues
twoRoundFoldQuad(const DenseData& denseData, size_t baseIdx, ext_t alpha1, ext_t alpha2) {
    auto v00 = loadLayerValues(denseData, baseIdx);
    auto v01 = loadLayerValues(denseData, baseIdx + 1);
    auto v10 = loadLayerValues(denseData, baseIdx + 2);
    auto v11 = loadLayerValues(denseData, baseIdx + 3);
    CircuitValues lo = decltype(v00)::fix_last_variable(v00, v01, alpha1);
    CircuitValues hi = decltype(v10)::fix_last_variable(v10, v11, alpha1);
    return CircuitValues::fix_last_variable(lo, hi, alpha2);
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
        return eqValue * (n0_d0 * d1 + n1_l * d0);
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
__global__ __launch_bounds__(256, 2) void logupGkrTwoRoundSumLayer(
    ext_t* __restrict__ result,
    const JaggedMle<DenseData> inputJaggedMle,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    ext_t acc[10];
#pragma unroll
    for (size_t k = 0; k < 10; k++) {
        acc[k] = ext_t::zero();
    }

    const size_t numQuads = inputJaggedMle.denseData.height >> 1;
    for (size_t q = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; q < numQuads;
         q += static_cast<size_t>(blockDim.x) * gridDim.x) {

        const size_t pairIdx = q << 1;
        const size_t colIdx = inputJaggedMle.colIndex[pairIdx];
        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
        const size_t quadRow = (pairIdx - startIdx) >> 1;
        const size_t eqBase = quadRow << 2;

        const ext_t eqInt = ext_t::load(eqInteraction, colIdx);
        const ext_t e00 = ext_t::load(eqRow, eqBase) * eqInt;
        const ext_t e01 = ext_t::load(eqRow, eqBase + 1) * eqInt;

        ScaledGkrVal v00 = ScaledGkrVal::loadScaled(inputJaggedMle.denseData, q << 2, lambda);
        ScaledGkrVal v01 = ScaledGkrVal::loadScaled(inputJaggedMle.denseData, (q << 2) + 1, lambda);
        acc[0] += v00.eval(e00);
        acc[1] += v01.eval(e01);
        acc[2] += (v00 + v01).eval(e00 + e01);

        const ext_t e10 = ext_t::load(eqRow, eqBase + 2) * eqInt;
        ScaledGkrVal v10 = ScaledGkrVal::loadScaled(inputJaggedMle.denseData, (q << 2) + 2, lambda);
        acc[3] += v10.eval(e10);
        const ext_t e00_10 = e00 + e10;
        acc[8] += e00_10;
        v00 += v10; // v00 now holds (v00 + v10)
        acc[5] += v00.eval(e00_10);

        const ext_t e11 = ext_t::load(eqRow, eqBase + 3) * eqInt;
        ScaledGkrVal v11 = ScaledGkrVal::loadScaled(inputJaggedMle.denseData, (q << 2) + 3, lambda);
        const ext_t e01_11 = e01 + e11;
        acc[9] += e01_11;
        v01 += v11; // v01 now holds (v01 + v11)
        acc[6] += v01.eval(e01_11);

        v10 += v11; // v10 now holds (v10 + v11)
        acc[4] += v10.eval(e10 + e11);

        v00 += v01; // v00 now holds (v00 + v10 + v01 + v11)
        acc[7] += v00.eval(e00_10 + e01_11);
    }

    // Single-sync 10-way block reduction across the 8 warps (blockDim.x == 256).
    __shared__ ext_t s_red[10][8];
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    const uint32_t lane = tile.thread_rank();
    const uint32_t warp = tile.meta_group_rank();
#pragma unroll
    for (size_t k = 0; k < 10; k++) {
        ext_t wsum = cg::reduce(tile, acc[k], cg::plus<ext_t>());
        if (lane == 0) {
            s_red[k][warp] = wsum;
        }
    }
    __syncthreads();
    if (threadIdx.x < 10) {
        const size_t k = threadIdx.x;
        ext_t blockSum = s_red[k][0];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            blockSum += s_red[k][w];
        }
        ext_t::store(result, k * gridDim.x + blockIdx.x, blockSum);
    }
}

// Folds the first two challenges in one pass with 100% active warp threads: every thread
// folds one quad and stores coalesced to `outputJaggedMle`, exchanges its folded value via
// warp shuffles (and a 1 KiB ping-pong SMEM buffer only for warp-boundary lane 31) with a
// single __syncthreads() per iteration. If `outputJaggedMle.colIndex == nullptr`, skips
// writing `colIndex` (used when precomputed layer metadata is reused).
template <typename DenseData>
static __device__ __forceinline__ void twoRoundFixAndSumLayerBody(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<DenseData>& inputJaggedMle,
    JaggedMle<JaggedGkrLayer>& outputJaggedMle,
    ext_t alpha1,
    ext_t alpha2,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    __shared__ CircuitValues s_warp_head[2][8];
    __shared__ ext_t s_red[3][8];

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    const size_t numQuads = inputJaggedMle.denseData.height >> 1;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const bool writeColIdx = (outputJaggedMle.colIndex != nullptr);
    uint32_t buf = 0u;

    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < numQuads;
         base += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const size_t q = base + tid;
        bool valid = (q < numQuads);
        size_t colIdx = 0;
        size_t quadRow = 0;
        size_t realQuads = 0;
        CircuitValues myVal = CircuitValues::paddingValues();

        if (valid) {
            const size_t pairIdx = q << 1;
            colIdx = inputJaggedMle.colIndex[pairIdx];
            const size_t startIdx = inputJaggedMle.startIndices[colIdx];
            const size_t interactionHeight = inputJaggedMle.startIndices[colIdx + 1] - startIdx;

            if (interactionHeight & 1) {
                __trap();
            }

            quadRow = (pairIdx - startIdx) >> 1;
            realQuads = interactionHeight >> 1;
            const size_t outStartElems = static_cast<size_t>(outputJaggedMle.startIndices[colIdx]) << 1;
            const size_t restrictedIndex = outStartElems + quadRow;

            myVal = twoRoundFoldQuad(inputJaggedMle.denseData, q << 2, alpha1, alpha2);
            myVal.store(
                outputJaggedMle.denseData.layer,
                restrictedIndex,
                outputJaggedMle.denseData.height);

            if (writeColIdx && (quadRow & 1)) {
                outputJaggedMle.colIndex[restrictedIndex >> 1] = colIdx;
            }

            if (quadRow == realQuads - 1) {
                const size_t hp1 = ((interactionHeight + 3) >> 2) << 1;
                const size_t hp2 = ((hp1 + 3) >> 2) << 1;
                const size_t totalElems = hp2 << 1;
                for (size_t t = realQuads; t < totalElems; t++) {
                    inputJaggedMle.denseData.pad(outputJaggedMle.denseData, outStartElems + t);
                    if (writeColIdx && ((outStartElems + t) & 1)) {
                        outputJaggedMle.colIndex[(outStartElems + t) >> 1] = colIdx;
                    }
                }
            }
        }

        if (lane == 0u) {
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
        __syncthreads();

        if (valid && ((quadRow & 1) == 0)) {
            CircuitValues valuesOne;
            if (quadRow + 1 < realQuads) {
                if (lane < 31u) {
                    valuesOne = shflNext;
                } else if (tid + 1 < blockDim.x) {
                    valuesOne = s_warp_head[buf][warp + 1];
                } else {
                    valuesOne =
                        twoRoundFoldQuad(inputJaggedMle.denseData, (q + 1) << 2, alpha1, alpha2);
                }
            } else {
                valuesOne = CircuitValues::paddingValues();
            }

            const ext_t eqInteractionValue = ext_t::load(eqInteraction, colIdx);
            const ext_t eqValueZero = ext_t::load(eqRow, quadRow) * eqInteractionValue;
            const ext_t eqValueOne = ext_t::load(eqRow, quadRow + 1) * eqInteractionValue;
            const ext_t eqValueHalf = eqValueZero + eqValueOne;

            eqSum += eqValueHalf;

            CircuitValues valuesHalf = addValues(myVal, valuesOne);
            evalZero += myVal.sumAsPoly(lambda, eqValueZero);
            evalHalf += valuesHalf.sumAsPoly(lambda, eqValueHalf);
        }

        buf ^= 1u;
    }

    // Single-sync 3-way block reduction.
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    evalZero = cg::reduce(tile, evalZero, cg::plus<ext_t>());
    evalHalf = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
    eqSum = cg::reduce(tile, eqSum, cg::plus<ext_t>());
    if (lane == 0u) {
        s_red[0][warp] = evalZero;
        s_red[1][warp] = evalHalf;
        s_red[2][warp] = eqSum;
    }
    __syncthreads();

    if (threadIdx.x < 3u) {
        const uint32_t k = threadIdx.x;
        ext_t sum = s_red[k][0];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            sum += s_red[k][w];
        }
        ext_t::store(univariate_result, k * gridDim.x + blockIdx.x, sum);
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
    twoRoundFixAndSumLayerBody(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha1,
        alpha2,
        eqRow,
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
    twoRoundFixAndSumLayerBody(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha1,
        alpha2,
        eqRow,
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
