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
        const ext_t e0h = e00 + e01;

        auto v00 = loadLayerValues(inputJaggedMle.denseData, q << 2);
        auto v01 = loadLayerValues(inputJaggedMle.denseData, (q << 2) + 1);
        acc[0] += v00.sumAsPoly(lambda, e00);
        acc[1] += v01.sumAsPoly(lambda, e01);
        auto v0h = addValues(v00, v01);
        acc[2] += v0h.sumAsPoly(lambda, e0h);

        const ext_t e10 = ext_t::load(eqRow, eqBase + 2) * eqInt;
        auto v10 = loadLayerValues(inputJaggedMle.denseData, (q << 2) + 2);
        acc[3] += v10.sumAsPoly(lambda, e10);
        acc[5] += addValues(v00, v10).sumAsPoly(lambda, e00 + e10);
        acc[8] += e00 + e10;
        // v00 and e00 are now dead.

        const ext_t e11 = ext_t::load(eqRow, eqBase + 3) * eqInt;
        auto v11 = loadLayerValues(inputJaggedMle.denseData, (q << 2) + 3);
        acc[6] += addValues(v01, v11).sumAsPoly(lambda, e01 + e11);
        acc[9] += e01 + e11;
        // v01 and e01 are now dead.

        auto v1h = addValues(v10, v11);
        const ext_t e1h = e10 + e11;
        acc[4] += v1h.sumAsPoly(lambda, e1h);
        acc[7] += addValues(v0h, v1h).sumAsPoly(lambda, e0h + e1h);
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
// 16 KiB shared memory so even-quadRow threads read their odd-quadRow neighbor in 1 cycle
// for the round-3 sumcheck accumulation. If `outputJaggedMle.colIndex == nullptr`, skips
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

    __shared__ CircuitValues s_vals[256];

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    const size_t numQuads = inputJaggedMle.denseData.height >> 1;
    const uint32_t tid = threadIdx.x;
    const bool writeColIdx = (outputJaggedMle.colIndex != nullptr);

    for (size_t base = static_cast<size_t>(blockIdx.x) * blockDim.x; base < numQuads;
         base += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const size_t q = base + tid;
        bool valid = (q < numQuads);
        size_t colIdx = 0;
        size_t quadRow = 0;
        size_t realQuads = 0;
        CircuitValues myVal;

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
            s_vals[tid] = myVal;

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

        __syncthreads();

        if (valid && ((quadRow & 1) == 0)) {
            CircuitValues valuesOne;
            if (quadRow + 1 < realQuads) {
                if (tid + 1 < blockDim.x) {
                    valuesOne = s_vals[tid + 1];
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

        __syncthreads();
    }

    // Single-sync 3-way block reduction reusing s_vals (16 KiB >= 3 * 8 * 16 B).
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    evalZero = cg::reduce(tile, evalZero, cg::plus<ext_t>());
    evalHalf = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
    eqSum = cg::reduce(tile, eqSum, cg::plus<ext_t>());
    ext_t* s_red = reinterpret_cast<ext_t*>(s_vals);
    if (tile.thread_rank() == 0) {
        const uint32_t w = tile.meta_group_rank();
        s_red[w] = evalZero;
        s_red[8 + w] = evalHalf;
        s_red[16 + w] = eqSum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ext_t evalZeroblockSum = s_red[0];
        ext_t evalHalfblockSum = s_red[8];
        ext_t eqSumBlockSum = s_red[16];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            evalZeroblockSum += s_red[w];
            evalHalfblockSum += s_red[8 + w];
            eqSumBlockSum += s_red[16 + w];
        }
        ext_t::store(univariate_result, blockIdx.x, evalZeroblockSum);
        ext_t::store(univariate_result, gridDim.x + blockIdx.x, evalHalfblockSum);
        ext_t::store(univariate_result, 2 * gridDim.x + blockIdx.x, eqSumBlockSum);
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
