#include "logup_gkr/first_layer.cuh"
#include "logup_gkr/execution.cuh"

#include "config.cuh"
#include "sum_and_reduce/reduce.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"

__global__ void logupGkrFixLastVariableFirstCircuitLayer(
    const JaggedMle<JaggedFirstGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    ext_t alpha) {

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < inputJaggedMle.denseData.height;
         i += blockDim.x * gridDim.x) {

        inputJaggedMle.fixLastVariableTwoPadding(outputJaggedMle, i, alpha);
    }
}

__global__ void fixAndSumFirstCircuitLayer(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<JaggedFirstGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda,
    ext_t alpha) {

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    const size_t inHeight = inputJaggedMle.denseData.height;
    const size_t outHeight = outputJaggedMle.denseData.height;
    const felt_t* __restrict__ inNum = inputJaggedMle.denseData.numeratorValues;
    const ext_t* __restrict__ inDen = inputJaggedMle.denseData.denominatorValues;
    ext_t* __restrict__ outLayer = outputJaggedMle.denseData.layer;
    const bool writeColIdx = (outputJaggedMle.colIndex != nullptr);

    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (inHeight >> 1);
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const size_t firstIdx = i << 1;
        const size_t colIdx = inputJaggedMle.colIndex[firstIdx];
        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
        const size_t interactionHeight = inputJaggedMle.startIndices[colIdx + 1] - startIdx;
        const size_t rowIdx0 = firstIdx - startIdx;
        const size_t outStartElems = static_cast<size_t>(outputJaggedMle.startIndices[colIdx]) << 1;
        const size_t restricted0 = outStartElems + rowIdx0;
        const size_t restricted1 = restricted0 + 1;

        const size_t inBase = firstIdx << 1;
        FirstLayerCircuitValues v00 = FirstLayerCircuitValues::load(inNum, inDen, inBase, inHeight);
        FirstLayerCircuitValues v01 =
            FirstLayerCircuitValues::load(inNum, inDen, inBase + 1, inHeight);
        CircuitValues valuesZero = FirstLayerCircuitValues::fix_last_variable(v00, v01, alpha);
        valuesZero.store(outLayer, restricted0, outHeight);

        FirstLayerCircuitValues v10 =
            FirstLayerCircuitValues::load(inNum, inDen, inBase + 2, inHeight);
        FirstLayerCircuitValues v11 =
            FirstLayerCircuitValues::load(inNum, inDen, inBase + 3, inHeight);
        CircuitValues valuesOne = FirstLayerCircuitValues::fix_last_variable(v10, v11, alpha);
        valuesOne.store(outLayer, restricted1, outHeight);

        if (writeColIdx) {
            outputJaggedMle.colIndex[restricted1 >> 1] = colIdx;
        }
        if ((interactionHeight & 3) && (rowIdx0 + 1 == interactionHeight - 1)) {
            CircuitValues pad = CircuitValues::paddingValues();
            pad.store(outLayer, restricted1 + 1, outHeight);
            pad.store(outLayer, restricted1 + 2, outHeight);
            if (writeColIdx) {
                outputJaggedMle.colIndex[(restricted1 >> 1) + 1] = colIdx;
            }
        }

        const ext_t eqInt = ext_t::load(eqInteraction, colIdx);
        const ext_t eqValueZero = ext_t::load(eqRow, rowIdx0) * eqInt;
        const ext_t eqValueOne = ext_t::load(eqRow, rowIdx0 + 1) * eqInt;
        const ext_t eqValueHalf = eqValueZero + eqValueOne;

        eqSum += eqValueHalf;

        CircuitValues valuesHalf;
        valuesHalf.numeratorZero = valuesZero.numeratorZero + valuesOne.numeratorZero;
        valuesHalf.numeratorOne = valuesZero.numeratorOne + valuesOne.numeratorOne;
        valuesHalf.denominatorZero = valuesZero.denominatorZero + valuesOne.denominatorZero;
        valuesHalf.denominatorOne = valuesZero.denominatorOne + valuesOne.denominatorOne;

        evalZero += valuesZero.sumAsPoly(lambda, eqValueZero);
        evalHalf += valuesHalf.sumAsPoly(lambda, eqValueHalf);
    }

    // Single-sync 3-way block reduction across 8 warps (blockDim.x == 256).
    __shared__ ext_t s_red[3][8];
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    evalZero = cg::reduce(tile, evalZero, cg::plus<ext_t>());
    evalHalf = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
    eqSum = cg::reduce(tile, eqSum, cg::plus<ext_t>());
    if (tile.thread_rank() == 0) {
        const uint32_t w = tile.meta_group_rank();
        s_red[0][w] = evalZero;
        s_red[1][w] = evalHalf;
        s_red[2][w] = eqSum;
    }
    __syncthreads();
    if (threadIdx.x < 3) {
        const uint32_t k = threadIdx.x;
        ext_t sum = s_red[k][0];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            sum += s_red[k][w];
        }
        ext_t::store(univariate_result, k * gridDim.x + blockIdx.x, sum);
    }
}

__global__ void logupGkrSumAsPolyFirstCircuitLayer(
    ext_t* __restrict__ result,
    const JaggedMle<JaggedFirstGkrLayer> inputJaggedMle,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    felt_t* inputNumerator = inputJaggedMle.denseData.numeratorValues;
    ext_t* inputDenominator = inputJaggedMle.denseData.denominatorValues;
    uint32_t* colIndex = inputJaggedMle.colIndex;
    uint32_t* startIndices = inputJaggedMle.startIndices;
    size_t height = inputJaggedMle.denseData.height;

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        size_t colIdx = colIndex[i];
        size_t startIdx = startIndices[colIdx];
        size_t rowIdx = i - startIdx;

        size_t eqRowZeroIdx = rowIdx << 1;
        size_t eqRowOneIdx = eqRowZeroIdx + 1;

        ext_t eqInteractionValue = ext_t::load(eqInteraction, colIdx);
        ext_t eqRowZeroValue = ext_t::load(eqRow, eqRowZeroIdx);
        ext_t eqRowOneValue = ext_t::load(eqRow, eqRowOneIdx);

        ext_t eqValueZero = eqRowZeroValue * eqInteractionValue;
        ext_t eqValueOne = eqRowOneValue * eqInteractionValue;
        ext_t eqValueHalf = eqValueZero + eqValueOne;

        eqSum += eqValueHalf;

        size_t zeroIdx = i << 1;
        size_t oneIdx = zeroIdx + 1;

        FirstLayerCircuitValues valuesZero =
            FirstLayerCircuitValues::load(inputNumerator, inputDenominator, zeroIdx, height);
        FirstLayerCircuitValues valuesOne =
            FirstLayerCircuitValues::load(inputNumerator, inputDenominator, oneIdx, height);

        // Compute the values at the point 1 /2 (times a factor of 2)
        FirstLayerCircuitValues valuesHalf;
        valuesHalf.numeratorZero = valuesZero.numeratorZero + valuesOne.numeratorZero;
        valuesHalf.numeratorOne = valuesZero.numeratorOne + valuesOne.numeratorOne;
        valuesHalf.denominatorZero = valuesZero.denominatorZero + valuesOne.denominatorZero;
        valuesHalf.denominatorOne = valuesZero.denominatorOne + valuesOne.denominatorOne;

        // Compute the sumcheck sum values and add to the running aggregate
        evalZero += valuesZero.sumAsPoly(lambda, eqValueZero);
        evalHalf += valuesHalf.sumAsPoly(lambda, eqValueHalf);
    }

    // Single-sync 3-way block reduction across 8 warps (blockDim.x == 256).
    __shared__ ext_t s_red[3][8];
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    evalZero = cg::reduce(tile, evalZero, cg::plus<ext_t>());
    evalHalf = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
    eqSum = cg::reduce(tile, eqSum, cg::plus<ext_t>());
    if (tile.thread_rank() == 0) {
        const uint32_t w = tile.meta_group_rank();
        s_red[0][w] = evalZero;
        s_red[1][w] = evalHalf;
        s_red[2][w] = eqSum;
    }
    __syncthreads();
    if (threadIdx.x < 3) {
        const uint32_t k = threadIdx.x;
        ext_t sum = s_red[k][0];
#pragma unroll
        for (int w = 1; w < 8; w++) {
            sum += s_red[k][w];
        }
        ext_t::store(result, k * gridDim.x + blockIdx.x, sum);
    }
}

__global__ void LogUpFirstLayerTransitionKernel(
    const JaggedMle<JaggedFirstGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle) {

    size_t height = inputJaggedMle.denseData.height;

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {

        circuitTransitionTwoPadding(inputJaggedMle, outputJaggedMle, i);
    }
}

extern "C" void* logup_gkr_fix_and_sum_first_layer() {
    return (void*)fixAndSumFirstCircuitLayer;
}

extern "C" void* logup_gkr_fix_last_variable_first_layer() {
    return (void*)logupGkrFixLastVariableFirstCircuitLayer;
}

extern "C" void* logup_gkr_sum_as_poly_first_layer() {
    return (void*)logupGkrSumAsPolyFirstCircuitLayer;
}

extern "C" void* logup_gkr_first_layer_transition() {
    return (void*)LogUpFirstLayerTransitionKernel;
}
