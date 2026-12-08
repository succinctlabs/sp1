#include "sum_and_reduce/reduce.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"
#include "logup_gkr/round.cuh"
#include "config.cuh"

#include <cstdio>

// Race-free single-sync 3-way block reduction for blockDim.x == 256 (8 warps).
static __device__ __forceinline__ void storeBlockReduce3(
    ext_t* __restrict__ result,
    ext_t evalZero,
    ext_t evalHalf,
    ext_t eqSum) {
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

/// Currently not used.
__global__ void fixLastVariableCircuitLayer(
    ext_t* __restrict__ layer,
    const uint32_t* __restrict__ colIndex,
    const uint32_t* __restrict__ startIndices,
    ext_t alpha,
    ext_t* __restrict__ outputLayer,
    uint32_t* __restrict__ outputcolIndex,
    const uint32_t* __restrict__ nextLayerStartIndices,
    const size_t height,
    const size_t outputHeight) {

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        size_t colIdx = colIndex[i] & 0x00FFFFFF;
        size_t dimension = colIndex[i] >> 24;
        size_t currentStartIndex = startIndices[colIdx];
        size_t interactionHeight = startIndices[colIdx + 1] - currentStartIndex;
        fixLastVariableCircuitLayerInner(
            layer,
            colIdx,
            dimension,
            currentStartIndex,
            interactionHeight,
            alpha,
            outputLayer,
            outputcolIndex,
            nextLayerStartIndices,
            height,
            outputHeight,
            i);
    }
}

__global__ void sumAsPolyCircuitLayer(
    ext_t* __restrict__ result,
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    size_t height = inputJaggedMle.denseData.height;
    uint32_t* colIndex = inputJaggedMle.colIndex;
    uint32_t* startIndices = inputJaggedMle.startIndices;
    ext_t* layer = inputJaggedMle.denseData.layer;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        size_t colIdx = colIndex[i];
        size_t startIdx = startIndices[colIdx];
        SumAsPolyResult result = sumAsPolyCircuitLayerInner(
            layer,
            colIdx,
            startIdx,
            eqRow,
            eqInteraction,
            lambda,
            height,
            i);
        evalZero += result.evalZero;
        evalHalf += result.evalHalf;
        eqSum += result.eqSum;
    }

    storeBlockReduce3(result, evalZero, evalHalf, eqSum);
}

__global__ void firstSumAsPolyCircuitLayer(
    ext_t* __restrict__ result,
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    size_t height = inputJaggedMle.denseData.height;
    uint32_t* colIndex = inputJaggedMle.colIndex;
    uint32_t* startIndices = inputJaggedMle.startIndices;
    ext_t* layer = inputJaggedMle.denseData.layer;

    for (size_t j = blockIdx.x * blockDim.x + threadIdx.x; j < height >> 1;
         j += blockDim.x * gridDim.x) {

        size_t i = j << 1;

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

        // Add the eqValue to the running aggregate
        eqSum += eqValueHalf;

        // Load the numerator and denominator values
        size_t zeroIdx = i << 1;
        size_t oneIdx = (i << 1) + 1;
        CircuitValues valuesZero;
        CircuitValues valuesOne;
        valuesZero = CircuitValues::load(layer, zeroIdx, height);
        valuesOne = CircuitValues::load(layer, oneIdx, height);

        // Compute the values at the point 1/2 (times a factor of 2)
        CircuitValues valuesHalf;
        valuesHalf.numeratorZero = valuesZero.numeratorZero + valuesOne.numeratorZero;
        valuesHalf.numeratorOne = valuesZero.numeratorOne + valuesOne.numeratorOne;
        valuesHalf.denominatorZero = valuesZero.denominatorZero + valuesOne.denominatorZero;
        valuesHalf.denominatorOne = valuesZero.denominatorOne + valuesOne.denominatorOne;

        // Compute the sumcheck sum values and add to the running aggregate
        evalZero += valuesZero.sumAsPoly(lambda, eqValueZero);
        evalHalf += valuesHalf.sumAsPoly(lambda, eqValueHalf);
    }

    storeBlockReduce3(result, evalZero, evalHalf, eqSum);
}

__global__ void fixLastVariableLastCircuitLayer(
    const ext_t* __restrict__ layer,
    ext_t alpha,
    ext_t* __restrict__ output,
    const size_t height) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        size_t zeroIdx = i << 1;
        size_t oneIdx = (i << 1) + 1;
        CircuitValues valuesZero = CircuitValues::load(layer, zeroIdx, height * 2);
        CircuitValues valuesOne = CircuitValues::load(layer, oneIdx, height * 2);
        CircuitValues values = CircuitValues::fix_last_variable(valuesZero, valuesOne, alpha);

        // Store the restricted values
        ext_t::store(output, i, values.numeratorZero);
        ext_t::store(output, height + i, values.numeratorOne);
        ext_t::store(output, 2 * height + i, values.denominatorZero);
        ext_t::store(output, 3 * height + i, values.denominatorOne);
    }
}

__global__ void sumAsPolyInteractionsLayer(
    ext_t* __restrict__ result,
    ext_t* __restrict__ layer,
    const ext_t* __restrict__ eqPoly,
    const ext_t lambda,
    const size_t height,
    const size_t outputHeight) {

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < outputHeight;
         i += blockDim.x * gridDim.x) {
        SumAsPolyResult result = sumAsPolyInteractionLayerInner(layer, eqPoly, lambda, height, i);
        evalZero += result.evalZero;
        evalHalf += result.evalHalf;
        eqSum += result.eqSum;
    }

    storeBlockReduce3(result, evalZero, evalHalf, eqSum);
}

__global__ void fixLastVariableInteractionsLayer(
    const ext_t* input,
    ext_t* __restrict__ output,
    ext_t alpha,
    size_t height,
    size_t outputHeight) {
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < outputHeight;
         i += blockDim.x * gridDim.x) {
        fixLastVariableInteractionsLayerInner(input, output, alpha, height, outputHeight, i);
    }
}


// Invoke this one during normal circuit layers — computes folded values in registers
// and accumulates the next round's sumcheck evaluations directly without reloading from DRAM.
static __device__ __forceinline__ void fixAndSumCircuitLayerBody(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<JaggedGkrLayer>& inputJaggedMle,
    JaggedMle<JaggedGkrLayer>& outputJaggedMle,
    ext_t alpha,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    const size_t inHeight = inputJaggedMle.denseData.height;
    const size_t outHeight = outputJaggedMle.denseData.height;
    const ext_t* __restrict__ inLayer = inputJaggedMle.denseData.layer;
    ext_t* __restrict__ outLayer = outputJaggedMle.denseData.layer;
    const bool writeColIdx = (outputJaggedMle.colIndex != nullptr);

    // Every column's pair-height is even, so firstIdx = 2i and secondIdx = 2i+1 share colIdx.
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (inHeight >> 1);
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {

        const size_t firstIdx = i << 1;
        const size_t colIdx = inputJaggedMle.colIndex[firstIdx];
        const size_t startIdx = inputJaggedMle.startIndices[colIdx];
        const size_t interactionHeight = inputJaggedMle.startIndices[colIdx + 1] - startIdx;
        const size_t rowIdx0 = firstIdx - startIdx; // always even
        const size_t outStartElems = static_cast<size_t>(outputJaggedMle.startIndices[colIdx]) << 1;
        const size_t restricted0 = outStartElems + rowIdx0;
        const size_t restricted1 = restricted0 + 1;

        const size_t inBase = firstIdx << 1; // 4i
        CircuitValues v00 = CircuitValues::load(inLayer, inBase, inHeight);
        CircuitValues v01 = CircuitValues::load(inLayer, inBase + 1, inHeight);
        CircuitValues valuesZero = CircuitValues::fix_last_variable(v00, v01, alpha);
        valuesZero.store(outLayer, restricted0, outHeight);

        CircuitValues v10 = CircuitValues::load(inLayer, inBase + 2, inHeight);
        CircuitValues v11 = CircuitValues::load(inLayer, inBase + 3, inHeight);
        CircuitValues valuesOne = CircuitValues::fix_last_variable(v10, v11, alpha);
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

    storeBlockReduce3(univariate_result, evalZero, evalHalf, eqSum);
}

__global__ void fixAndSumCircuitLayer(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    ext_t alpha,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {
    fixAndSumCircuitLayerBody(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha,
        eqRow,
        eqInteraction,
        lambda);
}

__global__ void fixAndSumCircuitLayerDevAlpha(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ alpha_ptr,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {
    const ext_t alpha = ext_t::load(alpha_ptr, 0);
    fixAndSumCircuitLayerBody(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha,
        eqRow,
        eqInteraction,
        lambda);
}

// Invoke this one for the last circuit layer, when you transition to interactions.
__global__ void fixAndSumLastCircuitLayer(
    ext_t* __restrict__ univariate_result,
    const JaggedGkrLayer inputJaggedMle,
    ext_t alpha,
    ext_t* __restrict__ output,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    const size_t height = inputJaggedMle.height >> 1;
    const ext_t* __restrict__ layer = inputJaggedMle.layer;
    const size_t outputHeight = (height + 1) >> 1;

    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < outputHeight;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {

        size_t zeroIdx = i << 3;
        size_t oneIdx = zeroIdx + 1;
        CircuitValues v00 = CircuitValues::load(layer, zeroIdx, height * 2);
        CircuitValues v01 = CircuitValues::load(layer, oneIdx, height * 2);
        CircuitValues outZero = CircuitValues::fix_last_variable(v00, v01, alpha);

        const size_t outIdx0 = i << 1;
        ext_t::store(output, outIdx0, outZero.numeratorZero);
        ext_t::store(output, height + outIdx0, outZero.numeratorOne);
        ext_t::store(output, 2 * height + outIdx0, outZero.denominatorZero);
        ext_t::store(output, 3 * height + outIdx0, outZero.denominatorOne);

        CircuitValues outOne;
        zeroIdx = (i << 3) + 4;
        oneIdx = zeroIdx + 1;
        if (oneIdx < (height << 2)) {
            CircuitValues v10 = CircuitValues::load(layer, zeroIdx, height * 2);
            CircuitValues v11 = CircuitValues::load(layer, oneIdx, height * 2);
            outOne = CircuitValues::fix_last_variable(v10, v11, alpha);

            const size_t outIdx1 = outIdx0 + 1;
            ext_t::store(output, outIdx1, outOne.numeratorZero);
            ext_t::store(output, height + outIdx1, outOne.numeratorOne);
            ext_t::store(output, 2 * height + outIdx1, outOne.denominatorZero);
            ext_t::store(output, 3 * height + outIdx1, outOne.denominatorOne);
        } else {
            outOne = CircuitValues::paddingValues();
        }

        CircuitValues outHalf;
        outHalf.numeratorZero = outZero.numeratorZero + outOne.numeratorZero;
        outHalf.numeratorOne = outZero.numeratorOne + outOne.numeratorOne;
        outHalf.denominatorZero = outZero.denominatorZero + outOne.denominatorZero;
        outHalf.denominatorOne = outZero.denominatorOne + outOne.denominatorOne;

        const ext_t eqValueZero = ext_t::load(eqInteraction, outIdx0);
        const ext_t eqValueOne = ext_t::load(eqInteraction, outIdx0 + 1);
        const ext_t eqValueHalf = eqValueZero + eqValueOne;

        eqSum += eqValueHalf;
        evalZero += outZero.sumAsPoly(lambda, eqValueZero);
        evalHalf += outHalf.sumAsPoly(lambda, eqValueHalf);
    }

    storeBlockReduce3(univariate_result, evalZero, evalHalf, eqSum);
}

// Invoke this one for interactions layers — keeps folded pair in registers without reloading.
__global__ void fixAndSumInteractionsLayer(
    ext_t* __restrict__ univariate_result,
    const ext_t* __restrict__ input,
    ext_t* __restrict__ output,
    ext_t alpha,
    size_t height,
    size_t outputHeight,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    const bool inOdd = (height & 1) != 0;
    const size_t halfOutputHeight = (outputHeight + 1) >> 1;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < halfOutputHeight;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {

        auto loadFoldStore = [&](size_t outIdx) -> CircuitValues {
            const size_t z = outIdx << 1;
            const size_t o = z + 1;
            CircuitValues vz;
            vz.numeratorZero = ext_t::load(input, z);
            vz.numeratorOne = ext_t::load(input, height + z);
            vz.denominatorZero = ext_t::load(input, 2 * height + z);
            vz.denominatorOne = ext_t::load(input, 3 * height + z);
            CircuitValues vo;
            if (inOdd && outIdx == outputHeight - 1) {
                vo = CircuitValues::paddingValues();
            } else {
                vo.numeratorZero = ext_t::load(input, o);
                vo.numeratorOne = ext_t::load(input, height + o);
                vo.denominatorZero = ext_t::load(input, 2 * height + o);
                vo.denominatorOne = ext_t::load(input, 3 * height + o);
            }
            CircuitValues v = CircuitValues::fix_last_variable(vz, vo, alpha);
            ext_t::store(output, outIdx, v.numeratorZero);
            ext_t::store(output, outputHeight + outIdx, v.numeratorOne);
            ext_t::store(output, 2 * outputHeight + outIdx, v.denominatorZero);
            ext_t::store(output, 3 * outputHeight + outIdx, v.denominatorOne);
            return v;
        };

        const size_t firstIdx = i << 1;
        const size_t secondIdx = firstIdx + 1;
        CircuitValues outZero = loadFoldStore(firstIdx);
        CircuitValues outOne =
            (secondIdx < outputHeight) ? loadFoldStore(secondIdx) : CircuitValues::paddingValues();

        CircuitValues outHalf;
        outHalf.numeratorZero = outZero.numeratorZero + outOne.numeratorZero;
        outHalf.numeratorOne = outZero.numeratorOne + outOne.numeratorOne;
        outHalf.denominatorZero = outZero.denominatorZero + outOne.denominatorZero;
        outHalf.denominatorOne = outZero.denominatorOne + outOne.denominatorOne;

        const ext_t eqValueZero = ext_t::load(eqInteraction, firstIdx);
        const ext_t eqValueOne = ext_t::load(eqInteraction, secondIdx);
        const ext_t eqValueHalf = eqValueZero + eqValueOne;

        eqSum += eqValueHalf;
        evalZero += outZero.sumAsPoly(lambda, eqValueZero);
        evalHalf += outHalf.sumAsPoly(lambda, eqValueHalf);
    }

    storeBlockReduce3(univariate_result, evalZero, evalHalf, eqSum);
}

extern "C" void* logup_gkr_sum_as_poly_circuit_layer() {
    return (void*)sumAsPolyCircuitLayer;
}

extern "C" void* logup_gkr_first_sum_as_poly_circuit_layer() {
    return (void*)firstSumAsPolyCircuitLayer;
}

extern "C" void* logup_gkr_fix_last_variable_circuit_layer() {
    return (void*)fixLastVariableCircuitLayer;
}

extern "C" void* logup_gkr_fix_last_variable_last_circuit_layer() {
    return (void*)fixLastVariableLastCircuitLayer;
}

extern "C" void* logup_gkr_sum_as_poly_interactions_layer() {
    return (void*)sumAsPolyInteractionsLayer;
}

extern "C" void* logup_gkr_fix_last_variable_interactions_layer() {
    return (void*)fixLastVariableInteractionsLayer;
}

extern "C" void* logup_gkr_fix_and_sum_circuit_layer() { return (void*)fixAndSumCircuitLayer; }

extern "C" void* logup_gkr_fix_and_sum_circuit_layer_dev_alpha() {
    return (void*)fixAndSumCircuitLayerDevAlpha;
}

extern "C" void* logup_gkr_fix_and_sum_last_circuit_layer() {
    return (void*)fixAndSumLastCircuitLayer;
}

extern "C" void* logup_gkr_fix_and_sum_interactions_layer() {
    return (void*)fixAndSumInteractionsLayer;
}
