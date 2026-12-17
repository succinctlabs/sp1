#include <stdint.h>

#include "logup_gkr/execution.cuh"
#include "logup_gkr/round.cuh"

#include "tracegen/jagged_tracegen/jagged.cuh"
#include "config.cuh"

__global__ __launch_bounds__(256, 2) void logUpCircuitTransition(
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle) {

    const size_t height = inputJaggedMle.denseData.height;
    const size_t totalTiles = (height + 255u) >> 8;
    const size_t tileStart = (static_cast<size_t>(blockIdx.x) * totalTiles) / gridDim.x;
    const size_t tileEnd = (static_cast<size_t>(blockIdx.x + 1u) * totalTiles) / gridDim.x;
    const uint32_t tid = threadIdx.x;

    for (size_t t = tileStart; t < tileEnd; t++) {
        const size_t base = t << 8;
        const size_t limit = (base + 256u < height) ? (base + 256u) : height;
        const size_t colFirst = inputJaggedMle.colIndex[base];
        const size_t colLast = inputJaggedMle.colIndex[limit - 1u];
        const size_t i = base + tid;
        if (i >= limit) {
            continue;
        }
        if (colFirst == colLast) {
            const size_t startIdx = inputJaggedMle.startIndices[colFirst];
            const size_t interactionHeight = inputJaggedMle.startIndices[colFirst + 1u] - startIdx;
            const size_t rowIdx = i - startIdx;
            const size_t zeroIdx = i << 1;
            const size_t restrictedIndex =
                (static_cast<size_t>(outputJaggedMle.startIndices[colFirst]) << 1) + rowIdx;
            inputJaggedMle.denseData.circuitTransition(
                outputJaggedMle.denseData, restrictedIndex, zeroIdx, zeroIdx + 1u);
            if ((interactionHeight & 3u) && (rowIdx == interactionHeight - 1u)) {
                inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 1u);
                inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 2u);
                outputJaggedMle.colIndex[(restrictedIndex >> 1) + 1u] = colFirst;
            }
            if (rowIdx & 1u) {
                outputJaggedMle.colIndex[restrictedIndex >> 1] = colFirst;
            }
        } else {
            circuitTransitionTwoPadding(inputJaggedMle, outputJaggedMle, i);
        }
    }
}

__global__ void extractOutput(
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    ext_t* __restrict__ numerator,
    ext_t* __restrict__ denominator,
    size_t gridHeight) {

    size_t height = inputJaggedMle.denseData.height;
    uint32_t* colIndex = inputJaggedMle.colIndex;
    uint32_t* startIndices = inputJaggedMle.startIndices;
    ext_t* layer = inputJaggedMle.denseData.layer;

    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < gridHeight;
         i += blockDim.x * gridDim.x) {

        CircuitValues values;
        // At this point, every other element is padding. So we need to combine every other pair of
        // points.
        if (i << 1 < height) {

            size_t zeroIdx = i << 2;
            size_t oneIdx = (i << 2) + 1;
            size_t colIdx = colIndex[i];

            CircuitValues valuesZero = CircuitValues::load(layer, zeroIdx, height);
            values.numeratorZero = valuesZero.numeratorZero * valuesZero.denominatorOne +
                                   valuesZero.numeratorOne * valuesZero.denominatorZero;

            values.denominatorZero = valuesZero.denominatorZero * valuesZero.denominatorOne;

            CircuitValues valuesOne = CircuitValues::load(layer, oneIdx, height);
            values.numeratorOne = valuesOne.numeratorZero * valuesOne.denominatorOne +
                                  valuesOne.numeratorOne * valuesOne.denominatorZero;
            values.denominatorOne = valuesOne.denominatorZero * valuesOne.denominatorOne;
        } else {
            values = CircuitValues::paddingValues();
        }

        // Store the values in the output MLEs
        size_t zeroIdx = i << 1;
        size_t oneIdx = (i << 1) + 1;

        ext_t::store(numerator, zeroIdx, values.numeratorZero);
        ext_t::store(numerator, oneIdx, values.numeratorOne);
        ext_t::store(denominator, zeroIdx, values.denominatorZero);
        ext_t::store(denominator, oneIdx, values.denominatorOne);
    }
}

extern "C" void* logup_gkr_circuit_transition() {
    return (void*)logUpCircuitTransition;
}

extern "C" void* logup_gkr_extract_output() { return (void*)extractOutput; }