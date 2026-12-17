#include "logup_gkr/execution.cuh"
#include "logup_gkr/first_layer.cuh"
#include "logup_gkr/tracegen.cuh"
#include "config.cuh"
#include <stdio.h>

struct GkrInput {
    felt_t numerator;
    ext_t denominator;

    __device__ __forceinline__ static GkrInput padding() {
        GkrInput values;
        values.numerator = felt_t::zero();
        values.denominator = ext_t::one();
        return values;
    }
};


__device__ __forceinline__ GkrInput interactionValue(
    size_t index,
    size_t rowIdx,
    Interactions<felt_t> const interactions,
    felt_t* const preprocessed,
    felt_t* const main,
    ext_t const alpha,
    ext_t* const betas,
    size_t height) {
    // Initialize the denominator and beta powers.
    ext_t denominator = alpha;

    // Add argument index to the denominator.
    denominator += betas[0] * interactions.arg_indices[index];

    // Add the interaction values.
    for (size_t k = interactions.values_ptr[index]; k < interactions.values_ptr[index + 1]; k++) {
        felt_t acc = interactions.values_constants[k];
        for (size_t l = interactions.values_col_weights_ptr[k];
             l < interactions.values_col_weights_ptr[k + 1];
             l++) {
            acc +=
                interactions.values_col_weights[l].get(preprocessed, main, rowIdx, height);
        }
        denominator += betas[k - interactions.values_ptr[index] + 1] * acc;
    }

    // Calculate the multiplicity values.
    bool isSend = interactions.is_send[index];
    felt_t mult = interactions.mult_constants[index];

    for (size_t k = interactions.multiplicities_ptr[index];
         k < interactions.multiplicities_ptr[index + 1];
         k++) {
        mult += interactions.mult_col_weights[k].get(preprocessed, main, rowIdx, height);
    }

    if (!isSend) {
        mult = felt_t::zero() - mult;
    }

    GkrInput value;
    value.numerator = mult;
    value.denominator = denominator;

    return value;
}

__global__ void populateLastCircuitLayer(
    Interactions<felt_t> interactions,
    const uint32_t* __restrict__ startIndices,
    uint32_t* __restrict__ colIndex,
    felt_t* __restrict__ numeratorValues,
    ext_t* __restrict__ denominatorValues,
    felt_t* const __restrict__ preprocessed,
    felt_t* const __restrict__ main,
    ext_t alpha,
    ext_t* const __restrict__ beta,
    size_t interactionOffset,
    size_t traceHeight,
    size_t outputHeight,
    bool is_padding) {

    const size_t halfTraceHeight = (traceHeight == 0) ? 1 : ((traceHeight + 1) >> 1);
    const size_t numInteractions = interactions.num_interactions;
    const size_t rowStart = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t rowStride = static_cast<size_t>(blockDim.x) * gridDim.x;

    // Outer loop over interactions `j` (uniform across the entire block so all metadata,
    // `baseDenom`, `colBase`, `weight`, and `beta[k]` loads broadcast across the warp).
    for (size_t j = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y; j < numInteractions;
         j += static_cast<size_t>(blockDim.y) * gridDim.y) {
        const size_t colIdx = j + interactionOffset;
        const size_t startIdx = static_cast<size_t>(startIndices[colIdx]) << 1;

        if (is_padding) {
            for (size_t i = rowStart; i < halfTraceHeight; i += rowStride) {
                const size_t restrictedIndex = startIdx + i;
                FirstLayerCircuitValues values = FirstLayerCircuitValues::paddingValues();
                values.store(numeratorValues, denominatorValues, restrictedIndex, outputHeight);
                values.store(numeratorValues, denominatorValues, restrictedIndex + 1, outputHeight);
                values.store(numeratorValues, denominatorValues, restrictedIndex + 2, outputHeight);
                values.store(numeratorValues, denominatorValues, restrictedIndex + 3, outputHeight);
                colIndex[(restrictedIndex >> 1) + 1] = colIdx;
                if ((i & 1) == 0) {
                    colIndex[restrictedIndex >> 1] = colIdx;
                }
            }
            continue;
        }

        const size_t valStart = interactions.values_ptr[j];
        const size_t valEnd = interactions.values_ptr[j + 1];
        const size_t multStart = interactions.multiplicities_ptr[j];
        const size_t multEnd = interactions.multiplicities_ptr[j + 1];
        const bool isSend = interactions.is_send[j];
        const felt_t multConst = interactions.mult_constants[j];

        // Precompute the row-independent constant part of the denominator once per interaction.
        const size_t numVals = valEnd - valStart;
        __shared__ ext_t s_beta[64];
        const bool useSharedBeta = (numVals + 1u <= 64u);
        if (useSharedBeta) {
            for (size_t b = threadIdx.x; b <= numVals; b += blockDim.x) {
                s_beta[b] = beta[b];
            }
            __syncthreads();
        }
        const ext_t* betaSrc = useSharedBeta ? s_beta : beta;

        ext_t baseDenom = alpha + betaSrc[0] * interactions.arg_indices[j];
        for (size_t k = valStart; k < valEnd; k++) {
            const felt_t vc = interactions.values_constants[k];
            if (vc.val != 0u) {
                baseDenom += betaSrc[k - valStart + 1] * vc;
            }
        }

        for (size_t i = rowStart; i < halfTraceHeight; i += rowStride) {
            ext_t denom0 = baseDenom;
            ext_t denom1 = baseDenom;

            for (size_t k = valStart; k < valEnd; k++) {
                const size_t cwStart = interactions.values_col_weights_ptr[k];
                const size_t cwEnd = interactions.values_col_weights_ptr[k + 1];
                if (cwStart < cwEnd) {
                    felt_t acc0 = felt_t::zero();
                    felt_t acc1 = felt_t::zero();
                    for (size_t l = cwStart; l < cwEnd; l++) {
                        const PairCol<felt_t> pc = interactions.values_col_weights[l];
                        const felt_t* colBase =
                            (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                        const uint2 pair = reinterpret_cast<const uint2*>(colBase)[i];
                        felt_t v0, v1;
                        v0.val = pair.x;
                        v1.val = pair.y;
                        if (pc.weight != kb31_t::one()) {
                            v0 *= pc.weight;
                            v1 *= pc.weight;
                        }
                        acc0 += v0;
                        acc1 += v1;
                    }
                    const ext_t bk = betaSrc[k - valStart + 1];
                    denom0 += bk * acc0;
                    denom1 += bk * acc1;
                }
            }

            felt_t mult0 = multConst;
            felt_t mult1 = multConst;
            for (size_t k = multStart; k < multEnd; k++) {
                const PairCol<felt_t> pc = interactions.mult_col_weights[k];
                const felt_t* colBase =
                    (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                const uint2 pair = reinterpret_cast<const uint2*>(colBase)[i];
                felt_t v0, v1;
                v0.val = pair.x;
                v1.val = pair.y;
                if (pc.weight != kb31_t::one()) {
                    v0 *= pc.weight;
                    v1 *= pc.weight;
                }
                mult0 += v0;
                mult1 += v1;
            }
            if (!isSend) {
                mult0 = felt_t::zero() - mult0;
                mult1 = felt_t::zero() - mult1;
            }

            const size_t restrictedIndex = startIdx + i;
            FirstLayerCircuitValues values;
            values.numeratorZero = mult0;
            values.numeratorOne = mult1;
            values.denominatorZero = denom0;
            values.denominatorOne = denom1;
            values.store(numeratorValues, denominatorValues, restrictedIndex, outputHeight);

            if ((i & 1) == 0) {
                colIndex[restrictedIndex >> 1] = colIdx;
            }
        }
        if (useSharedBeta) {
            __syncthreads();
        }
    }
}

extern "C" void* logup_gkr_populate_last_circuit_layer() {
    return (void*)populateLastCircuitLayer;
}
