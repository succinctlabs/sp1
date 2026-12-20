#include <stdint.h>

#include "logup_gkr/execution.cuh"
#include "logup_gkr/round.cuh"

#include "tracegen/jagged_tracegen/jagged.cuh"
#include "config.cuh"

__global__ __launch_bounds__(256, 3) void logUpCircuitTransition(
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

static __device__ __forceinline__ ext_t transition_shfl_xor(const ext_t& v, int mask) {
    ext_t out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.value[c].val = __shfl_xor_sync(0xffffffffu, v.value[c].val, mask);
    }
    return out;
}

static __device__ __forceinline__ ext_t transition_shfl_idx(const ext_t& v, int src) {
    ext_t out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.value[c].val = __shfl_sync(0xffffffffu, v.value[c].val, src);
    }
    return out;
}

__global__ __launch_bounds__(256, 3) void logUpCircuitTransition2(
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> midJaggedMle,
    JaggedMle<JaggedGkrLayer> outJaggedMle) {

    const size_t height = inputJaggedMle.denseData.height;
    const size_t totalTiles = (height + 255u) >> 8;
    const size_t tileStart = (static_cast<size_t>(blockIdx.x) * totalTiles) / gridDim.x;
    const size_t tileEnd = (static_cast<size_t>(blockIdx.x + 1u) * totalTiles) / gridDim.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const bool is_odd = (lane & 1u) != 0u;
    const int perm_src = static_cast<int>(((lane & 15u) << 1) | (lane >> 4));

    const ext_t* __restrict__ inLayer = inputJaggedMle.denseData.layer;
    ext_t* __restrict__ midLayer = midJaggedMle.denseData.layer;
    ext_t* __restrict__ outLayer = outJaggedMle.denseData.layer;
    const size_t midHeight = midJaggedMle.denseData.height;
    const size_t outHeight = outJaggedMle.denseData.height;

    for (size_t t = tileStart; t < tileEnd; t++) {
        const size_t base = t << 8;
        const size_t limit = (base + 256u < height) ? (base + 256u) : height;
        const size_t colFirst = inputJaggedMle.colIndex[base];
        const size_t colLast = inputJaggedMle.colIndex[limit - 1u];
        const size_t warpBase = base + (static_cast<size_t>(warp) << 5);
        const size_t i = warpBase + lane;

        ext_t n0, d0, n1, d1;
        if (warpBase + 32u <= limit) {
            // 100% coalesced 512B warp loads across all 4 input planes, then 2-step warp shuffle
            // to deliver (n0, d0) = pair(2*i) and (n1, d1) = pair(2*i+1) to lane `i - warpBase`.
            const size_t inBase = warpBase << 1;
            ext_t na, da, nb, db;
            {
                const CircuitValues vA = CircuitValues::load(inLayer, inBase + lane, height);
                na = ext_t::mul_add_pair(
                    vA.denominatorOne, vA.numeratorZero, vA.denominatorZero, vA.numeratorOne);
                da = vA.denominatorOne * vA.denominatorZero;
            }
            {
                const CircuitValues vB = CircuitValues::load(inLayer, inBase + 32u + lane, height);
                nb = ext_t::mul_add_pair(
                    vB.denominatorOne, vB.numeratorZero, vB.denominatorZero, vB.numeratorOne);
                db = vB.denominatorOne * vB.denominatorZero;
            }
            {
                const ext_t peerN = transition_shfl_xor(is_odd ? na : nb, 1);
                const ext_t t0 = is_odd ? peerN : na;
                const ext_t t1 = is_odd ? nb : peerN;
                n0 = transition_shfl_idx(t0, perm_src);
                n1 = transition_shfl_idx(t1, perm_src);
            }
            {
                const ext_t peerD = transition_shfl_xor(is_odd ? da : db, 1);
                const ext_t t0 = is_odd ? peerD : da;
                const ext_t t1 = is_odd ? db : peerD;
                d0 = transition_shfl_idx(t0, perm_src);
                d1 = transition_shfl_idx(t1, perm_src);
            }
        } else {
            if (i >= limit) {
                continue;
            }
            const size_t zeroIdx = i << 1;
            {
                const CircuitValues v0 = CircuitValues::load(inLayer, zeroIdx, height);
                n0 = ext_t::mul_add_pair(
                    v0.denominatorOne, v0.numeratorZero, v0.denominatorZero, v0.numeratorOne);
                d0 = v0.denominatorOne * v0.denominatorZero;
            }
            {
                const CircuitValues v1 = CircuitValues::load(inLayer, zeroIdx + 1u, height);
                n1 = ext_t::mul_add_pair(
                    v1.denominatorOne, v1.numeratorZero, v1.denominatorZero, v1.numeratorOne);
                d1 = v1.denominatorOne * v1.denominatorZero;
            }
        }

        const size_t col = (colFirst == colLast) ? colFirst : inputJaggedMle.colIndex[i];
        const size_t start0 = inputJaggedMle.startIndices[col];
        const size_t h0 = inputJaggedMle.startIndices[col + 1u] - start0;
        const size_t rowIdx = i - start0;

        const size_t r1 = (static_cast<size_t>(midJaggedMle.startIndices[col]) << 1) + rowIdx;
        const size_t r2 =
            (static_cast<size_t>(outJaggedMle.startIndices[col]) << 1) + (rowIdx >> 1);

        ext_t::store(midLayer, r1, n0);
        ext_t::store(midLayer, 4 * midHeight + r1, d0);
        ext_t::store(midLayer, 2 * midHeight + r1, n1);
        ext_t::store(midLayer, 6 * midHeight + r1, d1);

        // Immediately fuse L1 -> L2 in registers (zero shuffles, zero SMEM):
        // even rowIdx writes L2 channels (0, 4); odd rowIdx writes L2 channels (2, 6).
        const ext_t n2 = ext_t::mul_add_pair(d1, n0, d0, n1);
        const ext_t d2 = d1 * d0;
        if ((rowIdx & 1u) == 0u) {
            ext_t::store(outLayer, r2, n2);
            ext_t::store(outLayer, 4 * outHeight + r2, d2);
        } else {
            ext_t::store(outLayer, 2 * outHeight + r2, n2);
            ext_t::store(outLayer, 6 * outHeight + r2, d2);
            midJaggedMle.colIndex[r1 >> 1] = col;
            if ((rowIdx & 3u) == 3u) {
                outJaggedMle.colIndex[r2 >> 1] = col;
            }
        }

        if (rowIdx == h0 - 1u) {
            const size_t h1 = midJaggedMle.startIndices[col + 1u] - midJaggedMle.startIndices[col];
            if (h0 & 3u) {
                inputJaggedMle.denseData.pad(midJaggedMle.denseData, r1 + 1u);
                inputJaggedMle.denseData.pad(midJaggedMle.denseData, r1 + 2u);
                midJaggedMle.colIndex[(r1 >> 1) + 1u] = col;

                inputJaggedMle.denseData.pad(outJaggedMle.denseData, r2 + 1u);
                outJaggedMle.colIndex[r2 >> 1] = col;
                if (h1 & 3u) {
                    inputJaggedMle.denseData.pad(outJaggedMle.denseData, r2 + 2u);
                    inputJaggedMle.denseData.pad(outJaggedMle.denseData, r2 + 3u);
                    outJaggedMle.colIndex[(r2 >> 1) + 1u] = col;
                }
            } else if (h1 & 3u) {
                inputJaggedMle.denseData.pad(outJaggedMle.denseData, r2 + 1u);
                inputJaggedMle.denseData.pad(outJaggedMle.denseData, r2 + 2u);
                outJaggedMle.colIndex[(r2 >> 1) + 1u] = col;
            }
        }
    }
}

extern "C" void* logup_gkr_circuit_transition() {
    return (void*)logUpCircuitTransition;
}

extern "C" void* logup_gkr_circuit_transition_2() {
    return (void*)logUpCircuitTransition2;
}

extern "C" void* logup_gkr_extract_output() { return (void*)extractOutput; }