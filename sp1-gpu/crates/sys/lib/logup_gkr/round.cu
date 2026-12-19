#include "sum_and_reduce/reduce.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"
#include "logup_gkr/eq_smem.cuh"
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


// Invoke this one during normal circuit layers — 1-pair-per-thread coalesced fold + store
// with warp-shuffle neighbor exchange and block-contiguous uniform-tile eqInteraction factoring.
template <bool UseEqSmem>
static __device__ __forceinline__ void fixAndSumCircuitLayerBody(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<JaggedGkrLayer>& inputJaggedMle,
    JaggedMle<JaggedGkrLayer>& outputJaggedMle,
    ext_t alpha,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ s_eq_lo,
    const ext_t* __restrict__ s_eq_mid,
    const ext_t* __restrict__ s_eq_hi,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {

    constexpr size_t EMPTY_COL = ~static_cast<size_t>(0);
    constexpr size_t MIXED_COL = EMPTY_COL - 1u;

    __shared__ CircuitValues s_warp_head[2][8];
    __shared__ ext_t s_red[3][8];
    __shared__ ext_t s_tot[3];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    if (tid < 3u) {
        s_tot[tid] = ext_t::zero();
    }

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    auto flush_acc = [&](size_t col) {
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

    const size_t inHeight = inputJaggedMle.denseData.height;
    const size_t outHeight = outputJaggedMle.denseData.height;
    const ext_t* __restrict__ inLayer = inputJaggedMle.denseData.layer;
    ext_t* __restrict__ outLayer = outputJaggedMle.denseData.layer;
    const bool writeColIdx = (outputJaggedMle.colIndex != nullptr);

    const size_t totalTiles = (inHeight + 255u) >> 8;
    const size_t tileStart = (static_cast<size_t>(blockIdx.x) * totalTiles) / gridDim.x;
    const size_t tileEnd = (static_cast<size_t>(blockIdx.x + 1u) * totalTiles) / gridDim.x;
    uint32_t buf = 0u;
    size_t curCol = EMPTY_COL;

    for (size_t t = tileStart; t < tileEnd; t++) {
        const size_t base = t << 8;
        const size_t pLimit = (base + 256u < inHeight) ? (base + 256u) : inHeight;
        const size_t colFirst = inputJaggedMle.colIndex[base];
        const size_t colLast = inputJaggedMle.colIndex[pLimit - 1u];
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

        const size_t p = base + tid;
        const bool valid = (p < pLimit);
        size_t colIdx = colFirst;
        size_t rowIdx = 0;
        size_t uniformStartIdx = 0;
        CircuitValues myVal = CircuitValues::paddingValues();

        if (uniformTile) {
            const size_t startIdx = inputJaggedMle.startIndices[colFirst];
            uniformStartIdx = startIdx;
            const size_t interactionHeight = inputJaggedMle.startIndices[colFirst + 1u] - startIdx;
            const size_t outStartElems =
                static_cast<size_t>(outputJaggedMle.startIndices[colFirst]) << 1;

            if (valid) {
                rowIdx = p - startIdx;
                const size_t restrictedIdx = outStartElems + rowIdx;
                const size_t inBase = p << 1;
                const CircuitValues v0 = CircuitValues::load(inLayer, inBase, inHeight);
                const CircuitValues v1 = CircuitValues::load(inLayer, inBase + 1u, inHeight);
                myVal = CircuitValues::fix_last_variable(v0, v1, alpha);
                myVal.store(outLayer, restrictedIdx, outHeight);

                if (writeColIdx && (rowIdx & 1u)) {
                    outputJaggedMle.colIndex[restrictedIdx >> 1] = colFirst;
                }
                if ((interactionHeight & 3u) && (rowIdx == interactionHeight - 1u)) {
                    const CircuitValues pad = CircuitValues::paddingValues();
                    pad.store(outLayer, restrictedIdx + 1u, outHeight);
                    pad.store(outLayer, restrictedIdx + 2u, outHeight);
                    if (writeColIdx) {
                        outputJaggedMle.colIndex[(restrictedIdx >> 1) + 1u] = colFirst;
                    }
                }
            }
        } else if (valid) {
            colIdx = inputJaggedMle.colIndex[p];
            const size_t startIdx = inputJaggedMle.startIndices[colIdx];
            const size_t interactionHeight = inputJaggedMle.startIndices[colIdx + 1u] - startIdx;
            rowIdx = p - startIdx;
            const size_t outStartElems =
                static_cast<size_t>(outputJaggedMle.startIndices[colIdx]) << 1;
            const size_t restrictedIdx = outStartElems + rowIdx;

            const size_t inBase = p << 1;
            const CircuitValues v0 = CircuitValues::load(inLayer, inBase, inHeight);
            const CircuitValues v1 = CircuitValues::load(inLayer, inBase + 1u, inHeight);
            myVal = CircuitValues::fix_last_variable(v0, v1, alpha);
            myVal.store(outLayer, restrictedIdx, outHeight);

            if (writeColIdx && (rowIdx & 1u)) {
                outputJaggedMle.colIndex[restrictedIdx >> 1] = colIdx;
            }
            if ((interactionHeight & 3u) && (rowIdx == interactionHeight - 1u)) {
                const CircuitValues pad = CircuitValues::paddingValues();
                pad.store(outLayer, restrictedIdx + 1u, outHeight);
                pad.store(outLayer, restrictedIdx + 2u, outHeight);
                if (writeColIdx) {
                    outputJaggedMle.colIndex[(restrictedIdx >> 1) + 1u] = colIdx;
                }
            }
        }

        // On uniform tiles with even startIdx, rowIdx & 1 == lane & 1, so lane 31 is odd and
        // never reads s_warp_head — eliminating the per-tile __syncthreads() barrier.
        const bool needWarpHead = !uniformTile || ((uniformStartIdx & 1u) != 0u);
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

        if (valid && ((rowIdx & 1u) == 0u)) {
            CircuitValues valuesOne;
            if (lane < 31u) {
                valuesOne = shflNext;
            } else if (tid + 1u < blockDim.x) {
                valuesOne = s_warp_head[buf][warp + 1u];
            } else {
                const size_t nextBase = (p + 1u) << 1;
                const CircuitValues n0 = CircuitValues::load(inLayer, nextBase, inHeight);
                const CircuitValues n1 = CircuitValues::load(inLayer, nextBase + 1u, inHeight);
                valuesOne = CircuitValues::fix_last_variable(n0, n1, alpha);
            }

            CircuitValues valuesHalf;
            valuesHalf.numeratorZero = myVal.numeratorZero + valuesOne.numeratorZero;
            valuesHalf.numeratorOne = myVal.numeratorOne + valuesOne.numeratorOne;
            valuesHalf.denominatorZero = myVal.denominatorZero + valuesOne.denominatorZero;
            valuesHalf.denominatorOne = myVal.denominatorOne + valuesOne.denominatorOne;

            if constexpr (UseEqSmem) {
                ext_t eqValueHalf =
                    eval_eq_smem(static_cast<uint32_t>(rowIdx >> 1), eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                if (!uniformTile) {
                    eqValueHalf = eqValueHalf * ext_t::load(eqInteraction, colIdx);
                }
                eqSum += eqValueHalf;
                evalZero += myVal.sumAsPoly(lambda, eqValueHalf);
                evalHalf += valuesHalf.sumAsPoly(lambda, eqValueHalf);
            } else {
                ext_t eqValueZero = ext_t::load(eqRow, rowIdx);
                ext_t eqValueOne = ext_t::load(eqRow, rowIdx + 1u);
                if (!uniformTile) {
                    const ext_t eqInt = ext_t::load(eqInteraction, colIdx);
                    eqValueZero = eqValueZero * eqInt;
                    eqValueOne = eqValueOne * eqInt;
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

__global__ void fixAndSumCircuitLayer(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    ext_t alpha,
    const ext_t* __restrict__ eqRow,
    const ext_t* __restrict__ eqInteraction,
    const ext_t lambda) {
    fixAndSumCircuitLayerBody<false>(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha,
        eqRow,
        nullptr,
        nullptr,
        nullptr,
        0u,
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
    fixAndSumCircuitLayerBody<false>(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha,
        eqRow,
        nullptr,
        nullptr,
        nullptr,
        0u,
        eqInteraction,
        lambda);
}

__global__ void fixAndSumCircuitLayerDevAlphaEqSmem(
    ext_t* __restrict__ univariate_result,
    const JaggedMle<JaggedGkrLayer> inputJaggedMle,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ alpha_ptr,
    const ext_t* __restrict__ row_pt_ptr,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t* __restrict__ lambda_ptr) {
    __shared__ ext_t s_eq_lo[256];
    __shared__ ext_t s_eq_mid[256];
    __shared__ ext_t s_eq_hi[64];
    build_eq_smem_tables(row_pt_ptr, eq_m, s_eq_lo, s_eq_mid, s_eq_hi, threadIdx.x);

    const ext_t alpha = ext_t::load(alpha_ptr, 0);
    const ext_t lambda = ext_t::load(lambda_ptr, 0);
    fixAndSumCircuitLayerBody<true>(
        univariate_result,
        inputJaggedMle,
        outputJaggedMle,
        alpha,
        nullptr,
        s_eq_lo,
        s_eq_mid,
        s_eq_hi,
        eq_m,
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

extern "C" void* logup_gkr_fix_and_sum_circuit_layer_dev_alpha_eq_smem() {
    return (void*)fixAndSumCircuitLayerDevAlphaEqSmem;
}

extern "C" void* logup_gkr_fix_and_sum_last_circuit_layer() {
    return (void*)fixAndSumLastCircuitLayer;
}

extern "C" void* logup_gkr_fix_and_sum_interactions_layer() {
    return (void*)fixAndSumInteractionsLayer;
}
