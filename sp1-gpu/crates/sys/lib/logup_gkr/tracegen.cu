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

namespace {
__device__ __forceinline__ uint32_t tg_monty_reduce_4p2(uint64_t x) {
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

constexpr uint32_t MAX_SMEM_VAL_TERMS = 64u;
constexpr uint32_t MAX_SMEM_MULT_TERMS = 32u;

__device__ __forceinline__ ext_t tg_shfl_idx_ext(ext_t v, int srcLane) {
    ext_t r;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        r.value[k].val = __shfl_sync(0xffffffffu, v.value[k].val, srcLane);
    }
    return r;
}

__device__ __forceinline__ ext_t tg_shfl_xor_ext(ext_t v, int laneMask) {
    ext_t r;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        r.value[k].val = __shfl_xor_sync(0xffffffffu, v.value[k].val, laneMask);
    }
    return r;
}
} // namespace

__global__ __launch_bounds__(256, 3) void populateLastCircuitLayer(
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

    __shared__ const felt_t* s_val_col[MAX_SMEM_VAL_TERMS];
    __shared__ ext_t s_val_coeff[MAX_SMEM_VAL_TERMS];
    __shared__ const felt_t* s_mult_col[MAX_SMEM_MULT_TERMS];
    __shared__ felt_t s_mult_weight[MAX_SMEM_MULT_TERMS];
    __shared__ ext_t s_base_denom;

    // Outer loop over interactions `j` (uniform across the entire block when blockDim.y == 1).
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

        const size_t totalValTerms = (valStart < valEnd)
            ? (interactions.values_col_weights_ptr[valEnd] -
               interactions.values_col_weights_ptr[valStart])
            : 0u;
        const size_t numMultTerms = multEnd - multStart;
        const bool useFast = (blockDim.y == 1u) && (totalValTerms <= MAX_SMEM_VAL_TERMS) &&
                             (numMultTerms <= MAX_SMEM_MULT_TERMS);

        if (useFast) {
            if (threadIdx.x == 0u) {
                ext_t bd = alpha + beta[0] * interactions.arg_indices[j];
                uint32_t out_t = 0u;
                for (size_t k = valStart; k < valEnd; k++) {
                    const ext_t bk = beta[k - valStart + 1];
                    const felt_t vc = interactions.values_constants[k];
                    if (vc.val != 0u) {
                        bd += bk * vc;
                    }
                    const size_t cwStart = interactions.values_col_weights_ptr[k];
                    const size_t cwEnd = interactions.values_col_weights_ptr[k + 1];
                    for (size_t l = cwStart; l < cwEnd; l++) {
                        const PairCol<felt_t> pc = interactions.values_col_weights[l];
                        s_val_col[out_t] =
                            (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                        s_val_coeff[out_t] =
                            (pc.weight == kb31_t::one()) ? bk : (bk * pc.weight);
                        out_t++;
                    }
                }
                s_base_denom = bd;
                for (size_t m = 0u; m < numMultTerms; m++) {
                    const PairCol<felt_t> pc = interactions.mult_col_weights[multStart + m];
                    s_mult_col[m] =
                        (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                    s_mult_weight[m] = isSend ? pc.weight : (felt_t::zero() - pc.weight);
                }
            }
            __syncthreads();

            const ext_t baseDenom = s_base_denom;
            const felt_t multConstSigned = isSend ? multConst : (felt_t::zero() - multConst);
            const uint32_t nVal = static_cast<uint32_t>(totalValTerms);
            const uint32_t nMult = static_cast<uint32_t>(numMultTerms);

            for (size_t i = rowStart; i < halfTraceHeight; i += rowStride) {
                ext_t denom0 = baseDenom;
                ext_t denom1 = baseDenom;

                uint32_t t = 0u;
                for (; t + 3u < nVal; t += 4u) {
                    uint64_t a0[4] = {0, 0, 0, 0};
                    uint64_t a1[4] = {0, 0, 0, 0};
#pragma unroll
                    for (uint32_t u = 0u; u < 4u; u++) {
                        const uint2 pair = reinterpret_cast<const uint2*>(s_val_col[t + u])[i];
                        const ext_t c = s_val_coeff[t + u];
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const uint64_t ck = c.value[k].val;
                            a0[k] += static_cast<uint64_t>(pair.x) * ck;
                            a1[k] += static_cast<uint64_t>(pair.y) * ck;
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        felt_t r0, r1;
                        r0.val = tg_monty_reduce_4p2(a0[k]);
                        r1.val = tg_monty_reduce_4p2(a1[k]);
                        denom0.value[k] += r0;
                        denom1.value[k] += r1;
                    }
                }
                if (t < nVal) {
                    uint64_t a0[4] = {0, 0, 0, 0};
                    uint64_t a1[4] = {0, 0, 0, 0};
                    for (; t < nVal; t++) {
                        const uint2 pair = reinterpret_cast<const uint2*>(s_val_col[t])[i];
                        const ext_t c = s_val_coeff[t];
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const uint64_t ck = c.value[k].val;
                            a0[k] += static_cast<uint64_t>(pair.x) * ck;
                            a1[k] += static_cast<uint64_t>(pair.y) * ck;
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        felt_t r0, r1;
                        r0.val = tg_monty_reduce_4p2(a0[k]);
                        r1.val = tg_monty_reduce_4p2(a1[k]);
                        denom0.value[k] += r0;
                        denom1.value[k] += r1;
                    }
                }

                felt_t mult0 = multConstSigned;
                felt_t mult1 = multConstSigned;
                if (nMult > 0u) {
                    uint32_t m = 0u;
                    for (; m + 3u < nMult; m += 4u) {
                        uint64_t s0 = 0, s1 = 0;
#pragma unroll
                        for (uint32_t u = 0u; u < 4u; u++) {
                            const uint2 pair = reinterpret_cast<const uint2*>(s_mult_col[m + u])[i];
                            const uint64_t w = s_mult_weight[m + u].val;
                            s0 += static_cast<uint64_t>(pair.x) * w;
                            s1 += static_cast<uint64_t>(pair.y) * w;
                        }
                        felt_t r0, r1;
                        r0.val = tg_monty_reduce_4p2(s0);
                        r1.val = tg_monty_reduce_4p2(s1);
                        mult0 += r0;
                        mult1 += r1;
                    }
                    if (m < nMult) {
                        uint64_t s0 = 0, s1 = 0;
                        for (; m < nMult; m++) {
                            const uint2 pair = reinterpret_cast<const uint2*>(s_mult_col[m])[i];
                            const uint64_t w = s_mult_weight[m].val;
                            s0 += static_cast<uint64_t>(pair.x) * w;
                            s1 += static_cast<uint64_t>(pair.y) * w;
                        }
                        felt_t r0, r1;
                        r0.val = tg_monty_reduce_4p2(s0);
                        r1.val = tg_monty_reduce_4p2(s1);
                        mult0 += r0;
                        mult1 += r1;
                    }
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
            __syncthreads();
            continue;
        }

        // Generic fallback for > 64 value terms or > 32 mult terms.
        ext_t baseDenom = alpha + beta[0] * interactions.arg_indices[j];
        for (size_t k = valStart; k < valEnd; k++) {
            const felt_t vc = interactions.values_constants[k];
            if (vc.val != 0u) {
                baseDenom += beta[k - valStart + 1] * vc;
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
                    const ext_t bk = beta[k - valStart + 1];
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
    }
}

__device__ __forceinline__ void load_felt_quad(
    const felt_t* colBase,
    size_t q,
    bool aligned16,
    felt_t& v0,
    felt_t& v1,
    felt_t& v2,
    felt_t& v3) {
    if (aligned16) {
        const uint4 quad = reinterpret_cast<const uint4*>(colBase)[q];
        v0.val = quad.x;
        v1.val = quad.y;
        v2.val = quad.z;
        v3.val = quad.w;
    } else {
        const size_t r = q << 2;
        v0 = colBase[r + 0];
        v1 = colBase[r + 1];
        v2 = colBase[r + 2];
        v3 = colBase[r + 3];
    }
}

// Fused first-layer tracegen + first-layer circuit transition:
// Each thread computes 4 consecutive trace rows `(4q .. 4q+3)` using 128-bit `uint4` loads,
// optionally stores `first_layer` (when `numeratorValues0 != nullptr`), and directly computes
// and stores `layer_1` from registers — eliminating `LogUpFirstLayerTransitionKernel` and
// saving ~150+ MiB peak VRAM when `recompute_first_layer` is enabled.
__global__ __launch_bounds__(256, 3) void populateFirstAndTransition(
    Interactions<felt_t> interactions,
    const uint32_t* __restrict__ startIndices0,
    uint32_t* __restrict__ colIndex0,
    felt_t* __restrict__ numeratorValues0,
    ext_t* __restrict__ denominatorValues0,
    const uint32_t* __restrict__ startIndices1,
    uint32_t* __restrict__ colIndex1,
    ext_t* __restrict__ outLayer1,
    const felt_t* const __restrict__ preprocessed,
    const felt_t* const __restrict__ main,
    ext_t alpha,
    const ext_t* const __restrict__ beta,
    size_t interactionOffset,
    size_t traceHeight,
    size_t outputHeight0,
    size_t outputHeight1,
    bool is_padding) {

    const bool writeFirst = (numeratorValues0 != nullptr);
    const size_t numInteractions = interactions.num_interactions;
    const size_t rowStart = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t rowStride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(preprocessed) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(main) & 15u) == 0u) &&
        ((traceHeight & 3u) == 0u);

    __shared__ const felt_t* s_val_col[MAX_SMEM_VAL_TERMS];
    __shared__ ext_t s_val_coeff[MAX_SMEM_VAL_TERMS];
    __shared__ const felt_t* s_mult_col[MAX_SMEM_MULT_TERMS];
    __shared__ felt_t s_mult_weight[MAX_SMEM_MULT_TERMS];
    __shared__ ext_t s_base_denom;

    for (size_t j = static_cast<size_t>(blockIdx.y) * blockDim.y + threadIdx.y; j < numInteractions;
         j += static_cast<size_t>(blockDim.y) * gridDim.y) {
        const size_t colIdx = j + interactionOffset;
        const size_t startPair1 = static_cast<size_t>(startIndices1[colIdx]);
        const size_t startIdx1 = startPair1 << 1;

        if (is_padding) {
            if (rowStart == 0u) {
                if (writeFirst) {
                    const size_t startPair0 = static_cast<size_t>(startIndices0[colIdx]);
                    const size_t startIdx0 = startPair0 << 1;
                    FirstLayerCircuitValues p0 = FirstLayerCircuitValues::paddingValues();
                    p0.store(numeratorValues0, denominatorValues0, startIdx0 + 0, outputHeight0);
                    p0.store(numeratorValues0, denominatorValues0, startIdx0 + 1, outputHeight0);
                    p0.store(numeratorValues0, denominatorValues0, startIdx0 + 2, outputHeight0);
                    p0.store(numeratorValues0, denominatorValues0, startIdx0 + 3, outputHeight0);
                    colIndex0[startPair0 + 0] = colIdx;
                    colIndex0[startPair0 + 1] = colIdx;
                }
                CircuitValues p1 = CircuitValues::paddingValues();
                p1.store(outLayer1, startIdx1 + 0, outputHeight1);
                p1.store(outLayer1, startIdx1 + 1, outputHeight1);
                p1.store(outLayer1, startIdx1 + 2, outputHeight1);
                p1.store(outLayer1, startIdx1 + 3, outputHeight1);
                colIndex1[startPair1 + 0] = colIdx;
                colIndex1[startPair1 + 1] = colIdx;
            }
            continue;
        }

        const size_t numQuads = traceHeight >> 2;
        const size_t valStart = interactions.values_ptr[j];
        const size_t valEnd = interactions.values_ptr[j + 1];
        const size_t multStart = interactions.multiplicities_ptr[j];
        const size_t multEnd = interactions.multiplicities_ptr[j + 1];
        const bool isSend = interactions.is_send[j];
        const felt_t multConst = interactions.mult_constants[j];

        const size_t startPair0 = writeFirst ? static_cast<size_t>(startIndices0[colIdx]) : 0u;
        const size_t startIdx0 = startPair0 << 1;

        const size_t totalValTerms = (valStart < valEnd)
            ? (interactions.values_col_weights_ptr[valEnd] -
               interactions.values_col_weights_ptr[valStart])
            : 0u;
        const size_t numMultTerms = multEnd - multStart;
        const bool useFast = (blockDim.y == 1u) && (totalValTerms <= MAX_SMEM_VAL_TERMS) &&
                             (numMultTerms <= MAX_SMEM_MULT_TERMS);

        if (useFast) {
            if (threadIdx.x == 0u) {
                ext_t bd = alpha + beta[0] * interactions.arg_indices[j];
                uint32_t out_t = 0u;
                for (size_t k = valStart; k < valEnd; k++) {
                    const ext_t bk = beta[k - valStart + 1];
                    const felt_t vc = interactions.values_constants[k];
                    if (vc.val != 0u) {
                        bd += bk * vc;
                    }
                    const size_t cwStart = interactions.values_col_weights_ptr[k];
                    const size_t cwEnd = interactions.values_col_weights_ptr[k + 1];
                    for (size_t l = cwStart; l < cwEnd; l++) {
                        const PairCol<felt_t> pc = interactions.values_col_weights[l];
                        s_val_col[out_t] =
                            (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                        s_val_coeff[out_t] =
                            (pc.weight == kb31_t::one()) ? bk : (bk * pc.weight);
                        out_t++;
                    }
                }
                s_base_denom = bd;
                for (size_t m = 0u; m < numMultTerms; m++) {
                    const PairCol<felt_t> pc = interactions.mult_col_weights[multStart + m];
                    s_mult_col[m] =
                        (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                    s_mult_weight[m] = isSend ? pc.weight : (felt_t::zero() - pc.weight);
                }
            }
            __syncthreads();

            const ext_t baseDenom = s_base_denom;
            const felt_t multConstSigned = isSend ? multConst : (felt_t::zero() - multConst);
            const uint32_t nVal = static_cast<uint32_t>(totalValTerms);
            const uint32_t nMult = static_cast<uint32_t>(numMultTerms);

            for (size_t q = rowStart; q < numQuads; q += rowStride) {
                ext_t denom0 = baseDenom;
                ext_t denom1 = baseDenom;
                ext_t denom2 = baseDenom;
                ext_t denom3 = baseDenom;

                uint32_t t = 0u;
                for (; t + 3u < nVal; t += 4u) {
                    uint64_t a0[4] = {0, 0, 0, 0};
                    uint64_t a1[4] = {0, 0, 0, 0};
                    uint64_t a2[4] = {0, 0, 0, 0};
                    uint64_t a3[4] = {0, 0, 0, 0};
#pragma unroll
                    for (uint32_t u = 0u; u < 4u; u++) {
                        felt_t v0, v1, v2, v3;
                        load_felt_quad(s_val_col[t + u], q, aligned16, v0, v1, v2, v3);
                        const ext_t c = s_val_coeff[t + u];
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const uint64_t ck = c.value[k].val;
                            a0[k] += static_cast<uint64_t>(v0.val) * ck;
                            a1[k] += static_cast<uint64_t>(v1.val) * ck;
                            a2[k] += static_cast<uint64_t>(v2.val) * ck;
                            a3[k] += static_cast<uint64_t>(v3.val) * ck;
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        felt_t r0, r1, r2, r3;
                        r0.val = tg_monty_reduce_4p2(a0[k]);
                        r1.val = tg_monty_reduce_4p2(a1[k]);
                        r2.val = tg_monty_reduce_4p2(a2[k]);
                        r3.val = tg_monty_reduce_4p2(a3[k]);
                        denom0.value[k] += r0;
                        denom1.value[k] += r1;
                        denom2.value[k] += r2;
                        denom3.value[k] += r3;
                    }
                }
                if (t < nVal) {
                    uint64_t a0[4] = {0, 0, 0, 0};
                    uint64_t a1[4] = {0, 0, 0, 0};
                    uint64_t a2[4] = {0, 0, 0, 0};
                    uint64_t a3[4] = {0, 0, 0, 0};
                    for (; t < nVal; t++) {
                        felt_t v0, v1, v2, v3;
                        load_felt_quad(s_val_col[t], q, aligned16, v0, v1, v2, v3);
                        const ext_t c = s_val_coeff[t];
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const uint64_t ck = c.value[k].val;
                            a0[k] += static_cast<uint64_t>(v0.val) * ck;
                            a1[k] += static_cast<uint64_t>(v1.val) * ck;
                            a2[k] += static_cast<uint64_t>(v2.val) * ck;
                            a3[k] += static_cast<uint64_t>(v3.val) * ck;
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        felt_t r0, r1, r2, r3;
                        r0.val = tg_monty_reduce_4p2(a0[k]);
                        r1.val = tg_monty_reduce_4p2(a1[k]);
                        r2.val = tg_monty_reduce_4p2(a2[k]);
                        r3.val = tg_monty_reduce_4p2(a3[k]);
                        denom0.value[k] += r0;
                        denom1.value[k] += r1;
                        denom2.value[k] += r2;
                        denom3.value[k] += r3;
                    }
                }

                felt_t mult0 = multConstSigned;
                felt_t mult1 = multConstSigned;
                felt_t mult2 = multConstSigned;
                felt_t mult3 = multConstSigned;
                if (nMult > 0u) {
                    uint32_t m = 0u;
                    for (; m + 3u < nMult; m += 4u) {
                        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
                        for (uint32_t u = 0u; u < 4u; u++) {
                            felt_t v0, v1, v2, v3;
                            load_felt_quad(s_mult_col[m + u], q, aligned16, v0, v1, v2, v3);
                            const uint64_t w = s_mult_weight[m + u].val;
                            s0 += static_cast<uint64_t>(v0.val) * w;
                            s1 += static_cast<uint64_t>(v1.val) * w;
                            s2 += static_cast<uint64_t>(v2.val) * w;
                            s3 += static_cast<uint64_t>(v3.val) * w;
                        }
                        felt_t r0, r1, r2, r3;
                        r0.val = tg_monty_reduce_4p2(s0);
                        r1.val = tg_monty_reduce_4p2(s1);
                        r2.val = tg_monty_reduce_4p2(s2);
                        r3.val = tg_monty_reduce_4p2(s3);
                        mult0 += r0;
                        mult1 += r1;
                        mult2 += r2;
                        mult3 += r3;
                    }
                    if (m < nMult) {
                        uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                        for (; m < nMult; m++) {
                            felt_t v0, v1, v2, v3;
                            load_felt_quad(s_mult_col[m], q, aligned16, v0, v1, v2, v3);
                            const uint64_t w = s_mult_weight[m].val;
                            s0 += static_cast<uint64_t>(v0.val) * w;
                            s1 += static_cast<uint64_t>(v1.val) * w;
                            s2 += static_cast<uint64_t>(v2.val) * w;
                            s3 += static_cast<uint64_t>(v3.val) * w;
                        }
                        felt_t r0, r1, r2, r3;
                        r0.val = tg_monty_reduce_4p2(s0);
                        r1.val = tg_monty_reduce_4p2(s1);
                        r2.val = tg_monty_reduce_4p2(s2);
                        r3.val = tg_monty_reduce_4p2(s3);
                        mult0 += r0;
                        mult1 += r1;
                        mult2 += r2;
                        mult3 += r3;
                    }
                }

                if (writeFirst) {
                    const size_t idx0 = startIdx0 + (q << 1);
                    FirstLayerCircuitValues f0{mult0, mult1, denom0, denom1};
                    FirstLayerCircuitValues f1{mult2, mult3, denom2, denom3};
                    f0.store(numeratorValues0, denominatorValues0, idx0, outputHeight0);
                    f1.store(numeratorValues0, denominatorValues0, idx0 + 1u, outputHeight0);
                    colIndex0[startPair0 + q] = colIdx;
                }

                CircuitValues out1;
                out1.numeratorZero = denom1 * mult0 + denom0 * mult1;
                out1.denominatorZero = denom0 * denom1;
                out1.numeratorOne = denom3 * mult2 + denom2 * mult3;
                out1.denominatorOne = denom2 * denom3;

                const size_t restricted1 = startIdx1 + q;
                out1.store(outLayer1, restricted1, outputHeight1);

                if ((numQuads & 3u) && (q == numQuads - 1u)) {
                    CircuitValues pad = CircuitValues::paddingValues();
                    pad.store(outLayer1, restricted1 + 1u, outputHeight1);
                    pad.store(outLayer1, restricted1 + 2u, outputHeight1);
                    colIndex1[(restricted1 >> 1) + 1u] = colIdx;
                }
                if (q & 1u) {
                    colIndex1[restricted1 >> 1] = colIdx;
                }
            }
            __syncthreads();
            continue;
        }

        // Generic fallback for > 64 value terms or > 32 mult terms.
        ext_t baseDenom = alpha + beta[0] * interactions.arg_indices[j];
        for (size_t k = valStart; k < valEnd; k++) {
            const felt_t vc = interactions.values_constants[k];
            if (vc.val != 0u) {
                baseDenom += beta[k - valStart + 1] * vc;
            }
        }

        for (size_t q = rowStart; q < numQuads; q += rowStride) {
            ext_t denom0 = baseDenom;
            ext_t denom1 = baseDenom;
            ext_t denom2 = baseDenom;
            ext_t denom3 = baseDenom;

            for (size_t k = valStart; k < valEnd; k++) {
                const size_t cwStart = interactions.values_col_weights_ptr[k];
                const size_t cwEnd = interactions.values_col_weights_ptr[k + 1];
                if (cwStart < cwEnd) {
                    felt_t acc0 = felt_t::zero();
                    felt_t acc1 = felt_t::zero();
                    felt_t acc2 = felt_t::zero();
                    felt_t acc3 = felt_t::zero();
                    for (size_t l = cwStart; l < cwEnd; l++) {
                        const PairCol<felt_t> pc = interactions.values_col_weights[l];
                        const felt_t* colBase =
                            (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                        felt_t v0, v1, v2, v3;
                        load_felt_quad(colBase, q, aligned16, v0, v1, v2, v3);
                        if (pc.weight != kb31_t::one()) {
                            v0 *= pc.weight;
                            v1 *= pc.weight;
                            v2 *= pc.weight;
                            v3 *= pc.weight;
                        }
                        acc0 += v0;
                        acc1 += v1;
                        acc2 += v2;
                        acc3 += v3;
                    }
                    const ext_t bk = beta[k - valStart + 1];
                    denom0 += bk * acc0;
                    denom1 += bk * acc1;
                    denom2 += bk * acc2;
                    denom3 += bk * acc3;
                }
            }

            felt_t mult0 = multConst;
            felt_t mult1 = multConst;
            felt_t mult2 = multConst;
            felt_t mult3 = multConst;
            for (size_t k = multStart; k < multEnd; k++) {
                const PairCol<felt_t> pc = interactions.mult_col_weights[k];
                const felt_t* colBase =
                    (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                felt_t v0, v1, v2, v3;
                load_felt_quad(colBase, q, aligned16, v0, v1, v2, v3);
                if (pc.weight != kb31_t::one()) {
                    v0 *= pc.weight;
                    v1 *= pc.weight;
                    v2 *= pc.weight;
                    v3 *= pc.weight;
                }
                mult0 += v0;
                mult1 += v1;
                mult2 += v2;
                mult3 += v3;
            }
            if (!isSend) {
                mult0 = felt_t::zero() - mult0;
                mult1 = felt_t::zero() - mult1;
                mult2 = felt_t::zero() - mult2;
                mult3 = felt_t::zero() - mult3;
            }

            if (writeFirst) {
                const size_t idx0 = startIdx0 + (q << 1);
                FirstLayerCircuitValues f0{mult0, mult1, denom0, denom1};
                FirstLayerCircuitValues f1{mult2, mult3, denom2, denom3};
                f0.store(numeratorValues0, denominatorValues0, idx0, outputHeight0);
                f1.store(numeratorValues0, denominatorValues0, idx0 + 1u, outputHeight0);
                colIndex0[startPair0 + q] = colIdx;
            }

            CircuitValues out1;
            out1.numeratorZero = denom1 * mult0 + denom0 * mult1;
            out1.denominatorZero = denom0 * denom1;
            out1.numeratorOne = denom3 * mult2 + denom2 * mult3;
            out1.denominatorOne = denom2 * denom3;

            const size_t restricted1 = startIdx1 + q;
            out1.store(outLayer1, restricted1, outputHeight1);

            if ((numQuads & 3u) && (q == numQuads - 1u)) {
                CircuitValues pad = CircuitValues::paddingValues();
                pad.store(outLayer1, restricted1 + 1u, outputHeight1);
                pad.store(outLayer1, restricted1 + 2u, outputHeight1);
                colIndex1[(restricted1 >> 1) + 1u] = colIdx;
            }
            if (q & 1u) {
                colIndex1[restricted1 >> 1] = colIdx;
            }
        }
    }
}

namespace {
__device__ __forceinline__ uint32_t find_chip_for_block(
    const BatchedTracegenChipDesc<felt_t>* __restrict__ descs,
    uint32_t numChips,
    uint32_t bid) {
    uint32_t lo = 0u;
    uint32_t hi = numChips;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (descs[mid].first_block <= bid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}
} // namespace

__global__ __launch_bounds__(256, 3) void populateLastCircuitLayerBatched(
    const BatchedTracegenChipDesc<felt_t>* __restrict__ descs,
    uint32_t numChips,
    const uint32_t* __restrict__ startIndices,
    uint32_t* __restrict__ colIndex,
    felt_t* __restrict__ numeratorValues,
    ext_t* __restrict__ denominatorValues,
    ext_t alpha,
    const ext_t* const __restrict__ beta,
    size_t outputHeight) {

    const uint32_t bid = blockIdx.x;
    const uint32_t c = find_chip_for_block(descs, numChips, bid);
    const BatchedTracegenChipDesc<felt_t> desc = descs[c];
    const uint32_t localBid = bid - desc.first_block;
    const size_t bx = localBid / desc.num_interactions;
    const size_t j = localBid - bx * desc.num_interactions;
    const size_t i = bx * 256u + threadIdx.x;

    const Interactions<felt_t> interactions = desc.interactions;
    const felt_t* const preprocessed = desc.preprocessed;
    const felt_t* const main = desc.main;
    const size_t traceHeight = desc.trace_height;
    const size_t halfTraceHeight = (traceHeight == 0) ? 1 : ((traceHeight + 1) >> 1);
    const size_t colIdx = j + desc.interaction_offset;
    const size_t startIdx = static_cast<size_t>(startIndices[colIdx]) << 1;

    if (desc.is_padding != 0u) {
        if (i < halfTraceHeight) {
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
        return;
    }

    __shared__ const felt_t* s_val_col[MAX_SMEM_VAL_TERMS];
    __shared__ ext_t s_val_coeff[MAX_SMEM_VAL_TERMS];
    __shared__ const felt_t* s_mult_col[MAX_SMEM_MULT_TERMS];
    __shared__ felt_t s_mult_weight[MAX_SMEM_MULT_TERMS];
    __shared__ ext_t s_base_denom;

    const size_t valStart = interactions.values_ptr[j];
    const size_t valEnd = interactions.values_ptr[j + 1];
    const size_t multStart = interactions.multiplicities_ptr[j];
    const size_t multEnd = interactions.multiplicities_ptr[j + 1];
    const bool isSend = interactions.is_send[j];
    const felt_t multConst = interactions.mult_constants[j];

    const size_t totalValTerms = (valStart < valEnd)
        ? (interactions.values_col_weights_ptr[valEnd] -
           interactions.values_col_weights_ptr[valStart])
        : 0u;
    const size_t numMultTerms = multEnd - multStart;
    const bool useFast =
        (totalValTerms <= MAX_SMEM_VAL_TERMS) && (numMultTerms <= MAX_SMEM_MULT_TERMS);

    if (useFast) {
        if (threadIdx.x == 0u) {
            ext_t bd = alpha + beta[0] * interactions.arg_indices[j];
            uint32_t out_t = 0u;
            for (size_t k = valStart; k < valEnd; k++) {
                const ext_t bk = beta[k - valStart + 1];
                const felt_t vc = interactions.values_constants[k];
                if (vc.val != 0u) {
                    bd += bk * vc;
                }
                const size_t cwStart = interactions.values_col_weights_ptr[k];
                const size_t cwEnd = interactions.values_col_weights_ptr[k + 1];
                for (size_t l = cwStart; l < cwEnd; l++) {
                    const PairCol<felt_t> pc = interactions.values_col_weights[l];
                    s_val_col[out_t] =
                        (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                    s_val_coeff[out_t] = (pc.weight == kb31_t::one()) ? bk : (bk * pc.weight);
                    out_t++;
                }
            }
            s_base_denom = bd;
            for (size_t m = 0u; m < numMultTerms; m++) {
                const PairCol<felt_t> pc = interactions.mult_col_weights[multStart + m];
                s_mult_col[m] =
                    (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                s_mult_weight[m] = isSend ? pc.weight : (felt_t::zero() - pc.weight);
            }
        }
        __syncthreads();

        if (i >= halfTraceHeight) {
            return;
        }

        const ext_t baseDenom = s_base_denom;
        const felt_t multConstSigned = isSend ? multConst : (felt_t::zero() - multConst);
        const uint32_t nVal = static_cast<uint32_t>(totalValTerms);
        const uint32_t nMult = static_cast<uint32_t>(numMultTerms);

        ext_t denom0 = baseDenom;
        ext_t denom1 = baseDenom;

        uint32_t t = 0u;
        for (; t + 3u < nVal; t += 4u) {
            uint64_t a0[4] = {0, 0, 0, 0};
            uint64_t a1[4] = {0, 0, 0, 0};
#pragma unroll
            for (uint32_t u = 0u; u < 4u; u++) {
                const uint2 pair = reinterpret_cast<const uint2*>(s_val_col[t + u])[i];
                const ext_t cCoeff = s_val_coeff[t + u];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint64_t ck = cCoeff.value[k].val;
                    a0[k] += static_cast<uint64_t>(pair.x) * ck;
                    a1[k] += static_cast<uint64_t>(pair.y) * ck;
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                felt_t r0, r1;
                r0.val = tg_monty_reduce_4p2(a0[k]);
                r1.val = tg_monty_reduce_4p2(a1[k]);
                denom0.value[k] += r0;
                denom1.value[k] += r1;
            }
        }
        if (t < nVal) {
            uint64_t a0[4] = {0, 0, 0, 0};
            uint64_t a1[4] = {0, 0, 0, 0};
            for (; t < nVal; t++) {
                const uint2 pair = reinterpret_cast<const uint2*>(s_val_col[t])[i];
                const ext_t cCoeff = s_val_coeff[t];
#pragma unroll
                for (int k = 0; k < 4; k++) {
                    const uint64_t ck = cCoeff.value[k].val;
                    a0[k] += static_cast<uint64_t>(pair.x) * ck;
                    a1[k] += static_cast<uint64_t>(pair.y) * ck;
                }
            }
#pragma unroll
            for (int k = 0; k < 4; k++) {
                felt_t r0, r1;
                r0.val = tg_monty_reduce_4p2(a0[k]);
                r1.val = tg_monty_reduce_4p2(a1[k]);
                denom0.value[k] += r0;
                denom1.value[k] += r1;
            }
        }

        felt_t mult0 = multConstSigned;
        felt_t mult1 = multConstSigned;
        if (nMult > 0u) {
            uint32_t m = 0u;
            for (; m + 3u < nMult; m += 4u) {
                uint64_t s0 = 0, s1 = 0;
#pragma unroll
                for (uint32_t u = 0u; u < 4u; u++) {
                    const uint2 pair = reinterpret_cast<const uint2*>(s_mult_col[m + u])[i];
                    const uint64_t w = s_mult_weight[m + u].val;
                    s0 += static_cast<uint64_t>(pair.x) * w;
                    s1 += static_cast<uint64_t>(pair.y) * w;
                }
                felt_t r0, r1;
                r0.val = tg_monty_reduce_4p2(s0);
                r1.val = tg_monty_reduce_4p2(s1);
                mult0 += r0;
                mult1 += r1;
            }
            if (m < nMult) {
                uint64_t s0 = 0, s1 = 0;
                for (; m < nMult; m++) {
                    const uint2 pair = reinterpret_cast<const uint2*>(s_mult_col[m])[i];
                    const uint64_t w = s_mult_weight[m].val;
                    s0 += static_cast<uint64_t>(pair.x) * w;
                    s1 += static_cast<uint64_t>(pair.y) * w;
                }
                felt_t r0, r1;
                r0.val = tg_monty_reduce_4p2(s0);
                r1.val = tg_monty_reduce_4p2(s1);
                mult0 += r0;
                mult1 += r1;
            }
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
        return;
    }

    if (i >= halfTraceHeight) {
        return;
    }

    ext_t baseDenom = alpha + beta[0] * interactions.arg_indices[j];
    for (size_t k = valStart; k < valEnd; k++) {
        const felt_t vc = interactions.values_constants[k];
        if (vc.val != 0u) {
            baseDenom += beta[k - valStart + 1] * vc;
        }
    }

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
            const ext_t bk = beta[k - valStart + 1];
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

__global__ __launch_bounds__(256, 3) void populateFirstAndTransitionBatched(
    const BatchedTracegenChipDesc<felt_t>* __restrict__ descs,
    uint32_t numChips,
    const uint32_t* __restrict__ startIndices0,
    uint32_t* __restrict__ colIndex0,
    felt_t* __restrict__ numeratorValues0,
    ext_t* __restrict__ denominatorValues0,
    const uint32_t* __restrict__ startIndices1,
    uint32_t* __restrict__ colIndex1,
    ext_t* __restrict__ outLayer1,
    const uint32_t* __restrict__ startIndices2,
    uint32_t* __restrict__ colIndex2,
    ext_t* __restrict__ outLayer2,
    ext_t alpha,
    const ext_t* const __restrict__ beta,
    size_t outputHeight0,
    size_t outputHeight1,
    size_t outputHeight2) {

    constexpr size_t TILES_PER_BLOCK = 4u;

    const uint32_t bid = blockIdx.x;
    const uint32_t c = find_chip_for_block(descs, numChips, bid);
    const BatchedTracegenChipDesc<felt_t> desc = descs[c];
    const uint32_t localBid = bid - desc.first_block;
    const size_t bx = localBid / desc.num_interactions;
    const size_t j = localBid - bx * desc.num_interactions;

    const bool writeFirst = (numeratorValues0 != nullptr);
    const bool writeL2 = (outLayer2 != nullptr);
    const Interactions<felt_t> interactions = desc.interactions;
    const felt_t* const preprocessed = desc.preprocessed;
    const felt_t* const main = desc.main;
    const size_t traceHeight = desc.trace_height;
    const size_t colIdx = j + desc.interaction_offset;
    const size_t startPair1 = static_cast<size_t>(startIndices1[colIdx]);
    const size_t startIdx1 = startPair1 << 1;
    const size_t startPair2 = writeL2 ? static_cast<size_t>(startIndices2[colIdx]) : 0u;
    const size_t startIdx2 = startPair2 << 1;

    if (desc.is_padding != 0u) {
        if (bx == 0u && threadIdx.x == 0u) {
            if (writeFirst) {
                const size_t startPair0 = static_cast<size_t>(startIndices0[colIdx]);
                const size_t startIdx0 = startPair0 << 1;
                FirstLayerCircuitValues p0 = FirstLayerCircuitValues::paddingValues();
                p0.store(numeratorValues0, denominatorValues0, startIdx0 + 0, outputHeight0);
                p0.store(numeratorValues0, denominatorValues0, startIdx0 + 1, outputHeight0);
                p0.store(numeratorValues0, denominatorValues0, startIdx0 + 2, outputHeight0);
                p0.store(numeratorValues0, denominatorValues0, startIdx0 + 3, outputHeight0);
                colIndex0[startPair0 + 0] = colIdx;
                colIndex0[startPair0 + 1] = colIdx;
            }
            CircuitValues p1 = CircuitValues::paddingValues();
            p1.store(outLayer1, startIdx1 + 0, outputHeight1);
            p1.store(outLayer1, startIdx1 + 1, outputHeight1);
            p1.store(outLayer1, startIdx1 + 2, outputHeight1);
            p1.store(outLayer1, startIdx1 + 3, outputHeight1);
            colIndex1[startPair1 + 0] = colIdx;
            colIndex1[startPair1 + 1] = colIdx;
            if (writeL2) {
                p1.store(outLayer2, startIdx2 + 0, outputHeight2);
                p1.store(outLayer2, startIdx2 + 1, outputHeight2);
                p1.store(outLayer2, startIdx2 + 2, outputHeight2);
                p1.store(outLayer2, startIdx2 + 3, outputHeight2);
                colIndex2[startPair2 + 0] = colIdx;
                colIndex2[startPair2 + 1] = colIdx;
            }
        }
        return;
    }

    __shared__ const felt_t* s_val_col[MAX_SMEM_VAL_TERMS];
    __shared__ ext_t s_val_coeff[MAX_SMEM_VAL_TERMS];
    __shared__ const felt_t* s_mult_col[MAX_SMEM_MULT_TERMS];
    __shared__ felt_t s_mult_weight[MAX_SMEM_MULT_TERMS];
    __shared__ ext_t s_base_denom;

    const size_t halfTraceHeight = traceHeight >> 1;
    const size_t numQuads = halfTraceHeight >> 1;
    const size_t numOcts = numQuads >> 1;
    const size_t valStart = interactions.values_ptr[j];
    const size_t valEnd = interactions.values_ptr[j + 1];
    const size_t multStart = interactions.multiplicities_ptr[j];
    const size_t multEnd = interactions.multiplicities_ptr[j + 1];
    const bool isSend = interactions.is_send[j];
    const felt_t multConst = interactions.mult_constants[j];

    const size_t startPair0 = writeFirst ? static_cast<size_t>(startIndices0[colIdx]) : 0u;
    const size_t startIdx0 = startPair0 << 1;

    const size_t totalValTerms = (valStart < valEnd)
        ? (interactions.values_col_weights_ptr[valEnd] -
           interactions.values_col_weights_ptr[valStart])
        : 0u;
    const size_t numMultTerms = multEnd - multStart;
    const bool useFast =
        (totalValTerms <= MAX_SMEM_VAL_TERMS) && (numMultTerms <= MAX_SMEM_MULT_TERMS);

    if (useFast) {
        if (threadIdx.x == 0u) {
            ext_t bd = alpha + beta[0] * interactions.arg_indices[j];
            uint32_t out_t = 0u;
            for (size_t k = valStart; k < valEnd; k++) {
                const ext_t bk = beta[k - valStart + 1];
                const felt_t vc = interactions.values_constants[k];
                if (vc.val != 0u) {
                    bd += bk * vc;
                }
                const size_t cwStart = interactions.values_col_weights_ptr[k];
                const size_t cwEnd = interactions.values_col_weights_ptr[k + 1];
                for (size_t l = cwStart; l < cwEnd; l++) {
                    const PairCol<felt_t> pc = interactions.values_col_weights[l];
                    s_val_col[out_t] =
                        (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                    s_val_coeff[out_t] = (pc.weight == kb31_t::one()) ? bk : (bk * pc.weight);
                    out_t++;
                }
            }
            s_base_denom = bd;
            for (size_t m = 0u; m < numMultTerms; m++) {
                const PairCol<felt_t> pc = interactions.mult_col_weights[multStart + m];
                s_mult_col[m] =
                    (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                s_mult_weight[m] = isSend ? pc.weight : (felt_t::zero() - pc.weight);
            }
        }
        __syncthreads();
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t half_lane = lane & 15u;
    const uint32_t is_hi = lane >> 4;
    const int src_lane = static_cast<int>((half_lane << 1) | is_hi);
    const uint32_t oct_lane = lane & 7u;
    const uint32_t oct_hi = (lane >> 3) & 1u;
    const int oct_src = static_cast<int>((oct_lane << 1) | oct_hi);

    const felt_t multConstSigned = isSend ? multConst : (felt_t::zero() - multConst);
    const uint32_t nVal = static_cast<uint32_t>(totalValTerms);
    const uint32_t nMult = static_cast<uint32_t>(numMultTerms);

    const size_t totalTilesX = (halfTraceHeight + 255u) >> 8;
    const size_t tileStart = bx * TILES_PER_BLOCK;
    const size_t tileEnd =
        (tileStart + TILES_PER_BLOCK < totalTilesX) ? (tileStart + TILES_PER_BLOCK) : totalTilesX;

    for (size_t cur_bx = tileStart; cur_bx < tileEnd; cur_bx++) {
        const size_t i = cur_bx * 256u + threadIdx.x;
        ext_t my_num = ext_t::zero();
        ext_t my_den = ext_t::zero();

        if (useFast) {
            if (i < halfTraceHeight) {
                ext_t denom0 = s_base_denom;
                ext_t denom1 = denom0;

                if (nVal > 0u) {
                    uint64_t a0[4] = {0, 0, 0, 0};
                    uint64_t a1[4] = {0, 0, 0, 0};
                    constexpr uint32_t KB_MOD_TG = 0x7f000001u;
                    auto fold_hi = [](uint64_t x) -> uint64_t {
                        uint32_t lo = static_cast<uint32_t>(x);
                        uint32_t hi = static_cast<uint32_t>(x >> 32);
                        hi = min(hi, hi - KB_MOD_TG);
                        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
                    };
                    uint32_t t = 0u;
                    for (; t + 1u < nVal; t += 2u) {
#pragma unroll
                        for (uint32_t u = 0u; u < 2u; u++) {
                            const uint2 pair =
                                __ldg(reinterpret_cast<const uint2*>(s_val_col[t + u]) + i);
                            const ext_t cCoeff = s_val_coeff[t + u];
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const uint32_t ck = cCoeff.value[k].val;
                                mad_wide(a0[k], pair.x, ck, a0[k]);
                                mad_wide(a1[k], pair.y, ck, a1[k]);
                            }
                        }
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            a0[k] = fold_hi(a0[k]);
                            a1[k] = fold_hi(a1[k]);
                        }
                    }
                    if (t < nVal) {
                        const uint2 pair = __ldg(reinterpret_cast<const uint2*>(s_val_col[t]) + i);
                        const ext_t cCoeff = s_val_coeff[t];
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            const uint32_t ck = cCoeff.value[k].val;
                            mad_wide(a0[k], pair.x, ck, a0[k]);
                            mad_wide(a1[k], pair.y, ck, a1[k]);
                        }
                    }
                    const ext_t bd = s_base_denom;
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        felt_t r0, r1;
                        r0.val = tg_monty_reduce_4p2(a0[k]);
                        r1.val = tg_monty_reduce_4p2(a1[k]);
                        denom0.value[k] = bd.value[k] + r0;
                        denom1.value[k] = bd.value[k] + r1;
                    }
                }

                felt_t mult0 = multConstSigned;
                felt_t mult1 = multConstSigned;
                if (nMult > 0u) {
                    uint64_t s0 = 0, s1 = 0;
                    constexpr uint32_t KB_MOD_TG = 0x7f000001u;
                    auto fold_hi = [](uint64_t x) -> uint64_t {
                        uint32_t lo = static_cast<uint32_t>(x);
                        uint32_t hi = static_cast<uint32_t>(x >> 32);
                        hi = min(hi, hi - KB_MOD_TG);
                        return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
                    };
                    uint32_t m = 0u;
                    for (; m + 1u < nMult; m += 2u) {
#pragma unroll
                        for (uint32_t u = 0u; u < 2u; u++) {
                            const uint2 pair =
                                __ldg(reinterpret_cast<const uint2*>(s_mult_col[m + u]) + i);
                            const uint32_t w = s_mult_weight[m + u].val;
                            mad_wide(s0, pair.x, w, s0);
                            mad_wide(s1, pair.y, w, s1);
                        }
                        s0 = fold_hi(s0);
                        s1 = fold_hi(s1);
                    }
                    if (m < nMult) {
                        const uint2 pair = __ldg(reinterpret_cast<const uint2*>(s_mult_col[m]) + i);
                        const uint32_t w = s_mult_weight[m].val;
                        mad_wide(s0, pair.x, w, s0);
                        mad_wide(s1, pair.y, w, s1);
                    }
                    felt_t r0, r1;
                    r0.val = tg_monty_reduce_4p2(s0);
                    r1.val = tg_monty_reduce_4p2(s1);
                    mult0 += r0;
                    mult1 += r1;
                }

                if (writeFirst) {
                    const size_t idx0 = startIdx0 + i;
                    FirstLayerCircuitValues f0{mult0, mult1, denom0, denom1};
                    f0.store(numeratorValues0, denominatorValues0, idx0, outputHeight0);
                    if ((i & 1u) == 0u) {
                        colIndex0[startPair0 + (i >> 1)] = colIdx;
                    }
                }

#pragma unroll
                for (int k = 0; k < 4; k++) {
                    uint64_t acc;
                    mul_wide(acc, denom1.value[k].val, mult0.val);
                    mad_wide(acc, denom0.value[k].val, mult1.val, acc);
                    my_num.value[k].val = tg_monty_reduce_4p2(acc);
                }
                my_den = denom0 * denom1;
            }
        } else if (i < halfTraceHeight) {
            ext_t baseDenom = alpha + beta[0] * interactions.arg_indices[j];
            for (size_t k = valStart; k < valEnd; k++) {
                const felt_t vc = interactions.values_constants[k];
                if (vc.val != 0u) {
                    baseDenom += beta[k - valStart + 1] * vc;
                }
            }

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
                        const uint2 pair = __ldg(reinterpret_cast<const uint2*>(colBase) + i);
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
                    const ext_t bk = beta[k - valStart + 1];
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
                const uint2 pair = __ldg(reinterpret_cast<const uint2*>(colBase) + i);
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

            if (writeFirst) {
                const size_t idx0 = startIdx0 + i;
                FirstLayerCircuitValues f0{mult0, mult1, denom0, denom1};
                f0.store(numeratorValues0, denominatorValues0, idx0, outputHeight0);
                if ((i & 1u) == 0u) {
                    colIndex0[startPair0 + (i >> 1)] = colIdx;
                }
            }

            my_num = denom1 * mult0 + denom0 * mult1;
            my_den = denom0 * denom1;
        }

        // Coalesced 32-lane store to outLayer1:
        // Lanes 0..15 gather even lanes (0, 2, ..., 30) and store numZero / denZero,
        // while lanes 16..31 gather odd lanes (1, 3, ..., 31) and store numOne / denOne.
        const ext_t num_s = tg_shfl_idx_ext(my_num, src_lane);
        const ext_t den_s = tg_shfl_idx_ext(my_den, src_lane);

        const size_t q_warp = (cur_bx * 256u + (threadIdx.x & ~31u)) >> 1;
        const size_t q_store = q_warp + half_lane;
        if (q_store < numQuads) {
            const size_t restricted1 = startIdx1 + q_store;
            const size_t plane_off = is_hi ? (2u * outputHeight1) : 0u;
            ext_t::store(outLayer1, plane_off + restricted1, num_s);
            ext_t::store(outLayer1, 4u * outputHeight1 + plane_off + restricted1, den_s);
            if (is_hi == 0u) {
                if ((numQuads & 3u) && (q_store == numQuads - 1u)) {
                    CircuitValues pad = CircuitValues::paddingValues();
                    pad.store(outLayer1, restricted1 + 1u, outputHeight1);
                    pad.store(outLayer1, restricted1 + 2u, outputHeight1);
                    colIndex1[(restricted1 >> 1) + 1u] = colIdx;
                }
                if (q_store & 1u) {
                    colIndex1[restricted1 >> 1] = colIdx;
                }
            }
        }

        // Fused L1 -> L2 transition in warp registers (eliminates L1 DRAM read in transition2).
        if (writeL2) {
            const ext_t partner_num = tg_shfl_xor_ext(num_s, 16);
            const ext_t partner_den = tg_shfl_xor_ext(den_s, 16);
            ext_t n2 = ext_t::zero();
            ext_t d2 = ext_t::zero();
            if (is_hi == 0u && q_store < numQuads) {
                n2 = ext_t::mul_add_pair(partner_den, num_s, den_s, partner_num);
                d2 = partner_den * den_s;
            }
            const ext_t n2_s = tg_shfl_idx_ext(n2, oct_src);
            const ext_t d2_s = tg_shfl_idx_ext(d2, oct_src);
            if (is_hi == 0u) {
                const size_t o_store = (q_warp >> 1) + oct_lane;
                if (o_store < numOcts) {
                    const size_t restricted2 = startIdx2 + o_store;
                    const size_t plane2 = oct_hi ? (2u * outputHeight2) : 0u;
                    ext_t::store(outLayer2, plane2 + restricted2, n2_s);
                    ext_t::store(outLayer2, 4u * outputHeight2 + plane2 + restricted2, d2_s);
                    if (oct_hi == 0u) {
                        if (numOcts == 1u) {
                            CircuitValues pad = CircuitValues::paddingValues();
                            pad.store(outLayer2, restricted2 + 1u, outputHeight2);
                            pad.store(outLayer2, restricted2 + 2u, outputHeight2);
                            pad.store(outLayer2, restricted2 + 3u, outputHeight2);
                            colIndex2[startPair2 + 0u] = colIdx;
                            colIndex2[startPair2 + 1u] = colIdx;
                        } else {
                            if ((numOcts & 3u) && (o_store == numOcts - 1u)) {
                                CircuitValues pad = CircuitValues::paddingValues();
                                pad.store(outLayer2, restricted2 + 1u, outputHeight2);
                                pad.store(outLayer2, restricted2 + 2u, outputHeight2);
                                colIndex2[(restricted2 >> 1) + 1u] = colIdx;
                            }
                            if (o_store & 1u) {
                                colIndex2[restricted2 >> 1] = colIdx;
                            }
                        }
                    }
                }
            }
        }
    }
}

extern "C" void* logup_gkr_populate_last_circuit_layer() {
    return (void*)populateLastCircuitLayer;
}

extern "C" void* logup_gkr_populate_last_circuit_layer_batched() {
    return (void*)populateLastCircuitLayerBatched;
}

extern "C" void* logup_gkr_populate_first_and_transition() {
    return (void*)populateFirstAndTransition;
}

extern "C" void* logup_gkr_populate_first_and_transition_batched() {
    return (void*)populateFirstAndTransitionBatched;
}
