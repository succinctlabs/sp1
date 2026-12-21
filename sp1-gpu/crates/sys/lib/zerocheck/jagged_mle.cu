#include "config.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"
#include "zerocheck/jagged_mle.cuh"

namespace {
__device__ __forceinline__ ext_t jm_shfl_xor_ext(ext_t v, int mask) {
    ext_t out;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        out.value[k].val = __shfl_xor_sync(0xffffffffu, v.value[k].val, mask);
    }
    return out;
}

__device__ __forceinline__ ext_t jm_shfl_idx_ext(ext_t v, int srcLane) {
    ext_t out;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        out.value[k].val = __shfl_sync(0xffffffffu, v.value[k].val, srcLane);
    }
    return out;
}

__device__ __forceinline__ ext_t jm_load_ext_ldg(const ext_t* ptr, size_t idx) {
    uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr + idx));
    ext_t out;
    out.value[0].val = v.x;
    out.value[1].val = v.y;
    out.value[2].val = v.z;
    out.value[3].val = v.w;
    return out;
}

#if __CUDA_ARCH__ >= 1000
__device__ __forceinline__ void
jm_load_ext_pair_ldg256(const ext_t* __restrict__ ptr, size_t pair_idx, ext_t& a, ext_t& b) {
    uint64_t q0, q1, q2, q3;
    asm("ld.global.nc.v4.b64 {%0, %1, %2, %3}, [%4];"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
        : "l"(ptr + (pair_idx << 1)));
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
} // namespace

template <typename F>
__global__ void fixLastVariableJagged(
    const JaggedMle<DenseBuffer<F>> inputJaggedMle,
    JaggedMle<DenseBuffer<ext_t>> outputJaggedMle,
    uint32_t length,
    uint32_t num_cols,
    ext_t alpha) {

    constexpr size_t CHUNK_SIZE = 2048;
    constexpr uint32_t MAX_SH_COLS = 256;

    const size_t g0 = (size_t)blockIdx.x * CHUNK_SIZE;
    if (g0 >= (size_t)length) {
        return;
    }
    const size_t g1 = min((size_t)length, g0 + CHUNK_SIZE);

    const uint32_t* __restrict__ in_starts = inputJaggedMle.startIndices;
    const uint32_t* __restrict__ out_starts = outputJaggedMle.startIndices;

    __shared__ uint32_t sh_meta[5];  // c0, c1, in_start, in_end, out_start
    __shared__ uint32_t sh_in[MAX_SH_COLS + 1];
    __shared__ uint32_t sh_out[MAX_SH_COLS];

    if (threadIdx.x == 0) {
        uint32_t c0 = upper_bound_u32(in_starts, num_cols + 1, (uint32_t)g0) - 1u;
        uint32_t c1 = upper_bound_u32(in_starts, num_cols + 1, (uint32_t)(g1 - 1)) - 1u;
        sh_meta[0] = c0;
        sh_meta[1] = c1;
        if (c0 == c1) {
            sh_meta[2] = __ldg(in_starts + c0);
            sh_meta[3] = __ldg(in_starts + c0 + 1);
            sh_meta[4] = __ldg(out_starts + c0);
        }
    }
    __syncthreads();

    const uint32_t c0 = sh_meta[0];
    const uint32_t c1 = sh_meta[1];

    if (c0 == c1) {
        const uint32_t in_start = sh_meta[2];
        const uint32_t in_end = sh_meta[3];
        const uint32_t out_start = sh_meta[4];
        const size_t out_base = ((size_t)out_start << 1) - (size_t)in_start;

        if constexpr (sizeof(F) == sizeof(ext_t)) {
            const ext_t* __restrict__ in_ptr = inputJaggedMle.denseData.data;
            ext_t* __restrict__ out_ptr = outputJaggedMle.denseData.data;
#if __CUDA_ARCH__ >= 1000
            if ((reinterpret_cast<uintptr_t>(in_ptr) & 31u) == 0u) {
                for (size_t i = g0 + threadIdx.x; i < g1; i += blockDim.x) {
                    ext_t v0, v1;
                    jm_load_ext_pair_ldg256(in_ptr, i, v0, v1);
                    ext_t::store(out_ptr, out_base + i, v0 + alpha * (v1 - v0));
                }
            } else
#endif
            {
                const uint32_t lane = threadIdx.x & 31u;
                const uint32_t warp_off = threadIdx.x & ~31u;
                const int dst_src_lane = (int)(((lane & 15u) << 1) | (lane >> 4));
                for (size_t base = g0 + warp_off; base < g1; base += blockDim.x) {
                    if (base + 32 <= g1) {
                        const size_t in_base = base << 1;
                        const ext_t a = jm_load_ext_ldg(in_ptr, in_base + lane);
                        const ext_t b = jm_load_ext_ldg(in_ptr, in_base + 32 + lane);
                        const ext_t peer = jm_shfl_xor_ext((lane & 1u) ? a : b, 1);
                        const ext_t v0 = (lane & 1u) ? peer : a;
                        const ext_t v1 = (lane & 1u) ? b : peer;
                        const ext_t res = v0 + alpha * (v1 - v0);
                        const ext_t out_val = jm_shfl_idx_ext(res, dst_src_lane);
                        ext_t::store(out_ptr, out_base + base + lane, out_val);
                    } else {
                        const size_t i = base + lane;
                        if (i < g1) {
                            inputJaggedMle.denseData.fixLastVariable(
                                outputJaggedMle.denseData, out_base + i, i << 1, (i << 1) | 1, alpha);
                        }
                    }
                }
            }
        } else {
            for (size_t i = g0 + threadIdx.x; i < g1; i += blockDim.x) {
                inputJaggedMle.denseData.fixLastVariable(
                    outputJaggedMle.denseData, out_base + i, i << 1, (i << 1) | 1, alpha);
            }
        }
        if (threadIdx.x == 0 && g1 == (size_t)in_end && (((in_end - in_start) & 3u) != 0u)) {
            inputJaggedMle.denseData.pad(outputJaggedMle.denseData, out_base + in_end);
            inputJaggedMle.denseData.pad(outputJaggedMle.denseData, out_base + in_end + 1);
        }
        return;
    }

    const uint32_t kcols = c1 - c0 + 1u;
    const bool use_sh = (kcols <= MAX_SH_COLS);
    if (use_sh) {
        for (uint32_t t = threadIdx.x; t <= kcols; t += blockDim.x) {
            sh_in[t] = __ldg(in_starts + c0 + t);
        }
        for (uint32_t t = threadIdx.x; t < kcols; t += blockDim.x) {
            sh_out[t] = __ldg(out_starts + c0 + t);
        }
        __syncthreads();
    }

    if constexpr (sizeof(F) == sizeof(ext_t)) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp_off = threadIdx.x & ~31u;
        const int dst_src_lane = (int)(((lane & 15u) << 1) | (lane >> 4));
        const ext_t* __restrict__ in_ptr = inputJaggedMle.denseData.data;
        ext_t* __restrict__ out_ptr = outputJaggedMle.denseData.data;
#if __CUDA_ARCH__ >= 1000
        const bool aligned32 = (reinterpret_cast<uintptr_t>(in_ptr) & 31u) == 0u;
#endif

        for (size_t base = g0 + warp_off; base < g1; base += blockDim.x) {
            if (base + 32 <= g1) {
                ext_t out_val;
#if __CUDA_ARCH__ >= 1000
                if (aligned32) {
                    ext_t v0, v1;
                    jm_load_ext_pair_ldg256(in_ptr, base + lane, v0, v1);
                    out_val = v0 + alpha * (v1 - v0);
                } else
#endif
                {
                    const size_t in_base = base << 1;
                    const ext_t a = jm_load_ext_ldg(in_ptr, in_base + lane);
                    const ext_t b = jm_load_ext_ldg(in_ptr, in_base + 32 + lane);
                    const ext_t peer = jm_shfl_xor_ext((lane & 1u) ? a : b, 1);
                    const ext_t v0 = (lane & 1u) ? peer : a;
                    const ext_t v1 = (lane & 1u) ? b : peer;
                    const ext_t res = v0 + alpha * (v1 - v0);
                    out_val = jm_shfl_idx_ext(res, dst_src_lane);
                }

                uint32_t w_in_start = 0u, w_in_end = 0u, w_out_start = 0u;
                if (lane == 0u) {
                    if (use_sh) {
                        uint32_t loc = upper_bound_u32(sh_in, kcols + 1u, (uint32_t)base) - 1u;
                        w_in_start = sh_in[loc];
                        w_in_end = sh_in[loc + 1u];
                        w_out_start = sh_out[loc];
                    } else {
                        uint32_t loc =
                            upper_bound_u32(in_starts + c0, kcols + 1u, (uint32_t)base) - 1u;
                        uint32_t col = c0 + loc;
                        w_in_start = __ldg(in_starts + col);
                        w_in_end = __ldg(in_starts + col + 1u);
                        w_out_start = __ldg(out_starts + col);
                    }
                }
                w_in_start = __shfl_sync(0xffffffffu, w_in_start, 0);
                w_in_end = __shfl_sync(0xffffffffu, w_in_end, 0);
                w_out_start = __shfl_sync(0xffffffffu, w_out_start, 0);

                if (base + 32 <= (size_t)w_in_end) {
                    const size_t rowIdx = (base - (size_t)w_in_start) + lane;
                    const size_t restrictedIndex = ((size_t)w_out_start << 1) + rowIdx;
                    ext_t::store(out_ptr, restrictedIndex, out_val);
                    const uint32_t interactionHeight = w_in_end - w_in_start;
                    if (lane == 31u && ((interactionHeight & 3u) != 0u) &&
                        (base + 32 == (size_t)w_in_end)) {
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 1);
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 2);
                    }
                } else {
                    const size_t i = base + lane;
                    uint32_t in_start, in_end, out_start;
                    if (use_sh) {
                        uint32_t loc = upper_bound_u32(sh_in, kcols + 1u, (uint32_t)i) - 1u;
                        in_start = sh_in[loc];
                        in_end = sh_in[loc + 1u];
                        out_start = sh_out[loc];
                    } else {
                        uint32_t loc =
                            upper_bound_u32(in_starts + c0, kcols + 1u, (uint32_t)i) - 1u;
                        uint32_t col = c0 + loc;
                        in_start = __ldg(in_starts + col);
                        in_end = __ldg(in_starts + col + 1u);
                        out_start = __ldg(out_starts + col);
                    }
                    const size_t rowIdx = i - (size_t)in_start;
                    const size_t restrictedIndex = ((size_t)out_start << 1) + rowIdx;
                    ext_t::store(out_ptr, restrictedIndex, out_val);
                    const uint32_t interactionHeight = in_end - in_start;
                    if (((interactionHeight & 3u) != 0u) &&
                        (rowIdx + 1u == (size_t)interactionHeight)) {
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 1);
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 2);
                    }
                }
            } else {
                const size_t i = base + lane;
                if (i < g1) {
                    uint32_t in_start, in_end, out_start;
                    if (use_sh) {
                        uint32_t loc = upper_bound_u32(sh_in, kcols + 1u, (uint32_t)i) - 1u;
                        in_start = sh_in[loc];
                        in_end = sh_in[loc + 1u];
                        out_start = sh_out[loc];
                    } else {
                        uint32_t loc =
                            upper_bound_u32(in_starts + c0, kcols + 1u, (uint32_t)i) - 1u;
                        uint32_t col = c0 + loc;
                        in_start = __ldg(in_starts + col);
                        in_end = __ldg(in_starts + col + 1u);
                        out_start = __ldg(out_starts + col);
                    }
                    const size_t rowIdx = i - (size_t)in_start;
                    const size_t restrictedIndex = ((size_t)out_start << 1) + rowIdx;
                    inputJaggedMle.denseData.fixLastVariable(
                        outputJaggedMle.denseData, restrictedIndex, i << 1, (i << 1) | 1, alpha);
                    const uint32_t interactionHeight = in_end - in_start;
                    if (((interactionHeight & 3u) != 0u) &&
                        (rowIdx + 1u == (size_t)interactionHeight)) {
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 1);
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 2);
                    }
                }
            }
        }
        return;
    }

    {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp_off = threadIdx.x & ~31u;
        for (size_t base = g0 + warp_off; base < g1; base += blockDim.x) {
            if (base + 32 <= g1) {
                uint32_t w_in_start = 0u, w_in_end = 0u, w_out_start = 0u;
                if (lane == 0u) {
                    if (use_sh) {
                        uint32_t loc = upper_bound_u32(sh_in, kcols + 1u, (uint32_t)base) - 1u;
                        w_in_start = sh_in[loc];
                        w_in_end = sh_in[loc + 1u];
                        w_out_start = sh_out[loc];
                    } else {
                        uint32_t loc =
                            upper_bound_u32(in_starts + c0, kcols + 1u, (uint32_t)base) - 1u;
                        uint32_t col = c0 + loc;
                        w_in_start = __ldg(in_starts + col);
                        w_in_end = __ldg(in_starts + col + 1u);
                        w_out_start = __ldg(out_starts + col);
                    }
                }
                w_in_start = __shfl_sync(0xffffffffu, w_in_start, 0);
                w_in_end = __shfl_sync(0xffffffffu, w_in_end, 0);
                w_out_start = __shfl_sync(0xffffffffu, w_out_start, 0);

                if (base + 32 <= (size_t)w_in_end) {
                    const size_t i = base + lane;
                    const size_t rowIdx = (base - (size_t)w_in_start) + lane;
                    const size_t restrictedIndex = ((size_t)w_out_start << 1) + rowIdx;
                    inputJaggedMle.denseData.fixLastVariable(
                        outputJaggedMle.denseData, restrictedIndex, i << 1, (i << 1) | 1, alpha);
                    const uint32_t interactionHeight = w_in_end - w_in_start;
                    if (lane == 31u && ((interactionHeight & 3u) != 0u) &&
                        (base + 32 == (size_t)w_in_end)) {
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 1);
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 2);
                    }
                    continue;
                }
            }
            const size_t i = base + lane;
            if (i < g1) {
                uint32_t in_start, in_end, out_start;
                if (use_sh) {
                    uint32_t loc = upper_bound_u32(sh_in, kcols + 1u, (uint32_t)i) - 1u;
                    in_start = sh_in[loc];
                    in_end = sh_in[loc + 1u];
                    out_start = sh_out[loc];
                } else {
                    uint32_t loc = upper_bound_u32(in_starts + c0, kcols + 1u, (uint32_t)i) - 1u;
                    uint32_t col = c0 + loc;
                    in_start = __ldg(in_starts + col);
                    in_end = __ldg(in_starts + col + 1u);
                    out_start = __ldg(out_starts + col);
                }
                const size_t rowIdx = i - (size_t)in_start;
                const size_t restrictedIndex = ((size_t)out_start << 1) + rowIdx;
                inputJaggedMle.denseData.fixLastVariable(
                    outputJaggedMle.denseData, restrictedIndex, i << 1, (i << 1) | 1, alpha);
                const uint32_t interactionHeight = in_end - in_start;
                if (((interactionHeight & 3u) != 0u) && (rowIdx + 1u == (size_t)interactionHeight)) {
                    inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 1);
                    inputJaggedMle.denseData.pad(outputJaggedMle.denseData, restrictedIndex + 2);
                }
            }
        }
    }
}

// Folds the last two variables in one pass over the input without reading or
// writing `colIndex`; `n_quads` is the input pair count / 2.
template <typename F>
__global__ void fixLastTwoVariablesJagged(
    const JaggedMle<DenseBuffer<F>> inputJaggedMle,
    JaggedMle<DenseBuffer<ext_t>> outputJaggedMle,
    uint32_t n_quads,
    uint32_t num_cols,
    ext_t alpha_1,
    ext_t alpha_2) {

    constexpr size_t CHUNK_SIZE = 2048;
    constexpr uint32_t MAX_SH_COLS = 256;

    const size_t g0 = (size_t)blockIdx.x * CHUNK_SIZE;
    if (g0 >= (size_t)n_quads) {
        return;
    }
    const size_t g1 = min((size_t)n_quads, g0 + CHUNK_SIZE);

    const ext_t one_m_a1 = ext_t::one() - alpha_1;
    const ext_t one_m_a2 = ext_t::one() - alpha_2;
    const ext_t w00 = one_m_a1 * one_m_a2;
    const ext_t w01 = alpha_1 * one_m_a2;
    const ext_t w10 = one_m_a1 * alpha_2;
    const ext_t w11 = alpha_1 * alpha_2;

    const uint32_t* __restrict__ in_starts = inputJaggedMle.startIndices;
    const uint32_t* __restrict__ out_starts = outputJaggedMle.startIndices;

    __shared__ uint32_t sh_meta[5];
    __shared__ uint32_t sh_in[MAX_SH_COLS + 1];
    __shared__ uint32_t sh_out[MAX_SH_COLS];

    if (threadIdx.x == 0) {
        uint32_t c0 = upper_bound_u32(in_starts, num_cols + 1, (uint32_t)(g0 << 1)) - 1u;
        uint32_t c1 = upper_bound_u32(in_starts, num_cols + 1, (uint32_t)((g1 - 1) << 1)) - 1u;
        sh_meta[0] = c0;
        sh_meta[1] = c1;
        if (c0 == c1) {
            sh_meta[2] = __ldg(in_starts + c0);
            sh_meta[3] = __ldg(in_starts + c0 + 1);
            sh_meta[4] = __ldg(out_starts + c0);
        }
    }
    __syncthreads();

    const uint32_t c0 = sh_meta[0];
    const uint32_t c1 = sh_meta[1];

    if (c0 == c1) {
        const uint32_t in_start = sh_meta[2];
        const uint32_t in_end = sh_meta[3];
        const uint32_t out_start = sh_meta[4];
        const uint32_t interactionHeight = in_end - in_start;
        if ((in_start & 1u) || (interactionHeight & 1u)) {
            __trap();
        }
        const size_t out_base = ((size_t)out_start << 1) - (size_t)(in_start >> 1);

        for (size_t q = g0 + threadIdx.x; q < g1; q += blockDim.x) {
            inputJaggedMle.denseData.fixLastTwoVariablesWeighted(
                outputJaggedMle.denseData, out_base + q, q << 2, w00, w01, w10, w11);
        }
        if (threadIdx.x == 0 && (g1 << 1) == (size_t)in_end) {
            const size_t realQuads = interactionHeight >> 1;
            const size_t hp1 = ((interactionHeight + 3u) >> 2) << 1;
            const size_t hp2 = ((hp1 + 3u) >> 2) << 1;
            const size_t totalElems = hp2 << 1;
            const size_t outStartElems = (size_t)out_start << 1;
            for (size_t t = realQuads; t < totalElems; t++) {
                inputJaggedMle.denseData.pad(outputJaggedMle.denseData, outStartElems + t);
            }
        }
        return;
    }

    const uint32_t kcols = c1 - c0 + 1u;
    const bool use_sh = (kcols <= MAX_SH_COLS);
    if (use_sh) {
        for (uint32_t t = threadIdx.x; t <= kcols; t += blockDim.x) {
            sh_in[t] = __ldg(in_starts + c0 + t);
        }
        for (uint32_t t = threadIdx.x; t < kcols; t += blockDim.x) {
            sh_out[t] = __ldg(out_starts + c0 + t);
        }
        __syncthreads();
    }

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_off = threadIdx.x & ~31u;
    for (size_t base = g0 + warp_off; base < g1; base += blockDim.x) {
        if (base + 32 <= g1) {
            uint32_t w_in_start = 0u, w_in_end = 0u, w_out_start = 0u;
            if (lane == 0u) {
                const uint32_t pair0 = (uint32_t)(base << 1);
                if (use_sh) {
                    uint32_t loc = upper_bound_u32(sh_in, kcols + 1u, pair0) - 1u;
                    w_in_start = sh_in[loc];
                    w_in_end = sh_in[loc + 1u];
                    w_out_start = sh_out[loc];
                } else {
                    uint32_t loc = upper_bound_u32(in_starts + c0, kcols + 1u, pair0) - 1u;
                    uint32_t col = c0 + loc;
                    w_in_start = __ldg(in_starts + col);
                    w_in_end = __ldg(in_starts + col + 1u);
                    w_out_start = __ldg(out_starts + col);
                }
            }
            w_in_start = __shfl_sync(0xffffffffu, w_in_start, 0);
            w_in_end = __shfl_sync(0xffffffffu, w_in_end, 0);
            w_out_start = __shfl_sync(0xffffffffu, w_out_start, 0);

            if (((base + 32) << 1) <= (size_t)w_in_end) {
                const uint32_t interactionHeight = w_in_end - w_in_start;
                if ((w_in_start & 1u) || (interactionHeight & 1u)) {
                    __trap();
                }
                const size_t q = base + lane;
                const size_t outStartElems = (size_t)w_out_start << 1;
                const size_t quadRow = (base - (size_t)(w_in_start >> 1)) + lane;
                inputJaggedMle.denseData.fixLastTwoVariablesWeighted(
                    outputJaggedMle.denseData, outStartElems + quadRow, q << 2, w00, w01, w10, w11);
                if (lane == 31u && ((base + 32) << 1) == (size_t)w_in_end) {
                    const size_t realQuads = interactionHeight >> 1;
                    const size_t hp1 = ((interactionHeight + 3u) >> 2) << 1;
                    const size_t hp2 = ((hp1 + 3u) >> 2) << 1;
                    const size_t totalElems = hp2 << 1;
                    for (size_t t = realQuads; t < totalElems; t++) {
                        inputJaggedMle.denseData.pad(outputJaggedMle.denseData, outStartElems + t);
                    }
                }
                continue;
            }
        }
        const size_t q = base + lane;
        if (q < g1) {
            const size_t pairIdx = q << 1;
            uint32_t in_start, in_end, out_start;
            if (use_sh) {
                uint32_t loc = upper_bound_u32(sh_in, kcols + 1u, (uint32_t)pairIdx) - 1u;
                in_start = sh_in[loc];
                in_end = sh_in[loc + 1u];
                out_start = sh_out[loc];
            } else {
                uint32_t loc = upper_bound_u32(in_starts + c0, kcols + 1u, (uint32_t)pairIdx) - 1u;
                uint32_t col = c0 + loc;
                in_start = __ldg(in_starts + col);
                in_end = __ldg(in_starts + col + 1u);
                out_start = __ldg(out_starts + col);
            }
            const uint32_t interactionHeight = in_end - in_start;
            if (interactionHeight & 1u) {
                __trap();
            }
            const size_t quadRow = (pairIdx - (size_t)in_start) >> 1;
            const size_t outStartElems = (size_t)out_start << 1;
            inputJaggedMle.denseData.fixLastTwoVariablesWeighted(
                outputJaggedMle.denseData,
                outStartElems + quadRow,
                pairIdx << 1,
                w00,
                w01,
                w10,
                w11);
            const size_t realQuads = interactionHeight >> 1;
            if (quadRow + 1u == realQuads) {
                const size_t hp1 = ((interactionHeight + 3u) >> 2) << 1;
                const size_t hp2 = ((hp1 + 3u) >> 2) << 1;
                const size_t totalElems = hp2 << 1;
                for (size_t t = realQuads; t < totalElems; t++) {
                    inputJaggedMle.denseData.pad(outputJaggedMle.denseData, outStartElems + t);
                }
            }
        }
    }
}

__global__ void initializeJaggedInfo(
    JaggedMle<InfoBuffer> jaggedMle,
    const uint64_t* values,
    uint32_t length,
    uint32_t num_info) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < length;
         i += blockDim.x * gridDim.x) {
        uint32_t c = upper_bound_u32(jaggedMle.startIndices, num_info + 1, i) - 1;
        jaggedMle.denseData.data[i << 1] = values[c];
        jaggedMle.denseData.data[i << 1 | 1] = values[c];
        jaggedMle.colIndex[i] = c;
    }
}

__global__ void fixLastVariableJaggedInfo(
    const JaggedMle<InfoBuffer> inputJaggedMle,
    JaggedMle<InfoBuffer> outputJaggedMle,
    uint32_t length) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < length;
         i += blockDim.x * gridDim.x) {
        inputJaggedMle.fixLastVariableTwoPaddingInfo(outputJaggedMle, i);
    }
}

template <typename F>
__global__ void jaggedEvalChunked(
    const JaggedMle<DenseBuffer<F>> inputJaggedMle,
    const ext_t* __restrict__ row_coefficient,
    const ext_t* __restrict__ col_coefficient,
    uint32_t L,
    uint32_t num_cols,
    ext_t* __restrict__ output_evals) {

    inputJaggedMle.evaluate(row_coefficient, col_coefficient, L, num_cols, output_evals);
}

extern "C" void* initialize_jagged_info() { return (void*)initializeJaggedInfo; }

extern "C" void* fix_last_variable_jagged_felt() { return (void*)fixLastVariableJagged<felt_t>; }
extern "C" void* fix_last_variable_jagged_ext() { return (void*)fixLastVariableJagged<ext_t>; }
extern "C" void* fix_last_two_variables_jagged_felt() {
    return (void*)fixLastTwoVariablesJagged<felt_t>;
}
extern "C" void* fix_last_variable_jagged_info() { return (void*)fixLastVariableJaggedInfo; }

extern "C" void* jagged_eval_kernel_chunked_felt() { return (void*)jaggedEvalChunked<felt_t>; }
extern "C" void* jagged_eval_kernel_chunked_ext() { return (void*)jaggedEvalChunked<ext_t>; }