#include <stdio.h>
#include "poseidon2/poseidon2_kb31_16.cuh"
#include "poseidon2/poseidon2.cuh"
#include "poseidon2/poseidon2_bn254_3.cuh"
#include "poseidon2/duplex_challenger_warp16.cuh"

template <typename Hasher_t, typename HashParams, typename HasherState_t>
__global__ void leafHash(
    Hasher_t hasher,
    kb31_t* input,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t widths,
    size_t tree_height) {
    HasherState_t state;

    size_t matrixHeight = 1 << tree_height;
    for (size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x; idx < matrixHeight;
         idx += blockDim.x * gridDim.x) {
        state.absorbRow(hasher, input, idx, widths, matrixHeight);
        size_t digestIdx = idx + (matrixHeight - 1);
        state.finalize(hasher, digests[digestIdx]);
    }
}

// Leaf hashing that absorbs a whole RATE block at a time. Consuming RATE elements at once makes 
// every state index compile-time constant and lets the RATE loads issue together.
template <typename Hasher_t, typename HashParams>
__global__ void leafHashPacked(
    Hasher_t hasher,
    const typename HashParams::F_t* __restrict__ input,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t widths,
    size_t tree_height) {
    using F_t = typename HashParams::F_t;
    using FDW_t = poseidon2::FDW_t<HashParams>;
    constexpr int WIDTH = HashParams::WIDTH;
    constexpr int RATE = HashParams::RATE;

    const size_t matrixHeight = (size_t)1 << tree_height;
    for (size_t idx = (blockIdx.x * blockDim.x) + threadIdx.x; idx < matrixHeight;
         idx += blockDim.x * gridDim.x) {
        __align__(16) F_t state[WIDTH];
#pragma unroll
        for (int i = 0; i < WIDTH; i++) {
            state[i].set_to_zero();
        }

        const F_t* column = input + idx;
        size_t j = 0;
        for (; j + RATE <= widths; j += RATE) {
#pragma unroll
            for (int k = 0; k < RATE; k++) {
                state[k] = column[k * matrixHeight];
            }
            column += RATE * matrixHeight;
            hasher.permute(state, state);
        }
        const size_t rem = widths - j;
        if (rem != 0) {
#pragma unroll
            for (int k = 0; k < RATE; k++) {
                if ((size_t)k < rem) {
                    state[k] = column[k * matrixHeight];
                }
            }
            hasher.permute(state, state);
        }

        *reinterpret_cast<FDW_t*>(digests[idx + (matrixHeight - 1)]) =
            *reinterpret_cast<FDW_t*>(state);
    }
}

// Warp-independent fused leaf hashing + bottom-5 Merkle compression for KoalaBear16.
// Parameterized by CHUNKS in {2, 4}:
//   - CHUNKS = 4: 256 leaves -> 8 stored digests/warp, 3 KiB dynamic SMEM/warp (6 KiB/CTA ->
//     14 CTAs/SM = 28 warps/SM for w=8, 12 CTAs/SM = 24 warps/SM for general w).
//   - CHUNKS = 2: 128 leaves -> 4 stored digests/warp, 2 KiB dynamic SMEM/warp (4 KiB/CTA ->
//     16 CTAs/SM = 32 warps/SM for h=16..17 w=8 trees, 1.7x-2.1x faster than 512/warp).
// Uses binary-carry reduction + pure warp-shuffle right-half forwarding and upper levels (zero
// __syncthreads(), zero SMEM on levels above the carry stack).
// Must be launched with blockDim.x == 32 * warps_per_block,
// dynamic smem == (CHUNKS == 2 ? 2048 : 3072) * warps_per_block,
// and gridDim.x == (1 << stored_height) / ((2 * CHUNKS) * warps_per_block).
template <
    typename Hasher_t,
    typename HashParams,
    bool WIDTH_IS_8,
    uint32_t CHUNKS = 4u,
    uint32_t MIN_BLOCKS = 12u>
__global__ __launch_bounds__(64, MIN_BLOCKS) void leafHashAndCompressBottom5_256(
    Hasher_t /*hasher*/,
    const typename HashParams::F_t* __restrict__ input,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t widths,
    size_t tree_height) {
    static_assert(CHUNKS == 2u || CHUNKS == 4u, "CHUNKS must be 2 or 4");
    using F_t = typename HashParams::F_t;
    constexpr int WIDTH = HashParams::WIDTH;
    constexpr int RATE = HashParams::RATE;
    constexpr size_t BOTTOM = 5;
    constexpr uint32_t LEAVES_PER_WARP = CHUNKS * 64u;
    constexpr uint32_t OUT_PER_WARP = CHUNKS * 2u;
    constexpr uint32_t SLOTS = (CHUNKS == 2u) ? 2u : 3u;
    constexpr uint32_t MAX_CARRY = (CHUNKS == 2u) ? 1u : 2u;
    constexpr uint32_t REM_LEVELS = (CHUNKS == 2u) ? 3u : 2u;

    extern __shared__ uint4 s_mem[];

    const size_t matrixHeight = static_cast<size_t>(1) << tree_height;
    const size_t storedHeight = tree_height - BOTTOM;
    const size_t storedLeafBase = (static_cast<size_t>(1) << storedHeight) - 1;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t warps_per_block = blockDim.x >> 5;
    const size_t global_warp = static_cast<size_t>(blockIdx.x) * warps_per_block + warp_id;
    const size_t warpLeafBase = global_warp * LEAVES_PER_WARP;

    // SLOTS * 1 KiB per warp: (SLOTS - 1) carry slots + 1 leaf-sub0 slot, 64 uint4 each.
    uint4* const s_warp = s_mem + static_cast<size_t>(warp_id) * (SLOTS * 64u);
    uint4* const s_leaf = s_warp + (SLOTS - 1u) * 64u;

    auto hash_leaf = [&](size_t leafIdx, F_t state[WIDTH]) {
        const F_t* column = input + leafIdx;
        if constexpr (WIDTH_IS_8) {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k].val = __ldg(reinterpret_cast<const uint32_t*>(column + k * matrixHeight));
            }
#pragma unroll
            for (int i = 8; i < WIDTH; i++) {
                state[i].set_to_zero();
            }
            Hasher_t::permute_inline_digest(state);
        } else {
#pragma unroll
            for (int i = 0; i < WIDTH; i++) {
                state[i].set_to_zero();
            }
#pragma unroll 1
            for (size_t j = 0; j < widths; j += RATE) {
                const size_t n = (widths - j < static_cast<size_t>(RATE))
                                     ? (widths - j)
                                     : static_cast<size_t>(RATE);
                if (n == static_cast<size_t>(RATE)) {
#pragma unroll
                    for (int k = 0; k < RATE; k++) {
                        state[k].val =
                            __ldg(reinterpret_cast<const uint32_t*>(column + k * matrixHeight));
                    }
                } else {
#pragma unroll
                    for (int k = 0; k < RATE; k++) {
                        if (static_cast<size_t>(k) < n) {
                            state[k].val =
                                __ldg(reinterpret_cast<const uint32_t*>(column + k * matrixHeight));
                        }
                    }
                }
                column += RATE * matrixHeight;
                const bool need_lo = (j + 2 * static_cast<size_t>(RATE) > widths);
                const bool need_hi = (j + static_cast<size_t>(RATE) < widths);
                Hasher_t::permute_inline_masked(state, need_lo, need_hi);
            }
        }
    };

    auto store_digest = [&](uint4* dst, const F_t state[WIDTH]) {
        dst[2u * lane + 0u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        dst[2u * lane + 1u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    };

    // Compress 32 left digests in s_left (SMEM) + 32 right digests in state[0..7] (registers)
    // -> 32 parent digests in state[0..7] across all 32 lanes (100% SIMD, zero divergence).
    auto compress_smem_and_reg = [&](const uint4* s_left, F_t state[WIDTH]) {
        const uint32_t src_l = (lane & 15u) << 1;
        const uint32_t src_r = src_l | 1u;
        uint32_t tmp_l[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t v = state[k].val;
            tmp_l[k] = __shfl_sync(0xffffffffu, v, src_l);
            state[8 + k].val = __shfl_sync(0xffffffffu, v, src_r);
        }
        __syncwarp();
        if (lane < 16u) {
            const uint4 a0 = s_left[4u * lane + 0u];
            const uint4 a1 = s_left[4u * lane + 1u];
            const uint4 b0 = s_left[4u * lane + 2u];
            const uint4 b1 = s_left[4u * lane + 3u];
            state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
            state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
            state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
            state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
        } else {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k].val = tmp_l[k];
            }
        }
        Hasher_t::permute_inline_digest(state);
    };

    F_t state[WIDTH];

    // Binary-carry reduction across CHUNKS chunks of 64 leaves -> 32 digests at level MAX_CARRY.
#pragma unroll 1
    for (uint32_t c = 0u; c < CHUNKS; c++) {
        const size_t eBase = warpLeafBase + static_cast<size_t>(c) * 64u;
#pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; sub++) {
            hash_leaf(eBase + static_cast<size_t>(sub) * 32u + lane, state);
            if (sub == 0u) {
                store_digest(s_leaf, state);
            }
        }
        const uint32_t carries = static_cast<uint32_t>(__ffs(~c) - 1);
#pragma unroll 1
        for (uint32_t lvl = 0u; lvl <= carries; lvl++) {
            const uint4* s_left = (lvl == 0u) ? s_leaf : (s_warp + (lvl - 1u) * 64u);
            compress_smem_and_reg(s_left, state);
        }
        if (carries < MAX_CARRY) {
            store_digest(s_warp + carries * 64u, state);
        }
    }

    // Remaining levels via pure warp shuffles (32 -> ... -> OUT_PER_WARP digests).
#pragma unroll 1
    for (uint32_t r = 0u; r < REM_LEVELS; r++) {
        const uint32_t half = 16u >> r;
        const uint32_t src_l = (lane & (half - 1u)) << 1;
        const uint32_t src_r = src_l | 1u;
        uint32_t tmp_l[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t v = state[k].val;
            tmp_l[k] = __shfl_sync(0xffffffffu, v, src_l);
            state[8 + k].val = __shfl_sync(0xffffffffu, v, src_r);
        }
        if (lane < half) {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k].val = tmp_l[k];
            }
            Hasher_t::permute_inline_digest(state);
        }
    }
    if (lane < OUT_PER_WARP) {
        s_warp[2u * lane + 0u] =
            make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        s_warp[2u * lane + 1u] =
            make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    }
    __syncwarp();
    if (lane < OUT_PER_WARP * 2u) {
        uint4* out_dst4 = reinterpret_cast<uint4*>(
            digests[storedLeafBase + global_warp * OUT_PER_WARP]);
        out_dst4[lane] = s_warp[lane];
    }
}

// High-parallelism 64-leaf-per-block variant for small/medium FRI trees (height 10..16, width == 8).
// Exposes 16x more blocks than 1024-leaf blocks to saturate all 170 SMs on RTX 5090, uses 2 KiB
// SMEM, and needs only a single __syncthreads() (all 5 compress levels run inside Warp 0).
// Must be launched with blockDim.x == 64 and gridDim.x == (1 << stored_height) / 2.
template <typename Hasher_t, typename HashParams>
__global__ __launch_bounds__(64, 16) void leafHashAndCompressBottom5_64_w8(
    Hasher_t /*hasher*/,
    const typename HashParams::F_t* __restrict__ input,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t /*widths*/,
    size_t tree_height) {
    using F_t = typename HashParams::F_t;
    constexpr int WIDTH = HashParams::WIDTH;
    constexpr size_t BOTTOM = 5;

    __shared__ uint4 s_dig4[128];

    const size_t matrixHeight = static_cast<size_t>(1) << tree_height;
    const size_t storedHeight = tree_height - BOTTOM;
    const size_t storedLeafBase = (static_cast<size_t>(1) << storedHeight) - 1;

    const uint32_t tid = threadIdx.x;
    const size_t leafIdx = static_cast<size_t>(blockIdx.x) * 64u + tid;

    F_t state[WIDTH];
    const F_t* column = input + leafIdx;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        state[k].val = __ldg(reinterpret_cast<const uint32_t*>(column + k * matrixHeight));
    }
#pragma unroll
    for (int i = 8; i < WIDTH; i++) {
        state[i].set_to_zero();
    }
    Hasher_t::permute_inline_digest(state);

    s_dig4[2u * tid + 0u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
    s_dig4[2u * tid + 1u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    __syncthreads();

    if (tid < 32u) {
#pragma unroll 1
        for (int lvl = 0; lvl < 5; lvl++) {
            const uint32_t half = 32u >> lvl;
            if (tid < half) {
                const uint4 a0 = s_dig4[4u * tid + 0u];
                const uint4 a1 = s_dig4[4u * tid + 1u];
                const uint4 b0 = s_dig4[4u * tid + 2u];
                const uint4 b1 = s_dig4[4u * tid + 3u];
                state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
                state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
                state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
                state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
                Hasher_t::permute_inline_digest(state);
            }
            __syncwarp();
            if (tid < half) {
                s_dig4[2u * tid + 0u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
                s_dig4[2u * tid + 1u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
            }
            __syncwarp();
        }
        if (tid < 4u) {
            uint4* out_dst4 = reinterpret_cast<uint4*>(
                digests[storedLeafBase + static_cast<size_t>(blockIdx.x) * 2u]);
            out_dst4[tid] = s_dig4[tid];
        }
    }
}

// Single-block fused leaf hash + full tree compression for small trees (tree_height <= 9).
// Launched with gridDim.x == 1, blockDim.x == (1 << tree_height).
template <typename Hasher_t, typename HashParams>
__global__ void leafHashAndCompressFull(
    Hasher_t hasher,
    const typename HashParams::F_t* __restrict__ input,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t widths,
    size_t tree_height) {
    using F_t = typename HashParams::F_t;
    using FDW_t = poseidon2::FDW_t<HashParams>;
    constexpr int WIDTH = HashParams::WIDTH;
    constexpr int RATE = HashParams::RATE;

    const size_t matrixHeight = (size_t)1 << tree_height;
    const size_t idx = threadIdx.x;
    if (idx < matrixHeight) {
        __align__(16) F_t state[WIDTH];
#pragma unroll
        for (int i = 0; i < WIDTH; i++) {
            state[i].set_to_zero();
        }
        const F_t* column = input + idx;
        size_t j = 0;
        for (; j + RATE <= widths; j += RATE) {
#pragma unroll
            for (int k = 0; k < RATE; k++) {
                state[k] = column[k * matrixHeight];
            }
            column += RATE * matrixHeight;
            hasher.permute(state, state);
        }
        const size_t rem = widths - j;
        if (rem != 0) {
#pragma unroll
            for (int k = 0; k < RATE; k++) {
                if ((size_t)k < rem) {
                    state[k] = column[k * matrixHeight];
                }
            }
            hasher.permute(state, state);
        }
        *reinterpret_cast<FDW_t*>(digests[idx + (matrixHeight - 1)]) =
            *reinterpret_cast<FDW_t*>(state);
    }
    __syncthreads();

    for (int k = static_cast<int>(tree_height) - 1; k >= 0; k--) {
        const size_t layerLen = (size_t)1 << k;
        if (idx < layerLen) {
            const size_t nodeIdx = idx + (layerLen - 1);
            hasher.compress(digests[(nodeIdx << 1) + 1], digests[(nodeIdx << 1) + 2], digests[nodeIdx]);
        }
        __syncthreads();
    }
}

// Single-block fused compression of levels start_layer down to 0 (start_layer <= 9).
// Launched with gridDim.x == 1, blockDim.x == (1 << start_layer).
template <typename Hasher_t, typename HashParams>
__global__ void compressTopLevels(
    Hasher_t hasher,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t start_layer) {
    const size_t tid = threadIdx.x;
    for (int k = static_cast<int>(start_layer); k >= 0; k--) {
        const size_t layerLen = (size_t)1 << k;
        if (tid < layerLen) {
            const size_t nodeIdx = tid + (layerLen - 1);
            hasher.compress(digests[(nodeIdx << 1) + 1], digests[(nodeIdx << 1) + 2], digests[nodeIdx]);
        }
        __syncthreads();
    }
}

// SMEM-cached, uint4-vectorized top-levels compression for KoalaBear16 (start_layer <= 9).
// Reads children from global memory only once at start_layer, caches intermediate levels in 24 KiB
// ping-pong SMEM (zero global re-reads), and uses __syncwarp() once active threads <= 32.
template <typename Hasher_t, typename HashParams>
__global__ __launch_bounds__(512, 1) void compressTopLevelsKb16(
    Hasher_t /*hasher*/,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t start_layer) {
    using F_t = typename HashParams::F_t;
    constexpr int WIDTH = HashParams::WIDTH;

    __shared__ uint4 s_a[1024]; // up to 512 digests
    __shared__ uint4 s_b[512];  // up to 256 digests

    const uint32_t tid = threadIdx.x;
    const int k0 = static_cast<int>(start_layer);

    {
        const size_t layerLen = static_cast<size_t>(1) << k0;
        if (tid < layerLen) {
            const size_t nodeIdx = tid + (layerLen - 1);
            const uint4* src = reinterpret_cast<const uint4*>(digests[(nodeIdx << 1) + 1]);
            const uint4 a0 = __ldg(src + 0);
            const uint4 a1 = __ldg(src + 1);
            const uint4 b0 = __ldg(src + 2);
            const uint4 b1 = __ldg(src + 3);
            F_t state[WIDTH];
            state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
            state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
            state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
            state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
            Hasher_t::permute_inline_digest(state);
            const uint4 o0 = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
            const uint4 o1 = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
            uint4* dst = reinterpret_cast<uint4*>(digests[nodeIdx]);
            dst[0] = o0;
            dst[1] = o1;
            s_a[2u * tid + 0u] = o0;
            s_a[2u * tid + 1u] = o1;
        }
        __syncthreads();
    }

    int step = 0;
    for (int k = k0 - 1; k >= 0; k--, step++) {
        const uint32_t layerLen = 1u << k;
        uint4* src = (step & 1) ? s_b : s_a;
        uint4* dst_s = (step & 1) ? s_a : s_b;
        if (k <= 4 && tid >= 32u) {
            return;
        }
        if (tid < layerLen) {
            const uint4 a0 = src[4u * tid + 0u];
            const uint4 a1 = src[4u * tid + 1u];
            const uint4 b0 = src[4u * tid + 2u];
            const uint4 b1 = src[4u * tid + 3u];
            F_t state[WIDTH];
            state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
            state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
            state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
            state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
            Hasher_t::permute_inline_digest(state);
            const uint4 o0 = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
            const uint4 o1 = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
            const size_t nodeIdx = tid + (static_cast<size_t>(layerLen) - 1);
            uint4* dst = reinterpret_cast<uint4*>(digests[nodeIdx]);
            dst[0] = o0;
            dst[1] = o1;
            dst_s[2u * tid + 0u] = o0;
            dst_s[2u * tid + 1u] = o1;
        }
        if (k > 5) {
            __syncthreads();
        } else if (k == 5) {
            __syncthreads();
        } else if (k > 0) {
            __syncwarp();
        }
    }
}

// Fused multi-level Merkle compression for KoalaBear16: compresses `num_levels` (1..=4) consecutive
// tree layers starting at `top_layer` (where `top_layer >= 8`) using 256 threads per block and
// 12 KiB ping-pong SMEM. Eliminates intermediate global reads and cuts kernel launches up to 4x.
// Launched with blockDim.x == 256, gridDim.x == (1 << top_layer) / 256.
template <typename Hasher_t, typename HashParams>
__global__ __launch_bounds__(256, 4) void compressMultiLevelsKb16(
    Hasher_t /*hasher*/,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t top_layer,
    size_t num_levels) {
    using F_t = typename HashParams::F_t;
    constexpr int WIDTH = HashParams::WIDTH;

    __shared__ uint4 s_a[512]; // 256 digests
    __shared__ uint4 s_b[256]; // 128 digests

    const uint32_t tid = threadIdx.x;
    {
        const size_t layerLen = static_cast<size_t>(1) << top_layer;
        const size_t pos = static_cast<size_t>(blockIdx.x) * 256u + tid;
        const size_t nodeIdx = pos + (layerLen - 1);
        const uint4* src = reinterpret_cast<const uint4*>(digests[(nodeIdx << 1) + 1]);
        const uint4 a0 = __ldg(src + 0);
        const uint4 a1 = __ldg(src + 1);
        const uint4 b0 = __ldg(src + 2);
        const uint4 b1 = __ldg(src + 3);
        F_t state[WIDTH];
        state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
        state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
        state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
        state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
        Hasher_t::permute_inline_digest(state);
        const uint4 o0 = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        const uint4 o1 = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
        uint4* dst = reinterpret_cast<uint4*>(digests[nodeIdx]);
        dst[0] = o0;
        dst[1] = o1;
        if (num_levels > 1) {
            s_a[2u * tid + 0u] = o0;
            s_a[2u * tid + 1u] = o1;
        }
    }

    for (size_t lvl = 1; lvl < num_levels; lvl++) {
        __syncthreads();
        const uint32_t count = 256u >> lvl;
        uint4* src = (lvl & 1) ? s_a : s_b;
        uint4* dst_s = (lvl & 1) ? s_b : s_a;
        if (tid < count) {
            const uint4 a0 = src[4u * tid + 0u];
            const uint4 a1 = src[4u * tid + 1u];
            const uint4 b0 = src[4u * tid + 2u];
            const uint4 b1 = src[4u * tid + 3u];
            F_t state[WIDTH];
            state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
            state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
            state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
            state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
            Hasher_t::permute_inline_digest(state);
            const uint4 o0 = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
            const uint4 o1 = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
            const size_t layerLen = static_cast<size_t>(1) << (top_layer - lvl);
            const size_t pos = static_cast<size_t>(blockIdx.x) * count + tid;
            const size_t nodeIdx = pos + (layerLen - 1);
            uint4* dst = reinterpret_cast<uint4*>(digests[nodeIdx]);
            dst[0] = o0;
            dst[1] = o1;
            if (lvl + 1 < num_levels) {
                dst_s[2u * tid + 0u] = o0;
                dst_s[2u * tid + 1u] = o1;
            }
        }
    }
}

extern "C" void* leaf_hash_merkle_tree_koala_bear_16_kernel() {
    return (void*)leafHashPacked<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* leaf_hash_compress_bottom5_koala_bear_16_kernel() {
    return (void*)leafHashAndCompressBottom5_256<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear,
        false,
        4u,
        12u>;
}

extern "C" void* leaf_hash_compress_bottom5_w8_256_koala_bear_16_kernel() {
    return (void*)leafHashAndCompressBottom5_256<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear,
        true,
        4u,
        14u>;
}

extern "C" void* leaf_hash_compress_bottom5_w8_128_koala_bear_16_kernel() {
    return (void*)leafHashAndCompressBottom5_256<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear,
        true,
        2u,
        16u>;
}

extern "C" void* leaf_hash_compress_bottom5_w8_64_koala_bear_16_kernel() {
    return (void*)leafHashAndCompressBottom5_64_w8<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* leaf_hash_compress_full_koala_bear_16_kernel() {
    return (void*)
        leafHashAndCompressFull<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* compress_top_levels_koala_bear_16_kernel() {
    return (void*)
        compressTopLevelsKb16<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* compress_multi_levels_koala_bear_16_kernel() {
    return (void*)
        compressMultiLevelsKb16<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* compress_top_levels_bn254_kernel() {
    return (void*)compressTopLevels<poseidon2::Bn254Hasher, poseidon2_bn254_3::Bn254>;
}

extern "C" void* leaf_hash_merkle_tree_bn254_kernel() {
    return (void*)
        leafHash<poseidon2::Bn254Hasher, poseidon2_bn254_3::Bn254, poseidon2::Bn254HasherState>;
}

template <typename Hasher_t, typename HashParams, typename HasherState_t>
__global__ void compress(
    Hasher_t hasher,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t layer_height) {
    size_t layerLength = 1 << layer_height;
    for (int i = (blockIdx.x * blockDim.x) + threadIdx.x; i < layerLength;
         i += blockDim.x * gridDim.x) {
        size_t idx = i + (layerLength - 1);
        size_t leftIdx = (idx << 1) + 1;
        size_t rightIdx = leftIdx + 1;
        hasher.compress(digests[leftIdx], digests[rightIdx], digests[idx]);
    }
}

template <typename Hasher_t, typename HashParams>
__global__ __launch_bounds__(256, 4) void compressKb16(
    Hasher_t /*hasher*/,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t layer_height) {
    using F_t = typename HashParams::F_t;
    constexpr int WIDTH = HashParams::WIDTH;
    const size_t layerLength = static_cast<size_t>(1) << layer_height;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < layerLength;
         i += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const size_t idx = i + (layerLength - 1);
        const uint4* src = reinterpret_cast<const uint4*>(digests[(idx << 1) + 1]);
        const uint4 a0 = __ldg(src + 0);
        const uint4 a1 = __ldg(src + 1);
        const uint4 b0 = __ldg(src + 2);
        const uint4 b1 = __ldg(src + 3);
        F_t state[WIDTH];
        state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
        state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
        state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
        state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
        Hasher_t::permute_inline_digest(state);
        uint4* dst = reinterpret_cast<uint4*>(digests[idx]);
        dst[0] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        dst[1] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
    }
}

extern "C" void* compress_merkle_tree_koala_bear_16_kernel() {
    return (void*)compressKb16<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* compress_merkle_tree_bn254_kernel() {
    return (void*)
        compress<poseidon2::Bn254Hasher, poseidon2_bn254_3::Bn254, poseidon2::Bn254HasherState>;
}


// Walks the stored levels of a (possibly truncated) tree. For a truncated tree the caller
// shifts the leaf indices down to the stored leaf level (`index_shift`) and offsets the
// output past the recomputed bottom siblings (`path_offset`); `path_stride` stays full.
template <typename Hasher_t, typename HashParams, typename HasherState_t>
__global__ void computePaths(
    typename HashParams::F_t (*paths)[HashParams::DIGEST_WIDTH],
    size_t path_stride,
    size_t path_offset,
    size_t* indices,
    size_t index_shift,
    size_t numIndices,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t stored_height) {
    for (int i = (blockIdx.x * blockDim.x) + threadIdx.x; i < numIndices;
         i += blockDim.x * gridDim.x) {
        size_t idx = ((size_t)1 << stored_height) - 1 + (indices[i] >> index_shift);
        for (int k = 0; k < stored_height; k++) {
            size_t siblingIdx = ((idx - 1) ^ 1) + 1;
            size_t parentIdx = (idx - 1) >> 1;
            typename HashParams::F_t* digest = digests[siblingIdx];
            typename HashParams::F_t* path_digest = paths[i * path_stride + path_offset + k];
#pragma unroll
            for (int j = 0; j < HashParams::DIGEST_WIDTH; j++) {
                path_digest[j] = digest[j];
            }
            idx = parentIdx;
        }
    }
}

// Recomputes the bottom `bottom_levels` path siblings of each query from the leaf data.
// One block per query: the block re-hashes the query's 2^bottom_levels-leaf subtree into
// shared memory and reduces it level by level.
template <typename Hasher_t, typename HashParams, typename HasherState_t>
__global__ void recomputeBottomPaths(
    Hasher_t hasher,
    kb31_t* input,
    typename HashParams::F_t (*paths)[HashParams::DIGEST_WIDTH],
    const size_t* __restrict__ indices,
    size_t index_shift,
    size_t numIndices,
    size_t widths,
    size_t tree_height,
    size_t bottom_levels) {
    using FDW_t = poseidon2::FDW_t<HashParams>;
    static_assert(
        sizeof(FDW_t) == HashParams::DIGEST_WIDTH * sizeof(typename HashParams::F_t),
        "digest slots must be tightly packed");
    extern __shared__ unsigned char smemRaw[];
    FDW_t* nodes = reinterpret_cast<FDW_t*>(smemRaw);

    size_t matrixHeight = (size_t)1 << tree_height;
    size_t subtreeLeaves = (size_t)1 << bottom_levels;

    for (size_t q = blockIdx.x; q < numIndices; q += gridDim.x) {
        size_t leafIdx = indices[q] >> index_shift;
        size_t base = (leafIdx >> bottom_levels) << bottom_levels;
        size_t local = leafIdx - base;

        for (size_t t = threadIdx.x; t < subtreeLeaves; t += blockDim.x) {
            HasherState_t state;
            state.absorbRow(hasher, input, base + t, widths, matrixHeight);
            state.finalize(hasher, nodes[t].v);
        }
        __syncthreads();

        size_t levelBase = 0;
        size_t levelLen = subtreeLeaves;
        for (size_t k = 0; k < bottom_levels; k++) {
            if (threadIdx.x == 0) {
                FDW_t* sibling = &nodes[levelBase + ((local >> k) ^ 1)];
                typename HashParams::F_t* path_digest = paths[q * tree_height + k];
#pragma unroll
                for (int j = 0; j < HashParams::DIGEST_WIDTH; j++) {
                    path_digest[j] = sibling->v[j];
                }
            }
            if (k + 1 == bottom_levels) {
                break;
            }
            size_t nextBase = levelBase + levelLen;
            for (size_t t = threadIdx.x; t < (levelLen >> 1); t += blockDim.x) {
                hasher.compress(
                    nodes[levelBase + 2 * t].v,
                    nodes[levelBase + 2 * t + 1].v,
                    nodes[nextBase + t].v);
            }
            __syncthreads();
            levelBase = nextBase;
            levelLen >>= 1;
        }
        // The next query reuses the shared slots; make sure this query's reads are done.
        __syncthreads();
    }
}


// Recomputes the bottom `bottom_levels` path siblings of each query from a compact
// `[numIndices, widths, 1 << bottom_levels]` subtrees buffer (generic / BN254).
template <typename Hasher_t, typename HashParams, typename HasherState_t>
__global__ void recomputeBottomPathsFromSubtrees(
    Hasher_t hasher,
    kb31_t* subtrees,
    typename HashParams::F_t (*paths)[HashParams::DIGEST_WIDTH],
    const size_t* __restrict__ indices,
    size_t index_shift,
    size_t numIndices,
    size_t widths,
    size_t tree_height,
    size_t bottom_levels) {
    using FDW_t = poseidon2::FDW_t<HashParams>;
    static_assert(
        sizeof(FDW_t) == HashParams::DIGEST_WIDTH * sizeof(typename HashParams::F_t),
        "digest slots must be tightly packed");
    extern __shared__ unsigned char smemRaw[];
    FDW_t* nodes = reinterpret_cast<FDW_t*>(smemRaw);

    const size_t subtreeLeaves = (size_t)1 << bottom_levels;
    const size_t mask = subtreeLeaves - 1;

    for (size_t q = blockIdx.x; q < numIndices; q += gridDim.x) {
        const size_t local = (indices[q] >> index_shift) & mask;
        kb31_t* qSubtree = subtrees + ((q * widths) << bottom_levels);

        for (size_t t = threadIdx.x; t < subtreeLeaves; t += blockDim.x) {
            HasherState_t state;
            state.absorbRow(hasher, qSubtree, static_cast<int>(t), widths, subtreeLeaves);
            state.finalize(hasher, nodes[t].v);
        }
        __syncthreads();

        size_t levelBase = 0;
        size_t levelLen = subtreeLeaves;
        for (size_t k = 0; k < bottom_levels; k++) {
            if (threadIdx.x == 0) {
                FDW_t* sibling = &nodes[levelBase + ((local >> k) ^ 1)];
                typename HashParams::F_t* path_digest = paths[q * tree_height + k];
#pragma unroll
                for (int j = 0; j < HashParams::DIGEST_WIDTH; j++) {
                    path_digest[j] = sibling->v[j];
                }
            }
            if (k + 1 == bottom_levels) {
                break;
            }
            size_t nextBase = levelBase + levelLen;
            for (size_t t = threadIdx.x; t < (levelLen >> 1); t += blockDim.x) {
                hasher.compress(
                    nodes[levelBase + 2 * t].v,
                    nodes[levelBase + 2 * t + 1].v,
                    nodes[nextBase + t].v);
            }
            __syncthreads();
            levelBase = nextBase;
            levelLen >>= 1;
        }
        __syncthreads();
    }
}

// Fast RATE-packed bottom path recomputation from compact `[numIndices, widths, 1 << bottom_levels]`
// query subtrees (KoalaBear16). Column stride is `1 << bottom_levels` (1 KB for 256 leaves),
// avoiding L2/TLB thrashing.
template <typename Hasher_t, typename HashParams>
__global__ void recomputeBottomPathsPackedFromSubtrees(
    Hasher_t hasher,
    const typename HashParams::F_t* __restrict__ subtrees,
    typename HashParams::F_t (*paths)[HashParams::DIGEST_WIDTH],
    const size_t* __restrict__ indices,
    size_t index_shift,
    size_t numIndices,
    size_t widths,
    size_t tree_height,
    size_t bottom_levels) {
    using F_t = typename HashParams::F_t;
    using FDW_t = poseidon2::FDW_t<HashParams>;
    constexpr int WIDTH = HashParams::WIDTH;
    constexpr int RATE = HashParams::RATE;
    static_assert(
        sizeof(FDW_t) == HashParams::DIGEST_WIDTH * sizeof(F_t),
        "digest slots must be tightly packed");
    extern __shared__ unsigned char smemRaw[];
    FDW_t* nodes = reinterpret_cast<FDW_t*>(smemRaw);

    const size_t subtreeLeaves = (size_t)1 << bottom_levels;
    const size_t mask = subtreeLeaves - 1;

    for (size_t q = blockIdx.x; q < numIndices; q += gridDim.x) {
        const size_t local = (indices[q] >> index_shift) & mask;
        const F_t* qSubtree = subtrees + ((q * widths) << bottom_levels);

        for (size_t t = threadIdx.x; t < subtreeLeaves; t += blockDim.x) {
            __align__(16) F_t state[WIDTH];
#pragma unroll
            for (int i = 0; i < WIDTH; i++) {
                state[i].set_to_zero();
            }
            const F_t* col = qSubtree + t;
            size_t j = 0;
            for (; j + RATE <= widths; j += RATE) {
#pragma unroll
                for (int k = 0; k < RATE; k++) {
                    state[k] = col[k * subtreeLeaves];
                }
                col += RATE * subtreeLeaves;
                hasher.permute(state, state);
            }
            const size_t rem = widths - j;
            if (rem != 0) {
#pragma unroll
                for (int k = 0; k < RATE; k++) {
                    if ((size_t)k < rem) {
                        state[k] = col[k * subtreeLeaves];
                    }
                }
                hasher.permute(state, state);
            }
            nodes[t] = *reinterpret_cast<FDW_t*>(state);
        }
        __syncthreads();

        size_t levelBase = 0;
        size_t levelLen = subtreeLeaves;
        for (size_t k = 0; k < bottom_levels; k++) {
            if (threadIdx.x == 0) {
                FDW_t* sibling = &nodes[levelBase + ((local >> k) ^ 1)];
                *reinterpret_cast<FDW_t*>(paths[q * tree_height + k]) = *sibling;
            }
            if (k + 1 == bottom_levels) {
                break;
            }
            size_t nextBase = levelBase + levelLen;
            for (size_t t = threadIdx.x; t < (levelLen >> 1); t += blockDim.x) {
                hasher.compress(
                    nodes[levelBase + 2 * t].v,
                    nodes[levelBase + 2 * t + 1].v,
                    nodes[nextBase + t].v);
            }
            __syncthreads();
            levelBase = nextBase;
            levelLen >>= 1;
        }
        __syncthreads();
    }
}


extern "C" void* compute_paths_merkle_tree_koala_bear_16_kernel() {
    return (void*)computePaths<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear,
        poseidon2::KoalaBearHasherState>;
}

extern "C" void* compute_paths_merkle_tree_bn254_kernel() {
    return (void*)
        computePaths<poseidon2::Bn254Hasher, poseidon2_bn254_3::Bn254, poseidon2::Bn254HasherState>;
}

// Half-warp-parallel bottom-5 path recomputation for KoalaBear16.
// Launched with blockDim.x == 512 (32 half-warps = 1 half-warp per leaf of the 32-leaf subtree)
// when bottom_levels == 5. Stages 32 columns x 32 leaves via 100% coalesced 128-byte loads into
// shared memory, runs 32 half-warp-16 Poseidon2 permutations concurrently, and reduces the 5
// bottom levels in half-warp-16 with zero single-thread bottlenecks.
__global__ void recomputeBottomPathsKoalaBear16Warp16(
    poseidon2::KoalaBearHasher hasher,
    const kb31_t* __restrict__ input,
    kb31_t (*paths)[poseidon2_kb31_16::KoalaBear::DIGEST_WIDTH],
    const size_t* __restrict__ indices,
    size_t index_shift,
    size_t numIndices,
    size_t widths,
    size_t tree_height,
    size_t bottom_levels) {
    using FDW_t = poseidon2::FDW_t<poseidon2_kb31_16::KoalaBear>;
    extern __shared__ unsigned char smemRaw[];
    FDW_t* nodes = reinterpret_cast<FDW_t*>(smemRaw);

    if (bottom_levels == 5 && blockDim.x == 512) {
        // 32 columns x 33 padded leaves = 4224 bytes, bank-conflict free for both coalesced writes
        // and per-leaf reads.
        __shared__ kb31_t s_tile[32][33];

        const size_t matrixHeight = (size_t)1 << tree_height;
        const uint32_t tid = threadIdx.x;
        const uint32_t lane32 = tid & 31u;
        const uint32_t lane16 = tid & 15u;
        const uint32_t hw = tid >> 4; // 0..31: one half-warp per leaf!

        for (size_t q = blockIdx.x; q < numIndices; q += gridDim.x) {
            const size_t leafIdx = indices[q] >> index_shift;
            const size_t base = (leafIdx >> 5) << 5;
            const size_t local = leafIdx - base;

            kb31_t state_lane = kb31_t::zero();
            const size_t fullCols = (widths / 8) * 8;
            for (size_t j_blk = 0; j_blk < widths; j_blk += 32) {
                const size_t blk_cols = (widths - j_blk < 32) ? (widths - j_blk) : 32;
                // Coalesced load: 512 threads load 32 cols x 32 leaves (2 loads/thread, 100% coalesced).
                const uint32_t leaf_l = tid & 31u;
                const uint32_t col0 = tid >> 5; // 0..15
                if (col0 < blk_cols) {
                    s_tile[col0][leaf_l] = input[(j_blk + col0) * matrixHeight + (base + leaf_l)];
                }
                const uint32_t col1 = col0 + 16u;
                if (col1 < blk_cols) {
                    s_tile[col1][leaf_l] = input[(j_blk + col1) * matrixHeight + (base + leaf_l)];
                }
                __syncthreads();

                for (size_t c = 0; c < blk_cols; c += 8) {
                    const size_t rem = blk_cols - c;
                    if (rem >= 8) {
                        if (lane16 < 8u) {
                            state_lane = s_tile[c + lane16][hw];
                        }
                        state_lane = sp1_duplex::poseidon2_permute_halfwarp16(state_lane, lane32);
                    } else {
                        if (lane16 < rem) {
                            state_lane = s_tile[c + lane16][hw];
                        }
                        state_lane = sp1_duplex::poseidon2_permute_halfwarp16(state_lane, lane32);
                    }
                }
                __syncthreads();
            }
            (void)fullCols;
            if (lane16 < 8u) {
                nodes[hw].v[lane16] = state_lane;
            }
            __syncthreads();

            size_t levelBase = 0;
            size_t levelLen = 32;
            for (size_t k = 0; k < 5; k++) {
                if (tid < 8u) {
                    const size_t sib = levelBase + ((local >> k) ^ 1);
                    paths[q * tree_height + k][tid] = nodes[sib].v[tid];
                }
                if (k == 4) {
                    break;
                }
                const size_t nextBase = levelBase + levelLen;
                const size_t pairs = levelLen >> 1;
                if (hw < pairs) {
                    const size_t child = levelBase + (hw << 1);
                    kb31_t v = (lane16 < 8u) ? nodes[child].v[lane16]
                                             : nodes[child + 1].v[lane16 - 8u];
                    v = sp1_duplex::poseidon2_permute_halfwarp16(v, lane32);
                    if (lane16 < 8u) {
                        nodes[nextBase + hw].v[lane16] = v;
                    }
                }
                __syncthreads();
                levelBase = nextBase;
                levelLen = pairs;
            }
            __syncthreads();
        }
        return;
    }

    // Generic fallback for non-5 bottom_levels.
    const size_t matrixHeight = (size_t)1 << tree_height;
    const size_t subtreeLeaves = (size_t)1 << bottom_levels;
    for (size_t q = blockIdx.x; q < numIndices; q += gridDim.x) {
        const size_t leafIdx = indices[q] >> index_shift;
        const size_t base = (leafIdx >> bottom_levels) << bottom_levels;
        const size_t local = leafIdx - base;
        for (size_t t = threadIdx.x; t < subtreeLeaves; t += blockDim.x) {
            __align__(16) kb31_t state[16];
#pragma unroll
            for (int i = 0; i < 16; i++) state[i].set_to_zero();
            const kb31_t* col = input + (base + t);
            size_t j = 0;
            for (; j + 8 <= widths; j += 8) {
#pragma unroll
                for (int k = 0; k < 8; k++) state[k] = col[k * matrixHeight];
                col += 8 * matrixHeight;
                hasher.permute(state, state);
            }
            const size_t rem = widths - j;
            if (rem != 0) {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    if ((size_t)k < rem) state[k] = col[k * matrixHeight];
                }
                hasher.permute(state, state);
            }
            nodes[t] = *reinterpret_cast<FDW_t*>(state);
        }
        __syncthreads();
        size_t levelBase = 0;
        size_t levelLen = subtreeLeaves;
        for (size_t k = 0; k < bottom_levels; k++) {
            if (threadIdx.x == 0) {
                FDW_t* sibling = &nodes[levelBase + ((local >> k) ^ 1)];
                *reinterpret_cast<FDW_t*>(paths[q * tree_height + k]) = *sibling;
            }
            if (k + 1 == bottom_levels) break;
            size_t nextBase = levelBase + levelLen;
            for (size_t t = threadIdx.x; t < (levelLen >> 1); t += blockDim.x) {
                hasher.compress(
                    nodes[levelBase + 2 * t].v,
                    nodes[levelBase + 2 * t + 1].v,
                    nodes[nextBase + t].v);
            }
            __syncthreads();
            levelBase = nextBase;
            levelLen >>= 1;
        }
        __syncthreads();
    }
}

// Half-warp-parallel bottom-5 path recomputation from compact `[numIndices, widths, 32]` subtrees
// for KoalaBear16. Launched with blockDim.x == 512 (32 half-warps = 1 half-warp per leaf) when
// bottom_levels == 5. Stages 32 columns x 32 leaves via 100% coalesced contiguous 128B loads into
// shared memory, runs 32 half-warp-16 Poseidon2 permutations concurrently, and reduces the 5 bottom
// levels in half-warp-16.
__global__ void recomputeBottomPathsFromSubtreesKoalaBear16Warp16(
    poseidon2::KoalaBearHasher hasher,
    const kb31_t* __restrict__ subtrees,
    kb31_t (*paths)[poseidon2_kb31_16::KoalaBear::DIGEST_WIDTH],
    const size_t* __restrict__ indices,
    size_t index_shift,
    size_t numIndices,
    size_t widths,
    size_t tree_height,
    size_t bottom_levels) {
    using FDW_t = poseidon2::FDW_t<poseidon2_kb31_16::KoalaBear>;
    extern __shared__ unsigned char smemRaw[];
    FDW_t* nodes = reinterpret_cast<FDW_t*>(smemRaw);

    if (bottom_levels == 5 && blockDim.x == 512) {
        __shared__ kb31_t s_tile[32][33];

        const uint32_t tid = threadIdx.x;
        const uint32_t lane32 = tid & 31u;
        const uint32_t lane16 = tid & 15u;
        const uint32_t hw = tid >> 4; // 0..31: one half-warp per leaf!

        for (size_t q = blockIdx.x; q < numIndices; q += gridDim.x) {
            const size_t local = (indices[q] >> index_shift) & 31u;
            const kb31_t* qSubtree = subtrees + ((q * widths) << 5);

            kb31_t state_lane = kb31_t::zero();
            for (size_t j_blk = 0; j_blk < widths; j_blk += 32) {
                const size_t blk_cols = (widths - j_blk < 32) ? (widths - j_blk) : 32;
                const uint32_t leaf_l = tid & 31u;
                const uint32_t col0 = tid >> 5; // 0..15
                if (col0 < blk_cols) {
                    s_tile[col0][leaf_l] = qSubtree[((j_blk + col0) << 5) + leaf_l];
                }
                const uint32_t col1 = col0 + 16u;
                if (col1 < blk_cols) {
                    s_tile[col1][leaf_l] = qSubtree[((j_blk + col1) << 5) + leaf_l];
                }
                __syncthreads();

                for (size_t c = 0; c < blk_cols; c += 8) {
                    const size_t rem = blk_cols - c;
                    if (rem >= 8) {
                        if (lane16 < 8u) {
                            state_lane = s_tile[c + lane16][hw];
                        }
                        state_lane = sp1_duplex::poseidon2_permute_halfwarp16(state_lane, lane32);
                    } else {
                        if (lane16 < rem) {
                            state_lane = s_tile[c + lane16][hw];
                        }
                        state_lane = sp1_duplex::poseidon2_permute_halfwarp16(state_lane, lane32);
                    }
                }
                __syncthreads();
            }
            if (lane16 < 8u) {
                nodes[hw].v[lane16] = state_lane;
            }
            __syncthreads();

            size_t levelBase = 0;
            size_t levelLen = 32;
            for (size_t k = 0; k < 5; k++) {
                if (tid < 8u) {
                    const size_t sib = levelBase + ((local >> k) ^ 1);
                    paths[q * tree_height + k][tid] = nodes[sib].v[tid];
                }
                if (k == 4) {
                    break;
                }
                const size_t nextBase = levelBase + levelLen;
                const size_t pairs = levelLen >> 1;
                if (hw < pairs) {
                    const size_t child = levelBase + (hw << 1);
                    kb31_t v = (lane16 < 8u) ? nodes[child].v[lane16]
                                             : nodes[child + 1].v[lane16 - 8u];
                    v = sp1_duplex::poseidon2_permute_halfwarp16(v, lane32);
                    if (lane16 < 8u) {
                        nodes[nextBase + hw].v[lane16] = v;
                    }
                }
                __syncthreads();
                levelBase = nextBase;
                levelLen = pairs;
            }
            __syncthreads();
        }
        return;
    }

    // Generic fallback for non-5 bottom_levels.
    const size_t subtreeLeaves = (size_t)1 << bottom_levels;
    const size_t mask = subtreeLeaves - 1;
    for (size_t q = blockIdx.x; q < numIndices; q += gridDim.x) {
        const size_t local = (indices[q] >> index_shift) & mask;
        const kb31_t* qSubtree = subtrees + ((q * widths) << bottom_levels);
        for (size_t t = threadIdx.x; t < subtreeLeaves; t += blockDim.x) {
            __align__(16) kb31_t state[16];
#pragma unroll
            for (int i = 0; i < 16; i++) state[i].set_to_zero();
            const kb31_t* col = qSubtree + t;
            size_t j = 0;
            for (; j + 8 <= widths; j += 8) {
#pragma unroll
                for (int k = 0; k < 8; k++) state[k] = col[k * subtreeLeaves];
                col += 8 * subtreeLeaves;
                hasher.permute(state, state);
            }
            const size_t rem = widths - j;
            if (rem != 0) {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    if ((size_t)k < rem) state[k] = col[k * subtreeLeaves];
                }
                hasher.permute(state, state);
            }
            nodes[t] = *reinterpret_cast<FDW_t*>(state);
        }
        __syncthreads();
        size_t levelBase = 0;
        size_t levelLen = subtreeLeaves;
        for (size_t k = 0; k < bottom_levels; k++) {
            if (threadIdx.x == 0) {
                FDW_t* sibling = &nodes[levelBase + ((local >> k) ^ 1)];
                *reinterpret_cast<FDW_t*>(paths[q * tree_height + k]) = *sibling;
            }
            if (k + 1 == bottom_levels) break;
            size_t nextBase = levelBase + levelLen;
            for (size_t t = threadIdx.x; t < (levelLen >> 1); t += blockDim.x) {
                hasher.compress(
                    nodes[levelBase + 2 * t].v,
                    nodes[levelBase + 2 * t + 1].v,
                    nodes[nextBase + t].v);
            }
            __syncthreads();
            levelBase = nextBase;
            levelLen >>= 1;
        }
        __syncthreads();
    }
}

extern "C" void* recompute_bottom_paths_merkle_tree_koala_bear_16_kernel() {
    return (void*)recomputeBottomPathsKoalaBear16Warp16;
}

extern "C" void* recompute_bottom_paths_merkle_tree_bn254_kernel() {
    return (void*)recomputeBottomPaths<
        poseidon2::Bn254Hasher,
        poseidon2_bn254_3::Bn254,
        poseidon2::Bn254HasherState>;
}

extern "C" void* recompute_bottom_paths_from_subtrees_merkle_tree_koala_bear_16_kernel() {
    return (void*)recomputeBottomPathsFromSubtreesKoalaBear16Warp16;
}

extern "C" void* recompute_bottom_paths_from_subtrees_merkle_tree_bn254_kernel() {
    return (void*)recomputeBottomPathsFromSubtrees<
        poseidon2::Bn254Hasher,
        poseidon2_bn254_3::Bn254,
        poseidon2::Bn254HasherState>;
}

// Direct single-tensor opening gather with index_shift, avoiding host pointer-table uploads
// and parallelizing across both queries and columns.
__global__ void computeOpeningsDirect(
    const kb31_t* __restrict__ input,
    kb31_t* __restrict__ output,
    const size_t* __restrict__ indices,
    size_t index_shift,
    size_t numIndices,
    size_t width,
    size_t matrixHeight) {
    const size_t total = numIndices * width;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        const size_t i = idx / width;
        const size_t j = idx - i * width;
        const size_t rowIdx = indices[i] >> index_shift;
        output[idx] = input[j * matrixHeight + rowIdx];
    }
}

// Gathers query openings from a compact `[numIndices, width, 1 << bottom_levels]` subtrees buffer
// where `subtrees[((q * width + j) << bottom_levels) + t] == full_tensor[j, base_q + t]`.
__global__ void computeOpeningsFromSubtrees(
    const kb31_t* __restrict__ subtrees,
    kb31_t* __restrict__ output,
    const size_t* __restrict__ indices,
    size_t index_shift,
    size_t numIndices,
    size_t width,
    size_t bottom_levels) {
    const size_t total = numIndices * width;
    const size_t mask = ((size_t)1 << bottom_levels) - 1;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (size_t)blockDim.x * gridDim.x) {
        const size_t q = idx / width;
        const size_t j = idx - q * width;
        const size_t local = (indices[q] >> index_shift) & mask;
        output[idx] = subtrees[((q * width + j) << bottom_levels) + local];
    }
}

extern "C" void* compute_openings_direct_merkle_tree_kernel() {
    return (void*)computeOpeningsDirect;
}

extern "C" void* compute_openings_from_subtrees_merkle_tree_kernel() {
    return (void*)computeOpeningsFromSubtrees;
}


template <typename Hasher_t, typename HashParams, typename HasherState_t>
__global__ void computeOpenings(
    kb31_t** __restrict__ inputs,
    kb31_t* __restrict__ outputs,
    size_t* indices,
    size_t numIndices,
    size_t numInputs,
    size_t* batchSizes,
    size_t* batchOffsets,
    size_t matrixHeight,
    size_t numOpeningValues) {
    for (size_t batchIdx = (blockIdx.z * blockDim.z) + threadIdx.z; batchIdx < numInputs;
         batchIdx += blockDim.z * gridDim.z) {
        kb31_t* in = inputs[batchIdx];
        size_t offset = batchOffsets[batchIdx];
        size_t batchSize = batchSizes[batchIdx];
        for (size_t i = (blockIdx.x * blockDim.x) + threadIdx.x; i < numIndices;
             i += blockDim.x * gridDim.x) {
            size_t rowIdx = indices[i];
            for (size_t j = (blockIdx.y * blockDim.y) + threadIdx.y; j < batchSize;
                 j += blockDim.y * gridDim.y) {
                outputs[i * numOpeningValues + j + offset] = in[j * matrixHeight + rowIdx];
            }
        }
    }
}

extern "C" void* compute_openings_merkle_tree_koala_bear_16_kernel() {
    return (void*)computeOpenings<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear,
        poseidon2::KoalaBearHasherState>;
}

extern "C" void* compute_openings_merkle_tree_bn254_kernel() {
    return (void*)computeOpenings<
        poseidon2::Bn254Hasher,
        poseidon2_bn254_3::Bn254,
        poseidon2::Bn254HasherState>;
}