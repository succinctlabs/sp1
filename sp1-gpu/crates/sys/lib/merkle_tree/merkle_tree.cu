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

// Fused leaf hashing + bottom-5 Merkle compression for KoalaBear16.
// Processes 4 chunks of 256 leaves (= 1024 leaves -> 32 stored level-5 digests) per block so every
// single one of the 5 compression levels runs on full warps (128, 64, 32, 64, 32 threads) with
// zero intra-warp divergence, zero full-tree global allocation, and zero bottom-5 DRAM traffic.
// Must be launched with blockDim.x == 256 and gridDim.x == (1 << stored_height) / 32
// (requires stored_height >= 5, i.e., tree_height >= 10).
template <typename Hasher_t, typename HashParams>
__global__ __launch_bounds__(256, 4) void leafHashAndCompressBottom5(
    Hasher_t hasher,
    const typename HashParams::F_t* __restrict__ input,
    typename HashParams::F_t (*digests)[HashParams::DIGEST_WIDTH],
    size_t widths,
    size_t tree_height) {
    using F_t = typename HashParams::F_t;
    using FDW_t = poseidon2::FDW_t<HashParams>;
    constexpr int WIDTH = HashParams::WIDTH;
    constexpr int RATE = HashParams::RATE;
    constexpr size_t BOTTOM = 5;

    // 12 KiB SMEM per block (256 threads): in-place s_buf[256] + 128 accumulated level-2 nodes.
    __shared__ FDW_t s_buf[256];
    __shared__ FDW_t s_l2[128];

    const size_t matrixHeight = (size_t)1 << tree_height;
    const size_t storedHeight = tree_height - BOTTOM;
    const size_t storedLeafBase = ((size_t)1 << storedHeight) - 1;

    const int tid = threadIdx.x;
    const size_t baseLeaf = static_cast<size_t>(blockIdx.x) * 1024;

#pragma unroll 1
    for (int chunk = 0; chunk < 4; chunk++) {
        const size_t leafIdx = baseLeaf + static_cast<size_t>(chunk) * 256 + tid;

        __align__(16) F_t state[WIDTH];
#pragma unroll
        for (int i = 0; i < WIDTH; i++) {
            state[i].set_to_zero();
        }

        const F_t* column = input + leafIdx;
#pragma unroll 1
        for (size_t j = 0; j < widths; j += RATE) {
            const size_t n = (widths - j < (size_t)RATE) ? (widths - j) : (size_t)RATE;
            if (n == (size_t)RATE) {
#pragma unroll
                for (int k = 0; k < RATE; k++) {
                    state[k] =
                        F_t(__ldg(reinterpret_cast<const uint32_t*>(column + k * matrixHeight)));
                }
            } else {
#pragma unroll
                for (int k = 0; k < RATE; k++) {
                    if ((size_t)k < n) {
                        state[k] = F_t(
                            __ldg(reinterpret_cast<const uint32_t*>(column + k * matrixHeight)));
                    }
                }
            }
            column += RATE * matrixHeight;
            Hasher_t::permute_inline(state);
        }

#pragma unroll
        for (int k = 0; k < 8; k++) {
            s_buf[tid].v[k] = state[k];
        }
        __syncthreads();

        // Levels 0, 1, 2: 256 -> 128 (4 full warps) -> 64 (2 full warps) -> 32 (1 full warp).
        // Each level reads both children into registers before syncing and writing in-place.
        FDW_t* l2_dst = s_l2 + chunk * 32;
#pragma unroll 1
        for (int lvl = 0; lvl < 3; lvl++) {
            const int half = 128 >> lvl;
            FDW_t out_val;
            if (tid < half) {
                Hasher_t::compress(s_buf[2 * tid].v, s_buf[2 * tid + 1].v, out_val.v);
            }
            __syncthreads();
            if (tid < half) {
                if (lvl == 2) {
                    l2_dst[tid] = out_val;
                } else {
                    s_buf[tid] = out_val;
                }
            }
            __syncthreads();
        }
    }

    // Level 3: 128 -> 64 (2 full warps) and Level 4: 64 -> 32 (1 full warp) directly to digests.
    FDW_t* out_dst =
        reinterpret_cast<FDW_t*>(digests[storedLeafBase + static_cast<size_t>(blockIdx.x) * 32]);
#pragma unroll 1
    for (int lvl = 0; lvl < 2; lvl++) {
        const int half = 64 >> lvl;
        FDW_t* src = (lvl == 0) ? s_l2 : s_buf;
        FDW_t* dst = (lvl == 0) ? s_buf : out_dst;
        if (tid < half) {
            Hasher_t::compress(src[2 * tid].v, src[2 * tid + 1].v, dst[tid].v);
        }
        if (lvl == 0) {
            __syncthreads();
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

extern "C" void* leaf_hash_merkle_tree_koala_bear_16_kernel() {
    return (void*)leafHashPacked<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* leaf_hash_compress_bottom5_koala_bear_16_kernel() {
    return (void*)
        leafHashAndCompressBottom5<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* leaf_hash_compress_full_koala_bear_16_kernel() {
    return (void*)
        leafHashAndCompressFull<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
}

extern "C" void* compress_top_levels_koala_bear_16_kernel() {
    return (void*)compressTopLevels<poseidon2::KoalaBearHasher, poseidon2_kb31_16::KoalaBear>;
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

extern "C" void* compress_merkle_tree_koala_bear_16_kernel() {
    return (void*)compress<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear,
        poseidon2::KoalaBearHasherState>;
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
    return (void*)recomputeBottomPathsPackedFromSubtrees<
        poseidon2::KoalaBearHasher,
        poseidon2_kb31_16::KoalaBear>;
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