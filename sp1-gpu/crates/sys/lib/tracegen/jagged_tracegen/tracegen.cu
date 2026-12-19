#include "tracegen/jagged_tracegen/tracegen.cuh"
#include "config.cuh"

__global__ void generateColIndex(
    uint32_t* __restrict__ col_index,
    uint32_t starting_cols,
    size_t trace_num_cols,
    size_t trace_num_rows) {

    const size_t half_rows = trace_num_rows >> 1;
    const size_t total = trace_num_cols * half_rows;
    const size_t stride = static_cast<size_t>(blockDim.x) * gridDim.x;
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (half_rows >= 4 && (half_rows & (half_rows - 1)) == 0 &&
        (reinterpret_cast<uintptr_t>(col_index) & 15u) == 0u && (total & 3u) == 0u) {
        const uint32_t shift_q = static_cast<uint32_t>(__ffsll(static_cast<long long>(half_rows)) - 3);
        const size_t total_q = total >> 2;
        uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(col_index);
        for (size_t q = tid; q < total_q; q += stride) {
            const uint32_t v = static_cast<uint32_t>(q >> shift_q) + starting_cols;
            dst4[q] = make_uint4(v, v, v, v);
        }
        return;
    }

    if (half_rows > 0 && (half_rows & (half_rows - 1)) == 0) {
        const uint32_t shift = static_cast<uint32_t>(__ffsll(static_cast<long long>(half_rows)) - 1);
        for (size_t i = tid; i < total; i += stride) {
            col_index[i] = static_cast<uint32_t>(i >> shift) + starting_cols;
        }
        return;
    }

    for (size_t i = tid; i < total; i += stride) {
        size_t col = i / half_rows;
        col_index[i] = static_cast<uint32_t>(col) + starting_cols;
    }
}

__global__ void generateStartIndices(
    uint32_t* __restrict__ col_index,
    size_t offset,
    size_t trace_num_cols,
    size_t trace_num_rows) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < trace_num_cols;
         i += blockDim.x * gridDim.x) {
        col_index[i] = (offset + i * trace_num_rows) >> 1;
    }
}

__global__ void fillBuffer(
    uint32_t* __restrict__ dst, uint32_t val, uint32_t max_log_row_count, size_t len) {
    const uint32_t shift = max_log_row_count - 1u;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < len; i += blockDim.x * gridDim.x) {
        dst[i] = val + static_cast<uint32_t>(i >> shift);
    }
}

__global__ void countAndAddKernel(
    uint32_t* __restrict__ dst,
    felt_t*   __restrict__ src,
    size_t len
) {
    constexpr int NUM_BINS = 320;
    constexpr int THREADS_PER_BLOCK = 16;

    __shared__ unsigned int s_hist[THREADS_PER_BLOCK][NUM_BINS];

    const int tid = threadIdx.x;

    for (int bin = 0; bin < NUM_BINS; ++bin) {
        s_hist[tid][bin] = 0;
    }
    __syncthreads();

    const size_t total_threads = blockDim.x * gridDim.x;
    size_t idx = blockIdx.x * blockDim.x + tid;

    while (idx < len) {
        uint32_t is_real = src[5 * len + idx].as_canonical_u32();
        if (is_real == 1) {
            uint32_t v = src[idx].as_canonical_u32();
            s_hist[tid][v] += 1;
            v = src[len + idx].as_canonical_u32();
            s_hist[tid][v] += 1;
            v = src[2 * len + idx].as_canonical_u32();
            s_hist[tid][v] += 1;
            v = src[3 * len + idx].as_canonical_u32();
            s_hist[tid][v] += 1;
            v = src[4 * len + idx].as_canonical_u32();
            s_hist[tid][v + 256] += 1;
        }
        idx += total_threads;
    }
    __syncthreads();

    for (int stride = THREADS_PER_BLOCK / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            for (int bin = 0; bin < NUM_BINS; ++bin) {
                s_hist[tid][bin] += s_hist[tid + stride][bin];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        for (int bin = 0; bin < NUM_BINS; ++bin) {
            unsigned int c = s_hist[0][bin];
            if (c != 0) {
                atomicAdd(&dst[bin], c);
            }
        }
    }
}

__global__ void sumToTraceKernel(
    felt_t* __restrict__ dst,
    uint32_t*   __restrict__ src
) {
    constexpr int NUM_BINS = 320;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < NUM_BINS;
         i += blockDim.x * gridDim.x) {
        if (i < 256) {
            dst[3 * (1 << 16) + i] += felt_t::from_canonical_u32(src[i]);
        } else {
            dst[4 * (1 << 16) + (i - 256) * (1 << 8) + 63] += felt_t::from_canonical_u32(src[i]);
        }
    }
}


extern "C" void* generate_col_index() { return (void*)generateColIndex; }
extern "C" void* generate_start_indices() { return (void*)generateStartIndices; }
extern "C" void* fill_buffer() { return (void*)fillBuffer; }
extern "C" void* count_and_add_kernel() { return (void*)countAndAddKernel; }
extern "C" void* sum_to_trace_kernel() { return (void*)sumToTraceKernel; }

// AIR-derived affine byte/range sends. Each block handles one interaction and a row tile.
// Shard-private buffers, zeroed once, are shared by all producer launches on one stream.
__device__ uint32_t
lookupExpr(const felt_t* trace, size_t rows, size_t row, const uint32_t* words, uint32_t offset) {
    felt_t value = felt_t::from_canonical_u32(words[offset]);
    uint32_t terms = words[offset + 1];
    for (uint32_t i = 0; i < terms; ++i) {
        uint32_t col = words[offset + 2 + i * 2];
        value +=
            trace[size_t(col) * rows + row] * felt_t::from_canonical_u32(words[offset + 3 + i * 2]);
    }
    return value.as_canonical_u32();
}
__global__ void traceLookupCount(
    const felt_t* trace,
    size_t rows,
    const uint32_t* words,
    const uint32_t* offsets,
    uint32_t* hist,
    uint32_t replicas) {
    constexpr size_t bins = 8 * 65536;
    auto ex = offsets + blockIdx.y * 5;
    auto counters = hist + (blockIdx.x % replicas) * bins;
    for (size_t row = blockIdx.x * blockDim.x + threadIdx.x; row < rows;
         row += gridDim.x * blockDim.x) {
        uint32_t mult = lookupExpr(trace, rows, row, words, ex[4]);
        if (mult == 0)
            continue;
        uint32_t op = lookupExpr(trace, rows, row, words, ex[0]);
        uint32_t b = lookupExpr(trace, rows, row, words, ex[2]);
        uint32_t c = lookupExpr(trace, rows, row, words, ex[3]);
        uint32_t bin;
        if (op == 6) {
            uint32_t a = lookupExpr(trace, rows, row, words, ex[1]);
            if (!(b <= 16 && a < (1u << b) && c == 0))
                asm("trap;");
            bin = 6 * 65536 + (1u << b) + a;
        } else {
            if (!(op < 6 && b < 256 && c < 256))
                asm("trap;");
            bin = op * 65536 + b * 256 + c;
        }
        // Equal-bin lanes aggregate before the atomic. This handles concentrated inputs
        // without changing arbitrary AIR multiplicities.
        unsigned mask = __activemask();
        unsigned peers = __match_any_sync(mask, bin);
        // Use separate checked atomics if a warp reduction could overflow u32.
        if (__reduce_max_sync(peers, mult) > 0xffffffffu / 32) {
            uint32_t old = atomicAdd(counters + bin, mult);
            if (old > 0xffffffffu - mult)
                asm("trap;");
        } else {
            uint32_t sum = __reduce_add_sync(peers, mult);
            if ((threadIdx.x & 31) == (__ffs(peers) - 1)) {
                uint32_t old = atomicAdd(counters + bin, sum);
                if (old > 0xffffffffu - sum)
                    asm("trap;");
            }
        }
    }
}
__global__ void
traceLookupFinalize(const uint32_t* counters, felt_t* byte, felt_t* range, uint32_t replicas) {
    constexpr size_t bins = 8 * 65536;
    for (size_t bin = blockIdx.x * blockDim.x + threadIdx.x; bin < bins;
         bin += gridDim.x * blockDim.x) {
        uint64_t sum = 0;
        for (uint32_t r = 0; r < replicas; ++r)
            sum += counters[size_t(r) * bins + bin];
        felt_t* destination = bin < 6 * 65536 ? byte + bin : range + bin - 6 * 65536;
        if (sum + destination->as_canonical_u32() >= 2130706433ull)
            asm("trap;");
        *destination += felt_t::from_canonical_u32(static_cast<uint32_t>(sum));
    }
}
extern "C" void* trace_lookup_count() { return (void*)traceLookupCount; }
extern "C" void* trace_lookup_finalize() { return (void*)traceLookupFinalize; }
