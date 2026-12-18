#include "sp1-gpu-cbindgen.hpp"
#include "fields/kb31_t.cuh"

#include <stdint.h>

namespace {

// Must match `KeccakPermuteGpuEvent` in `sp1-gpu/crates/tracegen/src/riscv/keccak_permute.rs`.
struct KeccakPermuteGpuEvent {
    uint64_t pre_state[25];
    uint64_t clk;
    uint64_t state_addr;
    uint32_t is_real;
    uint32_t _pad;
};

__constant__ uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808AULL, 0x8000000080008000ULL,
    0x000000000000808BULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008AULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000AULL,
    0x000000008000808BULL, 0x800000000000008BULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800AULL, 0x800000008000000AULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

__constant__ uint32_t KECCAK_R[5][5] = {
    {0, 36, 3, 41, 18},
    {1, 44, 10, 45, 2},
    {62, 6, 43, 15, 61},
    {28, 55, 25, 21, 56},
    {27, 20, 39, 8, 14},
};

// Column offsets into `KeccakMemCols<kb31_t>` (2640 columns total), verified at compile time in Rust.
constexpr size_t COL_STEP_FLAGS = 0;
constexpr size_t COL_EXPORT = 24;
constexpr size_t COL_PREIMAGE = 25;                    // [5][5][4] = 100
constexpr size_t COL_A = 125;                          // [5][5][4] = 100
constexpr size_t COL_C = 225;                          // [5][64]   = 320
constexpr size_t COL_C_PRIME = 545;                    // [5][64]   = 320
constexpr size_t COL_A_PRIME = 865;                    // [5][5][64]= 1600
constexpr size_t COL_A_PP = 2465;                      // [5][5][4] = 100
constexpr size_t COL_A_PP_00_BITS = 2565;              // [64]      = 64
constexpr size_t COL_A_PPP_00_LIMBS = 2629;            // [4]       = 4
constexpr size_t COL_CLK_HIGH = 2633;
constexpr size_t COL_CLK_LOW = 2634;
constexpr size_t COL_STATE_ADDR = 2635;                // [3]       = 3
constexpr size_t COL_INDEX = 2638;
constexpr size_t COL_IS_REAL = 2639;

constexpr uint32_t ONE_VAL = kb31_t::to_monty(1u);
constexpr uint32_t R2_MOD = static_cast<uint32_t>(
    (static_cast<uint64_t>(ONE_VAL) * static_cast<uint64_t>(ONE_VAL)) % kb31_t::MOD);

__device__ __forceinline__ uint64_t rotl64(uint64_t x, uint32_t r) {
    return (r == 0u) ? x : ((x << r) | (x >> (64u - r)));
}

__device__ __forceinline__ kb31_t to_monty_fast(uint32_t x) {
    return kb31_t(x) * kb31_t(R2_MOD);
}

__device__ __forceinline__ void write_u64_limbs_col(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t w) {
    trace[(col_base + 0u) * height + row] = to_monty_fast(static_cast<uint32_t>(w & 0xFFFFu));
    trace[(col_base + 1u) * height + row] = to_monty_fast(static_cast<uint32_t>((w >> 16) & 0xFFFFu));
    trace[(col_base + 2u) * height + row] = to_monty_fast(static_cast<uint32_t>((w >> 32) & 0xFFFFu));
    trace[(col_base + 3u) * height + row] = to_monty_fast(static_cast<uint32_t>(w >> 48));
}

__device__ __forceinline__ void write_u64_bits_col(
    kb31_t* __restrict__ trace,
    size_t height,
    size_t col_base,
    size_t row,
    uint64_t w) {
    const uint32_t lo = static_cast<uint32_t>(w);
    const uint32_t hi = static_cast<uint32_t>(w >> 32);
    const uint32_t one_val = ONE_VAL;
#pragma unroll
    for (uint32_t b = 0; b < 32u; ++b) {
        trace[(col_base + b) * height + row] = kb31_t(((lo >> b) & 1u) ? one_val : 0u);
    }
#pragma unroll
    for (uint32_t b = 0; b < 32u; ++b) {
        trace[(col_base + 32u + b) * height + row] = kb31_t(((hi >> b) & 1u) ? one_val : 0u);
    }
}

// 192 threads/block = 8 consecutive Keccak permutations (8 * 24 = 192 consecutive rows = 6 full
// warps). Every column store is 100% contiguous and 128-byte coalesced across every warp.
// Shared memory: 8 * 24 * 25 * 8 = 38,400 bytes (< 48 KiB default SMEM).
__global__ __launch_bounds__(192, 1) void riscv_keccak_permute_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t trace_height,
    const KeccakPermuteGpuEvent* __restrict__ events,
    uintptr_t nb_events) {
    constexpr uint32_t EVENTS_PER_BLOCK = 8u;
    constexpr uint32_t ROWS_PER_EVENT = 24u;

    __shared__ uint64_t s_a[EVENTS_PER_BLOCK][ROWS_PER_EVENT][25];
    __shared__ uint32_t s_clk_high[EVENTS_PER_BLOCK];
    __shared__ uint32_t s_clk_low[EVENTS_PER_BLOCK];
    __shared__ uint32_t s_addr0[EVENTS_PER_BLOCK];
    __shared__ uint32_t s_addr1[EVENTS_PER_BLOCK];
    __shared__ uint32_t s_addr2[EVENTS_PER_BLOCK];
    __shared__ uint32_t s_is_real[EVENTS_PER_BLOCK];

    const uint32_t tid = threadIdx.x;
    const size_t base_event = static_cast<size_t>(blockIdx.x) * EVENTS_PER_BLOCK;
    const size_t base_row = base_event * ROWS_PER_EVENT;
    if (base_row >= trace_height) {
        return;
    }

    // Phase 1: 8 threads compute the 24-round Keccak-f[1600] state trajectory into SMEM.
    if (tid < EVENTS_PER_BLOCK) {
        const size_t ev_idx = base_event + tid;
        uint64_t a[5][5];
        if (ev_idx < nb_events) {
            const KeccakPermuteGpuEvent& ev = events[ev_idx];
            const uint32_t real = ev.is_real;
            s_is_real[tid] = real;
            if (real != 0u) {
                s_clk_high[tid] = to_monty_fast(static_cast<uint32_t>(ev.clk >> 24)).val;
                s_clk_low[tid] = to_monty_fast(static_cast<uint32_t>(ev.clk & 0xFFFFFFu)).val;
                s_addr0[tid] = to_monty_fast(static_cast<uint32_t>(ev.state_addr & 0xFFFFu)).val;
                s_addr1[tid] =
                    to_monty_fast(static_cast<uint32_t>((ev.state_addr >> 16) & 0xFFFFu)).val;
                s_addr2[tid] =
                    to_monty_fast(static_cast<uint32_t>((ev.state_addr >> 32) & 0xFFFFu)).val;
#pragma unroll
                for (int y = 0; y < 5; ++y) {
#pragma unroll
                    for (int x = 0; x < 5; ++x) {
                        a[y][x] = ev.pre_state[y * 5 + x];
                    }
                }
            } else {
                s_clk_high[tid] = 0u;
                s_clk_low[tid] = 0u;
                s_addr0[tid] = 0u;
                s_addr1[tid] = 0u;
                s_addr2[tid] = 0u;
#pragma unroll
                for (int y = 0; y < 5; ++y) {
#pragma unroll
                    for (int x = 0; x < 5; ++x) {
                        a[y][x] = 0ULL;
                    }
                }
            }
        } else {
            s_is_real[tid] = 0u;
            s_clk_high[tid] = 0u;
            s_clk_low[tid] = 0u;
            s_addr0[tid] = 0u;
            s_addr1[tid] = 0u;
            s_addr2[tid] = 0u;
#pragma unroll
            for (int y = 0; y < 5; ++y) {
#pragma unroll
                for (int x = 0; x < 5; ++x) {
                    a[y][x] = 0ULL;
                }
            }
        }

        for (uint32_t r = 0; r < ROWS_PER_EVENT; ++r) {
#pragma unroll
            for (int y = 0; y < 5; ++y) {
#pragma unroll
                for (int x = 0; x < 5; ++x) {
                    s_a[tid][r][y * 5 + x] = a[y][x];
                }
            }
            if (r + 1u < ROWS_PER_EVENT) {
                uint64_t c[5];
#pragma unroll
                for (int x = 0; x < 5; ++x) {
                    c[x] = a[0][x] ^ a[1][x] ^ a[2][x] ^ a[3][x] ^ a[4][x];
                }
                uint64_t d[5];
#pragma unroll
                for (int x = 0; x < 5; ++x) {
                    d[x] = c[(x + 4) % 5] ^ rotl64(c[(x + 1) % 5], 1u);
                }
                uint64_t ap[5][5];
#pragma unroll
                for (int y = 0; y < 5; ++y) {
#pragma unroll
                    for (int x = 0; x < 5; ++x) {
                        ap[y][x] = a[y][x] ^ d[x];
                    }
                }
                uint64_t b[5][5];
#pragma unroll
                for (int y = 0; y < 5; ++y) {
#pragma unroll
                    for (int x = 0; x < 5; ++x) {
                        const int a_idx = (x + 3 * y) % 5;
                        b[y][x] = rotl64(ap[x][a_idx], KECCAK_R[a_idx][x]);
                    }
                }
#pragma unroll
                for (int y = 0; y < 5; ++y) {
#pragma unroll
                    for (int x = 0; x < 5; ++x) {
                        a[y][x] = b[y][x] ^ ((~b[y][(x + 1) % 5]) & b[y][(x + 2) % 5]);
                    }
                }
                a[0][0] ^= KECCAK_RC[r];
            }
        }
    }
    __syncthreads();

    // Phase 2: All 192 threads write their row across all 2640 columns coalesced!
    const size_t row = base_row + tid;
    if (row >= trace_height) {
        return;
    }

    const uint32_t e = tid / ROWS_PER_EVENT;
    const uint32_t round = tid - e * ROWS_PER_EVENT;
    const size_t H = trace_height;
    const uint32_t one_val = ONE_VAL;

    // 1. step_flags[0..24] + export
#pragma unroll
    for (uint32_t r = 0; r < 24u; ++r) {
        trace[(COL_STEP_FLAGS + r) * H + row] = kb31_t((r == round) ? one_val : 0u);
    }
    trace[COL_EXPORT * H + row] = kb31_t(0u);

    // 2. preimage[5][5][4] (from round 0 state in SMEM)
#pragma unroll
    for (int i = 0; i < 25; ++i) {
        write_u64_limbs_col(trace, H, COL_PREIMAGE + static_cast<size_t>(i) * 4u, row, s_a[e][0][i]);
    }

    // 3. Load a[5][5] for this round and write a[5][5][4]
    uint64_t a[5][5];
#pragma unroll
    for (int y = 0; y < 5; ++y) {
#pragma unroll
        for (int x = 0; x < 5; ++x) {
            const uint64_t w = s_a[e][round][y * 5 + x];
            a[y][x] = w;
            write_u64_limbs_col(
                trace, H, COL_A + static_cast<size_t>(y * 5 + x) * 4u, row, w);
        }
    }

    // 4. c[5][64]
    uint64_t c[5];
#pragma unroll
    for (int x = 0; x < 5; ++x) {
        const uint64_t cx = a[0][x] ^ a[1][x] ^ a[2][x] ^ a[3][x] ^ a[4][x];
        c[x] = cx;
        write_u64_bits_col(trace, H, COL_C + static_cast<size_t>(x) * 64u, row, cx);
    }

    // 5. d[5] and c_prime[5][64]
    uint64_t d[5];
#pragma unroll
    for (int x = 0; x < 5; ++x) {
        const uint64_t dx = c[(x + 4) % 5] ^ rotl64(c[(x + 1) % 5], 1u);
        d[x] = dx;
        write_u64_bits_col(trace, H, COL_C_PRIME + static_cast<size_t>(x) * 64u, row, c[x] ^ dx);
    }

    // 6. a_prime[5][5][64]
    uint64_t ap[5][5];
#pragma unroll
    for (int y = 0; y < 5; ++y) {
#pragma unroll
        for (int x = 0; x < 5; ++x) {
            const uint64_t v = a[y][x] ^ d[x];
            ap[y][x] = v;
            write_u64_bits_col(
                trace, H, COL_A_PRIME + static_cast<size_t>(y * 5 + x) * 64u, row, v);
        }
    }

    // 7. Rho + Pi -> B, Chi -> a_prime_prime[5][5][4]
    uint64_t b[5][5];
#pragma unroll
    for (int y = 0; y < 5; ++y) {
#pragma unroll
        for (int x = 0; x < 5; ++x) {
            const int a_idx = (x + 3 * y) % 5;
            b[y][x] = rotl64(ap[x][a_idx], KECCAK_R[a_idx][x]);
        }
    }

    uint64_t app00 = 0ULL;
#pragma unroll
    for (int y = 0; y < 5; ++y) {
#pragma unroll
        for (int x = 0; x < 5; ++x) {
            const uint64_t app = b[y][x] ^ ((~b[y][(x + 1) % 5]) & b[y][(x + 2) % 5]);
            if (y == 0 && x == 0) {
                app00 = app;
            }
            write_u64_limbs_col(
                trace, H, COL_A_PP + static_cast<size_t>(y * 5 + x) * 4u, row, app);
        }
    }

    // 8. a_prime_prime_0_0_bits[64] and a_prime_prime_prime_0_0_limbs[4]
    write_u64_bits_col(trace, H, COL_A_PP_00_BITS, row, app00);
    const uint64_t appp00 = app00 ^ KECCAK_RC[round];
    write_u64_limbs_col(trace, H, COL_A_PPP_00_LIMBS, row, appp00);

    // 9. VM context columns: clk_high, clk_low, state_addr[3], index, is_real
    const uint32_t real = s_is_real[e];
    trace[COL_CLK_HIGH * H + row] = kb31_t(s_clk_high[e]);
    trace[COL_CLK_LOW * H + row] = kb31_t(s_clk_low[e]);
    trace[(COL_STATE_ADDR + 0u) * H + row] = kb31_t(s_addr0[e]);
    trace[(COL_STATE_ADDR + 1u) * H + row] = kb31_t(s_addr1[e]);
    trace[(COL_STATE_ADDR + 2u) * H + row] = kb31_t(s_addr2[e]);
    trace[COL_INDEX * H + row] = (real != 0u) ? to_monty_fast(round) : kb31_t(0u);
    trace[COL_IS_REAL * H + row] = kb31_t((real != 0u) ? one_val : 0u);
}

} // namespace

namespace sp1_gpu_sys {
extern KernelPtr riscv_keccak_permute_generate_trace_kernel() {
    return (KernelPtr)::riscv_keccak_permute_generate_trace_kernel_impl;
}
} // namespace sp1_gpu_sys
