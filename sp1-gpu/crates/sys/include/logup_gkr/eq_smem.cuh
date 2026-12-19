#pragma once

#include "config.cuh"
#include <cstdint>

constexpr uint32_t LOGUP_EQ_MAX_ROW_VARS = 24;

struct EqRowPointArg {
    ext_t coords[LOGUP_EQ_MAX_ROW_VARS];
};

// Build an in-place partial Lagrange table of size 2^n_bits (n_bits <= 8) using all 256 threads
// of the block. Bit 0 of `pt` is the MSB of the output index (matching `partial_lagrange`).
__device__ __forceinline__ void
build_eq_table_block_u8(const ext_t* pt, uint32_t n_bits, ext_t* s_out, uint32_t tid) {
    if (tid == 0u) {
        s_out[0] = ext_t::one();
    }
    __syncthreads();
    for (uint32_t k = 0; k < n_bits; k++) {
        const uint32_t half = 1u << k;
        const ext_t z = pt[k];
        const ext_t omz = ext_t::one() - z;
        ext_t v = ext_t::zero();
        if (tid < half) {
            v = s_out[tid];
        }
        __syncthreads();
        if (tid < half) {
            s_out[tid << 1] = v * omz;
            s_out[(tid << 1) | 1u] = v * z;
        }
        __syncthreads();
    }
}

// Factor `eq(pt[0..m])[r]` into three small SMEM tables (8 + 8 + <=6 bits = up to 22 row vars):
//   m <= 8:  s_eq_lo[r]
//   m <= 16: s_eq_mid[r >> 8] * s_eq_lo[r & 255]
//   m <= 22: (s_eq_hi[r >> 16] * s_eq_mid[(r >> 8) & 255]) * s_eq_lo[r & 255]
// Total SMEM: (256 + 256 + 64) * 16B = 9216 bytes.
__device__ __forceinline__ void build_eq_smem_tables(
    const ext_t* __restrict__ pt,
    uint32_t m,
    ext_t s_eq_lo[256],
    ext_t s_eq_mid[256],
    ext_t s_eq_hi[64],
    uint32_t tid) {
    const uint32_t lo_bits = (m > 8u) ? 8u : m;
    const uint32_t rem = m - lo_bits;
    const uint32_t mid_bits = (rem > 8u) ? 8u : rem;
    const uint32_t hi_bits = rem - mid_bits;

    build_eq_table_block_u8(pt + (m - lo_bits), lo_bits, s_eq_lo, tid);
    if (mid_bits > 0u) {
        build_eq_table_block_u8(pt + hi_bits, mid_bits, s_eq_mid, tid);
    }
    if (hi_bits > 0u) {
        build_eq_table_block_u8(pt, hi_bits, s_eq_hi, tid);
    }
}

__device__ __forceinline__ void build_eq_smem_tables(
    const EqRowPointArg& pt,
    uint32_t m,
    ext_t s_eq_lo[256],
    ext_t s_eq_mid[256],
    ext_t s_eq_hi[64],
    uint32_t tid) {
    build_eq_smem_tables(pt.coords, m, s_eq_lo, s_eq_mid, s_eq_hi, tid);
}

__device__ __forceinline__ ext_t eval_eq_smem(
    uint32_t r,
    uint32_t m,
    const ext_t s_eq_lo[256],
    const ext_t s_eq_mid[256],
    const ext_t s_eq_hi[64]) {
    if (m <= 8u) {
        return s_eq_lo[r];
    }
    if (m <= 16u) {
        return s_eq_mid[r >> 8] * s_eq_lo[r & 255u];
    }
    return (s_eq_hi[r >> 16] * s_eq_mid[(r >> 8) & 255u]) * s_eq_lo[r & 255u];
}
