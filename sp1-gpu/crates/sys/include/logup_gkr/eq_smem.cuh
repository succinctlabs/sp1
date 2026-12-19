#pragma once

#include "config.cuh"
#include <cstdint>

constexpr uint32_t LOGUP_EQ_MAX_ROW_VARS = 24;

struct EqRowPointArg {
    ext_t coords[LOGUP_EQ_MAX_ROW_VARS];
};

// Build an in-place partial Lagrange table of size 2^n_bits (n_bits <= 6) inside a single warp
// with __syncwarp() only (zero block barriers). Bit 0 of `pt` is the MSB of the output index.
__device__ __forceinline__ void
build_eq_table_warp6(const ext_t* __restrict__ pt, uint32_t n_bits, ext_t* s_out, uint32_t lane) {
    if (lane == 0u) {
        s_out[0] = ext_t::one();
    }
    __syncwarp();
    for (uint32_t k = 0u; k < n_bits; k++) {
        const uint32_t half = 1u << k;
        const ext_t z = ext_t::load(pt, k);
        const ext_t omz = ext_t::one() - z;
        ext_t v = ext_t::zero();
        if (lane < half) {
            v = s_out[lane];
        }
        __syncwarp();
        if (lane < half) {
            s_out[lane << 1] = v * omz;
            s_out[(lane << 1) | 1u] = v * z;
        }
        __syncwarp();
    }
}

// Factor `eq(pt[0..m])[r]` into three small SMEM tables (8 + 8 + <=6 bits = up to 22 row vars):
//   m <= 8:  s_eq_lo[r]
//   m <= 16: s_eq_mid[r >> 8] * s_eq_lo[r & 255]
//   m <= 22: (s_eq_hi[r >> 16] * s_eq_mid[(r >> 8) & 255]) * s_eq_lo[r & 255]
// Builds all three tables concurrently across 5 warps in <= 2 __syncthreads() (down from 47).
__device__ __forceinline__ void build_eq_smem_tables(
    const ext_t* __restrict__ pt,
    uint32_t m,
    ext_t s_eq_lo[256],
    ext_t s_eq_mid[256],
    ext_t s_eq_hi[64],
    uint32_t tid) {
    // Zero extra __shared__ storage (critical under -rdc=true):
    // When lo_bits > 5, warp 0 writes the 32-entry high factor to s_eq_lo[0..31] and
    // warp 1 writes the <=8-entry low factor to s_eq_lo[32..39]; same for s_eq_mid.
    const uint32_t lo_bits = (m > 8u) ? 8u : m;
    const uint32_t rem = m - lo_bits;
    const uint32_t mid_bits = (rem > 8u) ? 8u : rem;
    const uint32_t hi_bits = rem - mid_bits;

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const ext_t* pt_lo = pt + (m - lo_bits);
    const ext_t* pt_mid = pt + hi_bits;

    if (warp == 0u) {
        build_eq_table_warp6(pt_lo, (lo_bits <= 5u) ? lo_bits : 5u, s_eq_lo, lane);
    } else if (warp == 1u) {
        if (lo_bits > 5u) {
            build_eq_table_warp6(pt_lo + 5u, lo_bits - 5u, s_eq_lo + 32u, lane);
        }
    } else if (warp == 2u) {
        if (mid_bits > 0u) {
            build_eq_table_warp6(pt_mid, (mid_bits <= 5u) ? mid_bits : 5u, s_eq_mid, lane);
        }
    } else if (warp == 3u) {
        if (mid_bits > 5u) {
            build_eq_table_warp6(pt_mid + 5u, mid_bits - 5u, s_eq_mid + 32u, lane);
        }
    } else if (warp == 4u) {
        if (hi_bits > 0u) {
            build_eq_table_warp6(pt, hi_bits, s_eq_hi, lane);
        }
    }
    __syncthreads();

    if (lo_bits > 5u) {
        const uint32_t lo_b_bits = lo_bits - 5u;
        const uint32_t lo_mask = (1u << lo_b_bits) - 1u;
        ext_t lo_val = ext_t::zero();
        if (tid < (1u << lo_bits)) {
            lo_val = s_eq_lo[tid >> lo_b_bits] * s_eq_lo[32u + (tid & lo_mask)];
        }
        ext_t mid_val = ext_t::zero();
        if (mid_bits > 5u) {
            const uint32_t mid_b_bits = mid_bits - 5u;
            const uint32_t mid_mask = (1u << mid_b_bits) - 1u;
            if (tid < (1u << mid_bits)) {
                mid_val = s_eq_mid[tid >> mid_b_bits] * s_eq_mid[32u + (tid & mid_mask)];
            }
        }
        __syncthreads();
        if (tid < (1u << lo_bits)) {
            s_eq_lo[tid] = lo_val;
        }
        if (mid_bits > 5u && tid < (1u << mid_bits)) {
            s_eq_mid[tid] = mid_val;
        }
        __syncthreads();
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
