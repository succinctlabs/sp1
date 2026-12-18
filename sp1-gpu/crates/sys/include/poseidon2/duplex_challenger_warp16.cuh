#pragma once

#include <stdint.h>

#include "fields/kb31_extension_t.cuh"
#include "fields/kb31_t.cuh"
#include "poseidon2/poseidon2_kb31_16.cuh"

namespace sp1_duplex {

// Mirrors KoalaBearDuplexChallenger (rate=8, width=16).
struct PackedDuplexState {
    kb31_t sponge_state[16];
    kb31_t input_buffer[8];
    kb31_t output_buffer[8];
    uint32_t in_len;
    uint32_t out_len;
};

__device__ __forceinline__ uint64_t shfl_xor_u64(unsigned mask, uint64_t v, int delta) {
    uint32_t lo = static_cast<uint32_t>(v);
    uint32_t hi = static_cast<uint32_t>(v >> 32);
    lo = __shfl_xor_sync(mask, lo, delta);
    hi = __shfl_xor_sync(mask, hi, delta);
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ uint32_t
ext_linear_halfwarp16(uint32_t sv, uint32_t lane32, unsigned mask, uint32_t add_rc) {
    const int base = static_cast<int>(lane32 & ~3u);
    const uint32_t s0 = __shfl_sync(mask, sv, base + 0);
    const uint32_t s1 = __shfl_sync(mask, sv, base + 1);
    const uint32_t s2 = __shfl_sync(mask, sv, base + 2);
    const uint32_t s3 = __shfl_sync(mask, sv, base + 3);
    const uint32_t t01 = s0 + s1;
    const uint32_t t23 = s2 + s3;
    const uint64_t t0123 = static_cast<uint64_t>(t01) + static_cast<uint64_t>(t23);
    uint64_t yi;
    const uint32_t sub = lane32 & 3u;
    if (sub == 0u) {
        yi = (t0123 + static_cast<uint64_t>(s1)) + static_cast<uint64_t>(t01);
    } else if (sub == 1u) {
        yi = (t0123 + static_cast<uint64_t>(s1)) + static_cast<uint64_t>(s2 << 1);
    } else if (sub == 2u) {
        yi = (t0123 + static_cast<uint64_t>(s3)) + static_cast<uint64_t>(t23);
    } else {
        yi = (t0123 + static_cast<uint64_t>(s3)) + static_cast<uint64_t>(s0 << 1);
    }
    uint64_t sum = yi + shfl_xor_u64(mask, yi, 4);
    sum += shfl_xor_u64(mask, sum, 8);
    return poseidon2_kb31_16::KoalaBear::reduce_lt_36mod(
        yi + sum + static_cast<uint64_t>(add_rc));
}

// 16-lane half-warp-parallel KoalaBear16 Poseidon2 permutation supporting BOTH
// lower (lanes 0..15) and upper (lanes 16..31) half-warps simultaneously.
__device__ __noinline__ inline kb31_t poseidon2_permute_halfwarp16(kb31_t s, uint32_t lane32) {
    using KB = poseidon2_kb31_16::KoalaBear;
    using namespace poseidon2_kb31_16::constants;

    const uint32_t lane = lane32 & 15u;
    const unsigned mask = (lane32 < 16u) ? 0x0000ffffu : 0xffff0000u;

    s.val = ext_linear_halfwarp16(s.val, lane32, mask, EXTERNAL_ROUND_CONSTANTS[lane].val);
    s = KB::sbox3(s);
#pragma unroll 1
    for (int r = 1; r < 4; r++) {
        s.val =
            ext_linear_halfwarp16(s.val, lane32, mask, EXTERNAL_ROUND_CONSTANTS[r * 16 + lane].val);
        s = KB::sbox3(s);
    }
    s.val = ext_linear_halfwarp16(s.val, lane32, mask, 0u);

    const uint32_t mul_sh = (lane == 0u) ? 0u : ((lane < 15u) ? (1u << (lane - 1u)) : (1u << 15));
#pragma unroll 1
    for (int r = 0; r < ROUNDS_P; r++) {
        if (lane == 0u) {
            s += INTERNAL_ROUND_CONSTANTS[r];
            s = KB::sbox3(s);
        }
        uint64_t sum64 = static_cast<uint64_t>(s.val);
        sum64 += shfl_xor_u64(mask, sum64, 1);
        sum64 += shfl_xor_u64(mask, sum64, 2);
        sum64 += shfl_xor_u64(mask, sum64, 4);
        sum64 += shfl_xor_u64(mask, sum64, 8);
        if (lane == 0u) {
            const uint64_t s0 = sum64 + static_cast<uint64_t>(2u * kb31_t::MOD - (s.val << 1));
            s.val = kb31_t::monty_reduce(s0);
        } else {
            uint64_t si;
            mad_wide(si, s.val, mul_sh, sum64);
            s.val = KB::monty_reduce_unreduced(si);
        }
    }
    if (lane != 0u && s.val >= kb31_t::MOD) {
        s.val -= kb31_t::MOD;
    }

    s += EXTERNAL_ROUND_CONSTANTS[4 * 16 + lane];
    s = KB::sbox3(s);
#pragma unroll 1
    for (int r = 5; r < 8; r++) {
        s.val =
            ext_linear_halfwarp16(s.val, lane32, mask, EXTERNAL_ROUND_CONSTANTS[r * 16 + lane].val);
        s = KB::sbox3(s);
    }
    s.val = ext_linear_halfwarp16(s.val, lane32, mask, 0u);
    return s;
}

__device__ __forceinline__ uint32_t
ext_linear_warp16(uint32_t sv, uint32_t lane, uint32_t add_rc) {
    using KB = poseidon2_kb31_16::KoalaBear;
    uint32_t sum = KB::kb_add32(sv, __shfl_xor_sync(0xffffu, sv, 4));
    sum = KB::kb_add32(sum, __shfl_xor_sync(0xffffu, sum, 8));
    const uint32_t x = KB::kb_add32(sv, sum);
    // M4 is circulant: y[sub] = t0123 + x[sub] + 2 * x[(sub + 1) & 3].
    const uint32_t x_p1 = __shfl_xor_sync(0xffffu, x, 1);
    const uint32_t t_pair = KB::kb_add32(x, x_p1);
    const uint32_t t0123 = KB::kb_add32(t_pair, __shfl_xor_sync(0xffffu, t_pair, 2));
    const int next_lane = static_cast<int>((lane & ~3u) | ((lane + 1u) & 3u));
    const uint32_t x_next = __shfl_sync(0xffffu, x, next_lane);
    const uint32_t two_next = KB::kb_add32(x_next, x_next);
    const uint32_t yi = KB::kb_add32(KB::kb_add32(t0123, x), two_next);
    return KB::kb_add32(yi, add_rc);
}

// 16-lane warp-parallel KoalaBear16 Poseidon2 permutation (lanes 0..15 of warp 0).
// External rounds run across 16 lanes in parallel; the 20 internal rounds (whose sbox is
// lane-0-only) run register-resident on lane 0 via `internalRoundLazy`, eliminating 80
// serial warp shuffles per permutation.
__device__ __forceinline__ kb31_t poseidon2_permute_warp16(kb31_t s, uint32_t lane) {
    using KB = poseidon2_kb31_16::KoalaBear;
    using namespace poseidon2_kb31_16::constants;

    __shared__ kb31_t s_p2_internal[16];

    s.val = ext_linear_warp16(s.val, lane, EXTERNAL_ROUND_CONSTANTS[lane].val);
    s = KB::sbox3(s);
#pragma unroll 1
    for (int r = 1; r < 4; r++) {
        s.val = ext_linear_warp16(s.val, lane, EXTERNAL_ROUND_CONSTANTS[r * 16 + lane].val);
        s = KB::sbox3(s);
    }
    s.val = ext_linear_warp16(s.val, lane, 0u);

    s_p2_internal[lane] = s;
    __syncwarp(0xffffu);
    if (lane == 0u) {
        kb31_t st[16];
#pragma unroll
        for (int k = 0; k < 16; k++) {
            st[k] = s_p2_internal[k];
        }
#pragma unroll 1
        for (int r = 0; r < ROUNDS_P; r++) {
            KB::internalRoundLazy(st, INTERNAL_ROUND_CONSTANTS[r]);
        }
        KB::finalizeLazyState(st);
#pragma unroll
        for (int k = 0; k < 16; k++) {
            s_p2_internal[k] = st[k];
        }
    }
    __syncwarp(0xffffu);
    s = s_p2_internal[lane];

    s.val = KB::kb_add32(s.val, EXTERNAL_ROUND_CONSTANTS[4 * 16 + lane].val);
    s = KB::sbox3(s);
#pragma unroll 1
    for (int r = 5; r < 8; r++) {
        s.val = ext_linear_warp16(s.val, lane, EXTERNAL_ROUND_CONSTANTS[r * 16 + lane].val);
        s = KB::sbox3(s);
    }
    s.val = ext_linear_warp16(s.val, lane, 0u);
    return s;
}

// Single-thread KoalaBear16 Poseidon2 permutation using __constant__ round constants.
// Copies `state` into a register-resident array so all 28 rounds avoid local-memory traffic.
__device__ __noinline__ inline void poseidon2_permute_kb31_16_const(kb31_t state[16]) {
    using KB = poseidon2_kb31_16::KoalaBear;
    using namespace poseidon2_kb31_16::constants;

    kb31_t st[16];
#pragma unroll
    for (int k = 0; k < 16; k++) {
        st[k] = state[k];
    }

    auto sbox_fast = [](kb31_t s[16]) {
#pragma unroll
        for (int k = 0; k < 16; k++) {
            s[k] = KB::sbox3(s[k]);
        }
    };

    KB::externalLinearLayerAddRc(st, EXTERNAL_ROUND_CONSTANTS);
    sbox_fast(st);
#pragma unroll 1
    for (int i = 1; i < 4; i++) {
        KB::externalLinearLayerAddRc(st, EXTERNAL_ROUND_CONSTANTS + i * 16);
        sbox_fast(st);
    }
    KB::externalLinearLayer(st);

#pragma unroll 1
    for (int i = 0; i < ROUNDS_P; i++) {
        KB::internalRoundLazy(st, INTERNAL_ROUND_CONSTANTS[i]);
    }
    KB::finalizeLazyState(st);

#pragma unroll
    for (int k = 0; k < 16; k++) {
        st[k].val = KB::kb_add32(st[k].val, EXTERNAL_ROUND_CONSTANTS[4 * 16 + k].val);
    }
    sbox_fast(st);
#pragma unroll 1
    for (int i = 5; i < 8; i++) {
        KB::externalLinearLayerAddRc(st, EXTERNAL_ROUND_CONSTANTS + i * 16);
        sbox_fast(st);
    }
    KB::externalLinearLayer(st);

#pragma unroll
    for (int k = 0; k < 16; k++) {
        state[k] = st[k];
    }
}

__device__ __forceinline__ void
poseidon2_compress_kb31_16_const(const kb31_t left[8], const kb31_t right[8], kb31_t out[8]) {
    __align__(16) kb31_t state[16];
    const uint4* l4 = reinterpret_cast<const uint4*>(left);
    const uint4* r4 = reinterpret_cast<const uint4*>(right);
    uint4* s4 = reinterpret_cast<uint4*>(state);
    s4[0] = l4[0];
    s4[1] = l4[1];
    s4[2] = r4[0];
    s4[3] = r4[1];
    poseidon2_permute_kb31_16_const(state);
    uint4* o4 = reinterpret_cast<uint4*>(out);
    o4[0] = s4[0];
    o4[1] = s4[1];
}

// Observe 16 felts (`vals[0..15]` in shared memory) and sample 1 ext_t using warp 0 lanes 0..15.
__device__ __forceinline__ void duplex_observe_16_and_sample_ext_warp16(
    kb31_t& sponge_lane,
    PackedDuplexState& s_ch,
    const kb31_t s_vals[16],
    kb31_extension_t& s_alpha,
    uint32_t lane) {
    const kb31_t my_coeff = s_vals[lane];
    uint32_t in_len = s_ch.in_len;
    uint32_t out_len = s_ch.out_len;

    const uint32_t first_take = 8u - in_len;
    if (lane < first_take) {
        s_ch.input_buffer[in_len + lane] = my_coeff;
    }
    __syncwarp(0xffffu);
    if (lane < 8u) {
        sponge_lane = s_ch.input_buffer[lane];
    }
    sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);

    const kb31_t c_mid =
        kb31_t(__shfl_sync(0xffffu, my_coeff.val, static_cast<int>(first_take + (lane & 7u))));
    if (lane < 8u) {
        sponge_lane = c_mid;
    }
    sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);
    if (lane < 8u) {
        s_ch.output_buffer[lane] = sponge_lane;
    }
    out_len = 8u;

    const uint32_t rem = in_len;
    if (rem > 0u) {
        const int src_lane = static_cast<int>((first_take + 8u + (lane & 7u)) & 15u);
        const kb31_t c_tail = kb31_t(__shfl_sync(0xffffu, my_coeff.val, src_lane));
        if (lane < rem) {
            s_ch.input_buffer[lane] = c_tail;
        }
        out_len = 0u;
    }
    in_len = rem;
    __syncwarp(0xffffu);

    if (in_len != 0u || out_len == 0u) {
        if (lane < in_len) {
            sponge_lane = s_ch.input_buffer[lane];
        }
        in_len = 0u;
        sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);
        if (lane < 8u) {
            s_ch.output_buffer[lane] = sponge_lane;
        }
        out_len = 8u;
        __syncwarp(0xffffu);
    }

    if (lane == 0u) {
        kb31_extension_t alpha;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            out_len -= 1u;
            alpha.value[i] = s_ch.output_buffer[out_len];
        }
        s_ch.in_len = in_len;
        s_ch.out_len = out_len;
        s_alpha = alpha;
    }
    __syncwarp(0xffffu);
}

// Observe 12 felts (`s_vals[0..11]` in shared memory) and sample 1 ext_t using warp 0 lanes 0..15.
__device__ __forceinline__ void duplex_observe_12_and_sample_ext_warp16(
    kb31_t& sponge_lane,
    PackedDuplexState& s_ch,
    const kb31_t s_vals[12],
    kb31_extension_t& s_alpha,
    uint32_t lane) {
    const kb31_t my_coeff = (lane < 12u) ? s_vals[lane] : kb31_t::zero();
    uint32_t in_len = s_ch.in_len;
    uint32_t out_len = s_ch.out_len;

    // Chunk 1: fill remaining `8 - in_len` slots of input_buffer, then permute.
    const uint32_t first_take = 8u - in_len;
    if (lane < first_take) {
        s_ch.input_buffer[in_len + lane] = my_coeff;
    }
    __syncwarp(0xffffu);
    if (lane < 8u) {
        sponge_lane = s_ch.input_buffer[lane];
    }
    sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);

    const uint32_t rem = 12u - first_take; // 4..11
    if (rem >= 8u) {
        const kb31_t c_mid =
            kb31_t(__shfl_sync(0xffffu, my_coeff.val, static_cast<int>(first_take + (lane & 7u))));
        if (lane < 8u) {
            sponge_lane = c_mid;
        }
        sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);
        if (lane < 8u) {
            s_ch.output_buffer[lane] = sponge_lane;
        }
        out_len = 8u;

        const uint32_t rem2 = rem - 8u; // 0..3
        if (rem2 > 0u) {
            const int src_lane = static_cast<int>(first_take + 8u + (lane & 3u));
            const kb31_t c_tail = kb31_t(__shfl_sync(0xffffu, my_coeff.val, src_lane));
            if (lane < rem2) {
                s_ch.input_buffer[lane] = c_tail;
            }
            out_len = 0u;
        }
        in_len = rem2;
    } else {
        const int src_lane = static_cast<int>(first_take + (lane & 7u));
        const kb31_t c_tail = kb31_t(__shfl_sync(0xffffu, my_coeff.val, src_lane));
        if (lane < rem) {
            s_ch.input_buffer[lane] = c_tail;
        }
        in_len = rem;
        out_len = 0u;
    }
    __syncwarp(0xffffu);

    if (in_len != 0u || out_len == 0u) {
        if (lane < in_len) {
            sponge_lane = s_ch.input_buffer[lane];
        }
        in_len = 0u;
        sponge_lane = poseidon2_permute_warp16(sponge_lane, lane);
        if (lane < 8u) {
            s_ch.output_buffer[lane] = sponge_lane;
        }
        out_len = 8u;
        __syncwarp(0xffffu);
    }

    if (lane == 0u) {
        kb31_extension_t alpha;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            out_len -= 1u;
            alpha.value[i] = s_ch.output_buffer[out_len];
        }
        s_ch.in_len = in_len;
        s_ch.out_len = out_len;
        s_alpha = alpha;
    }
    __syncwarp(0xffffu);
}

} // namespace sp1_duplex
