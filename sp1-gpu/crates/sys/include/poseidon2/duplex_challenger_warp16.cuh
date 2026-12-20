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
ext_linear_halfwarp16_lazy(uint32_t sv, uint32_t lane32, unsigned mask, uint32_t add_rc) {
    using KB = poseidon2_kb31_16::KoalaBear;
    const uint32_t p0 = sv + __shfl_xor_sync(mask, sv, 4);
    const uint32_t p1 = __shfl_xor_sync(mask, p0, 8);
    uint32_t slo, shi;
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32   %1, 0, 0;\n\t"
        : "=r"(slo), "=r"(shi)
        : "r"(p0), "r"(p1));
    const uint32_t q_s = __funnelshift_r(slo, shi, 31);
    const uint32_t s_r = slo + q_s * (0u - kb31_t::MOD);
    const uint32_t sum = min(s_r, s_r - kb31_t::MOD);

    const uint32_t x = sv + sum; // < 2 * MOD
    const uint32_t x_p1 = __shfl_xor_sync(mask, x, 1);
    const uint64_t t_pair = KB::add_u32_to_u64(x, x_p1);
    const uint32_t tp_lo = static_cast<uint32_t>(t_pair);
    const uint32_t tp_hi = static_cast<uint32_t>(t_pair >> 32);
    const uint32_t tp2_lo = __shfl_xor_sync(mask, tp_lo, 2);
    const uint32_t tp2_hi = __shfl_xor_sync(mask, tp_hi, 2);
    uint32_t t0123_lo, t0123_hi;
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32   %1, %4, %5;\n\t"
        : "=r"(t0123_lo), "=r"(t0123_hi)
        : "r"(tp_lo), "r"(tp2_lo), "r"(tp_hi), "r"(tp2_hi));
    const int next_lane = static_cast<int>((lane32 & ~3u) | ((lane32 + 1u) & 3u));
    const uint32_t x_next = __shfl_sync(mask, x, next_lane);
    uint64_t acc = (static_cast<uint64_t>(t0123_hi) << 32) | t0123_lo;
    acc = KB::add_u32_to_64(acc, x);
    acc = KB::add_u32_to_64(acc, x_next);
    acc = KB::add_u32_to_64(acc, x_next);
    acc = KB::add_u32_to_64(acc, add_rc);
    return KB::reduce_lazy_lt_16mod(acc);
}

__device__ __forceinline__ uint32_t
ext_linear_halfwarp16_canon(uint32_t sv, uint32_t lane32, unsigned mask) {
    const uint32_t r = ext_linear_halfwarp16_lazy(sv, lane32, mask, 0u);
    return min(r, r - kb31_t::MOD);
}

// L1-cacheable copy of EXTERNAL_ROUND_CONSTANTS to avoid 16-way __constant__ cache serialization
// when indexed by divergent `lane` across a half-warp.
static __device__ const kb31_t EXT_RC_DEV[8 * 16] = {
    kb31_t(2128964168), kb31_t(288780357),  kb31_t(316938561),  kb31_t(2126233899),
    kb31_t(426817493),  kb31_t(1714118888), kb31_t(1045008582), kb31_t(1738510837),
    kb31_t(889721787),  kb31_t(8866516),    kb31_t(681576474),  kb31_t(419059826),
    kb31_t(1596305521), kb31_t(1583176088), kb31_t(1584387047), kb31_t(1529751136),
    kb31_t(1863858111), kb31_t(1072044075), kb31_t(517831365),  kb31_t(1464274176),
    kb31_t(1138001621), kb31_t(428001039),  kb31_t(245709561),  kb31_t(1641420379),
    kb31_t(1365482496), kb31_t(770454828),  kb31_t(693167409),  kb31_t(757905735),
    kb31_t(136670447),  kb31_t(436275702),  kb31_t(525466355),  kb31_t(1559174242),
    kb31_t(1030087950), kb31_t(869864998),  kb31_t(322787870),  kb31_t(267688717),
    kb31_t(948964561),  kb31_t(740478015),  kb31_t(679816114),  kb31_t(113662466),
    kb31_t(2066544572), kb31_t(1744924186), kb31_t(367094720),  kb31_t(1380455578),
    kb31_t(1842483872), kb31_t(416711434),  kb31_t(1342291586), kb31_t(1692058446),
    kb31_t(1493348999), kb31_t(1113949088), kb31_t(210900530),  kb31_t(1071655077),
    kb31_t(610242121),  kb31_t(1136339326), kb31_t(2020858841), kb31_t(1019840479),
    kb31_t(678147278),  kb31_t(1678413261), kb31_t(1361743414), kb31_t(61132629),
    kb31_t(1209546658), kb31_t(64412292),   kb31_t(1936878279), kb31_t(1980661727),
    kb31_t(1139268644), kb31_t(630873441),  kb31_t(669538875),  kb31_t(462500858),
    kb31_t(876500520),  kb31_t(1214043330), kb31_t(383937013),  kb31_t(375087302),
    kb31_t(636912601),  kb31_t(307200505),  kb31_t(390279673),  kb31_t(1999916485),
    kb31_t(1518476730), kb31_t(1606686591), kb31_t(1410677749), kb31_t(1581191572),
    kb31_t(1004269969), kb31_t(143426723),  kb31_t(1747283099), kb31_t(1016118214),
    kb31_t(1749423722), kb31_t(66331533),   kb31_t(1177761275), kb31_t(1581069649),
    kb31_t(1851371119), kb31_t(852520128),  kb31_t(1499632627), kb31_t(1820847538),
    kb31_t(150757557),  kb31_t(884787840),  kb31_t(619710451),  kb31_t(1651711087),
    kb31_t(505263814),  kb31_t(212076987),  kb31_t(1482432120), kb31_t(1458130652),
    kb31_t(382871348),  kb31_t(417404007),  kb31_t(2066495280), kb31_t(1996518884),
    kb31_t(902934924),  kb31_t(582892981),  kb31_t(1337064375), kb31_t(1199354861),
    kb31_t(2102596038), kb31_t(1533193853), kb31_t(1436311464), kb31_t(2012303432),
    kb31_t(839997195),  kb31_t(1225781098), kb31_t(2011967775), kb31_t(575084315),
    kb31_t(1309329169), kb31_t(786393545),  kb31_t(995788880),  kb31_t(1702925345),
    kb31_t(1444525226), kb31_t(908073383),  kb31_t(1811535085), kb31_t(1531002367),
    kb31_t(1635653662), kb31_t(1585100155), kb31_t(867006515),  kb31_t(879151050)};

// 16-lane half-warp-parallel KoalaBear16 Poseidon2 permutation supporting BOTH
// lower (lanes 0..15) and upper (lanes 16..31) half-warps simultaneously.
__device__ __noinline__ inline kb31_t poseidon2_permute_halfwarp16(kb31_t s, uint32_t lane32) {
    using KB = poseidon2_kb31_16::KoalaBear;
    using namespace poseidon2_kb31_16::constants;

    const uint32_t lane = lane32 & 15u;
    const unsigned mask = (lane32 < 16u) ? 0x0000ffffu : 0xffff0000u;

    uint32_t rc[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        rc[r] = __ldg(&EXT_RC_DEV[r * 16 + lane].val);
    }

#pragma unroll
    for (int r = 0; r < 4; r++) {
        const uint32_t v = ext_linear_halfwarp16_lazy(s.val, lane32, mask, rc[r]);
        s = KB::sbox3_u32(v);
    }
    s.val = ext_linear_halfwarp16_canon(s.val, lane32, mask);

    const uint32_t mul_sh = (lane == 0u) ? 0u : ((lane < 15u) ? (1u << (lane - 1u)) : (1u << 15));
#if __CUDA_ARCH__ >= 800
    const int base_lane = static_cast<int>(lane32 & 16u);
    const bool is_lane0 = (lane == 0u);
#pragma unroll
    for (int r = 0; r < ROUNDS_P; r++) {
        const uint32_t other_v = is_lane0 ? 0u : s.val;
        const uint32_t lo27 = other_v & 0x07ffffffu;
        const uint32_t hi4 = other_v >> 27;
        const uint32_t x0 = s.val + INTERNAL_ROUND_CONSTANTS[r].val;
        const uint32_t v0_local = KB::sbox3_u32(min(x0, x0 - kb31_t::MOD)).val;
        const uint32_t sum_lo27 = __reduce_add_sync(mask, lo27);
        const uint32_t sum_hi4 = __reduce_add_sync(mask, hi4);
        const uint32_t v0 = __shfl_sync(mask, v0_local, base_lane);
        const uint32_t v0_term = is_lane0 ? (kb31_t::MOD - v0) : v0;
        const uint32_t lo_sum = sum_lo27 + v0_term;
        uint64_t sum16;
        asm("mad.wide.u32 %0, %1, 134217728, %2;"
            : "=l"(sum16)
            : "r"(sum_hi4), "l"(static_cast<uint64_t>(lo_sum)));
        uint64_t si;
        asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(si) : "r"(s.val), "r"(mul_sh), "l"(sum16));
        s.val = KB::monty_reduce_unreduced(si);
    }
    s.val = min(s.val, s.val - kb31_t::MOD);
#else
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
#endif

    const uint32_t u = s.val + rc[4];
    s = KB::sbox3_u32(min(u, u - kb31_t::MOD));
#pragma unroll
    for (int r = 5; r < 8; r++) {
        const uint32_t v = ext_linear_halfwarp16_lazy(s.val, lane32, mask, rc[r]);
        s = KB::sbox3_u32(v);
    }
    s.val = ext_linear_halfwarp16_canon(s.val, lane32, mask);
    return s;
}

__device__ __forceinline__ uint32_t
ext_linear_warp16_lazy(uint32_t sv, uint32_t lane, uint32_t add_rc) {
    return ext_linear_halfwarp16_lazy(sv, lane, 0xffffu, add_rc);
}

__device__ __forceinline__ uint32_t ext_linear_warp16_canon(uint32_t sv, uint32_t lane) {
    return ext_linear_halfwarp16_canon(sv, lane, 0xffffu);
}

// 16-lane warp-parallel KoalaBear16 Poseidon2 permutation (lanes 0..15 of warp 0).
// On SM 80+, overlaps hardware REDUX.SYNC.ADD.U32 across lanes 1..15 with lane-0's sbox3,
// uses branchless lazy internal reduction and L1-loaded external RCs (~1.81 us/perm on SM120).
__device__ __noinline__ inline kb31_t poseidon2_permute_warp16(kb31_t s, uint32_t lane) {
    using KB = poseidon2_kb31_16::KoalaBear;
    using namespace poseidon2_kb31_16::constants;

    uint32_t rc[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        rc[r] = __ldg(&EXT_RC_DEV[r * 16 + lane].val);
    }

#pragma unroll
    for (int r = 0; r < 4; r++) {
        const uint32_t v = ext_linear_warp16_lazy(s.val, lane, rc[r]);
        s = KB::sbox3_u32(v);
    }
    s.val = ext_linear_warp16_canon(s.val, lane);

#if __CUDA_ARCH__ >= 800
    const uint32_t mul_sh = (lane == 0u) ? 0u : ((lane < 15u) ? (1u << (lane - 1u)) : (1u << 15));
    const bool is_lane0 = (lane == 0u);
#pragma unroll
    for (int r = 0; r < ROUNDS_P; r++) {
        const uint32_t other_v = is_lane0 ? 0u : s.val;
        const uint32_t lo27 = other_v & 0x07ffffffu;
        const uint32_t hi4 = other_v >> 27;
        const uint32_t x0 = s.val + INTERNAL_ROUND_CONSTANTS[r].val;
        const uint32_t v0_local = KB::sbox3_u32(min(x0, x0 - kb31_t::MOD)).val;
        const uint32_t sum_lo27 = __reduce_add_sync(0xffffu, lo27);
        const uint32_t sum_hi4 = __reduce_add_sync(0xffffu, hi4);
        const uint32_t v0 = __shfl_sync(0xffffu, v0_local, 0);
        const uint32_t v0_term = is_lane0 ? (kb31_t::MOD - v0) : v0;
        const uint32_t lo_sum = sum_lo27 + v0_term;
        uint64_t sum16;
        asm("mad.wide.u32 %0, %1, 134217728, %2;"
            : "=l"(sum16)
            : "r"(sum_hi4), "l"(static_cast<uint64_t>(lo_sum)));
        uint64_t si;
        asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(si) : "r"(s.val), "r"(mul_sh), "l"(sum16));
        s.val = KB::monty_reduce_unreduced(si);
    }
    s.val = min(s.val, s.val - kb31_t::MOD);
#else
    __shared__ kb31_t s_p2_internal[16];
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
#endif

    const uint32_t u = s.val + rc[4];
    s = KB::sbox3_u32(min(u, u - kb31_t::MOD));
#pragma unroll
    for (int r = 5; r < 8; r++) {
        const uint32_t v = ext_linear_warp16_lazy(s.val, lane, rc[r]);
        s = KB::sbox3_u32(v);
    }
    s.val = ext_linear_warp16_canon(s.val, lane);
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

    KB::externalLinearLayerAddRcSbox(st, EXTERNAL_ROUND_CONSTANTS);
#pragma unroll 1
    for (int i = 1; i < 4; i++) {
        KB::externalLinearLayerAddRcSbox(st, EXTERNAL_ROUND_CONSTANTS + i * 16);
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
        st[k] = KB::sbox3(st[k]);
    }
#pragma unroll 1
    for (int i = 5; i < 8; i++) {
        KB::externalLinearLayerAddRcSbox(st, EXTERNAL_ROUND_CONSTANTS + i * 16);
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

// Coalesced 32-lane warp copy for PackedDuplexState (136 bytes = 34 u32 words).
// Eliminates serialized single-thread 34-word LDG/STG (~5,300 cycles saved per call).
__device__ __forceinline__ void load_duplex_state_warp32(
    PackedDuplexState& s_ch,
    const PackedDuplexState* __restrict__ g_ch,
    uint32_t lane32) {
    static_assert(sizeof(PackedDuplexState) == 136, "PackedDuplexState size mismatch");
    const uint32_t* src = reinterpret_cast<const uint32_t*>(g_ch);
    uint32_t* dst = reinterpret_cast<uint32_t*>(&s_ch);
    dst[lane32] = src[lane32];
    if (lane32 < 2u) {
        dst[32u + lane32] = src[32u + lane32];
    }
    __syncwarp();
}

__device__ __forceinline__ void store_duplex_state_warp32(
    PackedDuplexState* __restrict__ g_ch,
    const PackedDuplexState& s_ch,
    uint32_t lane32) {
    static_assert(sizeof(PackedDuplexState) == 136, "PackedDuplexState size mismatch");
    const uint32_t* src = reinterpret_cast<const uint32_t*>(&s_ch);
    uint32_t* dst = reinterpret_cast<uint32_t*>(g_ch);
    dst[lane32] = src[lane32];
    if (lane32 < 2u) {
        dst[32u + lane32] = src[32u + lane32];
    }
}

// Unreduced x^3 for KoalaBear: exact mod MOD with output < 1.91 * MOD (< 2*MOD)
// for any input x <= 1.12 * MOD, eliminating the trailing final-sub from internal rounds.
__device__ __forceinline__ uint32_t sbox3_unred_u32(uint32_t xv) {
    uint32_t sq_lo, sq_hi;
    asm("mul.lo.u32 %0, %2, %2;\n\t"
        "mul.hi.u32 %1, %2, %2;\n\t"
        : "=r"(sq_lo), "=r"(sq_hi)
        : "r"(xv));
    const uint32_t red1 = sq_lo * 0x7effffffu;
    uint32_t x2;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32   %1, %2, %3, %4;\n\t"
        : "+r"(sq_lo), "=r"(x2)
        : "r"(red1), "r"(kb31_t::MOD), "r"(sq_hi));
    uint32_t cu_lo, cu_hi;
    asm("mul.lo.u32 %0, %2, %3;\n\t"
        "mul.hi.u32 %1, %2, %3;\n\t"
        : "=r"(cu_lo), "=r"(cu_hi)
        : "r"(x2), "r"(xv));
    const uint32_t red2 = cu_lo * 0x7effffffu;
    uint32_t out;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32   %1, %2, %3, %4;\n\t"
        : "+r"(cu_lo), "=r"(out)
        : "r"(red2), "r"(kb31_t::MOD), "r"(cu_hi));
    return out;
}

// Converged full-warp (mask = 0xffffffff) external linear layer.
// Uses two parallel 3-shuffle stages (^4/^8/^12 and ^1/^2/^3) instead of 4 serial shuffles,
// fuses x = (2*sv + s4 + s8 + s12) mod MOD directly, and derives x_next from (lane & 1) ? x3 : x1.
__device__ __forceinline__ uint32_t
ext_linear_fullwarp32_lazy(uint32_t sv, uint32_t lane32, uint32_t add_rc) {
    const uint32_t sv2 = sv + sv; // < 2 * MOD
    const uint32_t s4 = __shfl_xor_sync(0xffffffffu, sv, 4);
    const uint32_t s8 = __shfl_xor_sync(0xffffffffu, sv, 8);
    const uint32_t s12 = __shfl_xor_sync(0xffffffffu, sv, 12);
    const uint32_t p1 = s8 + s12; // < 2 * MOD
    uint32_t p0_lo, p0_hi;
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32   %1, 0, 0;\n\t"
        : "=r"(p0_lo), "=r"(p0_hi)
        : "r"(sv2), "r"(s4));
    uint32_t slo, shi;
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32   %1, %4, 0;\n\t"
        : "=r"(slo), "=r"(shi)
        : "r"(p0_lo), "r"(p1), "r"(p0_hi));
    const uint32_t q_s = __funnelshift_r(slo, shi, 31);
    const uint32_t x_r = slo + q_s * (0u - kb31_t::MOD);
    const uint32_t x = min(x_r, x_r - kb31_t::MOD); // < MOD (< 2^31)

    const uint32_t x_rc = x + add_rc;
    const uint32_t x1 = __shfl_xor_sync(0xffffffffu, x, 1);
    const uint32_t x2 = __shfl_xor_sync(0xffffffffu, x, 2);
    const uint32_t x3 = __shfl_xor_sync(0xffffffffu, x, 3);
    const uint32_t x_next = (lane32 & 1u) ? x3 : x1;

    const uint32_t t01 = x + x1;
    const uint32_t t23 = x2 + x3;
    const uint32_t x_2next = x_next + x_next;

    uint32_t lo1, hi1, lo2, hi2;
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32   %1, 0, 0;\n\t"
        : "=r"(lo1), "=r"(hi1)
        : "r"(t01), "r"(t23));
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32   %1, 0, 0;\n\t"
        : "=r"(lo2), "=r"(hi2)
        : "r"(x_2next), "r"(x_rc));
    uint32_t lo, hi;
    asm("add.cc.u32 %0, %2, %3;\n\t"
        "addc.u32   %1, %4, %5;\n\t"
        : "=r"(lo), "=r"(hi)
        : "r"(lo1), "r"(lo2), "r"(hi1), "r"(hi2));
    const uint32_t q = __funnelshift_r(lo, hi, 31);
    return lo + q * (0u - kb31_t::MOD);
}

__device__ __forceinline__ uint32_t ext_linear_fullwarp32_canon(uint32_t sv, uint32_t lane32) {
    const uint32_t r = ext_linear_fullwarp32_lazy(sv, lane32, 0u);
    return min(r, r - kb31_t::MOD);
}

// Converged 32-lane warp Poseidon2-16 permutation (all 32 lanes of warp 0 enter together;
// lanes 0..15 hold the 16 state elements and lanes 16..31 are masked out of the internal sum).
// Using mask `0xffffffffu` eliminates the 40 per-round `BRA.DIV` checks emitted for `0xffffu`
// under `-rdc=true` on SM120, and parallel-shuffle ext + overlapped internal rounds cut
// latency to ~4,293 cycles/perm on SM120 (-20.1% vs previous fullwarp32).
__device__ __noinline__ inline kb31_t poseidon2_permute_fullwarp32(kb31_t s, uint32_t lane32) {
    using KB = poseidon2_kb31_16::KoalaBear;
    using namespace poseidon2_kb31_16::constants;

    const uint32_t lane = lane32 & 15u;
    const bool upper = (lane32 >= 16u);

    uint32_t rc[8];
#pragma unroll
    for (int r = 0; r < 8; r++) {
        rc[r] = __ldg(&EXT_RC_DEV[r * 16 + lane].val);
    }

#pragma unroll
    for (int r = 0; r < 4; r++) {
        const uint32_t v = ext_linear_fullwarp32_lazy(s.val, lane32, rc[r]);
        s = KB::sbox3_u32(v);
    }
    s.val = ext_linear_fullwarp32_canon(s.val, lane32);

#if __CUDA_ARCH__ >= 800
    const uint32_t sh = (lane == 0u) ? 0u : ((lane < 15u) ? (lane - 1u) : 15u);
    const uint32_t rsh = 32u - sh;
    const bool is_lane0 = (lane == 0u);
    const bool is_other = (!is_lane0 && !upper);
    constexpr uint32_t TWO_MOD = kb31_t::MOD * 2u;

    if (is_lane0) {
        const uint32_t x0 = s.val + INTERNAL_ROUND_CONSTANTS[0].val;
        s.val = min(x0, x0 - kb31_t::MOD);
    }
#pragma unroll
    for (int r = 0; r < ROUNDS_P; r++) {
        const uint32_t other_v = is_other ? s.val : 0u;
        const uint32_t lo27 = other_v & 0x07ffffffu;
        const uint32_t hi4 = other_v >> 27;
        const uint32_t sum_lo27 = __reduce_add_sync(0xffffffffu, lo27);
        const uint32_t sum_hi4 = __reduce_add_sync(0xffffffffu, hi4);

        const uint32_t diag_lo = is_lane0 ? 0u : (s.val << sh);
        const uint32_t diag_hi = (sh == 0u) ? 0u : (s.val >> rsh);

        const uint32_t v0_local = sbox3_unred_u32(s.val);

        const uint32_t sh_lo = sum_hi4 << 27;
        const uint32_t next_rc_hi =
            (is_lane0 && (r + 1 < ROUNDS_P)) ? INTERNAL_ROUND_CONSTANTS[r + 1].val : 0u;
        const uint32_t sh_hi = (sum_hi4 >> 5) + next_rc_hi;

        uint32_t base_lo, base_hi;
        asm("add.cc.u32  %0, %2, %3;\n\t"
            "addc.cc.u32 %1, %4, 0;\n\t"
            "add.cc.u32  %0, %0, %5;\n\t"
            "addc.u32    %1, %1, %6;\n\t"
            : "=&r"(base_lo), "=&r"(base_hi)
            : "r"(sum_lo27), "r"(sh_lo), "r"(sh_hi), "r"(diag_lo), "r"(diag_hi));

        const uint32_t v0 = __shfl_sync(0xffffffffu, v0_local, 0);
        const uint32_t v0_term = is_lane0 ? (TWO_MOD - v0) : v0;

        uint32_t si_lo, si_hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, 0;\n\t"
            : "=r"(si_lo), "=r"(si_hi)
            : "r"(base_lo), "r"(v0_term), "r"(base_hi));

        const uint32_t q = si_lo * 0x7effffffu;
        uint32_t out_hi;
        asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
            "madc.hi.u32   %1, %2, %3, %4;\n\t"
            : "+r"(si_lo), "=r"(out_hi)
            : "r"(q), "r"(kb31_t::MOD), "r"(si_hi));
        s.val = min(out_hi, out_hi - kb31_t::MOD);
    }
#else
    __shared__ kb31_t s_p2_internal[16];
    if (!upper) {
        s_p2_internal[lane] = s;
    }
    __syncwarp();
    if (lane32 == 0u) {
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
    __syncwarp();
    if (!upper) {
        s = s_p2_internal[lane];
    }
#endif

    const uint32_t u = s.val + rc[4];
    s = KB::sbox3_u32(min(u, u - kb31_t::MOD));
#pragma unroll
    for (int r = 5; r < 8; r++) {
        const uint32_t v = ext_linear_fullwarp32_lazy(s.val, lane32, rc[r]);
        s = KB::sbox3_u32(v);
    }
    s.val = ext_linear_fullwarp32_canon(s.val, lane32);
    return s;
}

// Observe 16 felts (`s_vals[0..15]` in shared memory) and sample 1 ext_t with ALL 32 lanes
// of warp 0 converged. Fast-paths `in_len == 0` (true on >95% of calls) with zero SMEM staging.
__device__ __forceinline__ void duplex_observe_16_and_sample_ext_fullwarp32(
    kb31_t& sponge_lane,
    PackedDuplexState& s_ch,
    const kb31_t s_vals[16],
    kb31_extension_t& s_alpha,
    uint32_t lane32) {
    const kb31_t my_coeff = (lane32 < 16u) ? s_vals[lane32] : kb31_t::zero();
    uint32_t in_len = s_ch.in_len;
    uint32_t out_len = s_ch.out_len;

    if (in_len == 0u) {
        if (lane32 < 8u) {
            sponge_lane = my_coeff;
        }
        sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);

        const kb31_t c_mid =
            kb31_t(__shfl_sync(0xffffffffu, my_coeff.val, static_cast<int>(8u + (lane32 & 7u))));
        if (lane32 < 8u) {
            sponge_lane = c_mid;
        }
        sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);

        if (lane32 < 8u) {
            s_ch.output_buffer[lane32] = sponge_lane;
        }
        const kb31_t a0 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 7));
        const kb31_t a1 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 6));
        const kb31_t a2 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 5));
        const kb31_t a3 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 4));
        if (lane32 == 0u) {
            kb31_extension_t alpha;
            alpha.value[0] = a0;
            alpha.value[1] = a1;
            alpha.value[2] = a2;
            alpha.value[3] = a3;
            s_ch.in_len = 0u;
            s_ch.out_len = 4u;
            s_alpha = alpha;
        }
        __syncwarp();
        return;
    }

    const uint32_t first_take = 8u - in_len;
    if (lane32 < first_take) {
        s_ch.input_buffer[in_len + lane32] = my_coeff;
    }
    __syncwarp();
    if (lane32 < 8u) {
        sponge_lane = s_ch.input_buffer[lane32];
    }
    sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);

    const kb31_t c_mid = kb31_t(
        __shfl_sync(0xffffffffu, my_coeff.val, static_cast<int>(first_take + (lane32 & 7u))));
    if (lane32 < 8u) {
        sponge_lane = c_mid;
    }
    sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);

    const uint32_t rem = in_len; // > 0
    const int src_lane = static_cast<int>((first_take + 8u + (lane32 & 7u)) & 15u);
    const kb31_t c_tail = kb31_t(__shfl_sync(0xffffffffu, my_coeff.val, src_lane));
    if (lane32 < rem) {
        sponge_lane = c_tail;
    }
    sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);
    if (lane32 < 8u) {
        s_ch.output_buffer[lane32] = sponge_lane;
    }
    const kb31_t a0 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 7));
    const kb31_t a1 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 6));
    const kb31_t a2 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 5));
    const kb31_t a3 = kb31_t(__shfl_sync(0xffffffffu, sponge_lane.val, 4));
    if (lane32 == 0u) {
        kb31_extension_t alpha;
        alpha.value[0] = a0;
        alpha.value[1] = a1;
        alpha.value[2] = a2;
        alpha.value[3] = a3;
        s_ch.in_len = 0u;
        s_ch.out_len = 4u;
        s_alpha = alpha;
    }
    (void)out_len;
    __syncwarp();
}

// Observe 12 felts (`s_vals[0..11]` in shared memory) and sample 1 ext_t with ALL 32 lanes
// of warp 0 converged.
__device__ __forceinline__ void duplex_observe_12_and_sample_ext_fullwarp32(
    kb31_t& sponge_lane,
    PackedDuplexState& s_ch,
    const kb31_t s_vals[12],
    kb31_extension_t& s_alpha,
    uint32_t lane32) {
    const kb31_t my_coeff = (lane32 < 12u) ? s_vals[lane32] : kb31_t::zero();
    uint32_t in_len = s_ch.in_len;
    uint32_t out_len = s_ch.out_len;

    const uint32_t first_take = 8u - in_len;
    if (lane32 < first_take) {
        s_ch.input_buffer[in_len + lane32] = my_coeff;
    }
    __syncwarp();
    if (lane32 < 8u) {
        sponge_lane = s_ch.input_buffer[lane32];
    }
    sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);

    const uint32_t rem = 12u - first_take; // 4..11
    if (rem >= 8u) {
        const kb31_t c_mid = kb31_t(
            __shfl_sync(0xffffffffu, my_coeff.val, static_cast<int>(first_take + (lane32 & 7u))));
        if (lane32 < 8u) {
            sponge_lane = c_mid;
        }
        sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);
        if (lane32 < 8u) {
            s_ch.output_buffer[lane32] = sponge_lane;
        }
        out_len = 8u;

        const uint32_t rem2 = rem - 8u; // 0..3
        if (rem2 > 0u) {
            const int src_lane = static_cast<int>(first_take + 8u + (lane32 & 3u));
            const kb31_t c_tail = kb31_t(__shfl_sync(0xffffffffu, my_coeff.val, src_lane));
            if (lane32 < rem2) {
                s_ch.input_buffer[lane32] = c_tail;
            }
            out_len = 0u;
        }
        in_len = rem2;
    } else {
        const int src_lane = static_cast<int>(first_take + (lane32 & 7u));
        const kb31_t c_tail = kb31_t(__shfl_sync(0xffffffffu, my_coeff.val, src_lane));
        if (lane32 < rem) {
            s_ch.input_buffer[lane32] = c_tail;
        }
        in_len = rem;
        out_len = 0u;
    }
    __syncwarp();

    if (in_len != 0u || out_len == 0u) {
        if (lane32 < in_len) {
            sponge_lane = s_ch.input_buffer[lane32];
        }
        in_len = 0u;
        sponge_lane = poseidon2_permute_fullwarp32(sponge_lane, lane32);
        if (lane32 < 8u) {
            s_ch.output_buffer[lane32] = sponge_lane;
        }
        out_len = 8u;
        __syncwarp();
    }

    if (lane32 == 0u) {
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
    __syncwarp();
}

} // namespace sp1_duplex

