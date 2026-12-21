
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <cuda.h>

#if defined(FEATURE_BLS12_381)
#include <ff/bls12-381.hpp>
#elif defined(FEATURE_BLS12_377)
#include <ff/bls12-377.hpp>
#elif defined(FEATURE_PALLAS)
#include <ff/pasta.hpp>
#elif defined(FEATURE_VESTA)
#include <ff/pasta.hpp>
#elif defined(FEATURE_BN254)
#include <ff/alt_bn128.hpp>
#elif defined(FEATURE_GOLDILOCKS)
#include <ff/goldilocks.hpp>
#elif defined(FEATURE_KOALA_BEAR)
#include <ff/koala_bear.hpp>
#else
#error "no FEATURE"
#endif

#include <ntt/ntt.cuh>
#ifdef NVIDIA_NTT
cudaError_t nvidia_ntt_init(uint32_t max_log_size, cudaStream_t stream);
cudaError_t nvidia_ntt_batch(
    fr_t* data,
    uint32_t log_size,
    uint32_t polynomial_count,
    uint32_t stride,
    bool inverse,
    cudaStream_t stream);
cudaError_t nvidia_ntt_batch_coset(
    fr_t* data,
    const fr_t* input,
    uint32_t log_size,
    uint32_t log_blowup,
    uint32_t polynomial_count,
    const fr_t* gen_powers,
    fr_t shift,
    bool perform_shift,
    cudaStream_t stream);
#endif

#include "runtime/exception.cuh"

#if defined(FEATURE_KOALA_BEAR) && !defined(NVIDIA_NTT)
#include "poseidon2/poseidon2_kb31_16.cuh"
#include "poseidon2/poseidon2.cuh"

namespace kb31_fast_ntt {

constexpr uint32_t MOD_C = 0x7f000001u;
constexpr uint32_t R_C = 0x01fffffeu; // 2^32 mod P
// Canonical primitive 2^24-th forward root of unity: 3^127 mod P = 1791270792
// (Montgomery form 0x13c85195u, matching koala_bear.h forward_roots_of_unity[24]).
constexpr uint32_t G24_FWD_CANON = 1791270792u;

constexpr uint32_t mul_canon(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) % MOD_C);
}

constexpr uint32_t pow_canon(uint32_t base, uint32_t exp) {
    uint32_t acc = 1u;
    uint32_t b = base;
    while (exp > 0) {
        if (exp & 1u) acc = mul_canon(acc, b);
        b = mul_canon(b, b);
        exp >>= 1;
    }
    return acc;
}

constexpr uint32_t to_mont_c(uint32_t a) { return mul_canon(a, R_C); }

struct FwdTwiddleTable {
    uint32_t t0[256]; // g_24^k
    uint32_t t1[256]; // g_24^(k << 8)
    uint32_t t2[256]; // g_24^(k << 16)
};

struct Root4096Table {
    uint32_t r[4096]; // omega_4096^k for k = 0..4095
};

constexpr FwdTwiddleTable make_fwd_twiddles() {
    FwdTwiddleTable tbl{};
    const uint32_t g0 = G24_FWD_CANON;
    const uint32_t g1 = pow_canon(g0, 256u);
    const uint32_t g2 = pow_canon(g1, 256u);
    uint32_t cur = 1u;
    for (int k = 0; k < 256; k++) {
        tbl.t0[k] = to_mont_c(cur);
        cur = mul_canon(cur, g0);
    }
    cur = 1u;
    for (int k = 0; k < 256; k++) {
        tbl.t1[k] = to_mont_c(cur);
        cur = mul_canon(cur, g1);
    }
    cur = 1u;
    for (int k = 0; k < 256; k++) {
        tbl.t2[k] = to_mont_c(cur);
        cur = mul_canon(cur, g2);
    }
    return tbl;
}

constexpr Root4096Table make_root4096() {
    Root4096Table tbl{};
    const uint32_t g12 = pow_canon(G24_FWD_CANON, 1u << 12);
    uint32_t cur = 1u;
    for (int k = 0; k < 4096; k++) {
        tbl.r[k] = to_mont_c(cur);
        cur = mul_canon(cur, g12);
    }
    return tbl;
}

// Placed in __device__ (global read-only / L1-cached via __ldg) rather than __constant__
// because warp lanes index distinct twiddle entries (which serializes 32-way in constant cache).
__device__ const FwdTwiddleTable KB31_FWD_TWIDDLES = make_fwd_twiddles();
__device__ const Root4096Table KB31_ROOT4096 = make_root4096();

// 128B-aligned packed twiddle tables so every warp's radix-4 / warp-shuffle / top-stage
// twiddle load is 100% coalesced (eliminating strided L2 sector waste and enabling uint4 loads
// in fusedNttPass2LeafHashBottom5).
struct alignas(128) PackedRootTable {
    alignas(128) uint32_t r1024_w1[256];
    alignas(128) uint32_t r1024_w2[256];
    alignas(128) uint32_t r1024_w3[256];
    alignas(128) uint32_t r512_w1[128];
    alignas(128) uint32_t r512_w2[128];
    alignas(128) uint32_t r512_w3[128];
    alignas(128) uint32_t r64_w1[32];
    alignas(128) uint32_t r64_w2[32];
    alignas(128) uint32_t r64_w3[32];
    alignas(128) uint32_t r64_w32[32];
    alignas(128) uint32_t r128_w1[32];
    alignas(128) uint32_t r128_w2[32];
    alignas(128) uint32_t r128_w3[32];
    alignas(128) uint32_t tw16[16];
    alignas(128) uint32_t tw8[8];
    alignas(128) uint32_t tw4[4];
    alignas(128) uint32_t r2048_sub1[512];
    alignas(128) uint32_t r2048_sub2[512];
    alignas(128) uint32_t r2048_sub3[512];
};

constexpr PackedRootTable make_packed_roots() {
    PackedRootTable t{};
    Root4096Table r = make_root4096();
    for (int i = 0; i < 256; i++) {
        t.r1024_w1[i] = r.r[i << 2];
        t.r1024_w2[i] = r.r[i << 3];
        t.r1024_w3[i] = r.r[i * 12];
    }
    for (int i = 0; i < 128; i++) {
        t.r512_w1[i] = r.r[i << 3];
        t.r512_w2[i] = r.r[i << 4];
        t.r512_w3[i] = r.r[i * 24];
    }
    for (int i = 0; i < 32; i++) {
        t.r64_w1[i] = r.r[i << 4];
        t.r64_w2[i] = r.r[i << 5];
        t.r64_w3[i] = r.r[i * 48];
        t.r64_w32[i] = r.r[i << 6];
        t.r128_w1[i] = r.r[i << 5];
        t.r128_w2[i] = r.r[i << 6];
        t.r128_w3[i] = r.r[i * 96];
    }
    for (int i = 0; i < 16; i++) {
        t.tw16[i] = r.r[i << 7];
    }
    for (int i = 0; i < 8; i++) {
        t.tw8[i] = r.r[i << 8];
    }
    for (int i = 0; i < 4; i++) {
        t.tw4[i] = r.r[i << 9];
    }
    for (int i = 0; i < 512; i++) {
        t.r2048_sub1[i] = r.r[i << 2];
        t.r2048_sub2[i] = r.r[i << 1];
        t.r2048_sub3[i] = r.r[i * 6];
    }
    return t;
}

__device__ const PackedRootTable KB31_PACKED = make_packed_roots();

// Shoup 3-IMAD modular multiplication for KoalaBear (MOD_C = 0x7f000001 < 2^31):
// Given any 32-bit unsigned `a < 2^32` (even unreduced a + b or a + (MOD_C - b) < 2*MOD_C)
// and canonical twiddle `w < MOD_C` with `wp = floor(w * 2^32 / MOD_C)`:
//   q = __umulhi(a, wp); r = a * w - q * MOD_C; -> guaranteed r in [0, 2*MOD_C).
// Uses 3 IMADs (vs 5 IMADs for Montgomery) and works directly on Montgomery-form `a`
// because (a * R) * w_canon === (a * w) * R (mod P).
constexpr uint32_t shoup_wp_c(uint32_t w_canon) {
    return static_cast<uint32_t>((static_cast<uint64_t>(w_canon) << 32) / MOD_C);
}

struct Root4096ShoupTable {
    uint2 r[4096]; // .x = w_canon, .y = floor(w_canon * 2^32 / MOD_C)
};

constexpr Root4096ShoupTable make_root4096_shoup() {
    Root4096ShoupTable tbl{};
    const uint32_t g12 = pow_canon(G24_FWD_CANON, 1u << 12);
    uint32_t cur = 1u;
    for (int k = 0; k < 4096; k++) {
        tbl.r[k] = uint2{cur, shoup_wp_c(cur)};
        cur = mul_canon(cur, g12);
    }
    return tbl;
}

__device__ const Root4096ShoupTable KB31_ROOT4096_SHOUP = make_root4096_shoup();

struct alignas(128) PackedShoupTable {
    alignas(128) uint2 r1024_w1[256];
    alignas(128) uint2 r1024_w2[256];
    alignas(128) uint2 r1024_w3[256];
    alignas(128) uint2 r512_w1[128];
    alignas(128) uint2 r512_w2[128];
    alignas(128) uint2 r512_w3[128];
    alignas(128) uint2 r64_w1[64]; // [0..31] = w1_a, [32..63] = w1_a * W512
    alignas(128) uint2 r64_w2[64]; // [0..31] = w2_a, [32..63] = w2_a * J
    alignas(128) uint2 r64_w3[64]; // [0..31] = w3_a, [32..63] = w3_a * W1536
    alignas(128) uint2 r64_w32[32];
    alignas(128) uint2 r128_w1[32];
    alignas(128) uint2 r128_w2[32];
    alignas(128) uint2 r128_w3[32];
    alignas(128) uint2 tw16[16];
    alignas(128) uint2 tw8[8];
    alignas(128) uint2 tw4[4];
    alignas(128) uint2 r2048_sub1[512];
    alignas(128) uint2 r2048_sub2[512];
    alignas(128) uint2 r2048_sub3[512];
};

constexpr PackedShoupTable make_packed_shoup() {
    PackedShoupTable t{};
    Root4096ShoupTable r = make_root4096_shoup();
    for (int i = 0; i < 256; i++) {
        t.r1024_w1[i] = r.r[i << 2];
        t.r1024_w2[i] = r.r[i << 3];
        t.r1024_w3[i] = r.r[i * 12];
    }
    for (int i = 0; i < 128; i++) {
        t.r512_w1[i] = r.r[i << 3];
        t.r512_w2[i] = r.r[i << 4];
        t.r512_w3[i] = r.r[i * 24];
    }
    for (int i = 0; i < 32; i++) {
        t.r64_w1[i] = r.r[i << 4];
        t.r64_w1[i + 32] = r.r[((i << 4) + 512) & 4095];
        t.r64_w2[i] = r.r[i << 5];
        t.r64_w2[i + 32] = r.r[((i << 5) + 1024) & 4095];
        t.r64_w3[i] = r.r[i * 48];
        t.r64_w3[i + 32] = r.r[(i * 48 + 1536) & 4095];
        t.r64_w32[i] = r.r[i << 6];
        t.r128_w1[i] = r.r[i << 5];
        t.r128_w2[i] = r.r[i << 6];
        t.r128_w3[i] = r.r[i * 96];
    }
    for (int i = 0; i < 16; i++) {
        t.tw16[i] = r.r[i << 7];
    }
    for (int i = 0; i < 8; i++) {
        t.tw8[i] = r.r[i << 8];
    }
    for (int i = 0; i < 4; i++) {
        t.tw4[i] = r.r[i << 9];
    }
    for (int i = 0; i < 512; i++) {
        t.r2048_sub1[i] = r.r[i << 2];
        t.r2048_sub2[i] = r.r[i << 1];
        t.r2048_sub3[i] = r.r[i * 6];
    }
    return t;
}

__device__ const PackedShoupTable KB31_PACKED_SHOUP = make_packed_shoup();

__device__ __forceinline__ uint32_t kb_add_c(uint32_t a, uint32_t b) {
    const uint32_t s = a + b;
    return min(s, s - MOD_C);
}

__device__ __forceinline__ uint32_t kb_sub_c(uint32_t a, uint32_t b) {
    const uint32_t d = a - b;
    return min(d, d + MOD_C);
}

__device__ __forceinline__ uint32_t shoup_mul_u32(uint32_t a, uint2 tw) {
    const uint32_t q = __umulhi(a, tw.y);
    const uint32_t r = a * tw.x - q * MOD_C;
    return min(r, r - MOD_C);
}

__device__ __forceinline__ uint32_t shoup_mul_imm(uint32_t a, uint32_t w, uint32_t wp) {
    const uint32_t q = __umulhi(a, wp);
    const uint32_t r = a * w - q * MOD_C;
    return min(r, r - MOD_C);
}

__device__ __forceinline__ uint2 root4096_shoup_mod(uint32_t idx12) {
    return __ldg(&KB31_ROOT4096_SHOUP.r[idx12 & 4095u]);
}

__device__ __forceinline__ fr_t load_fr_ldg(const uint32_t* p) {
    fr_t v;
    v.val = __ldg(p);
    return v;
}

__device__ __forceinline__ fr_t lookup_fwd_e24(uint32_t e24) {
    fr_t a, b, c;
    a.val = __ldg(&KB31_FWD_TWIDDLES.t0[e24 & 0xFFu]);
    b.val = __ldg(&KB31_FWD_TWIDDLES.t1[(e24 >> 8) & 0xFFu]);
    c.val = __ldg(&KB31_FWD_TWIDDLES.t2[(e24 >> 16) & 0xFFu]);
    return (a * b) * c;
}

__device__ __forceinline__ fr_t root4096_pos(uint32_t idx) {
    fr_t v;
    v.val = __ldg(&KB31_ROOT4096.r[idx]);
    return v;
}

__device__ __forceinline__ fr_t root4096_mod(uint32_t idx12) {
    fr_t v;
    v.val = __ldg(&KB31_ROOT4096.r[idx12 & 4095u]);
    return v;
}

// 5 warp-register DIF stages (half = 16, 8, 4, 2, 1) on one 32-element chunk.
__device__ __forceinline__ fr_t warp_dif_5_stages(fr_t v, uint32_t lane) {
#pragma unroll
    for (uint32_t s = 0; s < 5u; s++) {
        const uint32_t half = 16u >> s;
        const uint32_t tw_shift = 7u + s;
        fr_t partner;
        partner.val = __shfl_xor_sync(0xffffffffu, v.val, half);
        const bool is_hi = (lane & half) != 0u;
        if (!is_hi) {
            v = v + partner;
        } else if (half == 1u) {
            v = partner - v;
        } else {
            const uint32_t j = lane & (half - 1u);
            v = (partner - v) * root4096_pos(j << tw_shift);
        }
    }
    return v;
}

constexpr uint32_t G12_FWD_CANON = pow_canon(G24_FWD_CANON, 1u << 12);
constexpr uint32_t W4096_256_CANON = pow_canon(G12_FWD_CANON, 256u);
constexpr uint32_t W4096_256_WP = shoup_wp_c(W4096_256_CANON);
constexpr uint32_t W4096_512_CANON = pow_canon(G12_FWD_CANON, 512u);
constexpr uint32_t W4096_512_WP = shoup_wp_c(W4096_512_CANON);
constexpr uint32_t W4096_512_MONT = to_mont_c(W4096_512_CANON);
constexpr uint32_t W4096_768_CANON = pow_canon(G12_FWD_CANON, 768u);
constexpr uint32_t W4096_768_WP = shoup_wp_c(W4096_768_CANON);
constexpr uint32_t W4096_1024_CANON = pow_canon(G12_FWD_CANON, 1024u); // J (canonical)
constexpr uint32_t W4096_1024_WP = shoup_wp_c(W4096_1024_CANON);
constexpr uint32_t W4096_1024_MONT = to_mont_c(W4096_1024_CANON); // J (Montgomery)
constexpr uint32_t W4096_1536_CANON = pow_canon(G12_FWD_CANON, 1536u);
constexpr uint32_t W4096_1536_WP = shoup_wp_c(W4096_1536_CANON);
constexpr uint32_t W4096_1536_MONT = to_mont_c(W4096_1536_CANON);
constexpr uint32_t W4096_2304_CANON = pow_canon(G12_FWD_CANON, 2304u);
constexpr uint32_t W4096_2304_WP = shoup_wp_c(W4096_2304_CANON);

__device__ __forceinline__ fr_t fr_from_mont(uint32_t m) {
    fr_t v;
    v.val = m;
    return v;
}

__device__ __forceinline__ uint4 permute_u4(uint4 v, uint32_t m2) {
    if (m2 & 1u) {
        uint32_t tx = v.x;
        v.x = v.y;
        v.y = tx;
        uint32_t tz = v.z;
        v.z = v.w;
        v.w = tz;
    }
    if (m2 & 2u) {
        uint32_t tx = v.x;
        v.x = v.z;
        v.z = tx;
        uint32_t ty = v.y;
        v.y = v.w;
        v.w = ty;
    }
    return v;
}

// Branchless 2-per-lane exchange 5-stage warp DIF NTT on two 32-element chunks (a = c0[lane],
// b = c1[lane]). Halves __shfl_xor_sync ops (5 vs 10), eliminates half-warp branch divergence,
// and uses caller-hoisted twiddles (zero __ldg inside).
// Output layout: a = out[(lane << 1)], b = out[(lane << 1) | 1] within the 64-element block
// (lanes 0..15 hold c0 outputs 0..31 in pairs; lanes 16..31 hold c1 outputs 0..31 in pairs).
__device__ __forceinline__ void warp_dif_5_stages_pair_exch(
    fr_t& a,
    fr_t& b,
    uint32_t lane,
    fr_t tw16,
    fr_t tw8,
    fr_t tw4) {
    const fr_t J = fr_from_mont(W4096_1024_MONT);
    {
        const bool hi = (lane & 16u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a.val : b.val, 16);
        if (hi) a.val = tmp;
        else b.val = tmp;
        const fr_t s = a + b;
        const fr_t d = (a - b) * tw16;
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 8u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a.val : b.val, 8);
        if (hi) a.val = tmp;
        else b.val = tmp;
        const fr_t s = a + b;
        const fr_t d = (a - b) * tw8;
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 4u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a.val : b.val, 4);
        if (hi) a.val = tmp;
        else b.val = tmp;
        const fr_t s = a + b;
        const fr_t d = (a - b) * tw4;
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 2u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a.val : b.val, 2);
        if (hi) a.val = tmp;
        else b.val = tmp;
        const fr_t s = a + b;
        fr_t d = a - b;
        if (lane & 1u) {
            d = d * J;
        }
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 1u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a.val : b.val, 1);
        if (hi) a.val = tmp;
        else b.val = tmp;
        const fr_t s = a + b;
        const fr_t d = a - b;
        a = s;
        b = d;
    }
}

// Shoup 3-IMAD branchless 2-per-lane exchange 5-stage warp DIF NTT.
// Cuts twiddle multiplies from 5 IMAD -> 3 IMAD and eliminates min() on butterfly differences.
__device__ __forceinline__ void warp_dif_5_stages_pair_exch_shoup(
    uint32_t& a,
    uint32_t& b,
    uint32_t lane,
    uint2 tw16,
    uint2 tw8,
    uint2 tw4) {
    {
        const bool hi = (lane & 16u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 16);
        if (hi) a = tmp;
        else b = tmp;
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = shoup_mul_u32(a - b + MOD_C, tw16);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 8u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 8);
        if (hi) a = tmp;
        else b = tmp;
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = shoup_mul_u32(a - b + MOD_C, tw8);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 4u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 4);
        if (hi) a = tmp;
        else b = tmp;
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = shoup_mul_u32(a - b + MOD_C, tw4);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 2u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 2);
        if (hi) a = tmp;
        else b = tmp;
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d =
            (lane & 1u) ? shoup_mul_imm(a - b + MOD_C, W4096_1024_CANON, W4096_1024_WP)
                        : kb_sub_c(a, b);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 1u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 1);
        if (hi) a = tmp;
        else b = tmp;
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = kb_sub_c(a, b);
        a = s;
        b = d;
    }
}

// Low-register variant for 40-reg/thread kernels (loads 224-byte L1-resident tw16/tw8/tw4 on demand).
__device__ __forceinline__ void warp_dif_5_stages_pair_exch_shoup_ldg(
    uint32_t& a,
    uint32_t& b,
    uint32_t lane) {
    {
        const bool hi = (lane & 16u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 16);
        if (hi) a = tmp;
        else b = tmp;
        const uint2 tw16 = __ldg(&KB31_PACKED_SHOUP.tw16[lane & 15u]);
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = shoup_mul_u32(a - b + MOD_C, tw16);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 8u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 8);
        if (hi) a = tmp;
        else b = tmp;
        const uint2 tw8 = __ldg(&KB31_PACKED_SHOUP.tw8[lane & 7u]);
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = shoup_mul_u32(a - b + MOD_C, tw8);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 4u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 4);
        if (hi) a = tmp;
        else b = tmp;
        const uint2 tw4 = __ldg(&KB31_PACKED_SHOUP.tw4[lane & 3u]);
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = shoup_mul_u32(a - b + MOD_C, tw4);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 2u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 2);
        if (hi) a = tmp;
        else b = tmp;
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d =
            (lane & 1u) ? shoup_mul_imm(a - b + MOD_C, W4096_1024_CANON, W4096_1024_WP)
                        : kb_sub_c(a, b);
        a = s;
        b = d;
    }
    {
        const bool hi = (lane & 1u) != 0u;
        const uint32_t tmp = __shfl_xor_sync(0xffffffffu, hi ? a : b, 1);
        if (hi) a = tmp;
        else b = tmp;
        const uint32_t s = kb_add_c(a, b);
        const uint32_t d = kb_sub_c(a, b);
        a = s;
        b = d;
    }
}

// 5 warp-register DIF stages (half = 16, 8, 4, 2, 1) on TWO 32-element chunks in parallel,
// sharing twiddle loads and exposing 2x instruction-level parallelism.
__device__ __forceinline__ void warp_dif_5_stages_pair(fr_t& v0, fr_t& v1, uint32_t lane) {
#pragma unroll
    for (uint32_t s = 0; s < 5u; s++) {
        const uint32_t half = 16u >> s;
        const uint32_t tw_shift = 7u + s;
        fr_t p0, p1;
        p0.val = __shfl_xor_sync(0xffffffffu, v0.val, half);
        p1.val = __shfl_xor_sync(0xffffffffu, v1.val, half);
        const bool is_hi = (lane & half) != 0u;
        if (!is_hi) {
            v0 = v0 + p0;
            v1 = v1 + p1;
        } else if (half == 1u) {
            v0 = p0 - v0;
            v1 = p1 - v1;
        } else {
            const uint32_t j = lane & (half - 1u);
            const fr_t w = root4096_pos(j << tw_shift);
            v0 = (p0 - v0) * w;
            v1 = (p1 - v1) * w;
        }
    }
}

// Pass 1 of 2-pass batched zero-padded coset DIF NTT (natural input -> bit-reversed output).
// Reads only the N non-zero inputs once (coalesced), transposes via s_work so each of the 8 warps
// owns one column q_w = blockIdx.x * 8 + w_q, runs Radix-4 SMEM + warp-shuffle register DIF stages
// with zero cross-warp barriers inside the NTT, multiplies by factored precomputed between-pass
// twiddles omega_M^{q * bitrev(u, R1)} = w_lane * w_chunk * w_s, and writes coalesced TILE_Q = 8
// segments to d_out.
// Must be launched with blockDim.x == 256, gridDim.x == (1 << R2) / 8, gridDim.y == poly_count,
// shared_mem == P_nz * 9 * sizeof(fr_t).
// MODE: 0 = full [poly][u_idx][Q], 1 = selective [poly][slot][Q], 2 = chunked [u_idx][p_loc][Q].
template <uint32_t COUNT, int MODE = 0>
__global__ void zeroPaddedCosetNttPass1(
    fr_t* __restrict__ d_out,
    const fr_t* __restrict__ d_in,
    uint32_t lg_ext,
    uint32_t lg_blowup,
    uint32_t R1,
    uint32_t R2,
    bool perform_shift,
    fr_t shift_arg,
    const int32_t* __restrict__ d_u_to_slot = nullptr,
    uint32_t num_slots = 0u,
    uint32_t poly_start = 0u) {
    constexpr uint32_t TILE_Q = 8u;
    constexpr uint32_t STRIDE_Q = 9u; // padded by 1 -> coprime to 32 -> zero bank conflicts

    extern __shared__ fr_t s_work[]; // [P_nz * STRIDE_Q]

    const uint32_t poly = blockIdx.y;
    const uint32_t chunk_polys = gridDim.y;
    // Coalesced global-memory coordinates (stride 1 along q within each 8-thread group).
    const uint32_t g_q_loc = threadIdx.x & (TILE_Q - 1u);
    const uint32_t g_p_tid = threadIdx.x >> 3; // 0..31
    const uint32_t q_g = blockIdx.x * TILE_Q + g_q_loc;

    // Warp-per-column coordinates for barrier-free intra-warp NTT.
    const uint32_t w_q = threadIdx.x >> 5;   // 0..7
    const uint32_t lane = threadIdx.x & 31u; // 0..31
    const uint32_t q_w = blockIdx.x * TILE_Q + w_q;

    const uint32_t Q = 1u << R2;
    const uint32_t B = 1u << lg_blowup;
    const uint32_t R1_nz = R1 - lg_blowup;
    const uint32_t P_nz = 1u << R1_nz;
    const size_t N = static_cast<size_t>(1) << (lg_ext - lg_blowup);
    const size_t M = static_cast<size_t>(1) << lg_ext;

    const fr_t* in_poly = d_in + static_cast<size_t>(poly_start + poly) * N;
    fr_t* out_poly = (MODE == 1)
                         ? (d_out + static_cast<size_t>(poly) * static_cast<size_t>(num_slots) * Q)
                         : ((MODE == 0) ? (d_out + static_cast<size_t>(poly) * M) : d_out);

    // Coalesced global load + optional coset shift -> transpose into s_work.
    fr_t shift_q;
    fr_t shift_step_p;
    if (perform_shift) {
        // encoder.rs passes shift_arg = user_shift / group_gen; multiply back by group_gen (0x5fffffau).
        fr_t ggen;
        ggen.val = 0x5fffffau;
        const fr_t user_shift = shift_arg * ggen;
        shift_q = user_shift ^ (g_p_tid * Q + q_g);
        shift_step_p = user_shift ^ (32u * Q);
    }

#pragma unroll
    for (uint32_t idx = 0; idx < COUNT; idx++) {
        const uint32_t p = g_p_tid + (idx << 5);
        if (p < P_nz) {
            fr_t val = in_poly[static_cast<size_t>(p) * Q + q_g];
            if (perform_shift) {
                val *= shift_q;
                shift_q *= shift_step_p;
            }
            s_work[p * STRIDE_Q + g_q_loc] = val;
        }
    }
    __syncthreads();

    // Cache warp-local inputs in registers (for s = 1..B-1 and for R1_nz <= 5 register NTT).
    fr_t in_vals[COUNT];
    if (B > 1u || R1_nz <= 5u) {
#pragma unroll
        for (uint32_t idx = 0; idx < COUNT; idx++) {
            const uint32_t p = (idx << 5) + lane;
            if (p < P_nz) {
                in_vals[idx] = s_work[p * STRIDE_Q + w_q];
            }
        }
    }

    const uint32_t r1_to_12 = 12u - R1;
    const uint32_t ext_to_24 = 24u - lg_ext;

    // Precompute factored between-pass twiddles once per column q_w:
    // For u_idx = (s << R1_nz) + (chunk << 5) + lane (R1_nz >= 5):
    //   u_rev = (rev5(lane) << (R1 - 5)) + (rev_{R1_nz-5}(chunk) << lg_blowup) + s_rev
    //   omega_M^{q_w * u_rev} = w_lane * w_chunk * w_s
    fr_t w_lane;
    fr_t my_w_chunk = root4096_pos(0u); // 1 in Montgomery form
    if (R1_nz >= 5u) {
        const uint32_t hi_bits = R1_nz - 5u;
        const uint32_t rev_lane = __brev(lane) >> 27u;
        const uint32_t e_lane =
            static_cast<uint32_t>((static_cast<uint64_t>(q_w) * (rev_lane << (R1 - 5u))) << ext_to_24) &
            0xFFFFFFu;
        w_lane = lookup_fwd_e24(e_lane);
        if (hi_bits > 0u && lane < COUNT) {
            const uint32_t rev_c = __brev(lane) >> (32u - hi_bits);
            const uint32_t e_c =
                static_cast<uint32_t>((static_cast<uint64_t>(q_w) * (rev_c << lg_blowup)) << ext_to_24) &
                0xFFFFFFu;
            my_w_chunk = lookup_fwd_e24(e_c);
        }
    } else {
        if (lane < P_nz) {
            const uint32_t rev_lane = (R1_nz == 0u) ? 0u : (__brev(lane) >> (32u - R1_nz));
            const uint32_t e_lane =
                static_cast<uint32_t>((static_cast<uint64_t>(q_w) * (rev_lane << lg_blowup)) << ext_to_24) &
                0xFFFFFFu;
            w_lane = lookup_fwd_e24(e_lane);
        } else {
            w_lane = my_w_chunk;
        }
    }

    const fr_t J = root4096_pos(1024u);

    for (uint32_t s = 0; s < B; s++) {
        const uint32_t s_rev = (lg_blowup == 0u) ? 0u : (__brev(s) >> (32u - lg_blowup));
        fr_t w_lane_s = w_lane;
        if (s_rev != 0u) {
            const uint32_t e_s =
                static_cast<uint32_t>((static_cast<uint64_t>(q_w) * s_rev) << ext_to_24) &
                0xFFFFFFu;
            w_lane_s = w_lane * lookup_fwd_e24(e_s);
        }

        if (R1_nz <= 5u) {
            fr_t v = in_vals[0];
            if (s_rev != 0u && lane < P_nz) {
                v *= root4096_mod((lane * s_rev) << r1_to_12);
            }
            if (R1_nz == 5u) {
                v = warp_dif_5_stages(v, lane);
            } else {
                for (uint32_t st = 0; st < R1_nz; st++) {
                    const uint32_t half = 1u << (R1_nz - 1u - st);
                    const uint32_t tw_shift = 12u - R1_nz + st;
                    fr_t partner;
                    partner.val = __shfl_xor_sync(0xffffffffu, v.val, half);
                    if (lane < P_nz) {
                        const bool is_hi = (lane & half) != 0u;
                        if (!is_hi) {
                            v = v + partner;
                        } else if (half == 1u) {
                            v = partner - v;
                        } else {
                            const uint32_t j = lane & (half - 1u);
                            v = (partner - v) * root4096_pos(j << tw_shift);
                        }
                    }
                }
            }
            if (lane < P_nz) {
                s_work[lane * STRIDE_Q + w_q] = v * w_lane_s;
            }
        } else {
            // For s == 0, s_work already holds the unscaled inputs from the initial transpose.
            if (s > 0u) {
#pragma unroll
                for (uint32_t idx = 0; idx < COUNT; idx++) {
                    const uint32_t p = (idx << 5) + lane;
                    s_work[p * STRIDE_Q + w_q] =
                        in_vals[idx] * root4096_mod((p * s_rev) << r1_to_12);
                }
                __syncwarp();
            }

            // Warp-local Radix-4 SMEM DIF stages (zero __syncthreads()!).
            const uint32_t smem_stages = R1_nz - 5u;
            const uint32_t quarter_total = P_nz >> 2;
            for (uint32_t stage = 0; stage + 1u < smem_stages; stage += 2u) {
                const uint32_t shift_blk = R1_nz - 2u - stage;
                const uint32_t quarter = 1u << shift_blk;
                const uint32_t tw_shift = 12u - R1_nz + stage;
                for (uint32_t b = lane; b < quarter_total; b += 32u) {
                    const uint32_t blk = b >> shift_blk;
                    const uint32_t j = b & (quarter - 1u);
                    const uint32_t i0 = (blk << (R1_nz - stage)) + j;
                    const uint32_t i1 = i0 + quarter;
                    const uint32_t i2 = i1 + quarter;
                    const uint32_t i3 = i2 + quarter;
                    const fr_t x0 = s_work[i0 * STRIDE_Q + w_q];
                    const fr_t x1 = s_work[i1 * STRIDE_Q + w_q];
                    const fr_t x2 = s_work[i2 * STRIDE_Q + w_q];
                    const fr_t x3 = s_work[i3 * STRIDE_Q + w_q];
                    const fr_t t0 = x0 + x2;
                    const fr_t t1 = x1 + x3;
                    const fr_t d0 = x0 - x2;
                    const fr_t d1 = (x1 - x3) * J;
                    const fr_t w1 = root4096_pos(j << tw_shift);
                    const fr_t w2 = root4096_pos(j << (tw_shift + 1u));
                    s_work[i0 * STRIDE_Q + w_q] = t0 + t1;
                    s_work[i1 * STRIDE_Q + w_q] = (t0 - t1) * w2;
                    s_work[i2 * STRIDE_Q + w_q] = (d0 + d1) * w1;
                    s_work[i3 * STRIDE_Q + w_q] = ((d0 - d1) * w1) * w2;
                }
                __syncwarp();
            }

            // Final 5 (or 6, fusing half = 32 when smem_stages is odd) DIF stages in warp registers
            // + fused between-pass twiddle multiply.
            const uint32_t num_chunks64 = P_nz >> 6; // >= 1 since R1_nz >= 6
            if ((smem_stages & 1u) != 0u) {
                const fr_t w32 = root4096_pos(lane << 6);
                for (uint32_t c64 = 0; c64 < num_chunks64; c64++) {
                    const uint32_t c0 = c64 << 1;
                    const uint32_t c1 = c0 | 1u;
                    const uint32_t p0 = (c0 << 5) + lane;
                    const uint32_t p1 = (c1 << 5) + lane;
                    const fr_t v0 = s_work[p0 * STRIDE_Q + w_q];
                    const fr_t v1 = s_work[p1 * STRIDE_Q + w_q];
                    fr_t u = v0 + v1;
                    fr_t w = (v0 - v1) * w32;
                    warp_dif_5_stages_pair(u, w, lane);
                    fr_t wc0, wc1;
                    wc0.val = __shfl_sync(0xffffffffu, my_w_chunk.val, static_cast<int>(c0));
                    wc1.val = __shfl_sync(0xffffffffu, my_w_chunk.val, static_cast<int>(c1));
                    s_work[p0 * STRIDE_Q + w_q] = (u * w_lane_s) * wc0;
                    s_work[p1 * STRIDE_Q + w_q] = (w * w_lane_s) * wc1;
                }
            } else {
                for (uint32_t c64 = 0; c64 < num_chunks64; c64++) {
                    const uint32_t c0 = c64 << 1;
                    const uint32_t c1 = c0 | 1u;
                    const uint32_t p0 = (c0 << 5) + lane;
                    const uint32_t p1 = (c1 << 5) + lane;
                    fr_t v0 = s_work[p0 * STRIDE_Q + w_q];
                    fr_t v1 = s_work[p1 * STRIDE_Q + w_q];
                    warp_dif_5_stages_pair(v0, v1, lane);
                    fr_t wc0, wc1;
                    wc0.val = __shfl_sync(0xffffffffu, my_w_chunk.val, static_cast<int>(c0));
                    wc1.val = __shfl_sync(0xffffffffu, my_w_chunk.val, static_cast<int>(c1));
                    s_work[p0 * STRIDE_Q + w_q] = (v0 * w_lane_s) * wc0;
                    s_work[p1 * STRIDE_Q + w_q] = (v1 * w_lane_s) * wc1;
                }
            }
        }

        __syncthreads();

        // Coalesced global store from s_work back to d_out.
#pragma unroll
        for (uint32_t idx = 0; idx < COUNT; idx++) {
            const uint32_t p = g_p_tid + (idx << 5);
            if (p < P_nz) {
                const uint32_t u_idx = (s << R1_nz) + p;
                if constexpr (MODE == 1) {
                    const int32_t slot = __ldg(d_u_to_slot + u_idx);
                    if (slot >= 0) {
                        out_poly[static_cast<size_t>(slot) * Q + q_g] =
                            s_work[p * STRIDE_Q + g_q_loc];
                    }
                } else if constexpr (MODE == 2) {
                    out_poly[(static_cast<size_t>(u_idx) * chunk_polys + poly) * Q + q_g] =
                        s_work[p * STRIDE_Q + g_q_loc];
                } else {
                    out_poly[static_cast<size_t>(u_idx) * Q + q_g] =
                        s_work[p * STRIDE_Q + g_q_loc];
                }
            }
        }
        if (s + 1u < B) {
            __syncthreads();
        }
    }
}

// Pass 2 of 2-pass batched zero-padded coset DIF NTT.
// Each block processes one contiguous Q = 2^R2 row in-place in shared memory, executing paired
// Radix-4 DIF SMEM stages and fusing the final 5 (or 6 when R2 is even) stages directly in warp
// registers via __shfl_xor_sync.
// Must be launched with gridDim.x == num_rows, gridDim.y == poly_count, shared_mem == Q * sizeof(fr_t).
__global__ void zeroPaddedCosetNttPass2(
    fr_t* __restrict__ d_out,
    uint32_t num_rows,
    uint32_t R2) {
    extern __shared__ fr_t s_buf[]; // [Q]

    const uint32_t row_idx = blockIdx.x;
    const uint32_t poly = blockIdx.y;
    const uint32_t Q = 1u << R2;
    const size_t poly_stride = static_cast<size_t>(num_rows) * Q;
    fr_t* row = d_out + static_cast<size_t>(poly) * poly_stride + static_cast<size_t>(row_idx) * Q;

    // Coalesced vectorized load into shared memory (Q >= 256 is a multiple of 4).
    const uint32_t q4 = Q >> 2;
    uint4* s_buf4 = reinterpret_cast<uint4*>(s_buf);
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (uint32_t i = threadIdx.x; i < q4; i += blockDim.x) {
        s_buf4[i] = row4[i];
    }
    __syncthreads();

    // Shared-memory Radix-4 DIF stages: pairs of stages from 0 .. smem_stages - 1.
    const uint32_t smem_stages = R2 - 5u;
    const uint32_t quarter_total = Q >> 2;
    const fr_t J = root4096_pos(1024u);
    for (uint32_t stage = 0; stage + 1u < smem_stages; stage += 2u) {
        const uint32_t shift_blk = R2 - 2u - stage;
        const uint32_t quarter = 1u << shift_blk;
        const uint32_t tw_shift = 12u - R2 + stage;
        for (uint32_t b = threadIdx.x; b < quarter_total; b += blockDim.x) {
            const uint32_t blk = b >> shift_blk;
            const uint32_t j = b & (quarter - 1u);
            const uint32_t i0 = (blk << (R2 - stage)) + j;
            const uint32_t i1 = i0 + quarter;
            const uint32_t i2 = i1 + quarter;
            const uint32_t i3 = i2 + quarter;
            const fr_t x0 = s_buf[i0];
            const fr_t x1 = s_buf[i1];
            const fr_t x2 = s_buf[i2];
            const fr_t x3 = s_buf[i3];
            const fr_t t0 = x0 + x2;
            const fr_t t1 = x1 + x3;
            const fr_t d0 = x0 - x2;
            const fr_t d1 = (x1 - x3) * J;
            const fr_t w1 = root4096_pos(j << tw_shift);
            const fr_t w2 = root4096_pos(j << (tw_shift + 1u));
            s_buf[i0] = t0 + t1;
            s_buf[i1] = (t0 - t1) * w2;
            s_buf[i2] = (d0 + d1) * w1;
            s_buf[i3] = ((d0 - d1) * w1) * w2;
        }
        __syncthreads();
    }

    // Final 5 (or 6, fusing half = 32 when smem_stages is odd) DIF stages in warp registers
    // + direct coalesced 64-bit global store.
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t num_warps = blockDim.x >> 5;
    const uint32_t num_chunks64 = Q >> 6;
    const fr_t tw16 = load_fr_ldg(&KB31_PACKED.tw16[lane & 15u]);
    const fr_t tw8 = load_fr_ldg(&KB31_PACKED.tw8[lane & 7u]);
    const fr_t tw4 = load_fr_ldg(&KB31_PACKED.tw4[lane & 3u]);
    if ((smem_stages & 1u) != 0u) {
        const fr_t w32 = load_fr_ldg(&KB31_PACKED.r64_w32[lane]);
        for (uint32_t c64 = warp; c64 < num_chunks64; c64 += num_warps) {
            const uint32_t base = c64 << 6;
            const fr_t v0 = s_buf[base + lane];
            const fr_t v1 = s_buf[base + 32u + lane];
            fr_t u = v0 + v1;
            fr_t w = (v0 - v1) * w32;
            warp_dif_5_stages_pair_exch(u, w, lane, tw16, tw8, tw4);
            reinterpret_cast<uint2*>(&row[base])[lane] = make_uint2(u.val, w.val);
        }
    } else {
        for (uint32_t c64 = warp; c64 < num_chunks64; c64 += num_warps) {
            const uint32_t base = c64 << 6;
            fr_t v0 = s_buf[base + lane];
            fr_t v1 = s_buf[base + 32u + lane];
            warp_dif_5_stages_pair_exch(v0, v1, lane, tw16, tw8, tw4);
            reinterpret_cast<uint2*>(&row[base])[lane] = make_uint2(v0.val, v1.val);
        }
    }
}

// Gather contiguous query subtrees out of the selective Pass-2 buffer into d_subtrees[q][p][leaf].
__global__ void gatherDftQuerySubtreesKernel(
    const fr_t* __restrict__ d_sel,
    fr_t* __restrict__ d_subtrees,
    const uint32_t* __restrict__ d_query_slots,
    const uint32_t* __restrict__ d_query_offs,
    uint32_t num_queries,
    uint32_t poly_count,
    uint32_t num_slots,
    uint32_t Q,
    uint32_t subtree_leaves) {
    const uint32_t q = blockIdx.x;
    if (q >= num_queries) return;
    const uint32_t slot = __ldg(d_query_slots + q);
    const uint32_t off = __ldg(d_query_offs + q);
    const size_t poly_stride = static_cast<size_t>(num_slots) * Q;
    if (subtree_leaves == 32u) {
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t p = blockIdx.y * 8u + (threadIdx.x >> 5);
        if (p < poly_count) {
            d_subtrees[(static_cast<size_t>(q) * poly_count + p) * 32u + lane] =
                d_sel[static_cast<size_t>(p) * poly_stride + static_cast<size_t>(slot) * Q + off +
                      lane];
        }
    } else {
        const uint32_t p = blockIdx.y;
        if (p < poly_count) {
            const fr_t* src =
                d_sel + static_cast<size_t>(p) * poly_stride + static_cast<size_t>(slot) * Q + off;
            fr_t* dst =
                d_subtrees + (static_cast<size_t>(q) * poly_count + p) * subtree_leaves;
            for (uint32_t leaf = threadIdx.x; leaf < subtree_leaves; leaf += blockDim.x) {
                dst[leaf] = src[leaf];
            }
        }
    }
}

// High-occupancy 512-thread (2 warps/column, TILE_Q=8 with 128-bit uint4 global/SMEM I/O,
// register-fused Stage 2+3..9 with zero intermediate SMEM round-trip, branchless 2-per-lane
// exchange warp DIF, 32/16 KiB SMEM -> 3 blocks/SM = 100% occupancy) Pass 1 of 2-pass batched
// zero-padded coset DIF NTT.
template <uint32_t P_NZ, int MODE = 0>
__global__ __launch_bounds__(512, (P_NZ == 1024u) ? 2 : 3) void zeroPaddedCosetNttPass1_512(
    fr_t* __restrict__ d_out,
    const fr_t* __restrict__ d_in,
    uint32_t lg_ext,
    uint32_t lg_blowup,
    uint32_t R1,
    uint32_t R2,
    bool perform_shift,
    fr_t shift_arg,
    const int32_t* __restrict__ d_u_to_slot = nullptr,
    uint32_t num_slots = 0u,
    uint32_t poly_start = 0u) {
    static_assert(P_NZ == 512u || P_NZ == 1024u, "P_NZ must be 512 or 1024");
    constexpr uint32_t TILE_Q = 8u;
    constexpr uint32_t R1_nz = (P_NZ == 1024u) ? 10u : 9u;
    constexpr uint32_t IN_VEC = P_NZ >> 8; // 4 uint4s (=16 fr_t) for 1024, 2 uint4s for 512

    extern __shared__ fr_t s_work[];
    // Involution on p (p ^ ((p >> 5) & 1)) + XOR on q guarantees 0 bank conflicts for:
    //  1) uint4 row loads/stores (128-bit STS/LDS across 16 rows x 2 threads/row),
    //  2) stride-1 column reads/writes (Stage 0+1, Stage 2+3), AND
    //  3) stride-2 column writes (Stage 4..9 branchless 2-per-lane output).
    auto swiz = [](uint32_t p, uint32_t q) {
        return ((p ^ ((p >> 5) & 1u)) << 3) | (q ^ ((p >> 2) & 7u));
    };

    const uint32_t poly = blockIdx.y;
    const uint32_t chunk_polys = gridDim.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t g_q4 = tid & 1u;     // 0 or 1 (which half of TILE_Q=8)
    const uint32_t g_p_tid = tid >> 1;  // 0..255
    const uint32_t q_g4 = blockIdx.x * TILE_Q + (g_q4 << 2);
    const uint32_t g_m = (g_p_tid >> 2) & 7u;
    const uint32_t g_m2 = g_m & 3u;
    const uint32_t g_smem_base =
        ((g_p_tid ^ ((g_p_tid >> 5) & 1u)) << 3) | ((g_q4 ^ (g_m >> 2)) << 2);

    const uint32_t warp = tid >> 5; // 0..15
    const uint32_t w_q = warp >> 1; // 0..7
    const uint32_t sub_w = warp & 1u;
    const uint32_t lane = tid & 31u;
    const uint32_t q_w = blockIdx.x * TILE_Q + w_q;

    const uint32_t Q = 1u << R2;
    const uint32_t B = 1u << lg_blowup;
    const size_t N = static_cast<size_t>(1) << (lg_ext - lg_blowup);
    const size_t M = static_cast<size_t>(1) << lg_ext;

    const fr_t* in_poly = d_in + static_cast<size_t>(poly_start + poly) * N;
    fr_t* out_poly = (MODE == 1)
                         ? (d_out + static_cast<size_t>(poly) * static_cast<size_t>(num_slots) * Q)
                         : ((MODE == 0) ? (d_out + static_cast<size_t>(poly) * M) : d_out);

    const uint32_t* q_meta =
        (MODE == 1) ? reinterpret_cast<const uint32_t*>(d_u_to_slot + (1u << R1)) : nullptr;

    fr_t shift_q;
    fr_t shift_step_p;
    fr_t user_shift;
    if constexpr (MODE == 0) {
        if (perform_shift) {
            fr_t ggen;
            ggen.val = 0x5fffffau;
            user_shift = shift_arg * ggen;
            shift_q = user_shift ^ (g_p_tid * Q + q_g4);
            shift_step_p = user_shift ^ (256u * Q);
        }
    }

    // Store in_vals already in SMEM-permuted order so s > 0 reloads emit STS.128 directly.
    uint4 in_vals[IN_VEC];
#pragma unroll
    for (uint32_t idx = 0; idx < IN_VEC; idx++) {
        const uint32_t p = g_p_tid + (idx << 8);
        uint4 v = *reinterpret_cast<const uint4*>(&in_poly[static_cast<size_t>(p) * Q + q_g4]);
        if constexpr (MODE == 0) {
            if (perform_shift) {
                fr_t f0, f1, f2, f3;
                f0.val = v.x;
                f1.val = v.y;
                f2.val = v.z;
                f3.val = v.w;
                const fr_t sq1 = shift_q * user_shift;
                const fr_t sq2 = sq1 * user_shift;
                const fr_t sq3 = sq2 * user_shift;
                f0 *= shift_q;
                f1 *= sq1;
                f2 *= sq2;
                f3 *= sq3;
                v = make_uint4(f0.val, f1.val, f2.val, f3.val);
                shift_q *= shift_step_p;
            }
        }
        const uint4 sv = permute_u4(v, g_m2);
        in_vals[idx] = sv;
        *reinterpret_cast<uint4*>(&s_work[g_smem_base + (idx << 11)]) = sv;
    }
    __syncthreads();

    const uint32_t r1_to_12 = 12u - R1;
    const uint32_t ext_to_24 = 24u - lg_ext;
    constexpr uint32_t hi_bits = R1_nz - 5u;

    const uint32_t idx32_a = (lane & 15u) << 1;
    const uint32_t rev_lane_a = __brev(idx32_a) >> 27u;
    const uint32_t e_lane_a =
        static_cast<uint32_t>((static_cast<uint64_t>(q_w) * (rev_lane_a << (R1 - 5u))) << ext_to_24) &
        0xFFFFFFu;
    const fr_t w_lane_a = lookup_fwd_e24(e_lane_a);
    const uint32_t e_bit4 =
        static_cast<uint32_t>((static_cast<uint64_t>(q_w) << (R1 - 1u + ext_to_24)) & 0xFFFFFFu);
    const fr_t w_bit4 = lookup_fwd_e24(e_bit4);

    fr_t my_w_chunk = root4096_pos(0u);
    if (lane < (1u << hi_bits)) {
        const uint32_t rev_c = __brev(lane) >> (32u - hi_bits);
        const uint32_t e_c =
            static_cast<uint32_t>((static_cast<uint64_t>(q_w) * (rev_c << lg_blowup)) << ext_to_24) &
            0xFFFFFFu;
        my_w_chunk = lookup_fwd_e24(e_c);
    }

    for (uint32_t s = 0; s < B; s++) {
        uint32_t c64_mask = 0xffffffffu;
        if constexpr (MODE == 1) {
            c64_mask = __ldg(q_meta + s);
            if (c64_mask == 0u) {
                continue;
            }
        }
        const uint32_t s_rev = (lg_blowup == 0u) ? 0u : (__brev(s) >> (32u - lg_blowup));
        fr_t w_la_s = w_lane_a;
        if (s_rev != 0u) {
            const uint32_t e_s =
                static_cast<uint32_t>((static_cast<uint64_t>(q_w) * s_rev) << ext_to_24) &
                0xFFFFFFu;
            w_la_s = w_lane_a * lookup_fwd_e24(e_s);
        }
        const fr_t w_lb_s = w_la_s * w_bit4;

        if (s > 0u) {
#pragma unroll
            for (uint32_t idx = 0; idx < IN_VEC; idx++) {
                const uint32_t p = g_p_tid + (idx << 8);
                const uint4 sv = in_vals[idx];
                const uint2 tw = root4096_shoup_mod((p * s_rev) << r1_to_12);
                *reinterpret_cast<uint4*>(&s_work[g_smem_base + (idx << 11)]) = make_uint4(
                    shoup_mul_u32(sv.x, tw),
                    shoup_mul_u32(sv.y, tw),
                    shoup_mul_u32(sv.z, tw),
                    shoup_mul_u32(sv.w, tw));
            }
            __syncthreads();
        }

        if constexpr (P_NZ == 1024u) {
            // Stage 0+1 (Radix-4, quarter = 256)
#pragma unroll
            for (uint32_t it = 0; it < 4u; it++) {
                const uint32_t j = (sub_w << 7) + (it << 5) + lane;
                const uint32_t x0 = s_work[swiz(j, w_q)].val;
                const uint32_t x1 = s_work[swiz(j + 256u, w_q)].val;
                const uint32_t x2 = s_work[swiz(j + 512u, w_q)].val;
                const uint32_t x3 = s_work[swiz(j + 768u, w_q)].val;
                const uint32_t t0 = kb_add_c(x0, x2);
                const uint32_t t1 = kb_add_c(x1, x3);
                const uint32_t d0 = kb_sub_c(x0, x2);
                const uint32_t d1 =
                    shoup_mul_imm(x1 - x3 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                const uint2 w1 = __ldg(&KB31_PACKED_SHOUP.r1024_w1[j]);
                const uint2 w2 = __ldg(&KB31_PACKED_SHOUP.r1024_w2[j]);
                const uint2 w3 = __ldg(&KB31_PACKED_SHOUP.r1024_w3[j]);
                s_work[swiz(j, w_q)].val = kb_add_c(t0, t1);
                s_work[swiz(j + 256u, w_q)].val = shoup_mul_u32(t0 - t1 + MOD_C, w2);
                s_work[swiz(j + 512u, w_q)].val = shoup_mul_u32(d0 + d1, w1);
                s_work[swiz(j + 768u, w_q)].val = shoup_mul_u32(d0 - d1 + MOD_C, w3);
            }
            __syncthreads();

            // Stage 2+3 + Stage 4..9 fused completely in warp registers (zero intermediate
            // SMEM round-trip and zero __syncwarp()).
            const uint2 w32 = __ldg(&KB31_PACKED_SHOUP.r64_w32[lane]);
            const uint2 tw16 = __ldg(&KB31_PACKED_SHOUP.tw16[lane & 15u]);
            const uint2 tw8 = __ldg(&KB31_PACKED_SHOUP.tw8[lane & 7u]);
            const uint2 tw4 = __ldg(&KB31_PACKED_SHOUP.tw4[lane & 3u]);

            auto finish_c64 = [&](uint32_t c64, uint32_t v0, uint32_t v1) {
                uint32_t u = kb_add_c(v0, v1);
                uint32_t w = shoup_mul_u32(v0 - v1 + MOD_C, w32);
                warp_dif_5_stages_pair_exch_shoup(u, w, lane, tw16, tw8, tw4);
                fr_t wc;
                wc.val = __shfl_sync(
                    0xffffffffu, my_w_chunk.val, static_cast<int>((c64 << 1) | (lane >> 4)));
                const fr_t wa = w_la_s * wc;
                const fr_t wb = w_lb_s * wc;
                fr_t uf, wf;
                uf.val = u;
                wf.val = w;
                const uint32_t p_a = (c64 << 6) + (lane << 1);
                s_work[swiz(p_a, w_q)] = uf * wa;
                s_work[swiz(p_a | 1u, w_q)] = wf * wb;
            };

#pragma unroll 1
            for (uint32_t b_loc = 0; b_loc < 2u; b_loc++) {
                const uint32_t blk = (sub_w << 1) + b_loc;
                if constexpr (MODE == 1) {
                    if (((c64_mask >> (blk << 2)) & 0xfu) == 0u) {
                        continue;
                    }
                }
                const uint32_t base = (blk << 8) + lane;
                uint32_t t0_a, t1_a, d0_a, d1_a;
                {
                    const uint32_t x0 = s_work[swiz(base, w_q)].val;
                    const uint32_t x1 = s_work[swiz(base + 64u, w_q)].val;
                    const uint32_t x2 = s_work[swiz(base + 128u, w_q)].val;
                    const uint32_t x3 = s_work[swiz(base + 192u, w_q)].val;
                    t0_a = kb_add_c(x0, x2);
                    t1_a = kb_add_c(x1, x3);
                    d0_a = kb_sub_c(x0, x2);
                    d1_a = shoup_mul_imm(x1 - x3 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                }
                uint32_t t0_b, t1_b, d0_b, d1_b;
                {
                    const uint32_t x0 = s_work[swiz(base + 32u, w_q)].val;
                    const uint32_t x1 = s_work[swiz(base + 96u, w_q)].val;
                    const uint32_t x2 = s_work[swiz(base + 160u, w_q)].val;
                    const uint32_t x3 = s_work[swiz(base + 224u, w_q)].val;
                    t0_b = kb_add_c(x0, x2);
                    t1_b = kb_add_c(x1, x3);
                    d0_b = kb_sub_c(x0, x2);
                    d1_b = shoup_mul_imm(x1 - x3 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                }
                const uint32_t c64_base = blk << 2;
                if (MODE != 1 || (c64_mask & (1u << (c64_base + 0u))) != 0u) {
                    finish_c64(c64_base + 0u, kb_add_c(t0_a, t1_a), kb_add_c(t0_b, t1_b));
                }
                if (MODE != 1 || (c64_mask & (1u << (c64_base + 1u))) != 0u) {
                    const uint2 w2_a = __ldg(&KB31_PACKED_SHOUP.r64_w2[lane]);
                    const uint2 w2_b = __ldg(&KB31_PACKED_SHOUP.r64_w2[lane + 32u]);
                    finish_c64(
                        c64_base + 1u,
                        shoup_mul_u32(t0_a - t1_a + MOD_C, w2_a),
                        shoup_mul_u32(t0_b - t1_b + MOD_C, w2_b));
                }
                if (MODE != 1 || (c64_mask & (1u << (c64_base + 2u))) != 0u) {
                    const uint2 w1_a = __ldg(&KB31_PACKED_SHOUP.r64_w1[lane]);
                    const uint2 w1_b = __ldg(&KB31_PACKED_SHOUP.r64_w1[lane + 32u]);
                    finish_c64(
                        c64_base + 2u,
                        shoup_mul_u32(d0_a + d1_a, w1_a),
                        shoup_mul_u32(d0_b + d1_b, w1_b));
                }
                if (MODE != 1 || (c64_mask & (1u << (c64_base + 3u))) != 0u) {
                    const uint2 w3_a = __ldg(&KB31_PACKED_SHOUP.r64_w3[lane]);
                    const uint2 w3_b = __ldg(&KB31_PACKED_SHOUP.r64_w3[lane + 32u]);
                    finish_c64(
                        c64_base + 3u,
                        shoup_mul_u32(d0_a - d1_a + MOD_C, w3_a),
                        shoup_mul_u32(d0_b - d1_b + MOD_C, w3_b));
                }
            }
        } else {
            // P_NZ == 512: Stage 0+1 (Radix-4, quarter = 128) using 3-IMAD Shoup.
#pragma unroll
            for (uint32_t it = 0; it < 2u; it++) {
                const uint32_t j = (sub_w << 6) + (it << 5) + lane;
                const uint32_t x0 = s_work[swiz(j, w_q)].val;
                const uint32_t x1 = s_work[swiz(j + 128u, w_q)].val;
                const uint32_t x2 = s_work[swiz(j + 256u, w_q)].val;
                const uint32_t x3 = s_work[swiz(j + 384u, w_q)].val;
                const uint32_t t0 = kb_add_c(x0, x2);
                const uint32_t t1 = kb_add_c(x1, x3);
                const uint32_t d0 = kb_sub_c(x0, x2);
                const uint32_t d1 =
                    shoup_mul_imm(x1 - x3 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                const uint2 w1 = __ldg(&KB31_PACKED_SHOUP.r512_w1[j]);
                const uint2 w2 = __ldg(&KB31_PACKED_SHOUP.r512_w2[j]);
                const uint2 w3 = __ldg(&KB31_PACKED_SHOUP.r512_w3[j]);
                s_work[swiz(j, w_q)].val = kb_add_c(t0, t1);
                s_work[swiz(j + 128u, w_q)].val = shoup_mul_u32(t0 - t1 + MOD_C, w2);
                s_work[swiz(j + 256u, w_q)].val = shoup_mul_u32(d0 + d1, w1);
                s_work[swiz(j + 384u, w_q)].val = shoup_mul_u32(d0 - d1 + MOD_C, w3);
            }
            __syncthreads();

            // Stage 2+3 (quarter = 32) + Stages 4..8 fused completely in warp registers.
            const uint2 tw16 = __ldg(&KB31_PACKED_SHOUP.tw16[lane & 15u]);
            const uint2 tw8 = __ldg(&KB31_PACKED_SHOUP.tw8[lane & 7u]);
            const uint2 tw4 = __ldg(&KB31_PACKED_SHOUP.tw4[lane & 3u]);

            auto finish_c64_512 = [&](uint32_t c64, uint32_t a, uint32_t b) {
                warp_dif_5_stages_pair_exch_shoup(a, b, lane, tw16, tw8, tw4);
                fr_t wc;
                wc.val = __shfl_sync(
                    0xffffffffu, my_w_chunk.val, static_cast<int>((c64 << 1) | (lane >> 4)));
                const fr_t wa = w_la_s * wc;
                const fr_t wb = w_lb_s * wc;
                fr_t af, bf;
                af.val = a;
                bf.val = b;
                const uint32_t p_a = (c64 << 6) + (lane << 1);
                s_work[swiz(p_a, w_q)] = af * wa;
                s_work[swiz(p_a | 1u, w_q)] = bf * wb;
            };

#pragma unroll 1
            for (uint32_t b_loc = 0; b_loc < 2u; b_loc++) {
                const uint32_t blk = (sub_w << 1) + b_loc;
                if constexpr (MODE == 1) {
                    if (((c64_mask >> (blk << 1)) & 0x3u) == 0u) {
                        continue;
                    }
                }
                const uint32_t i0 = (blk << 7) + lane;
                const uint32_t x0 = s_work[swiz(i0, w_q)].val;
                const uint32_t x1 = s_work[swiz(i0 + 32u, w_q)].val;
                const uint32_t x2 = s_work[swiz(i0 + 64u, w_q)].val;
                const uint32_t x3 = s_work[swiz(i0 + 96u, w_q)].val;
                const uint32_t t0 = kb_add_c(x0, x2);
                const uint32_t t1 = kb_add_c(x1, x3);
                const uint32_t d0 = kb_sub_c(x0, x2);
                const uint32_t d1 =
                    shoup_mul_imm(x1 - x3 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                if (MODE != 1 || (c64_mask & (1u << (blk << 1))) != 0u) {
                    const uint2 w2_s2 = __ldg(&KB31_PACKED_SHOUP.r128_w2[lane]);
                    finish_c64_512(
                        blk << 1, kb_add_c(t0, t1), shoup_mul_u32(t0 - t1 + MOD_C, w2_s2));
                }
                if (MODE != 1 || (c64_mask & (1u << ((blk << 1) | 1u))) != 0u) {
                    const uint2 w1_s2 = __ldg(&KB31_PACKED_SHOUP.r128_w1[lane]);
                    const uint2 w3_s2 = __ldg(&KB31_PACKED_SHOUP.r128_w3[lane]);
                    finish_c64_512(
                        (blk << 1) | 1u,
                        shoup_mul_u32(d0 + d1, w1_s2),
                        shoup_mul_u32(d0 - d1 + MOD_C, w3_s2));
                }
            }
        }
        __syncthreads();

        if constexpr (MODE == 1) {
            const uint32_t beg = __ldg(q_meta + 16u + s);
            const uint32_t end = __ldg(q_meta + 16u + s + 1u);
            const uint32_t cnt = end - beg;
            for (uint32_t k = g_p_tid; k < cnt; k += 256u) {
                const uint32_t packed = __ldg(q_meta + 33u + beg + k);
                const uint32_t p = packed >> 16;
                const uint32_t slot = packed & 0xffffu;
                const uint32_t pm = (p >> 2) & 7u;
                const uint32_t smem_off =
                    ((p ^ ((p >> 5) & 1u)) << 3) | ((g_q4 ^ (pm >> 2)) << 2);
                const uint4 sv = *reinterpret_cast<const uint4*>(&s_work[smem_off]);
                *reinterpret_cast<uint4*>(&out_poly[static_cast<size_t>(slot) * Q + q_g4]) =
                    permute_u4(sv, pm & 3u);
            }
        } else {
#pragma unroll
            for (uint32_t idx = 0; idx < IN_VEC; idx++) {
                const uint32_t p = g_p_tid + (idx << 8);
                const uint32_t u_idx = (s << R1_nz) + p;
                const uint4 sv = *reinterpret_cast<const uint4*>(&s_work[g_smem_base + (idx << 11)]);
                const uint4 gv = permute_u4(sv, g_m2);
                if constexpr (MODE == 2) {
                    *reinterpret_cast<uint4*>(
                        &out_poly[(static_cast<size_t>(u_idx) * chunk_polys + poly) * Q + q_g4]) =
                        gv;
                } else {
                    *reinterpret_cast<uint4*>(&out_poly[static_cast<size_t>(u_idx) * Q + q_g4]) =
                        gv;
                }
            }
        }
        if (s + 1u < B) {
            __syncthreads();
        }
    }
}

// Fused Pass-2 DIF NTT + Poseidon2-KoalaBear16 leaf hashing + bottom-5 Merkle compression.
// Processes 512 leaves per block (1 leaf/thread, 16 KiB SMEM -> 3 blocks/SM = 100% occupancy
// with 32-bit m4_32 Poseidon2 external rounds, overlapping NTT barriers with Poseidon2 compute,
// and fusing Stages 2..8 of the 512-pt DIF NTT inside warp registers).
// For R2_VAL == 10 (Q = 1024): gridDim.x = 2*P = M / 512, row_idx = blockIdx.x >> 1, sub = blockIdx.x & 1.
// For R2_VAL == 11 (Q = 2048): gridDim.x = 4*P = M / 512, row_idx = blockIdx.x >> 2, sub = blockIdx.x & 3.
template <uint32_t R2_VAL>
__global__ __launch_bounds__(512, 2) void fusedNttPass2LeafHashBottom5(
    const fr_t* __restrict__ d_chunk,
    uint4* __restrict__ d_sponge4,
    kb31_t (*digests)[poseidon2_kb31_16::constants::DIGEST_WIDTH],
    uint32_t chunk_polys,
    uint32_t tree_height,
    bool is_first_chunk,
    bool is_last_chunk,
    uint32_t mid_stride_u4) {
    static_assert(R2_VAL == 10u || R2_VAL == 11u, "R2_VAL must be 10 or 11");
    static_assert(sizeof(fr_t) == sizeof(kb31_t) && sizeof(fr_t) == 4, "32-bit KoalaBear");

    using HashParams = poseidon2_kb31_16::KoalaBear;
    using Hasher_t = poseidon2::StaticHasher<HashParams>;

    // 16 KiB 16-byte-aligned shared memory, aliased as fr_t[8][512] during NTT and FDW_t[512]
    // during bottom-5 Merkle compression.
    __shared__ uint4 s_raw[1024];
    fr_t (*s_ntt)[512] = reinterpret_cast<fr_t (*)[512]>(s_raw);

    const uint32_t tid = threadIdx.x;
    const uint32_t grp4 = tid >> 7;   // 0..3
    const uint32_t ltid = tid & 127u; // 0..127
    const uint32_t warp = tid >> 5;   // 0..15
    const uint32_t lane = tid & 31u;  // 0..31

    constexpr uint32_t Q = 1u << R2_VAL;
    const uint32_t row_idx = (R2_VAL == 11u) ? (blockIdx.x >> 2) : (blockIdx.x >> 1);
    const uint32_t sub = (R2_VAL == 11u) ? (blockIdx.x & 3u) : (blockIdx.x & 1u);
    const fr_t* row_base = d_chunk + static_cast<size_t>(row_idx) * chunk_polys * Q;

    kb31_t state[16];
    if (is_first_chunk) {
#pragma unroll
        for (int i = 0; i < 16; i++) {
            state[i].set_to_zero();
        }
    } else {
        const uint4* sp_in = d_sponge4 + static_cast<size_t>(blockIdx.x) * 4u * 512u + tid;
        const uint4 v0 = __ldg(sp_in + 0u * 512u);
        const uint4 v1 = __ldg(sp_in + 1u * 512u);
        const uint4 v2 = __ldg(sp_in + 2u * 512u);
        const uint4 v3 = __ldg(sp_in + 3u * 512u);
        state[0].val = v0.x;  state[1].val = v0.y;  state[2].val = v0.z;  state[3].val = v0.w;
        state[4].val = v1.x;  state[5].val = v1.y;  state[6].val = v1.z;  state[7].val = v1.w;
        state[8].val = v2.x;  state[9].val = v2.y;  state[10].val = v2.z; state[11].val = v2.w;
        state[12].val = v3.x; state[13].val = v3.y; state[14].val = v3.z; state[15].val = v3.w;
    }

#pragma unroll 1
    for (uint32_t j = 0; j < chunk_polys; j += 8u) {
        if (j > 0u) {
            __syncthreads();
        }
        const uint32_t n = (chunk_polys - j < 8u) ? (chunk_polys - j) : 8u;

        // Step 1: Coalesced uint4 load of up to 8 polynomials + split top DIF stage(s) into 512-pt
        // using 3-IMAD Shoup modular multiplication (KB31_PACKED_SHOUP.r2048_sub1/2/3).
        if constexpr (R2_VAL == 10u) {
            const uint2* sw1 = KB31_PACKED_SHOUP.r2048_sub1 + (ltid << 2);
#pragma unroll
            for (uint32_t pass = 0; pass < 2u; pass++) {
                const uint32_t g = (pass << 2) + grp4;
                if (g < n) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        row_base + static_cast<size_t>(j + g) * Q);
                    uint4* dst4 = reinterpret_cast<uint4*>(s_ntt[g]);
                    const uint4 a4 = __ldg(src4 + ltid);
                    const uint4 b4 = __ldg(src4 + 128u + ltid);
                    const fr_t* a = reinterpret_cast<const fr_t*>(&a4);
                    const fr_t* b = reinterpret_cast<const fr_t*>(&b4);
                    __align__(16) fr_t out[4];
                    if (sub == 0u) {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            out[c].val = kb_add_c(a[c].val, b[c].val);
                        }
                    } else {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            out[c].val =
                                shoup_mul_u32(a[c].val - b[c].val + MOD_C, __ldg(sw1 + c));
                        }
                    }
                    dst4[ltid] = *reinterpret_cast<const uint4*>(out);
                }
            }
        } else {
            const uint2* sw1 = KB31_PACKED_SHOUP.r2048_sub1 + (ltid << 2);
            const uint2* sw2 = KB31_PACKED_SHOUP.r2048_sub2 + (ltid << 2);
            const uint2* sw3 = KB31_PACKED_SHOUP.r2048_sub3 + (ltid << 2);
#pragma unroll 1
            for (uint32_t pass = 0; pass < 2u; pass++) {
                const uint32_t g = (pass << 2) + grp4;
                if (g < n) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(
                        row_base + static_cast<size_t>(j + g) * Q);
                    uint4* dst4 = reinterpret_cast<uint4*>(s_ntt[g]);
                    // Fold (x0, x2) into a4 before loading (x1, x3) to minimize peak live regs.
                    uint4 a4 = __ldg(src4 + ltid);
                    const uint4 x2_4 = __ldg(src4 + 256u + ltid);
                    fr_t* a = reinterpret_cast<fr_t*>(&a4);
                    const fr_t* x2 = reinterpret_cast<const fr_t*>(&x2_4);
                    if (sub < 2u) {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            a[c].val = kb_add_c(a[c].val, x2[c].val);
                        }
                    } else {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            a[c].val = kb_sub_c(a[c].val, x2[c].val);
                        }
                    }
                    uint4 b4 = __ldg(src4 + 128u + ltid);
                    const uint4 x3_4 = __ldg(src4 + 384u + ltid);
                    fr_t* b = reinterpret_cast<fr_t*>(&b4);
                    const fr_t* x3 = reinterpret_cast<const fr_t*>(&x3_4);
                    if (sub == 0u) {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            a[c].val = kb_add_c(a[c].val, kb_add_c(b[c].val, x3[c].val));
                        }
                    } else if (sub == 1u) {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const uint32_t t1 = kb_add_c(b[c].val, x3[c].val);
                            a[c].val = shoup_mul_u32(a[c].val - t1 + MOD_C, __ldg(sw1 + c));
                        }
                    } else if (sub == 2u) {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const uint32_t d = shoup_mul_imm(
                                b[c].val - x3[c].val + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                            a[c].val = shoup_mul_u32(a[c].val + d, __ldg(sw2 + c));
                        }
                    } else {
#pragma unroll
                        for (int c = 0; c < 4; c++) {
                            const uint32_t d = shoup_mul_imm(
                                b[c].val - x3[c].val + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                            a[c].val = shoup_mul_u32(a[c].val - d + MOD_C, __ldg(sw3 + c));
                        }
                    }
                    dst4[ltid] = a4;
                }
            }
        }
        __syncthreads();

        // Step 2: 512-pt DIF NTT Stages 0+1 (Radix-4, quarter = 128) using 3-IMAD Shoup.
        {
            const uint2 w1 = __ldg(&KB31_PACKED_SHOUP.r512_w1[ltid]);
            const uint2 w2 = __ldg(&KB31_PACKED_SHOUP.r512_w2[ltid]);
            const uint2 w3 = __ldg(&KB31_PACKED_SHOUP.r512_w3[ltid]);
#pragma unroll
            for (uint32_t pass = 0; pass < 2u; pass++) {
                const uint32_t g = (pass << 2) + grp4;
                if (g < n) {
                    fr_t* s = s_ntt[g];
                    const uint32_t x0 = s[ltid].val;
                    const uint32_t x1 = s[ltid + 128u].val;
                    const uint32_t x2 = s[ltid + 256u].val;
                    const uint32_t x3 = s[ltid + 384u].val;
                    const uint32_t t0 = kb_add_c(x0, x2);
                    const uint32_t t1 = kb_add_c(x1, x3);
                    const uint32_t d0 = kb_sub_c(x0, x2);
                    const uint32_t d1 =
                        shoup_mul_imm(x1 - x3 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                    s[ltid].val = kb_add_c(t0, t1);
                    s[ltid + 128u].val = shoup_mul_u32(t0 - t1 + MOD_C, w2);
                    s[ltid + 256u].val = shoup_mul_u32(d0 + d1, w1);
                    s[ltid + 384u].val = shoup_mul_u32(d0 - d1 + MOD_C, w3);
                }
            }
        }
        __syncthreads();

        // Step 3: 512-pt DIF NTT Stages 2+3 (Radix-4, quarter = 32) + Stages 4..8 (warp-shuffle)
        // fused completely in warp registers using 3-IMAD Shoup with zero intermediate __syncthreads().
        {
            const uint2 tw16 = __ldg(&KB31_PACKED_SHOUP.tw16[lane & 15u]);
            const uint2 tw8 = __ldg(&KB31_PACKED_SHOUP.tw8[lane & 7u]);
            const uint2 tw4 = __ldg(&KB31_PACKED_SHOUP.tw4[lane & 3u]);
            const uint2 w2_l = __ldg(&KB31_PACKED_SHOUP.r128_w2[lane]);
            const uint2 w1_l = __ldg(&KB31_PACKED_SHOUP.r128_w1[lane]);
            const uint2 w3_l = __ldg(&KB31_PACKED_SHOUP.r128_w3[lane]);
            for (uint32_t blk_idx = warp; blk_idx < (n << 2); blk_idx += 16u) {
                const uint32_t g = blk_idx >> 2;
                const uint32_t base = (blk_idx & 3u) << 7;
                fr_t* s = s_ntt[g];
                const uint32_t x0 = s[base + lane].val;
                const uint32_t x1 = s[base + 32u + lane].val;
                const uint32_t x2 = s[base + 64u + lane].val;
                const uint32_t x3 = s[base + 96u + lane].val;
                const uint32_t t0 = kb_add_c(x0, x2);
                const uint32_t t1 = kb_add_c(x1, x3);
                const uint32_t d0 = kb_sub_c(x0, x2);
                const uint32_t d1 =
                    shoup_mul_imm(x1 - x3 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                uint2* s2 = reinterpret_cast<uint2*>(&s[base]);
                {
                    uint32_t y0 = kb_add_c(t0, t1);
                    uint32_t y1 = shoup_mul_u32(t0 - t1 + MOD_C, w2_l);
                    warp_dif_5_stages_pair_exch_shoup(y0, y1, lane, tw16, tw8, tw4);
                    s2[lane] = make_uint2(y0, y1);
                }
                {
                    uint32_t y2 = shoup_mul_u32(d0 + d1, w1_l);
                    uint32_t y3 = shoup_mul_u32(d0 - d1 + MOD_C, w3_l);
                    warp_dif_5_stages_pair_exch_shoup(y2, y3, lane, tw16, tw8, tw4);
                    s2[32u + lane] = make_uint2(y2, y3);
                }
            }
        }
        __syncthreads();

        // Step 4: Absorb into Poseidon2 sponge state and permute.
        if (n == 8u) {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                state[k].val = s_ntt[k][tid].val;
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                if (static_cast<uint32_t>(k) < n) {
                    state[k].val = s_ntt[k][tid].val;
                }
            }
        }
        const bool need_lo = (j + 16u > chunk_polys);
        const bool need_hi = !(is_last_chunk && (j + 8u >= chunk_polys));
        Hasher_t::permute_inline_masked(state, need_lo, need_hi);
    }

    if (!is_last_chunk) {
        uint4* sp_out = d_sponge4 + static_cast<size_t>(blockIdx.x) * 4u * 512u + tid;
        sp_out[0u * 512u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        sp_out[1u * 512u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
        sp_out[2u * 512u] = make_uint4(state[8].val, state[9].val, state[10].val, state[11].val);
        sp_out[3u * 512u] = make_uint4(state[12].val, state[13].val, state[14].val, state[15].val);
    } else if (mid_stride_u4 != 0u) {
        // Split bottom-5 Merkle: run levels 0..1 in-block (512 -> 256 -> 128 digests) with
        // bank-conflict-free sw(u) = u ^ ((u >> 3) & 7u), then write 128 lvl-2 digests to
        // d_sponge4 so compress3LvlBottom5Kernel finishes levels 2..4 at 100% warp utilization.
        auto sw = [](uint32_t u) -> uint32_t { return u ^ ((u >> 3) & 7u); };
        __syncthreads();
        uint4* s_dig4 = s_raw;
        s_dig4[sw(2u * tid + 0u)] =
            make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        s_dig4[sw(2u * tid + 1u)] =
            make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
        __syncthreads();

        // Levels 0..1: 512 -> 256 -> 128 in a single unrolled-1 loop to keep I-cache compact.
#pragma unroll 1
        for (int lvl = 0; lvl < 2; lvl++) {
            const uint32_t half = 256u >> lvl;
            if (tid < half) {
                const uint4 a0 = s_dig4[sw(4u * tid + 0u)];
                const uint4 a1 = s_dig4[sw(4u * tid + 1u)];
                const uint4 b0 = s_dig4[sw(4u * tid + 2u)];
                const uint4 b1 = s_dig4[sw(4u * tid + 3u)];
                state[0].val = a0.x;  state[1].val = a0.y;  state[2].val = a0.z;  state[3].val = a0.w;
                state[4].val = a1.x;  state[5].val = a1.y;  state[6].val = a1.z;  state[7].val = a1.w;
                state[8].val = b0.x;  state[9].val = b0.y;  state[10].val = b0.z; state[11].val = b0.w;
                state[12].val = b1.x; state[13].val = b1.y; state[14].val = b1.z; state[15].val = b1.w;
                Hasher_t::permute_inline_digest(state);
            }
            if (lvl == 0) {
                __syncthreads();
                if (tid < 256u) {
                    s_dig4[sw(2u * tid + 0u)] =
                        make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
                    s_dig4[sw(2u * tid + 1u)] =
                        make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
                }
                __syncthreads();
            } else if (tid < 128u) {
                uint4* mid_out4 = d_sponge4 + static_cast<size_t>(blockIdx.x) * mid_stride_u4;
                mid_out4[2u * tid + 0u] =
                    make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
                mid_out4[2u * tid + 1u] =
                    make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
            }
        }
    } else {
        // Fallback: in-block 5-level Merkle compression when no scratch buffer is provided.
        __syncthreads();
        uint4* s_dig4 = s_raw;
        s_dig4[2u * tid + 0u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
        s_dig4[2u * tid + 1u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
        __syncthreads();

#pragma unroll 1
        for (int lvl = 0; lvl < 5; lvl++) {
            const uint32_t half = 256u >> lvl;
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
            __syncthreads();
            if (tid < half) {
                s_dig4[2u * tid + 0u] = make_uint4(state[0].val, state[1].val, state[2].val, state[3].val);
                s_dig4[2u * tid + 1u] = make_uint4(state[4].val, state[5].val, state[6].val, state[7].val);
            }
            __syncthreads();
        }

        if (tid < 32u) {
            const size_t storedHeight = static_cast<size_t>(tree_height - 5u);
            const size_t storedLeafBase = (static_cast<size_t>(1) << storedHeight) - 1u;
            uint4* out_dst4 = reinterpret_cast<uint4*>(
                digests[storedLeafBase + static_cast<size_t>(blockIdx.x) * 16u]);
            out_dst4[tid] = s_dig4[tid];
        }
    }
}

// 100%-coalesced, zero-bank-conflict, warp-cooperative 3-level Merkle compression
// (levels 2..4 of bottom-5): each warp cooperatively compresses 256 lvl-2 digests
// (= 2 Pass-2 blocks) into 32 stored digests with zero __syncthreads(), 100% lane
// utilization on every level (7 full-warp perms / 32 stored digests), and coalesced
// uint4 global loads/stores via sw(u) = u ^ ((u >> 3) & 7u).
__global__ __launch_bounds__(128, 6) void compress3LvlBottom5Kernel(
    const uint4* __restrict__ d_mid4,
    kb31_t (*digests)[poseidon2_kb31_16::constants::DIGEST_WIDTH],
    uint32_t tree_height,
    uint32_t mid_stride_u4) {
    using HashParams = poseidon2_kb31_16::KoalaBear;
    using Hasher_t = poseidon2::StaticHasher<HashParams>;

    // 4 warps * 256 uint4s = 1024 uint4s = 16 KiB/block -> 6 blocks/SM = 96 KiB.
    __shared__ uint4 s_mem[1024];

    const uint32_t storedHeight = tree_height - 5u;
    const uint32_t num_stored = 1u << storedHeight;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const size_t w_idx = static_cast<size_t>(blockIdx.x) * 4u + warp_id;
    if (w_idx * 32u >= num_stored) {
        return;
    }

    auto sw = [](uint32_t u) -> uint32_t { return u ^ ((u >> 3) & 7u); };

    uint4* const s_warp = s_mem + static_cast<size_t>(warp_id) * 256u;
    uint4* const s_in = s_warp;
    uint4* const s_l3 = s_warp + 128u;
    uint4* const s_l4 = s_warp + 192u;

    auto store_digest = [&](uint4* dst, const kb31_t st[16]) {
        dst[sw(2u * lane + 0u)] = make_uint4(st[0].val, st[1].val, st[2].val, st[3].val);
        dst[sw(2u * lane + 1u)] = make_uint4(st[4].val, st[5].val, st[6].val, st[7].val);
    };

    auto compress_smem_and_reg = [&](const uint4* s_left, kb31_t st[16]) {
        const uint32_t src_l = (lane & 15u) << 1;
        const uint32_t src_r = src_l | 1u;
        uint32_t tmp_l[8];
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const uint32_t v = st[k].val;
            tmp_l[k] = __shfl_sync(0xffffffffu, v, src_l);
            st[8 + k].val = __shfl_sync(0xffffffffu, v, src_r);
        }
        __syncwarp();
        if (lane < 16u) {
            const uint4 a0 = s_left[sw(4u * lane + 0u)];
            const uint4 a1 = s_left[sw(4u * lane + 1u)];
            const uint4 b0 = s_left[sw(4u * lane + 2u)];
            const uint4 b1 = s_left[sw(4u * lane + 3u)];
            st[0].val = a0.x;  st[1].val = a0.y;  st[2].val = a0.z;  st[3].val = a0.w;
            st[4].val = a1.x;  st[5].val = a1.y;  st[6].val = a1.z;  st[7].val = a1.w;
            st[8].val = b0.x;  st[9].val = b0.y;  st[10].val = b0.z; st[11].val = b0.w;
            st[12].val = b1.x; st[13].val = b1.y; st[14].val = b1.z; st[15].val = b1.w;
        } else {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                st[k].val = tmp_l[k];
            }
        }
        Hasher_t::permute_inline_digest(st);
    };

    kb31_t st[16];
#pragma unroll 1
    for (uint32_t c = 0u; c < 2u; ++c) {
        const uint4* const blk_base = d_mid4 + (w_idx * 2u + c) * mid_stride_u4;
#pragma unroll 1
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint4* p = blk_base + static_cast<size_t>(sub) * 128u;
            s_in[sw(lane + 0u)] = __ldg(p + lane + 0u);
            s_in[sw(lane + 32u)] = __ldg(p + lane + 32u);
            s_in[sw(lane + 64u)] = __ldg(p + lane + 64u);
            s_in[sw(lane + 96u)] = __ldg(p + lane + 96u);
            __syncwarp();
            const uint4 a0 = s_in[sw(4u * lane + 0u)];
            const uint4 a1 = s_in[sw(4u * lane + 1u)];
            const uint4 b0 = s_in[sw(4u * lane + 2u)];
            const uint4 b1 = s_in[sw(4u * lane + 3u)];
            st[0].val = a0.x;  st[1].val = a0.y;  st[2].val = a0.z;  st[3].val = a0.w;
            st[4].val = a1.x;  st[5].val = a1.y;  st[6].val = a1.z;  st[7].val = a1.w;
            st[8].val = b0.x;  st[9].val = b0.y;  st[10].val = b0.z; st[11].val = b0.w;
            st[12].val = b1.x; st[13].val = b1.y; st[14].val = b1.z; st[15].val = b1.w;
            Hasher_t::permute_inline_digest(st);
            if (sub == 0u) {
                store_digest(s_l3, st);
            }
        }
        // Level 3: 64 -> 32 lvl-4 digests for this Pass-2 block.
        compress_smem_and_reg(s_l3, st);
        if (c == 0u) {
            store_digest(s_l4, st);
        }
    }

    // Level 4: 64 -> 32 stored digests for this warp, then coalesced uint4 global store.
    compress_smem_and_reg(s_l4, st);
    store_digest(s_in, st);
    __syncwarp();
    const size_t storedLeafBase = static_cast<size_t>(num_stored) - 1u;
    uint4* out_dst4 = reinterpret_cast<uint4*>(digests[storedLeafBase + w_idx * 32u]);
    out_dst4[lane] = s_in[sw(lane)];
    out_dst4[lane + 32u] = s_in[sw(lane + 32u)];
}

template __global__ void zeroPaddedCosetNttPass1<1u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<2u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<4u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<8u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<16u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<32u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);

template __global__ void zeroPaddedCosetNttPass1<1u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<2u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<4u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<8u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<16u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<32u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);

template __global__ void zeroPaddedCosetNttPass1<1u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<2u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<4u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<8u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<16u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1<32u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);

template __global__ void zeroPaddedCosetNttPass1_512<512u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1_512<1024u, 0>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1_512<512u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1_512<1024u, 1>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1_512<512u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);
template __global__ void zeroPaddedCosetNttPass1_512<1024u, 2>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t, const int32_t* __restrict__, uint32_t, uint32_t);

template __global__ void fusedNttPass2LeafHashBottom5<10u>(
    const fr_t* __restrict__, uint4* __restrict__, kb31_t (*)[poseidon2_kb31_16::constants::DIGEST_WIDTH], uint32_t, uint32_t, bool, bool, uint32_t);
template __global__ void fusedNttPass2LeafHashBottom5<11u>(
    const fr_t* __restrict__, uint4* __restrict__, kb31_t (*)[poseidon2_kb31_16::constants::DIGEST_WIDTH], uint32_t, uint32_t, bool, bool, uint32_t);

// Exact Montgomery reduction for a 4-FMA sum of KoalaBear values in [0, P):
// 4 * (P - 1)^2 < 2^64 (no u64 wrap) and hi = (p >> 32) < 2*P, so a single
// branchless min(hi, hi - P) restores p < P * 2^32 for monty_reduce_32.
__device__ __forceinline__ uint32_t monty_reduce_4fma(uint64_t p) {
    constexpr uint32_t P = 0x7f000001u;
    const uint32_t lo = static_cast<uint32_t>(p);
    uint32_t hi = static_cast<uint32_t>(p >> 32);
    hi = min(hi, hi - P);
    const uint64_t pr = (static_cast<uint64_t>(hi) << 32) | lo;
    return poseidon2_kb31_16::KoalaBear::monty_reduce_32(pr);
}

// Factorized 64x16 pruned query Re-DFT kernel for MODE=1 (lg_blowup == 2, P_NZ in {512, 1024},
// num_slots <= 128, Q % 32 == 0).
// Factorizes p = M0 * p1 + p0 (M0 = P_NZ / 16 in {32, 64}, p1 in [0, 16)):
//   Y_q[u] = sum_{p0=0}^{M0-1} omega_P^{p0 * k_u} * (sum_{p1=0}^{15} x[M0*p1 + p0] * omega_64^{p1 * (k_u & 63)})
// Each block processes TILE_Q = 32 consecutive columns (100% coalesced 128B DRAM loads/stores)
// across 256 threads (8 warps): each warp loads one distinct p0 ONCE (zero redundant DRAM reads),
// steps incrementally across the 4 cosets s_sub = 0..3, and accumulates 8 p0 terms per coset via
// 4-FMA exact Montgomery reductions over coset-grouped query slots with static-register
// accumulators (`acc[4][4]`), SMEM `s_w64` + epilogue `s_e24` tables, and zero dynamic SMEM
// (17.1 KiB static SMEM, 64 regs -> 4 active blocks/SM = 67% occupancy on SM89/SM120).
template <uint32_t P_NZ>
__global__ __launch_bounds__(256, 4) void zeroPaddedCosetNttPass1Pruned64(
    fr_t* __restrict__ d_out,
    const fr_t* __restrict__ d_in,
    uint32_t lg_ext,
    uint32_t R1,
    uint32_t R2,
    const int32_t* __restrict__ d_u_to_slot,
    uint32_t num_slots) {
    static_assert(P_NZ == 512u || P_NZ == 1024u, "P_NZ must be 512 or 1024");
    constexpr uint32_t R1_nz = (P_NZ == 1024u) ? 10u : 9u;
    constexpr uint32_t M0 = P_NZ >> 4; // 64 for 1024, 32 for 512
    constexpr uint32_t TILE_Q = 32u;

    // 16 KiB bank-conflict-free SMEM: s_T[warp][r_hi][lane] (bank == lane for all 32 lanes).
    // Reused at epilogue to cache KB31_FWD_TWIDDLES.t0/t1/t2 (3 KiB).
    __shared__ fr_t s_T[8][16][32];
    __shared__ uint16_t s_slot_k[128];
    __shared__ uint16_t s_grp_k[128];
    __shared__ uint8_t s_grp_slot[128];
    __shared__ uint8_t s_sub_off[5];
    __shared__ uint8_t s_cnt[4];
    __shared__ uint8_t s_cur[4];
    __shared__ uint2 s_w64_shoup[16];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;  // 0..7
    const uint32_t lane = tid & 31u; // 0..31
    const uint32_t poly = blockIdx.y;
    const uint32_t Q = 1u << R2;
    const uint32_t q = blockIdx.x * TILE_Q + lane;

    if (tid < 16u) {
        s_w64_shoup[tid] = __ldg(&KB31_ROOT4096_SHOUP.r[tid << 6]);
    }
    const uint32_t* q_meta = reinterpret_cast<const uint32_t*>(d_u_to_slot + (1u << R1));
    if (tid < 128u) {
        const uint32_t s = tid >> 5; // 0..3 (B == 4)
        const uint32_t beg = __ldg(q_meta + 16u + s);
        const uint32_t end = __ldg(q_meta + 16u + s + 1u);
        for (uint32_t idx = beg + (tid & 31u); idx < end; idx += 32u) {
            const uint32_t packed = __ldg(q_meta + 33u + idx);
            const uint32_t u = (s << R1_nz) | (packed >> 16);
            const uint32_t slot = packed & 0xffffu;
            s_slot_k[slot] = static_cast<uint16_t>(__brev(u) >> (32u - R1));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        s_cnt[0] = 0;
        s_cnt[1] = 0;
        s_cnt[2] = 0;
        s_cnt[3] = 0;
        for (uint32_t slot = 0; slot < num_slots; slot++) {
            s_cnt[s_slot_k[slot] & 3u]++;
        }
        s_sub_off[0] = 0;
        s_cur[0] = 0;
        s_sub_off[1] = s_cur[1] = s_cnt[0];
        s_sub_off[2] = s_cur[2] = s_cnt[0] + s_cnt[1];
        s_sub_off[3] = s_cur[3] = s_cnt[0] + s_cnt[1] + s_cnt[2];
        s_sub_off[4] = static_cast<uint8_t>(num_slots);
        for (uint32_t slot = 0; slot < num_slots; slot++) {
            const uint16_t k_u = s_slot_k[slot];
            const uint32_t pos = s_cur[k_u & 3u]++;
            s_grp_k[pos] = k_u;
            s_grp_slot[pos] = static_cast<uint8_t>(slot);
        }
    }
    __syncthreads();

    // Static compile-time register accumulators: 4 s_subs x 4 slots/warp = 32 slots/s_sub (16 regs).
    fr_t acc[4][4];
#pragma unroll
    for (int s = 0; s < 4; s++) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
            acc[s][j].val = 0u;
        }
    }

    const size_t N = static_cast<size_t>(P_NZ) << R2;
    const fr_t* in_poly = d_in + static_cast<size_t>(poly) * N + q;
    fr_t* out_poly = d_out + static_cast<size_t>(poly) * static_cast<size_t>(num_slots) * Q + q;

    const uint32_t r1_to_12 = 12u - R1;

    auto stage2_dot8 = [&](uint32_t k_u, uint32_t p0_base) -> fr_t {
        const uint32_t r_hi = (k_u >> 2) & 15u;
        const uint32_t step = (k_u << r1_to_12) & 4095u;
        uint32_t ang = ((p0_base * k_u) << r1_to_12) & 4095u;
        uint64_t pA, pB;
        {
            const fr_t v0 = s_T[0][r_hi][lane], w0 = root4096_pos(ang); ang = (ang + step) & 4095u;
            const fr_t v1 = s_T[1][r_hi][lane], w1 = root4096_pos(ang); ang = (ang + step) & 4095u;
            const fr_t v2 = s_T[2][r_hi][lane], w2 = root4096_pos(ang); ang = (ang + step) & 4095u;
            const fr_t v3 = s_T[3][r_hi][lane], w3 = root4096_pos(ang); ang = (ang + step) & 4095u;
            asm("mul.wide.u32 %0, %1, %2;\n\t"
                "mad.wide.u32 %0, %3, %4, %0;\n\t"
                "mad.wide.u32 %0, %5, %6, %0;\n\t"
                "mad.wide.u32 %0, %7, %8, %0;\n\t"
                : "=&l"(pA)
                : "r"(v0.val), "r"(w0.val), "r"(v1.val), "r"(w1.val),
                  "r"(v2.val), "r"(w2.val), "r"(v3.val), "r"(w3.val));
        }
        {
            const fr_t v4 = s_T[4][r_hi][lane], w4 = root4096_pos(ang); ang = (ang + step) & 4095u;
            const fr_t v5 = s_T[5][r_hi][lane], w5 = root4096_pos(ang); ang = (ang + step) & 4095u;
            const fr_t v6 = s_T[6][r_hi][lane], w6 = root4096_pos(ang); ang = (ang + step) & 4095u;
            const fr_t v7 = s_T[7][r_hi][lane], w7 = root4096_pos(ang);
            asm("mul.wide.u32 %0, %1, %2;\n\t"
                "mad.wide.u32 %0, %3, %4, %0;\n\t"
                "mad.wide.u32 %0, %5, %6, %0;\n\t"
                "mad.wide.u32 %0, %7, %8, %0;\n\t"
                : "=&l"(pB)
                : "r"(v4.val), "r"(w4.val), "r"(v5.val), "r"(w5.val),
                  "r"(v6.val), "r"(w6.val), "r"(v7.val), "r"(w7.val));
        }
        // Reduce hi of pA and pB into [0, P) so pA' + pB' < 2*P*2^32 < 2^64,
        // then perform a single monty_reduce_32 for all 8 terms.
        uint32_t hiA = static_cast<uint32_t>(pA >> 32);
        hiA = min(hiA, hiA - MOD_C);
        uint32_t hiB = static_cast<uint32_t>(pB >> 32);
        hiB = min(hiB, hiB - MOD_C);
        const uint64_t pS = ((static_cast<uint64_t>(hiA) << 32) | static_cast<uint32_t>(pA)) +
                            ((static_cast<uint64_t>(hiB) << 32) | static_cast<uint32_t>(pB));
        fr_t res;
        res.val = monty_reduce_4fma(pS);
        return res;
    };

#pragma unroll 1
    for (uint32_t p0_base = 0; p0_base < M0; p0_base += 8u) {
        const uint32_t p0 = p0_base + warp;
        uint32_t x_in[16];
#pragma unroll
        for (uint32_t p1 = 0; p1 < 16u; p1++) {
            x_in[p1] = __ldg(reinterpret_cast<const uint32_t*>(
                in_poly + static_cast<size_t>(p1 * M0 + p0) * Q));
        }

#pragma unroll
        for (uint32_t s_sub = 0; s_sub < 4u; s_sub++) {
            if (s_sub > 0u) {
#pragma unroll
                for (uint32_t p1 = 1; p1 < 16u; p1++) {
                    x_in[p1] = shoup_mul_u32(x_in[p1], s_w64_shoup[p1]);
                }
            }
            const uint32_t g_beg = s_sub_off[s_sub];
            const uint32_t g_end = s_sub_off[s_sub + 1u];
            if (g_beg == g_end) {
                continue;
            }
            if (p0_base > 0u || s_sub > 0u) {
                __syncthreads();
            }

            // 16-pt natural-order forward DFT via 4x4 Cooley-Tukey with Shoup 3-IMAD immediates.
            uint32_t u0[4], u1[4], u2[4], u3[4];
            {
                const uint32_t t0 = kb_add_c(x_in[0], x_in[8]);
                const uint32_t t1 = kb_add_c(x_in[4], x_in[12]);
                const uint32_t d0 = kb_sub_c(x_in[0], x_in[8]);
                const uint32_t d1 =
                    shoup_mul_imm(x_in[4] - x_in[12] + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                u0[0] = kb_add_c(t0, t1);
                u0[1] = kb_add_c(d0, d1);
                u0[2] = kb_sub_c(t0, t1);
                u0[3] = kb_sub_c(d0, d1);
            }
            {
                const uint32_t t0 = kb_add_c(x_in[1], x_in[9]);
                const uint32_t t1 = kb_add_c(x_in[5], x_in[13]);
                const uint32_t d0 = kb_sub_c(x_in[1], x_in[9]);
                const uint32_t d1 =
                    shoup_mul_imm(x_in[5] - x_in[13] + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                u1[0] = kb_add_c(t0, t1);
                u1[1] = shoup_mul_imm(d0 + d1, W4096_256_CANON, W4096_256_WP);
                u1[2] = shoup_mul_imm(t0 - t1 + MOD_C, W4096_512_CANON, W4096_512_WP);
                u1[3] = shoup_mul_imm(d0 - d1 + MOD_C, W4096_768_CANON, W4096_768_WP);
            }
            {
                const uint32_t t0 = kb_add_c(x_in[2], x_in[10]);
                const uint32_t t1 = kb_add_c(x_in[6], x_in[14]);
                const uint32_t d0 = kb_sub_c(x_in[2], x_in[10]);
                const uint32_t d1 =
                    shoup_mul_imm(x_in[6] - x_in[14] + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                u2[0] = kb_add_c(t0, t1);
                u2[1] = shoup_mul_imm(d0 + d1, W4096_512_CANON, W4096_512_WP);
                u2[2] = shoup_mul_imm(t0 - t1 + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                u2[3] = shoup_mul_imm(d0 - d1 + MOD_C, W4096_1536_CANON, W4096_1536_WP);
            }
            {
                const uint32_t t0 = kb_add_c(x_in[3], x_in[11]);
                const uint32_t t1 = kb_add_c(x_in[7], x_in[15]);
                const uint32_t d0 = kb_sub_c(x_in[3], x_in[11]);
                const uint32_t d1 =
                    shoup_mul_imm(x_in[7] - x_in[15] + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                u3[0] = kb_add_c(t0, t1);
                u3[1] = shoup_mul_imm(d0 + d1, W4096_768_CANON, W4096_768_WP);
                u3[2] = shoup_mul_imm(t0 - t1 + MOD_C, W4096_1536_CANON, W4096_1536_WP);
                u3[3] = shoup_mul_imm(d0 - d1 + MOD_C, W4096_2304_CANON, W4096_2304_WP);
            }

#pragma unroll
            for (uint32_t m0 = 0; m0 < 4u; m0++) {
                const uint32_t t0 = kb_add_c(u0[m0], u2[m0]);
                const uint32_t t1 = kb_add_c(u1[m0], u3[m0]);
                const uint32_t d0 = kb_sub_c(u0[m0], u2[m0]);
                const uint32_t d1 =
                    shoup_mul_imm(u1[m0] - u3[m0] + MOD_C, W4096_1024_CANON, W4096_1024_WP);
                s_T[warp][0u + m0][lane].val = kb_add_c(t0, t1);
                s_T[warp][4u + m0][lane].val = kb_add_c(d0, d1);
                s_T[warp][8u + m0][lane].val = kb_sub_c(t0, t1);
                s_T[warp][12u + m0][lane].val = kb_sub_c(d0, d1);
            }
            __syncthreads();

            const uint32_t n_sub = g_end - g_beg;
#pragma unroll
            for (uint32_t j = 0; j < 4u; j++) {
                const uint32_t rel = j * 8u + warp;
                if (rel < n_sub) {
                    const uint32_t k_u = static_cast<uint32_t>(s_grp_k[g_beg + rel]);
                    acc[s_sub][j] = acc[s_sub][j] + stage2_dot8(k_u, p0_base);
                }
            }
            // Rare overflow (> 32 slots in one s_sub): accumulate directly in L2-cached out_poly.
            for (uint32_t rel = 32u + warp; rel < n_sub; rel += 8u) {
                const uint32_t idx = g_beg + rel;
                const uint32_t k_u = static_cast<uint32_t>(s_grp_k[idx]);
                const uint32_t slot = static_cast<uint32_t>(s_grp_slot[idx]);
                const fr_t contrib = stage2_dot8(k_u, p0_base);
                const size_t off = static_cast<size_t>(slot) * Q;
                out_poly[off] = (p0_base == 0u) ? contrib : (out_poly[off] + contrib);
            }
        }
    }

    // Reuse s_T to cache KB31_FWD_TWIDDLES.t0/t1/t2 (768 fr_t = 3 KiB) in SMEM for epilogue.
    __syncthreads();
    fr_t* s_e24 = &s_T[0][0][0];
    s_e24[tid] = fr_from_mont(__ldg(&KB31_FWD_TWIDDLES.t0[tid]));
    s_e24[256u + tid] = fr_from_mont(__ldg(&KB31_FWD_TWIDDLES.t1[tid]));
    s_e24[512u + tid] = fr_from_mont(__ldg(&KB31_FWD_TWIDDLES.t2[tid]));
    __syncthreads();

    auto smem_e24 = [&](uint32_t e) -> fr_t {
        fr_t r = s_e24[e & 0xFFu];
        r = r * s_e24[256u + ((e >> 8) & 0xFFu)];
        r = r * s_e24[512u + ((e >> 16) & 0xFFu)];
        return r;
    };

    const uint32_t ext_to_24 = 24u - lg_ext;
#pragma unroll
    for (uint32_t s_sub = 0; s_sub < 4u; s_sub++) {
        const uint32_t g_beg = s_sub_off[s_sub];
        const uint32_t g_end = s_sub_off[s_sub + 1u];
        const uint32_t n_sub = g_end - g_beg;
#pragma unroll
        for (uint32_t j = 0; j < 4u; j++) {
            const uint32_t rel = j * 8u + warp;
            if (rel < n_sub) {
                const uint32_t idx = g_beg + rel;
                const uint32_t k_u = static_cast<uint32_t>(s_grp_k[idx]);
                const uint32_t slot = static_cast<uint32_t>(s_grp_slot[idx]);
                const uint32_t e =
                    static_cast<uint32_t>((static_cast<uint64_t>(q) * k_u) << ext_to_24) & 0xFFFFFFu;
                out_poly[static_cast<size_t>(slot) * Q] = acc[s_sub][j] * smem_e24(e);
            }
        }
        for (uint32_t rel = 32u + warp; rel < n_sub; rel += 8u) {
            const uint32_t idx = g_beg + rel;
            const uint32_t k_u = static_cast<uint32_t>(s_grp_k[idx]);
            const uint32_t slot = static_cast<uint32_t>(s_grp_slot[idx]);
            const uint32_t e =
                static_cast<uint32_t>((static_cast<uint64_t>(q) * k_u) << ext_to_24) & 0xFFFFFFu;
            const size_t off = static_cast<size_t>(slot) * Q;
            out_poly[off] = out_poly[off] * smem_e24(e);
        }
    }
}

template __global__ void zeroPaddedCosetNttPass1Pruned64<512u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, const int32_t* __restrict__, uint32_t);
template __global__ void zeroPaddedCosetNttPass1Pruned64<1024u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, const int32_t* __restrict__, uint32_t);

template <uint32_t P_NZ>
static inline cudaError_t launch_pass1_pruned_64(
    fr_t* d_out,
    const fr_t* d_in,
    uint32_t lg_ext,
    uint32_t R1,
    uint32_t R2,
    uint32_t poly_count,
    const int32_t* d_u_to_slot,
    uint32_t num_slots,
    const cudaStream_t stream) {
    static std::atomic<bool> carveout_set{false};
    if (!carveout_set.load(std::memory_order_relaxed)) {
        cudaFuncSetAttribute(
            zeroPaddedCosetNttPass1Pruned64<P_NZ>,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        carveout_set.store(true, std::memory_order_relaxed);
    }
    const uint32_t Q = 1u << R2;
    dim3 grid(Q / 32u, poly_count, 1u);
    zeroPaddedCosetNttPass1Pruned64<P_NZ><<<grid, dim3(256u, 1u, 1u), 0, stream>>>(
        d_out, d_in, lg_ext, R1, R2, d_u_to_slot, num_slots);
    return cudaGetLastError();
}

template <uint32_t P_NZ, int MODE>
static inline cudaError_t launch_pass1_1024(
    fr_t* d_out,
    const fr_t* d_in,
    uint32_t lg_ext,
    uint32_t lg_blowup,
    uint32_t R1,
    uint32_t R2,
    uint32_t poly_count,
    bool perform_shift,
    fr_t shift_arg,
    const int32_t* d_u_to_slot,
    uint32_t num_slots,
    uint32_t poly_start,
    const cudaStream_t stream) {
    constexpr size_t smem = static_cast<size_t>(P_NZ) * 8u * sizeof(fr_t);
    if constexpr (smem >= 32u * 1024u) {
        static std::atomic<bool> attr_set{false};
        if (!attr_set.load(std::memory_order_acquire)) {
            cudaError_t err = cudaFuncSetAttribute(
                zeroPaddedCosetNttPass1_512<P_NZ, MODE>,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                100);
            if (err != cudaSuccess) {
                return err;
            }
            attr_set.store(true, std::memory_order_release);
        }
    }
    const uint32_t Q = 1u << R2;
    dim3 grid(Q / 8u, poly_count, 1u);
    zeroPaddedCosetNttPass1_512<P_NZ, MODE><<<grid, dim3(512u, 1u, 1u), smem, stream>>>(
        d_out,
        d_in,
        lg_ext,
        lg_blowup,
        R1,
        R2,
        perform_shift,
        shift_arg,
        d_u_to_slot,
        num_slots,
        poly_start);
    return cudaGetLastError();
}

} // namespace kb31_fast_ntt
#endif

#ifndef __CUDA_ARCH__

#ifdef NVIDIA_NTT
static constexpr bool LDE_INPUT_BIT_REVERSED = false;
static constexpr auto LDE_FORWARD_NTT_ORDER = NTT::InputOutputOrder::NN;
static constexpr auto LDE_INVERSE_NTT_ORDER = NTT::InputOutputOrder::NN;
#else
static constexpr bool LDE_INPUT_BIT_REVERSED = true;
static constexpr auto LDE_FORWARD_NTT_ORDER = NTT::InputOutputOrder::RN;
static constexpr auto LDE_INVERSE_NTT_ORDER = NTT::InputOutputOrder::NR;
#endif

static cudaError_t run_ntt_batch(
    fr_t* data,
    uint32_t lg_domain_size,
    uint32_t poly_count,
    uint32_t stride,
    NTT::InputOutputOrder order,
    NTT::Direction direction,
    bool reverse_result,
    const cudaStream_t stream) {
    try {
#ifdef NVIDIA_NTT
        const bool reverse_input =
            order == NTT::InputOutputOrder::RN || order == NTT::InputOutputOrder::RR;
        const bool reverse_output =
            (order == NTT::InputOutputOrder::NN || order == NTT::InputOutputOrder::RN) !=
            reverse_result;
        if (reverse_input) {
            for (uint32_t polynomial = 0; polynomial < poly_count; ++polynomial) {
                NTT::bit_rev(
                    data + polynomial * stride,
                    data + polynomial * stride,
                    lg_domain_size,
                    stream);
            }
        }
        cudaError_t error = nvidia_ntt_batch(
            data,
            lg_domain_size,
            poly_count,
            stride,
            direction == NTT::Direction::inverse,
            stream);
        if (error != cudaSuccess) {
            return error;
        }
        if (reverse_output) {
            for (uint32_t polynomial = 0; polynomial < poly_count; ++polynomial) {
                NTT::bit_rev(
                    data + polynomial * stride,
                    data + polynomial * stride,
                    lg_domain_size,
                    stream);
            }
        }
#else
        for (uint32_t polynomial = 0; polynomial < poly_count; ++polynomial) {
            NTT::Base_dev_ptr(
                stream,
                data + polynomial * stride,
                lg_domain_size,
                order,
                direction,
                NTT::Type::standard);
        }
        if (reverse_result) {
            for (uint32_t polynomial = 0; polynomial < poly_count; ++polynomial) {
                NTT::bit_rev(
                    data + polynomial * stride,
                    data + polynomial * stride,
                    lg_domain_size,
                    stream);
            }
        }
#endif
    } catch (const cuda_error& error) {
        return static_cast<cudaError_t>(-error.code());
    }
    return cudaSuccess;
}

extern "C" rustCudaError_t sppark_init(const cudaStream_t stream) {
#ifdef NVIDIA_NTT
    return CUDA_SUCCESS_CSL;
#else
    (void)stream;
    try {
        (void)NTTParameters::all();
    } catch (const cuda_error& error) {
        CUDA_OK(static_cast<cudaError_t>(-error.code()));
    }
    return CUDA_SUCCESS_CSL;
#endif
}

extern "C" rustCudaError_t dft_init_twiddles(
    uint32_t max_log_size,
    const cudaStream_t stream) {
#ifdef NVIDIA_NTT
    CUDA_OK(nvidia_ntt_init(max_log_size, stream));
#else
    (void)max_log_size;
    (void)stream;
#endif
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t batch_coset_dft(
    fr_t* d_out,
    fr_t* d_in,
    uint32_t lg_domain_size,
    uint32_t lg_blowup,
    fr_t shift,
    uint32_t poly_count,
    bool bit_rev_output,
    const cudaStream_t stream) {
    if (lg_domain_size == 0) {
        return CUDA_SUCCESS_CSL;
    }

    uint32_t domain_size = 1U << lg_domain_size;
    uint32_t ext_domain_size = domain_size << lg_blowup;

    try {
        const auto gen_powers = NTTParameters::all()[NTT::gpu_id()].partial_group_gen_powers;
        const bool perform_shift = shift != group_gen_inverse;
#if defined(FEATURE_KOALA_BEAR) && !defined(NVIDIA_NTT)
        {
            const uint32_t lg_ext = lg_domain_size + lg_blowup;
            if (bit_rev_output && lg_ext >= 14u && lg_ext <= 24u && poly_count > 0u) {
                const uint32_t R2 = (lg_ext >= 22u) ? 12u
                                  : (lg_ext >= 19u) ? 11u
                                  : (lg_ext >= 17u) ? 10u
                                                    : 9u;
                const uint32_t R1 = lg_ext - R2;
                if (R1 >= lg_blowup && (R1 - lg_blowup) <= 10u) {
                    const uint32_t P_nz = 1u << (R1 - lg_blowup);
                    const uint32_t Q = 1u << R2;
                    const uint32_t P = 1u << R1;
                    const size_t smem1 = static_cast<size_t>(P_nz) * 9u * sizeof(fr_t);
                    const size_t smem2 = static_cast<size_t>(Q) * sizeof(fr_t);
                    dim3 grid1(Q / 8u, poly_count, 1u);
                    dim3 block1(256u, 1u, 1u);
                    const uint32_t count = (P_nz + 31u) >> 5;
                    switch (count) {
                    case 1u:
                        kb31_fast_ntt::zeroPaddedCosetNttPass1<1u><<<grid1, block1, smem1, stream>>>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, perform_shift, shift);
                        break;
                    case 2u:
                        kb31_fast_ntt::zeroPaddedCosetNttPass1<2u><<<grid1, block1, smem1, stream>>>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, perform_shift, shift);
                        break;
                    case 4u:
                        kb31_fast_ntt::zeroPaddedCosetNttPass1<4u><<<grid1, block1, smem1, stream>>>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, perform_shift, shift);
                        break;
                    case 8u:
                        kb31_fast_ntt::zeroPaddedCosetNttPass1<8u><<<grid1, block1, smem1, stream>>>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, perform_shift, shift);
                        break;
                    case 16u:
                        CUDA_OK((kb31_fast_ntt::launch_pass1_1024<512u, 0>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, poly_count, perform_shift, shift, nullptr, 0u, 0u, stream)));
                        break;
                    default:
                        CUDA_OK((kb31_fast_ntt::launch_pass1_1024<1024u, 0>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, poly_count, perform_shift, shift, nullptr, 0u, 0u, stream)));
                        break;
                    }
                    CUDA_OK(cudaGetLastError());

                    const uint32_t block2_x =
                        (Q >= 2048u) ? 512u : ((Q >= 1024u) ? 256u : 128u);
                    dim3 grid2(P, poly_count, 1u);
                    dim3 block2(block2_x, 1u, 1u);
                    kb31_fast_ntt::zeroPaddedCosetNttPass2<<<grid2, block2, smem2, stream>>>(
                        d_out, P, R2);
                    CUDA_OK(cudaGetLastError());
                    return CUDA_SUCCESS_CSL;
                }
            }
        }
#endif
#ifdef NVIDIA_NTT
        const uint32_t lg_ext_domain_size = lg_domain_size + lg_blowup;
        if (lg_ext_domain_size >= 14) {
            CUDA_OK(nvidia_ntt_batch_coset(
                d_out,
                d_in,
                lg_ext_domain_size,
                lg_blowup,
                poly_count,
                &gen_powers[0][0],
                shift,
                perform_shift,
                stream));
            if (!bit_rev_output) {
                for (uint32_t polynomial = 0; polynomial < poly_count; ++polynomial) {
                    NTT::bit_rev(
                        d_out + polynomial * ext_domain_size,
                        d_out + polynomial * ext_domain_size,
                        lg_ext_domain_size,
                        stream);
                }
            }
            return CUDA_SUCCESS_CSL;
        }
#endif
#ifdef NVIDIA_NTT
        constexpr bool direct_bit_reversed_output = false;
#else
        const bool direct_bit_reversed_output = bit_rev_output;
#endif
        const bool bit_reversed_input =
            LDE_INPUT_BIT_REVERSED && !direct_bit_reversed_output;
        for (size_t c = 0; c < poly_count; c++) {
            fr_t* domain_data = &d_in[c * domain_size];
            if (bit_reversed_input) {
                domain_data = &d_out[(c + 1) * ext_domain_size - domain_size];
                NTT::bit_rev(
                    domain_data,
                    &d_in[c * domain_size],
                    lg_domain_size,
                    stream);
            }

            NTT::LDE_launch(
                stream,
                &d_out[c * ext_domain_size],
                domain_data,
                gen_powers,
                lg_domain_size,
                lg_blowup,
                bit_reversed_input,
                perform_shift,
                shift);

        }
        CUDA_OK(run_ntt_batch(
            d_out,
            lg_domain_size + lg_blowup,
            poly_count,
            ext_domain_size,
            direct_bit_reversed_output ? NTT::InputOutputOrder::NR : LDE_FORWARD_NTT_ORDER,
            NTT::Direction::forward,
            bit_rev_output && !direct_bit_reversed_output,
            stream));
    } catch (const cuda_error& error) {
        CUDA_OK(static_cast<cudaError_t>(-error.code()));
    }

    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t batch_coset_dft_in_place(
    fr_t* d_inout,
    uint32_t lg_domain_size,
    uint32_t lg_blowup,
    fr_t shift,
    uint32_t poly_count,
    bool bit_rev_output,
    const cudaStream_t stream) {
    if (lg_domain_size == 0) {
        return CUDA_SUCCESS_CSL;
    }

    uint32_t domain_size = 1U << lg_domain_size;
    uint32_t ext_domain_size = domain_size << lg_blowup;

    try {
        const auto gen_powers = NTTParameters::all()[NTT::gpu_id()].partial_group_gen_powers;
        const bool perform_shift = shift != group_gen_inverse;
        for (size_t c = 0; c < poly_count; c++) {
            fr_t* domain_data = &d_inout[(c + 1) * ext_domain_size - domain_size];
            if constexpr (LDE_INPUT_BIT_REVERSED) {
                NTT::bit_rev(domain_data, domain_data, lg_domain_size, stream);
            }

            NTT::LDE_launch(
                stream,
                &d_inout[c * ext_domain_size],
                domain_data,
                gen_powers,
                lg_domain_size,
                lg_blowup,
                LDE_INPUT_BIT_REVERSED,
                perform_shift,
                shift);

        }
        CUDA_OK(run_ntt_batch(
            d_inout,
            lg_domain_size + lg_blowup,
            poly_count,
            ext_domain_size,
            LDE_FORWARD_NTT_ORDER,
            NTT::Direction::forward,
            bit_rev_output,
            stream));
    } catch (const cuda_error& error) {
        CUDA_OK(static_cast<cudaError_t>(-error.code()));
    }

    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t batch_lde_shift_in_place(
    fr_t* d_inout,
    uint32_t lg_domain_size,
    uint32_t lg_blowup,
    fr_t shift,
    uint32_t poly_count,
    bool bit_rev_output,
    const cudaStream_t stream) {
    if (lg_domain_size == 0) {
        return CUDA_SUCCESS_CSL;
    }

    uint32_t domain_size = 1U << lg_domain_size;
    uint32_t ext_domain_size = domain_size << lg_blowup;

    try {
        const auto gen_powers = NTTParameters::all()[NTT::gpu_id()].partial_group_gen_powers;
        const bool perform_shift = shift != group_gen_inverse;
        CUDA_OK(run_ntt_batch(
            &d_inout[ext_domain_size - domain_size],
            lg_domain_size,
            poly_count,
            ext_domain_size,
            LDE_INVERSE_NTT_ORDER,
            NTT::Direction::inverse,
            false,
            stream));
        for (size_t c = 0; c < poly_count; c++) {
            NTT::LDE_launch(
                stream,
                &d_inout[c * ext_domain_size],
                &d_inout[(c + 1) * ext_domain_size - domain_size],
                gen_powers,
                lg_domain_size,
                lg_blowup,
                LDE_INPUT_BIT_REVERSED,
                perform_shift,
                shift);

        }
        CUDA_OK(run_ntt_batch(
            d_inout,
            lg_domain_size + lg_blowup,
            poly_count,
            ext_domain_size,
            LDE_FORWARD_NTT_ORDER,
            NTT::Direction::forward,
            bit_rev_output,
            stream));
    } catch (const cuda_error& error) {
        CUDA_OK(static_cast<cudaError_t>(-error.code()));
    }

    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t
batch_NTT(fr_t* d_inout, uint32_t lg_domain_size, uint32_t poly_count, const cudaStream_t stream) {
    if (lg_domain_size == 0)
        return CUDA_SUCCESS_CSL;

    uint32_t domain_size = 1U << lg_domain_size;

    CUDA_OK(run_ntt_batch(
        d_inout,
        lg_domain_size,
        poly_count,
        domain_size,
        NTT::InputOutputOrder::NN,
        NTT::Direction::forward,
        false,
        stream));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t reverse_bits_batch(
    fr_t* d_out,
    fr_t* d_in,
    uint32_t lg_domain_size,
    uint32_t poly_count,
    const cudaStream_t stream) {
    if (lg_domain_size == 0)
        return CUDA_SUCCESS_CSL;

    uint32_t domain_size = 1U << lg_domain_size;

    try {
        for (size_t c = 0; c < poly_count; c++) {
            NTT::bit_rev(&d_out[c * domain_size], &d_in[c * domain_size], lg_domain_size, stream);
        }
    } catch (const cuda_error& error) {
        CUDA_OK(static_cast<cudaError_t>(-error.code()));
    }
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t
batch_iNTT(fr_t* d_inout, uint32_t lg_domain_size, uint32_t poly_count, const cudaStream_t stream) {
    if (lg_domain_size == 0)
        return CUDA_SUCCESS_CSL;

    uint32_t domain_size = 1U << lg_domain_size;

    CUDA_OK(run_ntt_batch(
        d_inout,
        lg_domain_size,
        poly_count,
        domain_size,
        NTT::InputOutputOrder::NN,
        NTT::Direction::inverse,
        false,
        stream));
    return CUDA_SUCCESS_CSL;
}

extern "C" rustCudaError_t batch_dft_query_subtrees(
    fr_t* d_subtrees,
    fr_t* d_sel_scratch,
    const fr_t* d_in,
    const int32_t* d_u_to_slot,
    const uint32_t* d_query_slots,
    const uint32_t* d_query_offs,
    uint32_t lg_domain_size,
    uint32_t lg_blowup,
    uint32_t R1,
    uint32_t R2,
    uint32_t poly_count,
    uint32_t num_slots,
    uint32_t num_queries,
    uint32_t bottom_levels,
    const cudaStream_t stream) {
    if (poly_count == 0u || num_queries == 0u || num_slots == 0u) {
        return CUDA_SUCCESS_CSL;
    }
#if defined(FEATURE_KOALA_BEAR) && !defined(NVIDIA_NTT)
    const uint32_t lg_ext = lg_domain_size + lg_blowup;
    const uint32_t P_nz = 1u << (R1 - lg_blowup);
    const uint32_t Q = 1u << R2;
    const size_t smem1 = static_cast<size_t>(P_nz) * 9u * sizeof(fr_t);
    const size_t smem2 = static_cast<size_t>(Q) * sizeof(fr_t);
    dim3 grid1(Q / 8u, poly_count, 1u);
    dim3 block1(256u, 1u, 1u);
    const uint32_t count = (P_nz + 31u) >> 5;
    fr_t dummy_shift;
    dummy_shift.val = 0u;
    switch (count) {
    case 1u:
        kb31_fast_ntt::zeroPaddedCosetNttPass1<1u, 1><<<grid1, block1, smem1, stream>>>(
            d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, d_u_to_slot, num_slots);
        break;
    case 2u:
        kb31_fast_ntt::zeroPaddedCosetNttPass1<2u, 1><<<grid1, block1, smem1, stream>>>(
            d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, d_u_to_slot, num_slots);
        break;
    case 4u:
        kb31_fast_ntt::zeroPaddedCosetNttPass1<4u, 1><<<grid1, block1, smem1, stream>>>(
            d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, d_u_to_slot, num_slots);
        break;
    case 8u:
        kb31_fast_ntt::zeroPaddedCosetNttPass1<8u, 1><<<grid1, block1, smem1, stream>>>(
            d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, d_u_to_slot, num_slots);
        break;
    case 16u:
        if (lg_blowup == 2u && num_slots <= 128u && (Q & 31u) == 0u) {
            CUDA_OK((kb31_fast_ntt::launch_pass1_pruned_64<512u>(
                d_sel_scratch, d_in, lg_ext, R1, R2, poly_count, d_u_to_slot, num_slots, stream)));
        } else if (lg_blowup <= 4u) {
            CUDA_OK((kb31_fast_ntt::launch_pass1_1024<512u, 1>(
                d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, poly_count, false, dummy_shift, d_u_to_slot, num_slots, 0u, stream)));
        } else {
            kb31_fast_ntt::zeroPaddedCosetNttPass1<16u, 1><<<grid1, block1, smem1, stream>>>(
                d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, d_u_to_slot, num_slots);
        }
        break;
    default:
        if (lg_blowup == 2u && num_slots <= 128u && (Q & 31u) == 0u) {
            CUDA_OK((kb31_fast_ntt::launch_pass1_pruned_64<1024u>(
                d_sel_scratch, d_in, lg_ext, R1, R2, poly_count, d_u_to_slot, num_slots, stream)));
        } else if (lg_blowup <= 4u) {
            CUDA_OK((kb31_fast_ntt::launch_pass1_1024<1024u, 1>(
                d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, poly_count, false, dummy_shift, d_u_to_slot, num_slots, 0u, stream)));
        } else {
            kb31_fast_ntt::zeroPaddedCosetNttPass1<32u, 1><<<grid1, block1, smem1, stream>>>(
                d_sel_scratch, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, d_u_to_slot, num_slots);
        }
        break;
    }
    CUDA_OK(cudaGetLastError());

    const uint32_t block2_x = (Q >= 2048u) ? 512u : ((Q >= 1024u) ? 256u : 128u);
    dim3 grid2(num_slots, poly_count, 1u);
    dim3 block2(block2_x, 1u, 1u);
    kb31_fast_ntt::zeroPaddedCosetNttPass2<<<grid2, block2, smem2, stream>>>(
        d_sel_scratch, num_slots, R2);
    CUDA_OK(cudaGetLastError());

    const uint32_t subtree_leaves = 1u << bottom_levels;
    if (subtree_leaves == 32u) {
        dim3 grid3(num_queries, (poly_count + 7u) / 8u, 1u);
        dim3 block3(256u, 1u, 1u);
        kb31_fast_ntt::gatherDftQuerySubtreesKernel<<<grid3, block3, 0, stream>>>(
            d_sel_scratch,
            d_subtrees,
            d_query_slots,
            d_query_offs,
            num_queries,
            poly_count,
            num_slots,
            Q,
            subtree_leaves);
    } else {
        dim3 grid3(num_queries, poly_count, 1u);
        dim3 block3(subtree_leaves < 256u ? subtree_leaves : 256u, 1u, 1u);
        kb31_fast_ntt::gatherDftQuerySubtreesKernel<<<grid3, block3, 0, stream>>>(
            d_sel_scratch,
            d_subtrees,
            d_query_slots,
            d_query_offs,
            num_queries,
            poly_count,
            num_slots,
            Q,
            subtree_leaves);
    }
    CUDA_OK(cudaGetLastError());
    return CUDA_SUCCESS_CSL;
#else
    (void)d_subtrees;
    (void)d_sel_scratch;
    (void)d_in;
    (void)d_u_to_slot;
    (void)d_query_slots;
    (void)d_query_offs;
    (void)lg_domain_size;
    (void)lg_blowup;
    (void)R1;
    (void)R2;
    (void)poly_count;
    (void)num_slots;
    (void)num_queries;
    (void)bottom_levels;
    (void)stream;
    CUDA_OK(cudaErrorNotSupported);
    return CUDA_SUCCESS_CSL;
#endif
}

extern "C" rustCudaError_t batch_dft_and_merkle_bottom5(
    fr_t* d_digests,
    fr_t* d_chunk,
    fr_t* d_sponge,
    const fr_t* d_in,
    uint32_t lg_domain_size,
    uint32_t lg_blowup,
    uint32_t R1,
    uint32_t R2,
    uint32_t poly_count,
    uint32_t chunk_cap,
    const cudaStream_t stream) {
    if (poly_count == 0u || chunk_cap == 0u) {
        return CUDA_SUCCESS_CSL;
    }
#if defined(FEATURE_KOALA_BEAR) && !defined(NVIDIA_NTT)
    if (R2 != 10u && R2 != 11u) {
        CUDA_OK(cudaErrorNotSupported);
    }
    const uint32_t lg_ext = lg_domain_size + lg_blowup;
    const uint32_t P_nz = 1u << (R1 - lg_blowup);
    const uint32_t Q = 1u << R2;
    const size_t smem1 = static_cast<size_t>(P_nz) * 9u * sizeof(fr_t);
    const uint32_t count = (P_nz + 31u) >> 5;
    const uint32_t num_blocks2 = 1u << (lg_ext - 9u);
    fr_t dummy_shift;
    dummy_shift.val = 0u;

    auto* digests = reinterpret_cast<kb31_t (*)[poseidon2_kb31_16::constants::DIGEST_WIDTH]>(d_digests);
    uint4* d_sponge4 = reinterpret_cast<uint4*>(d_sponge);
    const bool multi_chunk = (poly_count > chunk_cap);
    const uint32_t mid_stride_u4 =
        (d_sponge4 != nullptr) ? (multi_chunk ? 2048u : 256u) : 0u;

    for (uint32_t poly_start = 0u; poly_start < poly_count; poly_start += chunk_cap) {
        const uint32_t rem = poly_count - poly_start;
        const uint32_t chunk_polys = (rem < chunk_cap) ? rem : chunk_cap;
        const bool is_first = (poly_start == 0u);
        const bool is_last = (poly_start + chunk_polys >= poly_count);

        dim3 grid1(Q / 8u, chunk_polys, 1u);
        dim3 block1(256u, 1u, 1u);
        switch (count) {
        case 1u:
            kb31_fast_ntt::zeroPaddedCosetNttPass1<1u, 2><<<grid1, block1, smem1, stream>>>(
                d_chunk, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, nullptr, 0u, poly_start);
            break;
        case 2u:
            kb31_fast_ntt::zeroPaddedCosetNttPass1<2u, 2><<<grid1, block1, smem1, stream>>>(
                d_chunk, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, nullptr, 0u, poly_start);
            break;
        case 4u:
            kb31_fast_ntt::zeroPaddedCosetNttPass1<4u, 2><<<grid1, block1, smem1, stream>>>(
                d_chunk, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, nullptr, 0u, poly_start);
            break;
        case 8u:
            kb31_fast_ntt::zeroPaddedCosetNttPass1<8u, 2><<<grid1, block1, smem1, stream>>>(
                d_chunk, d_in, lg_ext, lg_blowup, R1, R2, false, dummy_shift, nullptr, 0u, poly_start);
            break;
        case 16u:
            CUDA_OK((kb31_fast_ntt::launch_pass1_1024<512u, 2>(
                d_chunk, d_in, lg_ext, lg_blowup, R1, R2, chunk_polys, false, dummy_shift, nullptr, 0u, poly_start, stream)));
            break;
        default:
            CUDA_OK((kb31_fast_ntt::launch_pass1_1024<1024u, 2>(
                d_chunk, d_in, lg_ext, lg_blowup, R1, R2, chunk_polys, false, dummy_shift, nullptr, 0u, poly_start, stream)));
            break;
        }
        CUDA_OK(cudaGetLastError());

        struct Pass2LowPrioPool {
            std::mutex mu;
            std::atomic<bool> init{false};
            uint32_t num_low_streams = 0u;
            uint32_t ring_idx = 0u;
            cudaStream_t low_streams[16] = {};
            cudaEvent_t ev_in[128] = {};
            cudaEvent_t ev_out[128] = {};
        };
        static Pass2LowPrioPool g_p2;
        if (!g_p2.init.load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lk(g_p2.mu);
            if (!g_p2.init.load(std::memory_order_relaxed)) {
                int least_prio = 0;
                int greatest_prio = 0;
                cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
                int n = (least_prio != greatest_prio) ? 16 : 0;
                if (const char* env_lp = std::getenv("SP1_GPU_PASS2_LOW_PRIO")) {
                    n = std::atoi(env_lp);
                }
                if (n > 16) {
                    n = 16;
                }
                if (n > 0) {
                    g_p2.num_low_streams = static_cast<uint32_t>(n);
                    for (uint32_t i = 0u; i < g_p2.num_low_streams; ++i) {
                        cudaStreamCreateWithPriority(
                            &g_p2.low_streams[i], cudaStreamNonBlocking, least_prio);
                    }
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        cudaEventCreateWithFlags(&g_p2.ev_in[i], cudaEventDisableTiming);
                        cudaEventCreateWithFlags(&g_p2.ev_out[i], cudaEventDisableTiming);
                    }
                }
                g_p2.init.store(true, std::memory_order_release);
            }
        }

        dim3 grid2(num_blocks2, 1u, 1u);
        dim3 block2(512u, 1u, 1u);
        if (g_p2.num_low_streams > 0u) {
            std::lock_guard<std::mutex> lk(g_p2.mu);
            const uint32_t slot = g_p2.ring_idx++ & 127u;
            const uint32_t s_hash = static_cast<uint32_t>(
                (reinterpret_cast<uintptr_t>(stream) >> 4) ^
                (reinterpret_cast<uintptr_t>(stream) >> 12));
            cudaStream_t low_s = g_p2.low_streams[s_hash % g_p2.num_low_streams];
            cudaEvent_t ev_in = g_p2.ev_in[slot];
            cudaEvent_t ev_out = g_p2.ev_out[slot];
            CUDA_OK(cudaEventRecord(ev_in, stream));
            CUDA_OK(cudaStreamWaitEvent(low_s, ev_in, 0u));
            if (R2 == 10u) {
                kb31_fast_ntt::fusedNttPass2LeafHashBottom5<10u><<<grid2, block2, 0, low_s>>>(
                    d_chunk, d_sponge4, digests, chunk_polys, lg_ext, is_first, is_last, mid_stride_u4);
            } else {
                kb31_fast_ntt::fusedNttPass2LeafHashBottom5<11u><<<grid2, block2, 0, low_s>>>(
                    d_chunk, d_sponge4, digests, chunk_polys, lg_ext, is_first, is_last, mid_stride_u4);
            }
            CUDA_OK(cudaGetLastError());
            if (is_last && mid_stride_u4 != 0u) {
                const uint32_t num_stored = 1u << (lg_ext - 5u);
                dim3 grid3((num_stored + 127u) / 128u, 1u, 1u);
                dim3 block3(128u, 1u, 1u);
                kb31_fast_ntt::compress3LvlBottom5Kernel<<<grid3, block3, 0, low_s>>>(
                    d_sponge4, digests, lg_ext, mid_stride_u4);
                CUDA_OK(cudaGetLastError());
            }
            CUDA_OK(cudaEventRecord(ev_out, low_s));
            CUDA_OK(cudaStreamWaitEvent(stream, ev_out, 0u));
        } else {
            if (R2 == 10u) {
                kb31_fast_ntt::fusedNttPass2LeafHashBottom5<10u><<<grid2, block2, 0, stream>>>(
                    d_chunk, d_sponge4, digests, chunk_polys, lg_ext, is_first, is_last, mid_stride_u4);
            } else {
                kb31_fast_ntt::fusedNttPass2LeafHashBottom5<11u><<<grid2, block2, 0, stream>>>(
                    d_chunk, d_sponge4, digests, chunk_polys, lg_ext, is_first, is_last, mid_stride_u4);
            }
            CUDA_OK(cudaGetLastError());
            if (is_last && mid_stride_u4 != 0u) {
                const uint32_t num_stored = 1u << (lg_ext - 5u);
                dim3 grid3((num_stored + 127u) / 128u, 1u, 1u);
                dim3 block3(128u, 1u, 1u);
                kb31_fast_ntt::compress3LvlBottom5Kernel<<<grid3, block3, 0, stream>>>(
                    d_sponge4, digests, lg_ext, mid_stride_u4);
                CUDA_OK(cudaGetLastError());
            }
        }
    }
    return CUDA_SUCCESS_CSL;
#else
    (void)d_digests;
    (void)d_chunk;
    (void)d_sponge;
    (void)d_in;
    (void)lg_domain_size;
    (void)lg_blowup;
    (void)R1;
    (void)R2;
    (void)poly_count;
    (void)chunk_cap;
    (void)stream;
    CUDA_OK(cudaErrorNotSupported);
    return CUDA_SUCCESS_CSL;
#endif
}

#endif
