#pragma once

#include "fields/kb31_t.cuh"

namespace poseidon2_kb31_16 {

namespace constants {

constexpr const int DIGEST_WIDTH = 8;
constexpr const int RATE = 8;
constexpr const int WIDTH = 16;
constexpr const int ROUNDS_P = 20;
constexpr const int ROUNDS_F = 8;
constexpr const int D = 3;

__constant__ constexpr const kb31_t INTERNAL_ROUND_CONSTANTS[ROUNDS_P] = {
    kb31_t(1423960925), kb31_t(2101391318), kb31_t(1915532054), kb31_t(275400051),
    kb31_t(1168624859), kb31_t(1141248885), kb31_t(356546469),  kb31_t(1165250474),
    kb31_t(1320543726), kb31_t(932505663),  kb31_t(1204226364), kb31_t(1452576828),
    kb31_t(1774936729), kb31_t(926808140),  kb31_t(1184948056), kb31_t(1186493834),
    kb31_t(843181003),  kb31_t(185193011),  kb31_t(452207447),  kb31_t(510054082)};

__constant__ constexpr const kb31_t EXTERNAL_ROUND_CONSTANTS[ROUNDS_F * WIDTH] = {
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
#if 1
__constant__ constexpr const kb31_t MAT_INTERNAL_DIAG_M1[WIDTH] = {
    kb31_t(16646145),
    kb31_t(1057030144),
    kb31_t(2114060288),
    kb31_t(2097414143),
    kb31_t(2064121853),
    kb31_t(1997537273),
    kb31_t(1864368113),
    kb31_t(1598029793),
    kb31_t(1065353153),
    kb31_t(2130706306),
    kb31_t(2130706179),
    kb31_t(2130705925),
    kb31_t(2130705417),
    kb31_t(2130704401),
    kb31_t(2130702369),
    kb31_t(2130690177)};
#else
__constant__ constexpr const kb31_t MAT_INTERNAL_DIAG_M1[WIDTH] = {
    kb31_t(2130706431),
    kb31_t(1),
    kb31_t(2),
    kb31_t(4),
    kb31_t(8),
    kb31_t(16),
    kb31_t(32),
    kb31_t(64),
    kb31_t(128),
    kb31_t(256),
    kb31_t(512),
    kb31_t(1024),
    kb31_t(2048),
    kb31_t(4096),
    kb31_t(8192),
    kb31_t(32768)};
#endif
__constant__ constexpr const kb31_t MONTY_INVERSE = kb31_t(1057030144);

__constant__ constexpr const uint32_t INTERNAL_DIAG_SHIFTS[WIDTH - 1] = {
    1u << 0,  1u << 1,  1u << 2,  1u << 3,  1u << 4,  1u << 5,  1u << 6,  1u << 7,
    1u << 8,  1u << 9,  1u << 10, 1u << 11, 1u << 12, 1u << 13, 1u << 15};

constexpr uint32_t mul_mod(uint32_t a, uint32_t b) {
    return static_cast<uint32_t>(static_cast<uint64_t>(a) * b % kb31_t::MOD);
}

// 2^e mod MOD
constexpr uint32_t pow2_mod(int e) {
    uint32_t base = e >= 0 ? 2u : (kb31_t::MOD + 1u) / 2u;
    uint32_t r = 1u;
    for (uint32_t k = e >= 0 ? e : -e; k != 0u; k >>= 1, base = mul_mod(base, base)) {
        if (k & 1u) {
            r = mul_mod(r, base);
        }
    }
    return r;
}

// Constants of a permutation that runs its internal rounds in pairs. Each pair takes one Montgomery
// reduction per lane instead of two, which leaves the state scaled by another 2^32.
struct ScaledRoundConstants {
    uint32_t first_rc[ROUNDS_P / 2 + 1];
    uint32_t first_scale[ROUNDS_P / 2 + 1];
    uint32_t second_rc[ROUNDS_P / 2];
    uint32_t second_scale[ROUNDS_P / 2];
    kb31_t external_rc[ROUNDS_F / 2 * WIDTH];
};

// The scale 2^(32 * ROUNDS_P / 2) after the internal rounds, cubed by each external round.
constexpr int INTERNAL_SCALE_LOG = 32 * ROUNDS_P / 2;
constexpr uint32_t OUTPUT_UNSCALE = pow2_mod(32 - 81 * INTERNAL_SCALE_LOG);

constexpr ScaledRoundConstants scaled_round_constants() {
    ScaledRoundConstants c{};
    for (int i = 0; i < ROUNDS_P / 2; i++) {
        const int scale_log = 32 * i;
        c.first_rc[i] = mul_mod(INTERNAL_ROUND_CONSTANTS[2 * i].val, pow2_mod(scale_log));
        c.first_scale[i] = pow2_mod(32 - 2 * scale_log);
        c.second_rc[i] = mul_mod(INTERNAL_ROUND_CONSTANTS[2 * i + 1].val, pow2_mod(scale_log + 32));
        c.second_scale[i] = pow2_mod(-32 - 2 * scale_log);
    }
    int scale_log = INTERNAL_SCALE_LOG;
    for (int r = 0; r < ROUNDS_F / 2; r++, scale_log *= 3) {
        for (int k = 0; k < WIDTH; k++) {
            const uint32_t rc = EXTERNAL_ROUND_CONSTANTS[(ROUNDS_F / 2 + r) * WIDTH + k].val;
            c.external_rc[r * WIDTH + k] = kb31_t(mul_mod(rc, pow2_mod(scale_log)));
        }
    }
    return c;
}

__constant__ constexpr const ScaledRoundConstants SCALED = scaled_round_constants();

} // namespace constants

class KoalaBear {
  public:
    using F_t = kb31_t;
    using pF_t = const F_t;

    static constexpr const int DIGEST_WIDTH = constants::DIGEST_WIDTH;
    static constexpr const int RATE = constants::RATE;
    static constexpr const int WIDTH = constants::WIDTH;
    static constexpr const int ROUNDS_F = constants::ROUNDS_F;
    static constexpr const int ROUNDS_P = constants::ROUNDS_P;
    static constexpr const int D = constants::D;

    static constexpr pF_t* INTERNAL_ROUND_CONSTANTS = constants::INTERNAL_ROUND_CONSTANTS;
    static constexpr pF_t* EXTERNAL_ROUND_CONSTANTS = constants::EXTERNAL_ROUND_CONSTANTS;
    static constexpr pF_t* MAT_INTERNAL_DIAG_M1 = constants::MAT_INTERNAL_DIAG_M1;
    static constexpr pF_t MONTY_INVERSE = constants::MONTY_INVERSE;

    // Reduces x < 16 * MOD to [0, 2^31 + 15 * (2^24 - 1)) < 1.127 * MOD without final_sub.
    // Safe to feed directly into sbox3_u32 (proved exact for all inputs <= 1.12 * MOD).
    // Note: lo + q * (2^32 - MOD) == (lo & 0x7fffffff) + q * 0x00ffffff (mod 2^32) because
    // bit 31 of lo equals bit 0 of q, so (lo_31 + b*2^31) + (2*hi + b)*2^31 === lo_31 (mod 2^32).
    __device__ __forceinline__ static uint32_t reduce_lazy_lt_16mod(uint64_t x) {
        const uint32_t lo = static_cast<uint32_t>(x);
        const uint32_t hi = static_cast<uint32_t>(x >> 32);
        const uint32_t q = __funnelshift_r(lo, hi, 31);
        return lo + q * (0u - kb31_t::MOD);
    }

    __device__ __forceinline__ static uint32_t reduce_lt_36mod(uint64_t x) {
        const uint32_t r = reduce_lazy_lt_16mod(x);
        return min(r, r - kb31_t::MOD);
    }

    __device__ __forceinline__ static uint64_t add_u32_to_u64(uint32_t a, uint32_t b) {
        uint32_t lo, hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, 0, 0;\n\t"
            : "=r"(lo), "=r"(hi)
            : "r"(a), "r"(b));
        return (static_cast<uint64_t>(hi) << 32) | lo;
    }

    __device__ __forceinline__ static uint64_t add_u32_to_64(uint64_t acc, uint32_t v) {
        uint32_t lo = static_cast<uint32_t>(acc);
        uint32_t hi = static_cast<uint32_t>(acc >> 32);
        asm("add.cc.u32 %0, %0, %2;\n\t"
            "addc.u32   %1, %1, 0;\n\t"
            : "+r"(lo), "+r"(hi)
            : "r"(v));
        return (static_cast<uint64_t>(hi) << 32) | lo;
    }

    template <uint32_t K>
    __device__ __forceinline__ static uint64_t mad_wide_imm(uint32_t a, uint64_t c) {
        uint64_t d;
        asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(d) : "r"(a), "n"(K), "l"(c));
        return d;
    }

    __device__ __forceinline__ static uint64_t mad_wide_u32(uint32_t a, uint32_t b, uint64_t c) {
        uint64_t d;
        asm("mad.wide.u32 %0, %1, %2, %3;" : "=l"(d) : "r"(a), "r"(b), "l"(c));
        return d;
    }

    // Fast 32-bit KoalaBear modular add for inputs < MOD.
    __device__ __forceinline__ static uint32_t kb_add32(uint32_t a, uint32_t b) {
        const uint32_t s = a + b;
        const uint32_t d = s - kb31_t::MOD;
        return min(s, d);
    }

    // Montgomery reduction without final_sub: returns th = (x + red*MOD) >> 32.
    // For x <= 32784 * (MOD + 17000), th <= MOD + 16264 < MOD + 17000 < 2^31.
    __device__ __forceinline__ static uint32_t monty_reduce_unreduced(uint64_t x) {
        uint32_t tl = static_cast<uint32_t>(x);
        uint32_t th = static_cast<uint32_t>(x >> 32);
        const uint32_t red = tl * 0x7effffffu; // -MOD^{-1} mod 2^32 (= MOD - 2)
        asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
            "madc.hi.u32 %1, %2, %3, %1;\n\t"
            : "+r"(tl), "+r"(th)
            : "r"(red), "r"(kb31_t::MOD));
        return th;
    }

    __device__ __forceinline__ static uint32_t monty_reduce_32(uint64_t x) {
        const uint32_t r = monty_reduce_unreduced(x);
        return min(r, r - kb31_t::MOD);
    }

    __device__ __forceinline__ static uint32_t mul_monty_32(uint32_t a, uint32_t b) {
        uint64_t x;
        asm("mul.wide.u32 %0, %1, %2;" : "=l"(x) : "r"(a), "r"(b));
        return monty_reduce_32(x);
    }

    // Fast x^3 for KoalaBear: exact canonical result in [0, MOD) for any x <= 1.12 * MOD
    // (x <= 2,382,364,657 => x2 <= 3,452,174,316 => cu_red <= 4,045,584,373 < 2 * MOD).
    __device__ __forceinline__ static F_t sbox3_u32(uint32_t xv) {
        uint64_t sq;
        asm("mul.wide.u32 %0, %1, %2;" : "=l"(sq) : "r"(xv), "r"(xv));
        const uint32_t x2 = monty_reduce_unreduced(sq);
        uint64_t cu;
        asm("mul.wide.u32 %0, %1, %2;" : "=l"(cu) : "r"(x2), "r"(xv));
        return F_t(monty_reduce_32(cu));
    }

    __device__ __forceinline__ static F_t sbox3(F_t x) {
        return sbox3_u32(x.val);
    }

    // Sum 4 canonical elements (< MOD) and reduce to [0, MOD) in 1 VIMNMX instead of 3:
    // p0, p1 <= 2*MOD - 2 < 2^32; (hi:lo) <= 4*MOD - 4 => q <= 3 => r < 2*MOD.
    __device__ __forceinline__ static uint32_t sum4_mod(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
        const uint32_t p0 = a + b;
        const uint32_t p1 = c + d;
        uint32_t lo, hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, 0, 0;\n\t"
            : "=r"(lo), "=r"(hi)
            : "r"(p0), "r"(p1));
        const uint32_t q = __funnelshift_r(lo, hi, 31);
        const uint32_t r = lo + q * (0u - kb31_t::MOD);
        return min(r, r - kb31_t::MOD);
    }

    // True-ALU left shift via shf.l.clamp so ptxas keeps shifts off the FMA-Heavy pipe.
    template <int K>
    __device__ __forceinline__ static uint32_t alu_shl(uint32_t x) {
        uint32_t y;
        asm("shf.l.clamp.b32 %0, 0, %1, %2;" : "=r"(y) : "r"(x), "n"(K));
        return y;
    }

    // 32-bit in-place 4x4 MDS block M4: zero 64-bit arithmetic, inputs & outputs < MOD.
    __device__ __forceinline__ static void
    m4_32(uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3) {
        const uint32_t t01 = kb_add32(x0, x1);
        const uint32_t t23 = kb_add32(x2, x3);
        const uint32_t t0123 = kb_add32(t01, t23);
        const uint32_t t01123 = kb_add32(t0123, x1);
        const uint32_t t01233 = kb_add32(t0123, x3);
        const uint32_t x0_s = alu_shl<1>(x0);
        const uint32_t x2_s = alu_shl<1>(x2);
        const uint32_t x0_2 = min(x0_s, x0_s - kb31_t::MOD);
        const uint32_t x2_2 = min(x2_s, x2_s - kb31_t::MOD);
        x3 = kb_add32(t01233, x0_2);
        x1 = kb_add32(t01123, x2_2);
        x0 = kb_add32(t01123, t01);
        x2 = kb_add32(t01233, t23);
    }

    // Opaque shift-by-7 prevents ptxas folding b - (b << 7) into IMAD while preserving IADD3 fusion.
    __device__ __forceinline__ static uint32_t opaque_shl7(uint32_t x) {
        uint32_t y;
        asm("shf.l.clamp.b32 %0, 0, %1, 7;" : "=r"(y) : "r"(x));
        return y;
    }

    // Compile-time immediate (v << K) + sum64 on the ALU pipe (shf + shr + add.cc/addc)
    // so ptxas does not fold it into FMA-Heavy IMAD.WIDE. Reuses rlo/rhi for the shift
    // temporaries to keep peak register pressure minimal (zero spills at 40 regs/thread).
    template <int K>
    __device__ __forceinline__ static uint64_t
    shl_add64(uint32_t v, uint32_t sum_lo, uint32_t sum_hi) {
        uint32_t rlo, rhi;
        asm("shf.l.clamp.b32 %0, 0, %2, %4;\n\t"
            "shr.u32 %1, %2, %5;\n\t"
            "add.cc.u32 %0, %0, %3;\n\t"
            "addc.u32   %1, %1, %6;\n\t"
            : "=&r"(rlo), "=&r"(rhi)
            : "r"(v), "r"(sum_lo), "n"(K), "n"(32 - K), "r"(sum_hi));
        return (static_cast<uint64_t>(rhi) << 32) | rlo;
    }

    __device__ __forceinline__ static uint64_t shl1_add64(uint64_t acc, uint32_t v) {
        return shl_add64<1>(v, static_cast<uint32_t>(acc), static_cast<uint32_t>(acc >> 32));
    }

    // Exact ALU-only (sum_red + (v << K) * 2^-32) mod P for K in {8..15}:
    // Write v << K = a * 2^32 + b * 2^8 with a = v >> (32-K) < 16384, b = (v << (K-8)) & 0xffffff.
    // Since P = 127 * 2^24 + 1, 2^-24 === -127 = 1 - 2^7 (mod P), so
    //   sum_red + a + b - (b << 7) in [-(P - 128), P + 16382],
    // and min(s, s + P) lands in [0, P + 16256] using zero FMA-Heavy instructions.
    template <int K>
    __device__ __forceinline__ static uint32_t
    lane_hi_k_iadd3(uint32_t v, uint32_t sum_red) {
        uint32_t b;
        if constexpr (K == 8) {
            b = v & 0x00ffffffu;
        } else {
            b = alu_shl<K - 8>(v) & 0x00ffffffu;
        }
        const uint32_t a = v >> (32 - K);
        const uint32_t s = (sum_red + a) + b * 0xffffff81u;
        return min(s, s + kb31_t::MOD);
    }

    // Internal linear layer keeping lanes 1..15 in [0, MOD + 16264] without final_sub across
    // all 20 internal rounds. Splits work across FMA-Heavy (lanes 1..8) and ALU (lanes 9..15
    // via 2^-24 === 1 - 2^7 mod P), eliminating 560 FMA-Heavy ops per permutation.
    __device__ __forceinline__ static void internalRoundLazy(F_t state[WIDTH], F_t rc) {
        // Each state[i] <= MOD + 16264 < 2^31, so pairwise sums fit in uint32_t without carry.
        const uint32_t p0 = state[1].val + state[2].val;
        const uint32_t p1 = state[3].val + state[4].val;
        const uint32_t p2 = state[5].val + state[6].val;
        const uint32_t p3 = state[7].val + state[8].val;
        const uint32_t p4 = state[9].val + state[10].val;
        const uint32_t p5 = state[11].val + state[12].val;
        const uint32_t p6 = state[13].val + state[14].val;
        const uint32_t p7 = state[15].val;

        const uint32_t v0 = sbox3(F_t(kb_add32(state[0].val, rc.val))).val;

        uint32_t lo_a = p0, hi_a = 0u;
        uint32_t lo_b = p4, hi_b = 0u;
        asm("add.cc.u32 %0, %0, %4;\n\t"
            "addc.u32   %1, %1, 0;\n\t"
            "add.cc.u32 %2, %2, %5;\n\t"
            "addc.u32   %3, %3, 0;\n\t"
            "add.cc.u32 %0, %0, %6;\n\t"
            "addc.u32   %1, %1, 0;\n\t"
            "add.cc.u32 %2, %2, %7;\n\t"
            "addc.u32   %3, %3, 0;\n\t"
            "add.cc.u32 %0, %0, %8;\n\t"
            "addc.u32   %1, %1, 0;\n\t"
            "add.cc.u32 %2, %2, %9;\n\t"
            "addc.u32   %3, %3, 0;\n\t"
            : "+r"(lo_a), "+r"(hi_a), "+r"(lo_b), "+r"(hi_b)
            : "r"(p1), "r"(p5), "r"(p2), "r"(p6), "r"(p3), "r"(p7));

        uint32_t lo, hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, %5;\n\t"
            : "=r"(lo), "=r"(hi)
            : "r"(lo_a), "r"(lo_b), "r"(hi_a), "r"(hi_b));

        uint32_t sum_lo, sum_hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, 0;\n\t"
            : "=r"(sum_lo), "=r"(sum_hi)
            : "r"(lo), "r"(v0), "r"(hi));

        const uint32_t neg_v0 = kb31_t::MOD - v0;
        uint32_t s0_lo, s0_hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, 0;\n\t"
            : "=r"(s0_lo), "=r"(s0_hi)
            : "r"(lo), "r"(neg_v0), "r"(hi));
        state[0].val = monty_reduce_32((static_cast<uint64_t>(s0_hi) << 32) | s0_lo);
        const uint32_t sum_red = monty_reduce_32((static_cast<uint64_t>(sum_hi) << 32) | sum_lo);

        // Lane 1 has shift multiplier 1: avoid IMAD.WIDE.
        uint32_t s1_lo, s1_hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, 0;\n\t"
            : "=r"(s1_lo), "=r"(s1_hi)
            : "r"(sum_lo), "r"(state[1].val), "r"(sum_hi));
        state[1].val = monty_reduce_unreduced((static_cast<uint64_t>(s1_hi) << 32) | s1_lo);

        state[2].val = monty_reduce_unreduced(shl_add64<1>(state[2].val, sum_lo, sum_hi));
        state[3].val = monty_reduce_unreduced(shl_add64<2>(state[3].val, sum_lo, sum_hi));
        state[4].val = monty_reduce_unreduced(shl_add64<3>(state[4].val, sum_lo, sum_hi));
        state[5].val = monty_reduce_unreduced(shl_add64<4>(state[5].val, sum_lo, sum_hi));
        state[6].val = monty_reduce_unreduced(shl_add64<5>(state[6].val, sum_lo, sum_hi));
        state[7].val = monty_reduce_unreduced(shl_add64<6>(state[7].val, sum_lo, sum_hi));
        state[8].val = monty_reduce_unreduced(shl_add64<7>(state[8].val, sum_lo, sum_hi));
        state[9].val = lane_hi_k_iadd3<8>(state[9].val, sum_red);
        state[10].val = lane_hi_k_iadd3<9>(state[10].val, sum_red);
        state[11].val = lane_hi_k_iadd3<10>(state[11].val, sum_red);
        state[12].val = lane_hi_k_iadd3<11>(state[12].val, sum_red);
        state[13].val = lane_hi_k_iadd3<12>(state[13].val, sum_red);
        state[14].val = lane_hi_k_iadd3<13>(state[14].val, sum_red);
        state[15].val = lane_hi_k_iadd3<15>(state[15].val, sum_red);
    }

    __device__ static void internalLinearLayerLazy(F_t state[WIDTH]) {
        uint32_t lo = state[1].val;
        uint32_t hi = 0u;
#pragma unroll
        for (int i = 2; i < WIDTH; i++) {
            asm("add.cc.u32 %0, %0, %2;\n\t"
                "addc.u32   %1, %1, 0;\n\t"
                : "+r"(lo), "+r"(hi)
                : "r"(state[i].val));
        }

        const uint32_t v0 = state[0].val;
        uint32_t sum_lo, sum_hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, 0;\n\t"
            : "=r"(sum_lo), "=r"(sum_hi)
            : "r"(lo), "r"(v0), "r"(hi));

        const uint32_t neg_v0 = kb31_t::MOD - v0;
        uint32_t s0_lo, s0_hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, 0;\n\t"
            : "=r"(s0_lo), "=r"(s0_hi)
            : "r"(lo), "r"(neg_v0), "r"(hi));
        state[0].val = monty_reduce_32((static_cast<uint64_t>(s0_hi) << 32) | s0_lo);
        const uint32_t sum_red = monty_reduce_32((static_cast<uint64_t>(sum_hi) << 32) | sum_lo);

        uint32_t s1_lo, s1_hi;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, 0;\n\t"
            : "=r"(s1_lo), "=r"(s1_hi)
            : "r"(sum_lo), "r"(state[1].val), "r"(sum_hi));
        state[1].val = monty_reduce_unreduced((static_cast<uint64_t>(s1_hi) << 32) | s1_lo);

        state[2].val = monty_reduce_unreduced(shl_add64<1>(state[2].val, sum_lo, sum_hi));
        state[3].val = monty_reduce_unreduced(shl_add64<2>(state[3].val, sum_lo, sum_hi));
        state[4].val = monty_reduce_unreduced(shl_add64<3>(state[4].val, sum_lo, sum_hi));
        state[5].val = monty_reduce_unreduced(shl_add64<4>(state[5].val, sum_lo, sum_hi));
        state[6].val = monty_reduce_unreduced(shl_add64<5>(state[6].val, sum_lo, sum_hi));
        state[7].val = monty_reduce_unreduced(shl_add64<6>(state[7].val, sum_lo, sum_hi));
        state[8].val = monty_reduce_unreduced(shl_add64<7>(state[8].val, sum_lo, sum_hi));
        state[9].val = lane_hi_k_iadd3<8>(state[9].val, sum_red);
        state[10].val = lane_hi_k_iadd3<9>(state[10].val, sum_red);
        state[11].val = lane_hi_k_iadd3<10>(state[11].val, sum_red);
        state[12].val = lane_hi_k_iadd3<11>(state[12].val, sum_red);
        state[13].val = lane_hi_k_iadd3<12>(state[13].val, sum_red);
        state[14].val = lane_hi_k_iadd3<13>(state[14].val, sum_red);
        state[15].val = lane_hi_k_iadd3<15>(state[15].val, sum_red);
    }

    __device__ __forceinline__ static void finalizeLazyState(F_t state[WIDTH]) {
#pragma unroll
        for (int i = 1; i < WIDTH; i++) {
            const uint32_t v = state[i].val;
            state[i].val = min(v, v - kb31_t::MOD);
        }
    }

    __device__ static void internalLinearLayer(F_t state[WIDTH], pF_t*, F_t) {
        internalLinearLayerLazy(state);
        finalizeLazyState(state);
    }

    __device__ __forceinline__ static uint32_t reduce_lazy_lt_16mod_hl(uint32_t lo, uint32_t hi) {
        const uint32_t q = __funnelshift_r(lo, hi, 31);
        return lo + q * (0u - kb31_t::MOD);
    }

    __device__ __forceinline__ static uint32_t reduce_lt_36mod_hl(uint32_t lo, uint32_t hi) {
        const uint32_t r = reduce_lazy_lt_16mod_hl(lo, hi);
        return min(r, r - kb31_t::MOD);
    }

    // Canonical value of an output lane, without the scale of SCALED if `UNSCALE`.
    template <bool UNSCALE>
    __device__ __forceinline__ static uint32_t reduce_output_hl(uint32_t lo, uint32_t hi) {
        if constexpr (UNSCALE) {
            return mul_monty_32(reduce_lazy_lt_16mod_hl(lo, hi), constants::OUTPUT_UNSCALE);
        } else {
            return reduce_lt_36mod_hl(lo, hi);
        }
    }

    template <bool UNSCALE>
    __device__ __forceinline__ static void
    externalLinearLayerBlock(F_t state[WIDTH], int i, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
        const uint32_t x0 = state[i + 0].val + s0; // < 2*MOD < 2^32
        const uint32_t x1 = state[i + 1].val + s1;
        const uint32_t x2 = state[i + 2].val + s2;
        const uint32_t x3 = state[i + 3].val + s3;
        uint32_t t01_lo, t01_hi, t23_lo, t23_hi, s_lo, s_hi;
        asm("add.cc.u32 %0, %6, %7;\n\t"
            "addc.u32   %1, 0, 0;\n\t"
            "add.cc.u32 %2, %8, %9;\n\t"
            "addc.u32   %3, 0, 0;\n\t"
            "add.cc.u32 %4, %0, %2;\n\t"
            "addc.u32   %5, %1, %3;\n\t"
            : "=&r"(t01_lo), "=&r"(t01_hi), "=&r"(t23_lo), "=&r"(t23_hi), "=r"(s_lo), "=r"(s_hi)
            : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
        {
            uint32_t lo1, hi1, y0_lo, y0_hi, y1_lo, y1_hi;
            asm("add.cc.u32 %0, %6, %8;\n\t"
                "addc.u32   %1, %7, 0;\n\t"
                "add.cc.u32 %2, %0, %9;\n\t"
                "addc.u32   %3, %1, %10;\n\t"
                "add.cc.u32 %4, %0, %11;\n\t"
                "addc.u32   %5, %1, 0;\n\t"
                "add.cc.u32 %4, %4, %11;\n\t"
                "addc.u32   %5, %5, 0;\n\t"
                : "=&r"(lo1), "=&r"(hi1), "=&r"(y0_lo), "=&r"(y0_hi), "=&r"(y1_lo), "=&r"(y1_hi)
                : "r"(s_lo), "r"(s_hi), "r"(x1), "r"(t01_lo), "r"(t01_hi), "r"(x2));
            state[i + 0].val = reduce_output_hl<UNSCALE>(y0_lo, y0_hi);
            state[i + 1].val = reduce_output_hl<UNSCALE>(y1_lo, y1_hi);
        }
        {
            uint32_t lo3, hi3, y2_lo, y2_hi, y3_lo, y3_hi;
            asm("add.cc.u32 %0, %6, %8;\n\t"
                "addc.u32   %1, %7, 0;\n\t"
                "add.cc.u32 %2, %0, %9;\n\t"
                "addc.u32   %3, %1, %10;\n\t"
                "add.cc.u32 %4, %0, %11;\n\t"
                "addc.u32   %5, %1, 0;\n\t"
                "add.cc.u32 %4, %4, %11;\n\t"
                "addc.u32   %5, %5, 0;\n\t"
                : "=&r"(lo3), "=&r"(hi3), "=&r"(y2_lo), "=&r"(y2_hi), "=&r"(y3_lo), "=&r"(y3_hi)
                : "r"(s_lo), "r"(s_hi), "r"(x3), "r"(t23_lo), "r"(t23_hi), "r"(x0));
            state[i + 2].val = reduce_output_hl<UNSCALE>(y2_lo, y2_hi);
            state[i + 3].val = reduce_output_hl<UNSCALE>(y3_lo, y3_hi);
        }
    }

    // Exploits linearity of the 4x4 MDS block M4:
    //   M4(x_c) + sum_j M4(x_j) == M4(x_c + sum_j x_j)
    // Optional masks skip unused halves of the final permutation output (rate state[0..7] when
    // overwritten by the next sponge absorb, or capacity state[8..15] on Merkle digests).
    template <bool UNSCALE = false>
    __device__ __forceinline__ static void
    externalLinearLayerMasked(F_t state[WIDTH], bool need_lo, bool need_hi) {
        const uint32_t s0 = sum4_mod(state[0].val, state[4].val, state[8].val, state[12].val);
        const uint32_t s1 = sum4_mod(state[1].val, state[5].val, state[9].val, state[13].val);
        const uint32_t s2 = sum4_mod(state[2].val, state[6].val, state[10].val, state[14].val);
        const uint32_t s3 = sum4_mod(state[3].val, state[7].val, state[11].val, state[15].val);
        if (need_lo) {
            externalLinearLayerBlock<UNSCALE>(state, 0, s0, s1, s2, s3);
            externalLinearLayerBlock<UNSCALE>(state, 4, s0, s1, s2, s3);
        }
        if (need_hi) {
            externalLinearLayerBlock<UNSCALE>(state, 8, s0, s1, s2, s3);
            externalLinearLayerBlock<UNSCALE>(state, 12, s0, s1, s2, s3);
        }
    }

    // x^3 * scale * 2^-32 in [0, MOD) for any x <= 1.13 * MOD.
    __device__ __forceinline__ static uint32_t sbox3_scaled(uint32_t x, uint32_t scale) {
        uint64_t sq;
        asm("mul.wide.u32 %0, %1, %2;" : "=l"(sq) : "r"(x), "r"(x));
        const uint32_t x2 = monty_reduce_unreduced(sq);
        uint64_t cu;
        asm("mul.wide.u32 %0, %1, %2;" : "=l"(cu) : "r"(x2), "r"(x));
        return mul_monty_32(monty_reduce_unreduced(cu), scale);
    }

    template <int K>
    __device__ __forceinline__ static uint32_t shift_add_reduce(uint64_t t, uint64_t sum) {
        return monty_reduce_unreduced((t << K) + sum);
    }

    // All internal rounds, two at a time. With lanes z_i, S-box outputs v1 and v2, s1 = sum z_i + v1:
    //   t_i = 2^k_i * z_i + s1,  z_i' = (2^k_i * t_i + sum t_i + v2) / 2^32
    // is the state after two rounds, times 2^32. Only lanes 14 and 15 need a final subtraction for
    // the pairwise sums below to fit in 32 bits.
    __device__ __forceinline__ static void internalRoundPairs(F_t state[WIDTH]) {
        constexpr uint32_t P = kb31_t::MOD;
        uint32_t z[WIDTH];
#pragma unroll
        for (int i = 0; i < WIDTH; i++) {
            z[i] = state[i].val;
        }
        uint32_t v1 = sbox3_u32(kb_add32(z[0], constants::SCALED.first_rc[0])).val;
#pragma unroll 1
        for (int r = 0; r < ROUNDS_P / 2; r++) {
            uint32_t lo_a = z[1] + z[2], hi_a = 0u;
            uint32_t lo_b = z[9] + z[10], hi_b = 0u;
            asm("add.cc.u32 %0, %0, %4;\n\t"
                "addc.u32   %1, %1, 0;\n\t"
                "add.cc.u32 %2, %2, %5;\n\t"
                "addc.u32   %3, %3, 0;\n\t"
                "add.cc.u32 %0, %0, %6;\n\t"
                "addc.u32   %1, %1, 0;\n\t"
                "add.cc.u32 %2, %2, %7;\n\t"
                "addc.u32   %3, %3, 0;\n\t"
                "add.cc.u32 %0, %0, %8;\n\t"
                "addc.u32   %1, %1, 0;\n\t"
                "add.cc.u32 %2, %2, %9;\n\t"
                "addc.u32   %3, %3, 0;\n\t"
                : "+r"(lo_a), "+r"(hi_a), "+r"(lo_b), "+r"(hi_b)
                : "r"(z[3] + z[4]), "r"(z[11] + z[12]), "r"(z[5] + z[6]), "r"(z[13] + z[15]),
                  "r"(z[7] + z[8]), "r"(z[14]));

            uint32_t lo, hi, s1_lo, s1_hi, x_lo, x_hi;
            asm("add.cc.u32 %0, %6, %7;\n\t"
                "addc.u32   %1, %8, %9;\n\t"
                "add.cc.u32 %2, %0, %10;\n\t"
                "addc.u32   %3, %1, 0;\n\t"
                "add.cc.u32 %4, %0, %11;\n\t"
                "addc.u32   %5, %1, 0;\n\t"
                : "=&r"(lo), "=&r"(hi), "=&r"(s1_lo), "=&r"(s1_hi), "=r"(x_lo), "=r"(x_hi)
                : "r"(lo_a), "r"(lo_b), "r"(hi_a), "r"(hi_b), "r"(v1),
                  "r"(P - v1 + constants::SCALED.second_rc[r]));
            const uint32_t s1 = reduce_lazy_lt_16mod_hl(s1_lo, s1_hi);
            const uint32_t v2 = sbox3_scaled(
                reduce_lazy_lt_16mod_hl(x_lo, x_hi), constants::SCALED.second_scale[r]);

            const uint64_t t1 = add_u32_to_u64(z[1], s1);
            const uint64_t t2 = shl_add64<1>(z[2], s1, 0u);
            const uint64_t t3 = shl_add64<2>(z[3], s1, 0u);
            const uint64_t t4 = shl_add64<3>(z[4], s1, 0u);
            const uint64_t t5 = shl_add64<4>(z[5], s1, 0u);
            const uint64_t t6 = shl_add64<5>(z[6], s1, 0u);
            const uint64_t t7 = shl_add64<6>(z[7], s1, 0u);
            const uint64_t t8 = shl_add64<7>(z[8], s1, 0u);
            const uint64_t t9 = shl_add64<8>(z[9], s1, 0u);
            const uint64_t t10 = shl_add64<9>(z[10], s1, 0u);
            const uint64_t t11 = shl_add64<10>(z[11], s1, 0u);
            const uint64_t t12 = shl_add64<11>(z[12], s1, 0u);
            const uint64_t t13 = shl_add64<12>(z[13], s1, 0u);
            const uint64_t t14 = shl_add64<13>(z[14], s1, 0u);
            const uint64_t t15 = shl_add64<15>(z[15], s1, 0u);
            const uint64_t t = ((t1 + t2) + (t3 + t4)) + ((t5 + t6) + (t7 + t8)) +
                               (((t9 + t10) + (t11 + t12)) + ((t13 + t14) + t15));
            const uint64_t sum = t + v2;

            z[0] = monty_reduce_unreduced(t + (P - v2));
            z[1] = shift_add_reduce<0>(t1, sum);
            z[2] = shift_add_reduce<1>(t2, sum);
            z[3] = shift_add_reduce<2>(t3, sum);
            z[4] = shift_add_reduce<3>(t4, sum);
            z[5] = shift_add_reduce<4>(t5, sum);
            z[6] = shift_add_reduce<5>(t6, sum);
            z[7] = shift_add_reduce<6>(t7, sum);
            z[8] = shift_add_reduce<7>(t8, sum);
            z[9] = shift_add_reduce<8>(t9, sum);
            z[10] = shift_add_reduce<9>(t10, sum);
            z[11] = shift_add_reduce<10>(t11, sum);
            z[12] = shift_add_reduce<11>(t12, sum);
            z[13] = shift_add_reduce<12>(t13, sum);
            z[14] = shift_add_reduce<13>(t14, sum);
            z[15] = shift_add_reduce<15>(t15, sum);
            z[14] = min(z[14], z[14] - P);
            z[15] = min(z[15], z[15] - P);

            if (r + 1 == ROUNDS_P / 2) {
                break;
            }
            const uint32_t x = z[0] + constants::SCALED.first_rc[r + 1];
            v1 = sbox3_scaled(min(x, x - P), constants::SCALED.first_scale[r + 1]);
        }
#pragma unroll
        for (int i = 0; i < WIDTH; i++) {
            state[i].val = z[i];
        }
    }

    __device__ __forceinline__ static void externalLinearLayer(F_t state[WIDTH]) {
        externalLinearLayerMasked(state, true, true);
    }

    __device__ __forceinline__ static void externalLinearLayerAddRc(F_t state[WIDTH], pF_t rc[WIDTH]) {
        const uint32_t s0 = sum4_mod(state[0].val, state[4].val, state[8].val, state[12].val);
        const uint32_t s1 = sum4_mod(state[1].val, state[5].val, state[9].val, state[13].val);
        const uint32_t s2 = sum4_mod(state[2].val, state[6].val, state[10].val, state[14].val);
        const uint32_t s3 = sum4_mod(state[3].val, state[7].val, state[11].val, state[15].val);
#pragma unroll
        for (int i = 0; i < WIDTH; i += 4) {
            const uint32_t x0 = state[i + 0].val + s0;
            const uint32_t x1 = state[i + 1].val + s1;
            const uint32_t x2 = state[i + 2].val + s2;
            const uint32_t x3 = state[i + 3].val + s3;
            uint32_t t01_lo, t01_hi, t23_lo, t23_hi, s_lo, s_hi;
            asm("add.cc.u32 %0, %6, %7;\n\t"
                "addc.u32   %1, 0, 0;\n\t"
                "add.cc.u32 %2, %8, %9;\n\t"
                "addc.u32   %3, 0, 0;\n\t"
                "add.cc.u32 %4, %0, %2;\n\t"
                "addc.u32   %5, %1, %3;\n\t"
                : "=&r"(t01_lo), "=&r"(t01_hi), "=&r"(t23_lo), "=&r"(t23_hi), "=r"(s_lo), "=r"(s_hi)
                : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
            {
                uint32_t lo1, hi1, y0_lo, y0_hi, y1_lo, y1_hi;
                asm("add.cc.u32 %0, %6, %8;\n\t"
                    "addc.u32   %1, %7, 0;\n\t"
                    "add.cc.u32 %2, %0, %9;\n\t"
                    "addc.u32   %3, %1, %10;\n\t"
                    "add.cc.u32 %2, %2, %12;\n\t"
                    "addc.u32   %3, %3, 0;\n\t"
                    "add.cc.u32 %4, %0, %11;\n\t"
                    "addc.u32   %5, %1, 0;\n\t"
                    "add.cc.u32 %4, %4, %11;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    "add.cc.u32 %4, %4, %13;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    : "=&r"(lo1), "=&r"(hi1), "=&r"(y0_lo), "=&r"(y0_hi), "=&r"(y1_lo), "=&r"(y1_hi)
                    : "r"(s_lo), "r"(s_hi), "r"(x1), "r"(t01_lo), "r"(t01_hi), "r"(x2),
                      "r"(rc[i + 0].val), "r"(rc[i + 1].val));
                state[i + 0].val = reduce_lt_36mod_hl(y0_lo, y0_hi);
                state[i + 1].val = reduce_lt_36mod_hl(y1_lo, y1_hi);
            }
            {
                uint32_t lo3, hi3, y2_lo, y2_hi, y3_lo, y3_hi;
                asm("add.cc.u32 %0, %6, %8;\n\t"
                    "addc.u32   %1, %7, 0;\n\t"
                    "add.cc.u32 %2, %0, %9;\n\t"
                    "addc.u32   %3, %1, %10;\n\t"
                    "add.cc.u32 %2, %2, %12;\n\t"
                    "addc.u32   %3, %3, 0;\n\t"
                    "add.cc.u32 %4, %0, %11;\n\t"
                    "addc.u32   %5, %1, 0;\n\t"
                    "add.cc.u32 %4, %4, %11;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    "add.cc.u32 %4, %4, %13;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    : "=&r"(lo3), "=&r"(hi3), "=&r"(y2_lo), "=&r"(y2_hi), "=&r"(y3_lo), "=&r"(y3_hi)
                    : "r"(s_lo), "r"(s_hi), "r"(x3), "r"(t23_lo), "r"(t23_hi), "r"(x0),
                      "r"(rc[i + 2].val), "r"(rc[i + 3].val));
                state[i + 2].val = reduce_lt_36mod_hl(y2_lo, y2_hi);
                state[i + 3].val = reduce_lt_36mod_hl(y3_lo, y3_hi);
            }
        }
    }

    // Fused externalLinearLayer + addRc + sbox3 using explicit 32-bit carry-chain PTX (avoiding
    // 64-bit IADD.64 / HFMA2 zeroing overhead) and lazy reduction to < 1.12*MOD into sbox3_u32.
    __device__ __forceinline__ static void
    externalLinearLayerAddRcSbox(F_t state[WIDTH], pF_t rc[WIDTH]) {
        const uint32_t s0 = sum4_mod(state[0].val, state[4].val, state[8].val, state[12].val);
        const uint32_t s1 = sum4_mod(state[1].val, state[5].val, state[9].val, state[13].val);
        const uint32_t s2 = sum4_mod(state[2].val, state[6].val, state[10].val, state[14].val);
        const uint32_t s3 = sum4_mod(state[3].val, state[7].val, state[11].val, state[15].val);
#pragma unroll
        for (int i = 0; i < WIDTH; i += 4) {
            const uint32_t x0 = state[i + 0].val + s0;
            const uint32_t x1 = state[i + 1].val + s1;
            const uint32_t x2 = state[i + 2].val + s2;
            const uint32_t x3 = state[i + 3].val + s3;
            uint32_t t01_lo, t01_hi, t23_lo, t23_hi, s_lo, s_hi;
            asm("add.cc.u32 %0, %6, %7;\n\t"
                "addc.u32   %1, 0, 0;\n\t"
                "add.cc.u32 %2, %8, %9;\n\t"
                "addc.u32   %3, 0, 0;\n\t"
                "add.cc.u32 %4, %0, %2;\n\t"
                "addc.u32   %5, %1, %3;\n\t"
                : "=&r"(t01_lo), "=&r"(t01_hi), "=&r"(t23_lo), "=&r"(t23_hi), "=r"(s_lo), "=r"(s_hi)
                : "r"(x0), "r"(x1), "r"(x2), "r"(x3));
            {
                uint32_t lo1, hi1, y0_lo, y0_hi, y1_lo, y1_hi;
                asm("add.cc.u32 %0, %6, %8;\n\t"
                    "addc.u32   %1, %7, 0;\n\t"
                    "add.cc.u32 %2, %0, %9;\n\t"
                    "addc.u32   %3, %1, %10;\n\t"
                    "add.cc.u32 %2, %2, %12;\n\t"
                    "addc.u32   %3, %3, 0;\n\t"
                    "add.cc.u32 %4, %0, %11;\n\t"
                    "addc.u32   %5, %1, 0;\n\t"
                    "add.cc.u32 %4, %4, %11;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    "add.cc.u32 %4, %4, %13;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    : "=&r"(lo1), "=&r"(hi1), "=&r"(y0_lo), "=&r"(y0_hi), "=&r"(y1_lo), "=&r"(y1_hi)
                    : "r"(s_lo), "r"(s_hi), "r"(x1), "r"(t01_lo), "r"(t01_hi), "r"(x2),
                      "r"(rc[i + 0].val), "r"(rc[i + 1].val));
                state[i + 0] = sbox3_u32(reduce_lazy_lt_16mod_hl(y0_lo, y0_hi));
                state[i + 1] = sbox3_u32(reduce_lazy_lt_16mod_hl(y1_lo, y1_hi));
            }
            {
                uint32_t lo3, hi3, y2_lo, y2_hi, y3_lo, y3_hi;
                asm("add.cc.u32 %0, %6, %8;\n\t"
                    "addc.u32   %1, %7, 0;\n\t"
                    "add.cc.u32 %2, %0, %9;\n\t"
                    "addc.u32   %3, %1, %10;\n\t"
                    "add.cc.u32 %2, %2, %12;\n\t"
                    "addc.u32   %3, %3, 0;\n\t"
                    "add.cc.u32 %4, %0, %11;\n\t"
                    "addc.u32   %5, %1, 0;\n\t"
                    "add.cc.u32 %4, %4, %11;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    "add.cc.u32 %4, %4, %13;\n\t"
                    "addc.u32   %5, %5, 0;\n\t"
                    : "=&r"(lo3), "=&r"(hi3), "=&r"(y2_lo), "=&r"(y2_hi), "=&r"(y3_lo), "=&r"(y3_hi)
                    : "r"(s_lo), "r"(s_hi), "r"(x3), "r"(t23_lo), "r"(t23_hi), "r"(x0),
                      "r"(rc[i + 2].val), "r"(rc[i + 3].val));
                state[i + 2] = sbox3_u32(reduce_lazy_lt_16mod_hl(y2_lo, y2_hi));
                state[i + 3] = sbox3_u32(reduce_lazy_lt_16mod_hl(y3_lo, y3_hi));
            }
        }
    }

    __device__ static void mdsLightPermutation4x4(F_t state[4]) {
        F_t t01 = state[0] + state[1];
        F_t t23 = state[2] + state[3];
        F_t t0123 = t01 + t23;
        F_t t01123 = t0123 + state[1];
        F_t t01233 = t0123 + state[3];
        state[3] = t01233 + operator<<(state[0], 1);
        state[1] = t01123 + operator<<(state[2], 1);
        state[0] = t01123 + t01;
        state[2] = t01233 + t23;
    }
};

template <typename Hasher_t, typename HasherState_t>
__device__ void absorbRow(
    Hasher_t hasher,
    kb31_t* in,
    int rowIdx,
    size_t width,
    size_t height,
    HasherState_t* state) {
    for (int j = 0; j < width; j++) {
        kb31_t* row = &in[j * height + rowIdx];
        (*state).absorb(hasher, row, 1);
    }
}

} // namespace poseidon2_kb31_16
