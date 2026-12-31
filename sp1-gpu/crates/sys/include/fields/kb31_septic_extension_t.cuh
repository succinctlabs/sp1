#pragma once

#include "fields/kb31_t.cuh"
// #include <cstdio>

#ifdef __CUDA_ARCH__
#define FUN __host__ __device__
#endif
#ifndef __CUDA_ARCH__
#define FUN inline
#endif

class bb31_cipolla_t {
  public:
    kb31_t real;
    kb31_t imag;

    FUN bb31_cipolla_t(kb31_t real, kb31_t imag) {
        this->real = kb31_t(real);
        this->imag = kb31_t(imag);
    }

    FUN static bb31_cipolla_t one() { return bb31_cipolla_t(kb31_t::one(), kb31_t::zero()); }

    FUN bb31_cipolla_t mul_ext(bb31_cipolla_t other, kb31_t nonresidue) const {
        kb31_t new_real = real * other.real + nonresidue * (imag * other.imag);
        kb31_t new_imag = real * other.imag + imag * other.real;
        return bb31_cipolla_t(new_real, new_imag);
    }

    FUN bb31_cipolla_t sqr_ext(kb31_t nonresidue) const {
        kb31_t r2 = real * real;
        kb31_t i2 = imag * imag;
        kb31_t ri = real * imag;
        return bb31_cipolla_t(r2 + nonresidue * i2, ri + ri);
    }

    FUN bb31_cipolla_t pow(uint32_t exponent, kb31_t nonresidue) const {
        bb31_cipolla_t result = bb31_cipolla_t::one();
        bb31_cipolla_t base = *this;

        while (exponent) {
            if (exponent & 1) {
                result = result.mul_ext(base, nonresidue);
            }
            exponent >>= 1;
            base = base.sqr_ext(nonresidue);
        }

        return result;
    }

    // Computes (*this)^((MOD + 1) / 2) = (*this)^(127 * 2^23 + 1) branchlessly.
    FUN bb31_cipolla_t pow_half_mod_p1(kb31_t nonresidue) const {
        bb31_cipolla_t x2 = sqr_ext(nonresidue);
        bb31_cipolla_t x3 = x2.mul_ext(*this, nonresidue);
        bb31_cipolla_t x6 = x3.sqr_ext(nonresidue);
        bb31_cipolla_t x7 = x6.mul_ext(*this, nonresidue);
        bb31_cipolla_t t = x7.sqr_ext(nonresidue);
        t = t.sqr_ext(nonresidue);
        t = t.sqr_ext(nonresidue); // x^56
        t = t.mul_ext(x7, nonresidue); // x^63
        t = t.sqr_ext(nonresidue); // x^126
        t = t.mul_ext(*this, nonresidue); // x^127
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
        for (int i = 0; i < 23; i++) {
            t = t.sqr_ext(nonresidue);
        }
        return t.mul_ext(*this, nonresidue);
    }
};

namespace constants {
#ifdef __CUDA_ARCH__
__constant__ constexpr const kb31_t frobenius_const[49] = {
    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(1272123317)), kb31_t(int(1950759909)),
    kb31_t(int(1879852731)), kb31_t(int(746569225)),  kb31_t(int(180350946)),
    kb31_t(int(1600835585)), kb31_t(int(333893434)),  kb31_t(int(129050189)),
    kb31_t(int(1749509219)), kb31_t(int(983995729)),  kb31_t(int(711096547)),
    kb31_t(int(1505254548)), kb31_t(int(639452798)),  kb31_t(int(68186395)),
    kb31_t(int(1911662442)), kb31_t(int(1095215454)), kb31_t(int(1794102427)),
    kb31_t(int(1173566779)), kb31_t(int(140526665)),  kb31_t(int(110899104)),
    kb31_t(int(1387282150)), kb31_t(int(1366416596)), kb31_t(int(1212861)),
    kb31_t(int(2104391040)), kb31_t(int(1447859676)), kb31_t(int(308944373)),
    kb31_t(int(106444152)),  kb31_t(int(1362577042)), kb31_t(int(1411781189)),
    kb31_t(int(1580508159)), kb31_t(int(1332301780)), kb31_t(int(1528790701)),
    kb31_t(int(380217034)),  kb31_t(int(1752756730)), kb31_t(int(989817517)),
    kb31_t(int(37669840)),   kb31_t(int(439102875)),  kb31_t(int(410223214)),
    kb31_t(int(964813232)),  kb31_t(int(1250258104)), kb31_t(int(877333757)),
    kb31_t(int(222095778)),
};

__constant__ constexpr const kb31_t double_frobenius_const[49] = {

    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(1330073564)), kb31_t(int(1724372201)),
    kb31_t(int(942213154)),  kb31_t(int(258987814)),  kb31_t(int(1836986639)),
    kb31_t(int(566030553)),  kb31_t(int(2086945921)), kb31_t(int(473977877)),
    kb31_t(int(99096011)),   kb31_t(int(1919717963)), kb31_t(int(733784355)),
    kb31_t(int(1167998744)), kb31_t(int(19619652)),   kb31_t(int(1354518805)),
    kb31_t(int(1040563478)), kb31_t(int(1866766699)), kb31_t(int(1875293643)),
    kb31_t(int(846885082)),  kb31_t(int(1921678452)), kb31_t(int(2127718474)),
    kb31_t(int(1489297699)), kb31_t(int(1350284585)), kb31_t(int(1583164394)),
    kb31_t(int(512913106)),  kb31_t(int(1818487640)), kb31_t(int(2116891899)),
    kb31_t(int(318922921)),  kb31_t(int(1013732863)), kb31_t(int(887772098)),
    kb31_t(int(1971095075)), kb31_t(int(843183752)),  kb31_t(int(711838602)),
    kb31_t(int(1717807390)), kb31_t(int(521017530)),  kb31_t(int(1548716569)),
    kb31_t(int(372606377)),  kb31_t(int(357514301)),  kb31_t(int(335089633)),
    kb31_t(int(330400379)),  kb31_t(int(1545190367)), kb31_t(int(1813349020)),
    kb31_t(int(1393941056)),

};


__constant__ constexpr const kb31_t A_EC_LOGUP[7] = {
    kb31_t(int(0x31415926)),
    kb31_t(int(0x53589793)),
    kb31_t(int(0x23846264)),
    kb31_t(int(0x33832795)),
    kb31_t(int(0x02884197)),
    kb31_t(int(0x16939937)),
    kb31_t(int(0x51058209))};

__constant__ constexpr const kb31_t B_EC_LOGUP[7] = {
    kb31_t(int(0x74944592)),
    kb31_t(int(0x30781640)),
    kb31_t(int(0x62862089)),
    kb31_t(int(0x9862803)),
    kb31_t(int(0x48253421)),
    kb31_t(int(0x17067982)),
    kb31_t(int(0x14808651))};

__constant__ constexpr const kb31_t dummy_x[7] = {
    kb31_t(int(0x2718281U + (1 << 24))),
    kb31_t(int(0x8284590U)),
    kb31_t(int(0x4523536U)),
    kb31_t(int(0x0287471U)),
    kb31_t(int(0x3526624U)),
    kb31_t(int(0x9775724U)),
    kb31_t(int(0x7093699U))};
__constant__ constexpr const kb31_t dummy_y[7] = {
    kb31_t(int(1250555984U)),
    kb31_t(int(1592495468U)),
    kb31_t(int(656721246U)),
    kb31_t(int(420301347U)),
    kb31_t(int(2125819749U)),
    kb31_t(int(819876460U)),
    kb31_t(int(17687681U))};

__constant__ constexpr kb31_t start_x[7] = {
    kb31_t(int(0x1414213U)),
    kb31_t(int(0x5623730U)),
    kb31_t(int(0x9504880U)),
    kb31_t(int(0x1688724U)),
    kb31_t(int(0x2096980U)),
    kb31_t(int(0x7856967U)),
    kb31_t(int(0x1875376U))};
__constant__ constexpr kb31_t start_y[7] = {
    kb31_t(int(2020310104U)),
    kb31_t(int(1513506566U)),
    kb31_t(int(1843922297U)),
    kb31_t(int(2003644209U)),
    kb31_t(int(805967281U)),
    kb31_t(int(1882435203U)),
    kb31_t(int(1623804682U))};

#endif

// TODO: C++ constants.
#ifndef __CUDA_ARCH__
static constexpr const kb31_t frobenius_const[49] = {
    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(1272123317)), kb31_t(int(1950759909)),
    kb31_t(int(1879852731)), kb31_t(int(746569225)),  kb31_t(int(180350946)),
    kb31_t(int(1600835585)), kb31_t(int(333893434)),  kb31_t(int(129050189)),
    kb31_t(int(1749509219)), kb31_t(int(983995729)),  kb31_t(int(711096547)),
    kb31_t(int(1505254548)), kb31_t(int(639452798)),  kb31_t(int(68186395)),
    kb31_t(int(1911662442)), kb31_t(int(1095215454)), kb31_t(int(1794102427)),
    kb31_t(int(1173566779)), kb31_t(int(140526665)),  kb31_t(int(110899104)),
    kb31_t(int(1387282150)), kb31_t(int(1366416596)), kb31_t(int(1212861)),
    kb31_t(int(2104391040)), kb31_t(int(1447859676)), kb31_t(int(308944373)),
    kb31_t(int(106444152)),  kb31_t(int(1362577042)), kb31_t(int(1411781189)),
    kb31_t(int(1580508159)), kb31_t(int(1332301780)), kb31_t(int(1528790701)),
    kb31_t(int(380217034)),  kb31_t(int(1752756730)), kb31_t(int(989817517)),
    kb31_t(int(37669840)),   kb31_t(int(439102875)),  kb31_t(int(410223214)),
    kb31_t(int(964813232)),  kb31_t(int(1250258104)), kb31_t(int(877333757)),
    kb31_t(int(222095778)),
};

static constexpr const kb31_t double_frobenius_const[49] = {
    kb31_t(int(1)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(0)),          kb31_t(int(0)),
    kb31_t(int(0)),          kb31_t(int(1330073564)), kb31_t(int(1724372201)),
    kb31_t(int(942213154)),  kb31_t(int(258987814)),  kb31_t(int(1836986639)),
    kb31_t(int(566030553)),  kb31_t(int(2086945921)), kb31_t(int(473977877)),
    kb31_t(int(99096011)),   kb31_t(int(1919717963)), kb31_t(int(733784355)),
    kb31_t(int(1167998744)), kb31_t(int(19619652)),   kb31_t(int(1354518805)),
    kb31_t(int(1040563478)), kb31_t(int(1866766699)), kb31_t(int(1875293643)),
    kb31_t(int(846885082)),  kb31_t(int(1921678452)), kb31_t(int(2127718474)),
    kb31_t(int(1489297699)), kb31_t(int(1350284585)), kb31_t(int(1583164394)),
    kb31_t(int(512913106)),  kb31_t(int(1818487640)), kb31_t(int(2116891899)),
    kb31_t(int(318922921)),  kb31_t(int(1013732863)), kb31_t(int(887772098)),
    kb31_t(int(1971095075)), kb31_t(int(843183752)),  kb31_t(int(711838602)),
    kb31_t(int(1717807390)), kb31_t(int(521017530)),  kb31_t(int(1548716569)),
    kb31_t(int(372606377)),  kb31_t(int(357514301)),  kb31_t(int(335089633)),
    kb31_t(int(330400379)),  kb31_t(int(1545190367)), kb31_t(int(1813349020)),
    kb31_t(int(1393941056)),
};

static constexpr const kb31_t A_EC_LOGUP[7] = {
    kb31_t(int(0x31415926)),
    kb31_t(int(0x53589793)),
    kb31_t(int(0x23846264)),
    kb31_t(int(0x33832795)),
    kb31_t(int(0x02884197)),
    kb31_t(int(0x16939937)),
    kb31_t(int(0x51058209))};
static constexpr const kb31_t B_EC_LOGUP[7] = {
    kb31_t(int(0x74944592)),
    kb31_t(int(0x30781640)),
    kb31_t(int(0x62862089)),
    kb31_t(int(0x9862803)),
    kb31_t(int(0x48253421)),
    kb31_t(int(0x17067982)),
    kb31_t(int(0x14808651))};

static constexpr kb31_t dummy_x[7] = {
    kb31_t(int(0x2718281U + (1 << 24))),
    kb31_t(int(0x8284590)),
    kb31_t(int(0x4523536)),
    kb31_t(int(0x0287471)),
    kb31_t(int(0x3526624)),
    kb31_t(int(0x9775724)),
    kb31_t(int(0x7093699))};
static constexpr kb31_t dummy_y[7] = {
    kb31_t(int(1250555984)),
    kb31_t(int(1592495468)),
    kb31_t(int(656721246)),
    kb31_t(int(420301347)),
    kb31_t(int(2125819749)),
    kb31_t(int(819876460)),
    kb31_t(int(17687681))};

static constexpr kb31_t start_x[7] = {
    kb31_t(int(0x1414213)),
    kb31_t(int(0x5623730)),
    kb31_t(int(0x9504880)),
    kb31_t(int(0x1688724)),
    kb31_t(int(0x2096980)),
    kb31_t(int(0x7856967)),
    kb31_t(int(0x1875376))};
static constexpr kb31_t start_y[7] = {
    kb31_t(int(2020310104)),
    kb31_t(int(1513506566)),
    kb31_t(int(1843922297)),
    kb31_t(int(2003644209)),
    kb31_t(int(805967281)),
    kb31_t(int(1882435203)),
    kb31_t(int(1623804682))};

#endif
} // namespace constants

class kb31_septic_extension_t {
    // The value of KoalaBear septic extension element.
  public:
    kb31_t value[7];
    static constexpr const kb31_t* frobenius_const = constants::frobenius_const;
    static constexpr const kb31_t* double_frobenius_const = constants::double_frobenius_const;
    static constexpr const kb31_t* A_EC_LOGUP = constants::A_EC_LOGUP;
    static constexpr const kb31_t* B_EC_LOGUP = constants::B_EC_LOGUP;

    FUN kb31_septic_extension_t() {
        for (uintptr_t i = 0; i < 7; i++) {
            this->value[i] = kb31_t(0);
        }
    }

    FUN kb31_septic_extension_t(kb31_t value) {
        this->value[0] = value;
        for (uintptr_t i = 1; i < 7; i++) {
            this->value[i] = kb31_t(0);
        }
    }

    FUN kb31_septic_extension_t(kb31_t value[7]) {
        for (uintptr_t i = 0; i < 7; i++) {
            this->value[i] = value[i];
        }
    }

    FUN kb31_septic_extension_t(const kb31_t value[7]) {
        for (uintptr_t i = 0; i < 7; i++) {
            this->value[i] = value[i];
        }
    }

    static FUN kb31_septic_extension_t zero() { return kb31_septic_extension_t(); }

    static FUN kb31_septic_extension_t one() { return kb31_septic_extension_t(kb31_t::one()); }

    static FUN kb31_septic_extension_t two() { return kb31_septic_extension_t(kb31_t::two()); }

    static FUN kb31_septic_extension_t from_canonical_u32(uint32_t n) {
        return kb31_septic_extension_t(kb31_t::from_canonical_u32(n));
    }

    FUN kb31_septic_extension_t& operator+=(const kb31_t b) {
        value[0] += b;
        return *this;
    }

    friend FUN kb31_septic_extension_t operator+(kb31_septic_extension_t a, const kb31_t b) {
        return a += b;
    }

    FUN kb31_septic_extension_t& operator+=(const kb31_septic_extension_t b) {
        for (uintptr_t i = 0; i < 7; i++) {
            value[i] += b.value[i];
        }
        return *this;
    }

    friend FUN kb31_septic_extension_t
    operator+(kb31_septic_extension_t a, const kb31_septic_extension_t b) {
        return a += b;
    }

    FUN kb31_septic_extension_t& operator-=(const kb31_t b) {
        value[0] -= b;
        return *this;
    }

    friend FUN kb31_septic_extension_t operator-(kb31_septic_extension_t a, const kb31_t b) {
        return a -= b;
    }

    FUN kb31_septic_extension_t& operator-=(const kb31_septic_extension_t b) {
        for (uintptr_t i = 0; i < 7; i++) {
            value[i] -= b.value[i];
        }
        return *this;
    }

    friend FUN kb31_septic_extension_t
    operator-(kb31_septic_extension_t a, const kb31_septic_extension_t b) {
        return a -= b;
    }

    FUN kb31_septic_extension_t& operator*=(const kb31_t b) {
        for (uintptr_t i = 0; i < 7; i++) {
            value[i] *= b;
        }
        return *this;
    }

    friend FUN kb31_septic_extension_t operator*(kb31_septic_extension_t a, const kb31_t b) {
        return a *= b;
    }

    // Computes x ^ ((MOD - 1) / 2) = x ^ (127 * 2^23) branchlessly.
    static FUN kb31_t pow_half_mod_m1(kb31_t x) {
        kb31_t x2 = x;
        x2 *= x;
        kb31_t x3 = x2;
        x3 *= x;
        kb31_t x6 = x3;
        x6 *= x3;
        kb31_t x7 = x6;
        x7 *= x;
        kb31_t t = x7;
        t *= t;
        t *= t;
        t *= t; // x^56
        t *= x7; // x^63
        t *= t; // x^126
        t *= x; // x^127
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
        for (int i = 0; i < 23; i++) {
            t *= t;
        }
        return t;
    }

#ifdef __CUDA_ARCH__
    static __device__ __forceinline__ uint32_t reduce_lt_127mod(uint64_t x) {
        const uint32_t lo = static_cast<uint32_t>(x);
        const uint32_t hi = static_cast<uint32_t>(x >> 32);
        const uint32_t q = __funnelshift_r(lo, hi, 31);
        const uint32_t r = (lo & 0x7fffffffu) + q * 0x00ffffffu;
        return min(r, r - kb31_t::MOD);
    }

    // Montgomery reduction for (hi:lo) < 2 * MOD * 2^32.
    static __device__ __forceinline__ kb31_t monty_reduce_lo_hi(uint32_t lo, uint32_t hi) {
        hi = min(hi, hi - kb31_t::MOD);
        const uint32_t red = lo * kb31_t::M;
        asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
            "madc.hi.u32   %1, %2, %3, %1;\n\t"
            : "+r"(lo), "+r"(hi)
            : "r"(red), "r"(kb31_t::MOD));
        return kb31_t(min(hi, hi - kb31_t::MOD));
    }

    static __device__ __forceinline__ void
    mul_init(uint32_t& lo, uint32_t& hi, kb31_t a, kb31_t b) {
        asm("mul.lo.u32 %0, %2, %3;\n\t"
            "mul.hi.u32 %1, %2, %3;\n\t"
            : "=r"(lo), "=r"(hi)
            : "r"(a.val), "r"(b.val));
    }

    static __device__ __forceinline__ void
    mad_acc(uint32_t& lo, uint32_t& hi, kb31_t a, kb31_t b) {
        asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
            "madc.hi.u32   %1, %2, %3, %1;\n\t"
            : "+r"(lo), "+r"(hi)
            : "r"(a.val), "r"(b.val));
    }

    static __device__ __forceinline__ void sub_hi(uint32_t& hi) {
        hi = min(hi, hi - kb31_t::MOD);
    }

    // Doubles (hi:lo) where hi < MOD, preserving hi < MOD.
    static __device__ __forceinline__ void double_acc(uint32_t& lo, uint32_t& hi) {
        asm("add.cc.u32 %0, %0, %0;\n\t"
            "addc.u32   %1, %1, %1;\n\t"
            : "+r"(lo), "+r"(hi));
        hi = min(hi, hi - kb31_t::MOD);
    }

    // Reduces degree-12 product r[0..12] mod (z^7 - 3z - 5) with zero Montgomery muls.
    static __device__ __forceinline__ void fold_mod_poly(kb31_t dst[7], const kb31_t r[13]) {
        dst[0] = kb31_t(reduce_lt_127mod(
            static_cast<uint64_t>(r[0].val) + 5ULL * static_cast<uint64_t>(r[7].val)));
#pragma unroll
        for (int k = 1; k < 6; k++) {
            dst[k] = kb31_t(reduce_lt_127mod(
                static_cast<uint64_t>(r[k].val) + 5ULL * static_cast<uint64_t>(r[k + 7].val) +
                3ULL * static_cast<uint64_t>(r[k + 6].val)));
        }
        dst[6] = kb31_t(reduce_lt_127mod(
            static_cast<uint64_t>(r[6].val) + 3ULL * static_cast<uint64_t>(r[12].val)));
    }
#endif

    // Multiplies every limb by a small canonical u32 constant K < 127 without Montgomery muls.
    template <uint32_t K>
    FUN kb31_septic_extension_t mul_small_const() const {
        kb31_septic_extension_t out;
#ifdef __CUDA_ARCH__
#pragma unroll
        for (int i = 0; i < 7; i++) {
            out.value[i] =
                kb31_t(reduce_lt_127mod(static_cast<uint64_t>(K) * static_cast<uint64_t>(value[i].val)));
        }
#else
        const kb31_t c = kb31_t::from_canonical_u32(K);
        for (int i = 0; i < 7; i++) {
            out.value[i] = value[i] * c;
        }
#endif
        return out;
    }

    FUN kb31_septic_extension_t square() const {
        kb31_septic_extension_t out;
#ifdef __CUDA_ARCH__
        const kb31_t a0 = value[0], a1 = value[1], a2 = value[2], a3 = value[3], a4 = value[4],
                     a5 = value[5], a6 = value[6];
        kb31_t r[13];
        uint32_t lo, hi;

        // k = 0: a0*a0
        mul_init(lo, hi, a0, a0);
        r[0] = monty_reduce_lo_hi(lo, hi);

        // k = 1: 2*a0*a1
        mul_init(lo, hi, a0, a1);
        double_acc(lo, hi);
        r[1] = monty_reduce_lo_hi(lo, hi);

        // k = 2: 2*a0*a2 + a1*a1
        mul_init(lo, hi, a0, a2);
        double_acc(lo, hi);
        mad_acc(lo, hi, a1, a1);
        r[2] = monty_reduce_lo_hi(lo, hi);

        // k = 3: 2*(a0*a3 + a1*a2)
        mul_init(lo, hi, a0, a3);
        mad_acc(lo, hi, a1, a2);
        double_acc(lo, hi);
        r[3] = monty_reduce_lo_hi(lo, hi);

        // k = 4: 2*(a0*a4 + a1*a3) + a2*a2
        mul_init(lo, hi, a0, a4);
        mad_acc(lo, hi, a1, a3);
        double_acc(lo, hi);
        mad_acc(lo, hi, a2, a2);
        r[4] = monty_reduce_lo_hi(lo, hi);

        // k = 5: 2*(a0*a5 + a1*a4 + a2*a3)
        mul_init(lo, hi, a0, a5);
        mad_acc(lo, hi, a1, a4);
        mad_acc(lo, hi, a2, a3);
        sub_hi(hi);
        double_acc(lo, hi);
        r[5] = monty_reduce_lo_hi(lo, hi);

        // k = 6: 2*(a0*a6 + a1*a5 + a2*a4) + a3*a3
        mul_init(lo, hi, a0, a6);
        mad_acc(lo, hi, a1, a5);
        mad_acc(lo, hi, a2, a4);
        sub_hi(hi);
        double_acc(lo, hi);
        mad_acc(lo, hi, a3, a3);
        r[6] = monty_reduce_lo_hi(lo, hi);

        // k = 7: 2*(a1*a6 + a2*a5 + a3*a4)
        mul_init(lo, hi, a1, a6);
        mad_acc(lo, hi, a2, a5);
        mad_acc(lo, hi, a3, a4);
        sub_hi(hi);
        double_acc(lo, hi);
        r[7] = monty_reduce_lo_hi(lo, hi);

        // k = 8: 2*(a2*a6 + a3*a5) + a4*a4
        mul_init(lo, hi, a2, a6);
        mad_acc(lo, hi, a3, a5);
        double_acc(lo, hi);
        mad_acc(lo, hi, a4, a4);
        r[8] = monty_reduce_lo_hi(lo, hi);

        // k = 9: 2*(a3*a6 + a4*a5)
        mul_init(lo, hi, a3, a6);
        mad_acc(lo, hi, a4, a5);
        double_acc(lo, hi);
        r[9] = monty_reduce_lo_hi(lo, hi);

        // k = 10: 2*a4*a6 + a5*a5
        mul_init(lo, hi, a4, a6);
        double_acc(lo, hi);
        mad_acc(lo, hi, a5, a5);
        r[10] = monty_reduce_lo_hi(lo, hi);

        // k = 11: 2*a5*a6
        mul_init(lo, hi, a5, a6);
        double_acc(lo, hi);
        r[11] = monty_reduce_lo_hi(lo, hi);

        // k = 12: a6*a6
        mul_init(lo, hi, a6, a6);
        r[12] = monty_reduce_lo_hi(lo, hi);

        fold_mod_poly(out.value, r);
#else
        out = *this;
        out *= *this;
#endif
        return out;
    }

    FUN kb31_septic_extension_t& operator*=(const kb31_septic_extension_t b) {
#ifdef __CUDA_ARCH__
        const kb31_t a0 = value[0], a1 = value[1], a2 = value[2], a3 = value[3], a4 = value[4],
                     a5 = value[5], a6 = value[6];
        const kb31_t b0 = b.value[0], b1 = b.value[1], b2 = b.value[2], b3 = b.value[3],
                     b4 = b.value[4], b5 = b.value[5], b6 = b.value[6];
        kb31_t r[13];
        uint32_t lo, hi;

        // k = 0 (1 prod)
        mul_init(lo, hi, a0, b0);
        r[0] = monty_reduce_lo_hi(lo, hi);

        // k = 1 (2 prods)
        mul_init(lo, hi, a0, b1);
        mad_acc(lo, hi, a1, b0);
        r[1] = monty_reduce_lo_hi(lo, hi);

        // k = 2 (3 prods)
        mul_init(lo, hi, a0, b2);
        mad_acc(lo, hi, a1, b1);
        mad_acc(lo, hi, a2, b0);
        r[2] = monty_reduce_lo_hi(lo, hi);

        // k = 3 (4 prods)
        mul_init(lo, hi, a0, b3);
        mad_acc(lo, hi, a1, b2);
        mad_acc(lo, hi, a2, b1);
        mad_acc(lo, hi, a3, b0);
        r[3] = monty_reduce_lo_hi(lo, hi);

        // k = 4 (5 prods: 4 + sub_hi + 1)
        mul_init(lo, hi, a0, b4);
        mad_acc(lo, hi, a1, b3);
        mad_acc(lo, hi, a2, b2);
        mad_acc(lo, hi, a3, b1);
        sub_hi(hi);
        mad_acc(lo, hi, a4, b0);
        r[4] = monty_reduce_lo_hi(lo, hi);

        // k = 5 (6 prods: 4 + sub_hi + 2)
        mul_init(lo, hi, a0, b5);
        mad_acc(lo, hi, a1, b4);
        mad_acc(lo, hi, a2, b3);
        mad_acc(lo, hi, a3, b2);
        sub_hi(hi);
        mad_acc(lo, hi, a4, b1);
        mad_acc(lo, hi, a5, b0);
        r[5] = monty_reduce_lo_hi(lo, hi);

        // k = 6 (7 prods: 4 + sub_hi + 2 + sub_hi + 1)
        mul_init(lo, hi, a0, b6);
        mad_acc(lo, hi, a1, b5);
        mad_acc(lo, hi, a2, b4);
        mad_acc(lo, hi, a3, b3);
        sub_hi(hi);
        mad_acc(lo, hi, a4, b2);
        mad_acc(lo, hi, a5, b1);
        sub_hi(hi);
        mad_acc(lo, hi, a6, b0);
        r[6] = monty_reduce_lo_hi(lo, hi);

        // k = 7 (6 prods)
        mul_init(lo, hi, a1, b6);
        mad_acc(lo, hi, a2, b5);
        mad_acc(lo, hi, a3, b4);
        mad_acc(lo, hi, a4, b3);
        sub_hi(hi);
        mad_acc(lo, hi, a5, b2);
        mad_acc(lo, hi, a6, b1);
        r[7] = monty_reduce_lo_hi(lo, hi);

        // k = 8 (5 prods)
        mul_init(lo, hi, a2, b6);
        mad_acc(lo, hi, a3, b5);
        mad_acc(lo, hi, a4, b4);
        mad_acc(lo, hi, a5, b3);
        sub_hi(hi);
        mad_acc(lo, hi, a6, b2);
        r[8] = monty_reduce_lo_hi(lo, hi);

        // k = 9 (4 prods)
        mul_init(lo, hi, a3, b6);
        mad_acc(lo, hi, a4, b5);
        mad_acc(lo, hi, a5, b4);
        mad_acc(lo, hi, a6, b3);
        r[9] = monty_reduce_lo_hi(lo, hi);

        // k = 10 (3 prods)
        mul_init(lo, hi, a4, b6);
        mad_acc(lo, hi, a5, b5);
        mad_acc(lo, hi, a6, b4);
        r[10] = monty_reduce_lo_hi(lo, hi);

        // k = 11 (2 prods)
        mul_init(lo, hi, a5, b6);
        mad_acc(lo, hi, a6, b5);
        r[11] = monty_reduce_lo_hi(lo, hi);

        // k = 12 (1 prod)
        mul_init(lo, hi, a6, b6);
        r[12] = monty_reduce_lo_hi(lo, hi);

        fold_mod_poly(value, r);
#else
        kb31_t res[13] = {};
        for (uintptr_t i = 0; i < 13; i++) {
            res[i] = kb31_t::zero();
        }
        for (uintptr_t i = 0; i < 7; i++) {
            for (uintptr_t j = 0; j < 7; j++) {
                res[i + j] += value[i] * b.value[j];
            }
        }
        for (uintptr_t i = 7; i < 13; i++) {
            res[i - 7] += res[i] * kb31_t::from_canonical_u32(5);
            res[i - 6] += res[i] * kb31_t::from_canonical_u32(3);
        }
        for (uintptr_t i = 0; i < 7; i++) {
            value[i] = res[i];
        }
#endif
        return *this;
    }

    // Computes only limb 0 of (*this * b) mod (z^7 - 3z - 5) = a0*b0 + 5 * coeff(z^7).
    FUN kb31_t mul_limb0(const kb31_septic_extension_t& b) const {
#ifdef __CUDA_ARCH__
        uint32_t lo, hi;
        mul_init(lo, hi, value[0], b.value[0]);
        const kb31_t r0 = monty_reduce_lo_hi(lo, hi);

        mul_init(lo, hi, value[1], b.value[6]);
        mad_acc(lo, hi, value[2], b.value[5]);
        mad_acc(lo, hi, value[3], b.value[4]);
        mad_acc(lo, hi, value[4], b.value[3]);
        sub_hi(hi);
        mad_acc(lo, hi, value[5], b.value[2]);
        mad_acc(lo, hi, value[6], b.value[1]);
        const kb31_t r7 = monty_reduce_lo_hi(lo, hi);

        return kb31_t(reduce_lt_127mod(
            static_cast<uint64_t>(r0.val) + 5ULL * static_cast<uint64_t>(r7.val)));
#else
        kb31_septic_extension_t prod = *this * b;
        return prod.value[0];
#endif
    }

    friend FUN kb31_septic_extension_t
    operator*(kb31_septic_extension_t a, const kb31_septic_extension_t b) {
        return a *= b;
    }

    FUN bool operator==(const kb31_septic_extension_t rhs) const {
        for (uintptr_t i = 0; i < 7; i++) {
            if (value[i] != rhs.value[i]) {
                return false;
            }
        }
        return true;
    }

    FUN kb31_septic_extension_t frobenius() const {
        kb31_t res[7];
#ifdef __CUDA_ARCH__
#pragma unroll
        for (int j = 0; j < 7; j++) {
            uint32_t lo, hi;
            mul_init(lo, hi, value[1], frobenius_const[7 * 1 + j]);
            mad_acc(lo, hi, value[2], frobenius_const[7 * 2 + j]);
            mad_acc(lo, hi, value[3], frobenius_const[7 * 3 + j]);
            mad_acc(lo, hi, value[4], frobenius_const[7 * 4 + j]);
            sub_hi(hi);
            mad_acc(lo, hi, value[5], frobenius_const[7 * 5 + j]);
            mad_acc(lo, hi, value[6], frobenius_const[7 * 6 + j]);
            res[j] = monty_reduce_lo_hi(lo, hi);
        }
        res[0] += value[0];
#else
        res[0] = value[0];
        for (uintptr_t i = 1; i < 7; i++) {
            res[i] = kb31_t::zero();
        }
        for (uintptr_t i = 1; i < 7; i++) {
            for (uintptr_t j = 0; j < 7; j++) {
                res[j] += value[i] * frobenius_const[7 * i + j];
            }
        }
#endif
        return kb31_septic_extension_t(res);
    }

    FUN kb31_septic_extension_t double_frobenius() const {
        kb31_t res[7];
#ifdef __CUDA_ARCH__
#pragma unroll
        for (int j = 0; j < 7; j++) {
            uint32_t lo, hi;
            mul_init(lo, hi, value[1], double_frobenius_const[7 * 1 + j]);
            mad_acc(lo, hi, value[2], double_frobenius_const[7 * 2 + j]);
            mad_acc(lo, hi, value[3], double_frobenius_const[7 * 3 + j]);
            mad_acc(lo, hi, value[4], double_frobenius_const[7 * 4 + j]);
            sub_hi(hi);
            mad_acc(lo, hi, value[5], double_frobenius_const[7 * 5 + j]);
            mad_acc(lo, hi, value[6], double_frobenius_const[7 * 6 + j]);
            res[j] = monty_reduce_lo_hi(lo, hi);
        }
        res[0] += value[0];
#else
        res[0] = value[0];
        for (uintptr_t i = 1; i < 7; i++) {
            res[i] = kb31_t::zero();
        }
        for (uintptr_t i = 1; i < 7; i++) {
            for (uintptr_t j = 0; j < 7; j++) {
                res[j] += value[i] * double_frobenius_const[7 * i + j];
            }
        }
#endif
        return kb31_septic_extension_t(res);
    }

    FUN kb31_septic_extension_t pow_r_1() const {
        kb31_septic_extension_t base = frobenius();
        base *= double_frobenius();
        kb31_septic_extension_t base_p2 = base.double_frobenius();
        kb31_septic_extension_t base_p4 = base_p2.double_frobenius();
        return base * base_p2 * base_p4;
    }

    FUN kb31_t pow_r() const {
        kb31_septic_extension_t pow_r1 = pow_r_1();
        return pow_r1.mul_limb0(*this);
    }

    FUN kb31_septic_extension_t reciprocal() const {
        kb31_septic_extension_t pow_r1 = pow_r_1();
        kb31_t norm = pow_r1.mul_limb0(*this);
        return pow_r1 * norm.reciprocal();
    }

    friend FUN kb31_septic_extension_t
    operator/(kb31_septic_extension_t a, kb31_septic_extension_t b) {
        return a * b.reciprocal();
    }

    FUN kb31_septic_extension_t& operator/=(const kb31_septic_extension_t a) {
        return *this *= a.reciprocal();
    }

    FUN kb31_septic_extension_t sqrt(kb31_t pow_r) const {
        if (*this == kb31_septic_extension_t::zero()) {
            return *this;
        }

        // Compute (*this)^((MOD + 1) / 2) = (*this)^(127 * 2^23 + 1) using dedicated square().
        kb31_septic_extension_t x2 = square();
        kb31_septic_extension_t x3 = x2 * *this;
        kb31_septic_extension_t x6 = x3.square();
        kb31_septic_extension_t x7 = x6 * *this;
        kb31_septic_extension_t t = x7.square().square().square(); // x^56
        t *= x7; // x^63
        t = t.square() * *this; // x^127
#ifdef __CUDA_ARCH__
#pragma unroll 1
#endif
        for (int i = 0; i < 23; i++) {
            t = t.square();
        }
        kb31_septic_extension_t n_power = t * *this;

        kb31_septic_extension_t n_frobenius = n_power.frobenius();
        kb31_septic_extension_t denominator = n_frobenius;

        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        n_frobenius = n_frobenius.double_frobenius();
        denominator *= n_frobenius;
        denominator *= *this;

        kb31_t base = pow_r.reciprocal();
        kb31_t g = kb31_t::from_canonical_u32(3);
        kb31_t a = kb31_t::one();
        kb31_t nonresidue = kb31_t::one() - base;

        while (true) {
            kb31_t is_square = pow_half_mod_m1(nonresidue);
            if (is_square != kb31_t::one()) {
                break;
            }
            a *= g;
            nonresidue = a.square() - base;
        }

        bb31_cipolla_t x = bb31_cipolla_t(a, kb31_t::one());
        x = x.pow_half_mod_p1(nonresidue);

        kb31_septic_extension_t result = denominator * x.real;

        return result;
    }

    FUN kb31_septic_extension_t universal_hash() const {
        return *this * kb31_septic_extension_t(A_EC_LOGUP) + kb31_septic_extension_t(B_EC_LOGUP);
    }

    FUN kb31_septic_extension_t curve_formula() const {
        kb31_septic_extension_t result = square() * *this;
#ifdef __CUDA_ARCH__
#pragma unroll
        for (int k = 0; k < 7; k++) {
            uint64_t acc = static_cast<uint64_t>(result.value[k].val) +
                           45ULL * static_cast<uint64_t>(value[k].val);
            if (k == 3) {
                acc += static_cast<uint64_t>(kb31_t::from_canonical_u32(41).val);
            }
            result.value[k] = kb31_t(reduce_lt_127mod(acc));
        }
#else
        result += *this * kb31_t::from_canonical_u32(45);
        result.value[3] += kb31_t::from_canonical_u32(41);
#endif
        return result;
    }

    FUN bool is_receive() const {
        uint32_t limb = value[6].as_canonical_u32();
        return 1 <= limb && limb <= 63 * (1 << 24);
    }

    FUN bool is_send() const {
        uint32_t limb = value[6].as_canonical_u32();
        return kb31_t::MOD - 63 * (1 << 24) <= limb && limb <= (kb31_t::MOD - 1);
    }

    FUN bool is_exception() const { 
        uint32_t limb = value[6].as_canonical_u32();
        return limb == 0 || (63 * (1 << 24) < limb && limb < kb31_t::MOD - 63 * (1 << 24)); 
    }
};

class bb31_septic_curve_t {
  public:
    kb31_septic_extension_t x;
    kb31_septic_extension_t y;

    static constexpr const kb31_t* dummy_x = constants::dummy_x;
    static constexpr const kb31_t* dummy_y = constants::dummy_y;
    static constexpr const kb31_t* start_x = constants::start_x;
    static constexpr const kb31_t* start_y = constants::start_y;

    FUN bb31_septic_curve_t() {
        this->x = kb31_septic_extension_t::zero();
        this->y = kb31_septic_extension_t::zero();
    }

    FUN bb31_septic_curve_t(kb31_septic_extension_t x, kb31_septic_extension_t y) {
        this->x = x;
        this->y = y;
    }

    FUN bb31_septic_curve_t(kb31_t value[14]) {
        for (uintptr_t i = 0; i < 7; i++) {
            this->x.value[i] = value[i];
        }
        for (uintptr_t i = 0; i < 7; i++) {
            this->y.value[i] = value[i + 7];
        }
    }

    FUN bb31_septic_curve_t(kb31_t value_x[7], kb31_t value_y[7]) {
        for (uintptr_t i = 0; i < 7; i++) {
            this->x.value[i] = value_x[i];
            this->y.value[i] = value_y[i];
        }
    }

    static FUN bb31_septic_curve_t dummy_point() {
        kb31_septic_extension_t x;
        kb31_septic_extension_t y;
        for (uintptr_t i = 0; i < 7; i++) {
            x.value[i] = dummy_x[i];
            y.value[i] = dummy_y[i];
        }
        return bb31_septic_curve_t(x, y);
    }

    static FUN bb31_septic_curve_t start_point() {
        kb31_septic_extension_t x;
        kb31_septic_extension_t y;
        for (uintptr_t i = 0; i < 7; i++) {
            x.value[i] = start_x[i];
            y.value[i] = start_y[i];
        }
        return bb31_septic_curve_t(x, y);
    }

    FUN bool is_infinity() const {
        return x == kb31_septic_extension_t::zero() && y == kb31_septic_extension_t::zero();
    }

    FUN bb31_septic_curve_t& operator+=(const bb31_septic_curve_t b) {
        if (b.is_infinity()) {
            return *this;
        }
        if (is_infinity()) {
            x = b.x;
            y = b.y;
            return *this;
        }

        kb31_septic_extension_t x_diff = b.x - x;
        if (x_diff == kb31_septic_extension_t::zero()) {
            if (y == b.y) {
                kb31_septic_extension_t y2 = y + y;
                kb31_septic_extension_t x2 = x * x;
                kb31_septic_extension_t slope =
                    (x2 + x2 + x2 + kb31_t::from_canonical_u16(45)) / y2;
                kb31_septic_extension_t result_x = slope * slope - x - x;
                kb31_septic_extension_t result_y = slope * (x - result_x) - y;
                x = result_x;
                y = result_y;
                return *this;
            } else {
                x = kb31_septic_extension_t::zero();
                y = kb31_septic_extension_t::zero();
                return *this;
            }
        } else {
            kb31_septic_extension_t slope = (b.y - y) / x_diff;
            kb31_septic_extension_t new_x = slope * slope - x - b.x;
            y = slope * (x - new_x) - y;
            x = new_x;
            return *this;
        }
    }

    friend FUN bb31_septic_curve_t operator+(bb31_septic_curve_t a, const bb31_septic_curve_t b) {
        return a += b;
    }

    static FUN kb31_septic_extension_t sum_checker_x(
        const bb31_septic_curve_t& p1,
        const bb31_septic_curve_t& p2,
        const bb31_septic_curve_t& p3) {
        kb31_septic_extension_t x_diff = p2.x - p1.x;
        kb31_septic_extension_t y_diff = p2.y - p1.y;
        return (p1.x + p2.x + p3.x) * x_diff * x_diff - y_diff * y_diff;
    }
};

class bb31_septic_digest_t {
  public:
    bb31_septic_curve_t point;

    FUN bb31_septic_digest_t() { this->point = bb31_septic_curve_t(); }

    FUN bb31_septic_digest_t(kb31_t value[14]) { this->point = bb31_septic_curve_t(value); }

    FUN bb31_septic_digest_t(kb31_septic_extension_t x, kb31_septic_extension_t y) {
        this->point = bb31_septic_curve_t(x, y);
    }

    FUN bb31_septic_digest_t(bb31_septic_curve_t point) { this->point = point; }
};
