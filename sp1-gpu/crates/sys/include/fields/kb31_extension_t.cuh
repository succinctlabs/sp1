#pragma once

#include "fields/kb31_t.cuh"
#include "fields/ptx.cuh"

static constexpr uint32_t W_INT = 3; // The value of W in the kb31 field, used for multiplication

class kb31_extension_t {
  public:
    static constexpr size_t D = 4;
    static constexpr kb31_t W = kb31_t{3};
    static const uint32_t MOD = 0x7f000001u;
    static constexpr uint32_t M = 0x7effffffu;
    static constexpr uint32_t MUL2_32 = 0x01fffffe; // 2^32 mod MOD = 2^25 - 2
    // W * (2^32 mod MOD): folds the high half of a wrap-around column in one wide mad.
    // Fits in 27 bits, which keeps the fold accumulations in operator*= below 2^64.
    static constexpr uint32_t W_X_MUL2_32 = W_INT * MUL2_32;

    kb31_t value[D];

    __device__ __forceinline__ bool operator!=(const kb31_extension_t& x) const {
        bool t = false;
        for (int i = 0; i < D; i++)
            t = (value[i] != x.value[i]) ? true : t;
        return t;
    }

    __host__ __device__ inline constexpr kb31_extension_t(int a, int b = 0, int c = 0, int d = 0)
        : value{kb31_t(a), kb31_t(b), kb31_t(c), kb31_t(d)} {}

    __device__ __forceinline__ kb31_extension_t() {}

    __device__ __forceinline__ kb31_extension_t(kb31_t value[4]) {
        for (size_t i = 0; i < D; i++) {
            this->value[i] = value[i];
        }
    }

    __device__ __forceinline__ kb31_extension_t(kb31_t value) {
        this->value[0] = value;
        for (size_t i = 1; i < D; i++) {
            this->value[i] = kb31_t(0);
        }
    }

    // Load from a pointer using a vectorized load.
    static __device__ __forceinline__ kb31_extension_t load(kb31_extension_t* ptr, int i) {
        int4 b_int4 = *reinterpret_cast<int4*>(&ptr[i]);
        return *reinterpret_cast<kb31_extension_t*>(&b_int4);
    }

    // Load from a pointer using a vectorized load.
    static __device__ __forceinline__ const kb31_extension_t
    load(const kb31_extension_t* ptr, int i) {
        int4 b_int4 = *reinterpret_cast<const int4*>(&ptr[i]);
        return *reinterpret_cast<const kb31_extension_t*>(&b_int4);
    }

    // Store a kb31_extension_t into a pointer using a vectorized store.
    static __device__ __forceinline__ void
    store(kb31_extension_t* ptr, int i, kb31_extension_t value) {
        *reinterpret_cast<int4*>(&ptr[i]) = *reinterpret_cast<int4*>(&value);
    }

    static __device__ __forceinline__ kb31_extension_t from_bool(bool x) {
        return kb31_extension_t(kb31_t::from_bool(x));
    }

    static __device__ __forceinline__ const kb31_extension_t zero() {
        kb31_t values[D] = {kb31_t(0), kb31_t(0), kb31_t(0), kb31_t(0)};
        return kb31_extension_t(values);
    }

    static __device__ __forceinline__ const kb31_extension_t one() {
        kb31_t values[D] = {kb31_t::one(), kb31_t(0), kb31_t(0), kb31_t(0)};
        return kb31_extension_t(values);
    }

    static __device__ __forceinline__ const kb31_extension_t two() {
        kb31_t values[D] = {kb31_t::two(), kb31_t(0), kb31_t(0), kb31_t(0)};
        return kb31_extension_t(values);
    }

    __device__ __forceinline__ kb31_extension_t& operator+=(const kb31_extension_t b) {
        for (size_t i = 0; i < D; i++) {
            value[i] += b.value[i];
        }
        return *this;
    }

    friend __device__ __forceinline__ kb31_extension_t
    operator+(kb31_extension_t a, const kb31_extension_t b) {
        return a += b;
    }

    __device__ __forceinline__ kb31_extension_t& operator-=(const kb31_extension_t b) {
        for (size_t i = 0; i < D; i++) {
            value[i] -= b.value[i];
        }
        return *this;
    }

    friend __device__ __forceinline__ kb31_extension_t
    operator-(kb31_extension_t a, const kb31_extension_t b) {
        return a -= b;
    }

    // Direct Montgomery reduction for `a < 4 * MOD^2 < 2^64` (so `h = a >> 32 < 2 * MOD`).
    // Subtracting `MOD` from `h` removes `2^32 * MOD === 0 (mod MOD)`, putting `h < MOD`, so
    // `h + ((l + q*MOD) >> 32) < 2 * MOD` fits cleanly in u32 without a 64-bit pre-reduction pass.
    static __device__ __forceinline__ uint32_t monty_reduce_lt_4mod2(uint64_t a) {
        uint32_t l, h, q, r;
        unpack(l, h, a);
        h = min(h, h - MOD);
        mul_lo(q, l, M);
        mad_lo_cc(l, q, MOD, l);
        madc_hi(r, q, MOD, h);
        return min(r, r - MOD);
    }

    // Computes (3 * a) mod MOD for canonical a < MOD.
    static __device__ __forceinline__ uint32_t mul3_mod(uint32_t a) {
        uint32_t a2 = a + a;
        a2 = min(a2, a2 - MOD);
        uint32_t a3 = a2 + a;
        return min(a3, a3 - MOD);
    }

    __device__ __forceinline__ kb31_extension_t& operator*=(const kb31_extension_t b) {
        uint32_t x0 = value[0].val, x1 = value[1].val, x2 = value[2].val, x3 = value[3].val,
                 y0 = b.value[0].val, y1 = b.value[1].val, y2 = b.value[2].val, y3 = b.value[3].val;

        // Pre-scale LHS limbs by W = 3 so each output column is a 4-term dot product (< 4*(MOD-1)^2)
        // with zero 64-bit W-fold IMAD.WIDE instructions and only one live 64-bit accumulator at a
        // time. Scaling LHS (*this) lets NVCC hoist w1..w3 out of loops for `alpha * x`.
        uint32_t w1 = mul3_mod(x1);
        uint32_t w2 = mul3_mod(x2);
        uint32_t w3 = mul3_mod(x3);

        uint64_t acc;
        mul_wide(acc, x0, y0);
        mad_wide(acc, w1, y3, acc);
        mad_wide(acc, w2, y2, acc);
        mad_wide(acc, w3, y1, acc);
        value[0] = monty_reduce_lt_4mod2(acc);

        mul_wide(acc, x0, y1);
        mad_wide(acc, x1, y0, acc);
        mad_wide(acc, w2, y3, acc);
        mad_wide(acc, w3, y2, acc);
        value[1] = monty_reduce_lt_4mod2(acc);

        mul_wide(acc, x0, y2);
        mad_wide(acc, x1, y1, acc);
        mad_wide(acc, x2, y0, acc);
        mad_wide(acc, w3, y3, acc);
        value[2] = monty_reduce_lt_4mod2(acc);

        mul_wide(acc, x0, y3);
        mad_wide(acc, x1, y2, acc);
        mad_wide(acc, x2, y1, acc);
        mad_wide(acc, x3, y0, acc);
        value[3] = monty_reduce_lt_4mod2(acc);

        return *this;
    }

    // Fused Montgomery reduction of the sum of two < 4*MOD^2 accumulators (`acc1 + acc2`):
    // halves Montgomery reductions vs reducing separately (saves 12 IMADs + 4 modular adds per ext_t).
    static __device__ __forceinline__ uint32_t
    monty_reduce_sum2_lt_4mod2(uint64_t acc1, uint64_t acc2) {
        uint32_t l1, h1, l2, h2;
        unpack(l1, h1, acc1);
        unpack(l2, h2, acc2);
        h1 = min(h1, h1 - MOD);
        h2 = min(h2, h2 - MOD);
        uint32_t l, h;
        asm("add.cc.u32 %0, %2, %3;\n\t"
            "addc.u32   %1, %4, %5;\n\t"
            : "=r"(l), "=r"(h)
            : "r"(l1), "r"(l2), "r"(h1), "r"(h2));
        h = min(h, h - MOD);
        uint32_t q, r;
        mul_lo(q, l, M);
        mad_lo_cc(l, q, MOD, l);
        madc_hi(r, q, MOD, h);
        return min(r, r - MOD);
    }

    // Computes a * b + c * d with 1 Montgomery reduction per limb instead of 2.
    static __device__ __forceinline__ kb31_extension_t mul_add_pair(
        const kb31_extension_t& a,
        const kb31_extension_t& b,
        const kb31_extension_t& c,
        const kb31_extension_t& d) {
        const uint32_t a0 = a.value[0].val, a1 = a.value[1].val, a2 = a.value[2].val,
                       a3 = a.value[3].val;
        const uint32_t b0 = b.value[0].val, b1 = b.value[1].val, b2 = b.value[2].val,
                       b3 = b.value[3].val;
        const uint32_t c0 = c.value[0].val, c1 = c.value[1].val, c2 = c.value[2].val,
                       c3 = c.value[3].val;
        const uint32_t d0 = d.value[0].val, d1 = d.value[1].val, d2 = d.value[2].val,
                       d3 = d.value[3].val;

        const uint32_t wa1 = mul3_mod(a1), wa2 = mul3_mod(a2), wa3 = mul3_mod(a3);
        const uint32_t wc1 = mul3_mod(c1), wc2 = mul3_mod(c2), wc3 = mul3_mod(c3);

        kb31_extension_t out;
        uint64_t acc1, acc2;

        mul_wide(acc1, a0, b0);
        mad_wide(acc1, wa1, b3, acc1);
        mad_wide(acc1, wa2, b2, acc1);
        mad_wide(acc1, wa3, b1, acc1);
        mul_wide(acc2, c0, d0);
        mad_wide(acc2, wc1, d3, acc2);
        mad_wide(acc2, wc2, d2, acc2);
        mad_wide(acc2, wc3, d1, acc2);
        out.value[0].val = monty_reduce_sum2_lt_4mod2(acc1, acc2);

        mul_wide(acc1, a0, b1);
        mad_wide(acc1, a1, b0, acc1);
        mad_wide(acc1, wa2, b3, acc1);
        mad_wide(acc1, wa3, b2, acc1);
        mul_wide(acc2, c0, d1);
        mad_wide(acc2, c1, d0, acc2);
        mad_wide(acc2, wc2, d3, acc2);
        mad_wide(acc2, wc3, d2, acc2);
        out.value[1].val = monty_reduce_sum2_lt_4mod2(acc1, acc2);

        mul_wide(acc1, a0, b2);
        mad_wide(acc1, a1, b1, acc1);
        mad_wide(acc1, a2, b0, acc1);
        mad_wide(acc1, wa3, b3, acc1);
        mul_wide(acc2, c0, d2);
        mad_wide(acc2, c1, d1, acc2);
        mad_wide(acc2, c2, d0, acc2);
        mad_wide(acc2, wc3, d3, acc2);
        out.value[2].val = monty_reduce_sum2_lt_4mod2(acc1, acc2);

        mul_wide(acc1, a0, b3);
        mad_wide(acc1, a1, b2, acc1);
        mad_wide(acc1, a2, b1, acc1);
        mad_wide(acc1, a3, b0, acc1);
        mul_wide(acc2, c0, d3);
        mad_wide(acc2, c1, d2, acc2);
        mad_wide(acc2, c2, d1, acc2);
        mad_wide(acc2, c3, d0, acc2);
        out.value[3].val = monty_reduce_sum2_lt_4mod2(acc1, acc2);

        return out;
    }

    __device__ __forceinline__ kb31_extension_t& operator*=(const kb31_t b) {
#pragma unroll
        for (size_t i = 0; i < D; i++) {
            value[i] *= b;
        }
        return *this;
    }

    friend __device__ __forceinline__ kb31_extension_t
    operator*(kb31_extension_t a, const kb31_extension_t b) {
        return a *= b;
    }

    friend __device__ __forceinline__ kb31_extension_t
    operator*(kb31_extension_t a, const kb31_t b) {
        return a *= b;
    }

    // Implemented so that `base * ext` is not inefficient.
    friend __device__ __forceinline__ kb31_extension_t
    operator*(const kb31_t a, kb31_extension_t b) {
        return b *= a;
    }

    __device__ __forceinline__ kb31_extension_t& operator/=(const kb31_extension_t b) {
        *this *= b.reciprocal();
        return *this;
    }

    friend __device__ __forceinline__ kb31_extension_t
    operator/(kb31_extension_t a, const kb31_extension_t b) {
        return a /= b;
    }

    __device__ __forceinline__ kb31_extension_t exp_power_of_two(size_t log_power) {
        kb31_extension_t ret = *this;
        for (size_t i = 0; i < log_power; i++) {
            ret *= ret;
        }
        return ret;
    }

    __device__ __forceinline__ kb31_extension_t frobenius() {
        // z0 = W^((MOD-1)/4). Limb i is scaled by z0^(i+1) rather than z0^i, so this
        // returns z0 * a^MOD, not a^MOD. frobeniusInverse() applies it three times,
        // picking up a total factor z0^3 that cancels in f * g^{-1}.
        kb31_t z0 = kb31_t(2113994754);
        kb31_t z = z0;
        kb31_extension_t result;
        for (size_t i = 0; i < D; i++) {
            result.value[i] = value[i] * z;
            z *= z0;
        }
        return result;
    }

    __device__ __forceinline__ kb31_extension_t frobeniusInverse() const {
        kb31_extension_t f = one();
        for (size_t i = 1; i < D; i++) {
            f = (f * *this).frobenius();
        }

        kb31_extension_t a = *this;
        kb31_extension_t b = f;
        kb31_t g = kb31_t(0);
        for (size_t i = 1; i < D; i++) {
            g += a.value[i] * b.value[4 - i];
        }
        // Constant term of a * b in F_p[X]/(X^4 - W) is a_0*b_0 + W*(a_1*b_3 + a_2*b_2 + a_3*b_1).
        g *= W;
        g += a.value[0] * b.value[0];
        return f * g.reciprocal();
    }

    __device__ __forceinline__ kb31_extension_t reciprocal() const {
        bool isZero = true;
        for (size_t i = 0; i < D; i++) {
            if (value[i].val != 0) {
                isZero = false;
                break;
            }
        }

        if (isZero) {
            return zero();
        }

        return frobeniusInverse();
    }

    friend __device__ __forceinline__ kb31_extension_t operator-(kb31_extension_t a) {
        kb31_extension_t ret;
        for (size_t i = 0; i < D; i++) {
            ret.value[i] = -a.value[i];
        }
        return ret;
    }

    __device__ __forceinline__ kb31_extension_t
    interpolateLinear(const kb31_extension_t one, const kb31_extension_t zero) const {
        uint32_t x0 = value[0].val, x1 = value[1].val, x2 = value[2].val, x3 = value[3].val,
                 y0 = one.value[0].val - zero.value[0].val,
                 y1 = one.value[1].val - zero.value[1].val,
                 y2 = one.value[2].val - zero.value[2].val,
                 y3 = one.value[3].val - zero.value[3].val;

        y0 = y0 > one.value[0].val ? y0 + MOD : y0;
        y1 = y1 > one.value[1].val ? y1 + MOD : y1;
        y2 = y2 > one.value[2].val ? y2 + MOD : y2;
        y3 = y3 > one.value[3].val ? y3 + MOD : y3;

        uint32_t w1 = mul3_mod(x1);
        uint32_t w2 = mul3_mod(x2);
        uint32_t w3 = mul3_mod(x3);

        uint64_t acc;
        kb31_extension_t retval;

        mul_wide(acc, x0, y0);
        mad_wide(acc, w1, y3, acc);
        mad_wide(acc, w2, y2, acc);
        mad_wide(acc, w3, y1, acc);
        uint32_t r0 = monty_reduce_lt_4mod2(acc) + zero.value[0].val;
        retval.value[0].val = min(r0, r0 - MOD);

        mul_wide(acc, x0, y1);
        mad_wide(acc, x1, y0, acc);
        mad_wide(acc, w2, y3, acc);
        mad_wide(acc, w3, y2, acc);
        uint32_t r1 = monty_reduce_lt_4mod2(acc) + zero.value[1].val;
        retval.value[1].val = min(r1, r1 - MOD);

        mul_wide(acc, x0, y2);
        mad_wide(acc, x1, y1, acc);
        mad_wide(acc, x2, y0, acc);
        mad_wide(acc, w3, y3, acc);
        uint32_t r2 = monty_reduce_lt_4mod2(acc) + zero.value[2].val;
        retval.value[2].val = min(r2, r2 - MOD);

        mul_wide(acc, x0, y3);
        mad_wide(acc, x1, y2, acc);
        mad_wide(acc, x2, y1, acc);
        mad_wide(acc, x3, y0, acc);
        uint32_t r3 = monty_reduce_lt_4mod2(acc) + zero.value[3].val;
        retval.value[3].val = min(r3, r3 - MOD);

        return retval;
    }

    __device__ __forceinline__ kb31_extension_t
    interpolateLinear(const kb31_t one, const kb31_t zero) const {
        uint32_t y0 = one.val - zero.val;
        y0 = y0 > one.val ? y0 + MOD : y0;

        uint64_t a0, a1, a2, a3;
        mul_wide(a0, value[0].val, y0);
        mul_wide(a1, value[1].val, y0);
        mul_wide(a2, value[2].val, y0);
        mul_wide(a3, value[3].val, y0);

        uint32_t x0 = kb31_t::monty_reduce(a0) + zero.val;
        kb31_extension_t retval;
        retval.value[0].val = x0 >= MOD ? x0 - MOD : x0;
        retval.value[1].val = kb31_t::monty_reduce(a1);
        retval.value[2].val = kb31_t::monty_reduce(a2);
        retval.value[3].val = kb31_t::monty_reduce(a3);
        return retval;
    }
};
