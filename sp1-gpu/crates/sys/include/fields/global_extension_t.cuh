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

    FUN bb31_cipolla_t mul_ext(bb31_cipolla_t other, kb31_t nonresidue) {
        kb31_t new_real = real * other.real + nonresidue * imag * other.imag;
        kb31_t new_imag = real * other.imag + imag * other.real;
        return bb31_cipolla_t(new_real, new_imag);
    }

    FUN bb31_cipolla_t pow(uint32_t exponent, kb31_t nonresidue) {
        bb31_cipolla_t result = bb31_cipolla_t::one();
        bb31_cipolla_t base = *this;

        while (exponent) {
            if (exponent & 1) {
                result = result.mul_ext(base, nonresidue);
            }
            exponent >>= 1;
            base = base.mul_ext(base, nonresidue);
        }

        return result;
    }
};

#include "fields/global_curve_constants.cuh"

class global_extension_t {
    // The value of KoalaBear Global extension element.
  public:
    kb31_t value[GLOBAL_EXT_DEGREE];
    static constexpr const kb31_t* frobenius_const = global_curve_constants::frobenius_const;
    static constexpr const kb31_t* double_frobenius_const = global_curve_constants::double_frobenius_const;

    FUN global_extension_t() {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            this->value[i] = kb31_t(0);
        }
    }

    FUN global_extension_t(kb31_t value) {
        this->value[0] = value;
        for (uintptr_t i = 1; i < GLOBAL_EXT_DEGREE; i++) {
            this->value[i] = kb31_t(0);
        }
    }

    FUN global_extension_t(kb31_t value[GLOBAL_EXT_DEGREE]) {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            this->value[i] = value[i];
        }
    }

    FUN global_extension_t(const kb31_t value[GLOBAL_EXT_DEGREE]) {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            this->value[i] = value[i];
        }
    }

    static FUN global_extension_t zero() { return global_extension_t(); }

    static FUN global_extension_t one() { return global_extension_t(kb31_t::one()); }

    static FUN global_extension_t two() { return global_extension_t(kb31_t::two()); }

    static FUN global_extension_t from_canonical_u32(uint32_t n) {
        return global_extension_t(kb31_t::from_canonical_u32(n));
    }

    FUN global_extension_t& operator+=(const kb31_t b) {
        value[0] += b;
        return *this;
    }

    friend FUN global_extension_t operator+(global_extension_t a, const kb31_t b) {
        return a += b;
    }

    FUN global_extension_t& operator+=(const global_extension_t b) {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            value[i] += b.value[i];
        }
        return *this;
    }

    friend FUN global_extension_t
    operator+(global_extension_t a, const global_extension_t b) {
        return a += b;
    }

    FUN global_extension_t& operator-=(const kb31_t b) {
        value[0] -= b;
        return *this;
    }

    friend FUN global_extension_t operator-(global_extension_t a, const kb31_t b) {
        return a -= b;
    }

    FUN global_extension_t& operator-=(const global_extension_t b) {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            value[i] -= b.value[i];
        }
        return *this;
    }

    friend FUN global_extension_t
    operator-(global_extension_t a, const global_extension_t b) {
        return a -= b;
    }

    FUN global_extension_t& operator*=(const kb31_t b) {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            value[i] *= b;
        }
        return *this;
    }

    friend FUN global_extension_t operator*(global_extension_t a, const kb31_t b) {
        return a *= b;
    }

    FUN global_extension_t& operator*=(const global_extension_t b) {
        {
            kb31_t res[(2 * GLOBAL_EXT_DEGREE - 1)] = {};
            for (uintptr_t i = 0; i < (2 * GLOBAL_EXT_DEGREE - 1); i++) {
                res[i] = kb31_t::zero();
            }
            for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
                for (uintptr_t j = 0; j < GLOBAL_EXT_DEGREE; j++) {
                    res[i + j] += value[i] * b.value[j];
                }
            }
            for (uintptr_t i = GLOBAL_EXT_DEGREE; i < (2 * GLOBAL_EXT_DEGREE - 1); i++) {
                res[i - GLOBAL_EXT_DEGREE] += res[i] * kb31_t::from_canonical_u32(GLOBAL_REDUCTION_CONSTANT);
                res[i - (GLOBAL_EXT_DEGREE - 1)] += res[i] * kb31_t::from_canonical_u32(GLOBAL_REDUCTION_LINEAR);
            }
            for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
                value[i] = res[i];
            }
        }
        return *this;
    }

    friend FUN global_extension_t
    operator*(global_extension_t a, const global_extension_t b) {
        return a *= b;
    }

    FUN bool operator==(const global_extension_t rhs) const {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            if (value[i] != rhs.value[i]) {
                return false;
            }
        }
        return true;
    }

    FUN global_extension_t frobenius() const {
        kb31_t res[GLOBAL_EXT_DEGREE] = {};
        res[0] = value[0];
        for (uintptr_t i = 1; i < GLOBAL_EXT_DEGREE; i++) {
            res[i] = kb31_t::zero();
        }
        for (uintptr_t i = 1; i < GLOBAL_EXT_DEGREE; i++) {
            for (uintptr_t j = 0; j < GLOBAL_EXT_DEGREE; j++) {
                res[j] += value[i] * frobenius_const[GLOBAL_EXT_DEGREE * i + j];
            }
        }
        return global_extension_t(res);
    }

    FUN global_extension_t double_frobenius() const {
        kb31_t res[GLOBAL_EXT_DEGREE] = {};
        res[0] = value[0];
        for (uintptr_t i = 1; i < GLOBAL_EXT_DEGREE; i++) {
            res[i] = kb31_t::zero();
        }
        for (uintptr_t i = 1; i < GLOBAL_EXT_DEGREE; i++) {
            for (uintptr_t j = 0; j < GLOBAL_EXT_DEGREE; j++) {
                res[j] += value[i] * double_frobenius_const[GLOBAL_EXT_DEGREE * i + j];
            }
        }
        return global_extension_t(res);
    }

    FUN global_extension_t pow_r_1() const {
        auto pair = frobenius() * double_frobenius();
        auto result = pair;
        for (unsigned i = 1; i < GLOBAL_EXT_DEGREE / 2; ++i) {
            pair = pair.double_frobenius();
            result *= pair;
        }
        return result;
    }

    FUN kb31_t pow_r() const {
        global_extension_t pow_r1 = pow_r_1();
        global_extension_t pow_r = pow_r1 * *this;
        return pow_r.value[0];
    }

    FUN global_extension_t reciprocal() const {
        global_extension_t pow_r1 = pow_r_1();
        global_extension_t pow_r = pow_r1 * *this;
        return pow_r1 * pow_r.value[0].reciprocal();
    }

    friend FUN global_extension_t
    operator/(global_extension_t a, global_extension_t b) {
        return a * b.reciprocal();
    }

    FUN global_extension_t& operator/=(const global_extension_t a) {
        return *this *= a.reciprocal();
    }

    FUN global_extension_t sqrt(kb31_t pow_r) const {
        if (*this == global_extension_t::zero()) {
            return *this;
        }

        global_extension_t n_iter = *this;
        global_extension_t n_power = *this;
        for (uintptr_t i = 1; i < 30; i++) {
            n_iter *= n_iter;
            if (i >= 23) {
                n_power *= n_iter;
            }
        }

        global_extension_t n_frobenius = n_power.frobenius();
        global_extension_t denominator = n_frobenius;

        for (unsigned i = 1; i < GLOBAL_EXT_DEGREE / 2; ++i) {
            n_frobenius = n_frobenius.double_frobenius();
            denominator *= n_frobenius;
        }
        denominator *= *this;

        kb31_t base = pow_r.reciprocal();
        kb31_t g = kb31_t::from_canonical_u32(3);
        kb31_t a = kb31_t::one();
        kb31_t nonresidue = kb31_t::one() - base;

        while (true) {
            // The hard-coded constant is (p-1)/2.
            kb31_t is_square = nonresidue ^ ((kb31_t::MOD - 1) >> 1);
            if (is_square != kb31_t::one()) {
                break;
            }
            a *= g;
            nonresidue = a.square() - base;
        }

        bb31_cipolla_t x = bb31_cipolla_t(a, kb31_t::one());
        x = x.pow((kb31_t::MOD + 1) >> 1, nonresidue);

        global_extension_t result = denominator * x.real;

        // assert(result*result == *this);

        return result;
    }

    FUN global_extension_t curve_formula() const {
        global_extension_t result = *this * *this * *this;
        result += *this * kb31_t::from_canonical_u32(GLOBAL_CURVE_A);
        result.value[3] += kb31_t::from_canonical_u32(GLOBAL_CURVE_B_Z3);
        return result;
    }

    FUN bool is_receive() const {
        uint32_t limb = value[(GLOBAL_EXT_DEGREE - 1)].as_canonical_u32();
        return 1 <= limb && limb <= 63 * (1 << 24);
    }

    FUN bool is_send() const {
        uint32_t limb = value[(GLOBAL_EXT_DEGREE - 1)].as_canonical_u32();
        return kb31_t::MOD - 63 * (1 << 24) <= limb && limb <= (kb31_t::MOD - 1);
    }

    FUN bool is_exception() const {
        uint32_t limb = value[(GLOBAL_EXT_DEGREE - 1)].as_canonical_u32();
        return limb == 0 || (63 * (1 << 24) < limb && limb < kb31_t::MOD - 63 * (1 << 24));
    }
};

class global_curve_t {
  public:
    global_extension_t x;
    global_extension_t y;

    static constexpr const kb31_t* dummy_x = global_curve_constants::dummy_x;
    static constexpr const kb31_t* dummy_y = global_curve_constants::dummy_y;
    static constexpr const kb31_t* start_x = global_curve_constants::start_x;
    static constexpr const kb31_t* start_y = global_curve_constants::start_y;

    FUN global_curve_t() {
        this->x = global_extension_t::zero();
        this->y = global_extension_t::zero();
    }

    FUN global_curve_t(global_extension_t x, global_extension_t y) {
        this->x = x;
        this->y = y;
    }

    FUN global_curve_t(kb31_t value[(2 * GLOBAL_EXT_DEGREE)]) {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            this->x.value[i] = value[i];
        }
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            this->y.value[i] = value[i + GLOBAL_EXT_DEGREE];
        }
    }

    FUN global_curve_t(kb31_t value_x[GLOBAL_EXT_DEGREE], kb31_t value_y[GLOBAL_EXT_DEGREE]) {
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            this->x.value[i] = value_x[i];
            this->y.value[i] = value_y[i];
        }
    }

    static FUN global_curve_t dummy_point() {
        global_extension_t x;
        global_extension_t y;
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            x.value[i] = dummy_x[i];
            y.value[i] = dummy_y[i];
        }
        return global_curve_t(x, y);
    }

    static FUN global_curve_t start_point() {
        global_extension_t x;
        global_extension_t y;
        for (uintptr_t i = 0; i < GLOBAL_EXT_DEGREE; i++) {
            x.value[i] = start_x[i];
            y.value[i] = start_y[i];
        }
        return global_curve_t(x, y);
    }

    FUN bool is_infinity() const {
        return x == global_extension_t::zero() && y == global_extension_t::zero();
    }

    FUN global_curve_t& operator+=(const global_curve_t b) {
        if (b.is_infinity()) {
            return *this;
        }
        if (is_infinity()) {
            x = b.x;
            y = b.y;
            return *this;
        }

        global_extension_t x_diff = b.x - x;
        if (x_diff == global_extension_t::zero()) {
            if (y == b.y) {
                global_extension_t y2 = y + y;
                global_extension_t x2 = x * x;
                global_extension_t slope =
                    (x2 + x2 + x2 + kb31_t::from_canonical_u32(GLOBAL_CURVE_A)) / y2;
                global_extension_t result_x = slope * slope - x - x;
                global_extension_t result_y = slope * (x - result_x) - y;
                x = result_x;
                y = result_y;
                return *this;
            } else {
                x = global_extension_t::zero();
                y = global_extension_t::zero();
                return *this;
            }
        } else {
            global_extension_t slope = (b.y - y) / x_diff;
            global_extension_t new_x = slope * slope - x - b.x;
            y = slope * (x - new_x) - y;
            x = new_x;
            return *this;
        }
    }

    friend FUN global_curve_t operator+(global_curve_t a, const global_curve_t b) {
        return a += b;
    }

    static FUN global_extension_t sum_checker_x(
        const global_curve_t& p1,
        const global_curve_t& p2,
        const global_curve_t& p3) {
        global_extension_t x_diff = p2.x - p1.x;
        global_extension_t y_diff = p2.y - p1.y;
        return (p1.x + p2.x + p3.x) * x_diff * x_diff - y_diff * y_diff;
    }
};

class global_digest_t {
  public:
    global_curve_t point;

    FUN global_digest_t() { this->point = global_curve_t(); }

    FUN global_digest_t(kb31_t value[(2 * GLOBAL_EXT_DEGREE)]) { this->point = global_curve_t(value); }

    FUN global_digest_t(global_extension_t x, global_extension_t y) {
        this->point = global_curve_t(x, y);
    }

    FUN global_digest_t(global_curve_t point) { this->point = point; }
};
