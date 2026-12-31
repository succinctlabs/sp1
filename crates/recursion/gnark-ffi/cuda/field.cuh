#pragma once

// BLS12-381 field arithmetic in Montgomery form, with the same memory layout as gnark-crypto:
// little-endian 64-bit limbs holding x * 2^(64 * limbs) mod p.

#include <cstdint>

// A field has N 32-bit limbs: p gives those of the modulus and one the 64-bit limbs of 1 in Montgomery form.
struct FrParams {
  static constexpr int N = 8;
  static constexpr uint32_t inv = 0xffffffff;  // -p^-1 mod 2^32
  __host__ __device__ static constexpr uint32_t p(int i) {
    const uint32_t limbs[N] = {0x00000001, 0xffffffff, 0xfffe5bfe, 0x53bda402,
                               0x09a1d805, 0x3339d808, 0x299d7d48, 0x73eda753};
    return limbs[i];
  }
  __host__ __device__ static constexpr uint64_t one(int i) {
    const uint64_t limbs[N / 2] = {0x00000001fffffffeULL, 0x5884b7fa00034802ULL, 0x998c4fefecbc4ff5ULL,
                                   0x1824b159acc5056fULL};
    return limbs[i];
  }
};

struct FpParams {
  static constexpr int N = 12;
  static constexpr uint32_t inv = 0xfffcfffd;
  __host__ __device__ static constexpr uint32_t p(int i) {
    const uint32_t limbs[N] = {0xffffaaab, 0xb9feffff, 0xb153ffff, 0x1eabfffe, 0xf6b0f624, 0x6730d2a0,
                               0xf38512bf, 0x64774b84, 0x434bacd7, 0x4b1ba7b6, 0x397fe69a, 0x1a0111ea};
    return limbs[i];
  }
  __host__ __device__ static constexpr uint64_t one(int i) {
    const uint64_t limbs[N / 2] = {0x760900000002fffdULL, 0xebf4000bc40c0002ULL, 0x5f48985753c758baULL,
                                   0x77ce585370525745ULL, 0x5c071a97a256ec6dULL, 0x15f65ec3fa80e493ULL};
    return limbs[i];
  }
};

// The carry flag of one asm statement feeds the next: volatile keeps every statement, in order.
template <class P>
struct Fe {
  static constexpr int N = P::N;
  // The sum of two elements fits in the limbs.
  static_assert(P::p(N - 1) >> 31 == 0);

  uint64_t v[N / 2];

  __host__ __device__ static Fe zero() { return Fe{}; }
  __host__ __device__ static Fe one() {
    Fe r{};
    for (int i = 0; i < N / 2; i++) r.v[i] = P::one(i);
    return r;
  }

  __device__ __forceinline__ bool is_zero() const {
    uint64_t any = 0;
#pragma unroll
    for (int i = 0; i < N / 2; i++) any |= v[i];
    return any == 0;
  }
  __device__ __forceinline__ bool operator==(const Fe& o) const {
    uint64_t diff = 0;
#pragma unroll
    for (int i = 0; i < N / 2; i++) diff |= v[i] ^ o.v[i];
    return diff == 0;
  }

  __device__ __forceinline__ static bool geq_p(const uint32_t* t) {
#pragma unroll
    for (int i = N - 1; i >= 0; i--) {
      if (t[i] != P::p(i)) return t[i] > P::p(i);
    }
    return true;
  }

  __device__ __forceinline__ static void modulus(uint32_t* q) {
#pragma unroll
    for (int i = 0; i < N; i++) q[i] = P::p(i);
  }

  __device__ __forceinline__ static void add(uint32_t* r, const uint32_t* x, const uint32_t* y) {
    asm volatile("add.cc.u32 %0, %1, %2;" : "=r"(r[0]) : "r"(x[0]), "r"(y[0]));
#pragma unroll
    for (int i = 1; i < N - 1; i++) asm volatile("addc.cc.u32 %0, %1, %2;" : "=r"(r[i]) : "r"(x[i]), "r"(y[i]));
    asm volatile("addc.u32 %0, %1, %2;" : "=r"(r[N - 1]) : "r"(x[N - 1]), "r"(y[N - 1]));
  }

  // Returns whether x < y.
  __device__ __forceinline__ static uint32_t sub(uint32_t* r, const uint32_t* x, const uint32_t* y) {
    uint32_t borrow;
    asm volatile("sub.cc.u32 %0, %1, %2;" : "=r"(r[0]) : "r"(x[0]), "r"(y[0]));
#pragma unroll
    for (int i = 1; i < N; i++) asm volatile("subc.cc.u32 %0, %1, %2;" : "=r"(r[i]) : "r"(x[i]), "r"(y[i]));
    asm volatile("subc.u32 %0, 0, 0;" : "=r"(borrow));
    return borrow;
  }

  __device__ __forceinline__ Fe operator+(const Fe& b) const {
    Fe r;
    uint32_t q[N];
    modulus(q);
    uint32_t* t = reinterpret_cast<uint32_t*>(r.v);
    add(t, reinterpret_cast<const uint32_t*>(v), reinterpret_cast<const uint32_t*>(b.v));
    if (geq_p(t)) sub(t, t, q);
    return r;
  }

  __device__ __forceinline__ Fe operator-(const Fe& b) const {
    Fe r;
    uint32_t q[N];
    modulus(q);
    uint32_t* t = reinterpret_cast<uint32_t*>(r.v);
    if (sub(t, reinterpret_cast<const uint32_t*>(v), reinterpret_cast<const uint32_t*>(b.v))) add(t, t, q);
    return r;
  }

  __device__ __forceinline__ Fe operator-() const { return zero() - *this; }
  __device__ __forceinline__ Fe dbl() const { return *this + *this; }

  // Multiply-accumulates (a[0], a[2], ...) * b into acc as lo/hi pairs in one carry chain, so that ptxas
  // fuses each pair into IMAD.WIDE; the carry lands in acc[N] and acc[N + 1].
  __device__ __forceinline__ static void mad_pairs(uint32_t* acc, const uint32_t* a, uint32_t b) {
    asm volatile("mad.lo.cc.u32 %0, %2, %3, %0;\n\tmadc.hi.cc.u32 %1, %2, %3, %1;"
        : "+r"(acc[0]), "+r"(acc[1])
        : "r"(a[0]), "r"(b));
#pragma unroll
    for (int j = 2; j < N; j += 2) {
      asm volatile("madc.lo.cc.u32 %0, %2, %3, %0;\n\tmadc.hi.cc.u32 %1, %2, %3, %1;"
          : "+r"(acc[j]), "+r"(acc[j + 1])
          : "r"(a[j]), "r"(b));
    }
    asm volatile("addc.cc.u32 %0, %0, 0;\n\taddc.u32 %1, %1, 0;" : "+r"(acc[N]), "+r"(acc[N + 1]));
  }

  // CIOS Montgomery multiplication with the even and odd limb products kept in separate accumulators.
  __device__ __forceinline__ Fe operator*(const Fe& B) const {
    // Copies, as a volatile asm statement makes the compiler load what lies in memory again.
    uint32_t a[N], b[N], q[N], x[N + 2] = {}, y[N + 3] = {};
    modulus(q);
#pragma unroll
    for (int i = 0; i < N; i++) {
      a[i] = reinterpret_cast<const uint32_t*>(v)[i];
      b[i] = reinterpret_cast<const uint32_t*>(B.v)[i];
    }
#pragma unroll
    for (int i = 0; i < N; i++) {
      mad_pairs(x, a, b[i]);
      mad_pairs(y + 1, a + 1, b[i]);
      uint32_t m = (x[0] + y[0]) * P::inv;
      mad_pairs(x, q, m);
      mad_pairs(y + 1, q + 1, m);
      uint32_t low;
      asm volatile("add.cc.u32 %0, %1, %2;" : "=r"(low) : "r"(x[0]), "r"(y[0]));
#pragma unroll
      for (int j = 1; j <= N; j++) asm volatile("addc.cc.u32 %0, %0, 0;" : "+r"(x[j]));
      asm volatile("addc.u32 %0, %0, 0;" : "+r"(x[N + 1]));
#pragma unroll
      for (int j = 0; j <= N; j++) x[j] = x[j + 1], y[j] = y[j + 1];
      x[N + 1] = y[N + 1] = 0;
    }
    Fe r;
    uint32_t* t = reinterpret_cast<uint32_t*>(r.v);
    add(t, x, y);
    if (geq_p(t)) sub(t, t, q);
    return r;
  }

  __device__ __forceinline__ Fe sqr() const { return *this * *this; }

  // Converts out of Montgomery form, giving the canonical integer.
  __device__ __forceinline__ Fe to_canonical() const {
    Fe r{};
    r.v[0] = 1;
    return *this * r;
  }

  __device__ Fe inverse() const {
    uint32_t e[N];
    uint32_t borrow = 2;
#pragma unroll
    for (int i = 0; i < N; i++) {
      e[i] = P::p(i) - borrow;
      borrow = P::p(i) < borrow;
    }
    Fe r = one();
    for (int i = N - 1; i >= 0; i--) {
      for (int b = 31; b >= 0; b--) {
        r = r.sqr();
        if ((e[i] >> b) & 1) r = r * *this;
      }
    }
    return r;
  }
};

using Fr = Fe<FrParams>;
using Fp = Fe<FpParams>;

// Fp2 = Fp[u] / (u^2 + 1), matching gnark-crypto's E2.
struct Fp2 {
  Fp c0, c1;

  __host__ __device__ static Fp2 zero() { return Fp2{Fp::zero(), Fp::zero()}; }
  __host__ __device__ static Fp2 one() { return Fp2{Fp::one(), Fp::zero()}; }
  __device__ __forceinline__ bool is_zero() const { return c0.is_zero() && c1.is_zero(); }
  __device__ __forceinline__ bool operator==(const Fp2& o) const { return c0 == o.c0 && c1 == o.c1; }
  __device__ __forceinline__ Fp2 operator+(const Fp2& b) const { return Fp2{c0 + b.c0, c1 + b.c1}; }
  __device__ __forceinline__ Fp2 operator-(const Fp2& b) const { return Fp2{c0 - b.c0, c1 - b.c1}; }
  __device__ __forceinline__ Fp2 operator-() const { return Fp2{-c0, -c1}; }
  __device__ __forceinline__ Fp2 dbl() const { return Fp2{c0.dbl(), c1.dbl()}; }
  __device__ __forceinline__ Fp2 operator*(const Fp2& b) const {
    Fp t0 = c0 * b.c0, t1 = c1 * b.c1;
    Fp t2 = (c0 + c1) * (b.c0 + b.c1);
    return Fp2{t0 - t1, t2 - t0 - t1};
  }
  __device__ __forceinline__ Fp2 sqr() const {
    Fp t = c0 * c1;
    return Fp2{(c0 + c1) * (c0 - c1), t.dbl()};
  }
};
