#pragma once

#include "poseidon2/poseidon2_kb31_16.cuh"
#include "poseidon2/poseidon2_bn254_3.cuh"

namespace poseidon2 {

template <typename Params>
struct __align__(16) FDW_t {
    using F_t = typename Params::F_t;
    F_t v[Params::DIGEST_WIDTH];
};

template <typename Params>
struct RoundConstants {
    using F_t = typename Params::F_t;
    using pF_t = typename Params::pF_t;

    pF_t* internalRoundConstants;
    pF_t* externalRoundConstants;
    pF_t* matInternalDiagM1;
    pF_t montyInverse;
};

template <typename Params>
class Hasher {
    using F_t = typename Params::F_t;
    using pF_t = typename Params::pF_t;
    using FDW_t = FDW_t<Params>;
    using RoundConstants_t = RoundConstants<Params>;

  private:
    __device__ static void addExtRc(F_t state[Params::WIDTH], pF_t rc[Params::WIDTH]) {
        for (int i = 0; i < Params::WIDTH; i++) {
            state[i] += rc[i];
        }
    }

    __device__ static void sbox(F_t state[Params::WIDTH]) {
        for (int i = 0; i < Params::WIDTH; i++) {
            state[i] ^= Params::D;
        }
    }

  public:
    __device__ static void
    permute(F_t in[Params::WIDTH], F_t out[Params::WIDTH], RoundConstants_t roundConstants) {
        F_t state[Params::WIDTH];
        for (int i = 0; i < Params::WIDTH; i++) {
            state[i] = in[i];
        }

        if constexpr (Params::WIDTH == 16 && Params::ROUNDS_F == 8 && Params::D == 3) {
            // Fused externalLinearLayer + addExtRc, unreduced x^3 sbox, and lazy internal rounds
            // for KoalaBear16. Keep round loops rolled so permutation stays within L0/L1 I-cache.
            auto sbox_fast = [](F_t s[Params::WIDTH]) {
#pragma unroll
                for (int k = 0; k < Params::WIDTH; k++) {
                    s[k] = Params::sbox3(s[k]);
                }
            };
            Params::externalLinearLayerAddRc(state, roundConstants.externalRoundConstants);
            sbox_fast(state);
#pragma unroll 1
            for (int i = 1; i < 4; i++) {
                Params::externalLinearLayerAddRc(
                    state, roundConstants.externalRoundConstants + i * Params::WIDTH);
                sbox_fast(state);
            }
            Params::externalLinearLayer(state);

#pragma unroll 1
            for (int i = 0; i < Params::ROUNDS_P; i++) {
                Params::internalRoundLazy(state, roundConstants.internalRoundConstants[i]);
            }
            Params::finalizeLazyState(state);

#pragma unroll
            for (int k = 0; k < Params::WIDTH; k++) {
                state[k].val = Params::kb_add32(
                    state[k].val, roundConstants.externalRoundConstants[4 * Params::WIDTH + k].val);
            }
            sbox_fast(state);
#pragma unroll 1
            for (int i = 5; i < 8; i++) {
                Params::externalLinearLayerAddRc(
                    state, roundConstants.externalRoundConstants + i * Params::WIDTH);
                sbox_fast(state);
            }
            Params::externalLinearLayer(state);
        } else {
            Params::externalLinearLayer(state);

            int rounds_f_half = Params::ROUNDS_F >> 1;
            for (int i = 0; i < rounds_f_half; i++) {
                addExtRc(state, roundConstants.externalRoundConstants + i * Params::WIDTH);
                sbox(state);
                Params::externalLinearLayer(state);
            }

            for (int i = 0; i < Params::ROUNDS_P; i++) {
                state[0] += roundConstants.internalRoundConstants[i];
                state[0] ^= Params::D;
                Params::internalLinearLayer(
                    state,
                    roundConstants.matInternalDiagM1,
                    roundConstants.montyInverse);
            }

            for (int i = rounds_f_half; i < Params::ROUNDS_F; i++) {
                addExtRc(state, roundConstants.externalRoundConstants + i * Params::WIDTH);
                sbox(state);
                Params::externalLinearLayer(state);
            }
        }

        for (int i = 0; i < Params::WIDTH; i++) {
            out[i] = state[i];
        }
    }

    __device__ static void compress(
        F_t left[Params::DIGEST_WIDTH],
        F_t right[Params::DIGEST_WIDTH],
        F_t out[Params::DIGEST_WIDTH],
        RoundConstants_t roundConstants) {
        // `state` is reinterpreted as `FDW_t` (a 16-byte-aligned vector type) below, which
        // emits 128-bit aligned loads/stores. A plain `F_t state[WIDTH]` is only
        // `alignof(F_t)` (4-byte) aligned, so those accesses fault with a misaligned
        // address on newer GPU archs (e.g. sm_120/Blackwell) where the vector access is no
        // longer silently widened from registers. Force 16-byte alignment to match `FDW_t`.
        __align__(16) F_t state[Params::WIDTH];
        FDW_t* stateWidth = reinterpret_cast<FDW_t*>(state);
        stateWidth[0] = *reinterpret_cast<FDW_t*>(left);
        stateWidth[1] = *reinterpret_cast<FDW_t*>(right);
        for (int i = 2 * Params::DIGEST_WIDTH; i < Params::WIDTH; i++) {
            state[i].set_to_zero();
        }
        permute(state, state, roundConstants);
        *reinterpret_cast<FDW_t*>(out) = stateWidth[0];
    }

    __device__ static void
    hash(F_t* in, size_t nIn, F_t out[Params::DIGEST_WIDTH], RoundConstants_t roundConstants) {
        // 16-byte aligned: `state` is reinterpreted as the aligned `FDW_t` vector type in
        // `finalize` below (see the note in `compress`).
        __align__(16) F_t state[Params::WIDTH];
        for (int i = 0; i < Params::WIDTH; i++) {
            state[i].set_to_zero();
        }

        for (int i = 0; i < nIn; i += Params::RATE) {
            for (int j = 0; j < Params::RATE; j++) {
                if (i + j < nIn) {
                    state[j] = in[i + j];
                }
            }
            permute(state, state, roundConstants);
        }

        *reinterpret_cast<FDW_t*>(out) = *reinterpret_cast<FDW_t*>(state);
    }
};

template <typename Params>
class DynamicHasher : public Hasher<Params> {
    using F_t = typename Params::F_t;
    using pF_t = typename Params::pF_t;
    using Hasher_t = Hasher<Params>;

  public:
    RoundConstants<Params> roundConstants;

    void setInternalRoundConstants(pF_t* internalRoundConstants) {
        roundConstants.internalRoundConstants = internalRoundConstants;
    }

    void setExternalRoundConstants(pF_t* externalRoundConstants) {
        roundConstants.externalRoundConstants = externalRoundConstants;
    }

    void setMatInternalDiagM1(pF_t* matInternalDiagM1) {
        roundConstants.matInternalDiagM1 = matInternalDiagM1;
    }

    void setMontyInverse(pF_t montyInverse) { roundConstants.montyInverse = montyInverse; }

    __device__ void permute(F_t in[Params::WIDTH], F_t out[Params::WIDTH]) {
        Hasher_t::permute(in, out, roundConstants);
    }

    __device__ void compress(
        F_t left[Params::DIGEST_WIDTH],
        F_t right[Params::DIGEST_WIDTH],
        F_t out[Params::DIGEST_WIDTH]) {
        Hasher_t::compress(left, right, out, roundConstants);
    }

    __device__ void hash(F_t* in, size_t nIn, F_t out[Params::DIGEST_WIDTH]) {
        Hasher_t::hash(in, nIn, out, roundConstants);
    }
};

template <typename Params>
class StaticHasher : public Hasher<Params> {
    using F_t = typename Params::F_t;
    using Hasher_t = Hasher<Params>;
    using RoundConstants_t = RoundConstants<Params>;

  public:
    static constexpr const RoundConstants_t roundConstants = {
        Params::INTERNAL_ROUND_CONSTANTS,
        Params::EXTERNAL_ROUND_CONSTANTS,
        Params::MAT_INTERNAL_DIAG_M1,
        Params::MONTY_INVERSE};

    __device__ __forceinline__ static void permute_inline(F_t state[Params::WIDTH]) {
        if constexpr (Params::WIDTH == 16 && Params::ROUNDS_F == 8 && Params::D == 3) {
            using KB = poseidon2_kb31_16::KoalaBear;
            using namespace poseidon2_kb31_16::constants;
            auto ext_round = [](F_t s[16], const F_t* rc) {
                const uint32_t c0 = KB::sum4_mod(s[0].val, s[4].val, s[8].val, s[12].val);
                const uint32_t c1 = KB::sum4_mod(s[1].val, s[5].val, s[9].val, s[13].val);
                const uint32_t c2 = KB::sum4_mod(s[2].val, s[6].val, s[10].val, s[14].val);
                const uint32_t c3 = KB::sum4_mod(s[3].val, s[7].val, s[11].val, s[15].val);
#pragma unroll
                for (int i = 0; i < 16; i += 4) {
                    const uint32_t x0 = s[i + 0].val + c0; // < 2*MOD < 2^32
                    const uint32_t x1 = s[i + 1].val + c1;
                    const uint32_t x2 = s[i + 2].val + c2;
                    const uint32_t x3 = s[i + 3].val + c3;
                    const uint64_t t01 = static_cast<uint64_t>(x0) + static_cast<uint64_t>(x1);
                    const uint64_t t23 = static_cast<uint64_t>(x2) + static_cast<uint64_t>(x3);
                    const uint64_t t0123 = t01 + t23;
                    const uint64_t t01123 = t0123 + static_cast<uint64_t>(x1);
                    const uint64_t t01233 = t0123 + static_cast<uint64_t>(x3);
                    // Each sum <= 15*MOD - 15 => reduce_lazy_lt_16mod <= 1.1181*MOD, exact for sbox3_u32.
                    const uint32_t y0 = KB::reduce_lazy_lt_16mod(
                        t01123 + t01 + static_cast<uint64_t>(rc[i + 0].val));
                    const uint32_t y1 = KB::reduce_lazy_lt_16mod(
                        t01123 + (static_cast<uint64_t>(x2) << 1) +
                        static_cast<uint64_t>(rc[i + 1].val));
                    const uint32_t y2 = KB::reduce_lazy_lt_16mod(
                        t01233 + t23 + static_cast<uint64_t>(rc[i + 2].val));
                    const uint32_t y3 = KB::reduce_lazy_lt_16mod(
                        t01233 + (static_cast<uint64_t>(x0) << 1) +
                        static_cast<uint64_t>(rc[i + 3].val));
                    s[i + 0] = KB::sbox3_u32(y0);
                    s[i + 1] = KB::sbox3_u32(y1);
                    s[i + 2] = KB::sbox3_u32(y2);
                    s[i + 3] = KB::sbox3_u32(y3);
                }
            };
#pragma unroll 1
            for (int i = 0; i < 4; i++) {
                ext_round(state, EXTERNAL_ROUND_CONSTANTS + i * 16);
            }
            KB::externalLinearLayer(state);

#pragma unroll 1
            for (int i = 0; i < ROUNDS_P; i++) {
                KB::internalRoundLazy(state, INTERNAL_ROUND_CONSTANTS[i]);
            }

            // Skip finalizeLazyState: after internalRoundLazy, state[k] < MOD + 16264, so
            // u = state[k] + rc[k] < 2*MOD + 16264 < 2^32, and min(u, u - MOD) < MOD + 16264
            // < 1.00001*MOD, which is exact for sbox3_u32.
#pragma unroll
            for (int k = 0; k < 16; k++) {
                const uint32_t u = state[k].val + EXTERNAL_ROUND_CONSTANTS[4 * 16 + k].val;
                state[k] = KB::sbox3_u32(min(u, u - kb31_t::MOD));
            }
#pragma unroll 1
            for (int i = 5; i < 8; i++) {
                ext_round(state, EXTERNAL_ROUND_CONSTANTS + i * 16);
            }
            KB::externalLinearLayer(state);
        } else {
            Hasher_t::permute(state, state, roundConstants);
        }
    }

    __device__ static void permute(F_t in[Params::WIDTH], F_t out[Params::WIDTH]) {
        if constexpr (Params::WIDTH == 16 && Params::ROUNDS_F == 8 && Params::D == 3) {
            F_t state[Params::WIDTH];
#pragma unroll
            for (int i = 0; i < Params::WIDTH; i++) {
                state[i] = in[i];
            }
            permute_inline(state);
#pragma unroll
            for (int i = 0; i < Params::WIDTH; i++) {
                out[i] = state[i];
            }
        } else {
            Hasher_t::permute(in, out, roundConstants);
        }
    }

    __device__ static void compress(
        F_t left[Params::DIGEST_WIDTH],
        F_t right[Params::DIGEST_WIDTH],
        F_t out[Params::DIGEST_WIDTH]) {
        if constexpr (Params::WIDTH == 16 && Params::ROUNDS_F == 8 && Params::D == 3) {
            __align__(16) F_t state[Params::WIDTH];
            FDW_t<Params>* stateWidth = reinterpret_cast<FDW_t<Params>*>(state);
            stateWidth[0] = *reinterpret_cast<FDW_t<Params>*>(left);
            stateWidth[1] = *reinterpret_cast<FDW_t<Params>*>(right);
            permute_inline(state);
            *reinterpret_cast<FDW_t<Params>*>(out) = stateWidth[0];
        } else {
            Hasher_t::compress(left, right, out, roundConstants);
        }
    }

    __device__ static void hash(F_t* in, size_t nIn, F_t out[Params::DIGEST_WIDTH]) {
        Hasher_t::hash(in, nIn, out, roundConstants);
    }
};

// 16-byte aligned so `data` (offset 0) can be reinterpreted as the aligned `FDW_t`
// vector type in `finalize` without a misaligned 128-bit access. Without this the
// struct would only be `alignof(size_t)` (8-byte) aligned, faulting with a misaligned
// address on newer GPU archs (e.g. sm_120/Blackwell).
template <typename Params, typename Hasher_t>
struct __align__(16) HasherState {
    using F_t = typename Params::F_t;
    using FDW_t = FDW_t<Params>;

    F_t data[Params::WIDTH];
    size_t index;

    __device__ HasherState() : index(0) {
        for (int i = 0; i < Params::WIDTH; ++i) {
            data[i].set_to_zero();
        }
    }

    __device__ void absorb(Hasher_t hasher, F_t* in, size_t nIn) {
        for (int i = 0; i < nIn; i++) {
            data[index] = in[i];
            index++;
            if (index == Params::RATE) {
                hasher.permute(data, data);
                index = 0;
            }
        }
    }

    __device__ void finalize(Hasher_t hasher, F_t out[Params::DIGEST_WIDTH]) {
        if (index != 0) {
            hasher.permute(data, data);
        }
        *reinterpret_cast<FDW_t*>(out) = *reinterpret_cast<FDW_t*>(data);
    }
};

template <typename Params, typename Hasher_t, typename P_t, int R>
struct MultiFieldHasherState : public HasherState<Params, Hasher_t> {
    using F_t = typename Params::F_t;

    static_assert(
        std::is_same<F_t, bn254_t>::value,
        "MultiFieldHasherState only supports bb31 reduction to bn254");
    static_assert(
        std::is_same<P_t, kb31_t>::value,
        "MultiFieldHasherState only supports bb31 reduction to bn254");

    P_t overhang[R];
    size_t overhangSize;

    __device__ MultiFieldHasherState() : HasherState<Params, Hasher_t>(), overhangSize(0) {}

    __device__ void finalize(Hasher_t hasher, F_t out[Params::DIGEST_WIDTH]) {
        if (overhangSize > 0) {
            F_t value =
                poseidon2_bn254_3::reduceKoalaBear(overhang, nullptr, overhangSize, 0, 1, 0);
            absorb(hasher, &value, 1);
        }
        HasherState<Params, Hasher_t>::finalize(hasher, out);
    }
};

using KoalaBearHasher = StaticHasher<poseidon2_kb31_16::KoalaBear>;
using Bn254Hasher = StaticHasher<poseidon2_bn254_3::Bn254>;

class KoalaBearHasherState : public HasherState<poseidon2_kb31_16::KoalaBear, KoalaBearHasher> {
  public:
    __device__ void
    absorbRow(KoalaBearHasher hasher, kb31_t* in, int rowIdx, size_t width, size_t height) {
        poseidon2_kb31_16::
            absorbRow<KoalaBearHasher, HasherState<poseidon2_kb31_16::KoalaBear, KoalaBearHasher>>(
                hasher,
                in,
                rowIdx,
                width,
                height,
                this);
    }
};

class Bn254HasherState
    : public MultiFieldHasherState<poseidon2_bn254_3::Bn254, Bn254Hasher, kb31_t, 8> {
  public:
    __device__ void
    absorbRow(Bn254Hasher hasher, kb31_t* in, int rowIdx, size_t width, size_t height) {
        poseidon2_bn254_3::absorbRow<
            Bn254Hasher,
            MultiFieldHasherState<poseidon2_bn254_3::Bn254, Bn254Hasher, kb31_t, 8>>(
            hasher,
            in,
            rowIdx,
            width,
            height,
            this);
    }
};


} // namespace poseidon2
