#pragma once
#include "config.cuh"

#include "config.cuh"

template <typename F>
struct DenseBuffer {
    using OutputDenseData = DenseBuffer<ext_t>;

  public:
    /// data
    F* data;

    __forceinline__ __device__ static uint32_t monty_reduce_4p2(uint64_t x) {
        uint32_t lo = static_cast<uint32_t>(x);
        uint32_t hi = static_cast<uint32_t>(x >> 32);
        hi = min(hi, hi - felt_t::MOD);
        const uint32_t red = lo * 0x7effffffu;
        asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
            "madc.hi.u32 %1, %2, %3, %1;\n\t"
            : "+r"(lo), "+r"(hi)
            : "r"(red), "r"(felt_t::MOD));
        return min(hi, hi - felt_t::MOD);
    }

    __forceinline__ __device__ void fixLastVariable(
        DenseBuffer<ext_t>& other,
        size_t restrictedIdx,
        size_t zeroIdx,
        size_t oneIdx,
        ext_t alpha) const {

        if constexpr (sizeof(F) == sizeof(uint32_t)) {
            uint2 v = __ldg(reinterpret_cast<const uint2*>(data + zeroIdx));
            felt_t valuesZero(v.x);
            felt_t valuesOne(v.y);
            ext_t result = alpha * (valuesOne - valuesZero) + valuesZero;
            ext_t::store(other.data, restrictedIdx, result);
        } else {
            F valuesZero = F::load(data, zeroIdx);
            F valuesOne = F::load(data, oneIdx);

            ext_t result = alpha * (valuesOne - valuesZero) + valuesZero;
            ext_t::store(other.data, restrictedIdx, result);
        }
    }

    __forceinline__ __device__ void pad(DenseBuffer<ext_t>& other, size_t restrictedIdx) const {
        ext_t::store(other.data, restrictedIdx, ext_t::zero());
    }

    /// Precomputed bilinear fold over 4 consecutive elements with weights
    /// w00=(1-a1)(1-a2), w01=a1(1-a2), w10=(1-a1)a2, w11=a1*a2.
    /// For base-field `felt_t` inputs, performs a single 128-bit `uint4` load and
    /// accumulates all 4 products per extension lane into a single `uint64_t`
    /// before one 4p2 Montgomery reduction — zero `ext * ext` multiplies!
    __forceinline__ __device__ void fixLastTwoVariablesWeighted(
        DenseBuffer<ext_t>& other,
        size_t restrictedIdx,
        size_t baseIdx,
        ext_t w00,
        ext_t w01,
        ext_t w10,
        ext_t w11) const {
        if constexpr (sizeof(F) == sizeof(uint32_t)) {
            uint4 v = __ldg(reinterpret_cast<const uint4*>(data + baseIdx));
            ext_t result;
#pragma unroll
            for (int k = 0; k < 4; k++) {
                uint64_t acc = (uint64_t)w00.value[k].val * v.x +
                               (uint64_t)w01.value[k].val * v.y +
                               (uint64_t)w10.value[k].val * v.z +
                               (uint64_t)w11.value[k].val * v.w;
                // acc < 4 * MOD^2 < 2^64 (hi < 2 * MOD), so one direct 4p2 reduction suffices.
                result.value[k] = felt_t(monty_reduce_4p2(acc));
            }
            ext_t::store(other.data, restrictedIdx, result);
        } else {
            F v0 = F::load(data, baseIdx);
            F v1 = F::load(data, baseIdx + 1);
            F v2 = F::load(data, baseIdx + 2);
            F v3 = F::load(data, baseIdx + 3);
            ext_t result = w00 * v0 + w01 * v1 + w10 * v2 + w11 * v3;
            ext_t::store(other.data, restrictedIdx, result);
        }
    }

    __forceinline__ __device__ void fixLastTwoVariables(
        DenseBuffer<ext_t>& other,
        size_t restrictedIdx,
        size_t baseIdx,
        ext_t alpha_1,
        ext_t alpha_2) const {

        ext_t one_m_a1 = ext_t::one() - alpha_1;
        ext_t one_m_a2 = ext_t::one() - alpha_2;
        fixLastTwoVariablesWeighted(
            other,
            restrictedIdx,
            baseIdx,
            one_m_a1 * one_m_a2,
            alpha_1 * one_m_a2,
            one_m_a1 * alpha_2,
            alpha_1 * alpha_2);
    }

    __forceinline__ __device__ ext_t evaluate(uint32_t index, ext_t coef) const {
        return coef * data[index];
    }
};

struct InfoBuffer {
    using OutputDenseData = InfoBuffer;

  public:
    /// data
    uint64_t* data;

    __forceinline__ __device__ uint64_t fixLastVariable(
        InfoBuffer& other,
        size_t restrictedIdx,
        size_t zeroIdx
    ) const {
        uint64_t info = data[zeroIdx];
        other.data[restrictedIdx] = info;
        return info;
    }

    __forceinline__ __device__ void pad_const(InfoBuffer& other, size_t restrictedIdx, uint64_t value) const {
        other.data[restrictedIdx] = value;
    }
};

extern "C" void* initialize_jagged_info();
extern "C" void* fix_last_variable_jagged_felt();
extern "C" void* fix_last_variable_jagged_ext();
extern "C" void* fix_last_two_variables_jagged_felt();
extern "C" void* fix_last_variable_jagged_info();
extern "C" void* jagged_eval_kernel_chunked_felt();
extern "C" void* jagged_eval_kernel_chunked_ext();
