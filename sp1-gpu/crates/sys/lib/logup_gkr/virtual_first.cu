// Virtual fused FirstLayer sumcheck kernels for LogUp GKR.
//
// Eliminates materializing, writing, and reading the ~3+ GiB FirstLayer DRAM buffer by computing
// FirstLayer (mult0, mult1, denom0, denom1) on-the-fly directly from the L2-cached main and
// preprocessed traces:
//   1. `logupGkrTwoRoundSumVirtualFirstLayerEqSmem`:
//      Rounds 0 & 1 two-round lookahead directly from traces -> 9 partials/block.
//   2. `logupGkrTwoRoundFixAndTwoRoundSumVirtualFirstLayerDevAlphaEqSmem`:
//      Exploits linearity of the 2-round fold (`sum_{q=0..3} w[q] * FirstLayer[4r+q]`) by
//      pre-multiplying `s_val_coeff_w[t][q] = coeff[t] * w[q]` in SMEM once per interaction,
//      computing folded `CircuitValues` directly from 8 contiguous trace rows (`uint4` x 2),
//      storing coalesced to `outputJaggedMle` (depth d-2), and running the 2-round lookahead
//      on depth d-2 directly from registers -> 9 partials/block.
//   3. `logupGkrTwoRoundFixAndSumVirtualFirstLayerDevAlphaEqSmem`:
//      Same virtual 2-round fold into `outputJaggedMle` (depth d-2) + 1-round sumcheck
//      lookahead (when depth d-2 hands off immediately to the fused tail) -> 3 partials/block.

#include "logup_gkr/eq_smem.cuh"
#include "logup_gkr/first_layer.cuh"
#include "logup_gkr/lookahead.cuh"
#include "logup_gkr/round.cuh"
#include "logup_gkr/tracegen.cuh"
#include "sum_and_reduce/reduce.cuh"
#include "tracegen/jagged_tracegen/jagged.cuh"

#include "config.cuh"

namespace {

constexpr uint32_t VF_MAX_SMEM_VAL_TERMS = 64u;
constexpr uint32_t VF_MAX_SMEM_MULT_TERMS = 32u;

static __device__ __forceinline__ uint32_t vf_monty_reduce_4p2(uint64_t x) {
    uint32_t lo = static_cast<uint32_t>(x);
    uint32_t hi = static_cast<uint32_t>(x >> 32);
    hi = min(hi, hi - kb31_t::MOD);
    const uint32_t red = lo * 0x7effffffu;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(lo), "+r"(hi)
        : "r"(red), "r"(kb31_t::MOD));
    return min(hi, hi - kb31_t::MOD);
}

static __device__ __forceinline__ uint32_t find_chip_for_tile(
    const VirtualFirstChipDesc<felt_t>* __restrict__ descs,
    uint32_t numChips,
    uint32_t tileIdx) {
    uint32_t lo = 0u;
    uint32_t hi = numChips;
    while (lo + 1u < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (descs[mid].first_tile <= tileIdx) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Bijective tile-grouped mapping of `localTile` in `[0, desc.tiles_x * desc.num_interactions)`
// to `(j, tx)` in `(tx_group, j, tx_in_group)` order with strip width `groupSize`.
// All concurrent SMs working on a chip visit the same `groupSize` row-slice across every
// interaction `j`, maximizing L2 cache reuse of shared trace columns while keeping each
// block's `chunk`-sized grab on a single interaction `j`.
static __device__ __forceinline__ void vf_decode_grouped_tile(
    const VirtualFirstChipDesc<felt_t>& desc,
    uint32_t localTile,
    uint32_t groupSize,
    uint32_t& j,
    uint32_t& tx,
    uint32_t& txBase,
    uint32_t& txEnd) {
    const uint32_t tilesX = desc.tiles_x;
    const uint32_t numInter = desc.num_interactions;
    const uint32_t numFullGroups = tilesX / groupSize;
    const uint32_t fullTilesX = numFullGroups * groupSize;
    const uint32_t fullTiles = fullTilesX * numInter;
    if (localTile < fullTiles) {
        const uint32_t groupStride = groupSize * numInter;
        const uint32_t g = localTile / groupStride;
        const uint32_t inGroup = localTile - g * groupStride;
        j = inGroup / groupSize;
        txBase = g * groupSize;
        txEnd = txBase + groupSize;
        tx = txBase + (inGroup - j * groupSize);
    } else {
        const uint32_t rem = tilesX - fullTilesX;
        const uint32_t remLocal = localTile - fullTiles;
        j = remLocal / rem;
        txBase = fullTilesX;
        txEnd = tilesX;
        tx = txBase + (remLocal - j * rem);
    }
}

static __device__ __forceinline__ void vf_step_grouped_tile(
    const VirtualFirstChipDesc<felt_t>* __restrict__ descs,
    uint32_t groupSize,
    uint32_t& c,
    VirtualFirstChipDesc<felt_t>& desc,
    uint32_t& j,
    uint32_t& tx,
    uint32_t& txBase,
    uint32_t& txEnd) {
    tx++;
    if (tx == txEnd) {
        j++;
        if (j < desc.num_interactions) {
            tx = txBase;
        } else {
            j = 0u;
            txBase = txEnd;
            if (txBase < desc.tiles_x) {
                tx = txBase;
                txEnd = min(txBase + groupSize, desc.tiles_x);
            } else {
                c++;
                desc = descs[c];
                txBase = 0u;
                tx = 0u;
                txEnd = min(groupSize, desc.tiles_x);
            }
        }
    }
}

static __device__ __forceinline__ void
vf_init_two_round_weights(ext_t s_w[4], ext_t alpha1, ext_t alpha2) {
    const ext_t one = ext_t::one();
    const ext_t om1 = one - alpha1;
    const ext_t om2 = one - alpha2;
    s_w[0] = om1 * om2;
    s_w[1] = alpha1 * om2;
    s_w[2] = om1 * alpha2;
    s_w[3] = alpha1 * alpha2;
}

static __device__ __forceinline__ void
vf_load_8_felt(const felt_t* __restrict__ colBase, uint32_t outRow, uint4& lo, uint4& hi) {
    const felt_t* p = colBase + (static_cast<size_t>(outRow) << 3);
    if ((reinterpret_cast<uintptr_t>(colBase) & 15u) == 0u) {
        const uint4* p4 = reinterpret_cast<const uint4*>(p);
        lo = __ldg(p4);
        hi = __ldg(p4 + 1u);
    } else {
        const uint2* p2 = reinterpret_cast<const uint2*>(p);
        const uint2 a = __ldg(p2);
        const uint2 b = __ldg(p2 + 1u);
        const uint2 c = __ldg(p2 + 2u);
        const uint2 d = __ldg(p2 + 3u);
        lo = make_uint4(a.x, a.y, b.x, b.y);
        hi = make_uint4(c.x, c.y, d.x, d.y);
    }
}

static __device__ __forceinline__ FirstLayerCircuitValues vf_eval_first_elem_slow(
    const Interactions<felt_t>& interactions,
    const felt_t* preprocessed,
    const felt_t* main,
    size_t traceHeight,
    size_t j,
    size_t elemIdx,
    ext_t alpha,
    const ext_t* __restrict__ beta) {
    const size_t valStart = interactions.values_ptr[j];
    const size_t valEnd = interactions.values_ptr[j + 1];
    const size_t multStart = interactions.multiplicities_ptr[j];
    const size_t multEnd = interactions.multiplicities_ptr[j + 1];
    const bool isSend = interactions.is_send[j];
    const felt_t multConst = interactions.mult_constants[j];

    ext_t baseDenom = alpha + beta[0] * interactions.arg_indices[j];
    for (size_t k = valStart; k < valEnd; k++) {
        const felt_t vc = interactions.values_constants[k];
        if (vc.val != 0u) {
            baseDenom += beta[k - valStart + 1] * vc;
        }
    }

    ext_t denom0 = baseDenom;
    ext_t denom1 = baseDenom;
    for (size_t k = valStart; k < valEnd; k++) {
        const size_t cwStart = interactions.values_col_weights_ptr[k];
        const size_t cwEnd = interactions.values_col_weights_ptr[k + 1];
        if (cwStart < cwEnd) {
            felt_t acc0 = felt_t::zero();
            felt_t acc1 = felt_t::zero();
            for (size_t l = cwStart; l < cwEnd; l++) {
                const PairCol<felt_t> pc = interactions.values_col_weights[l];
                const felt_t* colBase =
                    (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
                const uint2 pair = __ldg(reinterpret_cast<const uint2*>(colBase) + elemIdx);
                felt_t v0, v1;
                v0.val = pair.x;
                v1.val = pair.y;
                if (pc.weight != kb31_t::one()) {
                    v0 *= pc.weight;
                    v1 *= pc.weight;
                }
                acc0 += v0;
                acc1 += v1;
            }
            const ext_t bk = beta[k - valStart + 1];
            denom0 += bk * acc0;
            denom1 += bk * acc1;
        }
    }

    felt_t mult0 = multConst;
    felt_t mult1 = multConst;
    for (size_t k = multStart; k < multEnd; k++) {
        const PairCol<felt_t> pc = interactions.mult_col_weights[k];
        const felt_t* colBase =
            (pc.is_preprocessed ? preprocessed : main) + pc.column_idx * traceHeight;
        const uint2 pair = __ldg(reinterpret_cast<const uint2*>(colBase) + elemIdx);
        felt_t v0, v1;
        v0.val = pair.x;
        v1.val = pair.y;
        if (pc.weight != kb31_t::one()) {
            v0 *= pc.weight;
            v1 *= pc.weight;
        }
        mult0 += v0;
        mult1 += v1;
    }
    if (!isSend) {
        mult0 = felt_t::zero() - mult0;
        mult1 = felt_t::zero() - mult1;
    }

    FirstLayerCircuitValues out;
    out.numeratorZero = mult0;
    out.numeratorOne = mult1;
    out.denominatorZero = denom0;
    out.denominatorOne = denom1;
    return out;
}

struct VfScaledVal {
    ext_t n0_d0;
    ext_t n1_l;
    ext_t d0;
    ext_t d1;

    static __device__ __forceinline__ VfScaledVal fromCircuit(const CircuitValues& v, ext_t lambda) {
        VfScaledVal s;
        s.n0_d0 = lambda * v.numeratorZero + v.denominatorZero;
        s.n1_l = lambda * v.numeratorOne;
        s.d0 = v.denominatorZero;
        s.d1 = v.denominatorOne;
        return s;
    }

    static __device__ __forceinline__ VfScaledVal
    fromFirst(felt_t mult0, felt_t mult1, const ext_t& denom0, const ext_t& denom1, ext_t lambda) {
        VfScaledVal s;
        s.n0_d0 = lambda * mult0 + denom0;
        s.n1_l = lambda * mult1;
        s.d0 = denom0;
        s.d1 = denom1;
        return s;
    }

    static __device__ __forceinline__ VfScaledVal padding() {
        return VfScaledVal{ext_t::one(), ext_t::zero(), ext_t::one(), ext_t::one()};
    }

    __device__ __forceinline__ VfScaledVal operator+(const VfScaledVal& o) const {
        return VfScaledVal{n0_d0 + o.n0_d0, n1_l + o.n1_l, d0 + o.d0, d1 + o.d1};
    }

    __device__ __forceinline__ ext_t eval(ext_t eqValue) const {
        return eqValue * ext_t::mul_add_pair(n0_d0, d1, n1_l, d0);
    }
};

static __device__ __forceinline__ VfScaledVal vf_shfl_xor_scaled(const VfScaledVal& v, int mask) {
    VfScaledVal out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.n0_d0.value[c].val = __shfl_xor_sync(0xffffffffu, v.n0_d0.value[c].val, mask);
        out.n1_l.value[c].val = __shfl_xor_sync(0xffffffffu, v.n1_l.value[c].val, mask);
        out.d0.value[c].val = __shfl_xor_sync(0xffffffffu, v.d0.value[c].val, mask);
        out.d1.value[c].val = __shfl_xor_sync(0xffffffffu, v.d1.value[c].val, mask);
    }
    return out;
}

static __device__ __forceinline__ ext_t vf_shfl_ext(const ext_t& v, int srcLane) {
    ext_t out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.value[c].val = __shfl_sync(0xffffffffu, v.value[c].val, srcLane);
    }
    return out;
}

static __device__ __forceinline__ ext_t vf_shfl_xor_ext(const ext_t& v, int mask) {
    ext_t out;
#pragma unroll
    for (int c = 0; c < 4; c++) {
        out.value[c].val = __shfl_xor_sync(0xffffffffu, v.value[c].val, mask);
    }
    return out;
}

static __device__ __forceinline__ ext_t vf_reduce_ext_stride4(ext_t v) {
#pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        ext_t o;
#pragma unroll
        for (int c = 0; c < 4; c++) {
            o.value[c].val = __shfl_down_sync(0xffffffffu, v.value[c].val, off);
        }
        v += o;
    }
    return v;
}

static __device__ __forceinline__ void vf_accumulate_two_round_quad_shuffle(
    const VfScaledVal& s,
    const ext_t& e_hi,
    uint32_t sub,
    bool valid,
    ext_t& accA,
    ext_t& accB) {
    const VfScaledVal s_y = s + vf_shfl_xor_scaled(s, 1);
    if (valid) {
        const VfScaledVal& a = (sub == 3u) ? s_y : s;
        accA += a.eval(e_hi);
    }
    auto combine_b_field = [&](const ext_t& f_s, const ext_t& f_sy) -> ext_t {
        const ext_t send = (sub == 1u) ? f_sy : f_s;
        const ext_t peer = vf_shfl_xor_ext(send, 2);
        if (sub == 0u) {
            return f_sy;
        }
        return ((sub == 3u) ? f_sy : f_s) + peer;
    };
    const ext_t b_n0_d0 = combine_b_field(s.n0_d0, s_y.n0_d0);
    const ext_t b_d1 = combine_b_field(s.d1, s_y.d1);
    const ext_t b_n1_l = combine_b_field(s.n1_l, s_y.n1_l);
    const ext_t b_d0 = combine_b_field(s.d0, s_y.d0);
    const ext_t b_prod = ext_t::mul_add_pair(b_n0_d0, b_d1, b_n1_l, b_d0);
    if (valid) {
        accB += e_hi * b_prod;
    }
}

static __device__ __forceinline__ uint32_t
vf_monty_reduce_96(uint32_t lo, uint32_t mid, uint32_t hi) {
    // Valid for hi <= 63 (nVal <= 64 terms, each < 4*P^2 => sum < 63.01 * 2^64).
    // Reduce H = hi * 2^32 + mid mod P into [0, P), then Montgomery-reduce (H_red * 2^32 + lo).
    const uint32_t q1 = (hi << 1) | (mid >> 31);
    uint32_t r1 = (mid & 0x7fffffffu) + q1 * 0x00ffffffu;
    r1 = min(r1, r1 - kb31_t::MOD);
    r1 = min(r1, r1 - kb31_t::MOD);
    const uint32_t red = lo * 0x7effffffu;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(lo), "+r"(r1)
        : "r"(red), "r"(kb31_t::MOD));
    return min(r1, r1 - kb31_t::MOD);
}

static __device__ __forceinline__ CircuitValues vf_compute_folded_elem_fast(
    uint32_t outRow,
    uint32_t nVal,
    uint32_t nMult,
    const ext_t& baseDenom,
    felt_t multConstSigned,
    const felt_t* const s_val_col[VF_MAX_SMEM_VAL_TERMS],
    const ext_t s_val_coeff_w[VF_MAX_SMEM_VAL_TERMS][4],
    const felt_t* const s_mult_col[VF_MAX_SMEM_MULT_TERMS],
    const felt_t s_mult_weight[VF_MAX_SMEM_MULT_TERMS],
    const ext_t s_w[4]) {
    uint32_t d0_lo[4] = {0u, 0u, 0u, 0u};
    uint32_t d0_mid[4] = {0u, 0u, 0u, 0u};
    uint32_t d0_hi[4] = {0u, 0u, 0u, 0u};
    uint32_t d1_lo[4] = {0u, 0u, 0u, 0u};
    uint32_t d1_mid[4] = {0u, 0u, 0u, 0u};
    uint32_t d1_hi[4] = {0u, 0u, 0u, 0u};

    for (uint32_t t = 0u; t < nVal; t++) {
        uint4 lo, hi;
        vf_load_8_felt(s_val_col[t], outRow, lo, hi);
        const ext_t cw0 = s_val_coeff_w[t][0];
        const ext_t cw1 = s_val_coeff_w[t][1];
        const ext_t cw2 = s_val_coeff_w[t][2];
        const ext_t cw3 = s_val_coeff_w[t][3];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            uint64_t s0, s1;
            mul_wide(s0, lo.x, cw0.value[k].val);
            mad_wide(s0, lo.z, cw1.value[k].val, s0);
            mad_wide(s0, hi.x, cw2.value[k].val, s0);
            mad_wide(s0, hi.z, cw3.value[k].val, s0);

            mul_wide(s1, lo.y, cw0.value[k].val);
            mad_wide(s1, lo.w, cw1.value[k].val, s1);
            mad_wide(s1, hi.y, cw2.value[k].val, s1);
            mad_wide(s1, hi.w, cw3.value[k].val, s1);

            asm("add.cc.u32  %0, %0, %3;\n\t"
                "addc.cc.u32 %1, %1, %4;\n\t"
                "addc.u32    %2, %2, 0;\n\t"
                : "+r"(d0_lo[k]), "+r"(d0_mid[k]), "+r"(d0_hi[k])
                : "r"(static_cast<uint32_t>(s0)), "r"(static_cast<uint32_t>(s0 >> 32)));
            asm("add.cc.u32  %0, %0, %3;\n\t"
                "addc.cc.u32 %1, %1, %4;\n\t"
                "addc.u32    %2, %2, 0;\n\t"
                : "+r"(d1_lo[k]), "+r"(d1_mid[k]), "+r"(d1_hi[k])
                : "r"(static_cast<uint32_t>(s1)), "r"(static_cast<uint32_t>(s1 >> 32)));
        }
    }

    CircuitValues out;
#pragma unroll
    for (int k = 0; k < 4; k++) {
        felt_t r0, r1;
        r0.val = vf_monty_reduce_96(d0_lo[k], d0_mid[k], d0_hi[k]);
        r1.val = vf_monty_reduce_96(d1_lo[k], d1_mid[k], d1_hi[k]);
        out.denominatorZero.value[k] = baseDenom.value[k] + r0;
        out.denominatorOne.value[k] = baseDenom.value[k] + r1;
    }

    if (nMult == 0u) {
        out.numeratorZero = ext_t(multConstSigned);
        out.numeratorOne = ext_t(multConstSigned);
        return out;
    }

    felt_t m0[4] = {multConstSigned, multConstSigned, multConstSigned, multConstSigned};
    felt_t m1[4] = {multConstSigned, multConstSigned, multConstSigned, multConstSigned};

    uint32_t m = 0u;
    for (; m + 3u < nMult; m += 4u) {
        uint64_t sm0[4] = {0, 0, 0, 0};
        uint64_t sm1[4] = {0, 0, 0, 0};
#pragma unroll
        for (uint32_t u = 0u; u < 4u; u++) {
            uint4 lo, hi;
            vf_load_8_felt(s_mult_col[m + u], outRow, lo, hi);
            const uint32_t w = s_mult_weight[m + u].val;
            mad_wide(sm0[0], lo.x, w, sm0[0]);
            mad_wide(sm0[1], lo.z, w, sm0[1]);
            mad_wide(sm0[2], hi.x, w, sm0[2]);
            mad_wide(sm0[3], hi.z, w, sm0[3]);
            mad_wide(sm1[0], lo.y, w, sm1[0]);
            mad_wide(sm1[1], lo.w, w, sm1[1]);
            mad_wide(sm1[2], hi.y, w, sm1[2]);
            mad_wide(sm1[3], hi.w, w, sm1[3]);
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            felt_t r0, r1;
            r0.val = vf_monty_reduce_4p2(sm0[q]);
            r1.val = vf_monty_reduce_4p2(sm1[q]);
            m0[q] += r0;
            m1[q] += r1;
        }
    }
    if (m < nMult) {
        uint64_t sm0[4] = {0, 0, 0, 0};
        uint64_t sm1[4] = {0, 0, 0, 0};
        for (; m < nMult; m++) {
            uint4 lo, hi;
            vf_load_8_felt(s_mult_col[m], outRow, lo, hi);
            const uint32_t w = s_mult_weight[m].val;
            mad_wide(sm0[0], lo.x, w, sm0[0]);
            mad_wide(sm0[1], lo.z, w, sm0[1]);
            mad_wide(sm0[2], hi.x, w, sm0[2]);
            mad_wide(sm0[3], hi.z, w, sm0[3]);
            mad_wide(sm1[0], lo.y, w, sm1[0]);
            mad_wide(sm1[1], lo.w, w, sm1[1]);
            mad_wide(sm1[2], hi.y, w, sm1[2]);
            mad_wide(sm1[3], hi.w, w, sm1[3]);
        }
#pragma unroll
        for (int q = 0; q < 4; q++) {
            felt_t r0, r1;
            r0.val = vf_monty_reduce_4p2(sm0[q]);
            r1.val = vf_monty_reduce_4p2(sm1[q]);
            m0[q] += r0;
            m1[q] += r1;
        }
    }

    const ext_t w0 = s_w[0];
    const ext_t w1 = s_w[1];
    const ext_t w2 = s_w[2];
    const ext_t w3 = s_w[3];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        uint64_t acc0, acc1;
        mul_wide(acc0, m0[0].val, w0.value[k].val);
        mad_wide(acc0, m0[1].val, w1.value[k].val, acc0);
        mad_wide(acc0, m0[2].val, w2.value[k].val, acc0);
        mad_wide(acc0, m0[3].val, w3.value[k].val, acc0);

        mul_wide(acc1, m1[0].val, w0.value[k].val);
        mad_wide(acc1, m1[1].val, w1.value[k].val, acc1);
        mad_wide(acc1, m1[2].val, w2.value[k].val, acc1);
        mad_wide(acc1, m1[3].val, w3.value[k].val, acc1);

        out.numeratorZero.value[k].val = vf_monty_reduce_4p2(acc0);
        out.numeratorOne.value[k].val = vf_monty_reduce_4p2(acc1);
    }
    return out;
}

static __device__ __forceinline__ CircuitValues vf_compute_folded_elem_slow(
    const VirtualFirstChipDesc<felt_t>& desc,
    size_t j,
    uint32_t outRow,
    ext_t alpha,
    const ext_t* __restrict__ beta,
    const ext_t s_w[4]) {
    CircuitValues out;
    out.numeratorZero = ext_t::zero();
    out.numeratorOne = ext_t::zero();
    out.denominatorZero = ext_t::zero();
    out.denominatorOne = ext_t::zero();
    const size_t baseElem = static_cast<size_t>(outRow) << 2;
#pragma unroll
    for (uint32_t q = 0u; q < 4u; q++) {
        const FirstLayerCircuitValues f = vf_eval_first_elem_slow(
            desc.interactions,
            desc.preprocessed,
            desc.main,
            desc.trace_height,
            j,
            baseElem + q,
            alpha,
            beta);
        const ext_t wq = s_w[q];
        out.numeratorZero += wq * f.numeratorZero;
        out.numeratorOne += wq * f.numeratorOne;
        out.denominatorZero += wq * f.denominatorZero;
        out.denominatorOne += wq * f.denominatorOne;
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// Kernel 1: Two-round lookahead directly on virtual FirstLayer from L2 traces
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 3) void logupGkrTwoRoundSumVirtualFirstLayerEqSmem(
    ext_t* __restrict__ result,
    const VirtualFirstChipDesc<felt_t>* __restrict__ descs,
    uint32_t numChips,
    uint32_t totalTiles,
    uint32_t* __restrict__ workCounter,
    ext_t alpha,
    const ext_t* __restrict__ beta,
    const ext_t* __restrict__ row_pt_ptr,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t* __restrict__ lambda_ptr) {

    constexpr uint32_t EMPTY_COL = ~0u;
    constexpr uint32_t MAX_CHUNK = 16u;

    __shared__ ext_t s_eq_lo[256];
    __shared__ ext_t s_eq_mid[256];
    __shared__ ext_t s_eq_hi[64];
    __shared__ ext_t s_red[9][8];
    __shared__ ext_t s_tot[9];

    __shared__ const felt_t* s_val_col[VF_MAX_SMEM_VAL_TERMS];
    __shared__ ext_t s_val_coeff[VF_MAX_SMEM_VAL_TERMS];
    __shared__ const felt_t* s_mult_col[VF_MAX_SMEM_MULT_TERMS];
    __shared__ felt_t s_mult_weight[VF_MAX_SMEM_MULT_TERMS];
    __shared__ ext_t s_base_denom;
    __shared__ felt_t s_mult_const_signed;
    __shared__ uint32_t s_n_val;
    __shared__ uint32_t s_n_mult;
    __shared__ uint32_t s_use_fast;
    __shared__ uint32_t s_chunk_start;

    const uint32_t tid = threadIdx.x;
    build_eq_smem_tables(row_pt_ptr, eq_m, s_eq_lo, s_eq_mid, s_eq_hi, tid);
    const ext_t lambda = ext_t::load(lambda_ptr, 0);

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t sub = lane & 3u;
    const int quadHead = static_cast<int>(lane & ~3u);

    if (tid < 9u) {
        s_tot[tid] = ext_t::zero();
    }

    ext_t accA = ext_t::zero();
    ext_t accB = ext_t::zero();
    ext_t accEq = ext_t::zero();

    auto flush_acc = [&](uint32_t col) {
        if (col == EMPTY_COL) {
            return;
        }
        const ext_t wa = vf_reduce_ext_stride4(accA);
        const ext_t wb = vf_reduce_ext_stride4(accB);
        const ext_t we = vf_reduce_ext_stride4(accEq);
        accA = ext_t::zero();
        accB = ext_t::zero();
        accEq = ext_t::zero();
        if (lane == 0u) {
            s_red[0][warp] = wa;
            s_red[2][warp] = wb;
            s_red[8][warp] = we;
        } else if (lane == 1u) {
            s_red[1][warp] = wa;
            s_red[6][warp] = wb;
        } else if (lane == 2u) {
            s_red[3][warp] = wa;
            s_red[5][warp] = wb;
        } else if (lane == 3u) {
            s_red[4][warp] = wa;
            s_red[7][warp] = wb;
        }
        __syncthreads();
        if (tid < 9u) {
            const ext_t scale = ext_t::load(eqInteraction, col);
            ext_t bsum = s_red[tid][0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                bsum += s_red[tid][w];
            }
            s_tot[tid] += bsum * scale;
        }
        __syncthreads();
    };

    const uint32_t chunk = max(1u, min(MAX_CHUNK, totalTiles / (gridDim.x * 8u)));

    uint32_t c = 0u;
    VirtualFirstChipDesc<felt_t> desc = descs[0];
    uint32_t curCol = EMPTY_COL;
    uint32_t nVal = 0u;
    uint32_t nMult = 0u;
    bool useFast = true;
    ext_t baseDenom = ext_t::zero();
    felt_t multConstSigned = felt_t::zero();

    while (true) {
        if (tid == 0u) {
            s_chunk_start = atomicAdd(workCounter, chunk);
        }
        __syncthreads();
        const uint32_t tileStart = s_chunk_start;
        if (tileStart >= totalTiles) {
            break;
        }
        const uint32_t tileEnd = min(tileStart + chunk, totalTiles);

        if (c + 1u < numChips && tileStart >= descs[c + 1u].first_tile) {
            c = find_chip_for_tile(descs, numChips, tileStart);
            desc = descs[c];
        }
        const uint32_t localTile = tileStart - desc.first_tile;
        uint32_t j, tx, txBase, txEnd;
        vf_decode_grouped_tile(desc, localTile, chunk, j, tx, txBase, txEnd);

        for (uint32_t t = tileStart; t < tileEnd; t++) {
            const uint32_t colIdx = static_cast<uint32_t>(desc.interaction_offset) + j;
            if (colIdx != curCol) {
                flush_acc(curCol);
                curCol = colIdx;
                if (desc.is_padding == 0u) {
                    if (tid == 0u) {
                        const Interactions<felt_t>& inter = desc.interactions;
                        const size_t valStart = inter.values_ptr[j];
                        const size_t valEnd = inter.values_ptr[j + 1];
                        const size_t multStart = inter.multiplicities_ptr[j];
                        const size_t multEnd = inter.multiplicities_ptr[j + 1];
                        const bool isSend = inter.is_send[j];
                        const felt_t mc = inter.mult_constants[j];
                        const size_t totalValTerms = (valStart < valEnd)
                            ? (inter.values_col_weights_ptr[valEnd] -
                               inter.values_col_weights_ptr[valStart])
                            : 0u;
                        const size_t numMultTerms = multEnd - multStart;
                        const bool fast = (totalValTerms <= VF_MAX_SMEM_VAL_TERMS) &&
                            (numMultTerms <= VF_MAX_SMEM_MULT_TERMS);
                        s_n_val = static_cast<uint32_t>(totalValTerms);
                        s_n_mult = static_cast<uint32_t>(numMultTerms);
                        s_use_fast = fast ? 1u : 0u;
                        s_mult_const_signed = isSend ? mc : (felt_t::zero() - mc);
                        if (fast) {
                            ext_t bd = alpha + beta[0] * inter.arg_indices[j];
                            uint32_t out_t = 0u;
                            for (size_t k = valStart; k < valEnd; k++) {
                                const ext_t bk = beta[k - valStart + 1];
                                const felt_t vc = inter.values_constants[k];
                                if (vc.val != 0u) {
                                    bd += bk * vc;
                                }
                                const size_t cwStart = inter.values_col_weights_ptr[k];
                                const size_t cwEnd = inter.values_col_weights_ptr[k + 1];
                                for (size_t l = cwStart; l < cwEnd; l++) {
                                    const PairCol<felt_t> pc = inter.values_col_weights[l];
                                    s_val_col[out_t] =
                                        (pc.is_preprocessed ? desc.preprocessed : desc.main) +
                                        pc.column_idx * desc.trace_height;
                                    s_val_coeff[out_t] =
                                        (pc.weight == kb31_t::one()) ? bk : (bk * pc.weight);
                                    out_t++;
                                }
                            }
                            s_base_denom = bd;
                            for (size_t m = 0u; m < numMultTerms; m++) {
                                const PairCol<felt_t> pc = inter.mult_col_weights[multStart + m];
                                s_mult_col[m] =
                                    (pc.is_preprocessed ? desc.preprocessed : desc.main) +
                                    pc.column_idx * desc.trace_height;
                                s_mult_weight[m] =
                                    isSend ? pc.weight : (felt_t::zero() - pc.weight);
                            }
                        }
                    }
                    __syncthreads();
                    nVal = s_n_val;
                    nMult = s_n_mult;
                    useFast = (s_use_fast != 0u);
                    baseDenom = s_base_denom;
                    multConstSigned = s_mult_const_signed;
                }
            }

            const uint32_t i = (tx << 8) + tid;
            const bool valid = (i < desc.out_total_elems);

            VfScaledVal s{};
            ext_t e_hi = ext_t::zero();
            if (valid) {
                if (desc.is_padding != 0u) {
                    s = VfScaledVal::padding();
                } else if (useFast) {
                    ext_t denom0 = baseDenom;
                    ext_t denom1 = baseDenom;
                    uint32_t vt = 0u;
                    for (; vt + 3u < nVal; vt += 4u) {
                        uint64_t a0[4] = {0, 0, 0, 0};
                        uint64_t a1[4] = {0, 0, 0, 0};
#pragma unroll
                        for (uint32_t u = 0u; u < 4u; u++) {
                            const uint2 pair =
                                __ldg(reinterpret_cast<const uint2*>(s_val_col[vt + u]) + i);
                            const ext_t cCoeff = s_val_coeff[vt + u];
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const uint32_t ck = cCoeff.value[k].val;
                                mad_wide(a0[k], pair.x, ck, a0[k]);
                                mad_wide(a1[k], pair.y, ck, a1[k]);
                            }
                        }
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            felt_t r0, r1;
                            r0.val = vf_monty_reduce_4p2(a0[k]);
                            r1.val = vf_monty_reduce_4p2(a1[k]);
                            denom0.value[k] += r0;
                            denom1.value[k] += r1;
                        }
                    }
                    if (vt < nVal) {
                        uint64_t a0[4] = {0, 0, 0, 0};
                        uint64_t a1[4] = {0, 0, 0, 0};
                        for (; vt < nVal; vt++) {
                            const uint2 pair =
                                __ldg(reinterpret_cast<const uint2*>(s_val_col[vt]) + i);
                            const ext_t cCoeff = s_val_coeff[vt];
#pragma unroll
                            for (int k = 0; k < 4; k++) {
                                const uint32_t ck = cCoeff.value[k].val;
                                mad_wide(a0[k], pair.x, ck, a0[k]);
                                mad_wide(a1[k], pair.y, ck, a1[k]);
                            }
                        }
#pragma unroll
                        for (int k = 0; k < 4; k++) {
                            felt_t r0, r1;
                            r0.val = vf_monty_reduce_4p2(a0[k]);
                            r1.val = vf_monty_reduce_4p2(a1[k]);
                            denom0.value[k] += r0;
                            denom1.value[k] += r1;
                        }
                    }

                    felt_t mult0 = multConstSigned;
                    felt_t mult1 = multConstSigned;
                    if (nMult > 0u) {
                        uint32_t m = 0u;
                        for (; m + 3u < nMult; m += 4u) {
                            uint64_t s0 = 0, s1 = 0;
#pragma unroll
                            for (uint32_t u = 0u; u < 4u; u++) {
                                const uint2 pair =
                                    __ldg(reinterpret_cast<const uint2*>(s_mult_col[m + u]) + i);
                                const uint32_t w = s_mult_weight[m + u].val;
                                mad_wide(s0, pair.x, w, s0);
                                mad_wide(s1, pair.y, w, s1);
                            }
                            felt_t r0, r1;
                            r0.val = vf_monty_reduce_4p2(s0);
                            r1.val = vf_monty_reduce_4p2(s1);
                            mult0 += r0;
                            mult1 += r1;
                        }
                        if (m < nMult) {
                            uint64_t s0 = 0, s1 = 0;
                            for (; m < nMult; m++) {
                                const uint2 pair =
                                    __ldg(reinterpret_cast<const uint2*>(s_mult_col[m]) + i);
                                const uint32_t w = s_mult_weight[m].val;
                                mad_wide(s0, pair.x, w, s0);
                                mad_wide(s1, pair.y, w, s1);
                            }
                            felt_t r0, r1;
                            r0.val = vf_monty_reduce_4p2(s0);
                            r1.val = vf_monty_reduce_4p2(s1);
                            mult0 += r0;
                            mult1 += r1;
                        }
                    }
                    s = VfScaledVal::fromFirst(mult0, mult1, denom0, denom1, lambda);
                } else {
                    const FirstLayerCircuitValues f = vf_eval_first_elem_slow(
                        desc.interactions,
                        desc.preprocessed,
                        desc.main,
                        desc.trace_height,
                        j,
                        i,
                        alpha,
                        beta);
                    s = VfScaledVal::fromFirst(
                        f.numeratorZero, f.numeratorOne, f.denominatorZero, f.denominatorOne, lambda);
                }

                if (sub == 0u) {
                    const uint32_t r = i >> 2;
                    e_hi = eval_eq_smem(r, eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                    accEq += e_hi;
                }
            }
            e_hi = vf_shfl_ext(e_hi, quadHead);
            vf_accumulate_two_round_quad_shuffle(s, e_hi, sub, valid, accA, accB);

            if (t + 1u < tileEnd) {
                vf_step_grouped_tile(descs, chunk, c, desc, j, tx, txBase, txEnd);
            }
        }
    }

    flush_acc(curCol);

    if (tid < 9u) {
        ext_t::store(result, tid * gridDim.x + blockIdx.x, s_tot[tid]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Virtual 2-round fold (d -> d-2) + 2-round lookahead (d-2 -> d-4)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void
logupGkrTwoRoundFixAndTwoRoundSumVirtualFirstLayerDevAlphaEqSmem(
    ext_t* __restrict__ result,
    const VirtualFirstChipDesc<felt_t>* __restrict__ descs,
    uint32_t numChips,
    uint32_t totalTiles,
    uint32_t* __restrict__ workCounter,
    ext_t alpha,
    const ext_t* __restrict__ beta,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ alpha1_ptr,
    const ext_t* __restrict__ alpha2_ptr,
    const ext_t* __restrict__ row_pt_ptr,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t* __restrict__ lambda_ptr) {

    constexpr uint32_t EMPTY_COL = ~0u;
    constexpr uint32_t MAX_CHUNK = 8u;

    __shared__ ext_t s_eq_lo[256];
    __shared__ ext_t s_eq_mid[256];
    __shared__ ext_t s_eq_hi[64];
    __shared__ ext_t s_red[9][8];
    __shared__ ext_t s_tot[9];
    __shared__ ext_t s_w[4];

    __shared__ const felt_t* s_val_col[VF_MAX_SMEM_VAL_TERMS];
    __shared__ ext_t s_val_coeff_w[VF_MAX_SMEM_VAL_TERMS][4];
    __shared__ const felt_t* s_mult_col[VF_MAX_SMEM_MULT_TERMS];
    __shared__ felt_t s_mult_weight[VF_MAX_SMEM_MULT_TERMS];
    __shared__ ext_t s_base_denom;
    __shared__ felt_t s_mult_const_signed;
    __shared__ uint32_t s_n_val;
    __shared__ uint32_t s_n_mult;
    __shared__ uint32_t s_use_fast;
    __shared__ uint32_t s_chunk_start;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const ext_t a1 = ext_t::load(alpha1_ptr, 0);
        const ext_t a2 = ext_t::load(alpha2_ptr, 0);
        vf_init_two_round_weights(s_w, a1, a2);
    }
    build_eq_smem_tables(row_pt_ptr, eq_m, s_eq_lo, s_eq_mid, s_eq_hi, tid);
    const ext_t lambda = ext_t::load(lambda_ptr, 0);

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    const uint32_t sub = lane & 3u;
    const int quadHead = static_cast<int>(lane & ~3u);

    if (tid < 9u) {
        s_tot[tid] = ext_t::zero();
    }

    ext_t accA = ext_t::zero();
    ext_t accB = ext_t::zero();
    ext_t accEq = ext_t::zero();

    auto flush_acc = [&](uint32_t col) {
        if (col == EMPTY_COL) {
            return;
        }
        const ext_t wa = vf_reduce_ext_stride4(accA);
        const ext_t wb = vf_reduce_ext_stride4(accB);
        const ext_t we = vf_reduce_ext_stride4(accEq);
        accA = ext_t::zero();
        accB = ext_t::zero();
        accEq = ext_t::zero();
        if (lane == 0u) {
            s_red[0][warp] = wa;
            s_red[2][warp] = wb;
            s_red[8][warp] = we;
        } else if (lane == 1u) {
            s_red[1][warp] = wa;
            s_red[6][warp] = wb;
        } else if (lane == 2u) {
            s_red[3][warp] = wa;
            s_red[5][warp] = wb;
        } else if (lane == 3u) {
            s_red[4][warp] = wa;
            s_red[7][warp] = wb;
        }
        __syncthreads();
        if (tid < 9u) {
            const ext_t scale = ext_t::load(eqInteraction, col);
            ext_t bsum = s_red[tid][0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                bsum += s_red[tid][w];
            }
            s_tot[tid] += bsum * scale;
        }
        __syncthreads();
    };

    const uint32_t chunk = max(1u, min(MAX_CHUNK, totalTiles / (gridDim.x * 8u)));

    uint32_t c = 0u;
    VirtualFirstChipDesc<felt_t> desc = descs[0];
    uint32_t curCol = EMPTY_COL;
    uint32_t curOutStartElems = 0u;
    uint32_t curRealOutElems = 0u;
    uint32_t nVal = 0u;
    uint32_t nMult = 0u;
    bool useFast = true;
    ext_t baseDenom = ext_t::zero();
    felt_t multConstSigned = felt_t::zero();

    while (true) {
        if (tid == 0u) {
            s_chunk_start = atomicAdd(workCounter, chunk);
        }
        __syncthreads();
        const uint32_t tileStart = s_chunk_start;
        if (tileStart >= totalTiles) {
            break;
        }
        const uint32_t tileEnd = min(tileStart + chunk, totalTiles);

        if (c + 1u < numChips && tileStart >= descs[c + 1u].first_tile) {
            c = find_chip_for_tile(descs, numChips, tileStart);
            desc = descs[c];
        }
        const uint32_t localTile = tileStart - desc.first_tile;
        uint32_t j, tx, txBase, txEnd;
        vf_decode_grouped_tile(desc, localTile, chunk, j, tx, txBase, txEnd);

        for (uint32_t t = tileStart; t < tileEnd; t++) {
            const uint32_t colIdx = static_cast<uint32_t>(desc.interaction_offset) + j;
            if (colIdx != curCol) {
                flush_acc(curCol);
                curCol = colIdx;
                curOutStartElems = outputJaggedMle.startIndices[colIdx] << 1;
                curRealOutElems =
                    (desc.is_padding != 0u) ? 0u : static_cast<uint32_t>(desc.trace_height >> 3);
                if (desc.is_padding == 0u) {
                    if (tid == 0u) {
                        const Interactions<felt_t>& inter = desc.interactions;
                        const size_t valStart = inter.values_ptr[j];
                        const size_t valEnd = inter.values_ptr[j + 1];
                        const size_t multStart = inter.multiplicities_ptr[j];
                        const size_t multEnd = inter.multiplicities_ptr[j + 1];
                        const bool isSend = inter.is_send[j];
                        const felt_t mc = inter.mult_constants[j];
                        const size_t totalValTerms = (valStart < valEnd)
                            ? (inter.values_col_weights_ptr[valEnd] -
                               inter.values_col_weights_ptr[valStart])
                            : 0u;
                        const size_t numMultTerms = multEnd - multStart;
                        const bool fast = (totalValTerms <= VF_MAX_SMEM_VAL_TERMS) &&
                            (numMultTerms <= VF_MAX_SMEM_MULT_TERMS);
                        s_n_val = static_cast<uint32_t>(totalValTerms);
                        s_n_mult = static_cast<uint32_t>(numMultTerms);
                        s_use_fast = fast ? 1u : 0u;
                        s_mult_const_signed = isSend ? mc : (felt_t::zero() - mc);
                        if (fast) {
                            ext_t bd = alpha + beta[0] * inter.arg_indices[j];
                            uint32_t out_t = 0u;
                            for (size_t k = valStart; k < valEnd; k++) {
                                const ext_t bk = beta[k - valStart + 1];
                                const felt_t vc = inter.values_constants[k];
                                if (vc.val != 0u) {
                                    bd += bk * vc;
                                }
                                const size_t cwStart = inter.values_col_weights_ptr[k];
                                const size_t cwEnd = inter.values_col_weights_ptr[k + 1];
                                for (size_t l = cwStart; l < cwEnd; l++) {
                                    const PairCol<felt_t> pc = inter.values_col_weights[l];
                                    s_val_col[out_t] =
                                        (pc.is_preprocessed ? desc.preprocessed : desc.main) +
                                        pc.column_idx * desc.trace_height;
                                    s_val_coeff_w[out_t][0] =
                                        (pc.weight == kb31_t::one()) ? bk : (bk * pc.weight);
                                    out_t++;
                                }
                            }
                            s_base_denom = bd;
                            for (size_t m = 0u; m < numMultTerms; m++) {
                                const PairCol<felt_t> pc = inter.mult_col_weights[multStart + m];
                                s_mult_col[m] =
                                    (pc.is_preprocessed ? desc.preprocessed : desc.main) +
                                    pc.column_idx * desc.trace_height;
                                s_mult_weight[m] =
                                    isSend ? pc.weight : (felt_t::zero() - pc.weight);
                            }
                        }
                    }
                    __syncthreads();
                    nVal = s_n_val;
                    nMult = s_n_mult;
                    useFast = (s_use_fast != 0u);
                    baseDenom = s_base_denom;
                    multConstSigned = s_mult_const_signed;
                    if (useFast && tid < nVal) {
                        const ext_t coeff = s_val_coeff_w[tid][0];
                        s_val_coeff_w[tid][0] = coeff * s_w[0];
                        s_val_coeff_w[tid][1] = coeff * s_w[1];
                        s_val_coeff_w[tid][2] = coeff * s_w[2];
                        s_val_coeff_w[tid][3] = coeff * s_w[3];
                    }
                    __syncthreads();
                }
            }

            const uint32_t outRow = (tx << 8) + tid;
            const bool valid = (outRow < desc.out_total_elems);

            VfScaledVal s{};
            ext_t e_hi = ext_t::zero();
            if (valid) {
                CircuitValues myVal;
                if (outRow >= curRealOutElems) {
                    myVal = CircuitValues::paddingValues();
                } else if (useFast) {
                    myVal = vf_compute_folded_elem_fast(
                        outRow,
                        nVal,
                        nMult,
                        baseDenom,
                        multConstSigned,
                        s_val_col,
                        s_val_coeff_w,
                        s_mult_col,
                        s_mult_weight,
                        s_w);
                } else {
                    myVal = vf_compute_folded_elem_slow(desc, j, outRow, alpha, beta, s_w);
                }

                myVal.store(
                    outputJaggedMle.denseData.layer,
                    curOutStartElems + outRow,
                    outputJaggedMle.denseData.height);
                s = VfScaledVal::fromCircuit(myVal, lambda);

                if (sub == 0u) {
                    const uint32_t r = outRow >> 2;
                    e_hi = eval_eq_smem(r, eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                    accEq += e_hi;
                }
            }
            e_hi = vf_shfl_ext(e_hi, quadHead);
            vf_accumulate_two_round_quad_shuffle(s, e_hi, sub, valid, accA, accB);

            if (t + 1u < tileEnd) {
                vf_step_grouped_tile(descs, chunk, c, desc, j, tx, txBase, txEnd);
            }
        }
    }

    flush_acc(curCol);

    if (tid < 9u) {
        ext_t::store(result, tid * gridDim.x + blockIdx.x, s_tot[tid]);
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: Virtual 2-round fold (d -> d-2) + 1-round lookahead (d-2 -> d-3)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256, 2) void
logupGkrTwoRoundFixAndSumVirtualFirstLayerDevAlphaEqSmem(
    ext_t* __restrict__ univariate_result,
    const VirtualFirstChipDesc<felt_t>* __restrict__ descs,
    uint32_t numChips,
    uint32_t totalTiles,
    uint32_t* __restrict__ workCounter,
    ext_t alpha,
    const ext_t* __restrict__ beta,
    JaggedMle<JaggedGkrLayer> outputJaggedMle,
    const ext_t* __restrict__ alpha1_ptr,
    const ext_t* __restrict__ alpha2_ptr,
    const ext_t* __restrict__ row_pt_ptr,
    uint32_t eq_m,
    const ext_t* __restrict__ eqInteraction,
    const ext_t* __restrict__ lambda_ptr) {

    constexpr uint32_t EMPTY_COL = ~0u;
    constexpr uint32_t MAX_CHUNK = 8u;

    __shared__ ext_t s_eq_lo[256];
    __shared__ ext_t s_eq_mid[256];
    __shared__ ext_t s_eq_hi[64];
    __shared__ ext_t s_red[3][8];
    __shared__ ext_t s_tot[3];
    __shared__ ext_t s_w[4];

    __shared__ const felt_t* s_val_col[VF_MAX_SMEM_VAL_TERMS];
    __shared__ ext_t s_val_coeff_w[VF_MAX_SMEM_VAL_TERMS][4];
    __shared__ const felt_t* s_mult_col[VF_MAX_SMEM_MULT_TERMS];
    __shared__ felt_t s_mult_weight[VF_MAX_SMEM_MULT_TERMS];
    __shared__ ext_t s_base_denom;
    __shared__ felt_t s_mult_const_signed;
    __shared__ uint32_t s_n_val;
    __shared__ uint32_t s_n_mult;
    __shared__ uint32_t s_use_fast;
    __shared__ uint32_t s_chunk_start;

    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        const ext_t a1 = ext_t::load(alpha1_ptr, 0);
        const ext_t a2 = ext_t::load(alpha2_ptr, 0);
        vf_init_two_round_weights(s_w, a1, a2);
    }
    build_eq_smem_tables(row_pt_ptr, eq_m, s_eq_lo, s_eq_mid, s_eq_hi, tid);
    const ext_t lambda = ext_t::load(lambda_ptr, 0);

    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;
    auto block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);

    if (tid < 3u) {
        s_tot[tid] = ext_t::zero();
    }

    ext_t evalZero = ext_t::zero();
    ext_t evalHalf = ext_t::zero();
    ext_t eqSum = ext_t::zero();

    auto flush_acc = [&](uint32_t col) {
        if (col == EMPTY_COL) {
            return;
        }
        const ext_t wz = cg::reduce(tile, evalZero, cg::plus<ext_t>());
        const ext_t wh = cg::reduce(tile, evalHalf, cg::plus<ext_t>());
        const ext_t we = cg::reduce(tile, eqSum, cg::plus<ext_t>());
        evalZero = ext_t::zero();
        evalHalf = ext_t::zero();
        eqSum = ext_t::zero();
        if (lane == 0u) {
            s_red[0][warp] = wz;
            s_red[1][warp] = wh;
            s_red[2][warp] = we;
        }
        __syncthreads();
        if (tid < 3u) {
            const ext_t scale = ext_t::load(eqInteraction, col);
            ext_t bsum = s_red[tid][0];
#pragma unroll
            for (int w = 1; w < 8; w++) {
                bsum += s_red[tid][w];
            }
            s_tot[tid] += bsum * scale;
        }
        __syncthreads();
    };

    const uint32_t chunk = max(1u, min(MAX_CHUNK, totalTiles / (gridDim.x * 8u)));

    uint32_t c = 0u;
    VirtualFirstChipDesc<felt_t> desc = descs[0];
    uint32_t curCol = EMPTY_COL;
    uint32_t curOutStartElems = 0u;
    uint32_t curRealOutElems = 0u;
    uint32_t nVal = 0u;
    uint32_t nMult = 0u;
    bool useFast = true;
    ext_t baseDenom = ext_t::zero();
    felt_t multConstSigned = felt_t::zero();

    while (true) {
        if (tid == 0u) {
            s_chunk_start = atomicAdd(workCounter, chunk);
        }
        __syncthreads();
        const uint32_t tileStart = s_chunk_start;
        if (tileStart >= totalTiles) {
            break;
        }
        const uint32_t tileEnd = min(tileStart + chunk, totalTiles);

        if (c + 1u < numChips && tileStart >= descs[c + 1u].first_tile) {
            c = find_chip_for_tile(descs, numChips, tileStart);
            desc = descs[c];
        }
        const uint32_t localTile = tileStart - desc.first_tile;
        uint32_t j, tx, txBase, txEnd;
        vf_decode_grouped_tile(desc, localTile, chunk, j, tx, txBase, txEnd);

        for (uint32_t t = tileStart; t < tileEnd; t++) {
            const uint32_t colIdx = static_cast<uint32_t>(desc.interaction_offset) + j;
            if (colIdx != curCol) {
                flush_acc(curCol);
                curCol = colIdx;
                curOutStartElems = outputJaggedMle.startIndices[colIdx] << 1;
                curRealOutElems =
                    (desc.is_padding != 0u) ? 0u : static_cast<uint32_t>(desc.trace_height >> 3);
                if (desc.is_padding == 0u) {
                    if (tid == 0u) {
                        const Interactions<felt_t>& inter = desc.interactions;
                        const size_t valStart = inter.values_ptr[j];
                        const size_t valEnd = inter.values_ptr[j + 1];
                        const size_t multStart = inter.multiplicities_ptr[j];
                        const size_t multEnd = inter.multiplicities_ptr[j + 1];
                        const bool isSend = inter.is_send[j];
                        const felt_t mc = inter.mult_constants[j];
                        const size_t totalValTerms = (valStart < valEnd)
                            ? (inter.values_col_weights_ptr[valEnd] -
                               inter.values_col_weights_ptr[valStart])
                            : 0u;
                        const size_t numMultTerms = multEnd - multStart;
                        const bool fast = (totalValTerms <= VF_MAX_SMEM_VAL_TERMS) &&
                            (numMultTerms <= VF_MAX_SMEM_MULT_TERMS);
                        s_n_val = static_cast<uint32_t>(totalValTerms);
                        s_n_mult = static_cast<uint32_t>(numMultTerms);
                        s_use_fast = fast ? 1u : 0u;
                        s_mult_const_signed = isSend ? mc : (felt_t::zero() - mc);
                        if (fast) {
                            ext_t bd = alpha + beta[0] * inter.arg_indices[j];
                            uint32_t out_t = 0u;
                            for (size_t k = valStart; k < valEnd; k++) {
                                const ext_t bk = beta[k - valStart + 1];
                                const felt_t vc = inter.values_constants[k];
                                if (vc.val != 0u) {
                                    bd += bk * vc;
                                }
                                const size_t cwStart = inter.values_col_weights_ptr[k];
                                const size_t cwEnd = inter.values_col_weights_ptr[k + 1];
                                for (size_t l = cwStart; l < cwEnd; l++) {
                                    const PairCol<felt_t> pc = inter.values_col_weights[l];
                                    s_val_col[out_t] =
                                        (pc.is_preprocessed ? desc.preprocessed : desc.main) +
                                        pc.column_idx * desc.trace_height;
                                    s_val_coeff_w[out_t][0] =
                                        (pc.weight == kb31_t::one()) ? bk : (bk * pc.weight);
                                    out_t++;
                                }
                            }
                            s_base_denom = bd;
                            for (size_t m = 0u; m < numMultTerms; m++) {
                                const PairCol<felt_t> pc = inter.mult_col_weights[multStart + m];
                                s_mult_col[m] =
                                    (pc.is_preprocessed ? desc.preprocessed : desc.main) +
                                    pc.column_idx * desc.trace_height;
                                s_mult_weight[m] =
                                    isSend ? pc.weight : (felt_t::zero() - pc.weight);
                            }
                        }
                    }
                    __syncthreads();
                    nVal = s_n_val;
                    nMult = s_n_mult;
                    useFast = (s_use_fast != 0u);
                    baseDenom = s_base_denom;
                    multConstSigned = s_mult_const_signed;
                    if (useFast && tid < nVal) {
                        const ext_t coeff = s_val_coeff_w[tid][0];
                        s_val_coeff_w[tid][0] = coeff * s_w[0];
                        s_val_coeff_w[tid][1] = coeff * s_w[1];
                        s_val_coeff_w[tid][2] = coeff * s_w[2];
                        s_val_coeff_w[tid][3] = coeff * s_w[3];
                    }
                    __syncthreads();
                }
            }

            const uint32_t outRow = (tx << 8) + tid;
            const bool valid = (outRow < desc.out_total_elems);

            CircuitValues myVal = CircuitValues::paddingValues();
            if (valid) {
                if (outRow < curRealOutElems) {
                    if (useFast) {
                        myVal = vf_compute_folded_elem_fast(
                            outRow,
                            nVal,
                            nMult,
                            baseDenom,
                            multConstSigned,
                            s_val_col,
                            s_val_coeff_w,
                            s_mult_col,
                            s_mult_weight,
                            s_w);
                    } else {
                        myVal = vf_compute_folded_elem_slow(desc, j, outRow, alpha, beta, s_w);
                    }
                }
                myVal.store(
                    outputJaggedMle.denseData.layer,
                    curOutStartElems + outRow,
                    outputJaggedMle.denseData.height);
            }

            const VfScaledVal s0 = VfScaledVal::fromCircuit(myVal, lambda);
            const VfScaledVal s1 = vf_shfl_xor_scaled(s0, 1);

            if (valid && ((lane & 1u) == 0u)) {
                const ext_t eqValueHalf =
                    eval_eq_smem(outRow >> 1, eq_m, s_eq_lo, s_eq_mid, s_eq_hi);
                eqSum += eqValueHalf;
                evalZero += s0.eval(eqValueHalf);
                evalHalf += (s0 + s1).eval(eqValueHalf);
            }

            if (t + 1u < tileEnd) {
                vf_step_grouped_tile(descs, chunk, c, desc, j, tx, txBase, txEnd);
            }
        }
    }

    flush_acc(curCol);

    if (tid < 3u) {
        ext_t::store(univariate_result, tid * gridDim.x + blockIdx.x, s_tot[tid]);
    }
}

extern "C" void* logup_gkr_two_round_sum_virtual_first_layer_eq_smem() {
    return (void*)logupGkrTwoRoundSumVirtualFirstLayerEqSmem;
}

extern "C" void* logup_gkr_two_round_fix_and_two_round_sum_virtual_first_layer_dev_alpha_eq_smem() {
    return (void*)logupGkrTwoRoundFixAndTwoRoundSumVirtualFirstLayerDevAlphaEqSmem;
}

extern "C" void* logup_gkr_two_round_fix_and_sum_virtual_first_layer_dev_alpha_eq_smem() {
    return (void*)logupGkrTwoRoundFixAndSumVirtualFirstLayerDevAlphaEqSmem;
}
