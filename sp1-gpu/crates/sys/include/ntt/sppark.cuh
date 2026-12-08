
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
    uint32_t r[2048]; // omega_4096^k for k = 0..2047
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
    for (int k = 0; k < 2048; k++) {
        tbl.r[k] = to_mont_c(cur);
        cur = mul_canon(cur, g12);
    }
    return tbl;
}

// Placed in __device__ (global read-only / L1-cached via __ldg) rather than __constant__
// because warp lanes index distinct twiddle entries (which serializes 32-way in constant cache).
__device__ const FwdTwiddleTable KB31_FWD_TWIDDLES = make_fwd_twiddles();
__device__ const Root4096Table KB31_ROOT4096 = make_root4096();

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
    idx12 &= 4095u;
    fr_t v;
    v.val = __ldg(&KB31_ROOT4096.r[idx12 & 2047u]);
    if (idx12 & 2048u) {
        v.val = v.val == 0u ? 0u : (fr_t::MOD - v.val);
    }
    return v;
}

// Pass 1 of 2-pass batched zero-padded coset DIF NTT (natural input -> bit-reversed output).
// Reads only the N non-zero inputs once, applies optional coset shift, exploits zero-padding
// to split the R1-stage column NTT into B = 2^lg_blowup independent P_nz-point DIF NTTs,
// multiplies by between-pass twiddles omega_M^{q * bitrev(u, R1)}, and writes coalesced
// TILE_Q = 8-element (32-byte L2 sector) segments to d_out.
// Must be launched with blockDim.x == 256, gridDim.x == (1 << R2) / 8, gridDim.y == poly_count,
// shared_mem == P_nz * 9 * sizeof(fr_t).
template <uint32_t COUNT>
__global__ void zeroPaddedCosetNttPass1(
    fr_t* __restrict__ d_out,
    const fr_t* __restrict__ d_in,
    uint32_t lg_ext,
    uint32_t lg_blowup,
    uint32_t R1,
    uint32_t R2,
    bool perform_shift,
    fr_t shift_arg) {
    constexpr uint32_t TILE_Q = 8u;
    constexpr uint32_t STRIDE_Q = 9u; // padded by 1 -> coprime to 32 -> zero bank conflicts

    extern __shared__ fr_t s_work[]; // [P_nz * STRIDE_Q]

    const uint32_t poly = blockIdx.y;
    const uint32_t q_loc = threadIdx.x & (TILE_Q - 1u);
    const uint32_t p_tid = threadIdx.x >> 3; // 0..31
    const uint32_t q = blockIdx.x * TILE_Q + q_loc;

    const uint32_t Q = 1u << R2;
    const uint32_t B = 1u << lg_blowup;
    const uint32_t R1_nz = R1 - lg_blowup;
    const uint32_t P_nz = 1u << R1_nz;
    const size_t N = static_cast<size_t>(1) << (lg_ext - lg_blowup);
    const size_t M = static_cast<size_t>(1) << lg_ext;

    const fr_t* in_poly = d_in + static_cast<size_t>(poly) * N;
    fr_t* out_poly = d_out + static_cast<size_t>(poly) * M;

    // Cache the non-zero column entries in registers (compile-time COUNT avoids local stack spills).
    fr_t in_vals[COUNT];

    fr_t user_shift;
    fr_t shift_q;
    fr_t shift_step_p;
    if (perform_shift) {
        // encoder.rs passes shift_arg = user_shift / group_gen; multiply back by group_gen (0x5fffffau).
        fr_t ggen;
        ggen.val = 0x5fffffau;
        user_shift = shift_arg * ggen;
        shift_q = user_shift ^ (p_tid * Q + q);
        shift_step_p = user_shift ^ (32u * Q);
    }

#pragma unroll
    for (uint32_t idx = 0; idx < COUNT; idx++) {
        const uint32_t p = p_tid + (idx << 5);
        if (p < P_nz) {
            fr_t val = in_poly[static_cast<size_t>(p) * Q + q];
            if (perform_shift) {
                val *= shift_q;
                shift_q *= shift_step_p;
            }
            in_vals[idx] = val;
        }
    }

    const uint32_t r1_to_12 = 12u - R1;
    const uint32_t ext_to_24 = 24u - lg_ext;

    for (uint32_t s = 0; s < B; s++) {
        const uint32_t s_rev = (lg_blowup == 0u) ? 0u : (__brev(s) >> (32u - lg_blowup));
        // Apply the lg_blowup zero-padded DIF stages: scale in_vals[p] by omega_P^{p * s_rev}.
#pragma unroll
        for (uint32_t idx = 0; idx < COUNT; idx++) {
            const uint32_t p = p_tid + (idx << 5);
            if (p < P_nz) {
                fr_t v = in_vals[idx];
                if (s_rev != 0u) {
                    v *= root4096_mod((p * s_rev) << r1_to_12);
                }
                s_work[p * STRIDE_Q + q_loc] = v;
            }
        }
        __syncthreads();

        // In-place P_nz-point DIF NTT along p for this q_loc.
        for (uint32_t stage = 0; stage < R1_nz; stage++) {
            const uint32_t half = 1u << (R1_nz - 1u - stage);
            const uint32_t tw_shift = 12u - R1_nz + stage;
            const uint32_t half_total = P_nz >> 1;
            for (uint32_t b = p_tid; b < half_total; b += 32u) {
                const uint32_t blk = b >> (R1_nz - 1u - stage);
                const uint32_t j = b & (half - 1u);
                const uint32_t i0 = (blk << (R1_nz - stage)) + j;
                const uint32_t i1 = i0 + half;
                const fr_t u = s_work[i0 * STRIDE_Q + q_loc];
                const fr_t v = s_work[i1 * STRIDE_Q + q_loc];
                const fr_t w = root4096_pos(j << tw_shift);
                s_work[i0 * STRIDE_Q + q_loc] = u + v;
                s_work[i1 * STRIDE_Q + q_loc] = (u - v) * w;
            }
            __syncthreads();
        }

        // Multiply by between-pass twiddle omega_M^{q * bitrev(u, R1)} and write coalesced to d_out.
#pragma unroll
        for (uint32_t idx = 0; idx < COUNT; idx++) {
            const uint32_t p = p_tid + (idx << 5);
            if (p < P_nz) {
                const uint32_t u_idx = (s << R1_nz) + p;
                const uint32_t u_rev = __brev(u_idx) >> (32u - R1);
                const uint32_t e24 =
                    static_cast<uint32_t>((static_cast<uint64_t>(q) * u_rev) << ext_to_24) &
                    0xFFFFFFu;
                const fr_t tw = lookup_fwd_e24(e24);
                out_poly[static_cast<size_t>(u_idx) * Q + q] = s_work[p * STRIDE_Q + q_loc] * tw;
            }
        }
        __syncthreads();
    }
}

// Pass 2 of 2-pass batched zero-padded coset DIF NTT.
// Each block processes one contiguous Q = 2^R2 row in-place in shared memory, executing the
// final 5 butterfly stages (half = 16, 8, 4, 2, 1) directly in warp registers via __shfl_xor_sync.
// Must be launched with gridDim.x == 1 << R1, gridDim.y == poly_count, shared_mem == Q * sizeof(fr_t).
__global__ void zeroPaddedCosetNttPass2(
    fr_t* __restrict__ d_out,
    uint32_t R1,
    uint32_t R2) {
    extern __shared__ fr_t s_buf[]; // [Q]

    const uint32_t u_idx = blockIdx.x;
    const uint32_t poly = blockIdx.y;
    const uint32_t Q = 1u << R2;
    const size_t M = static_cast<size_t>(1) << (R1 + R2);
    fr_t* row = d_out + static_cast<size_t>(poly) * M + static_cast<size_t>(u_idx) * Q;

    // Coalesced vectorized load into shared memory (Q >= 256 is a multiple of 4).
    const uint32_t q4 = Q >> 2;
    uint4* s_buf4 = reinterpret_cast<uint4*>(s_buf);
    const uint4* row4 = reinterpret_cast<const uint4*>(row);
    for (uint32_t i = threadIdx.x; i < q4; i += blockDim.x) {
        s_buf4[i] = row4[i];
    }
    __syncthreads();

    // Shared-memory DIF stages: stage = 0 .. R2 - 6 (half = Q/2 down to 32).
    const uint32_t smem_stages = R2 - 5u;
    const uint32_t half_total = Q >> 1;
    for (uint32_t stage = 0; stage < smem_stages; stage++) {
        const uint32_t half = 1u << (R2 - 1u - stage);
        const uint32_t tw_shift = 12u - R2 + stage;
        for (uint32_t b = threadIdx.x; b < half_total; b += blockDim.x) {
            const uint32_t blk = b >> (R2 - 1u - stage);
            const uint32_t j = b & (half - 1u);
            const uint32_t i0 = (blk << (R2 - stage)) + j;
            const uint32_t i1 = i0 + half;
            const fr_t u = s_buf[i0];
            const fr_t v = s_buf[i1];
            const fr_t w = root4096_pos(j << tw_shift);
            s_buf[i0] = u + v;
            s_buf[i1] = (u - v) * w;
        }
        __syncthreads();
    }

    // Final 5 DIF stages (half = 16, 8, 4, 2, 1) in warp registers + direct coalesced global store.
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t num_warps = blockDim.x >> 5;
    const uint32_t num_chunks = Q >> 5;
    for (uint32_t chunk = warp; chunk < num_chunks; chunk += num_warps) {
        fr_t v = s_buf[(chunk << 5) + lane];
#pragma unroll
        for (uint32_t s = 0; s < 5u; s++) {
            const uint32_t half = 16u >> s;
            const uint32_t tw_shift = 7u + s;
            fr_t partner;
            partner.val = __shfl_xor_sync(0xffffffffu, v.val, half);
            const bool is_hi = (lane & half) != 0u;
            if (!is_hi) {
                v = v + partner;
            } else {
                if (half == 1u) {
                    v = partner - v;
                } else {
                    const uint32_t j = lane & (half - 1u);
                    v = (partner - v) * root4096_pos(j << tw_shift);
                }
            }
        }
        row[(chunk << 5) + lane] = v;
    }
}

template __global__ void zeroPaddedCosetNttPass1<1u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t);
template __global__ void zeroPaddedCosetNttPass1<2u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t);
template __global__ void zeroPaddedCosetNttPass1<4u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t);
template __global__ void zeroPaddedCosetNttPass1<8u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t);
template __global__ void zeroPaddedCosetNttPass1<16u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t);
template __global__ void zeroPaddedCosetNttPass1<32u>(
    fr_t* __restrict__, const fr_t* __restrict__, uint32_t, uint32_t, uint32_t, uint32_t, bool, fr_t);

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
                        kb31_fast_ntt::zeroPaddedCosetNttPass1<16u><<<grid1, block1, smem1, stream>>>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, perform_shift, shift);
                        break;
                    default:
                        kb31_fast_ntt::zeroPaddedCosetNttPass1<32u><<<grid1, block1, smem1, stream>>>(
                            d_out, d_in, lg_ext, lg_blowup, R1, R2, perform_shift, shift);
                        break;
                    }
                    CUDA_OK(cudaGetLastError());

                    const uint32_t block2_x = (Q >= 1024u) ? 512u : 256u;
                    dim3 grid2(P, poly_count, 1u);
                    dim3 block2(block2_x, 1u, 1u);
                    kb31_fast_ntt::zeroPaddedCosetNttPass2<<<grid2, block2, smem2, stream>>>(
                        d_out, R1, R2);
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

#endif
