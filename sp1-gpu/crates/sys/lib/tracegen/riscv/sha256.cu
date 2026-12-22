#include "sp1-gpu-cbindgen.hpp"
#include "tracegen/riscv_common.cuh"

#include <stdint.h>

namespace riscv_sha256 {

using namespace riscv_tracegen;

// Must match the `#[repr(C)]` structs in `sp1-gpu/crates/tracegen/src/riscv/sha256.rs`.

struct Sha256MemAccess {
    uint64_t prev_value;
    uint64_t prev_timestamp;
};

struct ShaExtendGpuRow {
    Sha256MemAccess w_i_minus_15;
    Sha256MemAccess w_i_minus_2;
    Sha256MemAccess w_i_minus_16;
    Sha256MemAccess w_i_minus_7;
    Sha256MemAccess w_i;
    uint64_t timestamp;
};

struct ShaExtendGpuEvent {
    uint64_t is_real;
    uint64_t clk;
    uint64_t w_ptr;
    ShaExtendGpuRow rows[48];
};

struct ShaCompressGpuEvent {
    uint64_t is_real;
    uint64_t clk;
    uint64_t w_ptr;
    uint64_t h_ptr;
    uint64_t h_read_timestamp;
    uint64_t w_read_timestamp;
    uint64_t h_write_timestamp;
    Sha256MemAccess h_read[8];
    Sha256MemAccess w_read[64];
    Sha256MemAccess h_write[8];
};

__constant__ uint32_t SHA_COMPRESS_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

__device__ __forceinline__ uint32_t rotr(uint32_t x, uint32_t n) {
    return __funnelshift_r(x, x, n);
}

// Writes the columns of one trace row.
struct Row {
    kb31_t* trace;
    size_t height;
    size_t row;

    __device__ __forceinline__ void set(size_t col, uint32_t value) const {
        trace[col * height + row] = to_monty_fast(value);
    }

    __device__ __forceinline__ void half_word(size_t col, uint32_t value) const {
        set(col, value & 0xFFFFu);
        set(col + 1u, value >> 16);
    }

    __device__ __forceinline__ void address(size_t col, uint64_t addr) const {
        set(col, static_cast<uint32_t>(addr) & 0xFFFFu);
        set(col + 1u, static_cast<uint32_t>(addr >> 16) & 0xFFFFu);
        set(col + 2u, static_cast<uint32_t>(addr >> 32) & 0xFFFFu);
    }

    __device__ __forceinline__ void mem(size_t col, const Sha256MemAccess& m, uint64_t ts) const {
        write_mem_access(trace, height, col, row, m.prev_value, m.prev_timestamp, ts);
    }

    // FixedRotateRightOperation (4 columns): value, higher_limb.
    __device__ __forceinline__ uint32_t rotate_right(size_t col, uint32_t x, uint32_t n) const {
        const uint32_t value = rotr(x, n);
        const uint32_t limbs = rotr(x, n & 16u);
        half_word(col, value);
        set(col + 2u, (limbs & 0xFFFFu) >> (n & 15u));
        set(col + 3u, limbs >> (16u + (n & 15u)));
        return value;
    }

    // FixedShiftRightOperation (4 columns) for shifts below 16: value, higher_limb.
    __device__ __forceinline__ uint32_t shift_right(size_t col, uint32_t x, uint32_t n) const {
        half_word(col, x >> n);
        set(col + 2u, (x & 0xFFFFu) >> n);
        set(col + 3u, x >> (16u + n));
        return x >> n;
    }

    // XorU32Operation and AndU32Operation (8 columns): b_low_bytes, c_low_bytes, value.
    __device__ __forceinline__ uint32_t
    bitwise(size_t col, uint32_t b, uint32_t c, uint32_t value) const {
        set(col, b & 0xFFu);
        set(col + 1u, (b >> 16) & 0xFFu);
        set(col + 2u, c & 0xFFu);
        set(col + 3u, (c >> 16) & 0xFFu);
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            set(col + 4u + i, (value >> (8u * i)) & 0xFFu);
        }
        return value;
    }

    __device__ __forceinline__ uint32_t xor_u32(size_t col, uint32_t b, uint32_t c) const {
        return bitwise(col, b, c, b ^ c);
    }

    __device__ __forceinline__ uint32_t and_u32(size_t col, uint32_t b, uint32_t c) const {
        return bitwise(col, b, c, b & c);
    }
};

__global__ void riscv_sha_extend_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const ShaExtendGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    const size_t event_idx = row / 48u;
    if (event_idx >= nb_events || !events[event_idx].is_real) {
        write_zero_cols(trace, height, 128u, row);
        return;
    }

    const Row r{trace, height, row};
    const ShaExtendGpuEvent& ev = events[event_idx];
    const uint32_t j = static_cast<uint32_t>(row % 48u);
    const uint32_t i = j + 16u;
    const ShaExtendGpuRow& mem = ev.rows[j];
    const uint64_t clk = ev.clk + 1u;
    const uint64_t next_clk = clk + j;

    r.set(0u, static_cast<uint32_t>(clk >> 24));
    r.set(1u, static_cast<uint32_t>(clk) & 0xFFFFFFu);
    r.set(2u, static_cast<uint32_t>(next_clk >> 16) & 0xFFu);
    r.set(3u, static_cast<uint32_t>(next_clk) & 0xFFFFu);
    r.set(4u, (next_clk >> 24) != (clk >> 24));
    r.address(5u, ev.w_ptr);
    r.address(8u, ev.w_ptr + (i - 15u) * 8u);
    r.address(11u, ev.w_ptr + (i - 2u) * 8u);
    r.address(14u, ev.w_ptr + (i - 16u) * 8u);
    r.address(17u, ev.w_ptr + (i - 7u) * 8u);
    r.address(20u, ev.w_ptr + i * 8u);
    r.set(23u, i);

    const uint32_t w_15 = static_cast<uint32_t>(mem.w_i_minus_15.prev_value);
    r.mem(24u, mem.w_i_minus_15, mem.timestamp);
    const uint32_t w_15_rr_7 = r.rotate_right(33u, w_15, 7u);
    const uint32_t w_15_rr_18 = r.rotate_right(37u, w_15, 18u);
    const uint32_t w_15_rs_3 = r.shift_right(41u, w_15, 3u);
    const uint32_t s0 = r.xor_u32(53u, r.xor_u32(45u, w_15_rr_7, w_15_rr_18), w_15_rs_3);

    const uint32_t w_2 = static_cast<uint32_t>(mem.w_i_minus_2.prev_value);
    r.mem(61u, mem.w_i_minus_2, mem.timestamp);
    const uint32_t w_2_rr_17 = r.rotate_right(70u, w_2, 17u);
    const uint32_t w_2_rr_19 = r.rotate_right(74u, w_2, 19u);
    const uint32_t w_2_rs_10 = r.shift_right(78u, w_2, 10u);
    const uint32_t s1 = r.xor_u32(90u, r.xor_u32(82u, w_2_rr_17, w_2_rr_19), w_2_rs_10);

    r.mem(98u, mem.w_i_minus_16, mem.timestamp);
    r.mem(107u, mem.w_i_minus_7, mem.timestamp);
    r.half_word(
        116u, static_cast<uint32_t>(mem.w_i_minus_16.prev_value) + s0 +
                  static_cast<uint32_t>(mem.w_i_minus_7.prev_value) + s1);
    r.mem(118u, mem.w_i, mem.timestamp);
    r.set(127u, 1u);
}

__global__ void riscv_sha_compress_generate_trace_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t height,
    const ShaCompressGpuEvent* __restrict__ events,
    uintptr_t nb_events,
    uint32_t) {
    const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= height) {
        return;
    }
    write_zero_cols(trace, height, 206u, row);

    const Row r{trace, height, row};
    const size_t event_idx = row / 80u;
    const uint32_t index = static_cast<uint32_t>(row % 80u);
    const uint32_t octet_num = index / 8u;
    const uint32_t octet = index % 8u;
    const bool is_compression = octet_num != 0u && octet_num != 9u;

    r.set(8u, index);
    r.set(9u + octet, 1u);
    r.set(17u + octet_num, 1u);
    if (is_compression) {
        r.half_word(66u, SHA_COMPRESS_K[index - 8u]);
    }
    if (event_idx >= nb_events || !events[event_idx].is_real) {
        return;
    }

    const ShaCompressGpuEvent& ev = events[event_idx];
    r.set(0u, static_cast<uint32_t>(ev.clk >> 24));
    r.set(1u, static_cast<uint32_t>(ev.clk) & 0xFFFFFFu);
    r.address(2u, ev.w_ptr);
    r.address(5u, ev.h_ptr);
    r.set(205u, 1u);

    // Replay the rounds before this row.
    uint32_t v[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        v[i] = static_cast<uint32_t>(ev.h_read[i].prev_value);
    }
    const uint32_t rounds = index < 8u ? 0u : min(index - 8u, 64u);
#pragma unroll 1
    for (uint32_t i = 0; i < rounds; ++i) {
        const uint32_t s1 = rotr(v[4], 6u) ^ rotr(v[4], 11u) ^ rotr(v[4], 25u);
        const uint32_t ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
        const uint32_t temp1 = v[7] + s1 + ch + SHA_COMPRESS_K[i] +
                               static_cast<uint32_t>(ev.w_read[i].prev_value);
        const uint32_t s0 = rotr(v[0], 2u) ^ rotr(v[0], 13u) ^ rotr(v[0], 22u);
        const uint32_t maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
        v[7] = v[6];
        v[6] = v[5];
        v[5] = v[4];
        v[4] = v[3] + temp1;
        v[3] = v[2];
        v[2] = v[1];
        v[1] = v[0];
        v[0] = temp1 + s0 + maj;
    }
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        r.half_word(50u + 2u * i, v[i]);
    }

    if (octet_num == 0u) {
        const uint64_t addr = ev.h_ptr + octet * 8u;
        r.mem(27u, ev.h_read[octet], ev.h_read_timestamp);
        r.half_word(36u, static_cast<uint32_t>(ev.h_read[octet].prev_value));
        r.address(38u, addr);
        r.address(41u, addr);
        r.set(202u, 1u);
        return;
    }

    if (octet_num == 9u) {
        const uint64_t addr = ev.h_ptr + octet * 8u;
        const uint32_t sum = static_cast<uint32_t>(ev.h_read[octet].prev_value) + v[octet];
        r.mem(27u, ev.h_write[octet], ev.h_write_timestamp);
        r.half_word(36u, sum);
        r.address(38u, addr);
        r.address(47u, addr);
        r.half_word(198u, v[octet]);
        r.half_word(200u, sum);
        r.set(204u, 1u);
        return;
    }

    const uint32_t j = index - 8u;
    const uint32_t w = static_cast<uint32_t>(ev.w_read[j].prev_value);
    const uint64_t addr = ev.w_ptr + j * 8u;
    r.mem(27u, ev.w_read[j], ev.w_read_timestamp);
    r.half_word(36u, w);
    r.address(38u, addr);
    r.address(44u, addr);
    r.set(203u, 1u);

    const uint32_t a = v[0], b = v[1], c = v[2], e = v[4], f = v[5], g = v[6];
    const uint32_t e_rr_6 = r.rotate_right(68u, e, 6u);
    const uint32_t e_rr_11 = r.rotate_right(72u, e, 11u);
    const uint32_t e_rr_25 = r.rotate_right(76u, e, 25u);
    const uint32_t s1 = r.xor_u32(88u, r.xor_u32(80u, e_rr_6, e_rr_11), e_rr_25);

    const uint32_t e_and_f = r.and_u32(96u, e, f);
    r.half_word(104u, ~e);
    const uint32_t e_not_and_g = r.and_u32(106u, ~e, g);
    const uint32_t ch = r.xor_u32(114u, e_and_f, e_not_and_g);
    const uint32_t temp1 = v[7] + s1 + ch + w + SHA_COMPRESS_K[j];
    r.half_word(122u, temp1);

    const uint32_t a_rr_2 = r.rotate_right(124u, a, 2u);
    const uint32_t a_rr_13 = r.rotate_right(128u, a, 13u);
    const uint32_t a_rr_22 = r.rotate_right(132u, a, 22u);
    const uint32_t s0 = r.xor_u32(144u, r.xor_u32(136u, a_rr_2, a_rr_13), a_rr_22);

    const uint32_t a_and_b = r.and_u32(152u, a, b);
    const uint32_t a_and_c = r.and_u32(160u, a, c);
    const uint32_t b_and_c = r.and_u32(168u, b, c);
    const uint32_t maj = r.xor_u32(184u, r.xor_u32(176u, a_and_b, a_and_c), b_and_c);
    r.half_word(192u, s0 + maj);
    r.half_word(194u, v[3] + temp1);
    r.half_word(196u, temp1 + s0 + maj);
}

} // namespace riscv_sha256

namespace sp1_gpu_sys {

extern KernelPtr riscv_sha_extend_generate_trace_kernel() {
    return (KernelPtr)riscv_sha256::riscv_sha_extend_generate_trace_kernel_impl;
}

extern KernelPtr riscv_sha_compress_generate_trace_kernel() {
    return (KernelPtr)riscv_sha256::riscv_sha_compress_generate_trace_kernel_impl;
}

} // namespace sp1_gpu_sys
