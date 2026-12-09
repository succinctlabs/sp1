#pragma once

#include "sp1-gpu-cbindgen.hpp"
#include "fields/global_curve_constants.cuh"
#include "fields/kb31_t.cuh"
#include "tracegen/global_hash_constants.cuh"

// Width-24 Poseidon2 with the Plonky3 0.7.0 KoalaBear parameters.
namespace global_hash {
constexpr unsigned WIDTH = 24;
constexpr unsigned RATE = 16;
constexpr unsigned PERMUTATIONS = 1;

__device__ inline void input(
    const uint32_t* message, uint32_t kind, uint32_t offset, kb31_t* state) {
    for (unsigned i = 0; i < WIDTH; ++i)
        state[i] = i < 8 ? kb31_t::from_canonical_u32(message[i]) : kb31_t::zero();
    state[0] += kb31_t::from_canonical_u32(kind << 24);
    state[7] += kb31_t::from_canonical_u32(offset << 16);
    state[RATE] = kb31_t::from_canonical_u32(sp1_gpu_sys::GLOBAL_HASH_DOMAIN);
}

__device__ inline void external_layer(kb31_t* state) {
    for (unsigned j = 0; j < WIDTH; j += 4) {
        kb31_t* x = state + j;
        kb31_t t01 = x[0] + x[1], t23 = x[2] + x[3];
        kb31_t t0123 = t01 + t23;
        kb31_t t01123 = t0123 + x[1], t01233 = t0123 + x[3];
        x[3] = t01233 + x[0] + x[0];
        x[1] = t01123 + x[2] + x[2];
        x[0] = t01123 + t01;
        x[2] = t01233 + t23;
    }
    kb31_t sums[4] = {kb31_t::zero(), kb31_t::zero(), kb31_t::zero(), kb31_t::zero()};
    for (unsigned i = 0; i < WIDTH; ++i) sums[i % 4] += state[i];
    for (unsigned i = 0; i < WIDTH; ++i) state[i] += sums[i % 4];
}

__device__ inline void external_round(kb31_t* state, unsigned r) {
    if (r == 0) external_layer(state);
    for (unsigned i = 0; i < WIDTH; ++i) {
        kb31_t x = state[i] + kb31_t::from_canonical_u32(EXTERNAL[r][i]);
        state[i] = x * x * x;
    }
    external_layer(state);
}

__device__ inline void internal_round(kb31_t* state, unsigned r) {
    kb31_t x = state[0] + kb31_t::from_canonical_u32(INTERNAL[r]);
    state[0] = x * x * x;
    kb31_t sum = kb31_t::zero();
    for (unsigned i = 0; i < WIDTH; ++i) sum += state[i];
    for (unsigned i = 0; i < WIDTH; ++i)
        state[i] = sum + state[i] * kb31_t::from_canonical_u32(DIAGONAL[i]);
}

__device__ inline void permute(const kb31_t* input, kb31_t output[PERMUTATIONS][WIDTH]) {
    for (unsigned i = 0; i < WIDTH; ++i) output[0][i] = input[i];
    for (unsigned r = 0; r < 4; ++r) external_round(output[0], r);
    for (unsigned r = 0; r < 23; ++r) internal_round(output[0], r);
    for (unsigned r = 4; r < 8; ++r) external_round(output[0], r);
}

__device__ inline void rate_output(const kb31_t output[PERMUTATIONS][WIDTH], kb31_t* x) {
    static_assert(GLOBAL_EXT_DEGREE <= RATE);
    for (unsigned i = 0; i < GLOBAL_EXT_DEGREE; ++i) x[i] = output[0][i];
}

__device__ inline void populate(
    const kb31_t* input, const kb31_t output[PERMUTATIONS][WIDTH],
    sp1_gpu_sys::GlobalHashOperation<kb31_t>* cols) {
    kb31_t state[WIDTH];
    for (unsigned i = 0; i < WIDTH; ++i) state[i] = input[i];
    for (unsigned r = 0; r < 4; ++r) {
        for (unsigned i = 0; i < WIDTH; ++i) cols->external_rounds_state[r][i] = state[i];
        external_round(state, r);
    }
    for (unsigned i = 0; i < WIDTH; ++i) cols->internal_rounds_state[i] = state[i];
    for (unsigned r = 0; r < 23; ++r) {
        internal_round(state, r);
        if (r < 22) cols->internal_rounds_s0[r] = state[0];
    }
    for (unsigned r = 4; r < 8; ++r) {
        for (unsigned i = 0; i < WIDTH; ++i) cols->external_rounds_state[r][i] = state[i];
        external_round(state, r);
    }
    for (unsigned i = 0; i < WIDTH; ++i) cols->output_state[i] = output[0][i];
}
} // namespace global_hash
