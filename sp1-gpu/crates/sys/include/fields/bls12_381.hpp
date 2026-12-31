// Copyright Supranational LLC
// Licensed under the Apache License, Version 2.0, see LICENSE for details.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

namespace device {

#define TO_CUDA_T(limb64) (uint32_t)(limb64), (uint32_t)(limb64 >> 32)

static __device__ __constant__ __align__(16) const uint32_t BLS12_381_r[8] = {
    TO_CUDA_T(0xffffffff00000001),
    TO_CUDA_T(0x53bda402fffe5bfe),
    TO_CUDA_T(0x3339d80809a1d805),
    TO_CUDA_T(0x73eda753299d7d48)};

static __device__ __constant__ __align__(16) const uint32_t BLS12_381_rRR[8] = {
    /* (1<<512)%P */
    TO_CUDA_T(0xc999e990f3f29c6d),
    TO_CUDA_T(0x2b6cedcb87925c23),
    TO_CUDA_T(0x05d314967254398f),
    TO_CUDA_T(0x0748d9d99f59ff11)};

static __device__ __constant__ __align__(16) const uint32_t BLS12_381_rone[8] = {
    /* (1<<256)%P */
    TO_CUDA_T(0x00000001fffffffe),
    TO_CUDA_T(0x5884b7fa00034802),
    TO_CUDA_T(0x998c4fefecbc4ff5),
    TO_CUDA_T(0x1824b159acc5056f)};

static __device__ __constant__ __align__(16) const uint32_t BLS12_381_rx2[8] = {
    /* left-aligned value of the modulus */
    TO_CUDA_T(0xfffffffe00000002),
    TO_CUDA_T(0xa77b4805fffcb7fd),
    TO_CUDA_T(0x6673b0101343b00a),
    TO_CUDA_T(0xe7db4ea6533afa90)};

// Not const, as mont_t.cuh asks for when the factor is 0xffffffff.
static __device__ __constant__ uint32_t BLS12_381_m0 = 0xffffffff;

} // namespace device

#include "mont_t.cuh"

typedef mont_t<
    255,
    (255 + 31) / 32,
    device::BLS12_381_r,
    device::BLS12_381_m0,
    device::BLS12_381_rRR,
    device::BLS12_381_rone,
    device::BLS12_381_rx2>
    fr_mont;
