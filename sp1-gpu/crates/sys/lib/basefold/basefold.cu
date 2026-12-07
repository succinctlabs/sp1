#include "basefold/basefold.cuh"

#include "fields/kb31_t.cuh"
#include "fields/kb31_extension_t.cuh"

template <typename F, typename EF>
__global__ void batchKernel(F* input, EF* output, EF* betaPowers, size_t height, size_t width) {
    for (size_t rowIdx = blockIdx.x * blockDim.x + threadIdx.x; rowIdx < height;
         rowIdx += blockDim.x * gridDim.x) {
        EF accumulator = EF::zero();
        for (size_t colIdx = 0; colIdx < width; colIdx++) {
            accumulator += betaPowers[colIdx] * input[colIdx * height + rowIdx];
        }
        output[rowIdx] = accumulator;
    }
}

extern "C" void* batch_koala_bear_base_ext_kernel() {
    return (void*)batchKernel<kb31_t, kb31_extension_t>;
}

template <typename F, typename EF>
__global__ void batchKernelFlattened(
    F* __restrict__ input,
    F* __restrict__ output,
    EF* betaPowers,
    size_t height,
    size_t width) {
    for (size_t rowIdx = blockIdx.x * blockDim.x + threadIdx.x; rowIdx < height;
         rowIdx += blockDim.x * gridDim.x) {
        EF accumulator = EF::zero();
        for (size_t colIdx = 0; colIdx < width; colIdx++) {
            accumulator += betaPowers[colIdx] * input[colIdx * height + rowIdx];
        }
        for (int k = 0; k < EF::D; k++) {
            output[k * height + rowIdx] += accumulator.value[k];
        }
    }
}

extern "C" void* batch_koala_bear_base_ext_kernel_flattened() {
    return (void*)batchKernelFlattened<kb31_t, kb31_extension_t>;
}

template <typename F, typename EF>
__global__ void
transposeEvenOdd(F* __restrict__ input, F* __restrict__ output, size_t outputHeight) {
    size_t inputHeight = outputHeight << 1;
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < outputHeight;
         i += blockDim.x * gridDim.x) {
#pragma unroll
        for (size_t k = 0; k < EF::D; k++) {
            output[k * outputHeight + i] = input[k * inputHeight + (i << 1)];
            output[(k + EF::D) * outputHeight + i] = input[k * inputHeight + (i << 1) + 1];
        }
    }
}

extern "C" void* transpose_even_odd_koala_bear_base_ext_kernel() {
    return (void*)transposeEvenOdd<kb31_t, kb31_extension_t>;
}

template <typename F, typename EF>
__global__ void flattenToBase(EF* __restrict__ input, F* __restrict__ output, size_t height) {
    for (size_t i = blockDim.x * blockIdx.x + threadIdx.x; i < height;
         i += blockDim.x * gridDim.x) {
        EF inputValue = EF::load(input, i);
#pragma unroll
        for (size_t k = 0; k < EF::D; k++) {
            output[k * height + i] = inputValue.value[k];
        }
    }
}

extern "C" void* flatten_to_base_koala_bear_base_ext_kernel() {
    return (void*)flattenToBase<kb31_t, kb31_extension_t>;
}

// Adjacent entries are evaluations at x and -x in bit-reversed order.
__global__ void foldCodeword(
    const kb31_t* __restrict__ input, kb31_t* __restrict__ output,
    kb31_extension_t half_beta, kb31_t inverse_generator, uint32_t log_output_height) {
    const uint32_t height = 1u << log_output_height;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= height) return;
    const uint32_t exponent = log_output_height == 0 ? 0 : __brev(i) >> (32 - log_output_height);
    const kb31_t inverse_x = inverse_generator ^ exponent;
    kb31_extension_t even, odd;
#pragma unroll
    for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
        even.value[k] = input[k * (2 * height) + 2 * i];
        odd.value[k] = input[k * (2 * height) + 2 * i + 1];
    }
    const kb31_t half = kb31_t::from_canonical_u32((kb31_t::MOD + 1u) / 2u);
    const kb31_extension_t folded = (even + odd) * half + ((even - odd) * inverse_x) * half_beta;
#pragma unroll
    for (uint32_t k = 0; k < kb31_extension_t::D; ++k) {
        output[k * height + i] = folded.value[k];
    }
}

extern "C" void* fold_codeword_koala_bear_kernel() { return (void*)foldCodeword; }
