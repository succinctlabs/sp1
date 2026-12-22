#pragma once
#include <cuda/atomic>
#include "fields/kb31_t.cuh"
#include "poseidon2/poseidon2_kb31_16.cuh"
#include "poseidon2/poseidon2_bls12_381_3.cuh"
#include "poseidon2/poseidon2.cuh"
#include "fields/kb31_extension_t.cuh"
#include "fields/bls12_381_t.cuh"

extern "C" void* grind_koala_bear();
extern "C" void* grind_multi_field32();


class DuplexChallenger {
    static constexpr const int WIDTH = poseidon2_kb31_16::KoalaBear::WIDTH;
    static constexpr const int RATE = poseidon2_kb31_16::constants::RATE;

    kb31_t* sponge_state;
    kb31_t* input_buffer;
    size_t* buffer_sizes;
    kb31_t* output_buffer;

    __device__ void duplexing() {
        // Assert input size doesn't exceed RATE
        assert(buffer_sizes[0] <= RATE);

        // Copy input buffer elements to sponge state
        for (size_t i = 0; i < buffer_sizes[0]; i++) {
            sponge_state[i] = input_buffer[i];
        }

        // Clear input buffer.
        buffer_sizes[0] = 0;

        // Apply the permutation to the sponge state and store the output in the output buffer.
        poseidon2::KoalaBearHasher hasher;
        hasher.permute(sponge_state, output_buffer);

        // Copy the output buffer to the sponge state.
        buffer_sizes[1] = RATE;
        for (size_t i = 0; i < WIDTH; i++) {
            sponge_state[i] = output_buffer[i];
            if (i >= RATE) {
                output_buffer[i] = kb31_t::zero();
            }
        }
    }

  public:
    static constexpr const size_t NUM_ELEMENTS = WIDTH + 2 * RATE;

    __device__ __forceinline__ kb31_t getVal(size_t idx) { return sponge_state[idx % 16]; }

    __device__ __forceinline__ DuplexChallenger load(kb31_t* shared, size_t* buffer_sizes) {
        DuplexChallenger challenger;
        challenger.sponge_state = shared;
        challenger.input_buffer = shared + WIDTH;
        challenger.output_buffer = shared + WIDTH + RATE;
        challenger.buffer_sizes = buffer_sizes;
        return challenger;
    }

    __device__ __forceinline__ void observe(kb31_t* value) {
        // Clear the output buffer.
        buffer_sizes[1] = 0;

        // Push value to the input buffer.
        buffer_sizes[0] += 1;
        input_buffer[buffer_sizes[0] - 1] = *value;

        if (buffer_sizes[0] == RATE) {
            duplexing();
        }
    }

    __device__ __forceinline__ void observe_ext(kb31_extension_t* value) {
#pragma unroll
        for (size_t i = 0; i < kb31_extension_t::D; i++) {
            observe(&value->value[i]);
        }
    }

    __device__ __forceinline__ kb31_t sample() {
        kb31_t result;
        if (buffer_sizes[0] != 0 || buffer_sizes[1] == 0) {
            duplexing();
        }
        // Pop the last element of the buffer.
        result = output_buffer[buffer_sizes[1] - 1];
        buffer_sizes[1] -= 1;
        return result;
    }

    __device__ __forceinline__ kb31_extension_t sample_ext() {
        kb31_extension_t result;
        for (size_t i = 0; i < kb31_extension_t::D; i++) {
            result.value[i] = sample();
        }
        return result;
    }

    __device__ __forceinline__ size_t sample_bits(size_t bits) {
        kb31_t rand_f = sample();

        // Equivalent to "as_canonical_u32" in the Rust implementation.
        size_t rand_usize = rand_f.as_canonical_u32();
        return rand_usize & ((1 << bits) - 1);
    }

    __device__ __forceinline__ bool check_witness(size_t bits, kb31_t* witness) {
        observe(witness);
        return sample_bits(bits) == 0;
    }

    __device__ __forceinline__ void
    grind(size_t bits, kb31_t* result, uint32_t* found_flag, size_t n) {
        size_t idx = threadIdx.x + blockIdx.x * blockDim.x;

        size_t original_buffer_size = buffer_sizes[0];
        size_t original_output_buffer_size = buffer_sizes[1];
        __shared__ kb31_t challenger_state[NUM_ELEMENTS];

        if (threadIdx.x == 0) {
            for (size_t j = 0; j < WIDTH; j++) {
                challenger_state[j] = sponge_state[j];
            }
            for (size_t j = WIDTH; j < WIDTH + RATE; j++) {
                challenger_state[j] = input_buffer[j - WIDTH];
            }
            for (size_t j = WIDTH + RATE; j < NUM_ELEMENTS; j++) {
                challenger_state[j] = output_buffer[j - WIDTH - RATE];
            }
        }

        // Ensure all threads see the shared memory initialized
        __syncthreads();

        // Local copy of challenger state for each thread in each iteration.
        kb31_t local_state[NUM_ELEMENTS];
        size_t buffer_sizes[2];
        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> found(*found_flag);
        for (size_t i = idx; i < n && !found.load(cuda::memory_order_relaxed);
             i += blockDim.x * gridDim.x) {
            buffer_sizes[0] = original_buffer_size;
            buffer_sizes[1] = original_output_buffer_size;
            // Reset the local state to the shared state.
            for (size_t j = 0; j < NUM_ELEMENTS; j++) {
                local_state[j] = challenger_state[j];
            }
            DuplexChallenger temp_challenger = load(local_state, buffer_sizes);


            kb31_t witness = kb31_t((int)i);
            if (temp_challenger.check_witness(bits, &witness)) {
                if (found.exchange(1, cuda::memory_order_relaxed) == 0)
                    result[0] = witness;
                return;
            }
        }
    }
};

class MultiField32Challenger {
    static constexpr const int WIDTH = poseidon2_bls12_381_3::Bls12381::WIDTH;
    static constexpr const int RATE = poseidon2_bls12_381_3::constants::RATE;

    bls12_381_t* sponge_state;
    kb31_t* input_buffer;
    size_t* buffer_sizes;
    kb31_t* output_buffer;

    static constexpr int ABSORB_LIMBS = 8;
    static constexpr int SQUEEZE_LIMBS = 7;

    __device__ void duplexing() {
        const size_t count = buffer_sizes[0];
        assert(buffer_sizes[2] == ABSORB_LIMBS && buffer_sizes[3] == SQUEEZE_LIMBS);
        assert(count <= ABSORB_LIMBS * RATE);

        // A pure squeeze leaves the rate untouched. For an absorb, pad
        // unused words with zero and add the scalar count to the capacity.
        if (count != 0) {
            for (size_t i = 0; i < RATE; ++i) {
                const size_t start = i * ABSORB_LIMBS;
                if (start < count) {
                    const size_t n = min(count - start, size_t(ABSORB_LIMBS));
                    sponge_state[i] = poseidon2_bls12_381_3::reduceKoalaBear(
                        input_buffer + start, nullptr, n, 0);
                } else {
                    sponge_state[i].set_to_zero();
                }
            }
            bls12_381_t tag;
            tag.set_to_zero();
            tag[0] = count;
            tag.to();
            sponge_state[RATE] += tag;
            buffer_sizes[0] = 0;
        }

        // Apply the permutation to the sponge state and store the output in the output buffer.
        poseidon2::Bls12381Hasher hasher;

        bls12_381_t next_state[WIDTH];
        for (size_t i = 0; i < WIDTH; i++) {
            next_state[i].set_to_zero();
        }
        hasher.permute(sponge_state, next_state);

        buffer_sizes[1] = RATE * SQUEEZE_LIMBS;
        for (size_t i = 0; i < WIDTH; ++i) {
            sponge_state[i] = next_state[i];
        }
        for (size_t i = 0; i < RATE; ++i) {
            bls12_381_t x = next_state[i];
            x.from();
            // Divide the canonical 256-bit integer by p once per digit.
            // Store low digits first so sample() pops the highest retained digit.
#pragma unroll
            for (int j = 0; j < SQUEEZE_LIMBS; ++j) {
                uint64_t rem = 0;
#pragma unroll
                for (int k = 7; k >= 0; --k) {
                    const uint64_t v = (rem << 32) | x[k];
                    x[k] = v / kb31_t::MOD;
                    rem = v % kb31_t::MOD;
                }
                output_buffer[i * SQUEEZE_LIMBS + j] = kb31_t::from_canonical_u32(rem);
            }
        }
    }

    static constexpr int INPUT_BUFFER_SIZE = WIDTH * ABSORB_LIMBS;
    static constexpr int OUTPUT_BUFFER_SIZE = WIDTH * SQUEEZE_LIMBS;
    // Number of buffer size entries
    static constexpr const int NUM_BUFFER_SIZES = 4;

  public:
    __device__ __forceinline__ MultiField32Challenger load(
        bls12_381_t* sponge_shared, kb31_t* input_shared, kb31_t* output_shared,
        size_t* buffer_sizes) {
        MultiField32Challenger challenger;
        challenger.sponge_state = sponge_shared;
        challenger.input_buffer = input_shared;
        challenger.output_buffer = output_shared;
        challenger.buffer_sizes = buffer_sizes;
        return challenger;
    }

    __device__ __forceinline__ void observe(kb31_t* value) {
        // Clear the output buffer.
        buffer_sizes[1] = 0;

        // Push value to the input buffer.
        buffer_sizes[0] += 1;
        input_buffer[buffer_sizes[0] - 1] = *value;

        if (buffer_sizes[0] == buffer_sizes[2] * RATE) {
            duplexing();
        }
    }

    __device__ __forceinline__ void observe_ext(kb31_extension_t* value) {
#pragma unroll
        for (size_t i = 0; i < kb31_extension_t::D; i++) {
            observe(&value->value[i]);
        }
    }

    __device__ __forceinline__ kb31_t sample() {
        kb31_t result;
        if (buffer_sizes[0] != 0 || buffer_sizes[1] == 0) {
            duplexing();
        }
        // Pop the last element of the buffer.
        result = output_buffer[buffer_sizes[1] - 1];
        buffer_sizes[1] -= 1;
        return result;
    }

    __device__ __forceinline__ kb31_extension_t sample_ext() {
        kb31_extension_t result;
        for (size_t i = 0; i < kb31_extension_t::D; i++) {
            result.value[i] = sample();
        }
        return result;
    }

    __device__ __forceinline__ size_t sample_bits(size_t bits) {
        kb31_t rand_f = sample();
        size_t rand_usize = rand_f.as_canonical_u32();
        return rand_usize & ((1 << bits) - 1);
    }

    __device__ __forceinline__ bool check_witness(size_t bits, kb31_t* witness) {
        observe(witness);
        return sample_bits(bits) == 0;
    }

    __device__ __forceinline__ void
    grind(size_t bits, kb31_t* result, uint32_t* found_flag, size_t n) {
        size_t idx = threadIdx.x + blockIdx.x * blockDim.x;

        size_t original_buffer_sizes[NUM_BUFFER_SIZES];
        for (size_t j = 0; j < NUM_BUFFER_SIZES; j++) {
            original_buffer_sizes[j] = buffer_sizes[j];
        }

        __shared__ bls12_381_t shared_sponge_state[WIDTH];
        __shared__ kb31_t shared_input_buffer[INPUT_BUFFER_SIZE];
        __shared__ kb31_t shared_output_buffer[OUTPUT_BUFFER_SIZE];

        if (threadIdx.x == 0) {
            for (size_t j = 0; j < WIDTH; j++) {
                shared_sponge_state[j] = sponge_state[j];
            }
            for (size_t j = 0; j < INPUT_BUFFER_SIZE; j++) {
                shared_input_buffer[j] = input_buffer[j];
            }
            for (size_t j = 0; j < OUTPUT_BUFFER_SIZE; j++) {
                shared_output_buffer[j] = output_buffer[j];
            }
        }

        // Ensure all threads see the shared memory initialized
        __syncthreads();

        // Local copy of challenger state for each thread in each iteration.
        bls12_381_t local_sponge_state[WIDTH];
        kb31_t local_input_buffer[INPUT_BUFFER_SIZE];
        kb31_t local_output_buffer[OUTPUT_BUFFER_SIZE];
        size_t local_buffer_sizes[NUM_BUFFER_SIZES];

        cuda::atomic_ref<uint32_t, cuda::thread_scope_device> found(*found_flag);
        for (size_t i = idx; i < n && !found.load(cuda::memory_order_relaxed);
             i += blockDim.x * gridDim.x) {
            // Reset local state from shared memory.
            for (size_t j = 0; j < NUM_BUFFER_SIZES; j++) {
                local_buffer_sizes[j] = original_buffer_sizes[j];
            }
            for (size_t j = 0; j < WIDTH; j++) {
                local_sponge_state[j] = shared_sponge_state[j];
            }
            for (size_t j = 0; j < INPUT_BUFFER_SIZE; j++) {
                local_input_buffer[j] = shared_input_buffer[j];
            }
            for (size_t j = 0; j < OUTPUT_BUFFER_SIZE; j++) {
                local_output_buffer[j] = shared_output_buffer[j];
            }

            MultiField32Challenger temp_challenger = load(
                local_sponge_state, local_input_buffer, local_output_buffer, local_buffer_sizes);

            kb31_t witness = kb31_t((int)i);
            if (temp_challenger.check_witness(bits, &witness)) {
                if (found.exchange(1, cuda::memory_order_relaxed) == 0)
                    result[0] = witness;
                return;
            }
        }
    }
};