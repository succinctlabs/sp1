// Per-chunk `padded_row_adjustment` kernel + on-device per-chip reduction.
// See `pad_adj.cuh`.

#include "zerocheck/pad_adj.cuh"
#include "zerocheck/sequential.cuh"  // ChunkStatic, DagInstr, LeafRef, BcOp
#include "config.cuh"

#include <cstdint>

namespace {

template <int MAX_REGS>
__global__ void zerocheck_pad_adj(
    const ChunkStatic* __restrict__ chunk_static,
    uint32_t n_chunks,
    const felt_t* __restrict__ public_values,
    const ext_t* __restrict__ powers_of_alpha,
    ext_t* __restrict__ output  // one ext_t per chunk
) {
    uint32_t chunk_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (chunk_idx >= n_chunks) {
        return;
    }
    ChunkStatic stc = chunk_static[chunk_idx];
    const felt_t* consts = reinterpret_cast<const felt_t*>(stc.consts);

    // Run the bytecode at the all-zero trace: LOAD_LEAF returns 0, every
    // other op behaves normally.
    felt_t regs[MAX_REGS];
    ext_t acc = ext_t::zero();
    for (uint32_t i = 0; i < stc.n_instrs; i++) {
        DagInstr instr = stc.instrs[i];
        switch (instr.opcode) {
        case BC_LOAD_LEAF: {
            regs[instr.out] = felt_t::zero();
            break;
        }
        case BC_LOAD_CONST: {
            regs[instr.out] = consts[instr.a];
            break;
        }
        case BC_LOAD_PUBLIC: {
            uint32_t pv_idx = stc.publics[instr.a];
            regs[instr.out] = felt_t::load(public_values, pv_idx);
            break;
        }
        case BC_ADD_F: {
            regs[instr.out] = regs[instr.a] + regs[instr.b];
            break;
        }
        case BC_SUB_F: {
            regs[instr.out] = regs[instr.a] - regs[instr.b];
            break;
        }
        case BC_MUL_F: {
            regs[instr.out] = regs[instr.a] * regs[instr.b];
            break;
        }
        case BC_MUL_CONST: {
            regs[instr.out] = regs[instr.a] * consts[instr.b];
            break;
        }
        case BC_NEG_F: {
            regs[instr.out] = felt_t::zero() - regs[instr.a];
            break;
        }
        case BC_ASSERT: {
            uint32_t alpha_idx =
                stc.chip_alpha_offset + (((uint32_t)instr.out << 16) | (uint32_t)instr.b);
            ext_t alpha = ext_t::load(powers_of_alpha, alpha_idx);
            acc += alpha * regs[instr.a];
            break;
        }
        case BC_ADD_CONST: {
            regs[instr.out] = regs[instr.a] + consts[instr.b];
            break;
        }
        case BC_SUB_CONST: {
            regs[instr.out] = regs[instr.a] - consts[instr.b];
            break;
        }
        case BC_CONST_SUB: {
            regs[instr.out] = consts[instr.b] - regs[instr.a];
            break;
        }
        case BC_SQUARE: {
            felt_t v = regs[instr.a];
            v.sqr();
            regs[instr.out] = v;
            break;
        }
        case BC_CUBE: {
            felt_t v = regs[instr.a];
            felt_t sq = v;
            sq.sqr();
            regs[instr.out] = sq * v;
            break;
        }
        default:
            __trap();
        }
    }

    // Legacy tail asserts (empty when inline BC_ASSERT is used).
    for (uint32_t i = 0; i < stc.n_asserts; i++) {
        uint16_t reg = stc.assert_regs[i];
        uint32_t alpha_idx = stc.chip_alpha_offset + stc.assert_alphas[i];
        ext_t alpha = ext_t::load(powers_of_alpha, alpha_idx);
        acc += alpha * regs[reg];
    }

    ext_t::store(output, chunk_idx, acc);
}

// One thread per chip sums its sequential chunks' `per_chunk` outputs into
// `chip_pad_adj[chip_idx]`. Eliminates the D2H/H2D round-trip at shard init.
__global__ void zerocheck_reduce_pad_adj(
    const ext_t* __restrict__ per_chunk,
    const uint32_t* __restrict__ chip_chunk_offsets,
    const uint32_t* __restrict__ chip_chunk_indices,
    uint32_t n_chips,
    ext_t* __restrict__ chip_pad_adj
) {
    uint32_t chip_idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (chip_idx >= n_chips) {
        return;
    }
    uint32_t start = chip_chunk_offsets[chip_idx];
    uint32_t end = chip_chunk_offsets[chip_idx + 1u];
    ext_t sum = ext_t::zero();
    for (uint32_t k = start; k < end; k++) {
        sum += ext_t::load(per_chunk, chip_chunk_indices[k]);
    }
    ext_t::store(chip_pad_adj, chip_idx, sum);
}

}  // namespace

extern "C" void* zerocheck_pad_adj_8_kernel() {
    return (void*)zerocheck_pad_adj<8>;
}
extern "C" void* zerocheck_pad_adj_16_kernel() {
    return (void*)zerocheck_pad_adj<16>;
}
extern "C" void* zerocheck_pad_adj_32_kernel() {
    return (void*)zerocheck_pad_adj<32>;
}
extern "C" void* zerocheck_pad_adj_64_kernel() {
    return (void*)zerocheck_pad_adj<64>;
}
extern "C" void* zerocheck_pad_adj_128_kernel() {
    return (void*)zerocheck_pad_adj<128>;
}
extern "C" void* zerocheck_pad_adj_256_kernel() {
    return (void*)zerocheck_pad_adj<256>;
}
extern "C" void* zerocheck_pad_adj_512_kernel() {
    return (void*)zerocheck_pad_adj<512>;
}
extern "C" void* zerocheck_pad_adj_1024_kernel() {
    return (void*)zerocheck_pad_adj<1024>;
}
extern "C" void* zerocheck_reduce_pad_adj_kernel() {
    return (void*)zerocheck_reduce_pad_adj;
}
