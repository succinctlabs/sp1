// Sequential lowering — DAG bytecode interpreter, dispatched block-per-tile.
//
// Optimized for SM 8.9 (RTX 4090):
//  - Inline `BC_ASSERT` + constant-folded opcodes (`BC_ADD_CONST`, `BC_SUB_CONST`,
//    `BC_CONST_SUB`, `BC_SQUARE`, `BC_CUBE`) cut register pressure to <= 16..64
//    so per-thread `regs[]` stays resident in the 128 KiB L1 cache (with MaxL1
//    carveout configured once per kernel).
//  - Bivariate round 0 (`felt_t`): 4-wide SIMD (`felt4_t`, 16-byte LDL.128/STL.128)
//    across 3 passes covering the 12 grid nodes — 4× fewer bytecode fetches,
//    switch dispatches, leaf loads, and alpha loads, plus a single-sync 12-way
//    block reduction.
//  - Univariate rounds (`ext_t` & `felt_t`, uniform `grid = (n_blocks, 1, 1)`):
//    * Small tiers (`MAX_REGS <= 16` for `ext_t`, `<= 32` for `felt_t`) run
//      fused 3-point SIMD (`{0, 2, 4}` in one bytecode pass, 1 leaf load, 1 alpha load).
//    * Larger tiers run 3 passes over `{0, 2, 4}` inside the same block so
//      `regs[MAX_REGS]` stays L1-resident while trace/bytecode/alpha stay hot in L1.
//    * Inline GKR uses the linear 2-sum trick (`S_z`, `S_o`) once per row.
//    * Single-sync 3-way block reduction.

#include "zerocheck/sequential.cuh"
#include "zerocheck/bivariate.cuh"
#include "config.cuh"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cuda_runtime_api.h>

namespace cg = cooperative_groups;

namespace {

template <typename Fn>
static void* configure_max_l1(Fn fn) {
    cudaFuncSetAttribute(
        (const void*)fn,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxL1);
    return (void*)fn;
}

// ============================================================================
// Field-polymorphic op helpers for 1-point interpreter (felt_t / ext_t)
// ============================================================================

__device__ __forceinline__ felt_t k_add_const(felt_t a, felt_t c) { return a + c; }
__device__ __forceinline__ ext_t k_add_const(ext_t a, felt_t c) { return a.add_base(c); }

__device__ __forceinline__ felt_t k_sub_const(felt_t a, felt_t c) { return a - c; }
__device__ __forceinline__ ext_t k_sub_const(ext_t a, felt_t c) { return a.sub_base(c); }

__device__ __forceinline__ felt_t k_const_sub(felt_t c, felt_t a) { return c - a; }
__device__ __forceinline__ ext_t k_const_sub(felt_t c, ext_t a) { return a.base_sub(c); }

__device__ __forceinline__ felt_t k_square(felt_t a) {
    felt_t r = a;
    r.sqr();
    return r;
}
__device__ __forceinline__ ext_t k_square(ext_t a) { return a.square(); }

__device__ __forceinline__ felt_t k_cube(felt_t a) {
    felt_t r = a;
    r.sqr();
    r *= a;
    return r;
}
__device__ __forceinline__ ext_t k_cube(ext_t a) { return a.square() * a; }

// ============================================================================
// 1-point bytecode interpreter (used by larger MAX_REGS tiers inside 3-pass loop)
// ============================================================================

template <typename K, int MAX_REGS, typename LoadLeaf>
__device__ __forceinline__ ext_t run_chunk_bytecode_1pt(
    const ChunkStatic& stc,
    const felt_t* consts,
    const felt_t* public_values,
    const ext_t* powers_of_alpha,
    K (&regs)[MAX_REGS],
    LoadLeaf load_leaf)
{
    ext_t acc = ext_t::zero();
    for (uint32_t i = 0; i < stc.n_instrs; i++) {
        DagInstr instr = stc.instrs[i];
        switch (instr.opcode) {
        case BC_LOAD_LEAF: {
            regs[instr.out] = load_leaf(stc.leaves[instr.a]);
            break;
        }
        case BC_LOAD_CONST: {
            regs[instr.out] = K(consts[instr.a]);
            break;
        }
        case BC_LOAD_PUBLIC: {
            uint32_t pv_idx = stc.publics[instr.a];
            regs[instr.out] = K(felt_t::load(public_values, pv_idx));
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
            regs[instr.out] = K::zero() - regs[instr.a];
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
            regs[instr.out] = k_add_const(regs[instr.a], consts[instr.b]);
            break;
        }
        case BC_SUB_CONST: {
            regs[instr.out] = k_sub_const(regs[instr.a], consts[instr.b]);
            break;
        }
        case BC_CONST_SUB: {
            regs[instr.out] = k_const_sub(consts[instr.b], regs[instr.a]);
            break;
        }
        case BC_SQUARE: {
            regs[instr.out] = k_square(regs[instr.a]);
            break;
        }
        case BC_CUBE: {
            regs[instr.out] = k_cube(regs[instr.a]);
            break;
        }
        default:
            __trap();
        }
    }

    for (uint32_t i = 0; i < stc.n_asserts; i++) {
        uint16_t reg = stc.assert_regs[i];
        uint32_t alpha_idx = stc.chip_alpha_offset + stc.assert_alphas[i];
        ext_t alpha = ext_t::load(powers_of_alpha, alpha_idx);
        acc += alpha * regs[reg];
    }
    return acc;
}

// ============================================================================
// 3-point SIMD interpreter (`{0, 2, 4}` evaluated together in one bytecode pass)
// ============================================================================

template <typename K>
struct k3_t {
    K v[3];
};

template <typename K, int MAX_REGS>
__device__ __forceinline__ void run_chunk_bytecode_3pt(
    const ChunkStatic& stc,
    const ChipLayout& lay,
    const K* __restrict__ trace_data,
    const felt_t* consts,
    const felt_t* public_values,
    const ext_t* powers_of_alpha,
    uint32_t row_idx,
    k3_t<K> (&regs)[MAX_REGS],
    ext_t& acc0,
    ext_t& acc1,
    ext_t& acc2)
{
    acc0 = ext_t::zero();
    acc1 = ext_t::zero();
    acc2 = ext_t::zero();
    const size_t row_off = (size_t)row_idx << 1;

    for (uint32_t i = 0; i < stc.n_instrs; i++) {
        DagInstr instr = stc.instrs[i];
        switch (instr.opcode) {
        case BC_LOAD_LEAF: {
            LeafRef leaf = stc.leaves[instr.a];
            size_t base = (leaf.source == LEAF_SOURCE_MAIN_LOCAL)
                              ? lay.main_ptr
                              : lay.preprocessed_ptr;
            size_t idx0 = base + (size_t)leaf.col * (size_t)lay.height + row_off;
            K z = K::load(trace_data, idx0);
            K o = K::load(trace_data, idx0 + 1);
            K d2 = o - z;
            d2 = d2 + d2;
            K v1 = z + d2;
            k3_t<K> r;
            r.v[0] = z;
            r.v[1] = v1;
            r.v[2] = v1 + d2;
            regs[instr.out] = r;
            break;
        }
        case BC_LOAD_CONST: {
            K c(consts[instr.a]);
            k3_t<K> r = {{c, c, c}};
            regs[instr.out] = r;
            break;
        }
        case BC_LOAD_PUBLIC: {
            uint32_t pv_idx = stc.publics[instr.a];
            K p(felt_t::load(public_values, pv_idx));
            k3_t<K> r = {{p, p, p}};
            regs[instr.out] = r;
            break;
        }
        case BC_ADD_F: {
            k3_t<K> a = regs[instr.a];
            k3_t<K> b = regs[instr.b];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = a.v[k] + b.v[k];
            regs[instr.out] = r;
            break;
        }
        case BC_SUB_F: {
            k3_t<K> a = regs[instr.a];
            k3_t<K> b = regs[instr.b];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = a.v[k] - b.v[k];
            regs[instr.out] = r;
            break;
        }
        case BC_MUL_F: {
            k3_t<K> a = regs[instr.a];
            k3_t<K> b = regs[instr.b];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = a.v[k] * b.v[k];
            regs[instr.out] = r;
            break;
        }
        case BC_MUL_CONST: {
            k3_t<K> a = regs[instr.a];
            felt_t c = consts[instr.b];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = a.v[k] * c;
            regs[instr.out] = r;
            break;
        }
        case BC_NEG_F: {
            k3_t<K> a = regs[instr.a];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = K::zero() - a.v[k];
            regs[instr.out] = r;
            break;
        }
        case BC_ASSERT: {
            uint32_t alpha_idx =
                stc.chip_alpha_offset + (((uint32_t)instr.out << 16) | (uint32_t)instr.b);
            ext_t alpha = ext_t::load(powers_of_alpha, alpha_idx);
            k3_t<K> a = regs[instr.a];
            acc0 += alpha * a.v[0];
            acc1 += alpha * a.v[1];
            acc2 += alpha * a.v[2];
            break;
        }
        case BC_ADD_CONST: {
            k3_t<K> a = regs[instr.a];
            felt_t c = consts[instr.b];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = k_add_const(a.v[k], c);
            regs[instr.out] = r;
            break;
        }
        case BC_SUB_CONST: {
            k3_t<K> a = regs[instr.a];
            felt_t c = consts[instr.b];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = k_sub_const(a.v[k], c);
            regs[instr.out] = r;
            break;
        }
        case BC_CONST_SUB: {
            k3_t<K> a = regs[instr.a];
            felt_t c = consts[instr.b];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = k_const_sub(c, a.v[k]);
            regs[instr.out] = r;
            break;
        }
        case BC_SQUARE: {
            k3_t<K> a = regs[instr.a];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = k_square(a.v[k]);
            regs[instr.out] = r;
            break;
        }
        case BC_CUBE: {
            k3_t<K> a = regs[instr.a];
            k3_t<K> r;
#pragma unroll
            for (int k = 0; k < 3; k++) r.v[k] = k_cube(a.v[k]);
            regs[instr.out] = r;
            break;
        }
        default:
            __trap();
        }
    }

    for (uint32_t i = 0; i < stc.n_asserts; i++) {
        uint16_t reg = stc.assert_regs[i];
        uint32_t alpha_idx = stc.chip_alpha_offset + stc.assert_alphas[i];
        ext_t alpha = ext_t::load(powers_of_alpha, alpha_idx);
        k3_t<K> a = regs[reg];
        acc0 += alpha * a.v[0];
        acc1 += alpha * a.v[1];
        acc2 += alpha * a.v[2];
    }
}

// Inline GKR 2-sum helper for narrow carrier chips.
template <typename K>
__device__ __forceinline__ void accumulate_inline_gkr_3pt(
    const ChunkStatic& stc,
    const ChipLayout& lay,
    const K* __restrict__ trace_data,
    const ext_t* __restrict__ gkr_powers,
    uint32_t row_idx,
    ext_t& acc0,
    ext_t& acc1,
    ext_t& acc2)
{
    if (stc.gkr_main_width == 0u && stc.gkr_prep_width == 0u) {
        return;
    }
    ext_t gz = ext_t::zero();
    ext_t go = ext_t::zero();
    const size_t row_off = (size_t)row_idx << 1;
    for (uint32_t i = 0; i < stc.gkr_main_width; i++) {
        const size_t idx0 = lay.main_ptr + (size_t)i * (size_t)lay.height + row_off;
        ext_t gp = ext_t::load(gkr_powers, i);
        gz += gp * K::load(trace_data, idx0);
        go += gp * K::load(trace_data, idx0 + 1);
    }
    for (uint32_t i = 0; i < stc.gkr_prep_width; i++) {
        const size_t idx0 = lay.preprocessed_ptr + (size_t)i * (size_t)lay.height + row_off;
        ext_t gp = ext_t::load(gkr_powers, stc.gkr_main_width + i);
        gz += gp * K::load(trace_data, idx0);
        go += gp * K::load(trace_data, idx0 + 1);
    }
    ext_t gd2 = go - gz;
    gd2 = gd2 + gd2;
    ext_t g1 = gz + gd2;
    acc0 += gz;
    acc1 += g1;
    acc2 += g1 + gd2;
}

// Single-sync 3-way block reduction for univariate kernels (`grid = (n_blocks, 1, 1)`).
__device__ __forceinline__ void block_reduce_store_3pt(
    ext_t thread_acc0,
    ext_t thread_acc1,
    ext_t thread_acc2,
    const ext_t* __restrict__ powers_of_lambda,
    uint32_t chip_idx,
    ext_t* __restrict__ partials)
{
    __shared__ ext_t s_warp[3][8];  // supports blockDim.x <= 256
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    ext_t w0 = cg::reduce(warp, thread_acc0, cg::plus<ext_t>());
    ext_t w1 = cg::reduce(warp, thread_acc1, cg::plus<ext_t>());
    ext_t w2 = cg::reduce(warp, thread_acc2, cg::plus<ext_t>());
    if (lane == 0) {
        s_warp[0][warp_id] = w0;
        s_warp[1][warp_id] = w1;
        s_warp[2][warp_id] = w2;
    }
    __syncthreads();

    if (threadIdx.x < 3u) {
        ext_t sum = ext_t::zero();
        for (int w = 0; w < nwarps; w++) {
            sum += s_warp[threadIdx.x][w];
        }
        ext_t lambda = ext_t::load(powers_of_lambda, chip_idx);
        ext_t::store(partials, blockIdx.x * 3u + threadIdx.x, sum * lambda);
    }
}

// 1-point parallel univariate kernel (`grid = (n_blocks, 1, 3)`, `e = blockIdx.z`).
// Runs all 3 eval points concurrently across SMs, skips loading `o` for e==0,
// and keeps per-thread stack 3× smaller than fused3 for larger MAX_REGS tiers
// and small/tail rounds.
template <typename K, int MAX_REGS>
__global__ void zerocheck_fused_sequential_1pt(
    const BlockDispatch* __restrict__ dispatch,
    const ChunkStatic* __restrict__ chunk_static,
    const ChipLayout* __restrict__ chip_layouts,
    const K* __restrict__ trace_data,
    const felt_t* __restrict__ public_values,
    const ext_t* __restrict__ powers_of_alpha,
    const ext_t* __restrict__ partial_lagrange,
    const ext_t* __restrict__ powers_of_lambda,
    const ext_t* __restrict__ gkr_powers,
    uint32_t rest_point_dim,
    ext_t* __restrict__ partials
) {
    BlockDispatch disp = dispatch[blockIdx.x];
    ChunkStatic stc = chunk_static[disp.chunk_id];
    ChipLayout lay = chip_layouts[stc.chip_idx];
    const felt_t* consts = reinterpret_cast<const felt_t*>(stc.consts);
    const int e = blockIdx.z;

    const uint32_t row_limit = 1u << rest_point_dim;
    const uint32_t raw_end = disp.row_offset + disp.n_rows;
    const uint32_t row_end = raw_end < row_limit ? raw_end : row_limit;

    K regs[MAX_REGS];
    ext_t thread_acc = ext_t::zero();

    for (uint32_t row_idx = disp.row_offset + threadIdx.x;
         row_idx < row_end;
         row_idx += blockDim.x)
    {
        ext_t acc = run_chunk_bytecode_1pt<K, MAX_REGS>(
            stc, consts, public_values, powers_of_alpha, regs, [&](LeafRef leaf) {
                size_t base = (leaf.source == LEAF_SOURCE_MAIN_LOCAL)
                                  ? lay.main_ptr
                                  : lay.preprocessed_ptr;
                return interp_load_pair(trace_data, base, leaf.col, lay.height, row_idx, e);
            });

        if (stc.gkr_main_width != 0u || stc.gkr_prep_width != 0u) {
            for (uint32_t i = 0; i < stc.gkr_main_width; i++) {
                K v = interp_load_pair(trace_data, lay.main_ptr, i, lay.height, row_idx, e);
                acc += ext_t::load(gkr_powers, i) * v;
            }
            for (uint32_t i = 0; i < stc.gkr_prep_width; i++) {
                K v = interp_load_pair(trace_data, lay.preprocessed_ptr, i, lay.height, row_idx, e);
                acc += ext_t::load(gkr_powers, stc.gkr_main_width + i) * v;
            }
        }

        ext_t eq = ext_t::load(partial_lagrange, row_idx);
        thread_acc += acc * eq;
    }

    __shared__ ext_t s_warp[8];  // supports blockDim.x <= 256
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    ext_t w = cg::reduce(warp, thread_acc, cg::plus<ext_t>());
    if (lane == 0) {
        s_warp[warp_id] = w;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        ext_t sum = ext_t::zero();
        for (int i = 0; i < nwarps; i++) {
            sum += s_warp[i];
        }
        ext_t lambda = ext_t::load(powers_of_lambda, stc.chip_idx);
        ext_t::store(partials, blockIdx.x * 3u + (uint32_t)e, sum * lambda);
    }
}

// 3-point SIMD fused univariate kernel (`grid = (n_blocks, 1, 1)`).
// Evaluates {0, 2, 4} in a single bytecode pass for small MAX_REGS tiers on
// saturated rounds where all SMs are busy.
template <typename K, int MAX_REGS>
__global__ void zerocheck_fused_sequential_fused3(
    const BlockDispatch* __restrict__ dispatch,
    const ChunkStatic* __restrict__ chunk_static,
    const ChipLayout* __restrict__ chip_layouts,
    const K* __restrict__ trace_data,
    const felt_t* __restrict__ public_values,
    const ext_t* __restrict__ powers_of_alpha,
    const ext_t* __restrict__ partial_lagrange,
    const ext_t* __restrict__ powers_of_lambda,
    const ext_t* __restrict__ gkr_powers,
    uint32_t rest_point_dim,
    ext_t* __restrict__ partials
) {
    BlockDispatch disp = dispatch[blockIdx.x];
    ChunkStatic stc = chunk_static[disp.chunk_id];
    ChipLayout lay = chip_layouts[stc.chip_idx];
    const felt_t* consts = reinterpret_cast<const felt_t*>(stc.consts);

    const uint32_t row_limit = 1u << rest_point_dim;
    const uint32_t raw_end = disp.row_offset + disp.n_rows;
    const uint32_t row_end = raw_end < row_limit ? raw_end : row_limit;

    k3_t<K> regs[MAX_REGS];
    ext_t thread_acc0 = ext_t::zero();
    ext_t thread_acc1 = ext_t::zero();
    ext_t thread_acc2 = ext_t::zero();

    for (uint32_t row_idx = disp.row_offset + threadIdx.x;
         row_idx < row_end;
         row_idx += blockDim.x)
    {
        ext_t acc0, acc1, acc2;
        run_chunk_bytecode_3pt<K, MAX_REGS>(
            stc, lay, trace_data, consts, public_values, powers_of_alpha,
            row_idx, regs, acc0, acc1, acc2);
        accumulate_inline_gkr_3pt<K>(
            stc, lay, trace_data, gkr_powers, row_idx, acc0, acc1, acc2);
        ext_t eq = ext_t::load(partial_lagrange, row_idx);
        thread_acc0 += acc0 * eq;
        thread_acc1 += acc1 * eq;
        thread_acc2 += acc2 * eq;
    }

    block_reduce_store_3pt(
        thread_acc0, thread_acc1, thread_acc2, powers_of_lambda, stc.chip_idx, partials);
}

// ============================================================================
// 4-wide SIMD Bivariate variant — fused first-two-rounds evaluation.
//
// Evaluates the 12 non-boolean grid nodes of `{0, 1, 2, 4}^2` in 3 passes of
// 4 nodes (`felt4_t`, 16-byte aligned for LDL.128/STL.128):
//   pass 0: (0,2), (0,4), (1,2), (1,4)
//   pass 1: (2,0), (2,1), (2,2), (2,4)
//   pass 2: (4,0), (4,1), (4,2), (4,4)
// ============================================================================

struct alignas(16) felt4_t {
    felt_t v[4];
};

__device__ __forceinline__ felt4_t load_leaf_quad4(
    const felt_t* __restrict__ trace_data,
    size_t base,
    uint32_t col,
    uint32_t height,
    uint32_t quad_idx,
    bool full_quad,
    int pass)
{
    const size_t quad_base = base + (size_t)col * (size_t)height + ((size_t)quad_idx << 2);
    // `base` and `height` are always even, so `quad_base` is always 8-byte aligned.
    uint2 lo = *reinterpret_cast<const uint2*>(trace_data + quad_base);
    felt_t r00(lo.x), r01(lo.y);
    felt_t r10 = felt_t::zero(), r11 = felt_t::zero();
    if (full_quad) {
        uint2 hi = *reinterpret_cast<const uint2*>(trace_data + quad_base + 2);
        r10 = felt_t(hi.x);
        r11 = felt_t(hi.y);
    }

    felt4_t out;
    if (pass == 0) {
        // Nodes 0..3: (0,2), (0,4), (1,2), (1,4)
        felt_t d0 = r01 - r00;
        d0 = d0 + d0;
        felt_t v0 = r00 + d0;
        out.v[0] = v0;
        out.v[1] = v0 + d0;
        felt_t d1 = r11 - r10;
        d1 = d1 + d1;
        felt_t v2 = r10 + d1;
        out.v[2] = v2;
        out.v[3] = v2 + d1;
    } else if (pass == 1) {
        // Nodes 4..7: (2,0), (2,1), (2,2), (2,4)
        felt_t dx0 = r10 - r00;
        dx0 = dx0 + dx0;
        felt_t p0 = r00 + dx0;
        felt_t dx1 = r11 - r01;
        dx1 = dx1 + dx1;
        felt_t p1 = r01 + dx1;
        felt_t dp = p1 - p0;
        dp = dp + dp;
        felt_t p2 = p0 + dp;
        out.v[0] = p0;
        out.v[1] = p1;
        out.v[2] = p2;
        out.v[3] = p2 + dp;
    } else {
        // Nodes 8..11: (4,0), (4,1), (4,2), (4,4)
        felt_t dx0 = r10 - r00;
        dx0 = dx0 + dx0;
        dx0 = dx0 + dx0;
        felt_t p0 = r00 + dx0;
        felt_t dx1 = r11 - r01;
        dx1 = dx1 + dx1;
        dx1 = dx1 + dx1;
        felt_t p1 = r01 + dx1;
        felt_t dp = p1 - p0;
        dp = dp + dp;
        felt_t p2 = p0 + dp;
        out.v[0] = p0;
        out.v[1] = p1;
        out.v[2] = p2;
        out.v[3] = p2 + dp;
    }
    return out;
}

template <int MAX_REGS>
__global__ void zerocheck_fused_sequential_bivariate(
    const BlockDispatch* __restrict__ dispatch,
    const ChunkStatic* __restrict__ chunk_static,
    const ChipLayout* __restrict__ chip_layouts,
    const felt_t* __restrict__ trace_data,
    const felt_t* __restrict__ public_values,
    const ext_t* __restrict__ powers_of_alpha,
    const ext_t* __restrict__ partial_lagrange,
    const ext_t* __restrict__ powers_of_lambda,
    uint32_t rest_point_dim,
    ext_t* __restrict__ partials
) {
    BlockDispatch disp = dispatch[blockIdx.x];
    ChunkStatic stc = chunk_static[disp.chunk_id];
    ChipLayout lay = chip_layouts[stc.chip_idx];
    const felt_t* consts = reinterpret_cast<const felt_t*>(stc.consts);

    const uint32_t quad_limit = 1u << rest_point_dim;
    const uint32_t raw_end = disp.row_offset + disp.n_rows;
    const uint32_t quad_end = raw_end < quad_limit ? raw_end : quad_limit;

    felt4_t regs[MAX_REGS];
    __shared__ ext_t s_warp[BIVARIATE_NUM_NODES][8];  // supports blockDim.x <= 256
    auto block = cg::this_thread_block();
    auto warp = cg::tiled_partition<32>(block);
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = blockDim.x >> 5;

    // Outer loop over the 3 passes of 4 nodes keeps only 4 ext_t accumulators
    // in registers (no thread_acc[12] local-memory array) and a single copy of
    // the interpreter loop in SASS.
#pragma unroll 1
    for (int pass = 0; pass < 3; pass++) {
        ext_t t0 = ext_t::zero();
        ext_t t1 = ext_t::zero();
        ext_t t2 = ext_t::zero();
        ext_t t3 = ext_t::zero();

        for (uint32_t quad_idx = disp.row_offset + threadIdx.x;
             quad_idx < quad_end;
             quad_idx += blockDim.x)
        {
            const bool full_quad = ((quad_idx << 2) | 3u) < lay.height;
            ext_t acc0 = ext_t::zero();
            ext_t acc1 = ext_t::zero();
            ext_t acc2 = ext_t::zero();
            ext_t acc3 = ext_t::zero();

            for (uint32_t i = 0; i < stc.n_instrs; i++) {
                DagInstr instr = stc.instrs[i];
                switch (instr.opcode) {
                case BC_LOAD_LEAF: {
                    LeafRef leaf = stc.leaves[instr.a];
                    size_t base = (leaf.source == LEAF_SOURCE_MAIN_LOCAL)
                                      ? lay.main_ptr
                                      : lay.preprocessed_ptr;
                    regs[instr.out] = load_leaf_quad4(
                        trace_data, base, leaf.col, lay.height, quad_idx, full_quad, pass);
                    break;
                }
                case BC_LOAD_CONST: {
                    felt_t c = consts[instr.a];
                    felt4_t r = {{c, c, c, c}};
                    regs[instr.out] = r;
                    break;
                }
                case BC_LOAD_PUBLIC: {
                    uint32_t pv_idx = stc.publics[instr.a];
                    felt_t p = felt_t::load(public_values, pv_idx);
                    felt4_t r = {{p, p, p, p}};
                    regs[instr.out] = r;
                    break;
                }
                case BC_ADD_F: {
                    felt4_t a = regs[instr.a];
                    felt4_t b = regs[instr.b];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = a.v[k] + b.v[k];
                    regs[instr.out] = r;
                    break;
                }
                case BC_SUB_F: {
                    felt4_t a = regs[instr.a];
                    felt4_t b = regs[instr.b];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = a.v[k] - b.v[k];
                    regs[instr.out] = r;
                    break;
                }
                case BC_MUL_F: {
                    felt4_t a = regs[instr.a];
                    felt4_t b = regs[instr.b];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = a.v[k] * b.v[k];
                    regs[instr.out] = r;
                    break;
                }
                case BC_MUL_CONST: {
                    felt4_t a = regs[instr.a];
                    felt_t c = consts[instr.b];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = a.v[k] * c;
                    regs[instr.out] = r;
                    break;
                }
                case BC_NEG_F: {
                    felt4_t a = regs[instr.a];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = felt_t::zero() - a.v[k];
                    regs[instr.out] = r;
                    break;
                }
                case BC_ASSERT: {
                    uint32_t alpha_idx =
                        stc.chip_alpha_offset + (((uint32_t)instr.out << 16) | (uint32_t)instr.b);
                    ext_t alpha = ext_t::load(powers_of_alpha, alpha_idx);
                    felt4_t a = regs[instr.a];
                    acc0 += alpha * a.v[0];
                    acc1 += alpha * a.v[1];
                    acc2 += alpha * a.v[2];
                    acc3 += alpha * a.v[3];
                    break;
                }
                case BC_ADD_CONST: {
                    felt4_t a = regs[instr.a];
                    felt_t c = consts[instr.b];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = a.v[k] + c;
                    regs[instr.out] = r;
                    break;
                }
                case BC_SUB_CONST: {
                    felt4_t a = regs[instr.a];
                    felt_t c = consts[instr.b];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = a.v[k] - c;
                    regs[instr.out] = r;
                    break;
                }
                case BC_CONST_SUB: {
                    felt4_t a = regs[instr.a];
                    felt_t c = consts[instr.b];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = c - a.v[k];
                    regs[instr.out] = r;
                    break;
                }
                case BC_SQUARE: {
                    felt4_t a = regs[instr.a];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = k_square(a.v[k]);
                    regs[instr.out] = r;
                    break;
                }
                case BC_CUBE: {
                    felt4_t a = regs[instr.a];
                    felt4_t r;
#pragma unroll
                    for (int k = 0; k < 4; k++) r.v[k] = k_cube(a.v[k]);
                    regs[instr.out] = r;
                    break;
                }
                default:
                    __trap();
                }
            }

            for (uint32_t i = 0; i < stc.n_asserts; i++) {
                uint16_t reg = stc.assert_regs[i];
                uint32_t alpha_idx = stc.chip_alpha_offset + stc.assert_alphas[i];
                ext_t alpha = ext_t::load(powers_of_alpha, alpha_idx);
                felt4_t a = regs[reg];
                acc0 += alpha * a.v[0];
                acc1 += alpha * a.v[1];
                acc2 += alpha * a.v[2];
                acc3 += alpha * a.v[3];
            }

            const ext_t eq = ext_t::load(partial_lagrange, quad_idx);
            t0 += acc0 * eq;
            t1 += acc1 * eq;
            t2 += acc2 * eq;
            t3 += acc3 * eq;
        }

        // Write this pass's 4 warp sums into disjoint shared slots — no sync needed yet.
        ext_t w0 = cg::reduce(warp, t0, cg::plus<ext_t>());
        ext_t w1 = cg::reduce(warp, t1, cg::plus<ext_t>());
        ext_t w2 = cg::reduce(warp, t2, cg::plus<ext_t>());
        ext_t w3 = cg::reduce(warp, t3, cg::plus<ext_t>());
        if (lane == 0) {
            const int base_e = pass * 4;
            s_warp[base_e + 0][warp_id] = w0;
            s_warp[base_e + 1][warp_id] = w1;
            s_warp[base_e + 2][warp_id] = w2;
            s_warp[base_e + 3][warp_id] = w3;
        }
    }

    __syncthreads();
    if (threadIdx.x < (uint32_t)BIVARIATE_NUM_NODES) {
        ext_t sum = ext_t::zero();
        for (int w = 0; w < nwarps; w++) {
            sum += s_warp[threadIdx.x][w];
        }
        ext_t lambda = ext_t::load(powers_of_lambda, stc.chip_idx);
        ext_t::store(partials, blockIdx.x * BIVARIATE_NUM_NODES + threadIdx.x, sum * lambda);
    }
}

}  // namespace

// Univariate 1-point parallel entry points (`grid = (n_blocks, 1, 3)`).
extern "C" void* zerocheck_fused_sequential_kb_8_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 8>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_kb_16_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 16>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_kb_32_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 32>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_kb_64_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 64>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_kb_128_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 128>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_kb_256_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 256>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_kb_512_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 512>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_kb_1024_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<felt_t, 1024>);
    return p;
}

extern "C" void* zerocheck_fused_sequential_ext_8_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 8>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_ext_16_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 16>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_ext_32_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 32>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_ext_64_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 64>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_ext_128_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 128>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_ext_256_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 256>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_ext_512_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 512>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_ext_1024_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_1pt<ext_t, 1024>);
    return p;
}

// Univariate 3-point SIMD fused entry points (`grid = (n_blocks, 1, 1)`).
extern "C" void* zerocheck_fused_sequential_fused3_kb_8_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_fused3<felt_t, 8>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_fused3_kb_16_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_fused3<felt_t, 16>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_fused3_ext_8_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_fused3<ext_t, 8>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_fused3_ext_16_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_fused3<ext_t, 16>);
    return p;
}

// Bivariate (fused first-two-rounds) entry points.
extern "C" void* zerocheck_fused_sequential_bivariate_kb_8_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<8>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_bivariate_kb_16_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<16>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_bivariate_kb_32_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<32>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_bivariate_kb_64_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<64>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_bivariate_kb_128_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<128>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_bivariate_kb_256_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<256>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_bivariate_kb_512_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<512>);
    return p;
}
extern "C" void* zerocheck_fused_sequential_bivariate_kb_1024_kernel() {
    static void* p = configure_max_l1(zerocheck_fused_sequential_bivariate<1024>);
    return p;
}
