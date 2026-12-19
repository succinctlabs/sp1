// Shared helpers for the fused first-two-rounds ("bivariate") zerocheck.
//
// The first two sumcheck rounds are proven from a single pass over the
// base-field trace: the round polynomial is evaluated as a *bivariate* in the
// last two variables `(X, Y)` on the grid `{0, 1, 2, 4}^2`. Rows are consumed
// in quadruples (element index `4·quad + 2·X + Y`); the four boolean nodes
// `X, Y ∈ {0, 1}` need no constraint evaluation (constraints vanish on real
// rows and the padded-row values cancel exactly against the geq correction),
// leaving the 12 non-boolean nodes below.
//
// The node order MUST match `sp1_hypercube::prover::ZEROCHECK_CONSTRAINT_NODES`
// (with `ZEROCHECK_NODE_XS = [0, 1, 2, 4]`), which the host uses to assemble
// the grid and interpolate the two round messages.

#pragma once

#include "config.cuh"
#include <cstdint>

// Number of non-boolean grid nodes evaluated by the constraint kernels; also
// the output stride of every bivariate partials buffer.
constexpr int BIVARIATE_NUM_NODES = 12;

// Number of boolean corner nodes swept by the GKR corner kernel.
constexpr int BIVARIATE_NUM_CORNERS = 4;

// Grid indices `(ix, iy)` in {0, 1, 2, 3} corresponding to coordinates {0, 1, 2, -1}.
struct BivariateNode {
    uint32_t ix;
    uint32_t iy;
};

// Node table — must match ZEROCHECK_CONSTRAINT_NODES with ZEROCHECK_NODE_XS = [0, 1, 2, -1]:
//   [(0,2),(0,-1),(1,2),(1,-1),(2,0),(2,1),(2,2),(2,-1),(-1,0),(-1,1),(-1,2),(-1,-1)]
// `e` is uniform per block/warp, so the switch never diverges.
__device__ __forceinline__ BivariateNode bivariate_node(int e) {
    switch (e) {
    case 0:  return {0u, 2u};
    case 1:  return {0u, 3u};
    case 2:  return {1u, 2u};
    case 3:  return {1u, 3u};
    case 4:  return {2u, 0u};
    case 5:  return {2u, 1u};
    case 6:  return {2u, 2u};
    case 7:  return {2u, 3u};
    case 8:  return {3u, 0u};
    case 9:  return {3u, 1u};
    case 10: return {3u, 2u};
    default: return {3u, 3u};
    }
}

// 1D linear interpolation of `(v0, v1)` at node code in {0, 1, 2, 3} -> {0, 1, 2, -1}.
template <typename K>
__device__ __forceinline__ K bivariate_lin_interp(K v0, K v1, uint32_t code) {
    switch (code) {
    case 0u: return v0;
    case 1u: return v1;
    case 2u: return (v1 + v1) - v0;
    default: return (v0 + v0) - v1;  // -1
    }
}

// Bilinear interpolation of a quadruple's corner values at node `nd` in {0, 1, 2, -1}^2,
// where `r[2x + y]` is the value at boolean point `(x, y)`.
template <typename K>
__device__ __forceinline__ K bivariate_interp(K r00, K r01, K r10, K r11, BivariateNode nd) {
    K t0 = bivariate_lin_interp(r00, r01, nd.iy);
    K t1 = bivariate_lin_interp(r10, r11, nd.iy);
    return bivariate_lin_interp(t0, t1, nd.ix);
}

// Load one column's row quadruple `4·quad .. 4·quad + 3` and bilinearly
// interpolate it at grid node `nd`. `full_quad` guards rows 2 and 3, which
// can be missing from a chip's last quadruple (heights are even but not
// necessarily multiples of four); the missing rows are zero, matching the
// virtual zero padding of the trace MLE — an unguarded load would land in
// the next column's data.
//
// The column-stride math is 64-bit: with u32 × u32 the product wraps for
// chips approaching `2^32 / height` columns. See review #6.
template <typename K>
__device__ __forceinline__ K interp_load_quad(
    const K* trace_data, size_t base, uint32_t col, uint32_t height,
    uint32_t quad_idx, bool full_quad, BivariateNode nd)
{
    const size_t col_off = (size_t)col * (size_t)height;
    const size_t quad_base = base + col_off + ((size_t)quad_idx << 2);
    K r00 = K::load(trace_data, quad_base);
    K r01 = K::load(trace_data, quad_base + 1);
    K r10 = K::zero();
    K r11 = K::zero();
    if (full_quad) {
        r10 = K::load(trace_data, quad_base + 2);
        r11 = K::load(trace_data, quad_base + 3);
    }
    return bivariate_interp(r00, r01, r10, r11, nd);
}
