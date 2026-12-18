#include "sp1-gpu-cbindgen.hpp"
#include "fields/kb31_t.cuh"

#include <stdint.h>

namespace {

// Coalesced column-major tracegen for Recursion `MemoryVarChip<F, VAR_EVENTS_PER_ROW>`.
// Input `events` is a contiguous array of `nb_events` `MemEvent<kb31_t>` (each = 4 felts),
// packed `var_events_per_row` events per row -> `width = 4 * var_events_per_row` columns.
// Rows/entries beyond `nb_events` are zero-filled directly so no prior memset is needed.
__global__ void recursion_mem_var_generate_trace_koala_bear_kernel_impl(
    kb31_t* __restrict__ trace,
    uintptr_t trace_height,
    const kb31_t* __restrict__ events,
    uintptr_t nb_events,
    uintptr_t var_events_per_row) {
    constexpr uint32_t TILE_ROWS = 32u;
    constexpr uint32_t BLOCK_ROWS = 256u;
    // Fast tiled path for small widths (width <= 16, e.g. VAR_EVENTS_PER_ROW in {1, 2, 4}).
    const size_t width = var_events_per_row * 4u;
    const size_t total_valid_felts = nb_events * 4u;

    if (width <= 16u) {
        // 8 warps x 32 rows/warp = 256 rows per block; each warp transposes a [32][width] tile
        // through shared memory so both global loads (row-major) and global stores (column-major)
        // are 100% coalesced.
        __shared__ uint32_t s_tile[8][TILE_ROWS][17];
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t lane = threadIdx.x & 31u;
        const size_t warp_row_base =
            static_cast<size_t>(blockIdx.x) * BLOCK_ROWS + static_cast<size_t>(warp) * TILE_ROWS;
        if (warp_row_base >= trace_height) {
            return;
        }
        const size_t rows_in_tile =
            (warp_row_base + TILE_ROWS <= trace_height) ? TILE_ROWS : (trace_height - warp_row_base);
        const size_t tile_felts = rows_in_tile * width;
        const size_t base_felt = warp_row_base * width;

        // Coalesced load of [rows_in_tile][width] into SMEM.
        for (size_t idx = lane; idx < tile_felts; idx += 32u) {
            const size_t global_felt = base_felt + idx;
            const uint32_t r = static_cast<uint32_t>(idx / width);
            const uint32_t c = static_cast<uint32_t>(idx - static_cast<size_t>(r) * width);
            s_tile[warp][r][c] = (global_felt < total_valid_felts) ? events[global_felt].val : 0u;
        }
        __syncwarp();

        // Coalesced column-major store of [width][rows_in_tile] to trace.
        if (lane < rows_in_tile) {
            const size_t out_row = warp_row_base + lane;
            for (size_t c = 0; c < width; ++c) {
                trace[c * trace_height + out_row] = kb31_t(s_tile[warp][lane][c]);
            }
        }
    } else {
        const size_t row = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (row >= trace_height) {
            return;
        }
        const size_t row_base = row * width;
        for (size_t c = 0; c < width; ++c) {
            const size_t g = row_base + c;
            trace[c * trace_height + row] = (g < total_valid_felts) ? events[g] : kb31_t(0u);
        }
    }
}

} // namespace

namespace sp1_gpu_sys {
extern KernelPtr recursion_mem_var_generate_trace_koala_bear_kernel() {
    return (KernelPtr)::recursion_mem_var_generate_trace_koala_bear_kernel_impl;
}
} // namespace sp1_gpu_sys
