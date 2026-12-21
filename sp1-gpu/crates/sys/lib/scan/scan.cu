#include "sp1-gpu-cbindgen.hpp"
#include "scan/scan.cuh"
#include "fields/kb31_septic_extension_t.cuh"

namespace sp1_gpu_sys {
extern KernelPtr single_block_scan_kernel_large_bb31_septic_curve() {
    return (KernelPtr)scan_large::SingleBlockScan<bb31_septic_curve_t>;
}
extern KernelPtr scan_kernel_large_bb31_septic_curve() {
    return (KernelPtr)scan_large::Scan<bb31_septic_curve_t>;
}
} // namespace sp1_gpu_sys
// Each thread scans two points; keep these in sync with tracegen/src/riscv/global.rs.
constexpr unsigned CURVE_SCAN_BLOCK_SIZE = 256;
constexpr unsigned CURVE_SCAN_POINTS_PER_BLOCK = 2 * CURVE_SCAN_BLOCK_SIZE;

namespace {
struct SepticJacPoint {
    kb31_septic_extension_t x;
    kb31_septic_extension_t y;
    kb31_septic_extension_t z;

    __device__ __forceinline__ bool is_infinity() const {
        return z == kb31_septic_extension_t::zero();
    }

    __device__ __forceinline__ static SepticJacPoint infinity() {
        return SepticJacPoint{
            kb31_septic_extension_t::zero(),
            kb31_septic_extension_t::zero(),
            kb31_septic_extension_t::zero()};
    }

    __device__ __forceinline__ static SepticJacPoint from_affine(const bb31_septic_curve_t& p) {
        if (p.is_infinity()) {
            return infinity();
        }
        return SepticJacPoint{p.x, p.y, kb31_septic_extension_t::one()};
    }

    __device__ __forceinline__ static SepticJacPoint double_point(const SepticJacPoint& p) {
        if (p.is_infinity() || p.y == kb31_septic_extension_t::zero()) {
            return infinity();
        }
        const kb31_septic_extension_t xx = p.x.square();
        const kb31_septic_extension_t yy = p.y.square();
        const kb31_septic_extension_t yyyy = yy.square();
        const kb31_septic_extension_t zz = p.z.square();
        const kb31_septic_extension_t zzzz = zz.square();
        const kb31_septic_extension_t s = (p.x * yy).mul_small_const<4>();
        const kb31_septic_extension_t m = xx.mul_small_const<3>() + zzzz.mul_small_const<45>();
        const kb31_septic_extension_t x3 = m.square() - (s + s);
        const kb31_septic_extension_t y3 = m * (s - x3) - yyyy.mul_small_const<8>();
        const kb31_septic_extension_t py_pz = p.y * p.z;
        const kb31_septic_extension_t z3 = py_pz + py_pz;
        return SepticJacPoint{x3, y3, z3};
    }

    __device__ __forceinline__ static SepticJacPoint
    add(const SepticJacPoint& p, const SepticJacPoint& q) {
        if (q.is_infinity()) {
            return p;
        }
        if (p.is_infinity()) {
            return q;
        }
        const kb31_septic_extension_t z1z1 = p.z.square();
        const kb31_septic_extension_t z2z2 = q.z.square();
        const kb31_septic_extension_t u1 = p.x * z2z2;
        const kb31_septic_extension_t u2 = q.x * z1z1;
        const kb31_septic_extension_t s1 = p.y * q.z * z2z2;
        const kb31_septic_extension_t s2 = q.y * p.z * z1z1;
        const kb31_septic_extension_t h = u2 - u1;
        const kb31_septic_extension_t r = s2 - s1;
        if (h == kb31_septic_extension_t::zero()) {
            if (r == kb31_septic_extension_t::zero()) {
                return double_point(p);
            }
            return infinity();
        }
        const kb31_septic_extension_t hh = h.square();
        const kb31_septic_extension_t hhh = h * hh;
        const kb31_septic_extension_t v = u1 * hh;
        const kb31_septic_extension_t x3 = r.square() - hhh - (v + v);
        const kb31_septic_extension_t y3 = r * (v - x3) - s1 * hhh;
        const kb31_septic_extension_t z3 = p.z * q.z * h;
        return SepticJacPoint{x3, y3, z3};
    }
};

// In-place binary-tree Montgomery batch inversion of 512 non-zero septic field elements
// stored at tree[512..1023]. Requires 256 threads per block and 1024-element SMEM array.
// Performs only 1 septic reciprocal() per 512-point block.
__device__ __forceinline__ void
batch_invert_512(kb31_septic_extension_t tree[2 * CURVE_SCAN_POINTS_PER_BLOCK], unsigned t) {
    // Up-sweep: build product tree at levels 256, 128, ..., 1.
#pragma unroll
    for (unsigned level = CURVE_SCAN_BLOCK_SIZE; level >= 1; level >>= 1) {
        __syncthreads();
        if (t < level) {
            const unsigned k = level + t;
            tree[k] = tree[2 * k] * tree[2 * k + 1];
        }
    }
    __syncthreads();
    if (t == 0) {
        tree[1] = tree[1].reciprocal();
    }
    // Down-sweep: propagate inverses from root (level 1) down to leaves (512..1023).
#pragma unroll
    for (unsigned level = 1; level <= CURVE_SCAN_BLOCK_SIZE; level <<= 1) {
        __syncthreads();
        if (t < level) {
            const unsigned k = level + t;
            const kb31_septic_extension_t inv_parent = tree[k];
            const kb31_septic_extension_t left = tree[2 * k];
            const kb31_septic_extension_t right = tree[2 * k + 1];
            tree[2 * k] = inv_parent * right;
            tree[2 * k + 1] = inv_parent * left;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bb31_septic_curve_t
jac_to_affine_with_inv_z(const SepticJacPoint& p, const kb31_septic_extension_t& inv_z) {
    if (p.is_infinity()) {
        return bb31_septic_curve_t();
    }
    const kb31_septic_extension_t iz2 = inv_z.square();
    const kb31_septic_extension_t iz3 = iz2 * inv_z;
    return bb31_septic_curve_t(p.x * iz2, p.y * iz3);
}
} // namespace

// Independent local scans in Jacobian coordinates with a single block-wide batch inversion.
__global__ void curveScanLocal(bb31_septic_curve_t* output,
    const bb31_septic_curve_t* input, size_t n, bb31_septic_curve_t* totals) {
    constexpr size_t SMEM_WORDS =
        (CURVE_SCAN_POINTS_PER_BLOCK * sizeof(SepticJacPoint)) / sizeof(uint32_t);
    static_assert(
        CURVE_SCAN_POINTS_PER_BLOCK * sizeof(SepticJacPoint) >=
        2 * CURVE_SCAN_POINTS_PER_BLOCK * sizeof(kb31_septic_extension_t));
    __shared__ uint32_t smem_raw[SMEM_WORDS];
    SepticJacPoint* aux = reinterpret_cast<SepticJacPoint*>(smem_raw);
    kb31_septic_extension_t* inv_tree = reinterpret_cast<kb31_septic_extension_t*>(smem_raw);

    const unsigned t = threadIdx.x;
    const size_t base = static_cast<size_t>(blockIdx.x) * CURVE_SCAN_POINTS_PER_BLOCK;
    aux[t] = base + t < n
        ? SepticJacPoint::from_affine(input[base + t])
        : SepticJacPoint::infinity();
    aux[t + CURVE_SCAN_BLOCK_SIZE] = base + t + CURVE_SCAN_BLOCK_SIZE < n
        ? SepticJacPoint::from_affine(input[base + t + CURVE_SCAN_BLOCK_SIZE])
        : SepticJacPoint::infinity();

    for (unsigned stride = 1; stride <= CURVE_SCAN_BLOCK_SIZE; stride *= 2) {
        __syncthreads();
        const unsigned i = (t + 1) * stride * 2 - 1;
        if (i < CURVE_SCAN_POINTS_PER_BLOCK) {
            aux[i] = SepticJacPoint::add(aux[i], aux[i - stride]);
        }
    }
    for (unsigned stride = CURVE_SCAN_BLOCK_SIZE / 2; stride; stride /= 2) {
        __syncthreads();
        const unsigned i = (t + 1) * stride * 2 - 1;
        if (i + stride < CURVE_SCAN_POINTS_PER_BLOCK) {
            aux[i + stride] = SepticJacPoint::add(aux[i + stride], aux[i]);
        }
    }
    __syncthreads();

    // Save this thread's two Jacobian results to registers, then reuse SMEM for batch inversion.
    const SepticJacPoint p0 = aux[t];
    const SepticJacPoint p1 = aux[t + CURVE_SCAN_BLOCK_SIZE];
    __syncthreads();

    const kb31_septic_extension_t one = kb31_septic_extension_t::one();
    inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t] = p0.is_infinity() ? one : p0.z;
    inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t + CURVE_SCAN_BLOCK_SIZE] =
        p1.is_infinity() ? one : p1.z;

    batch_invert_512(inv_tree, t);

    const bb31_septic_curve_t a0 =
        jac_to_affine_with_inv_z(p0, inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t]);
    const bb31_septic_curve_t a1 = jac_to_affine_with_inv_z(
        p1, inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t + CURVE_SCAN_BLOCK_SIZE]);

    if (base + t < n) {
        output[base + t] = a0;
    }
    if (base + t + CURVE_SCAN_BLOCK_SIZE < n) {
        output[base + t + CURVE_SCAN_BLOCK_SIZE] = a1;
    }
    if (t == CURVE_SCAN_BLOCK_SIZE - 1) {
        totals[blockIdx.x] = a1;
    }
}

__global__ void curveScanOffsets(bb31_septic_curve_t* output,
    const bb31_septic_curve_t* totals, size_t n) {
    __shared__ kb31_septic_extension_t inv_tree[2 * CURVE_SCAN_POINTS_PER_BLOCK];

    const size_t block = static_cast<size_t>(blockIdx.x) + 1;
    const bb31_septic_curve_t offset = totals[block - 1];
    if (offset.is_infinity()) {
        return;
    }

    const unsigned t = threadIdx.x;
    const size_t i0 = block * CURVE_SCAN_POINTS_PER_BLOCK + t;
    const size_t i1 = i0 + CURVE_SCAN_BLOCK_SIZE;

    const kb31_septic_extension_t one = kb31_septic_extension_t::one();
    const kb31_septic_extension_t zero = kb31_septic_extension_t::zero();

    auto prep = [&](size_t idx,
                    bb31_septic_curve_t& pt,
                    kb31_septic_extension_t& num,
                    kb31_septic_extension_t& den,
                    uint8_t& kind) {
        // kind: 0 = OOB, 1 = p is infinity (-> offset), 2 = inverse (-> infinity),
        //       3 = normal add, 4 = doubling
        if (idx >= n) {
            kind = 0;
            den = one;
            return;
        }
        pt = output[idx];
        if (pt.is_infinity()) {
            kind = 1;
            den = one;
            return;
        }
        const kb31_septic_extension_t x_diff = offset.x - pt.x;
        if (x_diff == zero) {
            if (pt.y == offset.y && !(pt.y == zero)) {
                kind = 4;
                num = pt.x.square().mul_small_const<3>() + kb31_t::from_canonical_u16(45);
                den = pt.y + pt.y;
            } else {
                kind = 2;
                den = one;
            }
        } else {
            kind = 3;
            num = offset.y - pt.y;
            den = x_diff;
        }
    };

    bb31_septic_curve_t p0, p1;
    kb31_septic_extension_t num0, num1, den0, den1;
    uint8_t kind0, kind1;
    prep(i0, p0, num0, den0, kind0);
    prep(i1, p1, num1, den1, kind1);

    inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t] = den0;
    inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t + CURVE_SCAN_BLOCK_SIZE] = den1;
    batch_invert_512(inv_tree, t);

    auto finish = [&](size_t idx,
                      const bb31_septic_curve_t& pt,
                      const kb31_septic_extension_t& num,
                      const kb31_septic_extension_t& inv_den,
                      uint8_t kind) {
        if (kind == 0) {
            return;
        }
        if (kind == 1) {
            output[idx] = offset;
            return;
        }
        if (kind == 2) {
            output[idx] = bb31_septic_curve_t();
            return;
        }
        const kb31_septic_extension_t slope = num * inv_den;
        const kb31_septic_extension_t new_x = slope.square() - pt.x - offset.x;
        const kb31_septic_extension_t new_y = slope * (pt.x - new_x) - pt.y;
        output[idx] = bb31_septic_curve_t(new_x, new_y);
    };

    finish(i0, p0, num0, inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t], kind0);
    finish(i1, p1, num1, inv_tree[CURVE_SCAN_POINTS_PER_BLOCK + t + CURVE_SCAN_BLOCK_SIZE], kind1);
}

namespace sp1_gpu_sys {
extern KernelPtr curve_scan_local_kernel() { return (KernelPtr)curveScanLocal; }
extern KernelPtr curve_scan_offsets_kernel() { return (KernelPtr)curveScanOffsets; }
}
