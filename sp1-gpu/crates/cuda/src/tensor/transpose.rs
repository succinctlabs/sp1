use sp1_gpu_sys::{
    runtime::{Dim3, KernelPtr},
    transpose::{
        transpose_kernel_koala_bear, transpose_kernel_koala_bear_digest,
        transpose_kernel_koala_bear_extension, transpose_kernel_u32, transpose_kernel_u32_digest,
    },
};
use sp1_primitives::{SP1ExtensionField, SP1Field};
// TransposeBackend removed - using DeviceTensor methods instead

use crate::{args, DeviceCopy, DeviceTensor, TaskScope};

/// # Safety
pub unsafe trait DeviceTransposeKernel<T> {
    fn transpose_kernel() -> KernelPtr;
    fn transpose_block_dim() -> Dim3 {
        (32u32, 8u32, 1u32).into()
    }
}

impl<T: DeviceCopy> DeviceTensor<T>
where
    TaskScope: DeviceTransposeKernel<T>,
{
    /// Transposes the tensor into the given destination tensor.
    pub fn transpose_into(&self, dst: &mut DeviceTensor<T>) {
        let src = &self.raw;
        let mut dst_view = dst.raw.as_view_mut();
        let num_dims = src.sizes().len();

        let dim_x = src.sizes()[num_dims - 2];
        let dim_y = src.sizes()[num_dims - 1];
        let dim_z: usize = src.sizes().iter().take(num_dims - 2).product();
        assert_eq!(dim_x, dst_view.sizes()[num_dims - 1]);
        assert_eq!(dim_y, dst_view.sizes()[num_dims - 2]);

        let block_dim = <TaskScope as DeviceTransposeKernel<T>>::transpose_block_dim();
        let grid_dim: Dim3 =
            (dim_x.div_ceil(32), dim_y.div_ceil(32), dim_z.clamp(1, 65_535)).into();
        let args = args!(src.as_ptr(), dst_view.as_mut_ptr(), dim_x, dim_y, dim_z);
        unsafe {
            src.backend()
                .launch_kernel(TaskScope::transpose_kernel(), grid_dim, block_dim, &args, 0)
                .unwrap();
        }
    }

    /// Transposes the tensor and returns a new tensor.
    pub fn transpose(&self) -> DeviceTensor<T> {
        let src = &self.raw;
        let num_dims = src.sizes().len();
        let mut transposed_sizes = src.sizes().to_vec();
        transposed_sizes.swap(num_dims - 2, num_dims - 1);
        let mut dst = DeviceTensor::with_sizes_in(&transposed_sizes, src.backend().clone());
        unsafe {
            dst.assume_init();
        }
        self.transpose_into(&mut dst);
        dst
    }
}

/// Transposes a 2D `[dim_x, dim_y]` row-major device buffer directly into `[dim_y, dim_x]`
/// column-major destination memory `dst` on `backend`'s stream.
///
/// # Safety
/// `src` and `dst` must point to valid non-overlapping device allocations of at least
/// `dim_x * dim_y` elements accessible on `backend`.
pub unsafe fn transpose_raw_into<T: DeviceCopy>(
    src: *const T,
    dst: *mut T,
    dim_x: usize,
    dim_y: usize,
    backend: &TaskScope,
) where
    TaskScope: DeviceTransposeKernel<T>,
{
    if dim_x == 0 || dim_y == 0 {
        return;
    }
    let block_dim = <TaskScope as DeviceTransposeKernel<T>>::transpose_block_dim();
    let grid_dim: Dim3 = (dim_x.div_ceil(32), dim_y.div_ceil(32), 1usize).into();
    let dim_z: usize = 1;
    let args = args!(src, dst, dim_x, dim_y, dim_z);
    backend.launch_kernel(TaskScope::transpose_kernel(), grid_dim, block_dim, &args, 0).unwrap();
}

unsafe impl DeviceTransposeKernel<u32> for TaskScope {
    fn transpose_kernel() -> KernelPtr {
        unsafe { transpose_kernel_u32() }
    }
}

unsafe impl DeviceTransposeKernel<[u32; 8]> for TaskScope {
    fn transpose_kernel() -> KernelPtr {
        unsafe { transpose_kernel_u32_digest() }
    }
    fn transpose_block_dim() -> Dim3 {
        (32u32, 32u32, 1u32).into()
    }
}

unsafe impl DeviceTransposeKernel<SP1Field> for TaskScope {
    fn transpose_kernel() -> KernelPtr {
        unsafe { transpose_kernel_koala_bear() }
    }
}

unsafe impl DeviceTransposeKernel<SP1ExtensionField> for TaskScope {
    fn transpose_kernel() -> KernelPtr {
        unsafe { transpose_kernel_koala_bear_extension() }
    }
}

unsafe impl DeviceTransposeKernel<[SP1Field; 8]> for TaskScope {
    fn transpose_kernel() -> KernelPtr {
        unsafe { transpose_kernel_koala_bear_digest() }
    }
    fn transpose_block_dim() -> Dim3 {
        (32u32, 32u32, 1u32).into()
    }
}

#[cfg(test)]
mod tests {
    use slop_tensor::Tensor;

    use super::*;

    #[test]
    fn test_tensor_transpose() {
        let mut rng = rand::thread_rng();

        for (height, width) in [
            (1024, 1024),
            (1024, 6),
            (6, 1024),
            (1024, 6),
            (1024, 2048),
            (2048, 1024),
            (2048, 2048),
            (1 << 22, 100),
        ] {
            let tensor = Tensor::<u32>::rand(&mut rng, [height, width]);
            let transposed_expected = tensor.transpose();
            let transposed = crate::run_sync_in_place(|t| {
                let device_tensor = DeviceTensor::from_host(&tensor, &t).unwrap();
                let transposed = device_tensor.transpose();
                transposed.to_host().unwrap()
            })
            .unwrap();

            for (val, expected) in
                transposed.as_buffer().iter().zip(transposed_expected.as_buffer().iter())
            {
                assert_eq!(*val, *expected);
            }
        }
    }

    #[test]
    fn test_digest_transpose_raw_into_and_tensor() {
        let digests: [[u32; 8]; 6] = std::array::from_fn(|i| [(i as u32) + 1; 8]);
        // 2x3 row-major [[A, B, C], [D, E, F]] -> 3x2 row-major [[A, D], [B, E], [C, F]].
        let expected_2x3 = [digests[0], digests[3], digests[1], digests[4], digests[2], digests[5]];

        let (raw_out, tensor_out) = crate::run_sync_in_place(|t| {
            let src = crate::DeviceBuffer::from_host_slice(&digests, &t).unwrap();
            let mut dst =
                crate::DeviceBuffer::<[u32; 8]>::with_capacity_in(digests.len(), t.clone());
            unsafe {
                dst.assume_init();
                transpose_raw_into(src.as_ptr(), dst.as_mut_ptr(), 2, 3, &t);
            }
            let raw_out = dst.to_host().unwrap();

            let mut host_tensor = Tensor::<[u32; 8]>::with_sizes([2, 3]);
            host_tensor.as_mut_buffer().extend_from_slice(&digests);
            let device_tensor = DeviceTensor::from_host(&host_tensor, &t).unwrap();
            let tensor_out = device_tensor.transpose().to_host().unwrap();

            (raw_out, tensor_out)
        })
        .unwrap();

        assert_eq!(raw_out.as_slice(), &expected_2x3);
        assert_eq!(tensor_out.sizes(), &[3, 2]);
        assert_eq!(tensor_out.as_buffer().as_slice(), &expected_2x3);

        // Also check non-square sizes larger than a single 32x32 block.
        for (dim_x, dim_y) in [(7usize, 41usize), (41usize, 7usize), (35usize, 67usize)] {
            let input: Vec<[u32; 8]> = (0..dim_x * dim_y).map(|idx| [idx as u32; 8]).collect();
            let mut expected = vec![[0u32; 8]; dim_x * dim_y];
            for x in 0..dim_x {
                for y in 0..dim_y {
                    expected[y * dim_x + x] = input[x * dim_y + y];
                }
            }
            let out = crate::run_sync_in_place(|t| {
                let src = crate::DeviceBuffer::from_host_slice(&input, &t).unwrap();
                let mut dst =
                    crate::DeviceBuffer::<[u32; 8]>::with_capacity_in(input.len(), t.clone());
                unsafe {
                    dst.assume_init();
                    transpose_raw_into(src.as_ptr(), dst.as_mut_ptr(), dim_x, dim_y, &t);
                }
                dst.to_host().unwrap()
            })
            .unwrap();
            assert_eq!(out, expected);
        }
    }
}
