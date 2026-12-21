use slop_tensor::{Tensor, TensorView};
use sp1_gpu_sys::{
    reduce::{
        batched_evaluate_traces_base_ext_kernel, batched_evaluate_traces_base_ext_reduce_kernel,
        dot_along_short_dimension_kernel_koala_bear_base_base,
        dot_along_short_dimension_kernel_koala_bear_base_extension,
        dot_along_short_dimension_kernel_koala_bear_extension_extension,
        partial_dot_koala_bear_base_extension_kernel,
        partial_dot_koala_bear_base_extension_tiled4_kernel,
        partial_dot_koala_bear_extension_kernel, partial_dot_koala_bear_kernel,
    },
    runtime::{Dim3, KernelPtr},
};
use sp1_primitives::{SP1ExtensionField, SP1Field};

use crate::{
    args,
    reduce::{partial_sum_reduction_into, reduce_partial_sums_into},
    DeviceBuffer, DeviceCopy, DeviceTensor, TaskScope,
};

use super::reduce::DeviceSumKernel;

/// # Safety
///
pub unsafe trait DotKernel<T: DeviceCopy, U: DeviceCopy>: DeviceSumKernel<U> {
    fn partial_dot_kernel_last_dim() -> KernelPtr;

    fn partial_dot_kernel_last_dim_tiled4() -> Option<KernelPtr> {
        None
    }

    fn dot_along_short_dimension_kernel() -> KernelPtr;
}

pub fn dot_along_dim_view<'a, T: DeviceCopy, U: DeviceCopy>(
    src: TensorView<'a, T, TaskScope>,
    scalars: TensorView<'a, U, TaskScope>,
    dim: usize,
) -> Tensor<U, TaskScope>
where
    TaskScope: DotKernel<T, U>,
{
    let mut sizes = src.sizes().to_vec();
    sizes.remove(dim);
    let mut dst = Tensor::with_sizes_in(sizes, src.backend().clone());
    assert_eq!(src.sizes().len(), 2, "Dot product only supported for 2D tensors",);
    let max_scalar_dim = *scalars.sizes().iter().max().unwrap();
    assert_eq!(max_scalar_dim, scalars.total_len(), "The scalar tensor must be a 1D tensor");
    // The kernels read `scalars[0..src.sizes()[dim]]`: scalars beyond the dimension length
    // are simply unused (callers dotting zero-padded data rely on reading a prefix), but a
    // scalar tensor shorter than the dimension would be an out-of-bounds read on device.
    assert!(
        src.sizes()[dim] <= scalars.total_len(),
        "dot along dimension {} of a tensor with sizes {:?} reads {} scalars, but only {} were \
         provided",
        dim,
        src.sizes(),
        src.sizes()[dim],
        scalars.total_len()
    );
    match dim {
        dim if dim == src.sizes().len() - 1 => {
            let height = src.sizes()[dim];
            let width = src.total_len() / height;

            const BLOCK_SIZE: usize = 256;
            const INTIAL_STRIDE: usize = 4;
            if let Some(tiled4_kernel) = TaskScope::partial_dot_kernel_last_dim_tiled4() {
                if height == 0 || width == 0 {
                    dst.storage.write_bytes(0, dst.total_len() * std::mem::size_of::<U>()).unwrap();
                } else {
                    let gy = width.div_ceil(4);
                    let stride = if gy >= 16 {
                        16
                    } else if gy >= 4 {
                        8
                    } else {
                        4
                    };
                    let num_reduce_blocks = height.div_ceil(BLOCK_SIZE * stride);
                    let grid_dim: Dim3 = (num_reduce_blocks, gy, 1).into();
                    let block_dim: Dim3 = BLOCK_SIZE.into();
                    if num_reduce_blocks == 1 {
                        let args =
                            args!(dst.as_mut_ptr(), src.as_ptr(), scalars.as_ptr(), width, height);
                        unsafe {
                            dst.assume_init();
                            src.backend()
                                .launch_kernel(tiled4_kernel, grid_dim, block_dim, &args, 0)
                                .unwrap();
                        }
                    } else {
                        let mut partial_sizes = src.sizes().to_vec();
                        partial_sizes[dim] = num_reduce_blocks;
                        let mut partial_sums =
                            Tensor::<U, _>::with_sizes_in(partial_sizes, src.backend().clone());
                        let args = args!(
                            partial_sums.as_mut_ptr(),
                            src.as_ptr(),
                            scalars.as_ptr(),
                            width,
                            height
                        );
                        dst.storage
                            .write_bytes(0, dst.total_len() * std::mem::size_of::<U>())
                            .unwrap();
                        unsafe {
                            partial_sums.assume_init();
                            src.backend()
                                .launch_kernel(tiled4_kernel, grid_dim, block_dim, &args, 0)
                                .unwrap();
                            reduce_partial_sums_into::<U, BLOCK_SIZE, INTIAL_STRIDE>(
                                partial_sums,
                                dst.as_view_mut(),
                                dim,
                                src.backend(),
                            );
                        }
                    }
                }
            } else {
                let null_ptr = std::ptr::null::<std::ffi::c_void>();
                let partial_args = args!(null_ptr, src.as_ptr(), scalars.as_ptr(), width, height);
                dst.storage.write_bytes(0, dst.total_len() * std::mem::size_of::<U>()).unwrap();
                unsafe {
                    partial_sum_reduction_into::<U, BLOCK_SIZE, INTIAL_STRIDE, 5>(
                        dst.as_view_mut(),
                        TaskScope::partial_dot_kernel_last_dim(),
                        partial_args,
                        0,
                        src.shape(),
                        dim,
                        src.backend(),
                    );
                }
            }
        }
        0 => {
            let height = src.sizes()[1];
            let width = src.total_len() / height;

            const BLOCK_SIZE: usize = 256;
            let args = args!(dst.as_mut_ptr(), src.as_ptr(), scalars.as_ptr(), width, height);
            let grid_dim = height.div_ceil(BLOCK_SIZE);
            unsafe {
                dst.assume_init();
                src.backend()
                    .launch_kernel(
                        TaskScope::dot_along_short_dimension_kernel(),
                        grid_dim,
                        BLOCK_SIZE,
                        &args,
                        0,
                    )
                    .unwrap();
            }
        }
        _ => panic!(
            "Dot product is not supported along dimension {} for tensor of sizes {:?}",
            dim,
            src.sizes()
        ),
    }
    dst
}

impl<T: DeviceCopy> DeviceTensor<T> {
    pub fn dot_along_dim<U: DeviceCopy>(
        &self,
        scalars: &DeviceTensor<U>,
        dim: usize,
    ) -> DeviceTensor<U>
    where
        TaskScope: DotKernel<T, U>,
    {
        let raw = dot_along_dim_view(self.raw.as_view(), scalars.raw.as_view(), dim);
        DeviceTensor { raw }
    }
}

unsafe impl DotKernel<SP1Field, SP1Field> for TaskScope {
    fn partial_dot_kernel_last_dim() -> KernelPtr {
        unsafe { partial_dot_koala_bear_kernel() }
    }

    fn dot_along_short_dimension_kernel() -> KernelPtr {
        unsafe { dot_along_short_dimension_kernel_koala_bear_base_base() }
    }
}

unsafe impl DotKernel<SP1ExtensionField, SP1ExtensionField> for TaskScope {
    fn partial_dot_kernel_last_dim() -> KernelPtr {
        unsafe { partial_dot_koala_bear_extension_kernel() }
    }

    fn dot_along_short_dimension_kernel() -> KernelPtr {
        unsafe { dot_along_short_dimension_kernel_koala_bear_extension_extension() }
    }
}

unsafe impl DotKernel<SP1Field, SP1ExtensionField> for TaskScope {
    fn partial_dot_kernel_last_dim() -> KernelPtr {
        unsafe { partial_dot_koala_bear_base_extension_kernel() }
    }

    fn partial_dot_kernel_last_dim_tiled4() -> Option<KernelPtr> {
        Some(unsafe { partial_dot_koala_bear_base_extension_tiled4_kernel() })
    }

    fn dot_along_short_dimension_kernel() -> KernelPtr {
        unsafe { dot_along_short_dimension_kernel_koala_bear_base_extension() }
    }
}

/// Evaluates all `(dense_offset, poly_size)` base-field columns stored in `dense_ptr` against a
/// shared extension-field vector `scalars` in a single L2-blocked, 4-column tiled GPU pass (plus a
/// 1-warp-per-column reduction when `max_height > chunk_rows`).
///
/// # Safety
/// - `dense_ptr` must be a valid device pointer readable on `backend`'s stream for every range
///   `[dense_offset .. dense_offset + poly_size)` listed in `columns`.
/// - Every `poly_size` in `columns` must satisfy `0 < poly_size <= scalars.total_len()`.
/// - Every `dense_offset` must fit in `u32` (dense trace <= 16 GiB of base-field elements).
pub unsafe fn batched_evaluate_traces_base_ext(
    dense_ptr: *const SP1Field,
    scalars: TensorView<'_, SP1ExtensionField, TaskScope>,
    columns: &[(usize, usize)],
    backend: &TaskScope,
) -> DeviceBuffer<SP1ExtensionField> {
    let active_cols = columns.len();
    if active_cols == 0 {
        return DeviceBuffer::with_capacity_in(0, backend.clone());
    }
    let scalar_len = scalars.total_len();
    let mut order: Vec<(u32, u32, u32)> = Vec::with_capacity(active_cols);
    for (out_idx, &(dense_offset, poly_size)) in columns.iter().enumerate() {
        assert!(
            poly_size > 0 && poly_size <= scalar_len,
            "batched_evaluate_traces_base_ext: invalid poly_size {poly_size} for scalar_len {scalar_len}"
        );
        assert!(dense_offset <= u32::MAX as usize);
        order.push((poly_size as u32, dense_offset as u32, out_idx as u32));
    }
    // Sort by height descending, then offset ascending so adjacent columns from the same chip
    // stay together in 4-column tiles with uniform heights.
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let max_height = order[0].0 as usize;
    let num_tiles = active_cols.div_ceil(4);
    assert!(num_tiles <= u16::MAX as usize);
    let mut chunk_rows: usize = if max_height <= 4096 {
        4096
    } else if num_tiles >= 256 {
        16384
    } else if num_tiles >= 48 {
        8192
    } else {
        4096
    };
    if max_height.div_ceil(chunk_rows) > 256 {
        chunk_rows = max_height.div_ceil(256).div_ceil(1024) * 1024;
    }
    let max_chunks = max_height.div_ceil(chunk_rows);
    assert!(max_chunks <= u16::MAX as usize);

    let tile_chunks: Vec<usize> =
        (0..num_tiles).map(|t| (order[t * 4].0 as usize).div_ceil(chunk_rows)).collect();

    // Order tasks by chunk_idx ascending so concurrent SMs share the exact same chunk_rows slice
    // of `scalars` in L2 cache.
    let mut tasks: Vec<u32> = Vec::new();
    let mut active_tiles = num_tiles;
    for chunk_idx in 0..max_chunks {
        while active_tiles > 0 && tile_chunks[active_tiles - 1] <= chunk_idx {
            active_tiles -= 1;
        }
        let c_hi = (chunk_idx as u32) << 16;
        for tile_idx in 0..active_tiles {
            tasks.push(c_hi | (tile_idx as u32));
        }
    }

    let offsets_start = 0usize;
    let heights_start = active_cols;
    let out_idx_start = 2 * active_cols;
    let pbase_start = 3 * active_cols;
    let tasks_start = pbase_start + if max_chunks > 1 { active_cols } else { 0 };
    let mut packed: Vec<u32> = Vec::with_capacity(tasks_start + tasks.len());

    for &(_, off, _) in &order {
        packed.push(off);
    }
    for &(h, _, _) in &order {
        packed.push(h);
    }
    for &(_, _, out_idx) in &order {
        packed.push(out_idx);
    }

    let mut total_partial_slots: usize = 0;
    if max_chunks > 1 {
        for &(h, _, _) in &order {
            packed.push(total_partial_slots as u32);
            total_partial_slots += (h as usize).div_ceil(chunk_rows);
        }
        assert!(total_partial_slots <= u32::MAX as usize);
    }
    packed.extend_from_slice(&tasks);

    let d_packed = DeviceBuffer::from_host_slice(&packed, backend).unwrap();
    let base_ptr = d_packed.as_ptr();
    let col_offsets_ptr = base_ptr.add(offsets_start);
    let col_heights_ptr = base_ptr.add(heights_start);
    let col_out_idx_ptr = base_ptr.add(out_idx_start);
    let col_pbase_ptr: *const u32 =
        if max_chunks > 1 { base_ptr.add(pbase_start) } else { std::ptr::null() };
    let tasks_ptr = base_ptr.add(tasks_start);

    let mut output =
        DeviceBuffer::<SP1ExtensionField>::with_capacity_in(active_cols, backend.clone());
    output.set_len(active_cols);

    const BLOCK_SIZE: usize = 256;
    let active_cols_u32 = active_cols as u32;
    let chunk_rows_u32 = chunk_rows as u32;

    if max_chunks == 1 {
        let null_partial = std::ptr::null_mut::<SP1ExtensionField>();
        let args = args!(
            output.as_mut_ptr(),
            null_partial,
            dense_ptr,
            scalars.as_ptr(),
            col_offsets_ptr,
            col_heights_ptr,
            col_out_idx_ptr,
            col_pbase_ptr,
            tasks_ptr,
            active_cols_u32,
            chunk_rows_u32
        );
        backend
            .launch_kernel(
                batched_evaluate_traces_base_ext_kernel(),
                tasks.len(),
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();
    } else {
        let mut partial = DeviceBuffer::<SP1ExtensionField>::with_capacity_in(
            total_partial_slots,
            backend.clone(),
        );
        partial.set_len(total_partial_slots);
        let args = args!(
            output.as_mut_ptr(),
            partial.as_mut_ptr(),
            dense_ptr,
            scalars.as_ptr(),
            col_offsets_ptr,
            col_heights_ptr,
            col_out_idx_ptr,
            col_pbase_ptr,
            tasks_ptr,
            active_cols_u32,
            chunk_rows_u32
        );
        backend
            .launch_kernel(
                batched_evaluate_traces_base_ext_kernel(),
                tasks.len(),
                BLOCK_SIZE,
                &args,
                0,
            )
            .unwrap();

        let reduce_args = args!(
            output.as_mut_ptr(),
            partial.as_ptr(),
            col_heights_ptr,
            col_out_idx_ptr,
            col_pbase_ptr,
            active_cols_u32,
            chunk_rows_u32
        );
        backend
            .launch_kernel(
                batched_evaluate_traces_base_ext_reduce_kernel(),
                active_cols.div_ceil(8),
                BLOCK_SIZE,
                &reduce_args,
                0,
            )
            .unwrap();
    }

    output
}

#[cfg(test)]
mod tests {
    use itertools::Itertools;
    use slop_algebra::AbstractField;
    use slop_tensor::Tensor;
    use sp1_primitives::{SP1ExtensionField, SP1Field};

    use super::DeviceTensor;

    type SP1FieldExt = SP1ExtensionField;

    #[test]
    fn test_koala_bear_dot() {
        let num_summands = 100;
        let mut rng = rand::thread_rng();

        for size in [10, 100, 1 << 16] {
            let tensor = Tensor::<SP1Field>::rand(&mut rng, [num_summands, size]);
            let scalars = Tensor::<SP1Field>::rand(&mut rng, [size]);

            let inner_product = crate::run_sync_in_place(|t| {
                let device_tensor = DeviceTensor::from_host(&tensor, &t).unwrap();
                let device_scalars = DeviceTensor::from_host(&scalars, &t).unwrap();
                let inner_product = device_tensor.dot_along_dim(&device_scalars, 1);
                inner_product.to_host().unwrap()
            })
            .unwrap();

            assert_eq!(inner_product.sizes(), [num_summands]);
            for i in 0..num_summands {
                let expected_inner_product: SP1Field = tensor
                    .get(i)
                    .unwrap()
                    .as_slice()
                    .iter()
                    .copied()
                    .zip_eq(scalars.as_buffer().iter().copied())
                    .map(|(a, b)| a * b)
                    .sum();
                assert_eq!(expected_inner_product, *inner_product[[i]]);
            }
        }
    }

    #[test]
    fn test_koala_bear_extension_dot() {
        let num_summands = 100;
        let mut rng = rand::thread_rng();

        type EF = SP1ExtensionField;

        for size in [10, 100, 1 << 16] {
            let tensor = Tensor::<EF>::rand(&mut rng, [num_summands, size]);
            let scalars = Tensor::<EF>::rand(&mut rng, [size]);

            let inner_product = crate::run_sync_in_place(|t| {
                let device_tensor = DeviceTensor::from_host(&tensor, &t).unwrap();
                let device_scalars = DeviceTensor::from_host(&scalars, &t).unwrap();
                let inner_product = device_tensor.dot_along_dim(&device_scalars, 1);
                inner_product.to_host().unwrap()
            })
            .unwrap();

            assert_eq!(inner_product.sizes(), [num_summands]);
            for i in 0..num_summands {
                let expected_inner_product: EF = tensor
                    .get(i)
                    .unwrap()
                    .as_slice()
                    .iter()
                    .copied()
                    .zip_eq(scalars.as_buffer().iter().copied())
                    .map(|(a, b)| a * b)
                    .sum();
                assert_eq!(expected_inner_product, *inner_product[[i]]);
            }
        }
    }

    #[test]
    fn test_koala_bear_base_extension_dot() {
        let mut rng = rand::thread_rng();

        type F = SP1Field;
        type EF = SP1ExtensionField;

        for size in [10, 100, 1 << 10, 1 << 12, 1 << 16] {
            for num_summands in [64, 128] {
                let tensor = Tensor::<F>::rand(&mut rng, [num_summands, size]);
                let scalars = Tensor::<EF>::rand(&mut rng, [size]);

                let inner_product = crate::run_sync_in_place(|t| {
                    let device_tensor = DeviceTensor::from_host(&tensor, &t).unwrap();
                    let device_scalars = DeviceTensor::from_host(&scalars, &t).unwrap();
                    t.synchronize_blocking().unwrap();
                    let time = std::time::Instant::now();
                    let inner_product = device_tensor.dot_along_dim(&device_scalars, 1);
                    t.synchronize_blocking().unwrap();
                    tracing::info!(
                        "Dot time for size {}, num_summands: {}, time: {:?}",
                        size,
                        num_summands,
                        time.elapsed()
                    );
                    inner_product.to_host().unwrap()
                })
                .unwrap();

                assert_eq!(inner_product.sizes(), [num_summands]);
                for i in 0..num_summands {
                    let expected_inner_product: EF = tensor
                        .get(i)
                        .unwrap()
                        .as_slice()
                        .iter()
                        .copied()
                        .zip_eq(scalars.as_buffer().iter().copied())
                        .map(|(a, b)| b * a)
                        .sum();
                    assert_eq!(expected_inner_product, *inner_product[[i]]);
                }
            }
        }
    }

    #[test]
    fn test_dot_along_dim_0_base_base() {
        let mut rng = rand::thread_rng();

        let width = 10;
        let height = 1500;

        let host_tensor = Tensor::<SP1Field>::rand(&mut rng, [width, height]);
        let host_scalars = Tensor::<SP1Field>::rand(&mut rng, [width]);

        let dot = crate::run_sync_in_place(|t| {
            let tensor = DeviceTensor::from_host(&host_tensor, &t).unwrap();
            let scalars = DeviceTensor::from_host(&host_scalars, &t).unwrap();
            let dot = tensor.dot_along_dim(&scalars, 0);
            dot.to_host().unwrap()
        })
        .unwrap();

        assert_eq!(dot.sizes(), [height]);
        for i in 0..height {
            let mut dot_product = SP1Field::zero();
            for j in 0..width {
                dot_product += *host_scalars[[j]] * *host_tensor[[j, i]];
            }
            assert_eq!(*dot[[i]], dot_product, "Dot product at index {i} is incorrect");
        }
    }

    #[test]
    fn test_dot_along_dim_0_base_ext() {
        let mut rng = rand::thread_rng();

        let width = 10;
        let height = 1500;

        let host_tensor = Tensor::<SP1Field>::rand(&mut rng, [width, height]);
        let host_scalars = Tensor::<SP1FieldExt>::rand(&mut rng, [width]);

        let dot = crate::run_sync_in_place(|t| {
            let tensor = DeviceTensor::from_host(&host_tensor, &t).unwrap();
            let scalars = DeviceTensor::from_host(&host_scalars, &t).unwrap();
            let dot = tensor.dot_along_dim(&scalars, 0);
            dot.to_host().unwrap()
        })
        .unwrap();

        assert_eq!(dot.sizes(), [height]);
        for i in 0..height {
            let mut dot_product = SP1FieldExt::zero();
            for j in 0..width {
                dot_product += *host_scalars[[j]] * *host_tensor[[j, i]];
            }
            assert_eq!(*dot[[i]], dot_product, "Dot product at index {i} is incorrect");
        }
    }

    #[test]
    fn test_dot_along_dim_0_ext_ext() {
        let mut rng = rand::thread_rng();

        let width = 10;
        let height = 1500;

        let host_tensor = Tensor::<SP1FieldExt>::rand(&mut rng, [width, height]);
        let host_scalars = Tensor::<SP1FieldExt>::rand(&mut rng, [width]);

        let dot = crate::run_sync_in_place(|t| {
            let tensor = DeviceTensor::from_host(&host_tensor, &t).unwrap();
            let scalars = DeviceTensor::from_host(&host_scalars, &t).unwrap();
            let dot = tensor.dot_along_dim(&scalars, 0);
            dot.to_host().unwrap()
        })
        .unwrap();

        assert_eq!(dot.sizes(), [height]);
        for i in 0..height {
            let mut dot_product = SP1FieldExt::zero();
            for j in 0..width {
                dot_product += *host_scalars[[j]] * *host_tensor[[j, i]];
            }
            assert_eq!(*dot[[i]], dot_product, "Dot product at index {i} is incorrect");
        }
    }

    #[test]
    fn test_batched_evaluate_traces_base_ext() {
        use super::batched_evaluate_traces_base_ext;
        use crate::DeviceBuffer;

        let mut rng = rand::thread_rng();
        type F = SP1Field;
        type EF = SP1ExtensionField;

        // Test both single-chunk (max_height <= 4096) and multi-chunk (max_height > 8192)
        // with mixed chip heights and non-multiple-of-8 column counts.
        let cases: &[&[(usize, usize)]] = &[
            &[(3, 17), (5, 300), (11, 1025), (2, 4096)],
            &[(4, 13), (9, 5000), (15, 16384), (7, 25003), (12, 65536)],
        ];

        for chips in cases {
            let max_h = chips.iter().map(|&(_, h)| h).max().unwrap();
            let scalars = Tensor::<EF>::rand(&mut rng, [max_h]);
            let mut dense = Vec::<F>::new();
            let mut columns = Vec::<(usize, usize)>::new();
            for &(num_cols, h) in *chips {
                let chip_t = Tensor::<F>::rand(&mut rng, [num_cols, h]);
                let base = dense.len();
                dense.extend_from_slice(chip_t.as_buffer());
                for c in 0..num_cols {
                    columns.push((base + c * h, h));
                }
            }

            let got = crate::run_sync_in_place(|t| {
                let d_dense = DeviceBuffer::from_host_slice(&dense, &t).unwrap();
                let d_scalars = DeviceTensor::from_host(&scalars, &t).unwrap();
                let out = unsafe {
                    batched_evaluate_traces_base_ext(
                        d_dense.as_ptr(),
                        d_scalars.raw.as_view(),
                        &columns,
                        &t,
                    )
                };
                out.to_host().unwrap()
            })
            .unwrap();

            assert_eq!(got.len(), columns.len());
            for (idx, &(off, h)) in columns.iter().enumerate() {
                let expected: EF = dense[off..off + h]
                    .iter()
                    .copied()
                    .zip_eq(scalars.as_buffer()[..h].iter().copied())
                    .map(|(a, b)| b * a)
                    .sum();
                assert_eq!(got[idx], expected, "mismatch at col {idx} (off={off}, h={h})");
            }
        }
    }
}
