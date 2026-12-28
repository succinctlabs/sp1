use std::{slice, time::Duration};

use sp1_gpu_cudart::{
    run_sync_in_place, sys::runtime::cuda_stream_query, CudaError, DeviceBuffer, PinnedBuffer,
};

#[test]
fn borrowed_pinned_host_memory_is_ready_when_the_copy_returns() {
    run_sync_in_place(|scope| {
        // Small H2D (<= 64 KiB) is copied into an internal pinned staging buffer before
        // returning, so the caller can immediately overwrite its borrowed pinned host slice
        // even while the stream is still busy executing prior work.
        let mut host = PinnedBuffer::<u32>::with_capacity(1);
        let mut device = DeviceBuffer::with_capacity_in(1, scope.clone());
        let value = host.as_mut_slice()[0].write(42);
        scope.sleep(Duration::from_millis(30));
        unsafe {
            device.extend_from_host_slice(slice::from_ref(value)).unwrap();
        }
        // Overwrite the caller's pinned host buffer immediately without synchronizing first.
        host.as_mut_slice()[0].write(0);

        // Small D2H (<= 64 KiB) synchronizes before returning so the host slice is ready.
        scope.sleep(Duration::from_millis(30));
        let downloaded = unsafe {
            device.copy_to_host_slice(host.as_mut_slice()).unwrap();
            CudaError::result_from_ffi(cuda_stream_query(scope.handle()))
        };
        scope.synchronize_blocking().unwrap();
        downloaded.unwrap();
        assert_eq!(unsafe { host.as_slice()[0].assume_init() }, 42);

        // Large H2D (> 64 KiB) bypasses staging and must synchronize the stream before returning
        // so the caller's borrowed pinned host memory is no longer read by the GPU.
        const LARGE_LEN: usize = 20_000; // 80 KiB > 64 KiB staging threshold
        let mut large_host = PinnedBuffer::<u32>::with_capacity(LARGE_LEN);
        for (i, slot) in large_host.as_mut_slice().iter_mut().enumerate() {
            slot.write(i as u32 + 100);
        }
        let mut large_device = DeviceBuffer::with_capacity_in(LARGE_LEN, scope.clone());
        scope.sleep(Duration::from_millis(30));
        let large_uploaded = unsafe {
            let initialized = slice::from_raw_parts(large_host.as_ptr(), large_host.capacity());
            large_device.extend_from_host_slice(initialized).unwrap();
            CudaError::result_from_ffi(cuda_stream_query(scope.handle()))
        };
        // Immediately clobber the pinned host buffer after the large upload returns.
        for slot in large_host.as_mut_slice().iter_mut() {
            slot.write(0);
        }
        scope.synchronize_blocking().unwrap();
        large_uploaded.unwrap();

        // Large D2H (> 64 KiB) must also finish before returning.
        scope.sleep(Duration::from_millis(30));
        let large_downloaded = unsafe {
            large_device.copy_to_host_slice(large_host.as_mut_slice()).unwrap();
            CudaError::result_from_ffi(cuda_stream_query(scope.handle()))
        };
        scope.synchronize_blocking().unwrap();
        large_downloaded.unwrap();
        assert_eq!(unsafe { large_host.as_slice()[0].assume_init() }, 100);
        assert_eq!(
            unsafe { large_host.as_slice()[LARGE_LEN - 1].assume_init() },
            (LARGE_LEN - 1) as u32 + 100
        );
    })
    .unwrap();
}
