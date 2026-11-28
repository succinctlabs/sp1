use std::{
    ffi::{c_char, CStr},
    sync::OnceLock,
};

use crate::{CudaError, TaskScope};
use slop_alloc::{mem::CopyError, CopyIntoBackend, CopyToBackend, CpuBackend};
use sp1_gpu_sys::runtime::{cuda_get_device_name, cuda_mem_get_info};

pub trait DeviceCopy: Copy + 'static + Sized {}

impl<T: Copy + 'static + Sized> DeviceCopy for T {}

/// The device memory, in GiB, that may be in use while this process proves when
/// [`DEVICE_MEMORY_LIMIT_ENV`] does not say. It keeps the provers under 20 GiB, which leaves a
/// 24 GB device room for a display and for other processes.
pub const DEFAULT_DEVICE_MEMORY_LIMIT_GB: f64 = 19.75;

/// Overrides [`DEFAULT_DEVICE_MEMORY_LIMIT_GB`]. A limit above the device's memory lifts it.
pub const DEVICE_MEMORY_LIMIT_ENV: &str = "SP1_GPU_MEMORY_LIMIT_GB";

/// The device memory that this process leaves unused: what the device has beyond the limit. The
/// provers size their shards and their caches from what the functions below report, so a device
/// with more memory than the limit looks to them like one of that size, on which the CUDA context
/// of the process and the allocations of other processes count as memory in use.
pub fn cuda_reserved_memory() -> usize {
    static RESERVED: OnceLock<usize> = OnceLock::new();
    *RESERVED.get_or_init(|| {
        let limit = std::env::var(DEVICE_MEMORY_LIMIT_ENV)
            .ok()
            .and_then(|limit| limit.parse::<f64>().ok())
            .filter(|limit| *limit > 0.0)
            .unwrap_or(DEFAULT_DEVICE_MEMORY_LIMIT_GB);
        let (mut free, mut total) = (0, 0);
        match CudaError::result_from_ffi(unsafe { cuda_mem_get_info(&mut free, &mut total) }) {
            Ok(()) => total.saturating_sub((limit * (1u64 << 30) as f64) as usize),
            Err(_) => 0,
        }
    })
}

/// Returns a pair `(free, total)` of the amount of free and total memory on the device, less the
/// memory that the process leaves unused.
pub fn cuda_memory_info() -> Result<(usize, usize), CudaError> {
    let reserved = cuda_reserved_memory();
    let mut free: usize = 0;
    let mut total: usize = 0;
    CudaError::result_from_ffi(unsafe { cuda_mem_get_info(&mut free, &mut total) })?;
    Ok((free.saturating_sub(reserved), total.saturating_sub(reserved)))
}

/// Free device memory plus reusable pages in the current CUDA memory pool, less the memory that the
/// process leaves unused.
pub fn cuda_pool_available_memory() -> Result<usize, CudaError> {
    let reserved = cuda_reserved_memory();
    let mut available = 0;
    CudaError::result_from_ffi(unsafe {
        sp1_gpu_sys::runtime::cuda_pool_available_memory(&mut available)
    })?;
    Ok(available.saturating_sub(reserved))
}

/// Returns the name of the CUDA device the calling thread is bound to, e.g. `"NVIDIA L4"`.
///
/// The name is queried once and cached for the lifetime of the process, because the underlying
/// `cudaGetDeviceProperties` call materializes the whole device property struct and costs tens of
/// milliseconds on the first call. Errors are never cached, so a failed query may be retried.
pub fn cuda_device_name() -> Result<&'static str, CudaError> {
    static DEVICE_NAME: OnceLock<String> = OnceLock::new();
    if let Some(name) = DEVICE_NAME.get() {
        return Ok(name);
    }

    // `cudaDeviceProp::name` is a 256 byte NUL terminated buffer, and the shim NUL terminates
    // whatever it writes, so a NUL is always present within the buffer.
    let mut name = [0u8; 256];
    CudaError::result_from_ffi(unsafe {
        cuda_get_device_name(name.as_mut_ptr().cast::<c_char>(), name.len())
    })?;
    let name = CStr::from_bytes_until_nul(&name)
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();

    Ok(DEVICE_NAME.get_or_init(|| name))
}

pub trait IntoDevice: CopyIntoBackend<TaskScope, CpuBackend> + Sized {
    fn into_device_in(self, backend: &TaskScope) -> Result<Self::Output, CopyError> {
        self.copy_into_backend(backend)
    }
}

impl<T> IntoDevice for T where T: CopyIntoBackend<TaskScope, CpuBackend> + Sized {}

pub trait ToDevice: CopyToBackend<TaskScope, CpuBackend> + Sized {
    fn to_device_in(&self, backend: &TaskScope) -> Result<Self::Output, CopyError> {
        self.copy_to_backend(backend)
    }
}

impl<T> ToDevice for T where T: CopyToBackend<TaskScope, CpuBackend> + Sized {}

#[macro_export]
macro_rules! args {
    ($($arg:expr),*) => {
        [
            $(
                &$arg as *const _ as *mut std::ffi::c_void
            ),*
        ]
    };
}
