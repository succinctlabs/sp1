//! Native SSA CUDA JIT compiler for zerocheck Sequential chunks.
//!
//! Compiles each chip's [`ChunkBytecode`] DAGs directly into specialized CUDA kernels via NVRTC
//! and loads them through the CUDA Driver API (`libcuda.so.1` + `libnvrtc.so`), with an atomic
//! on-disk CUBIN cache under `~/.sp1/cache/zerocheck_jit/`.
//!
//! Compared to the generic bytecode interpreter (`zerocheck_fused_sequential*`), native SSA
//! kernels eliminate:
//! - The 8-opcode switch loop and global instruction/leaf/const table reads.
//! - The `K regs[MAX_REGS]` local-memory array (`16 KiB/thread` spills at `MAX_REGS = 1024`).
//! - Keeping all assertion roots live until the end of the chunk (each root is accumulated into
//!   the alpha-batched sum immediately at its definition site).
//! - Unnecessary extension-field multiplies when operands are base-field constants/publics.
//! - Redundant trace loads on 8 of the 12 bivariate interpolation nodes.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CString};
use std::fmt::Write as FmtWrite;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use slop_algebra::PrimeField32;
use sp1_gpu_air::ir::bytecode::{LEAF_SOURCE_MAIN_LOCAL, LEAF_SOURCE_PREPROCESSED_LOCAL};
use sp1_gpu_air::ir::{BcOp, ChunkBytecode};
use sp1_gpu_utils::{Ext, Felt};

use crate::prover::{ChipLayoutC, CompiledChip, CompiledChunk, WIDE_GKR_THRESHOLD};

const KB_MOD: u32 = 0x7f00_0001;
const KB_ONE: u32 = 0x01ff_fffe;
const KB_TWO: u32 = 0x03ff_fffc;
const KB_FOUR: u32 = 0x07ff_fff8;
const KB_NEG_ONE: u32 = KB_MOD - KB_ONE;
const KB_NEG_TWO: u32 = KB_MOD - KB_TWO;

/// Block size for JIT univariate and bivariate kernels.
pub(crate) const JIT_BLOCK_SIZE: u32 = 128;
/// Maximum number of Sequential chunks in a single chip to JIT-compile.
/// Chips with huge chunk counts (e.g. KeccakPermute=202, Secp256k1=155) stay on the
/// fused interpreter tier so cold compile stays fast and host RAM stays bounded.
const MAX_JIT_CHUNKS: usize = 16;
/// Number of concurrent non-blocking worker streams per checked-out stream pool.
const JIT_WORKER_STREAMS: usize = 8;

const CACHE_VERSION: &str = "zc_jit_v3";

// ============================================================================
// Dynamic CUDA Driver + NVRTC loader (zero extra crate dependencies)
// ============================================================================

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

type CuResult = c_int;
type NvrtcResult = c_int;
type CuDevice = c_int;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuStream = *mut c_void;
type CuEvent = *mut c_void;
type NvrtcProgram = *mut c_void;

const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
const CU_STREAM_NON_BLOCKING: c_uint = 1;
const CU_EVENT_DISABLE_TIMING: c_uint = 2;

type FnCuCtxGetDevice = unsafe extern "C" fn(*mut CuDevice) -> CuResult;
type FnCuDeviceGetAttribute = unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult;
type FnCuModuleLoadData = unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult;
type FnCuModuleUnload = unsafe extern "C" fn(CuModule) -> CuResult;
type FnCuModuleGetFunction =
    unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult;
type FnCuLaunchKernel = unsafe extern "C" fn(
    CuFunction,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    CuStream,
    *mut *mut c_void,
    *mut *mut c_void,
) -> CuResult;
type FnCuStreamCreate = unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult;
type FnCuStreamWaitEvent = unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult;
type FnCuEventCreate = unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult;
type FnCuEventRecord = unsafe extern "C" fn(CuEvent, CuStream) -> CuResult;

type FnNvrtcCreateProgram = unsafe extern "C" fn(
    *mut NvrtcProgram,
    *const c_char,
    *const c_char,
    c_int,
    *const *const c_char,
    *const *const c_char,
) -> NvrtcResult;
type FnNvrtcCompileProgram =
    unsafe extern "C" fn(NvrtcProgram, c_int, *const *const c_char) -> NvrtcResult;
type FnNvrtcGetCubinSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnNvrtcGetCubin = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
type FnNvrtcGetPtxSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnNvrtcGetPtx = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
type FnNvrtcGetProgramLogSize = unsafe extern "C" fn(NvrtcProgram, *mut usize) -> NvrtcResult;
type FnNvrtcGetProgramLog = unsafe extern "C" fn(NvrtcProgram, *mut c_char) -> NvrtcResult;
type FnNvrtcDestroyProgram = unsafe extern "C" fn(*mut NvrtcProgram) -> NvrtcResult;

struct CudaJitApi {
    cu_ctx_get_device: FnCuCtxGetDevice,
    cu_device_get_attribute: FnCuDeviceGetAttribute,
    cu_module_load_data: FnCuModuleLoadData,
    cu_module_unload: FnCuModuleUnload,
    cu_module_get_function: FnCuModuleGetFunction,
    cu_launch_kernel: FnCuLaunchKernel,
    cu_stream_create: Option<FnCuStreamCreate>,
    cu_stream_wait_event: Option<FnCuStreamWaitEvent>,
    cu_event_create: Option<FnCuEventCreate>,
    cu_event_record: Option<FnCuEventRecord>,
    nvrtc_create_program: FnNvrtcCreateProgram,
    nvrtc_compile_program: FnNvrtcCompileProgram,
    nvrtc_get_cubin_size: Option<FnNvrtcGetCubinSize>,
    nvrtc_get_cubin: Option<FnNvrtcGetCubin>,
    nvrtc_get_ptx_size: FnNvrtcGetPtxSize,
    nvrtc_get_ptx: FnNvrtcGetPtx,
    nvrtc_get_program_log_size: FnNvrtcGetProgramLogSize,
    nvrtc_get_program_log: FnNvrtcGetProgramLog,
    nvrtc_destroy_program: FnNvrtcDestroyProgram,
}

// SAFETY: All fields are immutable function pointers into dynamically loaded system libraries.
unsafe impl Send for CudaJitApi {}
unsafe impl Sync for CudaJitApi {}

#[cfg(unix)]
unsafe fn load_sym<T>(handle: *mut c_void, name: &str) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let ptr = dlsym(handle, cname.as_ptr());
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

#[cfg(unix)]
unsafe fn open_any(names: &[&str]) -> Option<*mut c_void> {
    for &name in names {
        let cname = CString::new(name).ok()?;
        let handle = dlopen(cname.as_ptr(), RTLD_NOW);
        if !handle.is_null() {
            return Some(handle);
        }
    }
    None
}

fn jit_api() -> Option<&'static CudaJitApi> {
    static API: OnceLock<Option<CudaJitApi>> = OnceLock::new();
    API.get_or_init(|| {
        #[cfg(not(unix))]
        {
            return None;
        }
        #[cfg(unix)]
        unsafe {
            let cuda_lib = open_any(&["libcuda.so.1", "libcuda.so"])?;
            let nvrtc_lib =
                open_any(&["libnvrtc.so.13", "libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"])?;
            Some(CudaJitApi {
                cu_ctx_get_device: load_sym(cuda_lib, "cuCtxGetDevice")?,
                cu_device_get_attribute: load_sym(cuda_lib, "cuDeviceGetAttribute")?,
                cu_module_load_data: load_sym(cuda_lib, "cuModuleLoadData")?,
                cu_module_unload: load_sym(cuda_lib, "cuModuleUnload")?,
                cu_module_get_function: load_sym(cuda_lib, "cuModuleGetFunction")?,
                cu_launch_kernel: load_sym(cuda_lib, "cuLaunchKernel")?,
                cu_stream_create: load_sym(cuda_lib, "cuStreamCreate"),
                cu_stream_wait_event: load_sym(cuda_lib, "cuStreamWaitEvent"),
                cu_event_create: load_sym(cuda_lib, "cuEventCreate"),
                cu_event_record: load_sym(cuda_lib, "cuEventRecord"),
                nvrtc_create_program: load_sym(nvrtc_lib, "nvrtcCreateProgram")?,
                nvrtc_compile_program: load_sym(nvrtc_lib, "nvrtcCompileProgram")?,
                nvrtc_get_cubin_size: load_sym(nvrtc_lib, "nvrtcGetCUBINSize"),
                nvrtc_get_cubin: load_sym(nvrtc_lib, "nvrtcGetCUBIN"),
                nvrtc_get_ptx_size: load_sym(nvrtc_lib, "nvrtcGetPTXSize")?,
                nvrtc_get_ptx: load_sym(nvrtc_lib, "nvrtcGetPTX")?,
                nvrtc_get_program_log_size: load_sym(nvrtc_lib, "nvrtcGetProgramLogSize")?,
                nvrtc_get_program_log: load_sym(nvrtc_lib, "nvrtcGetProgramLog")?,
                nvrtc_destroy_program: load_sym(nvrtc_lib, "nvrtcDestroyProgram")?,
            })
        }
    })
    .as_ref()
}

// ============================================================================
// Concurrent CUDA Worker Stream Pool (race-free via RAII checkout across sync)
// ============================================================================

struct RawStreamPool {
    streams: [CuStream; JIT_WORKER_STREAMS],
    ev_start: CuEvent,
    ev_done: [CuEvent; JIT_WORKER_STREAMS],
}

// SAFETY: CUDA stream/event handles belong to the primary context and are checked out
// exclusively by one caller until its main stream has synchronized.
unsafe impl Send for RawStreamPool {}

static STREAM_POOL_FREELIST: Mutex<Vec<RawStreamPool>> = Mutex::new(Vec::new());

/// RAII guard holding a set of non-blocking CUDA worker streams for one round's
/// fan-out/fan-in. Must be kept alive until the caller's `main_stream` has been
/// synchronized (e.g. after `copy_into_host_vec`), guaranteeing all worker stream
/// operations and events have finished before the pool is reused.
pub(crate) struct JitStreamPoolGuard {
    pool: Option<RawStreamPool>,
}

impl Drop for JitStreamPoolGuard {
    fn drop(&mut self) {
        if let Some(pool) = self.pool.take() {
            if let Ok(mut list) = STREAM_POOL_FREELIST.lock() {
                list.push(pool);
            }
        }
    }
}

impl JitStreamPoolGuard {
    /// Check out a worker stream pool (or create one lazily in the active CUDA context).
    pub(crate) fn checkout() -> Self {
        if let Ok(mut list) = STREAM_POOL_FREELIST.lock() {
            if let Some(pool) = list.pop() {
                return Self { pool: Some(pool) };
            }
        }
        let pool = jit_api().and_then(|api| {
            let stream_create = api.cu_stream_create?;
            let event_create = api.cu_event_create?;
            api.cu_stream_wait_event?;
            api.cu_event_record?;
            unsafe {
                let mut streams = [std::ptr::null_mut(); JIT_WORKER_STREAMS];
                for s in &mut streams {
                    if stream_create(s, CU_STREAM_NON_BLOCKING) != 0 || s.is_null() {
                        return None;
                    }
                }
                let mut ev_start: CuEvent = std::ptr::null_mut();
                if event_create(&mut ev_start, CU_EVENT_DISABLE_TIMING) != 0 || ev_start.is_null() {
                    return None;
                }
                let mut ev_done = [std::ptr::null_mut(); JIT_WORKER_STREAMS];
                for ev in &mut ev_done {
                    if event_create(ev, CU_EVENT_DISABLE_TIMING) != 0 || ev.is_null() {
                        return None;
                    }
                }
                Some(RawStreamPool { streams, ev_start, ev_done })
            }
        });
        Self { pool }
    }

    /// Fan out `count` independent launches across worker streams with GPU-side event sync
    /// (zero CPU synchronization). Calls `f(idx, stream)` for each `idx in 0..count`.
    pub(crate) unsafe fn fan_out<F>(&self, main_stream: *mut c_void, count: usize, mut f: F)
    where
        F: FnMut(usize, *mut c_void),
    {
        if count <= 1 {
            for i in 0..count {
                f(i, main_stream);
            }
            return;
        }
        let Some(pool) = self.pool.as_ref() else {
            for i in 0..count {
                f(i, main_stream);
            }
            return;
        };
        let api = jit_api().expect("CUDA JIT API must be initialized");
        let record = api.cu_event_record.unwrap();
        let wait = api.cu_stream_wait_event.unwrap();
        let n_workers = count.min(JIT_WORKER_STREAMS);

        assert_eq!(record(pool.ev_start, main_stream), 0);
        for w in 0..n_workers {
            assert_eq!(wait(pool.streams[w], pool.ev_start, 0), 0);
        }
        for i in 0..count {
            f(i, pool.streams[i % n_workers]);
        }
        for w in 0..n_workers {
            assert_eq!(record(pool.ev_done[w], pool.streams[w]), 0);
            assert_eq!(wait(main_stream, pool.ev_done[w], 0), 0);
        }
    }
}

// ============================================================================
// Public handles stored in MachineBytecode / ChunkDeviceBufs
// ============================================================================

/// Owns a loaded `CUmodule` for one chip; unloaded automatically on Drop.
pub(crate) struct JitModule {
    module: CuModule,
}

// SAFETY: `CUmodule` handles are thread-safe within the process primary CUDA context.
unsafe impl Send for JitModule {}
unsafe impl Sync for JitModule {}

impl Drop for JitModule {
    fn drop(&mut self) {
        if !self.module.is_null() {
            if let Some(api) = jit_api() {
                unsafe {
                    let _ = (api.cu_module_unload)(self.module);
                }
            }
        }
    }
}

/// Non-owning `CUfunction` handles for one Sequential chunk (valid as long as its `JitModule`
/// lives in `MachineBytecode`).
#[derive(Clone, Copy)]
pub(crate) struct JitChunkKernels {
    pub uni_ext: CuFunction,
    pub biv_kb: CuFunction,
}

// SAFETY: `CUfunction` handles are immutable handles owned by `JitModule`.
unsafe impl Send for JitChunkKernels {}
unsafe impl Sync for JitChunkKernels {}

/// Kernel arguments for launching a JIT extension-field univariate kernel (`zc_uni_ext_*`).
pub(crate) struct UniLaunchArgs {
    pub chip_layouts: *const ChipLayoutC,
    pub trace_data: *const c_void,
    pub public_values: *const Felt,
    pub powers_of_alpha: *const Ext,
    pub partial_lagrange: *const Ext,
    pub powers_of_lambda: *const Ext,
    pub gkr_powers: *const Ext,
    pub chip_idx: u32,
    pub chip_alpha_offset: u32,
    pub row_count: u32,
    pub tile_rows: u32,
    pub rest_point_dim: u32,
    pub partials: *mut Ext,
}

/// Kernel arguments for launching a JIT bivariate kernel (`zc_biv_kb_*`).
pub(crate) struct BivLaunchArgs {
    pub chip_layouts: *const ChipLayoutC,
    pub trace_data: *const Felt,
    pub public_values: *const Felt,
    pub powers_of_alpha: *const Ext,
    pub partial_lagrange: *const Ext,
    pub powers_of_lambda: *const Ext,
    pub chip_idx: u32,
    pub chip_alpha_offset: u32,
    pub quad_count: u32,
    pub rest_point_dim: u32,
    pub partials: *mut Ext,
}

/// Choose adaptive rows-per-block (`tile_rows`) for `zc_uni_ext_*` so medium/small chips
/// expose enough blocks to fill SMs while large chips amortize block reduction.
#[inline]
pub(crate) fn adaptive_uni_tile_rows(row_count: u32) -> u32 {
    if row_count <= 4096 {
        JIT_BLOCK_SIZE
    } else if row_count <= 16384 {
        JIT_BLOCK_SIZE * 2
    } else {
        JIT_BLOCK_SIZE * 4
    }
}

/// Launch a JIT univariate chunk kernel on `stream`.
pub(crate) unsafe fn launch_jit_uni(
    func: CuFunction,
    n_blocks: u32,
    stream: *mut c_void,
    mut a: UniLaunchArgs,
) {
    let api = jit_api().expect("CUDA JIT API must be initialized when launching JIT kernel");
    let mut params: [*mut c_void; 13] = [
        (&mut a.chip_layouts as *mut *const ChipLayoutC).cast(),
        (&mut a.trace_data as *mut *const c_void).cast(),
        (&mut a.public_values as *mut *const Felt).cast(),
        (&mut a.powers_of_alpha as *mut *const Ext).cast(),
        (&mut a.partial_lagrange as *mut *const Ext).cast(),
        (&mut a.powers_of_lambda as *mut *const Ext).cast(),
        (&mut a.gkr_powers as *mut *const Ext).cast(),
        (&mut a.chip_idx as *mut u32).cast(),
        (&mut a.chip_alpha_offset as *mut u32).cast(),
        (&mut a.row_count as *mut u32).cast(),
        (&mut a.tile_rows as *mut u32).cast(),
        (&mut a.rest_point_dim as *mut u32).cast(),
        (&mut a.partials as *mut *mut Ext).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        func,
        n_blocks,
        1,
        3,
        JIT_BLOCK_SIZE,
        1,
        1,
        0,
        stream,
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    );
    assert_eq!(rc, 0, "cuLaunchKernel failed for zerocheck JIT uni kernel: err={rc}");
}

/// Launch a JIT bivariate chunk kernel on `stream`.
pub(crate) unsafe fn launch_jit_biv(
    func: CuFunction,
    n_blocks: u32,
    stream: *mut c_void,
    mut a: BivLaunchArgs,
) {
    let api = jit_api().expect("CUDA JIT API must be initialized when launching JIT kernel");
    let mut params: [*mut c_void; 11] = [
        (&mut a.chip_layouts as *mut *const ChipLayoutC).cast(),
        (&mut a.trace_data as *mut *const Felt).cast(),
        (&mut a.public_values as *mut *const Felt).cast(),
        (&mut a.powers_of_alpha as *mut *const Ext).cast(),
        (&mut a.partial_lagrange as *mut *const Ext).cast(),
        (&mut a.powers_of_lambda as *mut *const Ext).cast(),
        (&mut a.chip_idx as *mut u32).cast(),
        (&mut a.chip_alpha_offset as *mut u32).cast(),
        (&mut a.quad_count as *mut u32).cast(),
        (&mut a.rest_point_dim as *mut u32).cast(),
        (&mut a.partials as *mut *mut Ext).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        func,
        n_blocks,
        1,
        1,
        JIT_BLOCK_SIZE,
        1,
        1,
        0,
        stream,
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    );
    assert_eq!(rc, 0, "cuLaunchKernel failed for zerocheck JIT biv kernel: err={rc}");
}

// ============================================================================
// Lazy Per-Chip Compilation + Disk Cache Orchestrator
// ============================================================================

/// Serializes NVRTC compilations across threads/machines so peak compiler host
/// RAM stays tightly bounded even when multiple machines initialize together.
static NVRTC_COMPILE_LOCK: Mutex<()> = Mutex::new(());

struct LoadedChipJit {
    _module: JitModule,
    /// Indexed by chunk_idx within the chip.
    chunks: Vec<Option<JitChunkKernels>>,
}

/// Lazily compiled & disk-cached native SSA CUDA kernels for a single chip.
///
/// Unused chips (the majority of core precompiles on any given program) never
/// pay NVRTC compile time, host memory, or device CUBIN memory. On first use,
/// the chip is loaded from `~/.sp1/cache/zerocheck_jit/` (or compiled once via
/// NVRTC and written atomically to disk), and the pending host bytecode copy
/// is immediately freed.
pub(crate) struct LazyChipJit {
    chip_name: String,
    decoupled_gkr: bool,
    total_chunks: usize,
    pending: Mutex<Option<Vec<(usize, ChunkBytecode)>>>,
    loaded: OnceLock<Option<LoadedChipJit>>,
}

impl LazyChipJit {
    /// Returns the JIT kernels for `chunk_idx`, compiling/loading the chip on
    /// first access. Returns `None` if JIT is disabled or compilation failed.
    pub(crate) fn get_chunk(&self, chunk_idx: usize) -> Option<JitChunkKernels> {
        let loaded = self.loaded.get_or_init(|| self.compile_and_load());
        loaded.as_ref().and_then(|l| l.chunks.get(chunk_idx).copied().flatten())
    }

    fn compile_and_load(&self) -> Option<LoadedChipJit> {
        let seq_chunks = self.pending.lock().unwrap().take()?;
        if seq_chunks.is_empty() {
            return None;
        }
        let api = jit_api()?;
        let (cc_major, cc_minor) = current_device_cc(api)?;

        let refs: Vec<(usize, &ChunkBytecode)> =
            seq_chunks.iter().map(|(ci, bc)| (*ci, bc)).collect();
        let source = generate_chip_cuda_source(&refs, self.decoupled_gkr);
        let seq_indices: Vec<usize> = seq_chunks.iter().map(|(ci, _)| *ci).collect();
        // Free host bytecode immediately once CUDA source has been generated.
        drop(seq_chunks);

        let (h1, h2) = fnv1a_128(CACHE_VERSION, cc_major, cc_minor, &source);
        let cache_dir = cache_directory();
        let cache_path = cache_dir.as_ref().map(|dir| {
            dir.join(format!("{CACHE_VERSION}_sm{cc_major}{cc_minor}_{h1:016x}{h2:016x}.bin"))
        });

        let bin = if let Some(cached) = cache_path.as_ref().and_then(|p| std::fs::read(p).ok()) {
            drop(source);
            cached
        } else {
            let t0 = std::time::Instant::now();
            let compiled = {
                let _guard = NVRTC_COMPILE_LOCK.lock().unwrap();
                // Re-check disk cache in case another thread compiled the same chip.
                if let Some(cached) = cache_path.as_ref().and_then(|p| std::fs::read(p).ok()) {
                    Some(cached)
                } else {
                    let b = compile_nvrtc(api, &self.chip_name, &source, cc_major, cc_minor);
                    if let (Some(bytes), Some(path)) = (&b, &cache_path) {
                        if let Some(dir) = &cache_dir {
                            let _ = std::fs::create_dir_all(dir);
                        }
                        write_cache_atomic(path, bytes);
                    }
                    b
                }
            };
            drop(source);
            if std::env::var("SP1_GPU_ZEROCHECK_TIMING").is_ok() {
                tracing::info!(
                    "zerocheck JIT: compiled chip {} ({} chunks) in {:?}",
                    self.chip_name,
                    seq_indices.len(),
                    t0.elapsed()
                );
            }
            compiled?
        };

        let mut module: CuModule = std::ptr::null_mut();
        let rc = unsafe { (api.cu_module_load_data)(&mut module, bin.as_ptr().cast()) };
        drop(bin);
        if rc != 0 || module.is_null() {
            tracing::warn!(
                "zerocheck JIT: cuModuleLoadData failed for chip {} (err={rc}); using interpreter",
                self.chip_name
            );
            return None;
        }

        let mut chunks = vec![None; self.total_chunks];
        for &ci in &seq_indices {
            let uni_ext = get_module_fn(api, module, &format!("zc_uni_ext_c{ci}"));
            let biv_kb = get_module_fn(api, module, &format!("zc_biv_kb_c{ci}"));
            match (uni_ext, biv_kb) {
                (Some(ue), Some(bk)) => {
                    chunks[ci] = Some(JitChunkKernels { uni_ext: ue, biv_kb: bk });
                }
                _ => {
                    tracing::warn!(
                        "zerocheck JIT: failed to resolve functions for chip {}; using interpreter",
                        self.chip_name
                    );
                    unsafe {
                        let _ = (api.cu_module_unload)(module);
                    }
                    return None;
                }
            }
        }

        Some(LoadedChipJit { _module: JitModule { module }, chunks })
    }
}

/// Prepare lazy per-chip JIT handles for all chips in `compiled`, consuming their
/// Sequential [`ChunkBytecode`]s without extra cloning.
///
/// Returns `None` entries if `SP1_GPU_ZEROCHECK_NO_JIT` is set, if `libcuda`/`libnvrtc`
/// are unavailable, for chips without Sequential chunks, or for giant precompile chips
/// exceeding `MAX_JIT_CHUNKS`.
pub(crate) fn prepare_machine_jit(compiled: Vec<CompiledChip>) -> Vec<Option<Arc<LazyChipJit>>> {
    let jit_enabled = std::env::var("SP1_GPU_ZEROCHECK_NO_JIT").is_err() && jit_api().is_some();
    if !jit_enabled {
        return vec![None; compiled.len()];
    }

    compiled
        .into_iter()
        .map(|chip| {
            let decoupled_gkr = chip.main_width + chip.prep_width > WIDE_GKR_THRESHOLD;
            let total_chunks = chip.chunks.len();
            let seq_chunks: Vec<(usize, ChunkBytecode)> = chip
                .chunks
                .into_iter()
                .enumerate()
                .filter_map(|(ci, ch)| match ch {
                    CompiledChunk::Sequential(bc) => Some((ci, bc)),
                    CompiledChunk::ColumnTile(_) => None,
                })
                .collect();
            if seq_chunks.is_empty() || seq_chunks.len() > MAX_JIT_CHUNKS {
                None
            } else {
                Some(Arc::new(LazyChipJit {
                    chip_name: chip.name,
                    decoupled_gkr,
                    total_chunks,
                    pending: Mutex::new(Some(seq_chunks)),
                    loaded: OnceLock::new(),
                }))
            }
        })
        .collect()
}

fn current_device_cc(api: &CudaJitApi) -> Option<(i32, i32)> {
    unsafe {
        let mut dev: CuDevice = 0;
        if (api.cu_ctx_get_device)(&mut dev) != 0 {
            return None;
        }
        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        if (api.cu_device_get_attribute)(
            &mut major,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
            dev,
        ) != 0
        {
            return None;
        }
        if (api.cu_device_get_attribute)(
            &mut minor,
            CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
            dev,
        ) != 0
        {
            return None;
        }
        Some((major, minor))
    }
}

fn get_module_fn(api: &CudaJitApi, module: CuModule, name: &str) -> Option<CuFunction> {
    let cname = CString::new(name).ok()?;
    let mut func: CuFunction = std::ptr::null_mut();
    let rc = unsafe { (api.cu_module_get_function)(&mut func, module, cname.as_ptr()) };
    if rc == 0 && !func.is_null() {
        Some(func)
    } else {
        None
    }
}

fn compile_nvrtc(
    api: &CudaJitApi,
    chip_name: &str,
    source: &str,
    cc_major: i32,
    cc_minor: i32,
) -> Option<Vec<u8>> {
    let c_src = CString::new(source).ok()?;
    let c_name = CString::new(format!("{chip_name}.cu")).ok()?;
    let use_cubin = api.nvrtc_get_cubin_size.is_some() && api.nvrtc_get_cubin.is_some();
    let arch_flag = if use_cubin {
        CString::new(format!("--gpu-architecture=sm_{cc_major}{cc_minor}")).ok()?
    } else {
        CString::new(format!("--gpu-architecture=compute_{cc_major}{cc_minor}")).ok()?
    };
    let opts: [*const c_char; 1] = [arch_flag.as_ptr()];

    unsafe {
        let mut prog: NvrtcProgram = std::ptr::null_mut();
        let rc = (api.nvrtc_create_program)(
            &mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        );
        if rc != 0 || prog.is_null() {
            tracing::warn!("zerocheck JIT: nvrtcCreateProgram failed for {chip_name}: err={rc}");
            return None;
        }

        let compile_rc = (api.nvrtc_compile_program)(prog, opts.len() as c_int, opts.as_ptr());
        if compile_rc != 0 {
            let mut log_size = 0usize;
            if (api.nvrtc_get_program_log_size)(prog, &mut log_size) == 0 && log_size > 1 {
                let mut log_buf = vec![0u8; log_size];
                if (api.nvrtc_get_program_log)(prog, log_buf.as_mut_ptr().cast()) == 0 {
                    let msg = String::from_utf8_lossy(&log_buf);
                    tracing::warn!(
                        "zerocheck JIT: NVRTC compile failed for {chip_name} (err={compile_rc}):\n{msg}"
                    );
                }
            } else {
                tracing::warn!(
                    "zerocheck JIT: NVRTC compile failed for {chip_name} (err={compile_rc})"
                );
            }
            let _ = (api.nvrtc_destroy_program)(&mut prog);
            return None;
        }

        let result = if let (Some(get_sz), Some(get_bin)) =
            (api.nvrtc_get_cubin_size, api.nvrtc_get_cubin)
        {
            let mut sz = 0usize;
            if get_sz(prog, &mut sz) == 0 && sz > 0 {
                let mut buf = vec![0u8; sz];
                if get_bin(prog, buf.as_mut_ptr().cast()) == 0 {
                    Some(buf)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let result = result.or_else(|| {
            let mut sz = 0usize;
            if (api.nvrtc_get_ptx_size)(prog, &mut sz) == 0 && sz > 0 {
                let mut buf = vec![0u8; sz];
                if (api.nvrtc_get_ptx)(prog, buf.as_mut_ptr().cast()) == 0 {
                    Some(buf)
                } else {
                    None
                }
            } else {
                None
            }
        });

        let _ = (api.nvrtc_destroy_program)(&mut prog);
        result
    }
}

fn cache_directory() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("SP1_GPU_ZEROCHECK_JIT_CACHE") {
        if !dir.is_empty() {
            return Some(PathBuf::from(dir));
        }
    }
    let home = std::env::var("HOME").ok()?;
    Some(PathBuf::from(home).join(".sp1").join("cache").join("zerocheck_jit"))
}

fn write_cache_atomic(path: &PathBuf, bytes: &[u8]) {
    let pid = std::process::id();
    let tid = std::thread::current().id();
    let tmp = path.with_extension(format!("tmp.{pid}.{tid:?}"));
    if std::fs::write(&tmp, bytes).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

fn fnv1a_128(version: &str, cc_major: i32, cc_minor: i32, src: &str) -> (u64, u64) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x1000_0000_01b3_cdef;
    let mut feed = |bytes: &[u8]| {
        for &b in bytes {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x0100_0000_01b3);
            h2 ^= (b as u64).wrapping_add(0x9e37_79b9);
            h2 = h2.wrapping_mul(0x0000_0100_0000_01b3).rotate_left(7);
        }
    };
    feed(version.as_bytes());
    feed(&cc_major.to_le_bytes());
    feed(&cc_minor.to_le_bytes());
    feed(src.as_bytes());
    (h1, h2)
}

// ============================================================================
// KoalaBear host Montgomery helpers (for compile-time constant folding)
// ============================================================================

#[inline]
fn felt_to_monty(f: Felt) -> u32 {
    (((f.as_canonical_u32() as u64) << 32) % (KB_MOD as u64)) as u32
}

#[inline]
fn kb_add_host(a: u32, b: u32) -> u32 {
    let s = a + b;
    if s >= KB_MOD {
        s - KB_MOD
    } else {
        s
    }
}

#[inline]
fn kb_sub_host(a: u32, b: u32) -> u32 {
    if a >= b {
        a - b
    } else {
        a + KB_MOD - b
    }
}

#[inline]
fn kb_neg_host(a: u32) -> u32 {
    if a == 0 {
        0
    } else {
        KB_MOD - a
    }
}

#[inline]
fn kb_mul_host(a: u32, b: u32) -> u32 {
    let prod = (a as u64) * (b as u64);
    let red = (prod as u32).wrapping_mul(0x7eff_ffff);
    let t = (prod + (red as u64) * (KB_MOD as u64)) >> 32;
    let t = t as u32;
    if t >= KB_MOD {
        t - KB_MOD
    } else {
        t
    }
}

// ============================================================================
// SSA IR & Algebraic Simplification
// ============================================================================

type SsaId = usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SsaNode {
    Const(u32),
    Leaf(u16),
    Public(u32),
    Add(SsaId, SsaId),
    Sub(SsaId, SsaId),
    Mul(SsaId, SsaId),
    Neg(SsaId),
}

struct SsaChunk {
    nodes: Vec<SsaNode>,
    live: Vec<bool>,
    is_base_in_ext: Vec<bool>,
    /// For each SSA node id, the list of chip-relative `alpha_idx` assertions rooted at this node.
    asserts_at: Vec<Vec<u32>>,
    /// Constant non-zero assertions `(monty_const, alpha_idx)` (rare, e.g. constant-valued roots).
    const_asserts: Vec<(u32, u32)>,
}

fn build_ssa_chunk(bc: &ChunkBytecode) -> SsaChunk {
    let mut nodes: Vec<SsaNode> = Vec::with_capacity(bc.instrs.len() + 4);
    let mut cse: HashMap<SsaNode, SsaId> = HashMap::with_capacity(bc.instrs.len() + 4);

    let intern = |node: SsaNode, nodes: &mut Vec<SsaNode>, cse: &mut HashMap<SsaNode, SsaId>| {
        if let Some(&id) = cse.get(&node) {
            return id;
        }
        let id = nodes.len();
        nodes.push(node);
        cse.insert(node, id);
        id
    };

    let make_add =
        |a: SsaId, b: SsaId, nodes: &mut Vec<SsaNode>, cse: &mut HashMap<SsaNode, SsaId>| match (
            nodes[a], nodes[b],
        ) {
            (SsaNode::Const(0), _) => b,
            (_, SsaNode::Const(0)) => a,
            (SsaNode::Const(x), SsaNode::Const(y)) => {
                intern(SsaNode::Const(kb_add_host(x, y)), nodes, cse)
            }
            _ => {
                let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
                intern(SsaNode::Add(lo, hi), nodes, cse)
            }
        };

    let make_neg =
        |a: SsaId, nodes: &mut Vec<SsaNode>, cse: &mut HashMap<SsaNode, SsaId>| match nodes[a] {
            SsaNode::Const(x) => intern(SsaNode::Const(kb_neg_host(x)), nodes, cse),
            SsaNode::Neg(inner) => inner,
            _ => intern(SsaNode::Neg(a), nodes, cse),
        };

    let make_sub =
        |a: SsaId, b: SsaId, nodes: &mut Vec<SsaNode>, cse: &mut HashMap<SsaNode, SsaId>| {
            if a == b {
                return intern(SsaNode::Const(0), nodes, cse);
            }
            match (nodes[a], nodes[b]) {
                (_, SsaNode::Const(0)) => a,
                (SsaNode::Const(0), _) => make_neg(b, nodes, cse),
                (SsaNode::Const(x), SsaNode::Const(y)) => {
                    intern(SsaNode::Const(kb_sub_host(x, y)), nodes, cse)
                }
                _ => intern(SsaNode::Sub(a, b), nodes, cse),
            }
        };

    let make_mul = |a: SsaId,
                    b: SsaId,
                    nodes: &mut Vec<SsaNode>,
                    cse: &mut HashMap<SsaNode, SsaId>| match (nodes[a], nodes[b])
    {
        (SsaNode::Const(0), _) | (_, SsaNode::Const(0)) => intern(SsaNode::Const(0), nodes, cse),
        (SsaNode::Const(KB_ONE), _) => b,
        (_, SsaNode::Const(KB_ONE)) => a,
        (SsaNode::Const(KB_NEG_ONE), _) => make_neg(b, nodes, cse),
        (_, SsaNode::Const(KB_NEG_ONE)) => make_neg(a, nodes, cse),
        (SsaNode::Const(KB_TWO), _) => make_add(b, b, nodes, cse),
        (_, SsaNode::Const(KB_TWO)) => make_add(a, a, nodes, cse),
        (SsaNode::Const(KB_NEG_TWO), _) => {
            let d = make_add(b, b, nodes, cse);
            make_neg(d, nodes, cse)
        }
        (_, SsaNode::Const(KB_NEG_TWO)) => {
            let d = make_add(a, a, nodes, cse);
            make_neg(d, nodes, cse)
        }
        (SsaNode::Const(KB_FOUR), _) => {
            let d = make_add(b, b, nodes, cse);
            make_add(d, d, nodes, cse)
        }
        (_, SsaNode::Const(KB_FOUR)) => {
            let d = make_add(a, a, nodes, cse);
            make_add(d, d, nodes, cse)
        }
        (SsaNode::Const(x), SsaNode::Const(y)) => {
            intern(SsaNode::Const(kb_mul_host(x, y)), nodes, cse)
        }
        _ => {
            let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
            intern(SsaNode::Mul(lo, hi), nodes, cse)
        }
    };

    let mut slots: Vec<SsaId> = vec![0; (bc.max_reg as usize).max(1)];
    for instr in &bc.instrs {
        let id = match instr.opcode {
            x if x == BcOp::LoadLeaf as u8 => intern(SsaNode::Leaf(instr.a), &mut nodes, &mut cse),
            x if x == BcOp::LoadConst as u8 => {
                let m = felt_to_monty(bc.consts[instr.a as usize]);
                intern(SsaNode::Const(m), &mut nodes, &mut cse)
            }
            x if x == BcOp::LoadPublic as u8 => {
                let pv_idx = bc.publics[instr.a as usize];
                intern(SsaNode::Public(pv_idx), &mut nodes, &mut cse)
            }
            x if x == BcOp::AddF as u8 => {
                make_add(slots[instr.a as usize], slots[instr.b as usize], &mut nodes, &mut cse)
            }
            x if x == BcOp::SubF as u8 => {
                make_sub(slots[instr.a as usize], slots[instr.b as usize], &mut nodes, &mut cse)
            }
            x if x == BcOp::MulF as u8 => {
                make_mul(slots[instr.a as usize], slots[instr.b as usize], &mut nodes, &mut cse)
            }
            x if x == BcOp::NegF as u8 => make_neg(slots[instr.a as usize], &mut nodes, &mut cse),
            x if x == BcOp::MulConst as u8 => {
                let m = felt_to_monty(bc.consts[instr.b as usize]);
                let cid = intern(SsaNode::Const(m), &mut nodes, &mut cse);
                make_mul(slots[instr.a as usize], cid, &mut nodes, &mut cse)
            }
            other => unreachable!("unsupported BcOp {other}"),
        };
        slots[instr.out as usize] = id;
    }

    let mut asserts_at: Vec<Vec<u32>> = vec![Vec::new(); nodes.len()];
    let mut const_asserts: Vec<(u32, u32)> = Vec::new();
    let mut live = vec![false; nodes.len()];
    let mut stack: Vec<SsaId> = Vec::with_capacity(bc.asserts.len());

    for &(reg, alpha_idx) in &bc.asserts {
        let id = slots[reg as usize];
        match nodes[id] {
            SsaNode::Const(0) => {}
            SsaNode::Const(c) => const_asserts.push((c, alpha_idx)),
            _ => {
                asserts_at[id].push(alpha_idx);
                if !live[id] {
                    live[id] = true;
                    stack.push(id);
                }
            }
        }
    }

    while let Some(id) = stack.pop() {
        match nodes[id] {
            SsaNode::Add(a, b) | SsaNode::Sub(a, b) | SsaNode::Mul(a, b) => {
                if !live[a] {
                    live[a] = true;
                    stack.push(a);
                }
                if !live[b] {
                    live[b] = true;
                    stack.push(b);
                }
            }
            SsaNode::Neg(a) => {
                if !live[a] {
                    live[a] = true;
                    stack.push(a);
                }
            }
            SsaNode::Const(_) | SsaNode::Leaf(_) | SsaNode::Public(_) => {}
        }
    }

    let mut is_base_in_ext = vec![false; nodes.len()];
    for (id, &node) in nodes.iter().enumerate() {
        is_base_in_ext[id] = match node {
            SsaNode::Const(_) | SsaNode::Public(_) => true,
            SsaNode::Leaf(_) => false,
            SsaNode::Add(a, b) | SsaNode::Sub(a, b) | SsaNode::Mul(a, b) => {
                is_base_in_ext[a] && is_base_in_ext[b]
            }
            SsaNode::Neg(a) => is_base_in_ext[a],
        };
    }

    SsaChunk { nodes, live, is_base_in_ext, asserts_at, const_asserts }
}

// ============================================================================
// Header-Free CUDA C++ Code Generator
// ============================================================================

const CUDA_PREAMBLE: &str = r#"
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

static constexpr uint32_t KB_MOD = 0x7f000001u;
static constexpr uint32_t KB_M = 0x7effffffu;
static constexpr uint32_t KB_MUL2_32 = 0x01fffffeu;
static constexpr uint32_t KB_W = 3u;
static constexpr uint32_t KB_W_X_MUL2_32 = 3u * 0x01fffffeu;

struct __align__(16) Ext4 {
    uint32_t v[4];
};

struct ChipLayout {
    uint64_t main_ptr;
    uint64_t preprocessed_ptr;
    uint32_t height;
    uint32_t _pad;
};

__device__ __forceinline__ uint32_t kb_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return s >= KB_MOD ? s - KB_MOD : s;
}

__device__ __forceinline__ uint32_t kb_sub(uint32_t a, uint32_t b) {
    uint32_t d = a - b;
    return a < b ? d + KB_MOD : d;
}

__device__ __forceinline__ uint32_t kb_neg(uint32_t a) {
    return a == 0u ? 0u : (KB_MOD - a);
}

__device__ __forceinline__ uint32_t kb_mul(uint32_t a, uint32_t b) {
    uint32_t tl, th;
    asm volatile(
        "mul.lo.u32 %0, %2, %3;\n\t"
        "mul.hi.u32 %1, %2, %3;\n\t"
        : "=r"(tl), "=r"(th)
        : "r"(a), "r"(b));
    uint32_t red = tl * KB_M;
    asm volatile(
        "mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(tl), "+r"(th)
        : "r"(red), "r"(KB_MOD));
    return th >= KB_MOD ? th - KB_MOD : th;
}

__device__ __forceinline__ uint64_t kb_fold64(uint64_t x) {
    return (uint64_t)(uint32_t)x + (uint64_t)(uint32_t)(x >> 32) * (uint64_t)KB_MUL2_32;
}

__device__ __forceinline__ uint32_t kb_monty_reduce_small(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t red = lo * KB_M;
    asm volatile(
        "mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(lo), "+r"(hi)
        : "r"(red), "r"(KB_MOD));
    return hi >= KB_MOD ? hi - KB_MOD : hi;
}

__device__ __forceinline__ Ext4 ext_zero() {
    Ext4 r;
    r.v[0] = 0u; r.v[1] = 0u; r.v[2] = 0u; r.v[3] = 0u;
    return r;
}

__device__ __forceinline__ Ext4 load_ext(const Ext4* __restrict__ ptr, uint64_t idx) {
    uint4 u = __ldg(reinterpret_cast<const uint4*>(ptr + idx));
    Ext4 r;
    r.v[0] = u.x; r.v[1] = u.y; r.v[2] = u.z; r.v[3] = u.w;
    return r;
}

__device__ __forceinline__ void store_ext(Ext4* __restrict__ ptr, uint64_t idx, Ext4 val) {
    uint4 u;
    u.x = val.v[0]; u.y = val.v[1]; u.z = val.v[2]; u.w = val.v[3];
    *reinterpret_cast<uint4*>(ptr + idx) = u;
}

__device__ __forceinline__ Ext4 ext_add(Ext4 a, Ext4 b) {
    Ext4 r;
    r.v[0] = kb_add(a.v[0], b.v[0]);
    r.v[1] = kb_add(a.v[1], b.v[1]);
    r.v[2] = kb_add(a.v[2], b.v[2]);
    r.v[3] = kb_add(a.v[3], b.v[3]);
    return r;
}

__device__ __forceinline__ Ext4 ext_sub(Ext4 a, Ext4 b) {
    Ext4 r;
    r.v[0] = kb_sub(a.v[0], b.v[0]);
    r.v[1] = kb_sub(a.v[1], b.v[1]);
    r.v[2] = kb_sub(a.v[2], b.v[2]);
    r.v[3] = kb_sub(a.v[3], b.v[3]);
    return r;
}

__device__ __forceinline__ Ext4 ext_neg(Ext4 a) {
    Ext4 r;
    r.v[0] = kb_neg(a.v[0]);
    r.v[1] = kb_neg(a.v[1]);
    r.v[2] = kb_neg(a.v[2]);
    r.v[3] = kb_neg(a.v[3]);
    return r;
}

__device__ __forceinline__ Ext4 ext_add_kb(Ext4 a, uint32_t b) {
    a.v[0] = kb_add(a.v[0], b);
    return a;
}

__device__ __forceinline__ Ext4 ext_sub_kb(Ext4 a, uint32_t b) {
    a.v[0] = kb_sub(a.v[0], b);
    return a;
}

__device__ __forceinline__ Ext4 kb_sub_ext(uint32_t a, Ext4 b) {
    Ext4 r;
    r.v[0] = kb_sub(a, b.v[0]);
    r.v[1] = kb_neg(b.v[1]);
    r.v[2] = kb_neg(b.v[2]);
    r.v[3] = kb_neg(b.v[3]);
    return r;
}

__device__ __forceinline__ Ext4 ext_mul_kb(Ext4 a, uint32_t b) {
    Ext4 r;
    r.v[0] = kb_mul(a.v[0], b);
    r.v[1] = kb_mul(a.v[1], b);
    r.v[2] = kb_mul(a.v[2], b);
    r.v[3] = kb_mul(a.v[3], b);
    return r;
}

__device__ __forceinline__ Ext4 ext_mul(Ext4 a, Ext4 b) {
    uint64_t a0 = (uint64_t)a.v[0] * b.v[0];
    uint64_t a1 = (uint64_t)a.v[1] * b.v[0] + (uint64_t)a.v[0] * b.v[1];
    uint64_t a2 = (uint64_t)a.v[2] * b.v[0] + (uint64_t)a.v[1] * b.v[1] + (uint64_t)a.v[0] * b.v[2];
    uint64_t a3 = (uint64_t)a.v[3] * b.v[0] + (uint64_t)a.v[2] * b.v[1] + (uint64_t)a.v[1] * b.v[2] + (uint64_t)a.v[0] * b.v[3];
    uint64_t a4 = (uint64_t)a.v[3] * b.v[1] + (uint64_t)a.v[2] * b.v[2] + (uint64_t)a.v[1] * b.v[3];
    uint64_t a5 = (uint64_t)a.v[3] * b.v[2] + (uint64_t)a.v[2] * b.v[3];
    uint64_t a6 = (uint64_t)a.v[3] * b.v[3];
    a0 += (uint64_t)(uint32_t)a4 * KB_W + (uint64_t)(uint32_t)(a4 >> 32) * KB_W_X_MUL2_32;
    a1 += (uint64_t)(uint32_t)a5 * KB_W + (uint64_t)(uint32_t)(a5 >> 32) * KB_W_X_MUL2_32;
    a2 += (uint64_t)(uint32_t)a6 * KB_W + (uint64_t)(uint32_t)(a6 >> 32) * KB_W_X_MUL2_32;
    a0 = kb_fold64(a0);
    a1 = kb_fold64(a1);
    a2 = kb_fold64(a2);
    a3 = kb_fold64(a3);
    Ext4 r;
    r.v[0] = kb_monty_reduce_small(a0);
    r.v[1] = kb_monty_reduce_small(a1);
    r.v[2] = kb_monty_reduce_small(a2);
    r.v[3] = kb_monty_reduce_small(a3);
    return r;
}

__device__ __forceinline__ void ext_mul_acc64(
    Ext4 a, Ext4 b,
    uint64_t& s0, uint64_t& s1, uint64_t& s2, uint64_t& s3
) {
    uint64_t a0 = (uint64_t)a.v[0] * b.v[0];
    uint64_t a1 = (uint64_t)a.v[1] * b.v[0] + (uint64_t)a.v[0] * b.v[1];
    uint64_t a2 = (uint64_t)a.v[2] * b.v[0] + (uint64_t)a.v[1] * b.v[1] + (uint64_t)a.v[0] * b.v[2];
    uint64_t a3 = (uint64_t)a.v[3] * b.v[0] + (uint64_t)a.v[2] * b.v[1] + (uint64_t)a.v[1] * b.v[2] + (uint64_t)a.v[0] * b.v[3];
    uint64_t a4 = (uint64_t)a.v[3] * b.v[1] + (uint64_t)a.v[2] * b.v[2] + (uint64_t)a.v[1] * b.v[3];
    uint64_t a5 = (uint64_t)a.v[3] * b.v[2] + (uint64_t)a.v[2] * b.v[3];
    uint64_t a6 = (uint64_t)a.v[3] * b.v[3];
    a0 += (uint64_t)(uint32_t)a4 * KB_W + (uint64_t)(uint32_t)(a4 >> 32) * KB_W_X_MUL2_32;
    a1 += (uint64_t)(uint32_t)a5 * KB_W + (uint64_t)(uint32_t)(a5 >> 32) * KB_W_X_MUL2_32;
    a2 += (uint64_t)(uint32_t)a6 * KB_W + (uint64_t)(uint32_t)(a6 >> 32) * KB_W_X_MUL2_32;
    s0 += kb_fold64(a0);
    s1 += kb_fold64(a1);
    s2 += kb_fold64(a2);
    s3 += kb_fold64(a3);
}

__device__ __forceinline__ void ext_mul_kb_acc64(
    Ext4 a, uint32_t b,
    uint64_t& s0, uint64_t& s1, uint64_t& s2, uint64_t& s3
) {
    s0 += kb_fold64((uint64_t)a.v[0] * b);
    s1 += kb_fold64((uint64_t)a.v[1] * b);
    s2 += kb_fold64((uint64_t)a.v[2] * b);
    s3 += kb_fold64((uint64_t)a.v[3] * b);
}

// Branchless linear interpolation of an Ext4 pair at x in {0, 2, 4} using hoisted weights:
//   e=0: o_off=0, w0=1,  w1=0, w_bias=0
//   e=1: o_off=1, w0=-1, w1=2, w_bias=1*KB_MOD
//   e=2: o_off=1, w0=-3, w1=4, w_bias=3*KB_MOD
__device__ __forceinline__ Ext4 interp_pair_ext_fast(
    const Ext4* __restrict__ p,
    uint32_t o_off,
    int w0,
    int w1,
    int64_t w_bias
) {
    Ext4 z = load_ext(p, 0ULL);
    Ext4 o = load_ext(p, (uint64_t)o_off);
    Ext4 r;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t s = w_bias + (int64_t)w0 * (int64_t)z.v[k] + (int64_t)w1 * (int64_t)o.v[k];
        uint32_t q = (uint32_t)((uint64_t)s >> 31);
        uint32_t u = ((uint32_t)s & 0x7fffffffu) + q * 0x00ffffffu;
        r.v[k] = u >= KB_MOD ? (u - KB_MOD) : u;
    }
    return r;
}

// Branchless bilinear interpolation of a KoalaBear quadruple on the 12 non-boolean nodes of
// {0, 1, 2, 4}^2 using hoisted integer weights (w00, w01, w10, w11) and non-negativity bias.
// Always produces exact reduced result in [0, KB_MOD - 1] with zero branches.
__device__ __forceinline__ uint32_t interp_quad_kb_fast(
    const uint32_t* __restrict__ p,
    uint32_t hi_off,
    int w00,
    int w01,
    int w10,
    int w11,
    int64_t w_bias
) {
    uint32_t r00 = __ldg(p);
    uint32_t r01 = __ldg(p + 1u);
    uint32_t r10 = __ldg(p + hi_off);
    uint32_t r11 = __ldg(p + hi_off + 1u);
    int64_t s = w_bias
        + (int64_t)w00 * (int64_t)r00
        + (int64_t)w01 * (int64_t)r01
        + (int64_t)w10 * (int64_t)r10
        + (int64_t)w11 * (int64_t)r11;
    uint32_t q = (uint32_t)((uint64_t)s >> 31);
    uint32_t u = ((uint32_t)s & 0x7fffffffu) + q * 0x00ffffffu;
    return u >= KB_MOD ? (u - KB_MOD) : u;
}

__device__ __forceinline__ Ext4 block_reduce_ext(Ext4 val) {
    __shared__ Ext4 smem[8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t n_warps = blockDim.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Ext4 o;
        o.v[0] = __shfl_down_sync(0xffffffffu, val.v[0], offset);
        o.v[1] = __shfl_down_sync(0xffffffffu, val.v[1], offset);
        o.v[2] = __shfl_down_sync(0xffffffffu, val.v[2], offset);
        o.v[3] = __shfl_down_sync(0xffffffffu, val.v[3], offset);
        val = ext_add(val, o);
    }
    if (lane == 0u) {
        smem[warp] = val;
    }
    __syncthreads();
    if (warp == 0u) {
        val = (lane < n_warps) ? smem[lane] : ext_zero();
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            Ext4 o;
            o.v[0] = __shfl_down_sync(0xffffffffu, val.v[0], offset);
            o.v[1] = __shfl_down_sync(0xffffffffu, val.v[1], offset);
            o.v[2] = __shfl_down_sync(0xffffffffu, val.v[2], offset);
            o.v[3] = __shfl_down_sync(0xffffffffu, val.v[3], offset);
            val = ext_add(val, o);
        }
    }
    return val;
}
"#;

fn generate_chip_cuda_source(chunks: &[(usize, &ChunkBytecode)], decoupled_gkr: bool) -> String {
    let mut out = String::with_capacity(16 * 1024);
    out.push_str(CUDA_PREAMBLE);

    for &(chunk_idx, bc) in chunks {
        let ssa = build_ssa_chunk(bc);
        let gkr_main = if decoupled_gkr { 0 } else { bc.gkr_main_width };
        let gkr_prep = if decoupled_gkr { 0 } else { bc.gkr_prep_width };

        emit_uni_ext_kernel(&mut out, chunk_idx, bc, &ssa, gkr_main, gkr_prep);
        emit_biv_kb_kernel(&mut out, chunk_idx, bc, &ssa);
    }

    out
}

fn emit_hoisted_publics(out: &mut String, ssa: &SsaChunk) {
    for (id, &node) in ssa.nodes.iter().enumerate() {
        if !ssa.live[id] {
            continue;
        }
        if let SsaNode::Public(pv_idx) = node {
            let _ = writeln!(out, "    const uint32_t v{id} = __ldg(public_values + {pv_idx}u);");
        }
    }
}

fn kb_expr(ssa: &SsaChunk, id: SsaId) -> String {
    match ssa.nodes[id] {
        SsaNode::Const(c) => format!("0x{c:08x}u"),
        _ => format!("v{id}"),
    }
}

fn emit_kb_assert_accum(
    out: &mut String,
    val_expr: &str,
    alpha_idx: u32,
    batched: &mut usize,
    indent: &str,
) {
    let _ = writeln!(
        out,
        "{indent}{{ Ext4 _a = load_ext(powers_of_alpha, chip_alpha_offset + {alpha_idx}u); \
         uint32_t _r = {val_expr}; \
         s0 += (uint64_t)_a.v[0] * _r; s1 += (uint64_t)_a.v[1] * _r; \
         s2 += (uint64_t)_a.v[2] * _r; s3 += (uint64_t)_a.v[3] * _r; }}"
    );
    *batched += 1;
    if *batched == 4 {
        let _ = writeln!(
            out,
            "{indent}s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
        );
        *batched = 0;
    }
}

fn emit_ext_assert_accum(
    out: &mut String,
    val_expr: &str,
    is_base: bool,
    alpha_idx: u32,
    batched: &mut usize,
) {
    if is_base {
        let _ = writeln!(
            out,
            "        ext_mul_kb_acc64(load_ext(powers_of_alpha, chip_alpha_offset + {alpha_idx}u), {val_expr}, s0, s1, s2, s3);"
        );
    } else {
        let _ = writeln!(
            out,
            "        ext_mul_acc64(load_ext(powers_of_alpha, chip_alpha_offset + {alpha_idx}u), {val_expr}, s0, s1, s2, s3);"
        );
    }
    *batched += 1;
    if *batched == 16 {
        let _ = writeln!(
            out,
            "        s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
        );
        *batched = 0;
    }
}

fn emit_uni_ext_kernel(
    out: &mut String,
    chunk_idx: usize,
    bc: &ChunkBytecode,
    ssa: &SsaChunk,
    gkr_main: u32,
    gkr_prep: u32,
) {
    let _ = writeln!(
        out,
        r#"
extern "C" __global__ void zc_uni_ext_c{chunk_idx}(
    const ChipLayout* __restrict__ chip_layouts,
    const Ext4* __restrict__ trace_data,
    const uint32_t* __restrict__ public_values,
    const Ext4* __restrict__ powers_of_alpha,
    const Ext4* __restrict__ partial_lagrange,
    const Ext4* __restrict__ powers_of_lambda,
    const Ext4* __restrict__ gkr_powers,
    uint32_t chip_idx,
    uint32_t chip_alpha_offset,
    uint32_t row_count,
    uint32_t tile_rows,
    uint32_t rest_point_dim,
    Ext4* __restrict__ partials
) {{
    const ChipLayout lay = chip_layouts[chip_idx];
    const uint64_t h64 = (uint64_t)lay.height;
    const int e = (int)blockIdx.z;
    const uint32_t o_off = (e == 0) ? 0u : 1u;
    const int w0 = (e == 0) ? 1 : ((e == 1) ? -1 : -3);
    const int w1 = (e == 0) ? 0 : ((e == 1) ? 2 : 4);
    const int64_t w_bias = (e == 0) ? 0LL : ((e == 1) ? (int64_t)KB_MOD : (3LL * (int64_t)KB_MOD));
    const uint32_t row_start = blockIdx.x * tile_rows;
    uint32_t row_end = row_start + tile_rows;
    if (row_end > row_count) row_end = row_count;
    const uint32_t row_limit = 1u << rest_point_dim;
    if (row_end > row_limit) row_end = row_limit;
    Ext4 thread_acc = ext_zero();"#
    );

    emit_hoisted_publics(out, ssa);

    let _ = writeln!(
        out,
        r#"    for (uint32_t row_idx = row_start + threadIdx.x; row_idx < row_end; row_idx += blockDim.x) {{
        const Ext4* main_row = trace_data + lay.main_ptr + ((uint64_t)row_idx << 1);
        const Ext4* prep_row = trace_data + lay.preprocessed_ptr + ((uint64_t)row_idx << 1);
        uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;"#
    );

    let mut batched = 0usize;
    for &(c, alpha_idx) in &ssa.const_asserts {
        emit_ext_assert_accum(out, &format!("0x{c:08x}u"), true, alpha_idx, &mut batched);
    }

    for (id, &node) in ssa.nodes.iter().enumerate() {
        if !ssa.live[id] {
            continue;
        }
        let is_base = ssa.is_base_in_ext[id];
        match node {
            SsaNode::Const(_) | SsaNode::Public(_) => {}
            SsaNode::Leaf(leaf_idx) => {
                let leaf = bc.leaves[leaf_idx as usize];
                let row_ptr = if leaf.source == LEAF_SOURCE_MAIN_LOCAL {
                    "main_row"
                } else {
                    debug_assert_eq!(leaf.source, LEAF_SOURCE_PREPROCESSED_LOCAL);
                    "prep_row"
                };
                let _ = writeln!(
                    out,
                    "        Ext4 v{id} = interp_pair_ext_fast({row_ptr} + {}ULL * h64, o_off, w0, w1, w_bias);",
                    leaf.col
                );
            }
            SsaNode::Add(a, b) => {
                let ea = kb_expr(ssa, a);
                let eb = kb_expr(ssa, b);
                match (ssa.is_base_in_ext[a], ssa.is_base_in_ext[b]) {
                    (true, true) => {
                        let _ = writeln!(out, "        uint32_t v{id} = kb_add({ea}, {eb});");
                    }
                    (false, true) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_add_kb({ea}, {eb});");
                    }
                    (true, false) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_add_kb({eb}, {ea});");
                    }
                    (false, false) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_add({ea}, {eb});");
                    }
                }
            }
            SsaNode::Sub(a, b) => {
                let ea = kb_expr(ssa, a);
                let eb = kb_expr(ssa, b);
                match (ssa.is_base_in_ext[a], ssa.is_base_in_ext[b]) {
                    (true, true) => {
                        let _ = writeln!(out, "        uint32_t v{id} = kb_sub({ea}, {eb});");
                    }
                    (false, true) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_sub_kb({ea}, {eb});");
                    }
                    (true, false) => {
                        let _ = writeln!(out, "        Ext4 v{id} = kb_sub_ext({ea}, {eb});");
                    }
                    (false, false) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_sub({ea}, {eb});");
                    }
                }
            }
            SsaNode::Mul(a, b) => {
                let ea = kb_expr(ssa, a);
                let eb = kb_expr(ssa, b);
                match (ssa.is_base_in_ext[a], ssa.is_base_in_ext[b]) {
                    (true, true) => {
                        let _ = writeln!(out, "        uint32_t v{id} = kb_mul({ea}, {eb});");
                    }
                    (false, true) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_mul_kb({ea}, {eb});");
                    }
                    (true, false) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_mul_kb({eb}, {ea});");
                    }
                    (false, false) => {
                        let _ = writeln!(out, "        Ext4 v{id} = ext_mul({ea}, {eb});");
                    }
                }
            }
            SsaNode::Neg(a) => {
                let ea = kb_expr(ssa, a);
                if is_base {
                    let _ = writeln!(out, "        uint32_t v{id} = kb_neg({ea});");
                } else {
                    let _ = writeln!(out, "        Ext4 v{id} = ext_neg({ea});");
                }
            }
        }
        for &alpha_idx in &ssa.asserts_at[id] {
            let expr = kb_expr(ssa, id);
            emit_ext_assert_accum(out, &expr, is_base, alpha_idx, &mut batched);
        }
    }

    if gkr_main > 0 || gkr_prep > 0 {
        if batched > 0 {
            let _ = writeln!(
                out,
                "        s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
            );
        }
        if gkr_main > 0 {
            let _ = writeln!(
                out,
                r#"        #pragma unroll 4
        for (uint32_t i = 0u; i < {gkr_main}u; i++) {{
            Ext4 _v = interp_pair_ext_fast(main_row + (uint64_t)i * h64, o_off, w0, w1, w_bias);
            ext_mul_acc64(load_ext(gkr_powers, i), _v, s0, s1, s2, s3);
            if ((i & 15u) == 15u) {{
                s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);
            }}
        }}"#
            );
            if (gkr_main & 15) != 0 {
                let _ = writeln!(
                    out,
                    "        s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
                );
            }
        }
        if gkr_prep > 0 {
            let _ = writeln!(
                out,
                r#"        #pragma unroll 4
        for (uint32_t i = 0u; i < {gkr_prep}u; i++) {{
            Ext4 _v = interp_pair_ext_fast(prep_row + (uint64_t)i * h64, o_off, w0, w1, w_bias);
            ext_mul_acc64(load_ext(gkr_powers, {gkr_main}u + i), _v, s0, s1, s2, s3);
            if ((i & 15u) == 15u) {{
                s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);
            }}
        }}"#
            );
            if (gkr_prep & 15) != 0 {
                let _ = writeln!(
                    out,
                    "        s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
                );
            }
        }
    } else if batched > 0 {
        let _ = writeln!(
            out,
            "        s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
        );
    }

    let _ = writeln!(
        out,
        r#"        Ext4 acc;
        acc.v[0] = kb_monty_reduce_small(s0);
        acc.v[1] = kb_monty_reduce_small(s1);
        acc.v[2] = kb_monty_reduce_small(s2);
        acc.v[3] = kb_monty_reduce_small(s3);
        Ext4 eq = load_ext(partial_lagrange, row_idx);
        thread_acc = ext_add(thread_acc, ext_mul(acc, eq));
    }}
    Ext4 block_sum = block_reduce_ext(thread_acc);
    if (threadIdx.x == 0u) {{
        Ext4 lambda = load_ext(powers_of_lambda, chip_idx);
        store_ext(partials, (uint64_t)blockIdx.x * 3ULL + (uint64_t)e, ext_mul(block_sum, lambda));
    }}
}}"#
    );
}

fn emit_biv_kb_kernel(out: &mut String, chunk_idx: usize, bc: &ChunkBytecode, ssa: &SsaChunk) {
    let _ = writeln!(
        out,
        r#"
extern "C" __global__ void zc_biv_kb_c{chunk_idx}(
    const ChipLayout* __restrict__ chip_layouts,
    const uint32_t* __restrict__ trace_data,
    const uint32_t* __restrict__ public_values,
    const Ext4* __restrict__ powers_of_alpha,
    const Ext4* __restrict__ partial_lagrange,
    const Ext4* __restrict__ powers_of_lambda,
    uint32_t chip_idx,
    uint32_t chip_alpha_offset,
    uint32_t quad_count,
    uint32_t rest_point_dim,
    Ext4* __restrict__ partials
) {{
    const uint32_t tile_idx = blockIdx.x / 12u;
    const int e = (int)(blockIdx.x % 12u);
    const ChipLayout lay = chip_layouts[chip_idx];
    const uint64_t h64 = (uint64_t)lay.height;
    const uint32_t quad_idx = tile_idx * blockDim.x + threadIdx.x;
    const uint32_t row_limit = 1u << rest_point_dim;
    const bool active = (quad_idx < quad_count) && (quad_idx < row_limit);
    const bool full_quad = ((quad_idx << 2) | 3u) < lay.height;
    const uint32_t hi_off = full_quad ? 2u : 0u;
    int ax0, ax1, ay0, ay1;
    switch (e) {{
        case 0:  ax0 =  1; ax1 = 0; ay0 = -1; ay1 = 2; break;
        case 1:  ax0 =  1; ax1 = 0; ay0 = -3; ay1 = 4; break;
        case 2:  ax0 =  0; ax1 = 1; ay0 = -1; ay1 = 2; break;
        case 3:  ax0 =  0; ax1 = 1; ay0 = -3; ay1 = 4; break;
        case 4:  ax0 = -1; ax1 = 2; ay0 =  1; ay1 = 0; break;
        case 5:  ax0 = -1; ax1 = 2; ay0 =  0; ay1 = 1; break;
        case 6:  ax0 = -1; ax1 = 2; ay0 = -1; ay1 = 2; break;
        case 7:  ax0 = -1; ax1 = 2; ay0 = -3; ay1 = 4; break;
        case 8:  ax0 = -3; ax1 = 4; ay0 =  1; ay1 = 0; break;
        case 9:  ax0 = -3; ax1 = 4; ay0 =  0; ay1 = 1; break;
        case 10: ax0 = -3; ax1 = 4; ay0 = -1; ay1 = 2; break;
        default: ax0 = -3; ax1 = 4; ay0 = -3; ay1 = 4; break;
    }}
    const int w00 = ax0 * ay0;
    const int w01 = ax0 * ay1;
    const int w10 = full_quad ? (ax1 * ay0) : 0;
    const int w11 = full_quad ? (ax1 * ay1) : 0;
    const int neg_sum = (w00 < 0 ? -w00 : 0) + (w01 < 0 ? -w01 : 0)
                      + (w10 < 0 ? -w10 : 0) + (w11 < 0 ? -w11 : 0);
    const int64_t w_bias = (int64_t)neg_sum * (int64_t)KB_MOD;
    Ext4 thread_acc = ext_zero();"#
    );

    emit_hoisted_publics(out, ssa);

    let _ = writeln!(
        out,
        r#"    if (active) {{
        const uint32_t* main_row = trace_data + lay.main_ptr + ((uint64_t)quad_idx << 2);
        const uint32_t* prep_row = trace_data + lay.preprocessed_ptr + ((uint64_t)quad_idx << 2);
        uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;"#
    );

    let mut batched = 0usize;
    for &(c, alpha_idx) in &ssa.const_asserts {
        emit_kb_assert_accum(out, &format!("0x{c:08x}u"), alpha_idx, &mut batched, "        ");
    }

    for (id, &node) in ssa.nodes.iter().enumerate() {
        if !ssa.live[id] {
            continue;
        }
        match node {
            SsaNode::Const(_) | SsaNode::Public(_) => {}
            SsaNode::Leaf(leaf_idx) => {
                let leaf = bc.leaves[leaf_idx as usize];
                let row_ptr = if leaf.source == LEAF_SOURCE_MAIN_LOCAL {
                    "main_row"
                } else {
                    debug_assert_eq!(leaf.source, LEAF_SOURCE_PREPROCESSED_LOCAL);
                    "prep_row"
                };
                let _ = writeln!(
                    out,
                    "        uint32_t v{id} = interp_quad_kb_fast({row_ptr} + {}ULL * h64, hi_off, w00, w01, w10, w11, w_bias);",
                    leaf.col
                );
            }
            SsaNode::Add(a, b) => {
                let ea = kb_expr(ssa, a);
                let eb = kb_expr(ssa, b);
                let _ = writeln!(out, "        uint32_t v{id} = kb_add({ea}, {eb});");
            }
            SsaNode::Sub(a, b) => {
                let ea = kb_expr(ssa, a);
                let eb = kb_expr(ssa, b);
                let _ = writeln!(out, "        uint32_t v{id} = kb_sub({ea}, {eb});");
            }
            SsaNode::Mul(a, b) => {
                let ea = kb_expr(ssa, a);
                let eb = kb_expr(ssa, b);
                let _ = writeln!(out, "        uint32_t v{id} = kb_mul({ea}, {eb});");
            }
            SsaNode::Neg(a) => {
                let ea = kb_expr(ssa, a);
                let _ = writeln!(out, "        uint32_t v{id} = kb_neg({ea});");
            }
        }
        for &alpha_idx in &ssa.asserts_at[id] {
            let expr = kb_expr(ssa, id);
            emit_kb_assert_accum(out, &expr, alpha_idx, &mut batched, "        ");
        }
    }

    if batched > 0 {
        let _ = writeln!(
            out,
            "        s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
        );
    }

    let _ = writeln!(
        out,
        r#"        Ext4 acc;
        acc.v[0] = kb_monty_reduce_small(s0);
        acc.v[1] = kb_monty_reduce_small(s1);
        acc.v[2] = kb_monty_reduce_small(s2);
        acc.v[3] = kb_monty_reduce_small(s3);
        Ext4 eq = load_ext(partial_lagrange, quad_idx);
        thread_acc = ext_mul(acc, eq);
    }}
    Ext4 block_sum = block_reduce_ext(thread_acc);
    if (threadIdx.x == 0u) {{
        Ext4 lambda = load_ext(powers_of_lambda, chip_idx);
        store_ext(partials, (uint64_t)blockIdx.x, ext_mul(block_sum, lambda));
    }}
}}"#
    );
}
