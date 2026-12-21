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
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use slop_algebra::PrimeField32;
use sp1_gpu_air::ir::bytecode::{LEAF_SOURCE_MAIN_LOCAL, LEAF_SOURCE_PREPROCESSED_LOCAL};
use sp1_gpu_air::ir::{BcOp, ChunkBytecode};
use sp1_gpu_utils::{Ext, Felt};

use crate::prover::{ChipLayoutC, CompiledChip, CompiledChunk};

const KB_MOD: u32 = 0x7f00_0001;
const KB_ONE: u32 = 0x01ff_fffe;
const KB_TWO: u32 = 0x03ff_fffc;
const KB_FOUR: u32 = 0x07ff_fff8;
const KB_NEG_ONE: u32 = KB_MOD - KB_ONE;
const KB_NEG_TWO: u32 = KB_MOD - KB_TWO;

/// Rows (univariate) or quads (bivariate) processed cooperatively per block (1 warp = 32 lanes).
/// Each block runs all evaluation nodes in lockstep across separate warps (`3` warps = 96 threads
/// for univariate, `12` warps = 384 threads for bivariate) on the exact same 32-row/quad tile,
/// keeping the tile hot in per-SM L1 cache (3x less uni DRAM/L2, ~10-12x less biv L2) with zero
/// shared memory and zero `__syncthreads()`.
pub(crate) const JIT_TILE_SIZE: u32 = 32;
const JIT_UNI_BLOCK_SIZE: u32 = JIT_TILE_SIZE * 3;
const JIT_BIV_BLOCK_SIZE: u32 = JIT_TILE_SIZE * 4;
/// Maximum number of Sequential chunks fused into one kernel group.
/// Keeping each group <= ~250 live SSA nodes amortizes tile overhead, warp reductions, and
/// cross-chunk leaf loads while keeping compile time and register pressure bounded.
const MAX_CHUNKS_PER_GROUP: usize = 4;
/// Maximum live SSA nodes fused into a single kernel group.
const MAX_GROUP_LIVE_NODES: usize = 250;
/// Maximum number of fused kernel groups (across multiple chips in the same register tier)
/// packed into a single shared NVRTC batch module. Each multi-group callee is marked `__noinline__`,
/// so `ptxas` compiles every group independently with fast compile time and zero cross-group
/// register inflation.
const MAX_GROUPS_PER_BATCH_MODULE: usize = 24;
/// Maximum live SSA nodes compiled in one NVRTC batch translation unit.
const MAX_BATCH_MODULE_LIVE_NODES: usize = 3000;
/// Number of concurrent non-blocking worker streams per checked-out stream pool.
const JIT_WORKER_STREAMS: usize = 8;

const CACHE_VERSION: &str = "zc_jit_v38";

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

    /// Fan out `count` independent launches across `main_stream` and worker streams with
    /// GPU-side event sync (zero CPU synchronization). Returns the number of auxiliary worker
    /// streams that must be joined via `fan_out_join`.
    pub(crate) unsafe fn fan_out_begin<F>(
        &self,
        main_stream: *mut c_void,
        count: usize,
        mut f: F,
    ) -> usize
    where
        F: FnMut(usize, *mut c_void),
    {
        if count <= 1 {
            for i in 0..count {
                f(i, main_stream);
            }
            return 0;
        }
        let Some(pool) = self.pool.as_ref() else {
            for i in 0..count {
                f(i, main_stream);
            }
            return 0;
        };
        let api = jit_api().expect("CUDA JIT API must be initialized");
        let record = api.cu_event_record.unwrap();
        let wait = api.cu_stream_wait_event.unwrap();
        // Use main_stream as lane 0 and up to JIT_WORKER_STREAMS auxiliary streams.
        let n_lanes = count.min(JIT_WORKER_STREAMS + 1);
        let n_aux = n_lanes - 1;

        assert_eq!(record(pool.ev_start, main_stream), 0);
        for w in 0..n_aux {
            assert_eq!(wait(pool.streams[w], pool.ev_start, 0), 0);
        }
        for i in 0..count {
            let lane = i % n_lanes;
            let stream = if lane == 0 { main_stream } else { pool.streams[lane - 1] };
            f(i, stream);
        }
        n_aux
    }

    /// Join `n_aux` auxiliary worker streams back onto `main_stream`.
    pub(crate) unsafe fn fan_out_join(&self, main_stream: *mut c_void, n_aux: usize) {
        if n_aux == 0 {
            return;
        }
        let Some(pool) = self.pool.as_ref() else {
            return;
        };
        let api = jit_api().expect("CUDA JIT API must be initialized");
        let record = api.cu_event_record.unwrap();
        let wait = api.cu_stream_wait_event.unwrap();
        for w in 0..n_aux {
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

/// Non-owning `CUfunction` handles for one compiled multi-chip batch module (valid as long as its
/// `JitModule` lives in `MachineJit`). Each batch module dispatches multiple `(chip, group)` items
/// in a single kernel launch via binary search over `items[0..n_items]`.
#[derive(Clone, Copy)]
pub(crate) struct BatchKernels {
    pub uni_ext_batch: CuFunction,
    pub biv_kb_batch: CuFunction,
}

// SAFETY: `CUfunction` handles are immutable handles owned by `JitModule`.
unsafe impl Send for BatchKernels {}
unsafe impl Sync for BatchKernels {}

/// Per-item dispatch descriptor for `zc_uni_ext_batch`. Matches `struct UniBatchItem` in CUDA.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct UniBatchItem {
    pub tile_end: u32,
    pub tile_start: u32,
    pub chip_idx: u32,
    pub chip_alpha_offset: u32,
    pub row_count: u32,
    pub group_id: u32,
    pub rows_per_tile: u32,
    pub _pad1: u32,
}

/// Per-item dispatch descriptor for `zc_biv_kb_batch`. Matches `struct BivBatchItem` in CUDA.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct BivBatchItem {
    pub tile_end: u32,
    pub tile_start: u32,
    pub chip_idx: u32,
    pub chip_alpha_offset: u32,
    pub chip_height: u32,
    pub quad_count: u32,
    pub group_id: u32,
    pub quads_per_tile: u32,
}

/// Kernel arguments for launching a batched JIT extension-field univariate kernel (`zc_uni_ext_batch`).
pub(crate) struct UniBatchLaunchArgs {
    pub chip_layouts: *const ChipLayoutC,
    pub trace_data: *const c_void,
    pub public_values: *const Felt,
    pub powers_of_alpha: *const Ext,
    pub partial_lagrange: *const Ext,
    pub powers_of_lambda: *const Ext,
    pub items: *const UniBatchItem,
    pub n_items: u32,
    pub rest_point_dim: u32,
    pub accum_u64: *mut u64,
}

/// Kernel arguments for launching a batched JIT bivariate kernel (`zc_biv_kb_batch`).
pub(crate) struct BivBatchLaunchArgs {
    pub chip_layouts: *const ChipLayoutC,
    pub trace_data: *const Felt,
    pub public_values: *const Felt,
    pub powers_of_alpha: *const Ext,
    pub partial_lagrange: *const Ext,
    pub powers_of_lambda: *const Ext,
    pub items: *const BivBatchItem,
    pub n_items: u32,
    pub rest_point_dim: u32,
    pub accum_u64: *mut u64,
}

/// Rows per block (`tile_rows`) for `zc_uni_ext_batch`: multiples of 32 rows shared across
/// 3 warps (`e_idx = 0, 1, 2`) so each warp reuses the hot L1 I-cache across multiple rows
/// while keeping enough blocks to saturate all SMs on smaller rounds.
#[inline]
pub(crate) fn adaptive_uni_tile_rows(row_count: u32) -> u32 {
    if row_count >= 65536 {
        JIT_TILE_SIZE * 4
    } else if row_count >= 16384 {
        JIT_TILE_SIZE * 2
    } else {
        JIT_TILE_SIZE
    }
}

/// Quads per block (`tile_quads`) for `zc_biv_kb_batch`: multiples of 32 quads shared across
/// 4 warps × 3 reps (all 12 bivariate nodes on the same hot L1 32-quad tile per step),
/// amortizing binary search, warp reduces, lambda multiplies, and L2 atomics.
#[inline]
pub(crate) fn adaptive_biv_tile_quads(quad_count: u32) -> u32 {
    if quad_count >= 32768 {
        JIT_TILE_SIZE * 4
    } else if quad_count >= 8192 {
        JIT_TILE_SIZE * 2
    } else {
        JIT_TILE_SIZE
    }
}

/// Launch a batched JIT univariate kernel (`grid = (total_tiles, 1, 1)`, `block = 96`) on `stream`.
/// Each 96-thread block runs all 3 evaluation points (`e_idx = threadIdx.x >> 5`) in lockstep
/// over the same tile, reducing per-tile sums via warp shuffle and accumulating directly into
/// 32-bucket L2 `uint64_t` accumulators.
pub(crate) unsafe fn launch_jit_uni_batch(
    func: CuFunction,
    total_tiles: u32,
    stream: *mut c_void,
    mut a: UniBatchLaunchArgs,
) {
    let api = jit_api().expect("CUDA JIT API must be initialized when launching JIT kernel");
    let mut params: [*mut c_void; 10] = [
        (&mut a.chip_layouts as *mut *const ChipLayoutC).cast(),
        (&mut a.trace_data as *mut *const c_void).cast(),
        (&mut a.public_values as *mut *const Felt).cast(),
        (&mut a.powers_of_alpha as *mut *const Ext).cast(),
        (&mut a.partial_lagrange as *mut *const Ext).cast(),
        (&mut a.powers_of_lambda as *mut *const Ext).cast(),
        (&mut a.items as *mut *const UniBatchItem).cast(),
        (&mut a.n_items as *mut u32).cast(),
        (&mut a.rest_point_dim as *mut u32).cast(),
        (&mut a.accum_u64 as *mut *mut u64).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        func,
        total_tiles,
        1,
        1,
        JIT_UNI_BLOCK_SIZE,
        1,
        1,
        0,
        stream,
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    );
    assert_eq!(rc, 0, "cuLaunchKernel failed for zerocheck JIT uni batch kernel: err={rc}");
}

/// Launch a batched JIT bivariate kernel (`grid = (total_tiles, 1, 1)`, `block = 192`) on `stream`.
/// Each 192-thread block runs all 12 evaluation nodes (6 warps × 2 reps) over the same 32 quads
/// and accumulates directly into 32-bucket L2 `uint64_t` accumulators.
pub(crate) unsafe fn launch_jit_biv_batch(
    func: CuFunction,
    total_tiles: u32,
    stream: *mut c_void,
    mut a: BivBatchLaunchArgs,
) {
    let api = jit_api().expect("CUDA JIT API must be initialized when launching JIT kernel");
    let mut params: [*mut c_void; 10] = [
        (&mut a.chip_layouts as *mut *const ChipLayoutC).cast(),
        (&mut a.trace_data as *mut *const Felt).cast(),
        (&mut a.public_values as *mut *const Felt).cast(),
        (&mut a.powers_of_alpha as *mut *const Ext).cast(),
        (&mut a.partial_lagrange as *mut *const Ext).cast(),
        (&mut a.powers_of_lambda as *mut *const Ext).cast(),
        (&mut a.items as *mut *const BivBatchItem).cast(),
        (&mut a.n_items as *mut u32).cast(),
        (&mut a.rest_point_dim as *mut u32).cast(),
        (&mut a.accum_u64 as *mut *mut u64).cast(),
    ];
    let rc = (api.cu_launch_kernel)(
        func,
        total_tiles,
        1,
        1,
        JIT_BIV_BLOCK_SIZE,
        1,
        1,
        0,
        stream,
        params.as_mut_ptr(),
        std::ptr::null_mut(),
    );
    assert_eq!(rc, 0, "cuLaunchKernel failed for zerocheck JIT biv batch kernel: err={rc}");
}

// ============================================================================
// Multi-Chip Greedy Disjoint Batch Cover + Disk Cache Orchestrator
// ============================================================================

/// Bounds concurrent NVRTC compilations across threads/machines so cold compile stays fast
/// while keeping peak compiler host RAM strictly within the 16 GiB budget.
const MAX_CONCURRENT_NVRTC: usize = 2;

struct NvrtcSemaphore {
    active: Mutex<usize>,
    cv: std::sync::Condvar,
}

impl NvrtcSemaphore {
    fn acquire(&self) -> NvrtcPermit<'_> {
        let mut active = self.active.lock().unwrap();
        while *active >= MAX_CONCURRENT_NVRTC {
            active = self.cv.wait(active).unwrap();
        }
        *active += 1;
        NvrtcPermit { sem: self }
    }
}

struct NvrtcPermit<'a> {
    sem: &'a NvrtcSemaphore,
}

impl Drop for NvrtcPermit<'_> {
    fn drop(&mut self) {
        let mut active = self.sem.active.lock().unwrap();
        *active -= 1;
        self.sem.cv.notify_one();
    }
}

static NVRTC_SEM: OnceLock<NvrtcSemaphore> = OnceLock::new();

fn nvrtc_sem() -> &'static NvrtcSemaphore {
    NVRTC_SEM
        .get_or_init(|| NvrtcSemaphore { active: Mutex::new(0), cv: std::sync::Condvar::new() })
}

struct LoadedBatchModule {
    _module: JitModule,
    kernels: BatchKernels,
}

struct PendingBatchData {
    groups: Vec<Vec<(ChunkBytecode, SsaChunk, usize)>>,
}

/// One shared NVRTC batch module containing up to `MAX_GROUPS_PER_BATCH_MODULE` fused chunk
/// groups from one or more chips sharing the same `(uni_min_blocks, biv_min_blocks)` register
/// tier. Compiled at most once (with disk CUBIN caching) and loaded into the active CUDA context
/// on first use, freeing all host bytecode/SSA/CUBIN bytes immediately.
struct LazyBatchModule {
    label: String,
    uni_min_blocks: u32,
    biv_min_blocks: u32,
    pending: Mutex<Option<PendingBatchData>>,
    /// Holds the compiled/cached CUBIN bytes transiently until `loaded` takes them for
    /// `cuModuleLoadData` and frees them.
    prepared_bin: OnceLock<Mutex<Option<Vec<u8>>>>,
    loaded: OnceLock<Option<LoadedBatchModule>>,
}

impl LazyBatchModule {
    /// Compile (or load from disk cache) the CUBIN/PTX bytes for this batch module.
    /// Safe to invoke from background worker threads without an active CUDA context.
    /// Returns `true` if NVRTC actually ran (cache miss).
    fn prepare_bin(&self, api: &CudaJitApi, cc_major: i32, cc_minor: i32) -> bool {
        let mut ran_nvrtc = false;
        let _ = self.prepared_bin.get_or_init(|| {
            let Some(pending) = self.pending.lock().unwrap().take() else {
                return Mutex::new(None);
            };
            let group_slices: Vec<&[(ChunkBytecode, SsaChunk, usize)]> =
                pending.groups.iter().map(|g| g.as_slice()).collect();
            let source = generate_module_cuda_source(
                &group_slices,
                self.uni_min_blocks,
                self.biv_min_blocks,
            );
            drop(pending);

            let cache_dir = cache_directory();
            let (h1, h2) = fnv1a_128(CACHE_VERSION, cc_major, cc_minor, &source);
            if std::env::var("SP1_GPU_ZEROCHECK_JIT_STATS").is_ok_and(|v| v == "1") {
                tracing::info!(
                    "zerocheck JIT batch={} hash={:016x}{:016x} uni_mb={} biv_mb={} src_bytes={}",
                    self.label,
                    h1,
                    h2,
                    self.uni_min_blocks,
                    self.biv_min_blocks,
                    source.len()
                );
            }
            let cache_path = cache_dir.as_ref().map(|dir| {
                dir.join(format!("{CACHE_VERSION}_sm{cc_major}{cc_minor}_{h1:016x}{h2:016x}.bin"))
            });

            let bin = if let Some(cached) = cache_path.as_ref().and_then(|p| std::fs::read(p).ok())
            {
                drop(source);
                Some(cached)
            } else {
                ran_nvrtc = true;
                let _permit = nvrtc_sem().acquire();
                let b =
                    if let Some(cached) = cache_path.as_ref().and_then(|p| std::fs::read(p).ok()) {
                        Some(cached)
                    } else {
                        let t0 = std::time::Instant::now();
                        let compiled = compile_nvrtc(api, &self.label, &source, cc_major, cc_minor);
                        if let (Some(bytes), Some(path)) = (&compiled, &cache_path) {
                            if let Some(dir) = &cache_dir {
                                let _ = std::fs::create_dir_all(dir);
                            }
                            write_cache_atomic(path, bytes);
                            if std::env::var("SP1_GPU_ZEROCHECK_TIMING").is_ok() {
                                tracing::info!(
                                    "zerocheck JIT: compiled batch {} (uni={}, biv={}) in {:?}",
                                    self.label,
                                    self.uni_min_blocks,
                                    self.biv_min_blocks,
                                    t0.elapsed()
                                );
                            }
                        }
                        compiled
                    };
                drop(source);
                b
            };
            Mutex::new(bin)
        });
        ran_nvrtc
    }

    /// Load the `CUmodule` on the calling CUDA thread (at most once) and return its kernels.
    fn get_or_load(&self, api: &CudaJitApi, cc_major: i32, cc_minor: i32) -> Option<BatchKernels> {
        let loaded = self.loaded.get_or_init(|| {
            self.prepare_bin(api, cc_major, cc_minor);
            let bin = self.prepared_bin.get()?.lock().unwrap().take()?;
            let mut module: CuModule = std::ptr::null_mut();
            let rc = unsafe { (api.cu_module_load_data)(&mut module, bin.as_ptr().cast()) };
            drop(bin);
            if rc != 0 || module.is_null() {
                tracing::warn!(
                    "zerocheck JIT: cuModuleLoadData failed for batch {} (err={rc}); using interpreter",
                    self.label
                );
                return None;
            }
            let jit_mod = JitModule { module };
            let uni_ext_batch = get_module_fn(api, module, "zc_uni_ext_batch");
            let biv_kb_batch = get_module_fn(api, module, "zc_biv_kb_batch");
            match (uni_ext_batch, biv_kb_batch) {
                (Some(ue), Some(bk)) => Some(LoadedBatchModule {
                    _module: jit_mod,
                    kernels: BatchKernels { uni_ext_batch: ue, biv_kb_batch: bk },
                }),
                _ => {
                    tracing::warn!(
                        "zerocheck JIT: failed to resolve batch {}; using interpreter",
                        self.label
                    );
                    None
                }
            }
        });
        loaded.as_ref().map(|l| l.kernels)
    }

    #[inline]
    fn get_loaded_fast(&self) -> Option<Option<BatchKernels>> {
        self.loaded.get().map(|opt| opt.as_ref().map(|l| l.kernels))
    }
}

/// Identifies one fused chunk group of a chip inside its assigned multi-chip batch module.
#[derive(Clone, Copy)]
pub(crate) struct ChipGroupLoc {
    pub batch_id: usize,
    pub local_group_id: u32,
}

enum ChipJitSlot {
    Empty,
    Pending(String, Vec<ChunkBytecode>),
    Assigned(Arc<[ChipGroupLoc]>),
}

struct MachineJitState {
    chips: Vec<ChipJitSlot>,
    batches: Vec<Arc<LazyBatchModule>>,
}

/// Machine-wide lazy multi-chip batch JIT manager.
///
/// Uses a **Greedy Disjoint Batch Cover**:
/// - Unused chips (e.g. uninvoked precompiles) are never compiled.
/// - Every active chip is assigned to batch modules **at most once**, packing all newly seen
///   active chips' fused groups together by `(uni_min_blocks, biv_min_blocks)` register tier into
///   shared `zc_uni_ext_batch` / `zc_biv_kb_batch` modules.
/// - Hot-path lookups acquire only a shared `RwLock::read` with zero NVRTC/CUDA-load locking.
pub(crate) struct MachineJit {
    state: RwLock<MachineJitState>,
}

/// Resolved batch-module assignment for a shard's active chips.
pub(crate) struct ShardBatchResolution {
    /// For each active chip that is 100% covered by successfully loaded batch modules:
    /// `(shard_chip_idx, chip_group_locs)`.
    pub handled_chips: Vec<(u32, Arc<[ChipGroupLoc]>)>,
    /// Loaded `BatchKernels` indexed by `batch_id` (only entries referenced by `handled_chips`
    /// are guaranteed `Some`).
    pub batch_kernels: Vec<Option<BatchKernels>>,
}

impl MachineJit {
    /// Resolve batch modules for a shard's active chips.
    ///
    /// - `chips`: slice of `(shard_chip_idx, machine_chip_idx, allow_compile)`.
    ///   Chips with `allow_compile == true` trigger greedy disjoint batch assignment & compilation
    ///   if they have not yet been assigned; chips with `allow_compile == false` are included only
    ///   if already assigned and loaded.
    pub(crate) fn resolve_shard_batches(
        &self,
        chips: &[(u32, u32, bool)],
    ) -> Option<ShardBatchResolution> {
        let api = jit_api()?;

        // ---- Fast path: shared read lock (99.9% of all rounds/shards) ----
        {
            let state = self.state.read().unwrap();
            let mut needs_slow = false;
            let mut max_batch_id = 0usize;
            for &(_, m_idx, allow_compile) in chips {
                match &state.chips[m_idx as usize] {
                    ChipJitSlot::Pending(_, _) if allow_compile => {
                        needs_slow = true;
                        break;
                    }
                    ChipJitSlot::Assigned(locs) => {
                        for loc in locs.iter() {
                            if state.batches[loc.batch_id].get_loaded_fast().is_none() {
                                needs_slow = true;
                                break;
                            }
                            max_batch_id = max_batch_id.max(loc.batch_id + 1);
                        }
                        if needs_slow {
                            break;
                        }
                    }
                    _ => {}
                }
            }
            if !needs_slow {
                let mut batch_kernels: Vec<Option<BatchKernels>> = vec![None; max_batch_id];
                let mut handled_chips: Vec<(u32, Arc<[ChipGroupLoc]>)> =
                    Vec::with_capacity(chips.len());
                for &(shard_idx, m_idx, _) in chips {
                    if let ChipJitSlot::Assigned(locs) = &state.chips[m_idx as usize] {
                        let mut all_ok = !locs.is_empty();
                        for loc in locs.iter() {
                            match state.batches[loc.batch_id].get_loaded_fast() {
                                Some(Some(k)) => batch_kernels[loc.batch_id] = Some(k),
                                _ => {
                                    all_ok = false;
                                    break;
                                }
                            }
                        }
                        if all_ok {
                            handled_chips.push((shard_idx, Arc::clone(locs)));
                        }
                    }
                }
                return Some(ShardBatchResolution { handled_chips, batch_kernels });
            }
        }

        // ---- Slow path: assign any pending chips, then compile/load outside the lock ----
        let (cc_major, cc_minor) = current_device_cc(api)?;

        let (chip_locs, batches_to_load): (
            Vec<(u32, Arc<[ChipGroupLoc]>)>,
            Vec<(usize, Arc<LazyBatchModule>)>,
        ) = {
            let mut state = self.state.write().unwrap();

            // Collect newly active pending chips in deterministic `machine_chip_idx` order so
            // batch groupings and on-disk CUBIN cache keys stay stable across runs.
            let mut pending_m_indices: Vec<usize> = chips
                .iter()
                .filter_map(|&(_, m_idx, allow_compile)| {
                    if allow_compile
                        && matches!(state.chips[m_idx as usize], ChipJitSlot::Pending(_, _))
                    {
                        Some(m_idx as usize)
                    } else {
                        None
                    }
                })
                .collect();
            pending_m_indices.sort_unstable();
            pending_m_indices.dedup();

            if !pending_m_indices.is_empty() {
                struct PendingGroupSpec {
                    m_idx: usize,
                    chip_name: String,
                    chunks: Vec<(ChunkBytecode, SsaChunk, usize)>,
                    live_nodes: usize,
                    uni_min_blocks: u32,
                    biv_min_blocks: u32,
                }

                // 3 spill-free occupancy tiers keyed by `(uni_min_blocks, biv_min_blocks)`
                // on SM89/SM120 (4 warp schedulers/SM, 16,384 regs/sub-partition):
                // - uni (96 threads = 3 warps):
                //     min_blocks=4 -> 12 warps (3/subp -> 168 regs, 25.0% occ, 0 spills on light)
                //     min_blocks=2 ->  6 warps (<=2/subp -> 255 regs, 12.5% occ, 0 spills on med/wide)
                //   Note: min_blocks=3 puts 3 warps on sub-partition 0 -> identical 168-reg cap to 4!
                // - biv (128 threads = 4 warps, perfectly balanced across all 4 sub-partitions):
                //     min_blocks=4 -> 16 warps (128 regs, 33.3% occ, 0 spills on light/medium)
                //     min_blocks=3 -> 12 warps (168 regs, 25.0% occ, 0 spills on wide)
                const TIER_KEYS: [(u32, u32); 3] = [(4, 4), (2, 4), (2, 3)];
                let mut buckets: [Vec<PendingGroupSpec>; 3] = std::array::from_fn(|_| Vec::new());

                for &m_idx in &pending_m_indices {
                    let slot = std::mem::replace(&mut state.chips[m_idx], ChipJitSlot::Empty);
                    let ChipJitSlot::Pending(chip_name, seq_chunks) = slot else {
                        continue;
                    };
                    if seq_chunks.is_empty() {
                        continue;
                    }
                    let chunk_ssas: Vec<(ChunkBytecode, SsaChunk, usize)> = seq_chunks
                        .into_iter()
                        .map(|bc| {
                            let ssa = build_ssa_chunk(&bc);
                            let live_nodes = ssa.live.iter().filter(|&&l| l).count();
                            (bc, ssa, live_nodes)
                        })
                        .collect();

                    // Greedily pack chunks of this chip into fused kernel groups.
                    let mut group_ranges: Vec<(std::ops::Range<usize>, usize)> = Vec::new();
                    let mut g_start = 0usize;
                    let mut g_nodes = 0usize;
                    for (idx, (_, _, nodes)) in chunk_ssas.iter().enumerate() {
                        let count = idx - g_start;
                        if count > 0
                            && (count >= MAX_CHUNKS_PER_GROUP
                                || g_nodes + nodes > MAX_GROUP_LIVE_NODES)
                        {
                            group_ranges.push((g_start..idx, g_nodes));
                            g_start = idx;
                            g_nodes = 0;
                        }
                        g_nodes += nodes;
                    }
                    if g_start < chunk_ssas.len() {
                        group_ranges.push((g_start..chunk_ssas.len(), g_nodes));
                    }

                    // Split `chunk_ssas` into owned per-group vecs without cloning.
                    let mut chunk_iter = chunk_ssas.into_iter();
                    for (range, live_nodes) in group_ranges {
                        let group_chunks: Vec<(ChunkBytecode, SsaChunk, usize)> =
                            chunk_iter.by_ref().take(range.len()).collect();
                        let mut max_uni_regs = 0i32;
                        let mut max_biv_regs = 0i32;
                        let mut seen_pubs: Vec<u32> = Vec::new();
                        for (_, ssa, _) in &group_chunks {
                            let (_, pu) = plan_ssa_chunk(ssa, true);
                            let (_, pb) = plan_ssa_chunk(ssa, false);
                            max_uni_regs = max_uni_regs.max(pu);
                            max_biv_regs = max_biv_regs.max(pb);
                            for (id, &node) in ssa.nodes.iter().enumerate() {
                                if ssa.live[id] {
                                    if let SsaNode::Public(pv) = node {
                                        if !seen_pubs.contains(&pv) {
                                            seen_pubs.push(pv);
                                        }
                                    }
                                }
                            }
                        }
                        let pub_regs = seen_pubs.len() as i32;
                        let eff_uni = max_uni_regs + pub_regs;
                        let eff_biv = max_biv_regs + pub_regs;
                        let b_idx = if eff_uni <= 24 && eff_biv <= 36 {
                            0
                        } else if eff_biv <= 36 {
                            1
                        } else {
                            2
                        };
                        let (uni_min_blocks, biv_min_blocks) = TIER_KEYS[b_idx];
                        buckets[b_idx].push(PendingGroupSpec {
                            m_idx,
                            chip_name: chip_name.clone(),
                            chunks: group_chunks,
                            live_nodes,
                            uni_min_blocks,
                            biv_min_blocks,
                        });
                    }
                }

                // Pack each register-tier bucket into shared `LazyBatchModule`s.
                let mut per_chip_locs: HashMap<usize, Vec<ChipGroupLoc>> =
                    HashMap::with_capacity(pending_m_indices.len());
                for bucket in buckets {
                    if bucket.is_empty() {
                        continue;
                    }
                    let mut cur: Vec<PendingGroupSpec> = Vec::new();
                    let mut m_nodes = 0usize;
                    let flush = |cur: &mut Vec<PendingGroupSpec>,
                                 state: &mut MachineJitState,
                                 per_chip_locs: &mut HashMap<usize, Vec<ChipGroupLoc>>| {
                        if cur.is_empty() {
                            return;
                        }
                        let batch_id = state.batches.len();
                        let uni_min_blocks = cur[0].uni_min_blocks;
                        let biv_min_blocks = cur[0].biv_min_blocks;
                        let first_name = cur[0].chip_name.clone();
                        let n_groups = cur.len();
                        let label = format!("b{batch_id}_{first_name}_g{n_groups}");
                        let mut groups_data = Vec::with_capacity(n_groups);
                        for (local_g, spec) in cur.drain(..).enumerate() {
                            per_chip_locs.entry(spec.m_idx).or_default().push(ChipGroupLoc {
                                batch_id,
                                local_group_id: local_g as u32,
                            });
                            groups_data.push(spec.chunks);
                        }
                        state.batches.push(Arc::new(LazyBatchModule {
                            label,
                            uni_min_blocks,
                            biv_min_blocks,
                            pending: Mutex::new(Some(PendingBatchData { groups: groups_data })),
                            prepared_bin: OnceLock::new(),
                            loaded: OnceLock::new(),
                        }));
                    };

                    for spec in bucket {
                        if !cur.is_empty()
                            && (cur.len() >= MAX_GROUPS_PER_BATCH_MODULE
                                || m_nodes + spec.live_nodes > MAX_BATCH_MODULE_LIVE_NODES)
                        {
                            flush(&mut cur, &mut state, &mut per_chip_locs);
                            m_nodes = 0;
                        }
                        m_nodes += spec.live_nodes;
                        cur.push(spec);
                    }
                    flush(&mut cur, &mut state, &mut per_chip_locs);
                }

                for (m_idx, locs) in per_chip_locs {
                    state.chips[m_idx] = ChipJitSlot::Assigned(locs.into());
                }
            }

            // Collect assigned chip locations and unique batch handles referenced by this shard.
            let mut chip_locs: Vec<(u32, Arc<[ChipGroupLoc]>)> = Vec::with_capacity(chips.len());
            let mut seen_batches: Vec<bool> = vec![false; state.batches.len()];
            let mut batches_to_load: Vec<(usize, Arc<LazyBatchModule>)> = Vec::new();
            for &(shard_idx, m_idx, _) in chips {
                if let ChipJitSlot::Assigned(locs) = &state.chips[m_idx as usize] {
                    chip_locs.push((shard_idx, Arc::clone(locs)));
                    for loc in locs.iter() {
                        if !seen_batches[loc.batch_id] {
                            seen_batches[loc.batch_id] = true;
                            batches_to_load
                                .push((loc.batch_id, Arc::clone(&state.batches[loc.batch_id])));
                        }
                    }
                }
            }
            (chip_locs, batches_to_load)
        };

        // Parallel NVRTC compile / disk cache read for any uncompiled batches (no CUDA context needed).
        let uncompiled: Vec<&Arc<LazyBatchModule>> = batches_to_load
            .iter()
            .filter_map(|(_, b)| (b.prepared_bin.get().is_none()).then_some(b))
            .collect();
        let compiled_any = std::sync::atomic::AtomicBool::new(false);
        if uncompiled.len() > 1 {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let workers = uncompiled.len().min(MAX_CONCURRENT_NVRTC);
            let uncompiled_ref = &uncompiled;
            let next_ref = &next;
            let compiled_any_ref = &compiled_any;
            std::thread::scope(|s| {
                for _ in 0..workers {
                    s.spawn(move || loop {
                        let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= uncompiled_ref.len() {
                            break;
                        }
                        if uncompiled_ref[idx].prepare_bin(api, cc_major, cc_minor) {
                            compiled_any_ref.store(true, std::sync::atomic::Ordering::Relaxed);
                        }
                    });
                }
            });
        } else if let Some(b) = uncompiled.first() {
            if b.prepare_bin(api, cc_major, cc_minor) {
                compiled_any.store(true, std::sync::atomic::Ordering::Relaxed);
            }
        }
        #[cfg(target_os = "linux")]
        if compiled_any.load(std::sync::atomic::Ordering::Relaxed) {
            extern "C" {
                fn malloc_trim(pad: usize) -> c_int;
            }
            unsafe {
                let _ = malloc_trim(0);
            }
        }

        // Load CUmodules on the calling CUDA thread.
        let max_batch_id = batches_to_load.iter().map(|&(id, _)| id + 1).max().unwrap_or(0);
        let mut batch_kernels: Vec<Option<BatchKernels>> = vec![None; max_batch_id];
        for (batch_id, batch) in &batches_to_load {
            batch_kernels[*batch_id] = batch.get_or_load(api, cc_major, cc_minor);
        }

        // Only mark a chip as JIT-handled if EVERY batch containing one of its groups loaded cleanly.
        let handled_chips: Vec<(u32, Arc<[ChipGroupLoc]>)> = chip_locs
            .into_iter()
            .filter(|(_, locs)| {
                !locs.is_empty() && locs.iter().all(|loc| batch_kernels[loc.batch_id].is_some())
            })
            .collect();

        Some(ShardBatchResolution { handled_chips, batch_kernels })
    }
}

/// Prepare a machine-wide lazy multi-chip batch JIT manager, consuming every chip's Sequential
/// [`ChunkBytecode`]s without extra cloning.
///
/// Returns `None` if `SP1_GPU_ZEROCHECK_NO_JIT` is set or `libcuda`/`libnvrtc` are unavailable.
pub(crate) fn prepare_machine_jit(compiled: Vec<CompiledChip>) -> Option<Arc<MachineJit>> {
    let jit_enabled = std::env::var("SP1_GPU_ZEROCHECK_NO_JIT").is_err() && jit_api().is_some();
    if !jit_enabled {
        return None;
    }

    let chips: Vec<ChipJitSlot> = compiled
        .into_iter()
        .map(|chip| {
            let seq_chunks: Vec<ChunkBytecode> = chip
                .chunks
                .into_iter()
                .filter_map(|ch| match ch {
                    CompiledChunk::Sequential(bc) => Some(bc),
                    CompiledChunk::ColumnTile(_) => None,
                })
                .collect();
            if seq_chunks.is_empty() {
                ChipJitSlot::Empty
            } else {
                ChipJitSlot::Pending(chip.name, seq_chunks)
            }
        })
        .collect();

    Some(Arc::new(MachineJit {
        state: RwLock::new(MachineJitState { chips, batches: Vec::new() }),
    }))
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
            #[cfg(target_os = "linux")]
            {
                extern "C" {
                    fn malloc_trim(pad: usize) -> c_int;
                }
                let _ = malloc_trim(0);
            }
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
        #[cfg(target_os = "linux")]
        {
            extern "C" {
                fn malloc_trim(pad: usize) -> c_int;
            }
            let _ = malloc_trim(0);
        }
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
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

static constexpr uint32_t KB_MOD = 0x7f000001u;
static constexpr uint32_t KB_M = 0x7effffffu;
static constexpr uint32_t KB_MUL2_32 = 0x01fffffeu;

struct __align__(16) Ext4 {
    uint32_t v[4];
};

struct ChipLayout {
    uint64_t main_ptr;
    uint64_t preprocessed_ptr;
    uint32_t height;
    uint32_t _pad;
};

struct __align__(16) UniBatchItem {
    uint32_t tile_end;
    uint32_t tile_start;
    uint32_t chip_idx;
    uint32_t chip_alpha_offset;
    uint32_t row_count;
    uint32_t group_id;
    uint32_t rows_per_tile;
    uint32_t _pad1;
};

struct __align__(16) BivBatchItem {
    uint32_t tile_end;
    uint32_t tile_start;
    uint32_t chip_idx;
    uint32_t chip_alpha_offset;
    uint32_t chip_height;
    uint32_t quad_count;
    uint32_t group_id;
    uint32_t quads_per_tile;
};

__device__ __forceinline__ uint32_t kb_add(uint32_t a, uint32_t b) {
    uint32_t s = a + b;
    return min(s, s - KB_MOD);
}

__device__ __forceinline__ uint32_t kb_sub(uint32_t a, uint32_t b) {
    uint32_t d = a - b;
    return min(d, d + KB_MOD);
}

__device__ __forceinline__ uint32_t kb_neg(uint32_t a) {
    return a == 0u ? 0u : (KB_MOD - a);
}

__device__ __forceinline__ uint32_t kb_mul(uint32_t a, uint32_t b) {
    uint32_t tl, th;
    asm(
        "mul.lo.u32 %0, %2, %3;\n\t"
        "mul.hi.u32 %1, %2, %3;\n\t"
        : "=r"(tl), "=r"(th)
        : "r"(a), "r"(b));
    uint32_t red = tl * KB_M;
    asm(
        "mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(tl), "+r"(th)
        : "r"(red), "r"(KB_MOD));
    return min(th, th - KB_MOD);
}

// 3-IMAD Shoup modular multiplication by a compile-time constant `c_canon = (c_mont * R^-1) mod P`
// with precomputed `wp = floor((c_canon << 32) / P)`: computes `(a * c_canon) mod P`, which maps
// Montgomery `a = (x * R) mod P` directly to `((x * c) * R) mod P` in 3 IMADs (vs 5 for kb_mul).
__device__ __forceinline__ uint32_t kb_shoup_mul(uint32_t a, uint32_t c_canon, uint32_t wp) {
    uint32_t q = __umulhi(a, wp);
    uint32_t t = a * c_canon - q * KB_MOD;
    return min(t, t - KB_MOD);
}

__device__ __forceinline__ uint64_t kb_fold64(uint64_t x) {
    return (uint64_t)(uint32_t)x + (uint64_t)(uint32_t)(x >> 32) * (uint64_t)KB_MUL2_32;
}

__device__ __forceinline__ uint32_t kb_monty_reduce_small(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    uint32_t red = lo * KB_M;
    asm(
        "mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(lo), "+r"(hi)
        : "r"(red), "r"(KB_MOD));
    return min(hi, hi - KB_MOD);
}

__device__ __forceinline__ Ext4 ext_zero() {
    Ext4 r;
    r.v[0] = 0u; r.v[1] = 0u; r.v[2] = 0u; r.v[3] = 0u;
    return r;
}

__device__ __forceinline__ Ext4 load_ext(const Ext4* __restrict__ ptr, int64_t idx) {
    uint32_t x, y, z, w;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(x), "=r"(y), "=r"(z), "=r"(w)
        : "l"(ptr + idx));
    Ext4 r;
    r.v[0] = x; r.v[1] = y; r.v[2] = z; r.v[3] = w;
    return r;
}

__device__ __forceinline__ uint32_t load_u32_nc(const uint32_t* __restrict__ ptr) {
    uint32_t x;
    asm("ld.global.nc.u32 %0, [%1];" : "=r"(x) : "l"(ptr));
    return x;
}

struct Acc64 {
    uint64_t s[4];
};

__device__ __forceinline__ Acc64 acc64_zero() {
    Acc64 r;
    r.s[0] = 0ULL; r.s[1] = 0ULL; r.s[2] = 0ULL; r.s[3] = 0ULL;
    return r;
}

__device__ __forceinline__ Acc64 acc64_fold(Acc64 a) {
    a.s[0] = kb_fold64(a.s[0]);
    a.s[1] = kb_fold64(a.s[1]);
    a.s[2] = kb_fold64(a.s[2]);
    a.s[3] = kb_fold64(a.s[3]);
    return a;
}

__device__ __forceinline__ Ext4 acc64_finalize(Acc64 a) {
    Ext4 r;
    r.v[0] = kb_monty_reduce_small(a.s[0]);
    r.v[1] = kb_monty_reduce_small(a.s[1]);
    r.v[2] = kb_monty_reduce_small(a.s[2]);
    r.v[3] = kb_monty_reduce_small(a.s[3]);
    return r;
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

__device__ __forceinline__ Ext4 ext_shoup_mul(Ext4 a, uint32_t c_canon, uint32_t wp) {
    Ext4 r;
    r.v[0] = kb_shoup_mul(a.v[0], c_canon, wp);
    r.v[1] = kb_shoup_mul(a.v[1], c_canon, wp);
    r.v[2] = kb_shoup_mul(a.v[2], c_canon, wp);
    r.v[3] = kb_shoup_mul(a.v[3], c_canon, wp);
    return r;
}

// Force ALU IADD instead of ptxas strength-reducing `a + a` into FMA-Heavy `IMAD.SHL.U32`.
__device__ __forceinline__ uint32_t kb_double(uint32_t a) {
    uint32_t s;
    asm("add.u32 %0, %1, %1;" : "=r"(s) : "r"(a));
    return min(s, s - KB_MOD);
}

__device__ __forceinline__ Ext4 ext_double(Ext4 a) {
    Ext4 r;
    r.v[0] = kb_double(a.v[0]);
    r.v[1] = kb_double(a.v[1]);
    r.v[2] = kb_double(a.v[2]);
    r.v[3] = kb_double(a.v[3]);
    return r;
}

__device__ __forceinline__ uint32_t kb_mul3(uint32_t a) {
    uint32_t a2 = kb_double(a);
    uint32_t a3 = a2 + a;
    return min(a3, a3 - KB_MOD);
}

__device__ __forceinline__ Ext4 ext_mul3(Ext4 a) {
    Ext4 r;
    r.v[0] = kb_mul3(a.v[0]);
    r.v[1] = kb_mul3(a.v[1]);
    r.v[2] = kb_mul3(a.v[2]);
    r.v[3] = kb_mul3(a.v[3]);
    return r;
}

__device__ __forceinline__ uint32_t kb_monty_reduce_4p2(uint64_t x) {
    uint32_t lo = (uint32_t)x;
    uint32_t hi = (uint32_t)(x >> 32);
    hi = min(hi, hi - KB_MOD);
    uint32_t red = lo * KB_M;
    asm(
        "mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %1;\n\t"
        : "+r"(lo), "+r"(hi)
        : "r"(red), "r"(KB_MOD));
    return min(hi, hi - KB_MOD);
}

__device__ __forceinline__ Ext4 ext_mul(Ext4 a, Ext4 b) {
    uint32_t x0 = a.v[0], x1 = a.v[1], x2 = a.v[2], x3 = a.v[3];
    uint32_t y0 = b.v[0], y1 = b.v[1], y2 = b.v[2], y3 = b.v[3];
    uint32_t w1 = kb_mul3(x1), w2 = kb_mul3(x2), w3 = kb_mul3(x3);
    Ext4 r;
    r.v[0] = kb_monty_reduce_4p2(
        (uint64_t)x0 * y0 + (uint64_t)w1 * y3 + (uint64_t)w2 * y2 + (uint64_t)w3 * y1);
    r.v[1] = kb_monty_reduce_4p2(
        (uint64_t)x0 * y1 + (uint64_t)x1 * y0 + (uint64_t)w2 * y3 + (uint64_t)w3 * y2);
    r.v[2] = kb_monty_reduce_4p2(
        (uint64_t)x0 * y2 + (uint64_t)x1 * y1 + (uint64_t)x2 * y0 + (uint64_t)w3 * y3);
    r.v[3] = kb_monty_reduce_4p2(
        (uint64_t)x0 * y3 + (uint64_t)x1 * y2 + (uint64_t)x2 * y1 + (uint64_t)x3 * y0);
    return r;
}

// Accumulate `alpha * b` into folded 64-bit limbs (< 1.45e17 each): 4 products + folded limb
// <= 18.30e18 < 2^64, then one kb_fold64 (1 IMAD.WIDE) replaces kb_monty_reduce_4p2 + kb_add.
__device__ __forceinline__ Acc64 ext_mul_add64_ptr(
    Acc64 acc,
    const Ext4* __restrict__ chip_alpha,
    int64_t alpha_idx,
    Ext4 b
) {
    Ext4 a = load_ext(chip_alpha, alpha_idx);
    uint32_t x0 = a.v[0], x1 = a.v[1], x2 = a.v[2], x3 = a.v[3];
    uint32_t y0 = b.v[0], y1 = b.v[1], y2 = b.v[2], y3 = b.v[3];
    uint32_t w1 = kb_mul3(x1), w2 = kb_mul3(x2), w3 = kb_mul3(x3);
    acc.s[0] = kb_fold64(
        acc.s[0] + (uint64_t)x0 * y0 + (uint64_t)w1 * y3 + (uint64_t)w2 * y2 + (uint64_t)w3 * y1);
    acc.s[1] = kb_fold64(
        acc.s[1] + (uint64_t)x0 * y1 + (uint64_t)x1 * y0 + (uint64_t)w2 * y3 + (uint64_t)w3 * y2);
    acc.s[2] = kb_fold64(
        acc.s[2] + (uint64_t)x0 * y2 + (uint64_t)x1 * y1 + (uint64_t)x2 * y0 + (uint64_t)w3 * y3);
    acc.s[3] = kb_fold64(
        acc.s[3] + (uint64_t)x0 * y3 + (uint64_t)x1 * y2 + (uint64_t)x2 * y1 + (uint64_t)x3 * y0);
    return acc;
}

// Warp-uniform linear interpolation of a 32-byte-aligned Ext4 pair `(z, o) = (p[0], p[1])` at
// e_idx in {0, 1, 2} (e in {0, 2, -1}):
//   e_idx=0 (e= 0): returns z via a single 128-bit load and zero interpolation ALU
//   e_idx=1 (e= 2): returns 2*o - z (single 256-bit load on SM100+/SM120)
//   e_idx=2 (e=-1): returns 2*z - o (single 256-bit load on SM100+/SM120)
__device__ __forceinline__ Ext4 interp_pair_ext_fast(
    const Ext4* __restrict__ p,
    uint32_t e_idx
) {
    if (e_idx == 0u) {
        return load_ext(p, 0LL);
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint64_t q0, q1, q2, q3;
    asm volatile(
        "ld.global.nc.v4.b64 {%0, %1, %2, %3}, [%4];"
        : "=l"(q0), "=l"(q1), "=l"(q2), "=l"(q3)
        : "l"(p));
    Ext4 z, o;
    z.v[0] = (uint32_t)q0;
    z.v[1] = (uint32_t)(q0 >> 32);
    z.v[2] = (uint32_t)q1;
    z.v[3] = (uint32_t)(q1 >> 32);
    o.v[0] = (uint32_t)q2;
    o.v[1] = (uint32_t)(q2 >> 32);
    o.v[2] = (uint32_t)q3;
    o.v[3] = (uint32_t)(q3 >> 32);
#else
    Ext4 z = load_ext(p, 0LL);
    Ext4 o = load_ext(p, 1LL);
#endif
    const bool is_e1 = (e_idx == 1u);
    Ext4 r;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t a = is_e1 ? o.v[i] : z.v[i];
        uint32_t b = is_e1 ? z.v[i] : o.v[i];
        r.v[i] = kb_sub(kb_double(a), b);
    }
    return r;
}

struct __align__(16) U32x4 {
    uint32_t x, y, z, w;
};

__device__ __forceinline__ U32x4 load_u32x4_nc(const uint32_t* __restrict__ ptr) {
    U32x4 r;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(ptr));
    return r;
}

// Branchless bilinear interpolation of a 16-byte-aligned KoalaBear quadruple on the 12
// non-boolean nodes of {0, 1, 2, -1}^2 using a single 128-bit load. Straight-line (0 CFG
// branches) for fast NVRTC compilation and optimal PTXAS scheduling.
__device__ __forceinline__ uint32_t interp_quad_kb_fast(
    const uint32_t* __restrict__ p,
    uint32_t biv_mode
) {
    U32x4 q = load_u32x4_nc(p);
    const uint32_t ya = biv_mode & 1u;
    const uint32_t yb = (biv_mode >> 1) & 1u;
    const uint32_t xa = (biv_mode >> 2) & 1u;
    const uint32_t xb = (biv_mode >> 3) & 1u;
    uint32_t t0 = kb_sub(kb_double(ya ? q.y : q.x), yb ? q.y : q.x);
    uint32_t t1 = kb_sub(kb_double(ya ? q.w : q.z), yb ? q.w : q.z);
    return kb_sub(kb_double(xa ? t1 : t0), xb ? t1 : t0);
}

__device__ __forceinline__ Ext4 warp_reduce_ext(Ext4 val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        Ext4 o;
        o.v[0] = __shfl_down_sync(0xffffffffu, val.v[0], offset);
        o.v[1] = __shfl_down_sync(0xffffffffu, val.v[1], offset);
        o.v[2] = __shfl_down_sync(0xffffffffu, val.v[2], offset);
        o.v[3] = __shfl_down_sync(0xffffffffu, val.v[3], offset);
        val = ext_add(val, o);
    }
    return val;
}
"#;

#[derive(Clone, Copy)]
enum ValRef {
    Const(u32),
    Public(u32),
    Compute(SsaId),
    Leaf(SsaId, u32),
}

enum EmitStep {
    LoadLeaf { id: SsaId, ver: u32, emit_asserts: bool },
    Compute { id: SsaId, op_a: ValRef, op_b: Option<ValRef> },
}

/// Schedule compute SSA nodes to minimize live register pressure and plan Leaf loads with
/// Belady's OPT cache replacement so live leaf registers never blow the SM register budget
/// (reloading evicted leaves from L1 instead of spilling to local memory).
/// Returns `(steps, peak_live_regs)`.
fn plan_ssa_chunk(ssa: &SsaChunk, ext_mode: bool) -> (Vec<EmitStep>, i32) {
    let n = ssa.nodes.len();
    let is_compute = |id: SsaId| -> bool {
        ssa.live[id]
            && matches!(
                ssa.nodes[id],
                SsaNode::Add(_, _) | SsaNode::Sub(_, _) | SsaNode::Mul(_, _) | SsaNode::Neg(_)
            )
    };
    let is_leaf = |id: SsaId| -> bool { ssa.live[id] && matches!(ssa.nodes[id], SsaNode::Leaf(_)) };
    let weight = |id: SsaId| -> i32 {
        if !ext_mode || ssa.is_base_in_ext[id] {
            1
        } else {
            4
        }
    };
    let leaf_weight: i32 = if ext_mode { 4 } else { 1 };
    let raw_deps = |id: SsaId| -> (SsaId, Option<SsaId>) {
        match ssa.nodes[id] {
            SsaNode::Add(a, b) | SsaNode::Sub(a, b) | SsaNode::Mul(a, b) => (a, Some(b)),
            SsaNode::Neg(a) => (a, None),
            SsaNode::Const(_) | SsaNode::Leaf(_) | SsaNode::Public(_) => unreachable!(),
        }
    };
    let unique_compute_deps = |id: SsaId| -> [Option<SsaId>; 2] {
        let (a, b_opt) = raw_deps(id);
        let da = is_compute(a).then_some(a);
        let db = b_opt.filter(|&b| b != a && is_compute(b));
        [da, db]
    };
    let unique_leaf_deps = |id: SsaId| -> [Option<SsaId>; 2] {
        let (a, b_opt) = raw_deps(id);
        let da = is_leaf(a).then_some(a);
        let db = b_opt.filter(|&b| b != a && is_leaf(b));
        [da, db]
    };

    // Phase 1: Sethi-Ullman root-clustered DFS scheduling.
    // Evaluates one assertion sink's unemitted sub-DAG completely (heavy child first) before
    // starting another sink, and clusters sinks that share already-live compute subexpressions
    // back-to-back so peak live compute registers stay minimal.
    let mut rem_compute_uses_init: Vec<usize> = vec![0; n];
    let mut need: Vec<i32> = vec![0; n];
    let mut compute_count = 0usize;

    for id in 0..n {
        if !is_compute(id) {
            continue;
        }
        compute_count += 1;
        let deps = unique_compute_deps(id);
        for dep in deps.into_iter().flatten() {
            rem_compute_uses_init[dep] += 1;
        }
        need[id] = match deps {
            [None, None] => weight(id),
            [Some(a), None] | [None, Some(a)] => need[a].max(weight(id)),
            [Some(a), Some(b)] => {
                let (hi, lo, extra) = if need[a] >= need[b] {
                    (need[a], need[b], weight(a))
                } else {
                    (need[b], need[a], weight(b))
                };
                hi.max(lo + extra).max(weight(id))
            }
        };
    }

    let mut remaining_sinks: Vec<SsaId> =
        (0..n).filter(|&id| is_compute(id) && rem_compute_uses_init[id] == 0).collect();

    let mut emitted: Vec<bool> = vec![false; n];
    let mut rem_uses: Vec<usize> = rem_compute_uses_init.clone();
    let hot_cap: usize = if ext_mode { 6 } else { 16 };
    let mut hot_leaves: Vec<SsaId> = Vec::with_capacity(hot_cap + 2);
    let mut compute_order: Vec<SsaId> = Vec::with_capacity(compute_count);

    // Scratch arrays reused across candidate sink evaluations to avoid allocations.
    let mut visit_stamp: Vec<u32> = vec![0; n];
    let mut cur_stamp: u32 = 0;
    let mut internal_uses: Vec<usize> = vec![0; n];
    let mut touched_live: Vec<usize> = vec![0; n];
    let mut sub_nodes: Vec<SsaId> = Vec::new();
    let mut touched_live_list: Vec<SsaId> = Vec::new();
    let mut sub_leaves: Vec<SsaId> = Vec::new();
    let mut dfs_stack: Vec<SsaId> = Vec::new();

    fn emit_dfs<F>(
        id: SsaId,
        emitted: &mut [bool],
        rem_uses: &mut [usize],
        need: &[i32],
        compute_order: &mut Vec<SsaId>,
        unique_compute_deps: &F,
    ) where
        F: Fn(SsaId) -> [Option<SsaId>; 2],
    {
        if emitted[id] {
            return;
        }
        let deps = unique_compute_deps(id);
        match deps {
            [Some(a), Some(b)] => {
                let (first, second) = if need[a] >= need[b] { (a, b) } else { (b, a) };
                emit_dfs(first, emitted, rem_uses, need, compute_order, unique_compute_deps);
                emit_dfs(second, emitted, rem_uses, need, compute_order, unique_compute_deps);
            }
            [Some(a), None] | [None, Some(a)] => {
                emit_dfs(a, emitted, rem_uses, need, compute_order, unique_compute_deps);
            }
            [None, None] => {}
        }
        emitted[id] = true;
        for dep in deps.into_iter().flatten() {
            rem_uses[dep] -= 1;
        }
        compute_order.push(id);
    }

    while !remaining_sinks.is_empty() {
        let mut best_pos = 0usize;
        let mut best_key = (i32::MAX, i32::MAX, i32::MAX, usize::MAX, usize::MAX);

        for (pos, &sink) in remaining_sinks.iter().enumerate() {
            cur_stamp = cur_stamp.wrapping_add(1);
            if cur_stamp == 0 {
                visit_stamp.fill(0);
                cur_stamp = 1;
            }
            sub_nodes.clear();
            touched_live_list.clear();
            sub_leaves.clear();
            dfs_stack.clear();

            if !emitted[sink] {
                visit_stamp[sink] = cur_stamp;
                dfs_stack.push(sink);
            }
            while let Some(u) = dfs_stack.pop() {
                sub_nodes.push(u);
                for dep in unique_compute_deps(u).into_iter().flatten() {
                    if emitted[dep] {
                        if touched_live[dep] == 0 {
                            touched_live_list.push(dep);
                        }
                        touched_live[dep] += 1;
                    } else {
                        internal_uses[dep] += 1;
                        if visit_stamp[dep] != cur_stamp {
                            visit_stamp[dep] = cur_stamp;
                            dfs_stack.push(dep);
                        }
                    }
                }
                for lid in unique_leaf_deps(u).into_iter().flatten() {
                    if visit_stamp[lid] != cur_stamp {
                        visit_stamp[lid] = cur_stamp;
                        sub_leaves.push(lid);
                    }
                }
            }

            let mut freed_regs: i32 = 0;
            for &dep in &touched_live_list {
                if touched_live[dep] == rem_uses[dep] {
                    freed_regs += weight(dep);
                }
                touched_live[dep] = 0;
            }
            let shared_live_hits = touched_live_list.len() as i32;

            let mut newly_live_shared_regs: i32 = 0;
            for &u in &sub_nodes {
                if internal_uses[u] < rem_uses[u] {
                    newly_live_shared_regs += weight(u);
                }
                internal_uses[u] = 0;
            }

            let leaf_misses = sub_leaves.iter().filter(|lid| !hot_leaves.contains(lid)).count();
            let key = (
                newly_live_shared_regs - freed_regs,
                -shared_live_hits,
                need[sink],
                leaf_misses,
                sink,
            );
            if key < best_key {
                best_key = key;
                best_pos = pos;
            }
        }

        let sink = remaining_sinks.swap_remove(best_pos);
        let prev_len = compute_order.len();
        emit_dfs(
            sink,
            &mut emitted,
            &mut rem_uses,
            &need,
            &mut compute_order,
            &unique_compute_deps,
        );
        for &u in &compute_order[prev_len..] {
            for lid in unique_leaf_deps(u).into_iter().flatten() {
                if let Some(p) = hot_leaves.iter().position(|&x| x == lid) {
                    hot_leaves.remove(p);
                }
                hot_leaves.push(lid);
                if hot_leaves.len() > hot_cap {
                    hot_leaves.remove(0);
                }
            }
        }
    }
    debug_assert_eq!(compute_order.len(), compute_count);

    // Phase 2: Record future use positions of every live Leaf for Belady's OPT replacement.
    let mut leaf_uses: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (pos, &u) in compute_order.iter().enumerate() {
        for lid in unique_leaf_deps(u).into_iter().flatten() {
            leaf_uses[lid].push(pos);
        }
    }
    let next_use_after = |lid: SsaId, pos: usize| -> usize {
        let uses = &leaf_uses[lid];
        let idx = uses.partition_point(|&p| p <= pos);
        uses.get(idx).copied().unwrap_or(usize::MAX)
    };

    // Phase 3: Emit Leaf loads + Compute steps under a tight live-register cap.
    let mut steps: Vec<EmitStep> = Vec::with_capacity(compute_count + n / 2);
    let mut rem_live_uses = rem_compute_uses_init;
    let mut live_compute_regs: i32 = 0;
    let mut peak_regs: i32 = 0;
    let mut cached_leaves: Vec<(SsaId, u32)> = Vec::new();
    let mut leaf_ver: Vec<u32> = vec![0; n];

    for (pos, &u) in compute_order.iter().enumerate() {
        let (raw_a, raw_b_opt) = raw_deps(u);
        let mut resolve = |op: SsaId, protected: Option<SsaId>| -> ValRef {
            match ssa.nodes[op] {
                SsaNode::Const(c) => ValRef::Const(c),
                SsaNode::Public(pv) => ValRef::Public(pv),
                SsaNode::Leaf(_) => {
                    if let Some(&(_, ver)) = cached_leaves.iter().find(|&&(lid, _)| lid == op) {
                        return ValRef::Leaf(op, ver);
                    }
                    let leaf_cap: usize = if ext_mode {
                        ((28 - live_compute_regs).max(8) / 4) as usize
                    } else {
                        (26 - live_compute_regs).max(4) as usize
                    };
                    while cached_leaves.len() >= leaf_cap {
                        let evict_idx = cached_leaves
                            .iter()
                            .enumerate()
                            .filter(|(_, &(lid, _))| lid != op && Some(lid) != protected)
                            .max_by_key(|(_, &(lid, _))| next_use_after(lid, pos))
                            .map(|(idx, _)| idx);
                        if let Some(idx) = evict_idx {
                            cached_leaves.remove(idx);
                        } else {
                            break;
                        }
                    }
                    leaf_ver[op] += 1;
                    let ver = leaf_ver[op];
                    steps.push(EmitStep::LoadLeaf { id: op, ver, emit_asserts: ver == 1 });
                    cached_leaves.push((op, ver));
                    peak_regs =
                        peak_regs.max(live_compute_regs + cached_leaves.len() as i32 * leaf_weight);
                    ValRef::Leaf(op, ver)
                }
                _ => ValRef::Compute(op),
            }
        };

        let op_a = resolve(raw_a, raw_b_opt);
        let op_b = raw_b_opt.map(|b| resolve(b, Some(raw_a)));
        steps.push(EmitStep::Compute { id: u, op_a, op_b });

        live_compute_regs += weight(u);
        peak_regs = peak_regs.max(live_compute_regs + cached_leaves.len() as i32 * leaf_weight);
        if rem_live_uses[u] == 0 {
            live_compute_regs -= weight(u);
        }
        for dep in unique_compute_deps(u).into_iter().flatten() {
            rem_live_uses[dep] -= 1;
            if rem_live_uses[dep] == 0 {
                live_compute_regs -= weight(dep);
            }
        }
        // Release any cached leaf that has no further uses after `pos`.
        cached_leaves.retain(|&(lid, _)| next_use_after(lid, pos) != usize::MAX);
    }

    // Emit any remaining live Leaves that had direct assertions and no compute consumers.
    for id in 0..n {
        if is_leaf(id) && leaf_ver[id] == 0 {
            steps.push(EmitStep::LoadLeaf { id, ver: 1, emit_asserts: true });
            peak_regs = peak_regs.max(live_compute_regs + leaf_weight);
        }
    }

    (steps, peak_regs)
}

fn generate_module_cuda_source(
    mod_groups: &[&[(ChunkBytecode, SsaChunk, usize)]],
    uni_min_blocks: u32,
    biv_min_blocks: u32,
) -> String {
    let mut out = String::with_capacity(64 * 1024);
    out.push_str(CUDA_PREAMBLE);

    emit_uni_ext_module_kernel(&mut out, mod_groups, uni_min_blocks);
    emit_biv_kb_module_kernel(&mut out, mod_groups, biv_min_blocks);

    out
}

fn emit_hoisted_publics_group(out: &mut String, ssas: &[&SsaChunk], indent: &str) {
    let mut seen: Vec<u32> = Vec::new();
    for ssa in ssas {
        for (id, &node) in ssa.nodes.iter().enumerate() {
            if !ssa.live[id] {
                continue;
            }
            if let SsaNode::Public(pv_idx) = node {
                if !seen.contains(&pv_idx) {
                    seen.push(pv_idx);
                    let _ = writeln!(
                        out,
                        "{indent}const uint32_t pub_{pv_idx} = __ldg(public_values + {pv_idx}u);"
                    );
                }
            }
        }
    }
}

fn val_ref_expr(v: ValRef) -> String {
    match v {
        ValRef::Const(c) => format!("0x{c:08x}u"),
        ValRef::Public(pv_idx) => format!("pub_{pv_idx}"),
        ValRef::Compute(id) => format!("v{id}"),
        ValRef::Leaf(id, ver) => format!("l{id}_{ver}"),
    }
}

/// Convert a KoalaBear Montgomery constant `c_mont = (c_canon * 2^32) mod P` into Shoup
/// parameters `(c_canon, wp = floor((c_canon << 32) / P))` for 3-IMAD constant multiplication.
#[inline]
fn kb_shoup_params(c_mont: u32) -> (u32, u32) {
    let c_canon = kb_mul_host(c_mont, 1);
    let wp = (((c_canon as u64) << 32) / (KB_MOD as u64)) as u32;
    (c_canon, wp)
}

/// Strength-reduce `kb_mul(x, c)` for KoalaBear Montgomery constants: pure ALU ops for small
/// constants and 3-IMAD Shoup modular multiplication for all other constants.
fn kb_mul_const_expr(x: &str, c_mont: u32) -> String {
    match c_mont {
        0x0000_0000 => "0u".to_string(),
        0x01ff_fffe => x.to_string(),                                      // 1
        0x03ff_fffc => format!("kb_double({x})"),                          // 2
        0x05ff_fffa => format!("kb_mul3({x})"),                            // 3
        0x07ff_fff8 => format!("kb_double(kb_double({x}))"),               // 4
        0x0fff_fff0 => format!("kb_double(kb_double(kb_double({x})))"),    // 8
        0x7d00_0003 => format!("kb_neg({x})"),                             // -1
        0x7b00_0005 => format!("kb_neg(kb_double({x}))"),                  // -2
        0x7900_0007 => format!("kb_neg(kb_mul3({x}))"),                    // -3
        0x7700_0009 => format!("kb_neg(kb_double(kb_double({x})))"),       // -4
        _ => {
            let (c_canon, wp) = kb_shoup_params(c_mont);
            format!("kb_shoup_mul({x}, 0x{c_canon:08x}u, 0x{wp:08x}u)")
        }
    }
}

fn kb_mul_expr(op_a: ValRef, op_b: ValRef, ea: &str, eb: &str) -> String {
    if let ValRef::Const(c) = op_b {
        return kb_mul_const_expr(ea, c);
    }
    if let ValRef::Const(c) = op_a {
        return kb_mul_const_expr(eb, c);
    }
    format!("kb_mul({ea}, {eb})")
}

fn ext_mul_kb_expr(ext_expr: &str, kb_op: ValRef, kb_expr: &str) -> String {
    if let ValRef::Const(c) = kb_op {
        return match c {
            0x0000_0000 => "ext_zero()".to_string(),
            0x01ff_fffe => ext_expr.to_string(),
            0x03ff_fffc => format!("ext_double({ext_expr})"),
            0x05ff_fffa => format!("ext_mul3({ext_expr})"),
            0x07ff_fff8 => format!("ext_double(ext_double({ext_expr}))"),
            0x0fff_fff0 => format!("ext_double(ext_double(ext_double({ext_expr})))"),
            0x7d00_0003 => format!("ext_neg({ext_expr})"),
            0x7b00_0005 => format!("ext_neg(ext_double({ext_expr}))"),
            0x7900_0007 => format!("ext_neg(ext_mul3({ext_expr}))"),
            0x7700_0009 => format!("ext_neg(ext_double(ext_double({ext_expr})))"),
            _ => {
                let (c_canon, wp) = kb_shoup_params(c);
                format!("ext_shoup_mul({ext_expr}, 0x{c_canon:08x}u, 0x{wp:08x}u)")
            }
        };
    }
    format!("ext_mul_kb({ext_expr}, {kb_expr})")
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
        "{indent}{{ Ext4 _a = load_ext(chip_alpha, {alpha_idx}LL); \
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
    batched_base: &mut usize,
    indent: &str,
) {
    if is_base {
        let _ = writeln!(
            out,
            "{indent}{{ Ext4 _a = load_ext(chip_alpha, {alpha_idx}LL); \
             uint32_t _r = {val_expr}; \
             acc.s[0] += (uint64_t)_a.v[0] * _r; acc.s[1] += (uint64_t)_a.v[1] * _r; \
             acc.s[2] += (uint64_t)_a.v[2] * _r; acc.s[3] += (uint64_t)_a.v[3] * _r; }}"
        );
        *batched_base += 1;
        if *batched_base == 4 {
            let _ = writeln!(out, "{indent}acc = acc64_fold(acc);");
            *batched_base = 0;
        }
    } else {
        if *batched_base > 0 {
            let _ = writeln!(out, "{indent}acc = acc64_fold(acc);");
            *batched_base = 0;
        }
        let _ = writeln!(
            out,
            "{indent}acc = ext_mul_add64_ptr(acc, chip_alpha, {alpha_idx}LL, {val_expr});"
        );
    }
}

fn emit_uni_ext_group_fn(
    out: &mut String,
    group_idx: usize,
    bcs: &[&ChunkBytecode],
    ssas: &[&SsaChunk],
    noinline: bool,
) {
    let plans: Vec<(Vec<EmitStep>, i32)> =
        ssas.iter().map(|ssa| plan_ssa_chunk(ssa, true)).collect();
    let qual = if noinline { "__noinline__" } else { "__forceinline__" };
    let _ = writeln!(
        out,
        r#"
__device__ {qual} Ext4 zc_uni_group_{group_idx}(
    const Ext4* __restrict__ main_pair,
    const Ext4* __restrict__ prep_pair,
    const uint32_t* __restrict__ public_values,
    const Ext4* __restrict__ chip_alpha,
    uint32_t h32,
    uint32_t e_idx
) {{"#
    );
    emit_hoisted_publics_group(out, ssas, "    ");
    let _ = writeln!(out, "    Acc64 acc = acc64_zero();");

    let inner = "        ";
    let mut batched_base = 0usize;

    for ((&bc, &ssa), (steps, _)) in bcs.iter().zip(ssas.iter()).zip(plans.iter()) {
        let _ = writeln!(out, "    {{");
        for &(c, alpha_idx) in &ssa.const_asserts {
            emit_ext_assert_accum(
                out,
                &format!("0x{c:08x}u"),
                true,
                alpha_idx,
                &mut batched_base,
                inner,
            );
        }
        for (id, &node) in ssa.nodes.iter().enumerate() {
            if ssa.live[id] {
                if let SsaNode::Public(pv_idx) = node {
                    let expr = format!("pub_{pv_idx}");
                    for &alpha_idx in &ssa.asserts_at[id] {
                        emit_ext_assert_accum(
                            out,
                            &expr,
                            true,
                            alpha_idx,
                            &mut batched_base,
                            inner,
                        );
                    }
                }
            }
        }

        for step in steps {
            match *step {
                EmitStep::LoadLeaf { id, ver, emit_asserts } => {
                    let SsaNode::Leaf(leaf_idx) = ssa.nodes[id] else {
                        unreachable!();
                    };
                    let leaf = bc.leaves[leaf_idx as usize];
                    let row_ptr = if leaf.source == LEAF_SOURCE_MAIN_LOCAL {
                        "main_pair"
                    } else {
                        debug_assert_eq!(leaf.source, LEAF_SOURCE_PREPROCESSED_LOCAL);
                        "prep_pair"
                    };
                    if leaf.col == 0 {
                        let _ = writeln!(
                            out,
                            "{inner}Ext4 l{id}_{ver} = interp_pair_ext_fast({row_ptr}, e_idx);"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{inner}Ext4 l{id}_{ver} = interp_pair_ext_fast({row_ptr} + (uint64_t){}u * (uint64_t)h32, e_idx);",
                            leaf.col
                        );
                    }
                    if emit_asserts {
                        let expr = format!("l{id}_{ver}");
                        for &alpha_idx in &ssa.asserts_at[id] {
                            emit_ext_assert_accum(
                                out,
                                &expr,
                                false,
                                alpha_idx,
                                &mut batched_base,
                                inner,
                            );
                        }
                    }
                }
                EmitStep::Compute { id, op_a, op_b } => {
                    let node = ssa.nodes[id];
                    let is_base = ssa.is_base_in_ext[id];
                    let ea = val_ref_expr(op_a);
                    match node {
                        SsaNode::Add(a, b) => {
                            let eb = val_ref_expr(op_b.unwrap());
                            match (ssa.is_base_in_ext[a], ssa.is_base_in_ext[b]) {
                                (true, true) => {
                                    if ea == eb {
                                        let _ = writeln!(
                                            out,
                                            "{inner}uint32_t v{id} = kb_double({ea});"
                                        );
                                    } else {
                                        let _ = writeln!(
                                            out,
                                            "{inner}uint32_t v{id} = kb_add({ea}, {eb});"
                                        );
                                    }
                                }
                                (false, true) => {
                                    let _ = writeln!(
                                        out,
                                        "{inner}Ext4 v{id} = ext_add_kb({ea}, {eb});"
                                    );
                                }
                                (true, false) => {
                                    let _ = writeln!(
                                        out,
                                        "{inner}Ext4 v{id} = ext_add_kb({eb}, {ea});"
                                    );
                                }
                                (false, false) => {
                                    if ea == eb {
                                        let _ =
                                            writeln!(out, "{inner}Ext4 v{id} = ext_double({ea});");
                                    } else {
                                        let _ = writeln!(
                                            out,
                                            "{inner}Ext4 v{id} = ext_add({ea}, {eb});"
                                        );
                                    }
                                }
                            }
                        }
                        SsaNode::Sub(a, b) => {
                            let eb = val_ref_expr(op_b.unwrap());
                            match (ssa.is_base_in_ext[a], ssa.is_base_in_ext[b]) {
                                (true, true) => {
                                    let _ = writeln!(
                                        out,
                                        "{inner}uint32_t v{id} = kb_sub({ea}, {eb});"
                                    );
                                }
                                (false, true) => {
                                    let _ = writeln!(
                                        out,
                                        "{inner}Ext4 v{id} = ext_sub_kb({ea}, {eb});"
                                    );
                                }
                                (true, false) => {
                                    let _ = writeln!(
                                        out,
                                        "{inner}Ext4 v{id} = kb_sub_ext({ea}, {eb});"
                                    );
                                }
                                (false, false) => {
                                    let _ =
                                        writeln!(out, "{inner}Ext4 v{id} = ext_sub({ea}, {eb});");
                                }
                            }
                        }
                        SsaNode::Mul(a, b) => {
                            let rb = op_b.unwrap();
                            let eb = val_ref_expr(rb);
                            match (ssa.is_base_in_ext[a], ssa.is_base_in_ext[b]) {
                                (true, true) => {
                                    let expr = kb_mul_expr(op_a, rb, &ea, &eb);
                                    let _ = writeln!(out, "{inner}uint32_t v{id} = {expr};");
                                }
                                (false, true) => {
                                    let expr = ext_mul_kb_expr(&ea, rb, &eb);
                                    let _ = writeln!(out, "{inner}Ext4 v{id} = {expr};");
                                }
                                (true, false) => {
                                    let expr = ext_mul_kb_expr(&eb, op_a, &ea);
                                    let _ = writeln!(out, "{inner}Ext4 v{id} = {expr};");
                                }
                                (false, false) => {
                                    let _ = writeln!(
                                        out,
                                        "{inner}Ext4 v{id} = ext_mul({ea}, {eb});"
                                    );
                                }
                            }
                        }
                        SsaNode::Neg(_) => {
                            if is_base {
                                let _ = writeln!(out, "{inner}uint32_t v{id} = kb_neg({ea});");
                            } else {
                                let _ = writeln!(out, "{inner}Ext4 v{id} = ext_neg({ea});");
                            }
                        }
                        SsaNode::Const(_) | SsaNode::Leaf(_) | SsaNode::Public(_) => unreachable!(),
                    }
                    let expr = format!("v{id}");
                    for &alpha_idx in &ssa.asserts_at[id] {
                        emit_ext_assert_accum(
                            out,
                            &expr,
                            is_base,
                            alpha_idx,
                            &mut batched_base,
                            inner,
                        );
                    }
                }
            }
        }
        let _ = writeln!(out, "    }}");
    }

    if batched_base > 0 {
        let _ = writeln!(out, "    acc = acc64_fold(acc);");
    }
    let _ = writeln!(out, "    return acc64_finalize(acc);\n}}");
}

fn emit_uni_ext_module_kernel(
    out: &mut String,
    mod_groups: &[&[(ChunkBytecode, SsaChunk, usize)]],
    min_blocks_per_sm: u32,
) {
    for (local_g, group) in mod_groups.iter().enumerate() {
        let bcs: Vec<&ChunkBytecode> = group.iter().map(|(bc, _, _)| bc).collect();
        let ssas: Vec<&SsaChunk> = group.iter().map(|(_, ssa, _)| ssa).collect();
        let group_live_nodes: usize = group.iter().map(|(_, _, live)| *live).sum();
        // Keep non-trivial single-group callees out-of-line so ptxas LICM cannot hoist
        // `main_a + col * h32` pointers out of `for (step = 0..rows_per_tile)` and spill to stack.
        let noinline = mod_groups.len() > 1 || group_live_nodes > 24;
        emit_uni_ext_group_fn(out, local_g, &bcs, &ssas, noinline);
    }

    let _ = writeln!(
        out,
        r#"
extern "C" __global__ __launch_bounds__(96, {min_blocks_per_sm}) void zc_uni_ext_batch(
    const ChipLayout* __restrict__ chip_layouts,
    const Ext4* __restrict__ trace_data,
    const uint32_t* __restrict__ public_values,
    const Ext4* __restrict__ powers_of_alpha,
    const Ext4* __restrict__ partial_lagrange,
    const Ext4* __restrict__ powers_of_lambda,
    const UniBatchItem* __restrict__ items,
    uint32_t n_items,
    uint32_t rest_point_dim,
    unsigned long long* __restrict__ accum_u64
) {{
    const uint32_t bid = blockIdx.x;
    uint32_t lo = 0u, hi = n_items - 1u;
    while (lo < hi) {{
        uint32_t mid = (lo + hi) >> 1;
        if (bid < __ldg(&items[mid].tile_end)) {{
            hi = mid;
        }} else {{
            lo = mid + 1u;
        }}
    }}
    const UniBatchItem it = items[lo];
    const uint32_t local_tile = bid - it.tile_start;
    const uint32_t e_idx = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_limit = 1u << rest_point_dim;
    const uint32_t eff_rows = (it.row_count < row_limit) ? it.row_count : row_limit;
    const uint32_t row_base = local_tile * (it.rows_per_tile << 5) + lane;
    const ChipLayout lay = chip_layouts[it.chip_idx];
    const Ext4* __restrict__ chip_alpha = powers_of_alpha + it.chip_alpha_offset;
    const uint32_t h32 = it.row_count << 1;
    Ext4 thread_acc = ext_zero();
    #pragma unroll 1
    for (uint32_t step = 0u; step < it.rows_per_tile; ++step) {{
        const uint32_t row_idx = row_base + (step << 5);
        if (row_idx >= eff_rows) {{
            break;
        }}
        const Ext4* __restrict__ main_pair = trace_data + lay.main_ptr + ((uint64_t)row_idx << 1);
        const Ext4* __restrict__ prep_pair = trace_data + lay.preprocessed_ptr + ((uint64_t)row_idx << 1);
        Ext4 acc = ext_zero();"#
    );

    if mod_groups.len() == 1 {
        let _ = writeln!(
            out,
            "        acc = zc_uni_group_0(main_pair, prep_pair, public_values, chip_alpha, h32, e_idx);"
        );
    } else {
        let _ = writeln!(out, "        switch (it.group_id) {{");
        for local_g in 0..mod_groups.len() {
            let _ = writeln!(
                out,
                "        case {local_g}u: acc = zc_uni_group_{local_g}(main_pair, prep_pair, public_values, chip_alpha, h32, e_idx); break;"
            );
        }
        let _ = writeln!(out, "        default: break;\n        }}");
    }

    let _ = writeln!(
        out,
        r#"        Ext4 eq = load_ext(partial_lagrange, (int64_t)row_idx);
        thread_acc = ext_add(thread_acc, ext_mul(acc, eq));
    }}
    Ext4 warp_sum = warp_reduce_ext(thread_acc);
    if (lane == 0u) {{
        Ext4 lambda = load_ext(powers_of_lambda, (int64_t)it.chip_idx);
        Ext4 v = ext_mul(warp_sum, lambda);
        const uint32_t bucket = (bid ^ it.chip_idx) & 31u;
        unsigned long long* dst = accum_u64 + ((size_t)bucket * 12u + (size_t)e_idx * 4u);
        atomicAdd(dst + 0u, (unsigned long long)v.v[0]);
        atomicAdd(dst + 1u, (unsigned long long)v.v[1]);
        atomicAdd(dst + 2u, (unsigned long long)v.v[2]);
        atomicAdd(dst + 3u, (unsigned long long)v.v[3]);
    }}
}}"#
    );
}

fn emit_biv_kb_group_fn(
    out: &mut String,
    group_idx: usize,
    bcs: &[&ChunkBytecode],
    ssas: &[&SsaChunk],
    noinline: bool,
) {
    let plans: Vec<(Vec<EmitStep>, i32)> =
        ssas.iter().map(|ssa| plan_ssa_chunk(ssa, false)).collect();
    let qual = if noinline { "__noinline__" } else { "__forceinline__" };
    let _ = writeln!(
        out,
        r#"
__device__ {qual} Ext4 zc_biv_group_{group_idx}(
    const uint32_t* __restrict__ main_row,
    const uint32_t* __restrict__ prep_row,
    const uint32_t* __restrict__ public_values,
    const Ext4* __restrict__ chip_alpha,
    uint32_t h32,
    uint32_t biv_mode
) {{"#
    );
    emit_hoisted_publics_group(out, ssas, "    ");
    let _ = writeln!(out, "    uint64_t s0 = 0ULL, s1 = 0ULL, s2 = 0ULL, s3 = 0ULL;");

    let inner = "        ";
    let mut batched = 0usize;
    for ((&bc, &ssa), (steps, _)) in bcs.iter().zip(ssas.iter()).zip(plans.iter()) {
        let _ = writeln!(out, "    {{");
        for &(c, alpha_idx) in &ssa.const_asserts {
            emit_kb_assert_accum(out, &format!("0x{c:08x}u"), alpha_idx, &mut batched, inner);
        }
        for (id, &node) in ssa.nodes.iter().enumerate() {
            if ssa.live[id] {
                if let SsaNode::Public(pv_idx) = node {
                    let expr = format!("pub_{pv_idx}");
                    for &alpha_idx in &ssa.asserts_at[id] {
                        emit_kb_assert_accum(out, &expr, alpha_idx, &mut batched, inner);
                    }
                }
            }
        }

        for step in steps {
            match *step {
                EmitStep::LoadLeaf { id, ver, emit_asserts } => {
                    let SsaNode::Leaf(leaf_idx) = ssa.nodes[id] else {
                        unreachable!();
                    };
                    let leaf = bc.leaves[leaf_idx as usize];
                    let row_ptr = if leaf.source == LEAF_SOURCE_MAIN_LOCAL {
                        "main_row"
                    } else {
                        debug_assert_eq!(leaf.source, LEAF_SOURCE_PREPROCESSED_LOCAL);
                        "prep_row"
                    };
                    if leaf.col == 0 {
                        let _ = writeln!(
                            out,
                            "{inner}uint32_t l{id}_{ver} = interp_quad_kb_fast({row_ptr}, biv_mode);"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{inner}uint32_t l{id}_{ver} = interp_quad_kb_fast({row_ptr} + (uint64_t){}u * (uint64_t)h32, biv_mode);",
                            leaf.col
                        );
                    }
                    if emit_asserts {
                        let expr = format!("l{id}_{ver}");
                        for &alpha_idx in &ssa.asserts_at[id] {
                            emit_kb_assert_accum(out, &expr, alpha_idx, &mut batched, inner);
                        }
                    }
                }
                EmitStep::Compute { id, op_a, op_b } => {
                    let ea = val_ref_expr(op_a);
                    match ssa.nodes[id] {
                        SsaNode::Add(_, _) => {
                            let eb = val_ref_expr(op_b.unwrap());
                            if ea == eb {
                                let _ = writeln!(out, "{inner}uint32_t v{id} = kb_double({ea});");
                            } else {
                                let _ =
                                    writeln!(out, "{inner}uint32_t v{id} = kb_add({ea}, {eb});");
                            }
                        }
                        SsaNode::Sub(_, _) => {
                            let eb = val_ref_expr(op_b.unwrap());
                            let _ = writeln!(out, "{inner}uint32_t v{id} = kb_sub({ea}, {eb});");
                        }
                        SsaNode::Mul(_, _) => {
                            let rb = op_b.unwrap();
                            let eb = val_ref_expr(rb);
                            let expr = kb_mul_expr(op_a, rb, &ea, &eb);
                            let _ = writeln!(out, "{inner}uint32_t v{id} = {expr};");
                        }
                        SsaNode::Neg(_) => {
                            let _ = writeln!(out, "{inner}uint32_t v{id} = kb_neg({ea});");
                        }
                        SsaNode::Const(_) | SsaNode::Leaf(_) | SsaNode::Public(_) => unreachable!(),
                    }
                    let expr = format!("v{id}");
                    for &alpha_idx in &ssa.asserts_at[id] {
                        emit_kb_assert_accum(out, &expr, alpha_idx, &mut batched, inner);
                    }
                }
            }
        }
        let _ = writeln!(out, "    }}");
    }

    if batched > 0 {
        let _ = writeln!(
            out,
            "    s0 = kb_fold64(s0); s1 = kb_fold64(s1); s2 = kb_fold64(s2); s3 = kb_fold64(s3);"
        );
    }

    let _ = writeln!(
        out,
        "    Ext4 acc;\n\
         acc.v[0] = kb_monty_reduce_small(s0);\n\
         acc.v[1] = kb_monty_reduce_small(s1);\n\
         acc.v[2] = kb_monty_reduce_small(s2);\n\
         acc.v[3] = kb_monty_reduce_small(s3);\n\
         return acc;\n\
         }}"
    );
}

fn emit_biv_kb_module_kernel(
    out: &mut String,
    mod_groups: &[&[(ChunkBytecode, SsaChunk, usize)]],
    min_blocks_per_sm: u32,
) {
    for (local_g, group) in mod_groups.iter().enumerate() {
        let bcs: Vec<&ChunkBytecode> = group.iter().map(|(bc, _, _)| bc).collect();
        let ssas: Vec<&SsaChunk> = group.iter().map(|(_, ssa, _)| ssa).collect();
        let group_live_nodes: usize = group.iter().map(|(_, _, live)| *live).sum();
        // Keep heavy single-group callees out-of-line so ptxas LICM cannot hoist 100+
        // `main_row + col * h32` pointers out of `for (rep = 0..3)` and spill them to stack.
        let noinline = mod_groups.len() > 1 || group_live_nodes > 40;
        emit_biv_kb_group_fn(out, local_g, &bcs, &ssas, noinline);
    }

    // 128 threads = 4 warps per block (1 warp per SM sub-partition): each warp evaluates 3 of
    // the 12 bivariate nodes (`e = warp_id + rep * 4`) over `quads_per_tile` steps of 32 quads
    // (outer step / inner rep keeps each 32-quad tile hot in L1 across all 12 nodes and loads
    // `eq` once per quad), accumulating directly into 32-bucket L2 `uint64_t` accumulators.
    let _ = writeln!(
        out,
        r#"
extern "C" __global__ __launch_bounds__(128, {min_blocks_per_sm}) void zc_biv_kb_batch(
    const ChipLayout* __restrict__ chip_layouts,
    const uint32_t* __restrict__ trace_data,
    const uint32_t* __restrict__ public_values,
    const Ext4* __restrict__ powers_of_alpha,
    const Ext4* __restrict__ partial_lagrange,
    const Ext4* __restrict__ powers_of_lambda,
    const BivBatchItem* __restrict__ items,
    uint32_t n_items,
    uint32_t rest_point_dim,
    unsigned long long* __restrict__ accum_u64
) {{
    const uint32_t bid = blockIdx.x;
    uint32_t lo = 0u, hi = n_items - 1u;
    while (lo < hi) {{
        uint32_t mid = (lo + hi) >> 1;
        if (bid < __ldg(&items[mid].tile_end)) {{
            hi = mid;
        }} else {{
            lo = mid + 1u;
        }}
    }}
    const BivBatchItem it = items[lo];
    const uint32_t local_tile = bid - it.tile_start;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_limit = 1u << rest_point_dim;
    const uint32_t eff_quads = (it.quad_count < row_limit) ? it.quad_count : row_limit;
    const uint32_t quad_base = local_tile * (it.quads_per_tile << 5) + lane;
    const ChipLayout lay = chip_layouts[it.chip_idx];
    const Ext4* __restrict__ chip_alpha = powers_of_alpha + it.chip_alpha_offset;
    const uint32_t h32 = it.chip_height;
    // 4-bit (ya | yb<<1 | xa<<2 | xb<<3) table for e=0..3, e=4..7, e=8..11 on {{0,1,2,-1}}^2.
    const uint32_t mode0 = (0xED21u >> (warp_id << 2)) & 0xFu;
    const uint32_t mode1 = (0x6574u >> (warp_id << 2)) & 0xFu;
    const uint32_t mode2 = (0xA9B8u >> (warp_id << 2)) & 0xFu;
    Ext4 thread_acc0 = ext_zero();
    Ext4 thread_acc1 = ext_zero();
    Ext4 thread_acc2 = ext_zero();

    #pragma unroll 1
    for (uint32_t step = 0u; step < it.quads_per_tile; ++step) {{
        const uint32_t quad_idx = quad_base + (step << 5);
        if (quad_idx >= eff_quads) {{
            break;
        }}
        const uint32_t* __restrict__ main_row = trace_data + lay.main_ptr + ((uint64_t)quad_idx << 2);
        const uint32_t* __restrict__ prep_row = trace_data + lay.preprocessed_ptr + ((uint64_t)quad_idx << 2);
        const Ext4 eq = load_ext(partial_lagrange, (int64_t)quad_idx);
        #pragma unroll 1
        for (uint32_t rep = 0u; rep < 3u; ++rep) {{
            const uint32_t biv_mode = (rep == 0u) ? mode0 : ((rep == 1u) ? mode1 : mode2);
            Ext4 acc = ext_zero();"#
    );

    if mod_groups.len() == 1 {
        let _ = writeln!(
            out,
            "            acc = zc_biv_group_0(main_row, prep_row, public_values, chip_alpha, h32, biv_mode);"
        );
    } else {
        let _ = writeln!(out, "            switch (it.group_id) {{");
        for local_g in 0..mod_groups.len() {
            let _ = writeln!(
                out,
                "            case {local_g}u: acc = zc_biv_group_{local_g}(main_row, prep_row, public_values, chip_alpha, h32, biv_mode); break;"
            );
        }
        let _ = writeln!(out, "            default: break;\n            }}");
    }

    let _ = writeln!(
        out,
        r#"            Ext4 prod = ext_mul(acc, eq);
            if (rep == 0u) {{
                thread_acc0 = ext_add(thread_acc0, prod);
            }} else if (rep == 1u) {{
                thread_acc1 = ext_add(thread_acc1, prod);
            }} else {{
                thread_acc2 = ext_add(thread_acc2, prod);
            }}
        }}
    }}
    Ext4 ws0 = warp_reduce_ext(thread_acc0);
    Ext4 ws1 = warp_reduce_ext(thread_acc1);
    Ext4 ws2 = warp_reduce_ext(thread_acc2);
    if (lane == 0u) {{
        Ext4 lambda = load_ext(powers_of_lambda, (int64_t)it.chip_idx);
        const uint32_t bucket = (bid ^ it.chip_idx) & 31u;
        unsigned long long* base_dst = accum_u64 + ((size_t)bucket * 48u + (size_t)warp_id * 4u);
        Ext4 v0 = ext_mul(ws0, lambda);
        atomicAdd(base_dst + 0u, (unsigned long long)v0.v[0]);
        atomicAdd(base_dst + 1u, (unsigned long long)v0.v[1]);
        atomicAdd(base_dst + 2u, (unsigned long long)v0.v[2]);
        atomicAdd(base_dst + 3u, (unsigned long long)v0.v[3]);
        Ext4 v1 = ext_mul(ws1, lambda);
        atomicAdd(base_dst + 16u, (unsigned long long)v1.v[0]);
        atomicAdd(base_dst + 17u, (unsigned long long)v1.v[1]);
        atomicAdd(base_dst + 18u, (unsigned long long)v1.v[2]);
        atomicAdd(base_dst + 19u, (unsigned long long)v1.v[3]);
        Ext4 v2 = ext_mul(ws2, lambda);
        atomicAdd(base_dst + 32u, (unsigned long long)v2.v[0]);
        atomicAdd(base_dst + 33u, (unsigned long long)v2.v[1]);
        atomicAdd(base_dst + 34u, (unsigned long long)v2.v[2]);
        atomicAdd(base_dst + 35u, (unsigned long long)v2.v[3]);
    }}
}}"#
    );
}
