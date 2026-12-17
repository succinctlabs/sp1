//! Runtime PTX JIT compiler for DAG-native zerocheck Sequential chunks.
//!
//! Packs each machine's active Sequential chunks into register-tiered fused
//! uber-kernels (one `zc_biv_uber` + one `zc_ext_uber` per bucket of up to
//! ~1,600 instructions / 24 chunks), compiles all buckets in parallel across
//! CPU cores via `ptxas` (bypassing the single-threaded CUDA driver JIT lock)
//! and loads the resulting CUBINs via `cuModuleLoadData` (falling back to
//! `cuModuleLoadDataEx` PTX loading if `ptxas` is unavailable).
//!
//! Each uber-kernel dispatches blocks via `JitBlockDispatchC[blockIdx.x]` once
//! per block, running all chunks and chips in a bucket concurrently across all
//! SMs in a single `cuLaunchKernel` call with zero bytecode fetches, zero
//! per-op switch branches, and zero local-memory `regs[]` arrays.

use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::fmt::Write;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use slop_algebra::AbstractField;
use sp1_gpu_air::ir::{BcOp, ChunkBytecode, LEAF_SOURCE_MAIN_LOCAL};
use sp1_gpu_cudart::sys::kernels::{
    zc_jit_get_function, zc_jit_get_sm_arch, zc_jit_is_available, zc_jit_launch, zc_jit_load_cubin,
    zc_jit_load_module, zc_jit_unload_module,
};
use sp1_gpu_cudart::TaskScope;
use sp1_gpu_utils::{Ext, Felt};

use crate::prover::{chip_uses_decoupled_gkr, ChipLayoutC};

const _: () = assert!(std::mem::size_of::<Felt>() == 4);

#[inline]
fn felt_bits(f: Felt) -> u32 {
    // SAFETY: `Felt` (`KoalaBear`) is a 4-byte newtype over its Montgomery `u32`,
    // matching `kb31_t.val` on the GPU.
    unsafe { std::mem::transmute::<Felt, u32>(f) }
}

/// Per-block dispatch entry for a fused PTX JIT uber-kernel (20 bytes).
/// Precomputed once per shard for every round and uploaded in `_shard_init_buf`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct JitBlockDispatchC {
    pub local_chunk_id: u32,
    pub chip_idx: u32,
    pub row_offset: u32,
    pub n_rows: u32,
    pub alpha_offset: u32,
}

const _: () = assert!(std::mem::size_of::<JitBlockDispatchC>() == 20);

/// One compiled bucket holding a fused bivariate kernel (`zc_biv_uber`) and a
/// fused univariate `ext_t` kernel (`zc_ext_uber`) for a group of chunks that
/// share a `max_reg` tier.
pub(crate) struct JitUberBucket {
    biv_module: *mut c_void,
    ext_module: *mut c_void,
    pub biv_fn: *mut c_void,
    pub ext_fn: *mut c_void,
    pub max_reg: u16,
}

unsafe impl Send for JitUberBucket {}
unsafe impl Sync for JitUberBucket {}

impl Drop for JitUberBucket {
    fn drop(&mut self) {
        if !self.biv_module.is_null() {
            unsafe { zc_jit_unload_module(self.biv_module) };
            self.biv_module = std::ptr::null_mut();
        }
        if !self.ext_module.is_null() {
            unsafe { zc_jit_unload_module(self.ext_module) };
            self.ext_module = std::ptr::null_mut();
        }
    }
}

/// Maps one Sequential chunk of a chip to its `(bucket_idx, local_chunk_id)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct JitChunkSlot {
    pub bucket_idx: usize,
    pub local_chunk_id: u32,
}

/// Returns whether runtime PTX JIT is enabled and the CUDA Driver API is loaded.
pub(crate) fn jit_enabled() -> bool {
    if std::env::var("SP1_GPU_ZEROCHECK_NO_JIT").is_ok() {
        return false;
    }
    unsafe { zc_jit_is_available() }
}

/// Returns whether PTX JIT should be used for a machine with `num_machine_chips` chips.
///
/// Compact all-active machines (`<= 20` chips, e.g., Recursion / Compress / Shrink / Wrap)
/// pre-compile their ~5 buckets asynchronously during prover construction (~10 ms module
/// load on first shard) and amortize across hundreds of shards (~20% faster zerocheck).
/// Large heterogeneous machines (`> 20` chips, e.g., 122-chip Core) have diverse per-shard
/// chip subsets whose cold `ptxas` compilation cost outweighs the small speedup over the
/// register-tiered interpreter, so they default to the interpreter unless
/// `SP1_GPU_ZEROCHECK_JIT_ALL` or `SP1_GPU_ZEROCHECK_JIT_STRICT` is set.
pub(crate) fn jit_enabled_for_machine(num_machine_chips: usize) -> bool {
    if !jit_enabled() {
        return false;
    }
    if num_machine_chips <= 20 {
        return true;
    }
    std::env::var("SP1_GPU_ZEROCHECK_JIT_ALL").is_ok()
        || std::env::var("SP1_GPU_ZEROCHECK_JIT_STRICT").is_ok()
}

/// Eligibility predicate for JIT-compiling a chip's Sequential chunks.
/// Skips giant rare precompile chips (e.g. KeccakPermute 202 chunks, Secp256k1
/// 155–162 chunks) whose compile cost outweighs their few-shard runtime.
pub(crate) fn chip_is_jit_eligible(seq_chunks: &[ChunkBytecode]) -> bool {
    if seq_chunks.is_empty() || seq_chunks.len() > 16 {
        return false;
    }
    seq_chunks.iter().all(|bc| bc.max_reg <= 128 && bc.instrs.len() <= 8192)
}

fn find_ptxas() -> Option<&'static PathBuf> {
    static PTXAS: OnceLock<Option<PathBuf>> = OnceLock::new();
    PTXAS
        .get_or_init(|| {
            if std::env::var("SP1_GPU_ZEROCHECK_NO_PTXAS").is_ok() {
                return None;
            }
            for cand in ["ptxas", "/opt/cuda/bin/ptxas", "/usr/local/cuda/bin/ptxas"] {
                if let Ok(out) = Command::new(cand).arg("--version").output() {
                    if out.status.success() {
                        return Some(PathBuf::from(cand));
                    }
                }
            }
            None
        })
        .as_ref()
}

fn device_sm_arch() -> i32 {
    static SM: OnceLock<i32> = OnceLock::new();
    *SM.get_or_init(|| unsafe { zc_jit_get_sm_arch() })
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// 128-bit FNV-like content key for in-process CUBIN deduplication across
/// machines that share identical AIRs (e.g. Recursion / Compress / Shrink).
fn ptx_content_key(sm_arch: i32, ptx: &str) -> (i32, u64, u64, usize) {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x100000001b3;
    for &b in ptx.as_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 = h2.wrapping_mul(0x9e3779b97f4a7c15).wrapping_add(b as u64);
    }
    (sm_arch, h1, h2, ptx.len())
}

type CubinCacheKey = (i32, u64, u64, usize);
/// Single-flight entry: empty while compiling, and again after a panic.
type CubinCacheSlot = Arc<OnceLock<Option<Vec<u8>>>>;

fn cubin_cache() -> &'static Mutex<HashMap<CubinCacheKey, CubinCacheSlot>> {
    static CACHE: OnceLock<Mutex<HashMap<CubinCacheKey, CubinCacheSlot>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Compile one PTX string to a CUBIN byte buffer using external `ptxas` (thread-safe
/// across all CPU cores, avoiding `libcuda`'s global JIT mutex, with single-flight
/// deduplication across concurrent background warmup threads).
fn compile_ptx_to_cubin(ptx: &str, sm_arch: i32) -> Option<Vec<u8>> {
    let ptxas = find_ptxas()?;
    if sm_arch <= 0 {
        return None;
    }
    let key = ptx_content_key(sm_arch, ptx);
    let slot = cubin_cache().lock().unwrap().entry(key).or_default().clone();
    slot.get_or_init(|| {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let id = SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let dir = std::env::temp_dir();
        let ptx_path = dir.join(format!("sp1_zc_jit_{pid}_{id}.ptx"));
        let cubin_path = dir.join(format!("sp1_zc_jit_{pid}_{id}.cubin"));
        let _g1 = TempFileGuard(ptx_path.clone());
        let _g2 = TempFileGuard(cubin_path.clone());

        std::fs::write(&ptx_path, ptx.as_bytes()).ok()?;
        let arch_arg = format!("-arch=sm_{sm_arch}");
        // `-O1` compiles ~2× faster than `-O3` on straight-line field DAGs with
        // identical register footprint and zero spills.
        let out = Command::new(ptxas)
            .arg(&arch_arg)
            .arg("-O1")
            .arg(&ptx_path)
            .arg("-o")
            .arg(&cubin_path)
            .output()
            .ok()?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            tracing::warn!("zerocheck ptxas failed ({}): {}", arch_arg, stderr.trim());
            if std::env::var("SP1_GPU_ZEROCHECK_JIT_STRICT").is_ok() {
                panic!("zerocheck ptxas failed ({}): {}", arch_arg, stderr.trim());
            }
            return None;
        }
        std::fs::read(&cubin_path).ok()
    })
    .clone()
}

/// Pre-compile a batch of bucket specs to CUBINs in the in-process cache
/// (pure CPU `ptxas`, zero CUDA calls — safe to invoke from any background thread).
pub(crate) fn precompile_uber_buckets_to_cache(bucket_specs: &[Vec<BucketChunkSpec<'_>>]) {
    let sm_arch = device_sm_arch();
    if find_ptxas().is_none() || sm_arch <= 0 || bucket_specs.is_empty() {
        return;
    }
    let mut ptx_jobs: Vec<String> = Vec::with_capacity(bucket_specs.len() * 2);
    for chunks in bucket_specs {
        let max_reg = chunks.iter().map(|c| c.bc.max_reg).max().unwrap_or(0);
        ptx_jobs.push(emit_uber_biv_ptx(chunks, max_reg));
        ptx_jobs.push(emit_uber_ext_ptx(chunks, max_reg));
    }
    // Cap background warmup threads so setup/tracegen CPU work isn't contended.
    let n_workers = ptx_jobs.len().min(6);
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..n_workers {
            s.spawn(|| loop {
                let idx = next.fetch_add(1, Ordering::Relaxed);
                if idx >= ptx_jobs.len() {
                    break;
                }
                let _ = compile_ptx_to_cubin(&ptx_jobs[idx], sm_arch);
            });
        }
    });
}

/// Load a precompiled CUBIN (or fallback PTX) into a `CUmodule` and look up `entry_name`.
fn load_module_and_fn(
    cubin: Option<&[u8]>,
    ptx_fallback: &str,
    entry_name: &str,
    label: &str,
) -> Option<(*mut c_void, *mut c_void)> {
    let mut module: *mut c_void = std::ptr::null_mut();
    if let Some(bytes) = cubin {
        let rc = unsafe { zc_jit_load_cubin(bytes.as_ptr().cast(), &mut module) };
        if rc != 0 || module.is_null() {
            tracing::warn!("zerocheck zc_jit_load_cubin failed for {} (rc={})", label, rc);
            if std::env::var("SP1_GPU_ZEROCHECK_JIT_STRICT").is_ok() {
                panic!("zerocheck zc_jit_load_cubin failed for {} (rc={})", label, rc);
            }
            return None;
        }
    } else {
        let c_ptx = CString::new(ptx_fallback).ok()?;
        let mut err_buf = vec![0u8; 4096];
        let rc = unsafe {
            zc_jit_load_module(
                c_ptx.as_ptr(),
                &mut module,
                err_buf.as_mut_ptr() as *mut std::ffi::c_char,
                err_buf.len(),
            )
        };
        if rc != 0 || module.is_null() {
            let end = err_buf.iter().position(|&b| b == 0).unwrap_or(err_buf.len());
            let msg = String::from_utf8_lossy(&err_buf[..end]);
            tracing::warn!("zerocheck PTX JIT load failed for {} (rc={}): {}", label, rc, msg);
            if std::env::var("SP1_GPU_ZEROCHECK_JIT_STRICT").is_ok() {
                panic!("zerocheck PTX JIT load failed for {} (rc={}): {}", label, rc, msg);
            }
            return None;
        }
    }

    let c_name = CString::new(entry_name).unwrap();
    let mut func: *mut c_void = std::ptr::null_mut();
    let rc = unsafe { zc_jit_get_function(module, c_name.as_ptr(), &mut func) };
    if rc != 0 || func.is_null() {
        unsafe { zc_jit_unload_module(module) };
        tracing::warn!("zerocheck PTX JIT missing {} in {}", entry_name, label);
        return None;
    }
    Some((module, func))
}

/// Input spec for one chunk entering a fused uber-bucket.
pub(crate) struct BucketChunkSpec<'a> {
    pub bc: &'a ChunkBytecode,
    pub main_width: u32,
    pub prep_width: u32,
}

/// Compile a batch of bucket specs in parallel across CPU cores via `ptxas`,
/// then load each bucket's CUBINs on the calling thread's CUDA context.
pub(crate) fn compile_uber_buckets(
    bucket_specs: &[Vec<BucketChunkSpec<'_>>],
) -> Vec<Option<Arc<JitUberBucket>>> {
    if bucket_specs.is_empty() {
        return Vec::new();
    }
    let t0 = std::time::Instant::now();
    let sm_arch = device_sm_arch();
    let use_ptxas = find_ptxas().is_some() && sm_arch > 0;

    // Emit PTX strings for both `biv` and `ext` of every bucket.
    let mut ptx_jobs: Vec<(usize, bool, String)> = Vec::with_capacity(bucket_specs.len() * 2);
    let mut bucket_max_regs: Vec<u16> = Vec::with_capacity(bucket_specs.len());
    for (b_idx, chunks) in bucket_specs.iter().enumerate() {
        let max_reg = chunks.iter().map(|c| c.bc.max_reg).max().unwrap_or(0);
        bucket_max_regs.push(max_reg);
        ptx_jobs.push((b_idx, true, emit_uber_biv_ptx(chunks, max_reg)));
        ptx_jobs.push((b_idx, false, emit_uber_ext_ptx(chunks, max_reg)));
    }

    // Compile all PTX jobs to CUBINs in parallel across up to 24 CPU threads.
    let mut cubins: Vec<Option<Vec<u8>>> = vec![None; ptx_jobs.len()];
    if use_ptxas {
        let n_workers = ptx_jobs.len().min(24);
        let next = std::sync::atomic::AtomicUsize::new(0);
        let results: Vec<std::sync::Mutex<Option<Vec<u8>>>> =
            (0..ptx_jobs.len()).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|s| {
            for _ in 0..n_workers {
                s.spawn(|| loop {
                    let idx = next.fetch_add(1, Ordering::Relaxed);
                    if idx >= ptx_jobs.len() {
                        break;
                    }
                    let tj = std::time::Instant::now();
                    let cubin = compile_ptx_to_cubin(&ptx_jobs[idx].2, sm_arch);
                    if std::env::var("SP1_GPU_ZEROCHECK_TIMING").is_ok() {
                        let (b_idx, is_biv, ref ptx) = ptx_jobs[idx];
                        tracing::info!(
                            "  ptxas bucket={} kind={} chunks={} max_reg={} ptx_kb={:.1} time={:?}",
                            b_idx,
                            if is_biv { "biv" } else { "ext" },
                            bucket_specs[b_idx].len(),
                            bucket_max_regs[b_idx],
                            ptx.len() as f64 / 1024.0,
                            tj.elapsed()
                        );
                    }
                    *results[idx].lock().unwrap() = cubin;
                });
            }
        });
        for (i, r) in results.into_iter().enumerate() {
            cubins[i] = r.into_inner().unwrap();
        }
    }

    // Load all modules on the calling thread (has the active CUDA context).
    let mut out = Vec::with_capacity(bucket_specs.len());
    for b_idx in 0..bucket_specs.len() {
        let biv_job = b_idx * 2;
        let ext_job = b_idx * 2 + 1;
        let label = format!(
            "bucket_{b_idx}(chunks={},max_reg={})",
            bucket_specs[b_idx].len(),
            bucket_max_regs[b_idx]
        );
        let biv = load_module_and_fn(
            cubins[biv_job].as_deref(),
            &ptx_jobs[biv_job].2,
            "zc_biv_uber",
            &format!("{label}_biv"),
        );
        let ext = load_module_and_fn(
            cubins[ext_job].as_deref(),
            &ptx_jobs[ext_job].2,
            "zc_ext_uber",
            &format!("{label}_ext"),
        );
        match (biv, ext) {
            (Some((biv_module, biv_fn)), Some((ext_module, ext_fn))) => {
                out.push(Some(Arc::new(JitUberBucket {
                    biv_module,
                    ext_module,
                    biv_fn,
                    ext_fn,
                    max_reg: bucket_max_regs[b_idx],
                })));
            }
            (biv_opt, ext_opt) => {
                if let Some((m, _)) = biv_opt {
                    unsafe { zc_jit_unload_module(m) };
                }
                if let Some((m, _)) = ext_opt {
                    unsafe { zc_jit_unload_module(m) };
                }
                out.push(None);
            }
        }
    }

    if std::env::var("SP1_GPU_ZEROCHECK_TIMING").is_ok() {
        let total_chunks: usize = bucket_specs.iter().map(|b| b.len()).sum();
        let total_instrs: usize =
            bucket_specs.iter().flat_map(|b| b.iter()).map(|c| c.bc.instrs.len()).sum();
        tracing::info!(
            "PTX JIT compiled {} buckets ({} chunks, {} instrs, ptxas={}) in {:?}",
            bucket_specs.len(),
            total_chunks,
            total_instrs,
            use_ptxas,
            t0.elapsed()
        );
    }
    out
}

/// Launch a fused JIT bivariate (`felt_t`, round 0) uber-bucket kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_jit_uber_bivariate(
    scope: &TaskScope,
    func: *mut c_void,
    n_blocks: u32,
    block_size: u32,
    dispatch: *const JitBlockDispatchC,
    chip_layouts: *const ChipLayoutC,
    trace_data: *const Felt,
    public_values: *const Felt,
    powers_of_alpha: *const Ext,
    partial_lagrange: *const Ext,
    powers_of_lambda: *const Ext,
    partials_out: *mut Ext,
    quad_limit: u32,
) {
    let mut a0 = dispatch as u64;
    let mut a1 = chip_layouts as u64;
    let mut a2 = trace_data as u64;
    let mut a3 = public_values as u64;
    let mut a4 = powers_of_alpha as u64;
    let mut a5 = partial_lagrange as u64;
    let mut a6 = powers_of_lambda as u64;
    let mut a7 = partials_out as u64;
    let mut a8 = quad_limit;
    let mut params: [*mut c_void; 9] = [
        (&mut a0 as *mut u64).cast(),
        (&mut a1 as *mut u64).cast(),
        (&mut a2 as *mut u64).cast(),
        (&mut a3 as *mut u64).cast(),
        (&mut a4 as *mut u64).cast(),
        (&mut a5 as *mut u64).cast(),
        (&mut a6 as *mut u64).cast(),
        (&mut a7 as *mut u64).cast(),
        (&mut a8 as *mut u32).cast(),
    ];
    let stream = scope.handle().0;
    let rc = zc_jit_launch(func, n_blocks, 1, 1, block_size, 1, 1, 0, stream, params.as_mut_ptr());
    assert_eq!(rc, 0, "zc_jit_launch (uber bivariate) failed with CUresult={rc}");
}

/// Launch a fused JIT univariate (`ext_t`, rounds 2..N) uber-bucket kernel (`grid.z = 3`).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn launch_jit_uber_ext(
    scope: &TaskScope,
    func: *mut c_void,
    n_blocks: u32,
    block_size: u32,
    dispatch: *const JitBlockDispatchC,
    chip_layouts: *const ChipLayoutC,
    trace_data: *const Ext,
    public_values: *const Felt,
    powers_of_alpha: *const Ext,
    partial_lagrange: *const Ext,
    powers_of_lambda: *const Ext,
    gkr_powers: *const Ext,
    partials_out: *mut Ext,
    row_limit: u32,
) {
    let mut a0 = dispatch as u64;
    let mut a1 = chip_layouts as u64;
    let mut a2 = trace_data as u64;
    let mut a3 = public_values as u64;
    let mut a4 = powers_of_alpha as u64;
    let mut a5 = partial_lagrange as u64;
    let mut a6 = powers_of_lambda as u64;
    let mut a7 = gkr_powers as u64;
    let mut a8 = partials_out as u64;
    let mut a9 = row_limit;
    let mut params: [*mut c_void; 10] = [
        (&mut a0 as *mut u64).cast(),
        (&mut a1 as *mut u64).cast(),
        (&mut a2 as *mut u64).cast(),
        (&mut a3 as *mut u64).cast(),
        (&mut a4 as *mut u64).cast(),
        (&mut a5 as *mut u64).cast(),
        (&mut a6 as *mut u64).cast(),
        (&mut a7 as *mut u64).cast(),
        (&mut a8 as *mut u64).cast(),
        (&mut a9 as *mut u32).cast(),
    ];
    let stream = scope.handle().0;
    let rc = zc_jit_launch(func, n_blocks, 1, 3, block_size, 1, 1, 0, stream, params.as_mut_ptr());
    assert_eq!(rc, 0, "zc_jit_launch (uber ext) failed with CUresult={rc}");
}

// ============================================================================
// PTX Code Generator
// ============================================================================

const PTX_HEADER: &str = r#".version 7.8
.target sm_80
.address_size 64
"#;

const PTX_EXT_MUL: &str = r#"
.func (.reg .u32 %o0, .reg .u32 %o1, .reg .u32 %o2, .reg .u32 %o3) _ext_mul(
    .reg .u32 %x0, .reg .u32 %x1, .reg .u32 %x2, .reg .u32 %x3,
    .reg .u32 %y0, .reg .u32 %y1, .reg .u32 %y2, .reg .u32 %y3
) {
    .reg .u64 %a<7>, %w;
    .reg .u32 %l<7>, %h<7>, %q<4>, %zero;
    .reg .pred %p;
    mov.u32 %zero, 0;
    mul.wide.u32 %a0, %x0, %y0;
    mul.wide.u32 %a1, %x1, %y0;
    mul.wide.u32 %a2, %x2, %y0;
    mul.wide.u32 %a3, %x3, %y0;

    mad.wide.u32 %a1, %x0, %y1, %a1;
    mad.wide.u32 %a2, %x1, %y1, %a2;
    mad.wide.u32 %a3, %x2, %y1, %a3;
    mul.wide.u32 %a4, %x3, %y1;

    mad.wide.u32 %a2, %x0, %y2, %a2;
    mad.wide.u32 %a3, %x1, %y2, %a3;
    mad.wide.u32 %a4, %x2, %y2, %a4;
    mul.wide.u32 %a5, %x3, %y2;

    mad.wide.u32 %a3, %x0, %y3, %a3;
    mad.wide.u32 %a4, %x1, %y3, %a4;
    mad.wide.u32 %a5, %x2, %y3, %a5;
    mul.wide.u32 %a6, %x3, %y3;

    mov.b64 {%l4, %h4}, %a4;
    mad.wide.u32 %a0, %l4, 3, %a0;
    mad.wide.u32 %a0, %h4, 0x05fffffa, %a0;
    mov.b64 {%l5, %h5}, %a5;
    mad.wide.u32 %a1, %l5, 3, %a1;
    mad.wide.u32 %a1, %h5, 0x05fffffa, %a1;
    mov.b64 {%l6, %h6}, %a6;
    mad.wide.u32 %a2, %l6, 3, %a2;
    mad.wide.u32 %a2, %h6, 0x05fffffa, %a2;

    mov.b64 {%l0, %h0}, %a0; mov.b64 %w, {%l0, %zero}; mad.wide.u32 %a0, %h0, 0x01fffffe, %w;
    mov.b64 {%l1, %h1}, %a1; mov.b64 %w, {%l1, %zero}; mad.wide.u32 %a1, %h1, 0x01fffffe, %w;
    mov.b64 {%l2, %h2}, %a2; mov.b64 %w, {%l2, %zero}; mad.wide.u32 %a2, %h2, 0x01fffffe, %w;
    mov.b64 {%l3, %h3}, %a3; mov.b64 %w, {%l3, %zero}; mad.wide.u32 %a3, %h3, 0x01fffffe, %w;

    mov.b64 {%l0, %h0}, %a0;
    mov.b64 {%l1, %h1}, %a1;
    mov.b64 {%l2, %h2}, %a2;
    mov.b64 {%l3, %h3}, %a3;

    mul.lo.u32 %q0, %l0, 0x7effffff;
    mul.lo.u32 %q1, %l1, 0x7effffff;
    mul.lo.u32 %q2, %l2, 0x7effffff;
    mul.lo.u32 %q3, %l3, 0x7effffff;

    mad.wide.u32 %a0, %q0, 0x7f000001, %a0;
    mad.wide.u32 %a1, %q1, 0x7f000001, %a1;
    mad.wide.u32 %a2, %q2, 0x7f000001, %a2;
    mad.wide.u32 %a3, %q3, 0x7f000001, %a3;

    mov.b64 {%l0, %o0}, %a0;
    mov.b64 {%l1, %o1}, %a1;
    mov.b64 {%l2, %o2}, %a2;
    mov.b64 {%l3, %o3}, %a3;

    setp.ge.u32 %p, %o0, 0x7f000001; @%p sub.u32 %o0, %o0, 0x7f000001;
    setp.ge.u32 %p, %o1, 0x7f000001; @%p sub.u32 %o1, %o1, 0x7f000001;
    setp.ge.u32 %p, %o2, 0x7f000001; @%p sub.u32 %o2, %o2, 0x7f000001;
    setp.ge.u32 %p, %o3, 0x7f000001; @%p sub.u32 %o3, %o3, 0x7f000001;
    ret;
}
"#;

const PTX_EXT_SQ: &str = r#"
.func (.reg .u32 %o0, .reg .u32 %o1, .reg .u32 %o2, .reg .u32 %o3) _ext_sq(
    .reg .u32 %x0, .reg .u32 %x1, .reg .u32 %x2, .reg .u32 %x3
) {
    .reg .u64 %a<7>, %w;
    .reg .u32 %l<7>, %h<7>, %q<4>, %x0_2, %x1_2, %x2_2, %zero;
    .reg .pred %p;
    mov.u32 %zero, 0;
    add.u32 %x0_2, %x0, %x0;
    add.u32 %x1_2, %x1, %x1;
    add.u32 %x2_2, %x2, %x2;

    mul.wide.u32 %a0, %x0, %x0;
    mul.wide.u32 %a1, %x0_2, %x1;
    mul.wide.u32 %a2, %x0_2, %x2;
    mad.wide.u32 %a2, %x1, %x1, %a2;
    mul.wide.u32 %a3, %x0_2, %x3;
    mad.wide.u32 %a3, %x1_2, %x2, %a3;
    mul.wide.u32 %a4, %x1_2, %x3;
    mad.wide.u32 %a4, %x2, %x2, %a4;
    mul.wide.u32 %a5, %x2_2, %x3;
    mul.wide.u32 %a6, %x3, %x3;

    mov.b64 {%l4, %h4}, %a4;
    mad.wide.u32 %a0, %l4, 3, %a0;
    mad.wide.u32 %a0, %h4, 0x05fffffa, %a0;
    mov.b64 {%l5, %h5}, %a5;
    mad.wide.u32 %a1, %l5, 3, %a1;
    mad.wide.u32 %a1, %h5, 0x05fffffa, %a1;
    mov.b64 {%l6, %h6}, %a6;
    mad.wide.u32 %a2, %l6, 3, %a2;
    mad.wide.u32 %a2, %h6, 0x05fffffa, %a2;

    mov.b64 {%l0, %h0}, %a0; mov.b64 %w, {%l0, %zero}; mad.wide.u32 %a0, %h0, 0x01fffffe, %w;
    mov.b64 {%l1, %h1}, %a1; mov.b64 %w, {%l1, %zero}; mad.wide.u32 %a1, %h1, 0x01fffffe, %w;
    mov.b64 {%l2, %h2}, %a2; mov.b64 %w, {%l2, %zero}; mad.wide.u32 %a2, %h2, 0x01fffffe, %w;
    mov.b64 {%l3, %h3}, %a3; mov.b64 %w, {%l3, %zero}; mad.wide.u32 %a3, %h3, 0x01fffffe, %w;

    mov.b64 {%l0, %h0}, %a0;
    mov.b64 {%l1, %h1}, %a1;
    mov.b64 {%l2, %h2}, %a2;
    mov.b64 {%l3, %h3}, %a3;

    mul.lo.u32 %q0, %l0, 0x7effffff;
    mul.lo.u32 %q1, %l1, 0x7effffff;
    mul.lo.u32 %q2, %l2, 0x7effffff;
    mul.lo.u32 %q3, %l3, 0x7effffff;

    mad.wide.u32 %a0, %q0, 0x7f000001, %a0;
    mad.wide.u32 %a1, %q1, 0x7f000001, %a1;
    mad.wide.u32 %a2, %q2, 0x7f000001, %a2;
    mad.wide.u32 %a3, %q3, 0x7f000001, %a3;

    mov.b64 {%l0, %o0}, %a0;
    mov.b64 {%l1, %o1}, %a1;
    mov.b64 {%l2, %o2}, %a2;
    mov.b64 {%l3, %o3}, %a3;

    setp.ge.u32 %p, %o0, 0x7f000001; @%p sub.u32 %o0, %o0, 0x7f000001;
    setp.ge.u32 %p, %o1, 0x7f000001; @%p sub.u32 %o1, %o1, 0x7f000001;
    setp.ge.u32 %p, %o2, 0x7f000001; @%p sub.u32 %o2, %o2, 0x7f000001;
    setp.ge.u32 %p, %o3, 0x7f000001; @%p sub.u32 %o3, %o3, 0x7f000001;
    ret;
}
"#;

const PTX_EXT_MUL_BASE: &str = r#"
.func (.reg .u32 %o0, .reg .u32 %o1, .reg .u32 %o2, .reg .u32 %o3) _ext_mul_base(
    .reg .u32 %x0, .reg .u32 %x1, .reg .u32 %x2, .reg .u32 %x3,
    .reg .u32 %s
) {
    .reg .u32 %tl, %th, %red;
    .reg .pred %p;

    mul.lo.u32 %tl, %x0, %s; mul.hi.u32 %th, %x0, %s;
    mul.lo.u32 %red, %tl, 0x7effffff;
    mad.lo.cc.u32 %tl, %red, 0x7f000001, %tl; madc.hi.u32 %o0, %red, 0x7f000001, %th;
    setp.ge.u32 %p, %o0, 0x7f000001; @%p sub.u32 %o0, %o0, 0x7f000001;

    mul.lo.u32 %tl, %x1, %s; mul.hi.u32 %th, %x1, %s;
    mul.lo.u32 %red, %tl, 0x7effffff;
    mad.lo.cc.u32 %tl, %red, 0x7f000001, %tl; madc.hi.u32 %o1, %red, 0x7f000001, %th;
    setp.ge.u32 %p, %o1, 0x7f000001; @%p sub.u32 %o1, %o1, 0x7f000001;

    mul.lo.u32 %tl, %x2, %s; mul.hi.u32 %th, %x2, %s;
    mul.lo.u32 %red, %tl, 0x7effffff;
    mad.lo.cc.u32 %tl, %red, 0x7f000001, %tl; madc.hi.u32 %o2, %red, 0x7f000001, %th;
    setp.ge.u32 %p, %o2, 0x7f000001; @%p sub.u32 %o2, %o2, 0x7f000001;

    mul.lo.u32 %tl, %x3, %s; mul.hi.u32 %th, %x3, %s;
    mul.lo.u32 %red, %tl, 0x7effffff;
    mad.lo.cc.u32 %tl, %red, 0x7f000001, %tl; madc.hi.u32 %o3, %red, 0x7f000001, %th;
    setp.ge.u32 %p, %o3, 0x7f000001; @%p sub.u32 %o3, %o3, 0x7f000001;
    ret;
}
"#;

const PTX_LOAD_LEAF_EXT: &str = r#"
.func (.reg .u32 %o0, .reg .u32 %o1, .reg .u32 %o2, .reg .u32 %o3) _load_leaf_ext(
    .reg .u64 %ptr,
    .reg .u32 %e
) {
    .reg .u32 %b<4>, %d<4>;
    .reg .pred %p0, %p2, %pc;
    ld.global.v4.u32 {%o0, %o1, %o2, %o3}, [%ptr];
    setp.eq.u32 %p0, %e, 0;
    @%p0 ret;
    ld.global.v4.u32 {%b0, %b1, %b2, %b3}, [%ptr + 16];

    setp.lt.u32 %pc, %b0, %o0; sub.u32 %d0, %b0, %o0; @%pc add.u32 %d0, %d0, 0x7f000001;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    add.u32 %o0, %o0, %d0; setp.ge.u32 %pc, %o0, 0x7f000001; @%pc sub.u32 %o0, %o0, 0x7f000001;

    setp.lt.u32 %pc, %b1, %o1; sub.u32 %d1, %b1, %o1; @%pc add.u32 %d1, %d1, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
    add.u32 %o1, %o1, %d1; setp.ge.u32 %pc, %o1, 0x7f000001; @%pc sub.u32 %o1, %o1, 0x7f000001;

    setp.lt.u32 %pc, %b2, %o2; sub.u32 %d2, %b2, %o2; @%pc add.u32 %d2, %d2, 0x7f000001;
    add.u32 %d2, %d2, %d2; setp.ge.u32 %pc, %d2, 0x7f000001; @%pc sub.u32 %d2, %d2, 0x7f000001;
    add.u32 %o2, %o2, %d2; setp.ge.u32 %pc, %o2, 0x7f000001; @%pc sub.u32 %o2, %o2, 0x7f000001;

    setp.lt.u32 %pc, %b3, %o3; sub.u32 %d3, %b3, %o3; @%pc add.u32 %d3, %d3, 0x7f000001;
    add.u32 %d3, %d3, %d3; setp.ge.u32 %pc, %d3, 0x7f000001; @%pc sub.u32 %d3, %d3, 0x7f000001;
    add.u32 %o3, %o3, %d3; setp.ge.u32 %pc, %o3, 0x7f000001; @%pc sub.u32 %o3, %o3, 0x7f000001;

    setp.eq.u32 %p2, %e, 2;
    @!%p2 ret;
    add.u32 %o0, %o0, %d0; setp.ge.u32 %pc, %o0, 0x7f000001; @%pc sub.u32 %o0, %o0, 0x7f000001;
    add.u32 %o1, %o1, %d1; setp.ge.u32 %pc, %o1, 0x7f000001; @%pc sub.u32 %o1, %o1, 0x7f000001;
    add.u32 %o2, %o2, %d2; setp.ge.u32 %pc, %o2, 0x7f000001; @%pc sub.u32 %o2, %o2, 0x7f000001;
    add.u32 %o3, %o3, %d3; setp.ge.u32 %pc, %o3, 0x7f000001; @%pc sub.u32 %o3, %o3, 0x7f000001;
    ret;
}
"#;

const PTX_LOAD_LEAF_BIV4: &str = r#"
.func (.reg .u32 %o0, .reg .u32 %o1, .reg .u32 %o2, .reg .u32 %o3) _load_leaf_biv4(
    .reg .u64 %ptr,
    .reg .u32 %full_quad,
    .reg .u32 %pass
) {
    .reg .u32 %r00, %r01, %r10, %r11, %d0, %d1, %p0, %p1, %dp;
    .reg .pred %pf, %pp, %pc;
    ld.global.v2.u32 {%r00, %r01}, [%ptr];
    mov.u32 %r10, 0;
    mov.u32 %r11, 0;
    setp.ne.u32 %pf, %full_quad, 0;
    @%pf ld.global.v2.u32 {%r10, %r11}, [%ptr + 8];

    setp.eq.u32 %pp, %pass, 0;
    @!%pp bra B4_P1;
    setp.lt.u32 %pc, %r01, %r00; sub.u32 %d0, %r01, %r00; @%pc add.u32 %d0, %d0, 0x7f000001;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    add.u32 %o0, %r00, %d0; setp.ge.u32 %pc, %o0, 0x7f000001; @%pc sub.u32 %o0, %o0, 0x7f000001;
    add.u32 %o1, %o0, %d0; setp.ge.u32 %pc, %o1, 0x7f000001; @%pc sub.u32 %o1, %o1, 0x7f000001;
    setp.lt.u32 %pc, %r11, %r10; sub.u32 %d1, %r11, %r10; @%pc add.u32 %d1, %d1, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
    add.u32 %o2, %r10, %d1; setp.ge.u32 %pc, %o2, 0x7f000001; @%pc sub.u32 %o2, %o2, 0x7f000001;
    add.u32 %o3, %o2, %d1; setp.ge.u32 %pc, %o3, 0x7f000001; @%pc sub.u32 %o3, %o3, 0x7f000001;
    ret;

B4_P1:
    setp.eq.u32 %pp, %pass, 1;
    @!%pp bra B4_P2;
    setp.lt.u32 %pc, %r10, %r00; sub.u32 %d0, %r10, %r00; @%pc add.u32 %d0, %d0, 0x7f000001;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    add.u32 %p0, %r00, %d0; setp.ge.u32 %pc, %p0, 0x7f000001; @%pc sub.u32 %p0, %p0, 0x7f000001;
    setp.lt.u32 %pc, %r11, %r01; sub.u32 %d1, %r11, %r01; @%pc add.u32 %d1, %d1, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
    add.u32 %p1, %r01, %d1; setp.ge.u32 %pc, %p1, 0x7f000001; @%pc sub.u32 %p1, %p1, 0x7f000001;
    setp.lt.u32 %pc, %p1, %p0; sub.u32 %dp, %p1, %p0; @%pc add.u32 %dp, %dp, 0x7f000001;
    add.u32 %dp, %dp, %dp; setp.ge.u32 %pc, %dp, 0x7f000001; @%pc sub.u32 %dp, %dp, 0x7f000001;
    mov.u32 %o0, %p0;
    mov.u32 %o1, %p1;
    add.u32 %o2, %p0, %dp; setp.ge.u32 %pc, %o2, 0x7f000001; @%pc sub.u32 %o2, %o2, 0x7f000001;
    add.u32 %o3, %o2, %dp; setp.ge.u32 %pc, %o3, 0x7f000001; @%pc sub.u32 %o3, %o3, 0x7f000001;
    ret;

B4_P2:
    setp.lt.u32 %pc, %r10, %r00; sub.u32 %d0, %r10, %r00; @%pc add.u32 %d0, %d0, 0x7f000001;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    add.u32 %p0, %r00, %d0; setp.ge.u32 %pc, %p0, 0x7f000001; @%pc sub.u32 %p0, %p0, 0x7f000001;
    setp.lt.u32 %pc, %r11, %r01; sub.u32 %d1, %r11, %r01; @%pc add.u32 %d1, %d1, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
    add.u32 %p1, %r01, %d1; setp.ge.u32 %pc, %p1, 0x7f000001; @%pc sub.u32 %p1, %p1, 0x7f000001;
    setp.lt.u32 %pc, %p1, %p0; sub.u32 %dp, %p1, %p0; @%pc add.u32 %dp, %dp, 0x7f000001;
    add.u32 %dp, %dp, %dp; setp.ge.u32 %pc, %dp, 0x7f000001; @%pc sub.u32 %dp, %dp, 0x7f000001;
    mov.u32 %o0, %p0;
    mov.u32 %o1, %p1;
    add.u32 %o2, %p0, %dp; setp.ge.u32 %pc, %o2, 0x7f000001; @%pc sub.u32 %o2, %o2, 0x7f000001;
    add.u32 %o3, %o2, %dp; setp.ge.u32 %pc, %o3, 0x7f000001; @%pc sub.u32 %o3, %o3, 0x7f000001;
    ret;
}
"#;

const PTX_LOAD_LEAF_BIV2: &str = r#"
.func (.reg .u32 %o0, .reg .u32 %o1) _load_leaf_biv2(
    .reg .u64 %ptr,
    .reg .u32 %full_quad,
    .reg .u32 %pass
) {
    .reg .u32 %r00, %r01, %r10, %r11, %d0, %d1, %p0, %p1, %dp;
    .reg .pred %pf, %pp, %pc;
    setp.ne.u32 %pf, %full_quad, 0;

    setp.eq.u32 %pp, %pass, 0;
    @!%pp bra B2_P1;
    ld.global.v2.u32 {%r00, %r01}, [%ptr];
    setp.lt.u32 %pc, %r01, %r00; sub.u32 %d0, %r01, %r00; @%pc add.u32 %d0, %d0, 0x7f000001;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    add.u32 %o0, %r00, %d0; setp.ge.u32 %pc, %o0, 0x7f000001; @%pc sub.u32 %o0, %o0, 0x7f000001;
    add.u32 %o1, %o0, %d0; setp.ge.u32 %pc, %o1, 0x7f000001; @%pc sub.u32 %o1, %o1, 0x7f000001;
    ret;

B2_P1:
    setp.eq.u32 %pp, %pass, 1;
    @!%pp bra B2_P2345;
    mov.u32 %r10, 0;
    mov.u32 %r11, 0;
    @%pf ld.global.v2.u32 {%r10, %r11}, [%ptr + 8];
    setp.lt.u32 %pc, %r11, %r10; sub.u32 %d1, %r11, %r10; @%pc add.u32 %d1, %d1, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
    add.u32 %o0, %r10, %d1; setp.ge.u32 %pc, %o0, 0x7f000001; @%pc sub.u32 %o0, %o0, 0x7f000001;
    add.u32 %o1, %o0, %d1; setp.ge.u32 %pc, %o1, 0x7f000001; @%pc sub.u32 %o1, %o1, 0x7f000001;
    ret;

B2_P2345:
    ld.global.v2.u32 {%r00, %r01}, [%ptr];
    mov.u32 %r10, 0;
    mov.u32 %r11, 0;
    @%pf ld.global.v2.u32 {%r10, %r11}, [%ptr + 8];
    setp.lt.u32 %pc, %r10, %r00; sub.u32 %d0, %r10, %r00; @%pc add.u32 %d0, %d0, 0x7f000001;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    setp.lt.u32 %pc, %r11, %r01; sub.u32 %d1, %r11, %r01; @%pc add.u32 %d1, %d1, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
    setp.ge.u32 %pp, %pass, 4;
    @!%pp bra B2_HAVE_D;
    add.u32 %d0, %d0, %d0; setp.ge.u32 %pc, %d0, 0x7f000001; @%pc sub.u32 %d0, %d0, 0x7f000001;
    add.u32 %d1, %d1, %d1; setp.ge.u32 %pc, %d1, 0x7f000001; @%pc sub.u32 %d1, %d1, 0x7f000001;
B2_HAVE_D:
    add.u32 %p0, %r00, %d0; setp.ge.u32 %pc, %p0, 0x7f000001; @%pc sub.u32 %p0, %p0, 0x7f000001;
    add.u32 %p1, %r01, %d1; setp.ge.u32 %pc, %p1, 0x7f000001; @%pc sub.u32 %p1, %p1, 0x7f000001;
    and.b32 %d0, %pass, 1;
    setp.ne.u32 %pp, %d0, 0;
    @%pp bra B2_Y24;
    mov.u32 %o0, %p0;
    mov.u32 %o1, %p1;
    ret;
B2_Y24:
    setp.lt.u32 %pc, %p1, %p0; sub.u32 %dp, %p1, %p0; @%pc add.u32 %dp, %dp, 0x7f000001;
    add.u32 %dp, %dp, %dp; setp.ge.u32 %pc, %dp, 0x7f000001; @%pc sub.u32 %dp, %dp, 0x7f000001;
    add.u32 %o0, %p0, %dp; setp.ge.u32 %pc, %o0, 0x7f000001; @%pc sub.u32 %o0, %o0, 0x7f000001;
    add.u32 %o1, %o0, %dp; setp.ge.u32 %pc, %o1, 0x7f000001; @%pc sub.u32 %o1, %o1, 0x7f000001;
    ret;
}
"#;

fn emit_kb_add(out: &mut String, dst: &str, a: &str, b: &str) {
    let _ = writeln!(
        out,
        "    add.u32 {dst}, {a}, {b}; setp.ge.u32 %pc, {dst}, 0x7f000001; @%pc sub.u32 {dst}, {dst}, 0x7f000001;"
    );
}

fn emit_kb_sub(out: &mut String, dst: &str, a: &str, b: &str) {
    let _ = writeln!(
        out,
        "    setp.lt.u32 %pc, {a}, {b}; sub.u32 {dst}, {a}, {b}; @%pc add.u32 {dst}, {dst}, 0x7f000001;"
    );
}

fn emit_kb_neg(out: &mut String, dst: &str, a: &str) {
    let _ = writeln!(
        out,
        "    setp.ne.u32 %pc, {a}, 0; sub.u32 %t0, 0x7f000001, {a}; selp.u32 {dst}, %t0, 0, %pc;"
    );
}

fn emit_kb_mul(out: &mut String, dst: &str, a: &str, b: &str) {
    let _ = writeln!(
        out,
        "    mul.lo.u32 %t0, {a}, {b}; mul.hi.u32 %t1, {a}, {b}; mul.lo.u32 %t2, %t0, 0x7effffff; mad.lo.cc.u32 %t0, %t2, 0x7f000001, %t0; madc.hi.u32 {dst}, %t2, 0x7f000001, %t1; setp.ge.u32 %pc, {dst}, 0x7f000001; @%pc sub.u32 {dst}, {dst}, 0x7f000001;"
    );
}

fn emit_kb_mul_const(out: &mut String, dst: &str, a: &str, c: Felt) {
    if c == Felt::zero() {
        let _ = writeln!(out, "    mov.u32 {dst}, 0;");
    } else if c == Felt::one() {
        if dst != a {
            let _ = writeln!(out, "    mov.u32 {dst}, {a};");
        }
    } else if c == -Felt::one() {
        emit_kb_neg(out, dst, a);
    } else if c == Felt::from_canonical_u32(2) {
        emit_kb_add(out, dst, a, a);
    } else if c == Felt::from_canonical_u32(3) {
        emit_kb_add(out, "%t3", a, a);
        emit_kb_add(out, dst, "%t3", a);
    } else if c == Felt::from_canonical_u32(4) {
        emit_kb_add(out, "%t3", a, a);
        emit_kb_add(out, dst, "%t3", "%t3");
    } else if c == Felt::from_canonical_u32(8) {
        emit_kb_add(out, "%t3", a, a);
        emit_kb_add(out, "%t3", "%t3", "%t3");
        emit_kb_add(out, dst, "%t3", "%t3");
    } else if c == -Felt::from_canonical_u32(2) {
        emit_kb_add(out, "%t3", a, a);
        emit_kb_neg(out, dst, "%t3");
    } else {
        let bits = felt_bits(c);
        let _ = writeln!(out, "    mov.u32 %tc, 0x{bits:08x};");
        emit_kb_mul(out, dst, a, "%tc");
    }
}

fn emit_ext_add(out: &mut String, d: &str, a: &str, b: &str) {
    for k in 0..4 {
        emit_kb_add(out, &format!("{d}_{k}"), &format!("{a}_{k}"), &format!("{b}_{k}"));
    }
}

fn emit_ext_sub(out: &mut String, d: &str, a: &str, b: &str) {
    for k in 0..4 {
        emit_kb_sub(out, &format!("{d}_{k}"), &format!("{a}_{k}"), &format!("{b}_{k}"));
    }
}

fn emit_ext_neg(out: &mut String, d: &str, a: &str) {
    for k in 0..4 {
        emit_kb_neg(out, &format!("{d}_{k}"), &format!("{a}_{k}"));
    }
}

fn emit_ext_mul_const(out: &mut String, d: &str, a: &str, c: Felt) {
    if c == Felt::zero() {
        for k in 0..4 {
            let _ = writeln!(out, "    mov.u32 {d}_{k}, 0;");
        }
    } else if c == Felt::one() {
        if d != a {
            for k in 0..4 {
                let _ = writeln!(out, "    mov.u32 {d}_{k}, {a}_{k};");
            }
        }
    } else if c == -Felt::one() {
        emit_ext_neg(out, d, a);
    } else if c == Felt::from_canonical_u32(2) {
        emit_ext_add(out, d, a, a);
    } else if c == Felt::from_canonical_u32(3) {
        for k in 0..4 {
            emit_kb_add(out, "%t3", &format!("{a}_{k}"), &format!("{a}_{k}"));
            emit_kb_add(out, &format!("{d}_{k}"), "%t3", &format!("{a}_{k}"));
        }
    } else if c == Felt::from_canonical_u32(4) {
        for k in 0..4 {
            emit_kb_add(out, "%t3", &format!("{a}_{k}"), &format!("{a}_{k}"));
            emit_kb_add(out, &format!("{d}_{k}"), "%t3", "%t3");
        }
    } else if c == Felt::from_canonical_u32(8) {
        for k in 0..4 {
            emit_kb_add(out, "%t3", &format!("{a}_{k}"), &format!("{a}_{k}"));
            emit_kb_add(out, "%t3", "%t3", "%t3");
            emit_kb_add(out, &format!("{d}_{k}"), "%t3", "%t3");
        }
    } else if c == -Felt::from_canonical_u32(2) {
        for k in 0..4 {
            emit_kb_add(out, "%t3", &format!("{a}_{k}"), &format!("{a}_{k}"));
            emit_kb_neg(out, &format!("{d}_{k}"), "%t3");
        }
    } else {
        let bits = felt_bits(c);
        let _ = writeln!(
            out,
            "    mov.u32 %tc, 0x{bits:08x}; call ({d}_0, {d}_1, {d}_2, {d}_3), _ext_mul_base, ({a}_0, {a}_1, {a}_2, {a}_3, %tc);"
        );
    }
}

fn emit_warp_reduce_ext(out: &mut String, r: &str) {
    for delta in [16u32, 8, 4, 2, 1] {
        for k in 0..4 {
            let _ =
                writeln!(out, "    shfl.sync.bfly.b32 %t{k}, {r}_{k}, {delta}, 0x1f, 0xffffffff;");
            emit_kb_add(out, &format!("{r}_{k}"), &format!("{r}_{k}"), &format!("%t{k}"));
        }
    }
}

fn emit_uber_biv_ptx(chunks: &[BucketChunkSpec<'_>], bucket_max_reg: u16) -> String {
    let width: usize = if bucket_max_reg <= 40 { 4 } else { 2 };
    let num_passes: usize = 12 / width;

    let mut out = String::with_capacity(64 * 1024);
    out.push_str(PTX_HEADER);
    out.push_str(PTX_EXT_MUL);
    out.push_str(PTX_EXT_MUL_BASE);
    if width == 4 {
        out.push_str(PTX_LOAD_LEAF_BIV4);
    } else {
        out.push_str(PTX_LOAD_LEAF_BIV2);
    }

    let _ = writeln!(
        out,
        r#"
.visible .entry zc_biv_uber(
    .param .u64 p_dispatch,
    .param .u64 p_chip_layouts,
    .param .u64 p_trace_data,
    .param .u64 p_public_values,
    .param .u64 p_powers_of_alpha,
    .param .u64 p_partial_lagrange,
    .param .u64 p_powers_of_lambda,
    .param .u64 p_partials,
    .param .u32 p_quad_limit
) {{
    .shared .align 16 .b8 smem[1536];
    .reg .u64 %dispatch, %chip_layouts, %trace_data, %public_values, %powers_of_alpha;
    .reg .u64 %partial_lagrange, %powers_of_lambda, %partials;
    .reg .u64 %lay_ptr, %main_ptr, %prep_ptr, %off64, %ptr, %sbase, %saddr;
    .reg .u32 %local_cid, %chip_idx, %row_offset, %n_rows, %alpha_off, %quad_limit;
    .reg .u32 %r_tid, %r_ntid, %ctaid_x, %warp_id, %lane, %nwarps;
    .reg .u32 %height, %quad_end, %quad_idx, %pass, %full_quad;
    .reg .u32 %t<4>, %tc, %al_0, %al_1, %al_2, %al_3, %m_0, %m_1, %m_2, %m_3;
    .reg .u32 %eq_0, %eq_1, %eq_2, %eq_3, %lam_0, %lam_1, %lam_2, %lam_3;
    .reg .u32 %widx, %soff, %slot;
    .reg .pred %pc, %ploop, %ppass, %pcond;"#
    );

    for l in 0..width {
        let _ = writeln!(
            out,
            "    .reg .u32 %ta{l}_0, %ta{l}_1, %ta{l}_2, %ta{l}_3, %acc{l}_0, %acc{l}_1, %acc{l}_2, %acc{l}_3;"
        );
    }
    if bucket_max_reg > 0 {
        for l in 0..width {
            let _ = writeln!(out, "    .reg .u32 %v{l}_<{bucket_max_reg}>;");
        }
    }

    let _ = writeln!(
        out,
        r#"
    ld.param.u64 %dispatch, [p_dispatch];
    ld.param.u64 %chip_layouts, [p_chip_layouts];
    ld.param.u64 %trace_data, [p_trace_data];
    ld.param.u64 %public_values, [p_public_values];
    ld.param.u64 %powers_of_alpha, [p_powers_of_alpha];
    ld.param.u64 %partial_lagrange, [p_partial_lagrange];
    ld.param.u64 %powers_of_lambda, [p_powers_of_lambda];
    ld.param.u64 %partials, [p_partials];
    ld.param.u32 %quad_limit, [p_quad_limit];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %ctaid_x, %ctaid.x;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %nwarps, %r_ntid, 5;
    mov.u64 %sbase, smem;

    mul.wide.u32 %off64, %ctaid_x, 20;
    add.u64 %ptr, %dispatch, %off64;
    ld.global.nc.u32 %local_cid, [%ptr + 0];
    ld.global.nc.u32 %chip_idx, [%ptr + 4];
    ld.global.nc.u32 %row_offset, [%ptr + 8];
    ld.global.nc.u32 %n_rows, [%ptr + 12];
    ld.global.nc.u32 %alpha_off, [%ptr + 16];

    mul.wide.u32 %off64, %alpha_off, 16;
    add.u64 %powers_of_alpha, %powers_of_alpha, %off64;

    mul.wide.u32 %off64, %chip_idx, 24;
    add.u64 %lay_ptr, %chip_layouts, %off64;
    ld.global.nc.u64 %main_ptr, [%lay_ptr + 0];
    ld.global.nc.u64 %prep_ptr, [%lay_ptr + 8];
    ld.global.nc.u32 %height, [%lay_ptr + 16];

    add.u32 %quad_end, %row_offset, %n_rows;
    min.u32 %quad_end, %quad_end, %quad_limit;

    mov.u32 %pass, 0;
L_PASS_HEAD:"#
    );

    for l in 0..width {
        let _ = writeln!(
            out,
            "    mov.u32 %ta{l}_0, 0; mov.u32 %ta{l}_1, 0; mov.u32 %ta{l}_2, 0; mov.u32 %ta{l}_3, 0;"
        );
    }
    let _ = writeln!(out, "    add.u32 %quad_idx, %row_offset, %r_tid;");

    if chunks.len() > 1 {
        for k in 0..chunks.len() {
            let _ = writeln!(out, "    setp.eq.u32 %pcond, %local_cid, {k}; @%pcond bra L_C{k};");
        }
        let _ = writeln!(out, "    bra L_PASS_REDUCE;");
    }

    for (k, spec) in chunks.iter().enumerate() {
        let bc = spec.bc;
        let _ = writeln!(
            out,
            r#"L_C{k}:
L_QUAD_HEAD_{k}:
    setp.lt.u32 %ploop, %quad_idx, %quad_end;
    @!%ploop bra L_PASS_REDUCE;
    shl.b32 %t0, %quad_idx, 2;
    or.b32 %t0, %t0, 3;
    setp.lt.u32 %pc, %t0, %height;
    selp.u32 %full_quad, 1, 0, %pc;"#
        );
        for l in 0..width {
            let _ = writeln!(
                out,
                "    mov.u32 %acc{l}_0, 0; mov.u32 %acc{l}_1, 0; mov.u32 %acc{l}_2, 0; mov.u32 %acc{l}_3, 0;"
            );
        }

        for instr in &bc.instrs {
            let op = instr.opcode;
            let dst_r = instr.out;
            let a_r = instr.a;
            let b_r = instr.b;
            match op {
                x if x == BcOp::LoadLeaf as u8 => {
                    let leaf = bc.leaves[a_r as usize];
                    let base_reg = if leaf.source == LEAF_SOURCE_MAIN_LOCAL {
                        "%main_ptr"
                    } else {
                        "%prep_ptr"
                    };
                    let _ = writeln!(
                        out,
                        "    mul.wide.u32 %off64, %height, {}; add.u64 %off64, {base_reg}, %off64; cvt.u64.u32 %ptr, %quad_idx; shl.b64 %ptr, %ptr, 2; add.u64 %off64, %off64, %ptr; shl.b64 %off64, %off64, 2; add.u64 %ptr, %trace_data, %off64;",
                        leaf.col
                    );
                    if width == 4 {
                        let _ = writeln!(
                            out,
                            "    call (%v0_{dst_r}, %v1_{dst_r}, %v2_{dst_r}, %v3_{dst_r}), _load_leaf_biv4, (%ptr, %full_quad, %pass);"
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "    call (%v0_{dst_r}, %v1_{dst_r}), _load_leaf_biv2, (%ptr, %full_quad, %pass);"
                        );
                    }
                }
                x if x == BcOp::LoadConst as u8 => {
                    let bits = felt_bits(bc.consts[a_r as usize]);
                    for l in 0..width {
                        let _ = writeln!(out, "    mov.u32 %v{l}_{dst_r}, 0x{bits:08x};");
                    }
                }
                x if x == BcOp::LoadPublic as u8 => {
                    let pv_off = bc.publics[a_r as usize] as usize * 4;
                    let _ = writeln!(out, "    ld.global.nc.u32 %t0, [%public_values + {pv_off}];");
                    for l in 0..width {
                        let _ = writeln!(out, "    mov.u32 %v{l}_{dst_r}, %t0;");
                    }
                }
                x if x == BcOp::AddF as u8 => {
                    for l in 0..width {
                        emit_kb_add(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            &format!("%v{l}_{a_r}"),
                            &format!("%v{l}_{b_r}"),
                        );
                    }
                }
                x if x == BcOp::SubF as u8 => {
                    for l in 0..width {
                        emit_kb_sub(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            &format!("%v{l}_{a_r}"),
                            &format!("%v{l}_{b_r}"),
                        );
                    }
                }
                x if x == BcOp::MulF as u8 => {
                    for l in 0..width {
                        emit_kb_mul(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            &format!("%v{l}_{a_r}"),
                            &format!("%v{l}_{b_r}"),
                        );
                    }
                }
                x if x == BcOp::NegF as u8 => {
                    for l in 0..width {
                        emit_kb_neg(&mut out, &format!("%v{l}_{dst_r}"), &format!("%v{l}_{a_r}"));
                    }
                }
                x if x == BcOp::MulConst as u8 => {
                    let c = bc.consts[b_r as usize];
                    for l in 0..width {
                        emit_kb_mul_const(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            &format!("%v{l}_{a_r}"),
                            c,
                        );
                    }
                }
                x if x == BcOp::Assert as u8 => {
                    let alpha_idx = ((dst_r as u32) << 16) | (b_r as u32);
                    let off = alpha_idx as u64 * 16;
                    let _ = writeln!(
                        out,
                        "    ld.global.nc.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%powers_of_alpha + {off}];"
                    );
                    for l in 0..width {
                        let _ = writeln!(
                            out,
                            "    call (%m_0, %m_1, %m_2, %m_3), _ext_mul_base, (%al_0, %al_1, %al_2, %al_3, %v{l}_{a_r});"
                        );
                        emit_ext_add(&mut out, &format!("%acc{l}"), &format!("%acc{l}"), "%m");
                    }
                }
                x if x == BcOp::AddConst as u8 => {
                    let bits = felt_bits(bc.consts[b_r as usize]);
                    let _ = writeln!(out, "    mov.u32 %tc, 0x{bits:08x};");
                    for l in 0..width {
                        emit_kb_add(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            &format!("%v{l}_{a_r}"),
                            "%tc",
                        );
                    }
                }
                x if x == BcOp::SubConst as u8 => {
                    let bits = felt_bits(bc.consts[b_r as usize]);
                    let _ = writeln!(out, "    mov.u32 %tc, 0x{bits:08x};");
                    for l in 0..width {
                        emit_kb_sub(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            &format!("%v{l}_{a_r}"),
                            "%tc",
                        );
                    }
                }
                x if x == BcOp::ConstSub as u8 => {
                    let bits = felt_bits(bc.consts[b_r as usize]);
                    let _ = writeln!(out, "    mov.u32 %tc, 0x{bits:08x};");
                    for l in 0..width {
                        emit_kb_sub(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            "%tc",
                            &format!("%v{l}_{a_r}"),
                        );
                    }
                }
                x if x == BcOp::Square as u8 => {
                    for l in 0..width {
                        emit_kb_mul(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            &format!("%v{l}_{a_r}"),
                            &format!("%v{l}_{a_r}"),
                        );
                    }
                }
                x if x == BcOp::Cube as u8 => {
                    for l in 0..width {
                        emit_kb_mul(
                            &mut out,
                            "%t3",
                            &format!("%v{l}_{a_r}"),
                            &format!("%v{l}_{a_r}"),
                        );
                        emit_kb_mul(
                            &mut out,
                            &format!("%v{l}_{dst_r}"),
                            "%t3",
                            &format!("%v{l}_{a_r}"),
                        );
                    }
                }
                _ => unreachable!("unknown opcode {op}"),
            }
        }

        for &(reg, alpha_idx) in &bc.asserts {
            let off = alpha_idx as u64 * 16;
            let _ = writeln!(
                out,
                "    ld.global.nc.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%powers_of_alpha + {off}];"
            );
            for l in 0..width {
                let _ = writeln!(
                    out,
                    "    call (%m_0, %m_1, %m_2, %m_3), _ext_mul_base, (%al_0, %al_1, %al_2, %al_3, %v{l}_{reg});"
                );
                emit_ext_add(&mut out, &format!("%acc{l}"), &format!("%acc{l}"), "%m");
            }
        }

        let _ = writeln!(
            out,
            "    mul.wide.u32 %off64, %quad_idx, 16; add.u64 %ptr, %partial_lagrange, %off64; ld.global.nc.v4.u32 {{%eq_0, %eq_1, %eq_2, %eq_3}}, [%ptr];"
        );
        for l in 0..width {
            let _ = writeln!(
                out,
                "    call (%m_0, %m_1, %m_2, %m_3), _ext_mul, (%acc{l}_0, %acc{l}_1, %acc{l}_2, %acc{l}_3, %eq_0, %eq_1, %eq_2, %eq_3);"
            );
            emit_ext_add(&mut out, &format!("%ta{l}"), &format!("%ta{l}"), "%m");
        }
        let _ =
            writeln!(out, "    add.u32 %quad_idx, %quad_idx, %r_ntid;\n    bra L_QUAD_HEAD_{k};");
    }

    // Shared warp reduce, pass loop tail, and 12-way block reduction epilogue.
    let _ = writeln!(out, "L_PASS_REDUCE:");
    for l in 0..width {
        emit_warp_reduce_ext(&mut out, &format!("%ta{l}"));
    }
    let _ = writeln!(out, "    setp.eq.u32 %pcond, %lane, 0; @!%pcond bra L_PASS_NEXT;");
    for l in 0..width {
        let _ = writeln!(
            out,
            "    mad.lo.u32 %slot, %pass, {width}, {l}; shl.b32 %soff, %slot, 3; add.u32 %soff, %soff, %warp_id; shl.b32 %soff, %soff, 4; cvt.u64.u32 %off64, %soff; add.u64 %saddr, %sbase, %off64; st.shared.v4.u32 [%saddr], {{%ta{l}_0, %ta{l}_1, %ta{l}_2, %ta{l}_3}};"
        );
    }

    let _ = writeln!(
        out,
        r#"L_PASS_NEXT:
    add.u32 %pass, %pass, 1;
    setp.lt.u32 %ppass, %pass, {num_passes};
    @%ppass bra L_PASS_HEAD;

    bar.sync 0;
    setp.lt.u32 %pcond, %r_tid, 12;
    @!%pcond bra L_BIV_EXIT;
    mov.u32 %m_0, 0; mov.u32 %m_1, 0; mov.u32 %m_2, 0; mov.u32 %m_3, 0;
    mov.u32 %widx, 0;
L_BIV_RED:
    setp.lt.u32 %ploop, %widx, %nwarps;
    @!%ploop bra L_BIV_STORE;
    shl.b32 %soff, %r_tid, 3;
    add.u32 %soff, %soff, %widx;
    shl.b32 %soff, %soff, 4;
    cvt.u64.u32 %off64, %soff;
    add.u64 %saddr, %sbase, %off64;
    ld.shared.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%saddr];"#
    );
    emit_ext_add(&mut out, "%m", "%m", "%al");
    let _ = writeln!(
        out,
        r#"    add.u32 %widx, %widx, 1;
    bra L_BIV_RED;
L_BIV_STORE:
    mul.wide.u32 %off64, %chip_idx, 16;
    add.u64 %ptr, %powers_of_lambda, %off64;
    ld.global.nc.v4.u32 {{%lam_0, %lam_1, %lam_2, %lam_3}}, [%ptr];
    call (%eq_0, %eq_1, %eq_2, %eq_3), _ext_mul, (%m_0, %m_1, %m_2, %m_3, %lam_0, %lam_1, %lam_2, %lam_3);
    mad.lo.u32 %slot, %ctaid_x, 12, %r_tid;
    mul.wide.u32 %off64, %slot, 16;
    add.u64 %ptr, %partials, %off64;
    st.global.v4.u32 [%ptr], {{%eq_0, %eq_1, %eq_2, %eq_3}};
L_BIV_EXIT:
    ret;
}}"#
    );
    out
}

fn emit_uber_ext_ptx(chunks: &[BucketChunkSpec<'_>], bucket_max_reg: u16) -> String {
    let mut out = String::with_capacity(64 * 1024);
    out.push_str(PTX_HEADER);
    out.push_str(PTX_EXT_MUL);
    out.push_str(PTX_EXT_SQ);
    out.push_str(PTX_EXT_MUL_BASE);
    out.push_str(PTX_LOAD_LEAF_EXT);

    let _ = writeln!(
        out,
        r#"
.visible .entry zc_ext_uber(
    .param .u64 p_dispatch,
    .param .u64 p_chip_layouts,
    .param .u64 p_trace_data,
    .param .u64 p_public_values,
    .param .u64 p_powers_of_alpha,
    .param .u64 p_partial_lagrange,
    .param .u64 p_powers_of_lambda,
    .param .u64 p_gkr_powers,
    .param .u64 p_partials,
    .param .u32 p_row_limit
) {{
    .shared .align 16 .b8 smem[128];
    .reg .u64 %dispatch, %chip_layouts, %trace_data, %public_values, %powers_of_alpha;
    .reg .u64 %partial_lagrange, %powers_of_lambda, %gkr_powers, %partials;
    .reg .u64 %lay_ptr, %main_ptr, %prep_ptr, %off64, %row_off64, %ptr, %sbase, %saddr;
    .reg .u32 %local_cid, %chip_idx, %row_offset, %n_rows, %alpha_off, %row_limit, %e;
    .reg .u32 %r_tid, %r_ntid, %ctaid_x, %warp_id, %lane, %nwarps;
    .reg .u32 %height, %row_end, %row_idx;
    .reg .u32 %t<4>, %tc, %al_0, %al_1, %al_2, %al_3, %m_0, %m_1, %m_2, %m_3;
    .reg .u32 %eq_0, %eq_1, %eq_2, %eq_3, %lam_0, %lam_1, %lam_2, %lam_3;
    .reg .u32 %ta_0, %ta_1, %ta_2, %ta_3, %acc_0, %acc_1, %acc_2, %acc_3;
    .reg .u32 %widx, %soff, %slot, %gcol;
    .reg .pred %pc, %ploop, %pcond;"#
    );

    for r in 0..bucket_max_reg {
        let _ = writeln!(out, "    .reg .u32 %v{r}_0, %v{r}_1, %v{r}_2, %v{r}_3;");
    }

    let _ = writeln!(
        out,
        r#"
    ld.param.u64 %dispatch, [p_dispatch];
    ld.param.u64 %chip_layouts, [p_chip_layouts];
    ld.param.u64 %trace_data, [p_trace_data];
    ld.param.u64 %public_values, [p_public_values];
    ld.param.u64 %powers_of_alpha, [p_powers_of_alpha];
    ld.param.u64 %partial_lagrange, [p_partial_lagrange];
    ld.param.u64 %powers_of_lambda, [p_powers_of_lambda];
    ld.param.u64 %gkr_powers, [p_gkr_powers];
    ld.param.u64 %partials, [p_partials];
    ld.param.u32 %row_limit, [p_row_limit];

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %ctaid_x, %ctaid.x;
    mov.u32 %e, %ctaid.z;
    shr.u32 %warp_id, %r_tid, 5;
    and.b32 %lane, %r_tid, 31;
    shr.u32 %nwarps, %r_ntid, 5;
    mov.u64 %sbase, smem;

    mul.wide.u32 %off64, %ctaid_x, 20;
    add.u64 %ptr, %dispatch, %off64;
    ld.global.nc.u32 %local_cid, [%ptr + 0];
    ld.global.nc.u32 %chip_idx, [%ptr + 4];
    ld.global.nc.u32 %row_offset, [%ptr + 8];
    ld.global.nc.u32 %n_rows, [%ptr + 12];
    ld.global.nc.u32 %alpha_off, [%ptr + 16];

    mul.wide.u32 %off64, %alpha_off, 16;
    add.u64 %powers_of_alpha, %powers_of_alpha, %off64;

    mul.wide.u32 %off64, %chip_idx, 24;
    add.u64 %lay_ptr, %chip_layouts, %off64;
    ld.global.nc.u64 %main_ptr, [%lay_ptr + 0];
    ld.global.nc.u64 %prep_ptr, [%lay_ptr + 8];
    ld.global.nc.u32 %height, [%lay_ptr + 16];

    add.u32 %row_end, %row_offset, %n_rows;
    min.u32 %row_end, %row_end, %row_limit;

    mov.u32 %ta_0, 0; mov.u32 %ta_1, 0; mov.u32 %ta_2, 0; mov.u32 %ta_3, 0;
    add.u32 %row_idx, %row_offset, %r_tid;"#
    );

    if chunks.len() > 1 {
        for k in 0..chunks.len() {
            let _ = writeln!(out, "    setp.eq.u32 %pcond, %local_cid, {k}; @%pcond bra L_C{k};");
        }
        let _ = writeln!(out, "    bra L_EXT_EPILOGUE;");
    }

    for (k, spec) in chunks.iter().enumerate() {
        let bc = spec.bc;
        let decoupled_gkr = chip_uses_decoupled_gkr(spec.main_width, spec.prep_width);
        let gkr_main_w = if decoupled_gkr { 0 } else { bc.gkr_main_width };
        let gkr_prep_w = if decoupled_gkr { 0 } else { bc.gkr_prep_width };

        let _ = writeln!(
            out,
            r#"L_C{k}:
L_ROW_HEAD_{k}:
    setp.lt.u32 %ploop, %row_idx, %row_end;
    @!%ploop bra L_EXT_EPILOGUE;
    cvt.u64.u32 %row_off64, %row_idx;
    shl.b64 %row_off64, %row_off64, 1;
    mov.u32 %acc_0, 0; mov.u32 %acc_1, 0; mov.u32 %acc_2, 0; mov.u32 %acc_3, 0;"#
        );

        for instr in &bc.instrs {
            let op = instr.opcode;
            let dst_r = instr.out;
            let a_r = instr.a;
            let b_r = instr.b;
            match op {
                x if x == BcOp::LoadLeaf as u8 => {
                    let leaf = bc.leaves[a_r as usize];
                    let base_reg = if leaf.source == LEAF_SOURCE_MAIN_LOCAL {
                        "%main_ptr"
                    } else {
                        "%prep_ptr"
                    };
                    let _ = writeln!(
                        out,
                        "    mul.wide.u32 %off64, %height, {}; add.u64 %off64, {base_reg}, %off64; add.u64 %off64, %off64, %row_off64; shl.b64 %off64, %off64, 4; add.u64 %ptr, %trace_data, %off64; call (%v{dst_r}_0, %v{dst_r}_1, %v{dst_r}_2, %v{dst_r}_3), _load_leaf_ext, (%ptr, %e);",
                        leaf.col
                    );
                }
                x if x == BcOp::LoadConst as u8 => {
                    let bits = felt_bits(bc.consts[a_r as usize]);
                    let _ = writeln!(
                        out,
                        "    mov.u32 %v{dst_r}_0, 0x{bits:08x}; mov.u32 %v{dst_r}_1, 0; mov.u32 %v{dst_r}_2, 0; mov.u32 %v{dst_r}_3, 0;"
                    );
                }
                x if x == BcOp::LoadPublic as u8 => {
                    let pv_off = bc.publics[a_r as usize] as usize * 4;
                    let _ = writeln!(
                        out,
                        "    ld.global.nc.u32 %v{dst_r}_0, [%public_values + {pv_off}]; mov.u32 %v{dst_r}_1, 0; mov.u32 %v{dst_r}_2, 0; mov.u32 %v{dst_r}_3, 0;"
                    );
                }
                x if x == BcOp::AddF as u8 => {
                    emit_ext_add(
                        &mut out,
                        &format!("%v{dst_r}"),
                        &format!("%v{a_r}"),
                        &format!("%v{b_r}"),
                    );
                }
                x if x == BcOp::SubF as u8 => {
                    emit_ext_sub(
                        &mut out,
                        &format!("%v{dst_r}"),
                        &format!("%v{a_r}"),
                        &format!("%v{b_r}"),
                    );
                }
                x if x == BcOp::MulF as u8 => {
                    let _ = writeln!(
                        out,
                        "    call (%v{dst_r}_0, %v{dst_r}_1, %v{dst_r}_2, %v{dst_r}_3), _ext_mul, (%v{a_r}_0, %v{a_r}_1, %v{a_r}_2, %v{a_r}_3, %v{b_r}_0, %v{b_r}_1, %v{b_r}_2, %v{b_r}_3);"
                    );
                }
                x if x == BcOp::NegF as u8 => {
                    emit_ext_neg(&mut out, &format!("%v{dst_r}"), &format!("%v{a_r}"));
                }
                x if x == BcOp::MulConst as u8 => {
                    emit_ext_mul_const(
                        &mut out,
                        &format!("%v{dst_r}"),
                        &format!("%v{a_r}"),
                        bc.consts[b_r as usize],
                    );
                }
                x if x == BcOp::Assert as u8 => {
                    let alpha_idx = ((dst_r as u32) << 16) | (b_r as u32);
                    let off = alpha_idx as u64 * 16;
                    let _ = writeln!(
                        out,
                        "    ld.global.nc.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%powers_of_alpha + {off}]; call (%m_0, %m_1, %m_2, %m_3), _ext_mul, (%al_0, %al_1, %al_2, %al_3, %v{a_r}_0, %v{a_r}_1, %v{a_r}_2, %v{a_r}_3);"
                    );
                    emit_ext_add(&mut out, "%acc", "%acc", "%m");
                }
                x if x == BcOp::AddConst as u8 => {
                    let bits = felt_bits(bc.consts[b_r as usize]);
                    let _ = writeln!(out, "    mov.u32 %tc, 0x{bits:08x};");
                    emit_kb_add(&mut out, &format!("%v{dst_r}_0"), &format!("%v{a_r}_0"), "%tc");
                    if dst_r != a_r {
                        for limb in 1..4 {
                            let _ = writeln!(out, "    mov.u32 %v{dst_r}_{limb}, %v{a_r}_{limb};");
                        }
                    }
                }
                x if x == BcOp::SubConst as u8 => {
                    let bits = felt_bits(bc.consts[b_r as usize]);
                    let _ = writeln!(out, "    mov.u32 %tc, 0x{bits:08x};");
                    emit_kb_sub(&mut out, &format!("%v{dst_r}_0"), &format!("%v{a_r}_0"), "%tc");
                    if dst_r != a_r {
                        for limb in 1..4 {
                            let _ = writeln!(out, "    mov.u32 %v{dst_r}_{limb}, %v{a_r}_{limb};");
                        }
                    }
                }
                x if x == BcOp::ConstSub as u8 => {
                    let bits = felt_bits(bc.consts[b_r as usize]);
                    let _ = writeln!(out, "    mov.u32 %tc, 0x{bits:08x};");
                    emit_kb_sub(&mut out, &format!("%v{dst_r}_0"), "%tc", &format!("%v{a_r}_0"));
                    for limb in 1..4 {
                        emit_kb_neg(
                            &mut out,
                            &format!("%v{dst_r}_{limb}"),
                            &format!("%v{a_r}_{limb}"),
                        );
                    }
                }
                x if x == BcOp::Square as u8 => {
                    let _ = writeln!(
                        out,
                        "    call (%v{dst_r}_0, %v{dst_r}_1, %v{dst_r}_2, %v{dst_r}_3), _ext_sq, (%v{a_r}_0, %v{a_r}_1, %v{a_r}_2, %v{a_r}_3);"
                    );
                }
                x if x == BcOp::Cube as u8 => {
                    let _ = writeln!(
                        out,
                        "    call (%m_0, %m_1, %m_2, %m_3), _ext_sq, (%v{a_r}_0, %v{a_r}_1, %v{a_r}_2, %v{a_r}_3); call (%v{dst_r}_0, %v{dst_r}_1, %v{dst_r}_2, %v{dst_r}_3), _ext_mul, (%m_0, %m_1, %m_2, %m_3, %v{a_r}_0, %v{a_r}_1, %v{a_r}_2, %v{a_r}_3);"
                    );
                }
                _ => unreachable!("unknown opcode {op}"),
            }
        }

        for &(reg, alpha_idx) in &bc.asserts {
            let off = alpha_idx as u64 * 16;
            let _ = writeln!(
                out,
                "    ld.global.nc.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%powers_of_alpha + {off}]; call (%m_0, %m_1, %m_2, %m_3), _ext_mul, (%al_0, %al_1, %al_2, %al_3, %v{reg}_0, %v{reg}_1, %v{reg}_2, %v{reg}_3);"
            );
            emit_ext_add(&mut out, "%acc", "%acc", "%m");
        }

        if gkr_main_w > 0 {
            let _ = writeln!(
                out,
                r#"    mov.u32 %gcol, 0;
L_GKR_M_{k}:
    setp.lt.u32 %pcond, %gcol, {gkr_main_w};
    @!%pcond bra L_GKR_M_END_{k};
    mul.wide.u32 %off64, %height, %gcol;
    add.u64 %off64, %main_ptr, %off64;
    add.u64 %off64, %off64, %row_off64;
    shl.b64 %off64, %off64, 4;
    add.u64 %ptr, %trace_data, %off64;
    call (%eq_0, %eq_1, %eq_2, %eq_3), _load_leaf_ext, (%ptr, %e);
    mul.wide.u32 %off64, %gcol, 16;
    add.u64 %ptr, %gkr_powers, %off64;
    ld.global.nc.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%ptr];
    call (%m_0, %m_1, %m_2, %m_3), _ext_mul, (%al_0, %al_1, %al_2, %al_3, %eq_0, %eq_1, %eq_2, %eq_3);"#
            );
            emit_ext_add(&mut out, "%acc", "%acc", "%m");
            let _ =
                writeln!(out, "    add.u32 %gcol, %gcol, 1; bra L_GKR_M_{k};\nL_GKR_M_END_{k}:");
        }
        if gkr_prep_w > 0 {
            let _ = writeln!(
                out,
                r#"    mov.u32 %gcol, 0;
L_GKR_P_{k}:
    setp.lt.u32 %pcond, %gcol, {gkr_prep_w};
    @!%pcond bra L_GKR_P_END_{k};
    mul.wide.u32 %off64, %height, %gcol;
    add.u64 %off64, %prep_ptr, %off64;
    add.u64 %off64, %off64, %row_off64;
    shl.b64 %off64, %off64, 4;
    add.u64 %ptr, %trace_data, %off64;
    call (%eq_0, %eq_1, %eq_2, %eq_3), _load_leaf_ext, (%ptr, %e);
    add.u32 %slot, %gcol, {gkr_main_w};
    mul.wide.u32 %off64, %slot, 16;
    add.u64 %ptr, %gkr_powers, %off64;
    ld.global.nc.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%ptr];
    call (%m_0, %m_1, %m_2, %m_3), _ext_mul, (%al_0, %al_1, %al_2, %al_3, %eq_0, %eq_1, %eq_2, %eq_3);"#
            );
            emit_ext_add(&mut out, "%acc", "%acc", "%m");
            let _ =
                writeln!(out, "    add.u32 %gcol, %gcol, 1; bra L_GKR_P_{k};\nL_GKR_P_END_{k}:");
        }

        let _ = writeln!(
            out,
            r#"    mul.wide.u32 %off64, %row_idx, 16;
    add.u64 %ptr, %partial_lagrange, %off64;
    ld.global.nc.v4.u32 {{%eq_0, %eq_1, %eq_2, %eq_3}}, [%ptr];
    call (%m_0, %m_1, %m_2, %m_3), _ext_mul, (%acc_0, %acc_1, %acc_2, %acc_3, %eq_0, %eq_1, %eq_2, %eq_3);"#
        );
        emit_ext_add(&mut out, "%ta", "%ta", "%m");
        let _ = writeln!(out, "    add.u32 %row_idx, %row_idx, %r_ntid;\n    bra L_ROW_HEAD_{k};");
    }

    let _ = writeln!(out, "L_EXT_EPILOGUE:");
    emit_warp_reduce_ext(&mut out, "%ta");
    let _ = writeln!(
        out,
        r#"    setp.eq.u32 %pcond, %lane, 0;
    @!%pcond bra L_EXT_SYNC;
    shl.b32 %soff, %warp_id, 4;
    cvt.u64.u32 %off64, %soff;
    add.u64 %saddr, %sbase, %off64;
    st.shared.v4.u32 [%saddr], {{%ta_0, %ta_1, %ta_2, %ta_3}};
L_EXT_SYNC:
    bar.sync 0;
    setp.eq.u32 %pcond, %r_tid, 0;
    @!%pcond bra L_EXT_EXIT;
    mov.u32 %m_0, 0; mov.u32 %m_1, 0; mov.u32 %m_2, 0; mov.u32 %m_3, 0;
    mov.u32 %widx, 0;
L_EXT_RED:
    setp.lt.u32 %ploop, %widx, %nwarps;
    @!%ploop bra L_EXT_STORE;
    shl.b32 %soff, %widx, 4;
    cvt.u64.u32 %off64, %soff;
    add.u64 %saddr, %sbase, %off64;
    ld.shared.v4.u32 {{%al_0, %al_1, %al_2, %al_3}}, [%saddr];"#
    );
    emit_ext_add(&mut out, "%m", "%m", "%al");
    let _ = writeln!(
        out,
        r#"    add.u32 %widx, %widx, 1;
    bra L_EXT_RED;
L_EXT_STORE:
    mul.wide.u32 %off64, %chip_idx, 16;
    add.u64 %ptr, %powers_of_lambda, %off64;
    ld.global.nc.v4.u32 {{%lam_0, %lam_1, %lam_2, %lam_3}}, [%ptr];
    call (%eq_0, %eq_1, %eq_2, %eq_3), _ext_mul, (%m_0, %m_1, %m_2, %m_3, %lam_0, %lam_1, %lam_2, %lam_3);
    mad.lo.u32 %slot, %ctaid_x, 3, %e;
    mul.wide.u32 %off64, %slot, 16;
    add.u64 %ptr, %partials, %off64;
    st.global.v4.u32 [%ptr], {{%eq_0, %eq_1, %eq_2, %eq_3}};
L_EXT_EXIT:
    ret;
}}"#
    );
    out
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::time::Duration;

    use serial_test::serial;

    use super::*;

    #[test]
    #[serial]
    fn every_caller_gets_the_panic_of_a_failed_strict_compilation() {
        if find_ptxas().is_none() {
            return;
        }
        let was_strict = std::env::var_os("SP1_GPU_ZEROCHECK_JIT_STRICT").is_some();
        std::env::set_var("SP1_GPU_ZEROCHECK_JIT_STRICT", "1");
        let (tx, rx) = mpsc::channel();
        for _ in 0..2 {
            let tx = tx.clone();
            std::thread::spawn(move || {
                let result = std::panic::catch_unwind(|| compile_ptx_to_cubin("not PTX", 89));
                tx.send(result.is_err()).unwrap();
            });
        }
        let limit = Duration::from_secs(30);
        let panicked = [rx.recv_timeout(limit), rx.recv_timeout(limit)];
        if !was_strict {
            std::env::remove_var("SP1_GPU_ZEROCHECK_JIT_STRICT");
        }
        assert_eq!(panicked, [Ok(true), Ok(true)]);
    }
}
