//! The GPU zerocheck prover.
//!
//! Constraint evaluation runs through the DAG-native IR in `sp1-gpu-air::ir`:
//! each chip's AIR is compiled once to flat bytecode (`compile_chips` +
//! `upload_machine_bytecode`), and the per-round sumcheck (`zerocheck` →
//! `evaluate_zerocheck` / `zerocheck_fix_last_variable`) interprets that
//! bytecode in fused CUDA kernels (`sp1-gpu-sys` `zerocheck/` kernels).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use itertools::Itertools;
use slop_air::{Air, BaseAir};
use slop_algebra::{
    interpolate_univariate_polynomial, AbstractField, ExtensionField, Field, UnivariatePolynomial,
};
use slop_alloc::{Buffer, HasBackend};
use slop_challenger::{FieldChallenger, VariableLengthChallenger};
use slop_multilinear::Point;
use slop_sumcheck::PartialSumcheckProof;

use sp1_gpu_air::ir::{
    analyze_constraints, build_dag, chunk_dag, enumerate_lowerings, lower_column_tile,
    lower_sequential, ChunkBudget, ChunkBytecode, ColumnTileBytecode, DagBuilder, Lowering,
};
use sp1_gpu_cudart::sys::kernels::{
    zerocheck_aggregate_partials_kernel, zerocheck_aggregate_partials_strided_kernel,
    zerocheck_column_tile_ext_kernel, zerocheck_column_tile_kb_kernel,
    zerocheck_fix_geq_state_kernel, zerocheck_fold_partial_lagrange_kernel,
    zerocheck_fused_sequential_bivariate_kb_1024_kernel,
    zerocheck_fused_sequential_bivariate_kb_128_kernel,
    zerocheck_fused_sequential_bivariate_kb_16_kernel,
    zerocheck_fused_sequential_bivariate_kb_256_kernel,
    zerocheck_fused_sequential_bivariate_kb_32_kernel,
    zerocheck_fused_sequential_bivariate_kb_512_kernel,
    zerocheck_fused_sequential_bivariate_kb_64_kernel,
    zerocheck_fused_sequential_bivariate_kb_8_kernel, zerocheck_fused_sequential_ext_1024_kernel,
    zerocheck_fused_sequential_ext_128_kernel, zerocheck_fused_sequential_ext_16_kernel,
    zerocheck_fused_sequential_ext_256_kernel, zerocheck_fused_sequential_ext_32_kernel,
    zerocheck_fused_sequential_ext_512_kernel, zerocheck_fused_sequential_ext_64_kernel,
    zerocheck_fused_sequential_ext_8_kernel, zerocheck_fused_sequential_fused3_ext_16_kernel,
    zerocheck_fused_sequential_fused3_ext_8_kernel, zerocheck_fused_sequential_fused3_kb_16_kernel,
    zerocheck_fused_sequential_fused3_kb_8_kernel, zerocheck_fused_sequential_kb_1024_kernel,
    zerocheck_fused_sequential_kb_128_kernel, zerocheck_fused_sequential_kb_16_kernel,
    zerocheck_fused_sequential_kb_256_kernel, zerocheck_fused_sequential_kb_32_kernel,
    zerocheck_fused_sequential_kb_512_kernel, zerocheck_fused_sequential_kb_64_kernel,
    zerocheck_fused_sequential_kb_8_kernel, zerocheck_geq_corrections_bivariate_kernel,
    zerocheck_geq_corrections_kernel, zerocheck_gkr_corner_sweep_kb_kernel,
    zerocheck_gkr_sweep_ext_kernel, zerocheck_gkr_sweep_kb_kernel, zerocheck_pad_adj_1024_kernel,
    zerocheck_pad_adj_128_kernel, zerocheck_pad_adj_16_kernel, zerocheck_pad_adj_256_kernel,
    zerocheck_pad_adj_32_kernel, zerocheck_pad_adj_512_kernel, zerocheck_pad_adj_64_kernel,
    zerocheck_pad_adj_8_kernel, zerocheck_reduce_pad_adj_kernel,
};
use sp1_gpu_cudart::sys::mle::partial_lagrange_koala_bear_extension;
use sp1_gpu_cudart::sys::runtime::KernelPtr;
use sp1_gpu_cudart::{args, DeviceBuffer, TaskScope};
use sp1_gpu_utils::{Ext, Felt, JaggedTraceMle};
use sp1_hypercube::air::MachineAir;
use sp1_hypercube::prover::ZerocheckAir;
use sp1_hypercube::{
    AirOpenedValues, Chip, ChipEvaluation, ChipOpenedValues, LogUpEvaluations, ShardOpenedValues,
};

use crate::challenger_update;
use crate::grid::{
    zerocheck_first_round_message_from_grid, zerocheck_second_round_message_from_grid,
    ZEROCHECK_CONSTRAINT_NODES, ZEROCHECK_NODE_XS,
};
use crate::primitives::{
    evaluate_jagged_fix_last_two_variables, evaluate_jagged_fix_last_variable,
    JaggedFixLastVariableKernel,
};
use crate::ptx_jit::{self, BucketChunkSpec, JitBlockDispatchC, JitChunkSlot, JitUberBucket};

// ============================================================================
// Compiled per-chip data — built once per session, reused across all rounds
// and shards.
// ============================================================================

/// One chunk's bytecode + a discriminator for which kernel runs it.
#[derive(Debug, Clone)]
pub(crate) enum CompiledChunk {
    Sequential(ChunkBytecode),
    ColumnTile(ColumnTileBytecode),
}

/// Per-chip compiled program: a list of chunks (Sequential + ColumnTile)
/// plus a final synthesized GKR-correction chunk.
#[derive(Debug, Clone)]
pub(crate) struct CompiledChip {
    pub chip_idx: u32,
    pub name: String,
    pub main_width: u32,
    pub prep_width: u32,
    pub chunks: Vec<CompiledChunk>,
}

/// Index of the synthesized GKR chunk inside `chunks`. Used by the launcher
/// to wire `runtime_coeffs` only to that one chunk's launch.
/// Compile a chip set to per-chip v2 chunks.
///
/// The emitted bytecode is **machine-stable**: it depends only on each chip's
/// AIR, not on the cluster it lands in. In particular, assertion alpha
/// indices are stored *chip-relative* (`0 .. chip.num_constraints`), NOT
/// shifted into the cluster's `powers_of_alpha` table. The cluster-dependent
/// shift (`max_num_constraints - chip.num_constraints`) is instead applied at
/// kernel-launch time via `ChunkMetaC::chip_alpha_offset` (fused Sequential
/// kernel) or by offsetting the `powers_of_alpha` pointer (ColumnTile). This
/// lets the compiled+uploaded bytecode be cached once per machine and reused
/// across every shard and cluster.
///
/// The synthesized GKR chunk (only for chips with no Sequential carrier)
/// stores the chip-relative index `num_constraints - 1`, which the same
/// runtime shift maps onto the `powers_of_alpha` slot holding `EF::one()`.
pub(crate) fn compile_chips<A>(
    chips: &BTreeSet<Chip<Felt, A>>,
    budget: ChunkBudget,
) -> Vec<CompiledChip>
where
    A: MachineAir<Felt> + for<'a> Air<DagBuilder<'a>>,
{
    let t_compile = std::time::Instant::now();

    let compile = |(i, chip): (usize, &Chip<Felt, A>)| {
        let air: &A = chip.air.as_ref();
        let dag = build_dag(air);
        let infos = analyze_constraints(&dag);
        let chunks_meta = chunk_dag(&infos, &budget);

        let mut compiled_chunks: Vec<CompiledChunk> = Vec::new();
        for chunk in &chunks_meta {
            let lowerings = enumerate_lowerings(chunk, &infos, &dag);
            // Prefer ColumnTile if it applies; fall back to Sequential.
            let mut placed = false;
            if let Some(plan) = lowerings.iter().find_map(|l| match l {
                Lowering::ColumnTile(p) => Some(p),
                _ => None,
            }) {
                if let Some(bc) = lower_column_tile(chunk, &infos, &dag, plan) {
                    // `bc.terms[*].alpha_idx` stays chip-relative; the
                    // cluster shift is applied at launch.
                    compiled_chunks.push(CompiledChunk::ColumnTile(bc));
                    placed = true;
                }
            }
            if !placed {
                let plan = lowerings
                    .iter()
                    .find_map(|l| match l {
                        Lowering::Sequential(p) => Some(p),
                        _ => None,
                    })
                    .expect("every chunk must have a Sequential lowering");
                let bc = lower_sequential(chunk, &infos, &dag, plan);
                // `bc.asserts[*].1` (alpha index) stays chip-relative; the
                // cluster shift is applied at launch.
                // The fused sequential kernel templates cap `MAX_REGS` at
                // 1024; `fused_sequential_kernel_for` silently clamps to
                // the 1024 template, so a chunk exceeding it would OOB-write
                // its per-thread `regs[]` array. Trip loudly here instead —
                // the chunker's leaf budget should keep us well under, but
                // a `CHUNKER_MAX_LEAFSET` env override (or a future
                // `oversize_singleton` escape valve) could otherwise hit
                // this silently. See review bug #6.
                const MAX_FUSED_REGS: u16 = 1024;
                assert!(
                    bc.max_reg <= MAX_FUSED_REGS,
                    "chip {}: chunk max_reg={} exceeds fused-kernel cap ({}); \
                     reduce CHUNKER_MAX_LEAFSET or implement the oversize-singleton \
                     escape valve",
                    air.name(),
                    bc.max_reg,
                    MAX_FUSED_REGS,
                );
                if std::env::var("SP1_GPU_DEBUG_MAXREG").is_ok() {
                    eprintln!(
                        "compile chip={} max_reg={} n_instrs={} n_asserts={}",
                        air.name(),
                        bc.max_reg,
                        bc.instrs.len(),
                        bc.n_constraints
                    );
                }
                compiled_chunks.push(CompiledChunk::Sequential(bc));
            }
        }

        // Inline-GKR carrier selection. The first Sequential chunk of the
        // chip carries the column-sweep widths so the per-row interp loop
        // shares L1 with the constraint leaf reads — `build_seq_tiers`
        // zeroes these out for chips wider than `WIDE_GKR_THRESHOLD`,
        // routing them through the dedicated `zerocheck_gkr_sweep` kernel
        // instead. Chips without a Sequential carrier (ColumnTile-only)
        // get GKR exclusively from the dedicated kernel — see
        // `gkr_active_chips` in `initialize_zerocheck_poly`.
        let main_width = air.width() as u32;
        let prep_width = air.preprocessed_width() as u32;
        if let Some(carrier_bc) = compiled_chunks.iter_mut().find_map(|c| match c {
            CompiledChunk::Sequential(bc) => Some(bc),
            _ => None,
        }) {
            carrier_bc.gkr_main_width = main_width;
            carrier_bc.gkr_prep_width = prep_width;
        }

        CompiledChip {
            chip_idx: i as u32,
            name: air.name().to_string(),
            main_width,
            prep_width,
            chunks: compiled_chunks,
        }
    };
    let compile = &compile;
    let out: Vec<_> = std::thread::scope(|s| {
        let threads: Vec<_> =
            chips.iter().enumerate().map(|chip| s.spawn(move || compile(chip))).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    if std::env::var("SP1_GPU_ZEROCHECK_TIMING").is_ok() {
        tracing::info!("compile_chips: {} chips in {:?}", out.len(), t_compile.elapsed());
    }
    out
}

// ============================================================================
// Device-uploaded per-chunk buffers — built once per shard.
// ============================================================================

/// Shard-static per-chunk descriptor uploaded ONCE per shard. Layout must
/// match `struct ChunkStatic` in `include/zerocheck/sequential.cuh`.
///
/// Per-chunk fields that only depend on the chunk's bytecode + the shard's
/// chip set (i.e. don't change between rounds) live here. Per-round chip
/// state — trace pointers and current height — lives in [`ChipLayoutC`],
/// indexed by `chip_idx`. The kernel composes them via the per-block
/// dispatch descriptor [`BlockDispatchC`].
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChunkStaticC {
    pub instrs: *const sp1_gpu_air::ir::DagInstr,
    pub leaves: *const sp1_gpu_air::ir::LeafRef,
    pub consts: *const Felt,
    pub publics: *const u32,
    pub assert_regs: *const u16,
    pub assert_alphas: *const u32,
    pub n_instrs: u32,
    pub n_asserts: u32,
    pub chip_idx: u32,
    /// Carrier-chunk inline GKR widths. Set non-zero ONLY for narrow chips
    /// (total width ≤ `WIDE_GKR_THRESHOLD`) where keeping the column sweep
    /// inline preserves L1 locality with constraint reads. Wide chips get
    /// GKR via `zerocheck_gkr_sweep` and have these zeroed here.
    pub gkr_main_width: u32,
    pub gkr_prep_width: u32,
    /// Cluster-dependent shift added to every chip-relative alpha index in
    /// this chunk's bytecode before indexing `powers_of_alpha`.
    pub chip_alpha_offset: u32,
}

/// Per-chip GKR widths held on device. Indexed by `chip_idx`; shard-static
/// (widths don't depend on per-round fold). Mirrors `ChipGkrInfo` in
/// `sys/include/zerocheck/gkr_sweep.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct ChipGkrInfoC {
    pub main_width: u32,
    pub prep_width: u32,
}

// SAFETY: holds raw device pointers; the kernel dereferences them on the GPU
// after we copy the struct over. Send/Sync is fine for our usage.
unsafe impl Send for ChunkStaticC {}
unsafe impl Sync for ChunkStaticC {}

/// Per-round per-chip trace pointers + height. Layout must match
/// `struct ChipLayout` in `include/zerocheck/sequential.cuh`.
///
/// Built per round from the jagged structure; the kernel reads it via
/// `chip_layouts[chunk_static.chip_idx]`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChipLayoutC {
    pub main_ptr: u64,
    pub preprocessed_ptr: u64,
    pub height: u32,
    pub _pad: u32,
}

/// Per-block dispatch entry. One per launched block per tier; the kernel
/// reads `dispatch[blockIdx.x]` once and processes `n_rows` rows of the
/// referenced chunk starting at `row_offset`. Replaces the old per-row
/// `upper_bound` binary search on `row_starts`.
///
/// Layout must match `struct BlockDispatch` in
/// `include/zerocheck/sequential.cuh`.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct BlockDispatchC {
    pub chunk_id: u32,
    pub row_offset: u32,
    pub n_rows: u32,
}

/// Per-chip VirtualGeq state held on device. Mirrors `VirtualGeqState` in
/// `sys/include/zerocheck/geq_corrections.cuh` and the host
/// `slop_multilinear::VirtualGeq<Ext>` struct it replaces.
///
/// Built once per shard from the initial heights, then mutated in place by
/// the `zerocheck_fix_geq_state` kernel after each fold. The recurrence
/// matches `VirtualGeq::fix_last_variable` bit-for-bit so the device state
/// stays identical to what the host loop used to produce.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct VirtualGeqStateC {
    pub threshold: u32,
    pub num_vars: u32,
    pub geq_coefficient: Ext,
    pub eq_coefficient: Ext,
}

/// Shard-static per-chip column layout entry. Mirrors
/// `ChipColumnLayoutEntry` in `sys/include/jagged_assist/chip_layouts.cuh`.
/// Uploaded once at shard init; consumed by the device chip-layouts kernel
/// every round.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChipColumnLayoutEntry {
    pub prep_col_idx: u32,
    pub main_col_idx: u32,
    pub prep_width: u32,
    pub main_width: u32,
}

/// Per-shard structural tracker of `column_heights` — captures the small
/// amount of state the host actually needs to drive per-round dispatch
/// without ever shadowing the full `column_heights` array.
///
/// Three observations make this small:
///   - Chip widths are shard-static.
///   - All columns of a chip share a height (uniform within chip — built
///     that way at trace init and preserved by `h.div_ceil(4)*2`); so each
///     chip needs at most two height values (one for prep, one for main).
///   - The remaining "padding" columns between sections are
///     data-dependent but small in count (1 between prep/main for the
///     standard tracegen + `from_chip_layout` paths; the structural tracker
///     handles arbitrary counts).
///
/// The tracker is initialised by a single setup-time download of
/// `column_heights` (which would happen anyway — every other shard-init
/// download draws from the same stream sync). Every subsequent fold
/// advances it via `h.div_ceil(4)*2` element-wise on these tiny vectors —
/// the host does no per-round work proportional to `column_heights.len()`.
///
/// The device buffer `column_heights` stays the source of truth for the
/// fold kernel and the chip-layouts kernel; the tracker is the source of
/// truth for everything the *host* needs (input_length, new_total_length,
/// chip_heights for dispatch building).
pub struct ShardLayoutTracker {
    /// Per-chip prep / main pair heights. Either may be zero (chip has no
    /// prep or no main cols). Indexed by `chip_idx`.
    pub chip_prep_h_pair: Vec<u32>,
    pub chip_main_h_pair: Vec<u32>,
    /// Padding columns between the chip prep and chip main sections.
    /// Typically one entry; the structural tracker handles arbitrary
    /// counts to match the real tracegen path's "fill to next
    /// stacking-multiple" loop.
    pub prep_padding_h_pair: Vec<u32>,
    /// Padding columns at the tail of the main section. Often empty.
    pub main_padding_h_pair: Vec<u32>,
    /// Shard-static chip widths, indexed by chip_idx.
    pub chip_prep_w: Vec<u32>,
    pub chip_main_w: Vec<u32>,
}

impl ShardLayoutTracker {
    /// Apply one fold's `h.div_ceil(4)*2` recurrence to every tracked
    /// height — mirrors what `jagged_fold_metadata` does element-wise to
    /// the device-resident `column_heights`. Constant per-chip work plus
    /// a few-element padding loop.
    #[inline]
    pub fn fold(&mut self) {
        for h in self
            .chip_prep_h_pair
            .iter_mut()
            .chain(self.chip_main_h_pair.iter_mut())
            .chain(self.prep_padding_h_pair.iter_mut())
            .chain(self.main_padding_h_pair.iter_mut())
        {
            *h = h.div_ceil(4) * 2;
        }
    }

    /// Total `column_heights` sum in pair units — the loop bound the fold
    /// kernel uses. Matches `Σ column_heights` exactly given the
    /// invariants above.
    #[inline]
    pub fn total_length_pair(&self) -> u32 {
        let chip_sum: u32 = self
            .chip_prep_w
            .iter()
            .zip(self.chip_prep_h_pair.iter())
            .map(|(w, h)| w * h)
            .sum::<u32>()
            + self
                .chip_main_w
                .iter()
                .zip(self.chip_main_h_pair.iter())
                .map(|(w, h)| w * h)
                .sum::<u32>();
        let padding_sum: u32 = self.prep_padding_h_pair.iter().sum::<u32>()
            + self.main_padding_h_pair.iter().sum::<u32>();
        chip_sum + padding_sum
    }

    /// Per-chip *chip-row* height in element units, used by host-side
    /// dispatch builders. Returns the main height if the chip has main
    /// cols, else the prep height, else 0 — matches every per-chip
    /// kernel's row-count convention.
    #[inline]
    pub fn chip_height_elements(&self, chip_idx: usize) -> u32 {
        if self.chip_main_w[chip_idx] > 0 {
            self.chip_main_h_pair[chip_idx] * 2
        } else if self.chip_prep_w[chip_idx] > 0 {
            self.chip_prep_h_pair[chip_idx] * 2
        } else {
            0
        }
    }
}

/// A per-chunk view into the flat machine-wide bytecode buffers
/// (`MachineBytecode`). Holds raw device pointers, not owned allocations —
/// the backing memory lives in the `MachineBytecode` that contains this
/// struct, so a view is valid exactly as long as that machine bytecode is.
#[derive(Clone, Copy)]
pub(crate) struct ChunkDeviceBufs {
    pub kind: ChunkKind,
    // Common
    pub leaves: *const sp1_gpu_air::ir::LeafRef,
    pub consts: *const Felt,
    pub publics: *const u32,
    // Sequential-only (dummy-but-valid pointer + zero counts for ColumnTile)
    pub instrs: *const sp1_gpu_air::ir::DagInstr,
    pub assert_regs: *const u16,
    pub assert_alphas: *const u32,
    pub max_reg: u16,
    pub n_instrs: u32,
    pub n_asserts: u32,
    /// Sequential chunks that carry the chip's GKR sweep. When > 0, the
    /// kernel appends `Σ_i gkr_powers[i] · col_i` over (main_w main cols,
    /// then prep_w prep cols) after the bytecode + asserts pass, sharing
    /// column reads with the constraint bytecode.
    pub gkr_main_width: u32,
    pub gkr_prep_width: u32,
    // ColumnTile-only (dummy-but-valid pointer + zero count for Sequential)
    pub terms: *const sp1_gpu_air::ir::ColumnTermEntry,
    pub n_terms: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChunkKind {
    Sequential,
    ColumnTile,
}

/// Per-chip device views into the flat machine bytecode.
#[derive(Clone)]
pub(crate) struct CompiledChipDevice {
    pub chip_idx: u32,
    pub main_width: u32,
    pub prep_width: u32,
    pub chunks: Vec<ChunkDeviceBufs>,
}

/// The whole machine's compiled v2 bytecode, uploaded once (at prover
/// construction) into a small fixed number of flat device buffers.
///
/// Every chunk of every chip is concatenated, per array type, into one of
/// the seven `flat_*` buffers; each chunk records pointers into them via
/// `ChunkDeviceBufs`. This replaces the old per-shard, per-chunk upload
/// (~7 tiny allocations × every chunk × every shard) with 7 allocations
/// uploaded exactly once per machine.
/// Per-chip host source retained until lazy bucketed PTX JIT compilation runs once.
type JitChipSource = (String, u32, u32, Vec<ChunkBytecode>);

struct JitMachineState {
    sources: Vec<Option<JitChipSource>>,
    buckets: Vec<Arc<JitUberBucket>>,
    /// Per machine chip: `None` = not yet attempted; `Some(None)` = interpreter fallback;
    /// `Some(Some(slots))` = each Sequential chunk's `(global_bucket_idx, local_chunk_id)`.
    chip_slots: Vec<Option<Option<Vec<JitChunkSlot>>>>,
}

/// Active PTX JIT uber-bucket plan for one shard's chip subset.
pub(crate) struct ShardJitPlan {
    pub buckets: Vec<Arc<JitUberBucket>>,
    pub chip_is_jit: Vec<bool>,
    /// Per local bucket `b`: `(shard_chip_idx, local_chunk_id)` pairs.
    pub bucket_chunks: Vec<Vec<(u32, u32)>>,
}

pub struct MachineBytecode {
    // Flat buffers — own the device memory the `ChunkDeviceBufs` views point
    // into. Never read directly; kept alive for the views' sake.
    _flat_instrs: Buffer<sp1_gpu_air::ir::DagInstr, TaskScope>,
    _flat_leaves: Buffer<sp1_gpu_air::ir::LeafRef, TaskScope>,
    _flat_consts: Buffer<Felt, TaskScope>,
    _flat_publics: Buffer<u32, TaskScope>,
    _flat_assert_regs: Buffer<u16, TaskScope>,
    _flat_assert_alphas: Buffer<u32, TaskScope>,
    _flat_terms: Buffer<sp1_gpu_air::ir::ColumnTermEntry, TaskScope>,
    /// One entry per machine chip, in machine chip order.
    pub(crate) chips: Vec<CompiledChipDevice>,
    /// Chip name → index into `chips`, for per-shard subset selection.
    pub(crate) chip_index: BTreeMap<String, usize>,
    /// Lazily populated bucketed PTX JIT state.
    jit_state: Mutex<JitMachineState>,
}

const JIT_BUCKET_MAX_INSTRS: usize = 750;
const JIT_BUCKET_MAX_CHUNKS: usize = 10;

/// Deterministically pack a list of eligible `(machine_chip_idx, source)` pairs
/// into 4 register-tiered uber-buckets bounded by `JIT_BUCKET_MAX_INSTRS` and
/// `JIT_BUCKET_MAX_CHUNKS` so every `ptxas` job stays <= ~550 KB PTX (< 1 s).
fn pack_jit_buckets(eligible_sources: &[(usize, JitChipSource)]) -> Vec<Vec<(usize, usize)>> {
    let mut tier_items: [Vec<(usize, usize)>; 4] = Default::default();
    for (src_idx, (_, (_, _, _, seq_bcs))) in eligible_sources.iter().enumerate() {
        for (c_idx, bc) in seq_bcs.iter().enumerate() {
            let tier = if bc.max_reg <= 16 {
                0
            } else if bc.max_reg <= 32 {
                1
            } else if bc.max_reg <= 64 {
                2
            } else {
                3
            };
            tier_items[tier].push((src_idx, c_idx));
        }
    }

    let mut packed_buckets: Vec<Vec<(usize, usize)>> = Vec::new();
    for items in &tier_items {
        let mut cur: Vec<(usize, usize)> = Vec::new();
        let mut cur_instrs: usize = 0;
        for &(src_idx, c_idx) in items {
            let n_instrs = eligible_sources[src_idx].1 .3[c_idx].instrs.len();
            if !cur.is_empty()
                && (cur.len() >= JIT_BUCKET_MAX_CHUNKS
                    || cur_instrs + n_instrs > JIT_BUCKET_MAX_INSTRS)
            {
                packed_buckets.push(std::mem::take(&mut cur));
                cur_instrs = 0;
            }
            cur.push((src_idx, c_idx));
            cur_instrs += n_instrs;
        }
        if !cur.is_empty() {
            packed_buckets.push(cur);
        }
    }
    packed_buckets
}

impl MachineBytecode {
    /// Pre-compile CUBINs for compact all-active machines (e.g. Recursion,
    /// Compress, Shrink, Wrap: <= 20 chips) in a background CPU thread while
    /// setup/tracegen runs, populating the in-process PTX->CUBIN cache without
    /// making any CUDA calls or blocking `prover_init`.
    pub fn warm_jit_in_background(self: &Arc<Self>) {
        if !ptx_jit::jit_enabled_for_machine(self.chips.len()) || self.chips.len() > 20 {
            return;
        }
        let cloned_sources: Vec<(usize, JitChipSource)> = {
            let state = self.jit_state.lock().unwrap();
            state
                .sources
                .iter()
                .enumerate()
                .filter_map(|(m, opt)| {
                    let s = opt.as_ref()?;
                    if ptx_jit::chip_is_jit_eligible(&s.3) {
                        Some((m, s.clone()))
                    } else {
                        None
                    }
                })
                .collect()
        };
        if cloned_sources.is_empty() {
            return;
        }
        std::thread::spawn(move || {
            let packed = pack_jit_buckets(&cloned_sources);
            let specs: Vec<Vec<BucketChunkSpec<'_>>> = packed
                .iter()
                .map(|bucket| {
                    bucket
                        .iter()
                        .map(|&(src_idx, c_idx)| {
                            let (_, (_, main_w, prep_w, seq_bcs)) = &cloned_sources[src_idx];
                            BucketChunkSpec {
                                bc: &seq_bcs[c_idx],
                                main_width: *main_w,
                                prep_width: *prep_w,
                            }
                        })
                        .collect()
                })
                .collect();
            ptx_jit::precompile_uber_buckets_to_cache(&specs);
        });
    }

    /// Ensure all JIT-eligible chips in `machine_indices` have been packed into
    /// register-tiered uber-buckets and compiled via parallel `ptxas`, then
    /// return this shard's compact bucket plan.
    pub(crate) fn get_or_compile_jit_plan(&self, machine_indices: &[usize]) -> ShardJitPlan {
        if !ptx_jit::jit_enabled_for_machine(self.chips.len()) {
            return ShardJitPlan {
                buckets: Vec::new(),
                chip_is_jit: vec![false; machine_indices.len()],
                bucket_chunks: Vec::new(),
            };
        }

        let mut state = self.jit_state.lock().unwrap();

        // Collect unseen machine chips from this shard.
        let mut unseen: Vec<usize> = Vec::new();
        for &m in machine_indices {
            if state.chip_slots[m].is_none() && !unseen.contains(&m) {
                unseen.push(m);
            }
        }

        if !unseen.is_empty() {
            // Take host sources for unseen eligible chips; mark ineligible chips as fallback.
            let mut eligible_sources: Vec<(usize, JitChipSource)> = Vec::new();
            for m in unseen {
                let src = state.sources[m].take();
                match src {
                    Some(s) if ptx_jit::chip_is_jit_eligible(&s.3) => {
                        eligible_sources.push((m, s));
                    }
                    _ => {
                        state.chip_slots[m] = Some(None);
                    }
                }
            }

            if !eligible_sources.is_empty() {
                let packed_buckets = pack_jit_buckets(&eligible_sources);

                let specs: Vec<Vec<BucketChunkSpec<'_>>> = packed_buckets
                    .iter()
                    .map(|bucket| {
                        bucket
                            .iter()
                            .map(|&(src_idx, c_idx)| {
                                let (_, (_, main_w, prep_w, seq_bcs)) = &eligible_sources[src_idx];
                                BucketChunkSpec {
                                    bc: &seq_bcs[c_idx],
                                    main_width: *main_w,
                                    prep_width: *prep_w,
                                }
                            })
                            .collect()
                    })
                    .collect();

                let compiled_buckets = ptx_jit::compile_uber_buckets(&specs);

                // Assign per-chip chunk slots; if any bucket containing a chip fails,
                // mark that entire chip as fallback so no chip is split across modes.
                let mut per_src_slots: Vec<Option<Vec<JitChunkSlot>>> = eligible_sources
                    .iter()
                    .map(|(_, (_, _, _, seq_bcs))| {
                        Some(vec![JitChunkSlot { bucket_idx: 0, local_chunk_id: 0 }; seq_bcs.len()])
                    })
                    .collect();

                for (bucket_items, compiled_opt) in packed_buckets.into_iter().zip(compiled_buckets)
                {
                    if let Some(bucket_arc) = compiled_opt {
                        let global_b = state.buckets.len();
                        state.buckets.push(bucket_arc);
                        for (local_cid, (src_idx, c_idx)) in bucket_items.into_iter().enumerate() {
                            if let Some(slots) = &mut per_src_slots[src_idx] {
                                slots[c_idx] = JitChunkSlot {
                                    bucket_idx: global_b,
                                    local_chunk_id: local_cid as u32,
                                };
                            }
                        }
                    } else {
                        for (src_idx, _) in bucket_items {
                            per_src_slots[src_idx] = None;
                        }
                    }
                }

                for ((m, _), slots_opt) in eligible_sources.into_iter().zip(per_src_slots) {
                    state.chip_slots[m] = Some(slots_opt);
                }
            }
        }

        // Build compact shard plan referencing only buckets touched by `machine_indices`.
        let mut global_to_local: BTreeMap<usize, usize> = BTreeMap::new();
        let mut buckets: Vec<Arc<JitUberBucket>> = Vec::new();
        let mut bucket_chunks: Vec<Vec<(u32, u32)>> = Vec::new();
        let mut chip_is_jit = vec![false; machine_indices.len()];

        for (shard_idx, &m) in machine_indices.iter().enumerate() {
            if let Some(Some(slots)) = &state.chip_slots[m] {
                chip_is_jit[shard_idx] = true;
                for slot in slots {
                    let local_b = *global_to_local.entry(slot.bucket_idx).or_insert_with(|| {
                        let idx = buckets.len();
                        buckets.push(state.buckets[slot.bucket_idx].clone());
                        bucket_chunks.push(Vec::new());
                        idx
                    });
                    bucket_chunks[local_b].push((shard_idx as u32, slot.local_chunk_id));
                }
            }
        }

        ShardJitPlan { buckets, chip_is_jit, bucket_chunks }
    }
}

// SAFETY: `ChunkDeviceBufs`/`CompiledChipDevice` hold raw device pointers
// into the `_flat_*` buffers owned by the same `MachineBytecode`. They are
// only ever dereferenced on the GPU after being copied across, and the
// backing buffers share this struct's lifetime. We never mutate through the
// pointers on the host.
unsafe impl Send for MachineBytecode {}
unsafe impl Sync for MachineBytecode {}

/// Compile + upload the entire machine's bytecode once. Call at prover
/// construction; the result is reused for every shard and every cluster.
pub fn upload_machine_bytecode<A>(
    chips: &BTreeSet<Chip<Felt, A>>,
    budget: ChunkBudget,
    scope: &TaskScope,
) -> MachineBytecode
where
    A: MachineAir<Felt> + for<'a> Air<DagBuilder<'a>>,
{
    upload_compiled_bytecode(compile_chips(chips, budget), scope)
}

/// Flatten + upload an already-compiled set of chips. Split out of
/// `upload_machine_bytecode` so scaling tests can feed a synthetically large
/// chip list without paying repeated AIR compilation.
pub(crate) fn upload_compiled_bytecode(
    compiled: Vec<CompiledChip>,
    scope: &TaskScope,
) -> MachineBytecode {
    // ---- Pass 1: concatenate every chunk's arrays into flat host vecs. ----
    let mut flat_instrs: Vec<sp1_gpu_air::ir::DagInstr> = Vec::new();
    let mut flat_leaves: Vec<sp1_gpu_air::ir::LeafRef> = Vec::new();
    let mut flat_consts: Vec<Felt> = Vec::new();
    let mut flat_publics: Vec<u32> = Vec::new();
    let mut flat_assert_regs: Vec<u16> = Vec::new();
    let mut flat_assert_alphas: Vec<u32> = Vec::new();
    let mut flat_terms: Vec<sp1_gpu_air::ir::ColumnTermEntry> = Vec::new();

    // Per-chunk (offset, len) into each flat vec, recorded in pass 1 and
    // resolved to pointers in pass 2 (after the flat buffers are uploaded).
    struct ChunkOffsets {
        kind: ChunkKind,
        leaves: (usize, usize),
        consts: (usize, usize),
        publics: (usize, usize),
        instrs: (usize, usize),
        assert_regs: (usize, usize),
        assert_alphas: (usize, usize),
        terms: (usize, usize),
        max_reg: u16,
        gkr_main_width: u32,
        gkr_prep_width: u32,
    }
    let mut chip_offsets: Vec<Vec<ChunkOffsets>> = Vec::with_capacity(compiled.len());

    // Append `src` to `dst`, returning the (offset, len) of the appended run.
    fn extend_flat<T: Copy>(dst: &mut Vec<T>, src: &[T]) -> (usize, usize) {
        let off = dst.len();
        dst.extend_from_slice(src);
        (off, src.len())
    }

    for chip in &compiled {
        let mut chunks = Vec::with_capacity(chip.chunks.len());
        for c in chip.chunks.iter() {
            chunks.push(match c {
                CompiledChunk::Sequential(bc) => {
                    let regs: Vec<u16> = bc.asserts.iter().map(|&(r, _)| r).collect();
                    let alphas: Vec<u32> = bc.asserts.iter().map(|&(_, a)| a).collect();
                    ChunkOffsets {
                        kind: ChunkKind::Sequential,
                        leaves: extend_flat(&mut flat_leaves, &bc.leaves),
                        consts: extend_flat(&mut flat_consts, &bc.consts),
                        publics: extend_flat(&mut flat_publics, &bc.publics),
                        instrs: extend_flat(&mut flat_instrs, &bc.instrs),
                        assert_regs: extend_flat(&mut flat_assert_regs, &regs),
                        assert_alphas: extend_flat(&mut flat_assert_alphas, &alphas),
                        terms: (flat_terms.len(), 0),
                        max_reg: bc.max_reg,
                        gkr_main_width: bc.gkr_main_width,
                        gkr_prep_width: bc.gkr_prep_width,
                    }
                }
                CompiledChunk::ColumnTile(bc) => ChunkOffsets {
                    kind: ChunkKind::ColumnTile,
                    leaves: extend_flat(&mut flat_leaves, &bc.leaves),
                    consts: extend_flat(&mut flat_consts, &bc.consts),
                    publics: extend_flat(&mut flat_publics, &bc.publics),
                    instrs: (flat_instrs.len(), 0),
                    assert_regs: (flat_assert_regs.len(), 0),
                    assert_alphas: (flat_assert_alphas.len(), 0),
                    terms: extend_flat(&mut flat_terms, &bc.terms),
                    max_reg: 0,
                    gkr_main_width: 0,
                    gkr_prep_width: 0,
                },
            });
        }
        chip_offsets.push(chunks);
    }

    // ---- Upload the seven flat buffers (≥1 element so the base pointer is
    // never null even for an array type no chunk uses). ----
    fn upload_flat<T: Copy + 'static>(v: &mut Vec<T>, scope: &TaskScope) -> Buffer<T, TaskScope> {
        if v.is_empty() {
            // POD `#[repr(C)]` bytecode structs — an all-zero element is a
            // valid (never-dereferenced) placeholder so the base pointer of
            // an unused array type is non-null.
            v.push(unsafe { std::mem::zeroed() });
        }
        DeviceBuffer::from_host_slice(v, scope).unwrap().into_inner()
    }
    if std::env::var("SP1_GPU_ZEROCHECK_TIMING").is_ok() {
        let mb = |n: usize, sz: usize| (n * sz) as f64 / (1024.0 * 1024.0);
        tracing::info!(
            "upload_compiled_bytecode: {} chips, flat bytes — instrs={:.1}M leaves={:.1}M \
             consts={:.1}M publics={:.1}M assert_regs={:.1}M assert_alphas={:.1}M terms={:.1}M",
            compiled.len(),
            mb(flat_instrs.len(), std::mem::size_of::<sp1_gpu_air::ir::DagInstr>()),
            mb(flat_leaves.len(), std::mem::size_of::<sp1_gpu_air::ir::LeafRef>()),
            mb(flat_consts.len(), std::mem::size_of::<Felt>()),
            mb(flat_publics.len(), 4),
            mb(flat_assert_regs.len(), 2),
            mb(flat_assert_alphas.len(), 4),
            mb(flat_terms.len(), std::mem::size_of::<sp1_gpu_air::ir::ColumnTermEntry>()),
        );
    }
    let flat_instrs_buf = upload_flat(&mut flat_instrs, scope);
    let flat_leaves_buf = upload_flat(&mut flat_leaves, scope);
    let flat_consts_buf = upload_flat(&mut flat_consts, scope);
    let flat_publics_buf = upload_flat(&mut flat_publics, scope);
    let flat_assert_regs_buf = upload_flat(&mut flat_assert_regs, scope);
    let flat_assert_alphas_buf = upload_flat(&mut flat_assert_alphas, scope);
    let flat_terms_buf = upload_flat(&mut flat_terms, scope);

    // ---- Pass 2: resolve offsets to device pointers. ----
    let instrs_base = flat_instrs_buf.as_ptr();
    let leaves_base = flat_leaves_buf.as_ptr();
    let consts_base = flat_consts_buf.as_ptr();
    let publics_base = flat_publics_buf.as_ptr();
    let assert_regs_base = flat_assert_regs_buf.as_ptr();
    let assert_alphas_base = flat_assert_alphas_buf.as_ptr();
    let terms_base = flat_terms_buf.as_ptr();

    let retain_jit_sources = ptx_jit::jit_enabled_for_machine(compiled.len());
    let mut device_chips = Vec::with_capacity(compiled.len());
    let mut chip_index = BTreeMap::new();
    let mut jit_sources = Vec::with_capacity(compiled.len());
    for (chip, offsets) in compiled.into_iter().zip(chip_offsets.iter()) {
        // SAFETY: each `o.<arr>.0` is the start offset into its corresponding
        // flat buffer, computed during the upload pass above by running a
        // prefix-sum over per-chunk lengths. By construction every offset
        // satisfies `0 ≤ off ≤ flat_<arr>.len()` (a one-past-the-end pointer
        // for a zero-length chunk is permitted by `pointer::add`'s contract),
        // and the resulting pointer is only ever dereferenced on the GPU
        // through `ChunkDeviceBufs`, whose Send/Sync impl is justified above.
        let chunks = offsets
            .iter()
            .map(|o| ChunkDeviceBufs {
                kind: o.kind,
                leaves: unsafe { leaves_base.add(o.leaves.0) },
                consts: unsafe { consts_base.add(o.consts.0) },
                publics: unsafe { publics_base.add(o.publics.0) },
                instrs: unsafe { instrs_base.add(o.instrs.0) },
                assert_regs: unsafe { assert_regs_base.add(o.assert_regs.0) },
                assert_alphas: unsafe { assert_alphas_base.add(o.assert_alphas.0) },
                terms: unsafe { terms_base.add(o.terms.0) },
                max_reg: o.max_reg,
                n_instrs: o.instrs.1 as u32,
                n_asserts: o.assert_regs.1 as u32,
                gkr_main_width: o.gkr_main_width,
                gkr_prep_width: o.gkr_prep_width,
                n_terms: o.terms.1 as u32,
            })
            .collect();
        chip_index.insert(chip.name.clone(), device_chips.len());
        device_chips.push(CompiledChipDevice {
            chip_idx: chip.chip_idx,
            main_width: chip.main_width,
            prep_width: chip.prep_width,
            chunks,
        });
        if retain_jit_sources {
            let seq_bcs: Vec<ChunkBytecode> = chip
                .chunks
                .into_iter()
                .filter_map(|c| match c {
                    CompiledChunk::Sequential(bc) => Some(bc),
                    CompiledChunk::ColumnTile(_) => None,
                })
                .collect();
            jit_sources.push(Some((chip.name, chip.main_width, chip.prep_width, seq_bcs)));
        } else {
            jit_sources.push(None);
        }
    }
    let chip_slots = vec![None; device_chips.len()];

    MachineBytecode {
        _flat_instrs: flat_instrs_buf,
        _flat_leaves: flat_leaves_buf,
        _flat_consts: flat_consts_buf,
        _flat_publics: flat_publics_buf,
        _flat_assert_regs: flat_assert_regs_buf,
        _flat_assert_alphas: flat_assert_alphas_buf,
        _flat_terms: flat_terms_buf,
        chips: device_chips,
        chip_index,
        jit_state: Mutex::new(JitMachineState {
            sources: jit_sources,
            buckets: Vec::new(),
            chip_slots,
        }),
    }
}

// ============================================================================
// Per-round poly state (parallel to v1's ZeroCheckJaggedPoly).
// ============================================================================

/// Number of `MAX_REGS` dispatch tiers:
///   tier 0: max_reg <= 16 (runs MAX_REGS=8 if actual max <= 8, else 16)
///   tier 1: 17 <= max_reg <= 32
///   tier 2: 33 <= max_reg <= 64
///   tier 3: max_reg > 64 (128 / 256 / 512 / 1024)
const NUM_SEQ_TIERS: usize = 4;

/// A `(offset, len)` range into the shard's flat precomputed `BlockDispatchC` array.
#[derive(Clone, Copy, Default)]
pub(crate) struct DispatchRange {
    pub offset: usize,
    pub len: u32,
}

/// Precomputed dispatch plan for a single univariate sumcheck round.
///
/// On large rounds, non-empty tiers launch separately (tier 0 uses 3-point SIMD
/// `fused3` when saturated; tiers 1..3 use 1-point parallel `grid.z = 3`).
/// On small/tail rounds (`merged_bs != 0`), all chunks from all tiers are merged
/// into ONE single `grid.z = 3` launch (`merged_seq`) to eliminate serial tier
/// wave latency.
#[derive(Clone, Copy, Default)]
pub(crate) struct UnivarRoundDispatch {
    pub seq_tiers: [DispatchRange; NUM_SEQ_TIERS],
    pub seq_tier_bs: [u32; NUM_SEQ_TIERS],
    pub seq_tier_fused3: [bool; NUM_SEQ_TIERS],
    pub merged_seq: DispatchRange,
    pub merged_bs: u32,
    pub gkr: DispatchRange,
}

/// Precomputed dispatch slices for the fused first-two-rounds bivariate pass.
#[derive(Clone, Copy, Default)]
pub(crate) struct BivRoundDispatch {
    pub seq_tiers: [DispatchRange; NUM_SEQ_TIERS],
    pub corner: DispatchRange,
}

/// 16-byte-aligned flat byte packer for batching all shard-init host→device
/// transfers into ONE single H2D copy + stream sync.
struct FlatPacker {
    bytes: Vec<u8>,
}

impl FlatPacker {
    fn new() -> Self {
        Self { bytes: Vec::with_capacity(1 << 18) }
    }

    fn push_slice<T: Copy>(&mut self, slice: &[T]) -> usize {
        let rem = self.bytes.len() & 15;
        if rem != 0 {
            self.bytes.resize(self.bytes.len() + (16 - rem), 0);
        }
        let off = self.bytes.len();
        let byte_len = std::mem::size_of_val(slice);
        if byte_len > 0 {
            // SAFETY: `T: Copy` POD `#[repr(C)]` types; reading raw bytes from an
            // initialized slice is valid for H2D upload of matching C structs.
            let src = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, byte_len) };
            self.bytes.extend_from_slice(src);
        }
        off
    }
}

pub(crate) struct ZeroCheckJaggedPoly<'b, K: Field> {
    pub data: Cow<'b, JaggedTraceMle<K, TaskScope>>,
    /// This shard's chips, as pointer-views into `machine_bytecode`.
    pub compiled: Vec<CompiledChipDevice>,
    /// Active fused PTX JIT uber-buckets for this shard.
    pub jit_buckets: Vec<Arc<JitUberBucket>>,
    /// The machine-wide flat bytecode the `compiled` views point into.
    pub machine_bytecode: Arc<MachineBytecode>,
    pub eq_adjustment: Ext,
    pub zeta: Point<Ext>,
    pub claim: Ext,
    /// Single flat device buffer owning ALL shard-static arrays, mutable
    /// `chip_geq_state`, and precomputed dispatch tables across all rounds.
    _shard_init_buf: Buffer<u8, TaskScope>,
    pub public_values_ptr: *const Felt,
    pub powers_of_alpha_ptr: *const Ext,
    pub gkr_powers_ptr: *const Ext,
    pub powers_of_lambda_ptr: *const Ext,
    pub chip_column_layouts_ptr: *const ChipColumnLayoutEntry,
    pub chip_gkr_info_ptr: *const ChipGkrInfoC,
    pub chip_geq_state_ptr: *mut VirtualGeqStateC,
    pub geq_chip_indices_ptr: *const u32,
    pub dispatch_base_ptr: *const BlockDispatchC,
    pub jit_dispatch_base_ptr: *const JitBlockDispatchC,
    /// Structural tracker of `column_heights` for fold lengths.
    pub layout_tracker: ShardLayoutTracker,
    /// Device-resident `ChipLayoutC[chip_idx]` updated on device after each fold.
    pub chip_layouts_dev: Buffer<ChipLayoutC, TaskScope>,
    /// Per-chip shift into the cluster's reversed `powers_of_alpha` table.
    pub chip_alpha_offset: Vec<u32>,
    /// Per-shard, per-tier static metadata and device pointers.
    pub seq_tiers: [SeqTierStatic; NUM_SEQ_TIERS],
    /// Contiguous pointer to all sequential chunks (tier 0..3 back-to-back) and
    /// worst-case `max_reg` across the shard, used for merged tail launches.
    pub all_seq_static_ptr: *const ChunkStaticC,
    pub shard_max_reg: u16,
    /// Per-chip padded-row adjustment computed on device at shard init.
    pub chip_pad_adj_dev: Buffer<Ext, TaskScope>,
    /// Number of sequential chips launched in `zerocheck_geq_corrections`.
    pub n_geq_chips: usize,
    /// Precomputed bivariate dispatch slices (used on round 0 when fused).
    pub biv_dispatch: BivRoundDispatch,
    /// Precomputed JIT bivariate dispatch `(range, block_size)` per bucket.
    pub jit_biv_dispatches: Vec<(DispatchRange, u32)>,
    /// Precomputed univariate dispatch slices indexed by `univar_round`.
    pub univar_dispatches: Vec<UnivarRoundDispatch>,
    /// Precomputed JIT univariate dispatch `(range, block_size)` per `[univar_round][bucket]`.
    pub jit_univar_dispatches: Vec<Vec<(DispatchRange, u32)>>,
    /// Current univariate round index (starts at 0; advances by 1 per univariate fold).
    pub univar_round: usize,
    /// Ping-pong device buffers holding the current round's `partial_lagrange`
    /// table, computed once at init and halved in place via pairwise addition.
    pub eq_buf_a: Buffer<Ext, TaskScope>,
    pub eq_buf_b: Buffer<Ext, TaskScope>,
    pub eq_cur_dim: u32,
    pub eq_in_a: bool,
    /// Reusable per-round partials scratch buffer (sized once at init).
    pub shared_output: Buffer<Ext, TaskScope>,
    /// Reusable 16-element totals scratch buffer (sized once at init).
    pub totals_buf: Buffer<Ext, TaskScope>,
    /// Fold-metadata scan bookkeeping (sized once per shard).
    pub scan_block_counter: Buffer<u32, TaskScope>,
    pub scan_flags: Buffer<u32, TaskScope>,
    pub scan_values: Buffer<u32, TaskScope>,
}

/// Shard-static data for one fused-kernel tier.
#[derive(Clone, Copy)]
pub(crate) struct SeqTierStatic {
    /// Device pointer into `_shard_init_buf` holding this tier's `ChunkStaticC` array.
    pub static_ptr: *const ChunkStaticC,
    /// Number of chunks in this tier.
    pub n_chunks: u32,
    /// Worst-case `max_reg` across all chunks in this tier.
    pub max_reg: u16,
}

/// Per-trace-element-type kernel selection. Round 0 uses `K = Felt`; rounds
/// 1+ use `K = Ext` after the trace is folded into the extension field.
pub(crate) trait EvalKernels<K: Field> {
    fn column_tile_kernel() -> KernelPtr;
    fn fused_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr;
    fn fused_sequential_fused3_kernel_for(max_reg_in_tier: u16) -> KernelPtr;
    fn gkr_sweep_kernel() -> KernelPtr;
    fn as_ext_ptr(ptr: *const K) -> Option<*const Ext>;
}

impl EvalKernels<Felt> for TaskScope {
    fn column_tile_kernel() -> KernelPtr {
        unsafe { zerocheck_column_tile_kb_kernel() }
    }
    fn fused_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
        unsafe {
            if max_reg_in_tier <= 8 {
                zerocheck_fused_sequential_kb_8_kernel()
            } else if max_reg_in_tier <= 16 {
                zerocheck_fused_sequential_kb_16_kernel()
            } else if max_reg_in_tier <= 32 {
                zerocheck_fused_sequential_kb_32_kernel()
            } else if max_reg_in_tier <= 64 {
                zerocheck_fused_sequential_kb_64_kernel()
            } else if max_reg_in_tier <= 128 {
                zerocheck_fused_sequential_kb_128_kernel()
            } else if max_reg_in_tier <= 256 {
                zerocheck_fused_sequential_kb_256_kernel()
            } else if max_reg_in_tier <= 512 {
                zerocheck_fused_sequential_kb_512_kernel()
            } else {
                zerocheck_fused_sequential_kb_1024_kernel()
            }
        }
    }
    fn fused_sequential_fused3_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
        unsafe {
            if max_reg_in_tier <= 8 {
                zerocheck_fused_sequential_fused3_kb_8_kernel()
            } else {
                debug_assert!(max_reg_in_tier <= 16);
                zerocheck_fused_sequential_fused3_kb_16_kernel()
            }
        }
    }
    fn gkr_sweep_kernel() -> KernelPtr {
        unsafe { zerocheck_gkr_sweep_kb_kernel() }
    }
    fn as_ext_ptr(_ptr: *const Felt) -> Option<*const Ext> {
        None
    }
}

impl EvalKernels<Ext> for TaskScope {
    fn column_tile_kernel() -> KernelPtr {
        unsafe { zerocheck_column_tile_ext_kernel() }
    }
    fn fused_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
        unsafe {
            if max_reg_in_tier <= 8 {
                zerocheck_fused_sequential_ext_8_kernel()
            } else if max_reg_in_tier <= 16 {
                zerocheck_fused_sequential_ext_16_kernel()
            } else if max_reg_in_tier <= 32 {
                zerocheck_fused_sequential_ext_32_kernel()
            } else if max_reg_in_tier <= 64 {
                zerocheck_fused_sequential_ext_64_kernel()
            } else if max_reg_in_tier <= 128 {
                zerocheck_fused_sequential_ext_128_kernel()
            } else if max_reg_in_tier <= 256 {
                zerocheck_fused_sequential_ext_256_kernel()
            } else if max_reg_in_tier <= 512 {
                zerocheck_fused_sequential_ext_512_kernel()
            } else {
                zerocheck_fused_sequential_ext_1024_kernel()
            }
        }
    }
    fn fused_sequential_fused3_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
        unsafe {
            if max_reg_in_tier <= 8 {
                zerocheck_fused_sequential_fused3_ext_8_kernel()
            } else {
                debug_assert!(max_reg_in_tier <= 16);
                zerocheck_fused_sequential_fused3_ext_16_kernel()
            }
        }
    }
    fn gkr_sweep_kernel() -> KernelPtr {
        unsafe { zerocheck_gkr_sweep_ext_kernel() }
    }
    fn as_ext_ptr(ptr: *const Ext) -> Option<*const Ext> {
        Some(ptr)
    }
}

#[inline]
fn jit_biv_block_size(max_reg: u16, max_quad: u32) -> u32 {
    if max_quad <= 32 {
        32
    } else if max_quad <= 64 {
        64
    } else if max_reg <= 16 {
        256
    } else {
        128
    }
}

#[inline]
fn jit_ext_block_size(max_row: u32) -> u32 {
    if max_row <= 32 {
        32
    } else if max_row <= 64 {
        64
    } else {
        128
    }
}

#[inline]
fn univar_block_size_for(max_reg: u16) -> u32 {
    if max_reg > 32 {
        64
    } else {
        128
    }
}

#[inline]
fn biv_block_size_for(max_reg: u16) -> u32 {
    if max_reg > 32 {
        64
    } else if max_reg > 16 {
        128
    } else {
        256
    }
}

const BIV_ROWS_PER_THREAD: u32 = 1;
const GKR_BLOCK_SIZE: u32 = 256;

// ============================================================================
// Build the initial poly state for round 0.
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn initialize_zerocheck_poly<'b, A>(
    data: &'b JaggedTraceMle<Felt, TaskScope>,
    chips: &BTreeSet<Chip<Felt, A>>,
    compiled_chips_dev: Vec<CompiledChipDevice>,
    jit_plan: ShardJitPlan,
    machine_bytecode: Arc<MachineBytecode>,
    data_input_heights: &[u32],
    initial_heights: Vec<u32>,
    public_values: Vec<Felt>,
    powers_of_alpha: Vec<Ext>,
    gkr_powers: Vec<Ext>,
    powers_of_lambda: Vec<Ext>,
    zeta: Point<Ext>,
    claim: Ext,
    use_fused_first_rounds: bool,
    max_log_row_count: u32,
) -> ZeroCheckJaggedPoly<'b, Felt>
where
    A: MachineAir<Felt>,
{
    let scope = data.dense().backend();
    let n_chips = chips.len();

    let layout_tracker = build_layout_tracker(chips, data, data_input_heights);
    let chip_column_layouts_host = build_chip_column_layouts(chips);

    let max_num_constraints =
        chips.iter().map(|c| c.num_constraints).max().unwrap_or(1).max(1) as u32;
    let chip_alpha_offset: Vec<u32> =
        chips.iter().map(|c| max_num_constraints - c.num_constraints as u32).collect();

    // ---- Partition Sequential chunks into 4 MAX_REGS tiers ----
    let (tier_statics_host, tier_chip_indices, tier_max_regs) =
        build_seq_tiers_host(&compiled_chips_dev, &chip_alpha_offset);

    // ---- Per-chip GKR info & active chips ----
    let chip_gkr_info_host: Vec<ChipGkrInfoC> = compiled_chips_dev
        .iter()
        .map(|chip| ChipGkrInfoC { main_width: chip.main_width, prep_width: chip.prep_width })
        .collect();
    let gkr_active_chips: Vec<u32> = compiled_chips_dev
        .iter()
        .filter(|chip| chip.main_width + chip.prep_width > 0)
        .filter(|chip| {
            let has_seq_carrier =
                chip.chunks.iter().any(|c| matches!(c.kind, ChunkKind::Sequential));
            chip_uses_decoupled_gkr(chip.main_width, chip.prep_width) || !has_seq_carrier
        })
        .map(|chip| chip.chip_idx)
        .collect();

    // ---- Per-chip geq state & candidate chips ----
    let num_vars = zeta.dimension() as u32;
    let geq_state_host: Vec<VirtualGeqStateC> = initial_heights
        .iter()
        .map(|&h| VirtualGeqStateC {
            threshold: h,
            num_vars,
            geq_coefficient: Ext::one(),
            eq_coefficient: Ext::zero(),
        })
        .collect();
    // Every chip with a Sequential carrier is included; chips whose pad_adj
    // evaluates to zero early-exit immediately inside the geq kernel.
    let geq_chip_indices_host: Vec<u32> = compiled_chips_dev
        .iter()
        .filter(|chip| chip.chunks.iter().any(|c| matches!(c.kind, ChunkKind::Sequential)))
        .map(|chip| chip.chip_idx)
        .collect();
    let n_geq_chips = geq_chip_indices_host.len();

    // ---- Chip -> flat sequential chunk index map for on-device pad_adj reduction ----
    // Concatenate tier 0..3 `ChunkStaticC` into ONE contiguous array so small tail
    // rounds can launch all tiers in a single merged `grid.z = 3` kernel call.
    let mut tier_chunk_off = [0u32; NUM_SEQ_TIERS];
    let mut total_seq_chunks = 0u32;
    let mut all_seq_statics_host: Vec<ChunkStaticC> = Vec::new();
    let mut all_seq_chip_indices: Vec<u32> = Vec::new();
    let mut per_chip_chunks: Vec<Vec<u32>> = vec![Vec::new(); n_chips];
    let shard_max_reg: u16 = tier_max_regs.iter().copied().max().unwrap_or(0);
    for t in 0..NUM_SEQ_TIERS {
        tier_chunk_off[t] = total_seq_chunks;
        for (local_idx, &chip_idx) in tier_chip_indices[t].iter().enumerate() {
            per_chip_chunks[chip_idx as usize].push(total_seq_chunks + local_idx as u32);
        }
        all_seq_statics_host.extend_from_slice(&tier_statics_host[t]);
        all_seq_chip_indices.extend_from_slice(&tier_chip_indices[t]);
        total_seq_chunks += tier_statics_host[t].len() as u32;
    }
    let mut chip_chunk_offsets: Vec<u32> = Vec::with_capacity(n_chips + 1);
    let mut chip_chunk_indices: Vec<u32> = Vec::with_capacity(total_seq_chunks as usize);
    chip_chunk_offsets.push(0);
    for list in &per_chip_chunks {
        chip_chunk_indices.extend_from_slice(list);
        chip_chunk_offsets.push(chip_chunk_indices.len() as u32);
    }

    // ---- Precompute ALL rounds' BlockDispatchC tables deterministically ----
    //
    // `ShardLayoutTracker::fold()` depends only on the initial heights, so
    // every round's dispatch table is known up front. Packing all of them into
    // the single shard-init upload eliminates 40+ per-round H2D stream syncs.
    let mut all_dispatches: Vec<BlockDispatchC> = Vec::new();
    let mut all_jit_dispatches: Vec<JitBlockDispatchC> = Vec::new();
    let mut max_slots: usize = 0;

    let mut sim_tracker = ShardLayoutTracker {
        chip_prep_h_pair: layout_tracker.chip_prep_h_pair.clone(),
        chip_main_h_pair: layout_tracker.chip_main_h_pair.clone(),
        prep_padding_h_pair: layout_tracker.prep_padding_h_pair.clone(),
        main_padding_h_pair: layout_tracker.main_padding_h_pair.clone(),
        chip_prep_w: layout_tracker.chip_prep_w.clone(),
        chip_main_w: layout_tracker.chip_main_w.clone(),
    };

    let n_jit_buckets = jit_plan.buckets.len();
    let mut biv_dispatch = BivRoundDispatch::default();
    let mut jit_biv_dispatches: Vec<(DispatchRange, u32)> = Vec::with_capacity(n_jit_buckets);
    if use_fused_first_rounds {
        let mut node_slots = 0usize;
        // Precompute fused PTX JIT uber-bucket dispatches for round 0 bivariate.
        for b in 0..n_jit_buckets {
            let start = all_jit_dispatches.len();
            let max_quad = jit_plan.bucket_chunks[b]
                .iter()
                .map(|&(chip_idx, _)| {
                    sim_tracker.chip_height_elements(chip_idx as usize).div_ceil(4)
                })
                .max()
                .unwrap_or(0);
            let bs = jit_biv_block_size(jit_plan.buckets[b].max_reg, max_quad);
            let tile = bs;
            for &(chip_idx, local_cid) in &jit_plan.bucket_chunks[b] {
                let quad_count = sim_tracker.chip_height_elements(chip_idx as usize).div_ceil(4);
                if quad_count == 0 {
                    continue;
                }
                let alpha_offset = chip_alpha_offset[chip_idx as usize];
                let mut row_offset = 0u32;
                while row_offset < quad_count {
                    let n_rows = (quad_count - row_offset).min(tile);
                    all_jit_dispatches.push(JitBlockDispatchC {
                        local_chunk_id: local_cid,
                        chip_idx,
                        row_offset,
                        n_rows,
                        alpha_offset,
                    });
                    row_offset += tile;
                }
            }
            let len = (all_jit_dispatches.len() - start) as u32;
            jit_biv_dispatches.push((DispatchRange { offset: start, len }, bs));
            node_slots += len as usize * 12;
        }
        // Fallback interpreter tiers only include non-JIT chips.
        for t in 0..NUM_SEQ_TIERS {
            let start = all_dispatches.len();
            let tile = biv_block_size_for(tier_max_regs[t]) * BIV_ROWS_PER_THREAD;
            for (chunk_idx_in_tier, &chip_idx) in tier_chip_indices[t].iter().enumerate() {
                if jit_plan.chip_is_jit[chip_idx as usize] {
                    continue;
                }
                let quad_count = sim_tracker.chip_height_elements(chip_idx as usize).div_ceil(4);
                if quad_count == 0 {
                    continue;
                }
                let mut row_offset = 0u32;
                while row_offset < quad_count {
                    let n_rows = (quad_count - row_offset).min(tile);
                    all_dispatches.push(BlockDispatchC {
                        chunk_id: chunk_idx_in_tier as u32,
                        row_offset,
                        n_rows,
                    });
                    row_offset += tile;
                }
            }
            let len = (all_dispatches.len() - start) as u32;
            biv_dispatch.seq_tiers[t] = DispatchRange { offset: start, len };
            node_slots += len as usize * 12;
        }
        node_slots += n_geq_chips * 12;

        let corner_start = all_dispatches.len();
        let gkr_tile = GKR_BLOCK_SIZE * BIV_ROWS_PER_THREAD;
        for chip in compiled_chips_dev.iter() {
            if chip.main_width + chip.prep_width == 0 {
                continue;
            }
            let quad_count = sim_tracker.chip_height_elements(chip.chip_idx as usize).div_ceil(4);
            if quad_count == 0 {
                continue;
            }
            let mut row_offset = 0u32;
            while row_offset < quad_count {
                let n_rows = (quad_count - row_offset).min(gkr_tile);
                all_dispatches.push(BlockDispatchC { chunk_id: chip.chip_idx, row_offset, n_rows });
                row_offset += gkr_tile;
            }
        }
        let corner_len = (all_dispatches.len() - corner_start) as u32;
        biv_dispatch.corner = DispatchRange { offset: corner_start, len: corner_len };
        max_slots = max_slots.max(node_slots + corner_len as usize * 4);

        sim_tracker.fold();
        sim_tracker.fold();
    }

    let num_univar_rounds = if use_fused_first_rounds {
        max_log_row_count.saturating_sub(2) as usize
    } else {
        max_log_row_count as usize
    };
    let mut univar_dispatches = Vec::with_capacity(num_univar_rounds);
    let mut jit_univar_dispatches: Vec<Vec<(DispatchRange, u32)>> =
        Vec::with_capacity(num_univar_rounds);
    const CT_BLOCK_SIZE: u32 = 128;
    const CT_MAX_GRID: u32 = 4096;
    for round_idx in 0..num_univar_rounds {
        let mut rd = UnivarRoundDispatch::default();
        let mut slots = 0usize;
        // JIT univariate kernels are `ext_t` (`K = Ext`); when legacy round 0
        // runs with `K = Felt`, round_idx == 0 uses the interpreter tiers.
        // Also, on tiny tail rounds of many-bucket shards (e.g. Core with 14+
        // buckets at row_count <= 128), one single merged interpreter launch
        // beats launching 14+ tiny 1-block JIT buckets sequentially.
        let all_chips_max_row: u32 =
            (0..n_chips).map(|c| sim_tracker.chip_height_elements(c) / 2).max().unwrap_or(0);
        let use_jit_this_round = (use_fused_first_rounds || round_idx > 0)
            && !(n_jit_buckets > 6 && all_chips_max_row <= 128);
        let mut round_jit_disps =
            Vec::with_capacity(if use_jit_this_round { n_jit_buckets } else { 0 });
        if use_jit_this_round {
            for b in 0..n_jit_buckets {
                let start = all_jit_dispatches.len();
                let max_row = jit_plan.bucket_chunks[b]
                    .iter()
                    .map(|&(chip_idx, _)| sim_tracker.chip_height_elements(chip_idx as usize) / 2)
                    .max()
                    .unwrap_or(0);
                let bs = jit_ext_block_size(max_row);
                for &(chip_idx, local_cid) in &jit_plan.bucket_chunks[b] {
                    let row_count = sim_tracker.chip_height_elements(chip_idx as usize) / 2;
                    if row_count == 0 {
                        continue;
                    }
                    let tile = if row_count >= 8192 { bs * 2 } else { bs };
                    let alpha_offset = chip_alpha_offset[chip_idx as usize];
                    let mut row_offset = 0u32;
                    while row_offset < row_count {
                        let n_rows = (row_count - row_offset).min(tile);
                        all_jit_dispatches.push(JitBlockDispatchC {
                            local_chunk_id: local_cid,
                            chip_idx,
                            row_offset,
                            n_rows,
                            alpha_offset,
                        });
                        row_offset += tile;
                    }
                }
                let len = (all_jit_dispatches.len() - start) as u32;
                round_jit_disps.push((DispatchRange { offset: start, len }, bs));
                slots += len as usize * 3;
            }
        }
        jit_univar_dispatches.push(round_jit_disps);

        let max_row_count: u32 = (0..n_chips)
            .filter(|&c| !(use_jit_this_round && jit_plan.chip_is_jit[c]))
            .map(|c| sim_tracker.chip_height_elements(c) / 2)
            .max()
            .unwrap_or(0);

        // Estimate total blocks across all fallback interpreter tiers at 1 row/thread
        // to decide between a single merged `grid.z = 3` launch vs per-tier launches.
        let merged_bs = if max_row_count <= 32 {
            32
        } else if max_row_count <= 64 {
            64
        } else {
            univar_block_size_for(shard_max_reg)
        };
        let mut est_merged_blocks = 0u32;
        for &chip_idx in &all_seq_chip_indices {
            if use_jit_this_round && jit_plan.chip_is_jit[chip_idx as usize] {
                continue;
            }
            let row_count = sim_tracker.chip_height_elements(chip_idx as usize) / 2;
            est_merged_blocks += row_count.div_ceil(merged_bs);
        }

        if est_merged_blocks > 0 && (max_row_count <= 256 || est_merged_blocks <= 96) {
            let start = all_dispatches.len();
            let tile = merged_bs;
            for (flat_chunk_id, &chip_idx) in all_seq_chip_indices.iter().enumerate() {
                if use_jit_this_round && jit_plan.chip_is_jit[chip_idx as usize] {
                    continue;
                }
                let row_count = sim_tracker.chip_height_elements(chip_idx as usize) / 2;
                if row_count == 0 {
                    continue;
                }
                let mut row_offset = 0u32;
                while row_offset < row_count {
                    let n_rows = (row_count - row_offset).min(tile);
                    all_dispatches.push(BlockDispatchC {
                        chunk_id: flat_chunk_id as u32,
                        row_offset,
                        n_rows,
                    });
                    row_offset += tile;
                }
            }
            let len = (all_dispatches.len() - start) as u32;
            rd.merged_seq = DispatchRange { offset: start, len };
            rd.merged_bs = merged_bs;
            slots += len as usize * 3;
        } else if est_merged_blocks > 0 {
            for t in 0..NUM_SEQ_TIERS {
                let start = all_dispatches.len();
                let bs = univar_block_size_for(tier_max_regs[t]);
                for (chunk_idx_in_tier, &chip_idx) in tier_chip_indices[t].iter().enumerate() {
                    if use_jit_this_round && jit_plan.chip_is_jit[chip_idx as usize] {
                        continue;
                    }
                    let row_count = sim_tracker.chip_height_elements(chip_idx as usize) / 2;
                    if row_count == 0 {
                        continue;
                    }
                    // Use 2 rows/thread only when row_count is large enough to
                    // saturate SMs; drop to 1 row/thread below 8192 so we never
                    // serialize rows on idle SMs.
                    let tile = if row_count >= 8192 { bs * 2 } else { bs };
                    let mut row_offset = 0u32;
                    while row_offset < row_count {
                        let n_rows = (row_count - row_offset).min(tile);
                        all_dispatches.push(BlockDispatchC {
                            chunk_id: chunk_idx_in_tier as u32,
                            row_offset,
                            n_rows,
                        });
                        row_offset += tile;
                    }
                }
                let len = (all_dispatches.len() - start) as u32;
                rd.seq_tiers[t] = DispatchRange { offset: start, len };
                rd.seq_tier_bs[t] = bs;
                // Use 3-point SIMD fused3 for small-reg tier 0 (max_reg <= 16)
                // when there are enough blocks to saturate SMs; otherwise use
                // 1-pt parallel `grid.z = 3`.
                rd.seq_tier_fused3[t] = t == 0 && tier_max_regs[t] <= 16 && len >= 128;
                slots += len as usize * 3;
            }
        }
        // Account for any ColumnTile chunks in slot budget.
        for chip in compiled_chips_dev.iter() {
            let row_count = sim_tracker.chip_height_elements(chip.chip_idx as usize) / 2;
            if row_count == 0 {
                continue;
            }
            for chunk in chip.chunks.iter() {
                if let ChunkKind::ColumnTile = chunk.kind {
                    let total = chunk.n_terms as u64 * row_count as u64;
                    let n_blocks = if total == 0 {
                        0
                    } else {
                        total.div_ceil(CT_BLOCK_SIZE as u64).min(CT_MAX_GRID as u64).max(1) as usize
                    };
                    slots += n_blocks * 3;
                }
            }
        }
        slots += n_geq_chips * 3;

        let gkr_start = all_dispatches.len();
        for &chip_idx in gkr_active_chips.iter() {
            let row_count = sim_tracker.chip_height_elements(chip_idx as usize) / 2;
            if row_count == 0 {
                continue;
            }
            let gkr_tile = if row_count >= 8192 { GKR_BLOCK_SIZE * 2 } else { GKR_BLOCK_SIZE };
            let mut row_offset = 0u32;
            while row_offset < row_count {
                let n_rows = (row_count - row_offset).min(gkr_tile);
                all_dispatches.push(BlockDispatchC { chunk_id: chip_idx, row_offset, n_rows });
                row_offset += gkr_tile;
            }
        }
        let gkr_len = (all_dispatches.len() - gkr_start) as u32;
        rd.gkr = DispatchRange { offset: gkr_start, len: gkr_len };
        slots += gkr_len as usize * 3;
        max_slots = max_slots.max(slots);

        univar_dispatches.push(rd);
        sim_tracker.fold();
    }

    // ---- Pack ALL shard-init host slices into ONE single H2D upload ----
    let mut packer = FlatPacker::new();
    let off_chip_col_layouts = packer.push_slice(&chip_column_layouts_host);
    let off_public_values = packer.push_slice(&public_values);
    let off_powers_of_alpha = packer.push_slice(&powers_of_alpha);
    let off_gkr_powers = packer.push_slice(&gkr_powers);
    let off_powers_of_lambda = packer.push_slice(&powers_of_lambda);
    let off_zeta = packer.push_slice(zeta.values());
    let off_all_seq_statics = packer.push_slice(&all_seq_statics_host);
    let off_chip_gkr_info = packer.push_slice(&chip_gkr_info_host);
    let off_geq_state = packer.push_slice(&geq_state_host);
    let off_geq_chip_indices = packer.push_slice(&geq_chip_indices_host);
    let off_chip_chunk_offsets = packer.push_slice(&chip_chunk_offsets);
    let off_chip_chunk_indices = packer.push_slice(&chip_chunk_indices);
    let off_dispatches = packer.push_slice(&all_dispatches);
    let off_jit_dispatches = packer.push_slice(&all_jit_dispatches);
    if packer.bytes.is_empty() {
        packer.bytes.resize(16, 0);
    }

    let shard_init_buf = DeviceBuffer::from_host_slice(&packer.bytes, scope).unwrap().into_inner();
    let base = shard_init_buf.as_ptr();
    let base_mut = base as *mut u8;

    let chip_column_layouts_ptr =
        unsafe { base.add(off_chip_col_layouts) as *const ChipColumnLayoutEntry };
    let public_values_ptr = unsafe { base.add(off_public_values) as *const Felt };
    let powers_of_alpha_ptr = unsafe { base.add(off_powers_of_alpha) as *const Ext };
    let gkr_powers_ptr = unsafe { base.add(off_gkr_powers) as *const Ext };
    let powers_of_lambda_ptr = unsafe { base.add(off_powers_of_lambda) as *const Ext };
    let zeta_dev_ptr = unsafe { base.add(off_zeta) as *const Ext };
    let all_seq_static_ptr = unsafe { base.add(off_all_seq_statics) as *const ChunkStaticC };
    let chip_gkr_info_ptr = unsafe { base.add(off_chip_gkr_info) as *const ChipGkrInfoC };
    let chip_geq_state_ptr = unsafe { base_mut.add(off_geq_state) as *mut VirtualGeqStateC };
    let geq_chip_indices_ptr = unsafe { base.add(off_geq_chip_indices) as *const u32 };
    let chip_chunk_offsets_ptr = unsafe { base.add(off_chip_chunk_offsets) as *const u32 };
    let chip_chunk_indices_ptr = unsafe { base.add(off_chip_chunk_indices) as *const u32 };
    let dispatch_base_ptr = unsafe { base.add(off_dispatches) as *const BlockDispatchC };
    let jit_dispatch_base_ptr = unsafe { base.add(off_jit_dispatches) as *const JitBlockDispatchC };

    let seq_tiers: [SeqTierStatic; NUM_SEQ_TIERS] = std::array::from_fn(|t| SeqTierStatic {
        static_ptr: unsafe { all_seq_static_ptr.add(tier_chunk_off[t] as usize) },
        n_chunks: tier_statics_host[t].len() as u32,
        max_reg: tier_max_regs[t],
    });

    // ---- Launch initial chip layouts kernel ----
    let mut chip_layouts_dev =
        Buffer::<ChipLayoutC, _>::with_capacity_in(n_chips.max(1), scope.clone());
    unsafe { chip_layouts_dev.assume_init() };
    launch_chip_layouts_kernel(
        data,
        chip_column_layouts_ptr,
        n_chips as u32,
        &mut chip_layouts_dev,
    );

    // ---- Compute per-chip `padded_row_adjustment` completely on device ----
    let mut chip_pad_adj_dev = Buffer::<Ext, _>::with_capacity_in(n_chips.max(1), scope.clone());
    unsafe { chip_pad_adj_dev.assume_init() };
    if n_chips > 0 {
        let mut per_chunk_pad_adj =
            Buffer::<Ext, _>::with_capacity_in((total_seq_chunks as usize).max(1), scope.clone());
        unsafe { per_chunk_pad_adj.assume_init() };
        const PAD_ADJ_BLOCK_SIZE: u32 = 64;
        for t in 0..NUM_SEQ_TIERS {
            let n_chunks = seq_tiers[t].n_chunks;
            if n_chunks == 0 {
                continue;
            }
            let n_blocks = n_chunks.div_ceil(PAD_ADJ_BLOCK_SIZE);
            unsafe {
                let out_ptr = per_chunk_pad_adj.as_mut_ptr().add(tier_chunk_off[t] as usize);
                let args = args!(
                    seq_tiers[t].static_ptr,
                    n_chunks,
                    public_values_ptr,
                    powers_of_alpha_ptr,
                    out_ptr
                );
                scope
                    .launch_kernel(
                        pad_adj_kernel_for(seq_tiers[t].max_reg),
                        (n_blocks, 1u32, 1u32),
                        (PAD_ADJ_BLOCK_SIZE, 1u32, 1u32),
                        &args,
                        0,
                    )
                    .unwrap();
            }
        }
        const REDUCE_BS: u32 = 128;
        let reduce_blocks = (n_chips as u32).div_ceil(REDUCE_BS);
        unsafe {
            let args = args!(
                per_chunk_pad_adj.as_ptr(),
                chip_chunk_offsets_ptr,
                chip_chunk_indices_ptr,
                (n_chips as u32),
                chip_pad_adj_dev.as_mut_ptr()
            );
            scope
                .launch_kernel(
                    zerocheck_reduce_pad_adj_kernel(),
                    (reduce_blocks, 1u32, 1u32),
                    (REDUCE_BS, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- Compute initial `partial_lagrange` table once on device ----
    let initial_eq_dim: u32 = if use_fused_first_rounds {
        num_vars.saturating_sub(2)
    } else {
        num_vars.saturating_sub(1)
    };
    let eq_len_a = 1usize << initial_eq_dim;
    let eq_len_b = (eq_len_a >> 1).max(1);
    let mut eq_buf_a = Buffer::<Ext, _>::with_capacity_in(eq_len_a, scope.clone());
    let mut eq_buf_b = Buffer::<Ext, _>::with_capacity_in(eq_len_b, scope.clone());
    unsafe {
        eq_buf_a.assume_init();
        eq_buf_b.assume_init();
        let dim = initial_eq_dim as usize;
        let grid_dim = if dim <= 10 { 1u32 } else { 1u32 << (dim - 10) };
        let args = args!(eq_buf_a.as_mut_ptr(), zeta_dev_ptr, dim);
        scope
            .launch_kernel(partial_lagrange_koala_bear_extension(), grid_dim, 256u32, &args, 0)
            .unwrap();
    }

    // ---- Reusable per-round output & totals scratch buffers ----
    let mut shared_output = Buffer::<Ext, _>::with_capacity_in(max_slots.max(1), scope.clone());
    let mut totals_buf = Buffer::<Ext, _>::with_capacity_in(16, scope.clone());
    unsafe {
        shared_output.assume_init();
        totals_buf.assume_init();
    }

    // ---- Fold-metadata scan bookkeeping ----
    let section_size =
        unsafe { sp1_gpu_cudart::sys::kernels::jagged_fold_metadata_section_size() } as usize;
    let initial_n_blocks = data.column_heights.len().div_ceil(section_size).max(1);
    let scan_block_counter = Buffer::<u32, _>::with_capacity_in(1, scope.clone());
    let scan_flags = Buffer::<u32, _>::with_capacity_in(initial_n_blocks + 1, scope.clone());
    let scan_values = Buffer::<u32, _>::with_capacity_in(initial_n_blocks + 1, scope.clone());

    ZeroCheckJaggedPoly {
        data: Cow::Borrowed(data),
        compiled: compiled_chips_dev,
        jit_buckets: jit_plan.buckets,
        machine_bytecode,
        eq_adjustment: Ext::one(),
        zeta,
        claim,
        _shard_init_buf: shard_init_buf,
        public_values_ptr,
        powers_of_alpha_ptr,
        gkr_powers_ptr,
        powers_of_lambda_ptr,
        chip_column_layouts_ptr,
        chip_gkr_info_ptr,
        chip_geq_state_ptr,
        geq_chip_indices_ptr,
        dispatch_base_ptr,
        jit_dispatch_base_ptr,
        layout_tracker,
        chip_layouts_dev,
        chip_alpha_offset,
        seq_tiers,
        all_seq_static_ptr,
        shard_max_reg,
        chip_pad_adj_dev,
        n_geq_chips,
        biv_dispatch,
        jit_biv_dispatches,
        univar_dispatches,
        jit_univar_dispatches,
        univar_round: 0,
        eq_buf_a,
        eq_buf_b,
        eq_cur_dim: initial_eq_dim,
        eq_in_a: true,
        shared_output,
        totals_buf,
        scan_block_counter,
        scan_flags,
        scan_values,
    }
}

/// Halve the device-resident `partial_lagrange` table via pairwise sums until
/// its dimension matches `target_dim`, returning its device pointer.
fn ensure_eq_for_dim<K: Field>(
    poly: &mut ZeroCheckJaggedPoly<'_, K>,
    target_dim: u32,
) -> *const Ext {
    while poly.eq_cur_dim > target_dim {
        let out_len = 1u32 << (poly.eq_cur_dim - 1);
        let (src_ptr, dst_ptr) = if poly.eq_in_a {
            (poly.eq_buf_a.as_ptr(), poly.eq_buf_b.as_mut_ptr())
        } else {
            (poly.eq_buf_b.as_ptr(), poly.eq_buf_a.as_mut_ptr())
        };
        const BS: u32 = 256;
        let n_blocks = out_len.div_ceil(BS).clamp(1, 1024);
        let backend = poly.data.backend();
        unsafe {
            let args = args!(src_ptr, dst_ptr, out_len);
            backend
                .launch_kernel(
                    zerocheck_fold_partial_lagrange_kernel(),
                    (n_blocks, 1u32, 1u32),
                    (BS, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
        poly.eq_in_a = !poly.eq_in_a;
        poly.eq_cur_dim -= 1;
    }
    debug_assert_eq!(poly.eq_cur_dim, target_dim);
    if poly.eq_in_a {
        poly.eq_buf_a.as_ptr()
    } else {
        poly.eq_buf_b.as_ptr()
    }
}

// ============================================================================
// Per-shard 4-tier construction (host-side, packed into `_shard_init_buf`).
// ============================================================================

/// Per-chip total GKR width (`main_width + prep_width`) above which we use
/// the dedicated `zerocheck_gkr_sweep` kernel instead of the inline carrier loop.
pub(crate) const WIDE_GKR_THRESHOLD: u32 = 256;

pub(crate) fn chip_uses_decoupled_gkr(main_width: u32, prep_width: u32) -> bool {
    main_width + prep_width > WIDE_GKR_THRESHOLD
}

fn build_seq_tiers_host(
    compiled: &[CompiledChipDevice],
    chip_alpha_offset: &[u32],
) -> ([Vec<ChunkStaticC>; NUM_SEQ_TIERS], [Vec<u32>; NUM_SEQ_TIERS], [u16; NUM_SEQ_TIERS]) {
    let mut statics: [Vec<ChunkStaticC>; NUM_SEQ_TIERS] = std::array::from_fn(|_| Vec::new());
    let mut chip_indices: [Vec<u32>; NUM_SEQ_TIERS] = std::array::from_fn(|_| Vec::new());
    let mut max_regs = [0u16; NUM_SEQ_TIERS];

    for chip in compiled.iter() {
        let chip_idx = chip.chip_idx;
        let decoupled = chip_uses_decoupled_gkr(chip.main_width, chip.prep_width);
        for chunk in chip.chunks.iter() {
            if !matches!(chunk.kind, ChunkKind::Sequential) {
                continue;
            }
            let tier: usize = if chunk.max_reg <= 16 {
                0
            } else if chunk.max_reg <= 32 {
                1
            } else if chunk.max_reg <= 64 {
                2
            } else {
                3
            };
            max_regs[tier] = max_regs[tier].max(chunk.max_reg);
            chip_indices[tier].push(chip_idx);
            statics[tier].push(ChunkStaticC {
                instrs: chunk.instrs,
                leaves: chunk.leaves,
                consts: chunk.consts,
                publics: chunk.publics,
                assert_regs: chunk.assert_regs,
                assert_alphas: chunk.assert_alphas,
                n_instrs: chunk.n_instrs,
                n_asserts: chunk.n_asserts,
                chip_idx,
                gkr_main_width: if decoupled { 0 } else { chunk.gkr_main_width },
                gkr_prep_width: if decoupled { 0 } else { chunk.gkr_prep_width },
                chip_alpha_offset: chip_alpha_offset[chip_idx as usize],
            });
        }
    }

    (statics, chip_indices, max_regs)
}

/// Pick the `zerocheck_pad_adj` template that covers a tier's worst-case
/// register footprint.
fn pad_adj_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
    unsafe {
        if max_reg_in_tier <= 8 {
            zerocheck_pad_adj_8_kernel()
        } else if max_reg_in_tier <= 16 {
            zerocheck_pad_adj_16_kernel()
        } else if max_reg_in_tier <= 32 {
            zerocheck_pad_adj_32_kernel()
        } else if max_reg_in_tier <= 64 {
            zerocheck_pad_adj_64_kernel()
        } else if max_reg_in_tier <= 128 {
            zerocheck_pad_adj_128_kernel()
        } else if max_reg_in_tier <= 256 {
            zerocheck_pad_adj_256_kernel()
        } else if max_reg_in_tier <= 512 {
            zerocheck_pad_adj_512_kernel()
        } else {
            zerocheck_pad_adj_1024_kernel()
        }
    }
}

/// Build the shard-static `ChipColumnLayoutEntry` array.
fn build_chip_column_layouts<A>(chips: &BTreeSet<Chip<Felt, A>>) -> Vec<ChipColumnLayoutEntry>
where
    A: MachineAir<Felt>,
{
    let total_prep_widths: usize = chips.iter().map(|c| c.preprocessed_width()).sum();
    let main_section_start_col: usize = total_prep_widths + 1;

    let mut out = Vec::with_capacity(chips.len());
    let mut cum_prep: usize = 0;
    let mut cum_main: usize = 0;
    for chip in chips.iter() {
        let prep_w = chip.preprocessed_width() as u32;
        let main_w = chip.width() as u32;
        out.push(ChipColumnLayoutEntry {
            prep_col_idx: cum_prep as u32,
            main_col_idx: (main_section_start_col + cum_main) as u32,
            prep_width: prep_w,
            main_width: main_w,
        });
        cum_prep += prep_w as usize;
        cum_main += main_w as usize;
    }
    out
}

/// Launch the device chip-layouts kernel — reads device-resident
/// `start_indices` + `column_heights` at sparse per-chip positions, writes
/// `chip_layouts_dev[chip_idx]`. Async on the stream; no host sync.
fn launch_chip_layouts_kernel<K: Field>(
    data: &JaggedTraceMle<K, TaskScope>,
    chip_column_layouts_ptr: *const ChipColumnLayoutEntry,
    n_chips: u32,
    chip_layouts_dev: &mut Buffer<ChipLayoutC, TaskScope>,
) {
    if n_chips == 0 {
        return;
    }
    let scope = data.dense().backend();
    const BLOCK: u32 = 128;
    let n_blocks = n_chips.div_ceil(BLOCK);
    unsafe {
        let args = args!(
            data.0.start_indices.as_ptr(),
            data.0.column_heights.as_ptr(),
            chip_column_layouts_ptr,
            n_chips,
            chip_layouts_dev.as_mut_ptr()
        );
        scope
            .launch_kernel(
                sp1_gpu_cudart::sys::kernels::jagged_chip_layouts_kernel(),
                (n_blocks, 1u32, 1u32),
                (BLOCK, 1u32, 1u32),
                &args,
                0,
            )
            .unwrap();
    }
}

/// Build the initial `ShardLayoutTracker` using the already-downloaded
/// `column_heights` slice (no duplicate D2H sync).
fn build_layout_tracker<A>(
    chips: &BTreeSet<Chip<Felt, A>>,
    data: &JaggedTraceMle<Felt, TaskScope>,
    column_heights: &[u32],
) -> ShardLayoutTracker
where
    A: MachineAir<Felt>,
{
    let chip_prep_w: Vec<u32> = chips.iter().map(|c| c.preprocessed_width() as u32).collect();
    let chip_main_w: Vec<u32> = chips.iter().map(|c| c.width() as u32).collect();
    let chip_prep_h_pair: Vec<u32> = chips
        .iter()
        .map(|chip| {
            if chip.preprocessed_width() > 0 {
                let off = data.dense_data.preprocessed_table_index.get(chip.name()).unwrap();
                (off.poly_size as u32) / 2
            } else {
                0
            }
        })
        .collect();
    let chip_main_h_pair: Vec<u32> = chips
        .iter()
        .map(|chip| {
            if chip.width() > 0 {
                let off = data.dense_data.main_table_index.get(chip.name()).unwrap();
                (off.poly_size as u32) / 2
            } else {
                0
            }
        })
        .collect();

    let n_prep_padding = data.dense_data.prep_padding_col_count;
    let n_main_padding = data.dense_data.main_padding_col_count;
    let total_prep_w: usize = chip_prep_w.iter().sum::<u32>() as usize;
    let total_main_w: usize = chip_main_w.iter().sum::<u32>() as usize;

    debug_assert_eq!(
        column_heights.len(),
        total_prep_w + n_prep_padding + total_main_w + n_main_padding,
        "TraceDenseData padding col counts disagree with column_heights structure",
    );
    let prep_padding_start = total_prep_w;
    let prep_padding_end = prep_padding_start + n_prep_padding;
    let main_padding_start = prep_padding_end + total_main_w;
    let prep_padding_h_pair: Vec<u32> =
        column_heights[prep_padding_start..prep_padding_end].to_vec();
    let main_padding_h_pair: Vec<u32> = column_heights[main_padding_start..].to_vec();

    ShardLayoutTracker {
        chip_prep_h_pair,
        chip_main_h_pair,
        prep_padding_h_pair,
        main_padding_h_pair,
        chip_prep_w,
        chip_main_w,
    }
}

// ============================================================================
// Per-round kernel launcher.
// ============================================================================

pub(crate) fn evaluate_zerocheck<'b, K: Field>(
    poly: &mut ZeroCheckJaggedPoly<'b, K>,
) -> UnivariatePolynomial<Ext>
where
    TaskScope: EvalKernels<K>,
{
    const NUM_EVAL_POINT: usize = 3;
    const MAX_GRID: u32 = 4096;

    let (rest, last) = poly.zeta.split_at(poly.zeta.dimension() - 1);
    let last = *last[0];
    let rest_point_dim = rest.dimension() as u32;
    let partial_lagrange_ptr = ensure_eq_for_dim(poly, rest_point_dim);

    let backend = poly.data.backend();
    let trace_ptr = poly.data.as_ref().dense_data.dense.as_ptr();
    let chip_layouts_ptr = poly.chip_layouts_dev.as_ptr();
    let rd = poly.univar_dispatches[poly.univar_round];

    // ---- ColumnTile fallback launches (typically empty) ----
    let mut ct_launches: Vec<(u32, &ChunkDeviceBufs, u32)> = Vec::new();
    for chip in poly.compiled.iter() {
        let chip_idx = chip.chip_idx;
        let row_count = poly.layout_tracker.chip_height_elements(chip_idx as usize) / 2;
        if row_count == 0 {
            continue;
        }
        for chunk in chip.chunks.iter() {
            if let ChunkKind::ColumnTile = chunk.kind {
                ct_launches.push((chip_idx, chunk, row_count));
            }
        }
    }

    // ---- Slot offsets inside reusable `poly.shared_output` ----
    let ext_trace_ptr = <TaskScope as EvalKernels<K>>::as_ext_ptr(trace_ptr);
    let jit_disps = &poly.jit_univar_dispatches[poly.univar_round];
    let mut total_slots: usize = 0;
    if ext_trace_ptr.is_some() {
        for &(range, _) in jit_disps {
            total_slots += range.len as usize * NUM_EVAL_POINT;
        }
    }
    let merged_slot = total_slots;
    let mut tier_slot = [0usize; NUM_SEQ_TIERS];
    if rd.merged_bs != 0 {
        total_slots += rd.merged_seq.len as usize * NUM_EVAL_POINT;
    } else {
        for (slot, tier_range) in tier_slot.iter_mut().zip(rd.seq_tiers.iter()) {
            *slot = total_slots;
            total_slots += tier_range.len as usize * NUM_EVAL_POINT;
        }
    }
    let mut ct_slots: Vec<(usize, u32)> = Vec::with_capacity(ct_launches.len());
    let ct_block_size: u32 = 128;
    for &(_, chunk, row_count) in &ct_launches {
        let total = chunk.n_terms as u64 * row_count as u64;
        let n_blocks = if total == 0 {
            0
        } else {
            total.div_ceil(ct_block_size as u64).min(MAX_GRID as u64).max(1) as u32
        };
        ct_slots.push((total_slots, n_blocks));
        total_slots += (n_blocks as usize) * NUM_EVAL_POINT;
    }
    let geq_slot = total_slots;
    total_slots += poly.n_geq_chips * NUM_EVAL_POINT;
    let gkr_slot = total_slots;
    total_slots += rd.gkr.len as usize * NUM_EVAL_POINT;

    let shared_output_ptr = poly.shared_output.as_mut_ptr();

    // ---- Launch fused PTX JIT uber-bucket kernels (`K = Ext`) ----
    if let Some(ext_trace) = ext_trace_ptr {
        let row_limit = 1u32 << rest_point_dim;
        let mut jit_slot = 0usize;
        for (b, &(range, bs)) in jit_disps.iter().enumerate() {
            if range.len == 0 {
                continue;
            }
            unsafe {
                let disp_ptr = poly.jit_dispatch_base_ptr.add(range.offset);
                let out_ptr = shared_output_ptr.add(jit_slot);
                ptx_jit::launch_jit_uber_ext(
                    backend,
                    poly.jit_buckets[b].ext_fn,
                    range.len,
                    bs,
                    disp_ptr,
                    chip_layouts_ptr,
                    ext_trace,
                    poly.public_values_ptr,
                    poly.powers_of_alpha_ptr,
                    partial_lagrange_ptr,
                    poly.powers_of_lambda_ptr,
                    poly.gkr_powers_ptr,
                    out_ptr,
                    row_limit,
                );
            }
            jit_slot += range.len as usize * NUM_EVAL_POINT;
        }
    }

    // ---- Launch fallback interpreter sequential constraint kernels ----
    if rd.merged_bs != 0 {
        if rd.merged_seq.len > 0 {
            let dispatch_ptr = unsafe { poly.dispatch_base_ptr.add(rd.merged_seq.offset) };
            let out_ptr = unsafe { shared_output_ptr.add(merged_slot) };
            unsafe {
                let args = args!(
                    dispatch_ptr,
                    poly.all_seq_static_ptr,
                    chip_layouts_ptr,
                    trace_ptr,
                    poly.public_values_ptr,
                    poly.powers_of_alpha_ptr,
                    partial_lagrange_ptr,
                    poly.powers_of_lambda_ptr,
                    poly.gkr_powers_ptr,
                    rest_point_dim,
                    out_ptr
                );
                backend
                    .launch_kernel(
                        <TaskScope as EvalKernels<K>>::fused_sequential_kernel_for(
                            poly.shard_max_reg,
                        ),
                        (rd.merged_seq.len, 1u32, 3u32),
                        (rd.merged_bs, 1u32, 1u32),
                        &args,
                        0,
                    )
                    .unwrap();
            }
        }
    } else {
        for (t, &slot) in tier_slot.iter().enumerate() {
            let range = rd.seq_tiers[t];
            if range.len == 0 {
                continue;
            }
            let max_reg = poly.seq_tiers[t].max_reg;
            let bs = rd.seq_tier_bs[t];
            let use_fused3 = rd.seq_tier_fused3[t];
            let dispatch_ptr = unsafe { poly.dispatch_base_ptr.add(range.offset) };
            let static_ptr = poly.seq_tiers[t].static_ptr;
            let out_ptr = unsafe { shared_output_ptr.add(slot) };
            let (kernel, grid_z) = if use_fused3 {
                (<TaskScope as EvalKernels<K>>::fused_sequential_fused3_kernel_for(max_reg), 1u32)
            } else {
                (<TaskScope as EvalKernels<K>>::fused_sequential_kernel_for(max_reg), 3u32)
            };
            unsafe {
                let args = args!(
                    dispatch_ptr,
                    static_ptr,
                    chip_layouts_ptr,
                    trace_ptr,
                    poly.public_values_ptr,
                    poly.powers_of_alpha_ptr,
                    partial_lagrange_ptr,
                    poly.powers_of_lambda_ptr,
                    poly.gkr_powers_ptr,
                    rest_point_dim,
                    out_ptr
                );
                backend
                    .launch_kernel(kernel, (range.len, 1u32, grid_z), (bs, 1u32, 1u32), &args, 0)
                    .unwrap();
            }
        }
    }

    // ---- Launch any ColumnTile fallback chunks ----
    for (i, &(chip_idx, chunk, row_count)) in ct_launches.iter().enumerate() {
        let (slot, n_blocks) = ct_slots[i];
        if n_blocks == 0 {
            continue;
        }
        let out_slot = unsafe { shared_output_ptr.add(slot) };
        launch_chunk_into::<K>(
            backend,
            chunk,
            trace_ptr,
            chip_layouts_ptr,
            poly.public_values_ptr,
            poly.powers_of_alpha_ptr,
            poly.chip_alpha_offset[chip_idx as usize],
            partial_lagrange_ptr,
            poly.powers_of_lambda_ptr,
            chip_idx,
            rest_point_dim,
            0,
            row_count,
            n_blocks,
            ct_block_size,
            out_slot,
        );
    }

    // ---- Per-chip geq corrections ----
    if poly.n_geq_chips > 0 {
        const GEQ_BLOCK_SIZE: u32 = 256;
        let out_ptr = unsafe { shared_output_ptr.add(geq_slot) };
        unsafe {
            let args = args!(
                poly.geq_chip_indices_ptr,
                (poly.n_geq_chips as u32),
                poly.chip_geq_state_ptr as *const VirtualGeqStateC,
                poly.chip_pad_adj_dev.as_ptr(),
                poly.powers_of_lambda_ptr,
                chip_layouts_ptr,
                partial_lagrange_ptr,
                rest_point_dim,
                out_ptr
            );
            backend
                .launch_kernel(
                    zerocheck_geq_corrections_kernel(),
                    (poly.n_geq_chips as u32, 1u32, 1u32),
                    (GEQ_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- GKR column sweep (single pass for all 3 eval points, grid.z == 1) ----
    if rd.gkr.len > 0 {
        let gkr_ptr = unsafe { poly.dispatch_base_ptr.add(rd.gkr.offset) };
        let out_ptr = unsafe { shared_output_ptr.add(gkr_slot) };
        unsafe {
            let args = args!(
                gkr_ptr,
                chip_layouts_ptr,
                poly.chip_gkr_info_ptr,
                trace_ptr,
                poly.gkr_powers_ptr,
                partial_lagrange_ptr,
                poly.powers_of_lambda_ptr,
                rest_point_dim,
                out_ptr
            );
            backend
                .launch_kernel(
                    <TaskScope as EvalKernels<K>>::gkr_sweep_kernel(),
                    (rd.gkr.len, 1u32, 1u32),
                    (GKR_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- Device-side aggregation into 3 totals ----
    {
        const AGG_BLOCK_SIZE: u32 = 256;
        unsafe {
            let args = args!(
                shared_output_ptr as *const Ext,
                (total_slots as u32),
                poly.totals_buf.as_mut_ptr()
            );
            backend
                .launch_kernel(
                    zerocheck_aggregate_partials_kernel(),
                    (1u32, 1u32, 1u32),
                    (AGG_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- Single host sync + 48-byte copy of 3 totals ----
    let totals: [Ext; NUM_EVAL_POINT] = unsafe {
        poly.totals_buf.set_len(NUM_EVAL_POINT);
        let mut raw = [std::mem::MaybeUninit::<Ext>::uninit(); NUM_EVAL_POINT];
        poly.totals_buf.copy_into_host(&mut raw).unwrap();
        [raw[0].assume_init(), raw[1].assume_init(), raw[2].assume_init()]
    };

    // Apply last_var_eq and eq_adjustment.
    let mut xs =
        vec![Ext::from_canonical_u32(0), Ext::from_canonical_u32(2), Ext::from_canonical_u32(4)];
    let mut ys: Vec<Ext> = xs
        .iter()
        .zip(totals.iter())
        .map(|(&x, &t)| {
            let last_var_eq = (Ext::one() - x) * (Ext::one() - last) + x * last;
            t * last_var_eq * poly.eq_adjustment
        })
        .collect();

    xs.push(Ext::from_canonical_u32(1));
    ys.push(poly.claim - ys[0]);

    xs.push((last - Ext::one()) / (last + last - Ext::one()));
    ys.push(Ext::zero());

    interpolate_univariate_polynomial(&xs, &ys)
}

/// Launch a ColumnTile chunk against a caller-provided device output pointer.
#[allow(clippy::too_many_arguments)]
fn launch_chunk_into<K: Field>(
    scope: &TaskScope,
    chunk: &ChunkDeviceBufs,
    trace_ptr: *const K,
    chip_layouts_ptr: *const ChipLayoutC,
    public_values_ptr: *const Felt,
    powers_of_alpha_ptr: *const Ext,
    chip_alpha_offset: u32,
    partial_lagrange_ptr: *const Ext,
    powers_of_lambda_ptr: *const Ext,
    chip_idx: u32,
    rest_point_dim: u32,
    row_start: u32,
    row_count: u32,
    n_blocks: u32,
    block_size: u32,
    output_ptr: *mut Ext,
) where
    TaskScope: EvalKernels<K>,
{
    let shmem_bytes = (block_size as usize / 32) * std::mem::size_of::<Ext>();
    match chunk.kind {
        ChunkKind::Sequential => {
            unreachable!("Sequential chunks go through the fused kernel, not launch_chunk_into")
        }
        ChunkKind::ColumnTile => unsafe {
            let powers_of_alpha_shifted = powers_of_alpha_ptr.add(chip_alpha_offset as usize);
            let args = args!(
                chunk.terms,
                chunk.n_terms,
                chunk.leaves,
                chunk.consts,
                chunk.publics,
                trace_ptr,
                chip_layouts_ptr,
                public_values_ptr,
                powers_of_alpha_shifted,
                partial_lagrange_ptr,
                powers_of_lambda_ptr,
                chip_idx,
                rest_point_dim,
                row_start,
                row_count,
                output_ptr
            );
            scope
                .launch_kernel(
                    <TaskScope as EvalKernels<K>>::column_tile_kernel(),
                    (n_blocks, 1, 1),
                    (block_size, 1, 1),
                    &args,
                    shmem_bytes,
                )
                .unwrap();
        },
    }
}

// ============================================================================
// Fused first-two-rounds ("bivariate") evaluation.
// ============================================================================

/// The tiered 4-wide SIMD bivariate fused-sequential kernel for round 0.
fn bivariate_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
    unsafe {
        if max_reg_in_tier <= 8 {
            zerocheck_fused_sequential_bivariate_kb_8_kernel()
        } else if max_reg_in_tier <= 16 {
            zerocheck_fused_sequential_bivariate_kb_16_kernel()
        } else if max_reg_in_tier <= 32 {
            zerocheck_fused_sequential_bivariate_kb_32_kernel()
        } else if max_reg_in_tier <= 64 {
            zerocheck_fused_sequential_bivariate_kb_64_kernel()
        } else if max_reg_in_tier <= 128 {
            zerocheck_fused_sequential_bivariate_kb_128_kernel()
        } else if max_reg_in_tier <= 256 {
            zerocheck_fused_sequential_bivariate_kb_256_kernel()
        } else if max_reg_in_tier <= 512 {
            zerocheck_fused_sequential_bivariate_kb_512_kernel()
        } else {
            zerocheck_fused_sequential_bivariate_kb_1024_kernel()
        }
    }
}

pub(crate) fn evaluate_zerocheck_bivariate(
    poly: &mut ZeroCheckJaggedPoly<'_, Felt>,
) -> [[Ext; 4]; 4] {
    const NUM_NODES: usize = 12;
    const NUM_CORNERS: usize = 4;

    debug_assert!(poly.zeta.dimension() >= 2);
    let rest_point_dim = (poly.zeta.dimension() - 2) as u32;
    let partial_lagrange_ptr = ensure_eq_for_dim(poly, rest_point_dim);

    let backend = poly.data.backend();
    let trace_ptr = poly.data.as_ref().dense_data.dense.as_ptr();
    let chip_layouts_ptr = poly.chip_layouts_dev.as_ptr();
    let bd = poly.biv_dispatch;

    let mut node_slots: usize = 0;
    for &(range, _) in &poly.jit_biv_dispatches {
        node_slots += range.len as usize * NUM_NODES;
    }
    let mut tier_slot = [0usize; NUM_SEQ_TIERS];
    for (slot, tier_range) in tier_slot.iter_mut().zip(bd.seq_tiers.iter()) {
        *slot = node_slots;
        node_slots += tier_range.len as usize * NUM_NODES;
    }
    let geq_slot = node_slots;
    node_slots += poly.n_geq_chips * NUM_NODES;
    let corner_slots = bd.corner.len as usize * NUM_CORNERS;

    let node_partials_ptr = poly.shared_output.as_mut_ptr();
    let corner_partials_ptr = unsafe { node_partials_ptr.add(node_slots) };

    // ---- Launch fused PTX JIT bivariate uber-bucket kernels ----
    let quad_limit = 1u32 << rest_point_dim;
    let mut jit_slot = 0usize;
    for (b, &(range, bs)) in poly.jit_biv_dispatches.iter().enumerate() {
        if range.len == 0 {
            continue;
        }
        unsafe {
            let disp_ptr = poly.jit_dispatch_base_ptr.add(range.offset);
            let out_ptr = node_partials_ptr.add(jit_slot);
            ptx_jit::launch_jit_uber_bivariate(
                backend,
                poly.jit_buckets[b].biv_fn,
                range.len,
                bs,
                disp_ptr,
                chip_layouts_ptr,
                trace_ptr,
                poly.public_values_ptr,
                poly.powers_of_alpha_ptr,
                partial_lagrange_ptr,
                poly.powers_of_lambda_ptr,
                out_ptr,
                quad_limit,
            );
        }
        jit_slot += range.len as usize * NUM_NODES;
    }

    // ---- Launch one 4-wide SIMD bivariate fallback kernel per non-empty tier ----
    for (t, &slot) in tier_slot.iter().enumerate() {
        let range = bd.seq_tiers[t];
        if range.len == 0 {
            continue;
        }
        let max_reg = poly.seq_tiers[t].max_reg;
        let bs = biv_block_size_for(max_reg);
        let dispatch_ptr = unsafe { poly.dispatch_base_ptr.add(range.offset) };
        let static_ptr = poly.seq_tiers[t].static_ptr;
        let out_ptr = unsafe { node_partials_ptr.add(slot) };
        unsafe {
            let args = args!(
                dispatch_ptr,
                static_ptr,
                chip_layouts_ptr,
                trace_ptr,
                poly.public_values_ptr,
                poly.powers_of_alpha_ptr,
                partial_lagrange_ptr,
                poly.powers_of_lambda_ptr,
                rest_point_dim,
                out_ptr
            );
            backend
                .launch_kernel(
                    bivariate_sequential_kernel_for(max_reg),
                    (range.len, 1u32, 1u32),
                    (bs, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- Per-chip bivariate geq corrections ----
    if poly.n_geq_chips > 0 {
        const GEQ_BLOCK_SIZE: u32 = 256;
        let out_ptr = unsafe { node_partials_ptr.add(geq_slot) };
        unsafe {
            let args = args!(
                poly.geq_chip_indices_ptr,
                (poly.n_geq_chips as u32),
                poly.chip_geq_state_ptr as *const VirtualGeqStateC,
                poly.chip_pad_adj_dev.as_ptr(),
                poly.powers_of_lambda_ptr,
                chip_layouts_ptr,
                partial_lagrange_ptr,
                rest_point_dim,
                out_ptr
            );
            backend
                .launch_kernel(
                    zerocheck_geq_corrections_bivariate_kernel(),
                    (poly.n_geq_chips as u32, 1u32, 1u32),
                    (GEQ_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- GKR corner sweep ----
    if bd.corner.len > 0 {
        let gkr_ptr = unsafe { poly.dispatch_base_ptr.add(bd.corner.offset) };
        unsafe {
            let args = args!(
                gkr_ptr,
                chip_layouts_ptr,
                poly.chip_gkr_info_ptr,
                trace_ptr,
                poly.gkr_powers_ptr,
                partial_lagrange_ptr,
                poly.powers_of_lambda_ptr,
                rest_point_dim,
                corner_partials_ptr
            );
            backend
                .launch_kernel(
                    zerocheck_gkr_corner_sweep_kb_kernel(),
                    (bd.corner.len, 1u32, 1u32),
                    (GKR_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- Device-side aggregation into 16 totals ----
    {
        const AGG_BLOCK_SIZE: u32 = 256;
        unsafe {
            let args = args!(
                node_partials_ptr as *const Ext,
                (node_slots as u32),
                (NUM_NODES as u32),
                poly.totals_buf.as_mut_ptr()
            );
            backend
                .launch_kernel(
                    zerocheck_aggregate_partials_strided_kernel(),
                    (NUM_NODES as u32, 1u32, 1u32),
                    (AGG_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
            let args = args!(
                corner_partials_ptr as *const Ext,
                (corner_slots as u32),
                (NUM_CORNERS as u32),
                poly.totals_buf.as_mut_ptr().add(NUM_NODES)
            );
            backend
                .launch_kernel(
                    zerocheck_aggregate_partials_strided_kernel(),
                    (NUM_CORNERS as u32, 1u32, 1u32),
                    (AGG_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // ---- Single host sync + 256-byte copy of 16 totals ----
    let totals: [Ext; NUM_NODES + NUM_CORNERS] = unsafe {
        poly.totals_buf.set_len(NUM_NODES + NUM_CORNERS);
        let mut raw = [std::mem::MaybeUninit::<Ext>::uninit(); NUM_NODES + NUM_CORNERS];
        poly.totals_buf.copy_into_host(&mut raw).unwrap();
        std::array::from_fn(|i| raw[i].assume_init())
    };

    // ---- Assemble the grid ----
    let corner = &totals[NUM_NODES..];
    let (gkr_00, gkr_01, gkr_10, gkr_11) = (corner[0], corner[1], corner[2], corner[3]);
    let gkr_x = gkr_10 - gkr_00;
    let gkr_y = gkr_01 - gkr_00;
    let gkr_xy = gkr_11 - gkr_10 - gkr_01 + gkr_00;

    let mut grid = [[Ext::zero(); 4]; 4];
    grid[0][0] = gkr_00;
    grid[0][1] = gkr_01;
    grid[1][0] = gkr_10;
    grid[1][1] = gkr_11;
    for (e, &(ix, iy)) in ZEROCHECK_CONSTRAINT_NODES.iter().enumerate() {
        let x = Ext::from_canonical_u32(ZEROCHECK_NODE_XS[ix]);
        let y = Ext::from_canonical_u32(ZEROCHECK_NODE_XS[iy]);
        let gkr_eval = gkr_00 + gkr_x * x + gkr_y * y + gkr_xy * (x * y);
        grid[ix][iy] = totals[e] + gkr_eval;
    }
    grid
}

// ============================================================================
// Fix-last-variable: fold trace data, update eq_adjustment.
// ============================================================================

pub(crate) fn zerocheck_fix_last_variable<'b, K: Field>(
    input: ZeroCheckJaggedPoly<'b, K>,
    point: Ext,
    claim: Ext,
) -> ZeroCheckJaggedPoly<'b, Ext>
where
    TaskScope: JaggedFixLastVariableKernel<K>,
    Ext: ExtensionField<K>,
{
    let (rest, last) = input.zeta.split_at(input.zeta.dimension() - 1);
    let last = *last[0];

    let input_length = input.layout_tracker.total_length_pair();
    let mut layout_tracker = input.layout_tracker;
    layout_tracker.fold();
    let new_total_length = layout_tracker.total_length_pair() * 2;

    let mut scan_block_counter = input.scan_block_counter;
    let mut scan_flags = input.scan_flags;
    let mut scan_values = input.scan_values;
    let new_data = evaluate_jagged_fix_last_variable(
        &input.data,
        point,
        input_length,
        new_total_length,
        crate::primitives::FoldMetadataScratch {
            block_counter: &mut scan_block_counter,
            flags: &mut scan_flags,
            scan_values: &mut scan_values,
        },
    );
    let eq = (Ext::one() - last) * (Ext::one() - point) + last * point;
    let eq_adjustment = input.eq_adjustment * eq;

    let n_chips = input.compiled.len() as u32;
    if n_chips > 0 {
        const BS: u32 = 128;
        let n_blocks = n_chips.div_ceil(BS);
        let scope = new_data.dense().backend();
        unsafe {
            let args = args!(input.chip_geq_state_ptr, n_chips, point);
            scope
                .launch_kernel(
                    zerocheck_fix_geq_state_kernel(),
                    (n_blocks, 1, 1),
                    (BS, 1, 1),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    let mut chip_layouts_dev = input.chip_layouts_dev;
    launch_chip_layouts_kernel(
        &new_data,
        input.chip_column_layouts_ptr,
        n_chips,
        &mut chip_layouts_dev,
    );

    ZeroCheckJaggedPoly {
        data: Cow::Owned(new_data),
        compiled: input.compiled,
        jit_buckets: input.jit_buckets,
        machine_bytecode: input.machine_bytecode,
        eq_adjustment,
        zeta: rest,
        claim,
        _shard_init_buf: input._shard_init_buf,
        public_values_ptr: input.public_values_ptr,
        powers_of_alpha_ptr: input.powers_of_alpha_ptr,
        gkr_powers_ptr: input.gkr_powers_ptr,
        powers_of_lambda_ptr: input.powers_of_lambda_ptr,
        chip_column_layouts_ptr: input.chip_column_layouts_ptr,
        chip_gkr_info_ptr: input.chip_gkr_info_ptr,
        chip_geq_state_ptr: input.chip_geq_state_ptr,
        geq_chip_indices_ptr: input.geq_chip_indices_ptr,
        dispatch_base_ptr: input.dispatch_base_ptr,
        jit_dispatch_base_ptr: input.jit_dispatch_base_ptr,
        layout_tracker,
        chip_layouts_dev,
        chip_alpha_offset: input.chip_alpha_offset,
        seq_tiers: input.seq_tiers,
        all_seq_static_ptr: input.all_seq_static_ptr,
        shard_max_reg: input.shard_max_reg,
        chip_pad_adj_dev: input.chip_pad_adj_dev,
        n_geq_chips: input.n_geq_chips,
        biv_dispatch: input.biv_dispatch,
        jit_biv_dispatches: input.jit_biv_dispatches,
        univar_dispatches: input.univar_dispatches,
        jit_univar_dispatches: input.jit_univar_dispatches,
        univar_round: input.univar_round + 1,
        eq_buf_a: input.eq_buf_a,
        eq_buf_b: input.eq_buf_b,
        eq_cur_dim: input.eq_cur_dim,
        eq_in_a: input.eq_in_a,
        shared_output: input.shared_output,
        totals_buf: input.totals_buf,
        scan_block_counter,
        scan_flags,
        scan_values,
    }
}

pub(crate) fn zerocheck_fix_last_two_variables<'b>(
    input: ZeroCheckJaggedPoly<'b, Felt>,
    alpha_1: Ext,
    alpha_2: Ext,
    claim: Ext,
) -> ZeroCheckJaggedPoly<'b, Ext> {
    let (rest, last_two) = input.zeta.split_at(input.zeta.dimension() - 2);
    let z_a = *last_two[0];
    let z_b = *last_two[1];

    let input_length = input.layout_tracker.total_length_pair();
    let mut layout_tracker = input.layout_tracker;
    layout_tracker.fold();
    layout_tracker.fold();
    let new_total_length = layout_tracker.total_length_pair() * 2;

    let mut scan_block_counter = input.scan_block_counter;
    let mut scan_flags = input.scan_flags;
    let mut scan_values = input.scan_values;
    let new_data = evaluate_jagged_fix_last_two_variables(
        &input.data,
        alpha_1,
        alpha_2,
        input_length,
        new_total_length,
        crate::primitives::FoldMetadataScratch {
            block_counter: &mut scan_block_counter,
            flags: &mut scan_flags,
            scan_values: &mut scan_values,
        },
    );
    let eq_1 = (Ext::one() - z_b) * (Ext::one() - alpha_1) + z_b * alpha_1;
    let eq_2 = (Ext::one() - z_a) * (Ext::one() - alpha_2) + z_a * alpha_2;
    let eq_adjustment = input.eq_adjustment * eq_1 * eq_2;

    let n_chips = input.compiled.len() as u32;
    if n_chips > 0 {
        const BS: u32 = 128;
        let n_blocks = n_chips.div_ceil(BS);
        let scope = new_data.dense().backend();
        for alpha in [alpha_1, alpha_2] {
            unsafe {
                let args = args!(input.chip_geq_state_ptr, n_chips, alpha);
                scope
                    .launch_kernel(
                        zerocheck_fix_geq_state_kernel(),
                        (n_blocks, 1, 1),
                        (BS, 1, 1),
                        &args,
                        0,
                    )
                    .unwrap();
            }
        }
    }

    let mut chip_layouts_dev = input.chip_layouts_dev;
    launch_chip_layouts_kernel(
        &new_data,
        input.chip_column_layouts_ptr,
        n_chips,
        &mut chip_layouts_dev,
    );

    ZeroCheckJaggedPoly {
        data: Cow::Owned(new_data),
        compiled: input.compiled,
        jit_buckets: input.jit_buckets,
        machine_bytecode: input.machine_bytecode,
        eq_adjustment,
        zeta: rest,
        claim,
        _shard_init_buf: input._shard_init_buf,
        public_values_ptr: input.public_values_ptr,
        powers_of_alpha_ptr: input.powers_of_alpha_ptr,
        gkr_powers_ptr: input.gkr_powers_ptr,
        powers_of_lambda_ptr: input.powers_of_lambda_ptr,
        chip_column_layouts_ptr: input.chip_column_layouts_ptr,
        chip_gkr_info_ptr: input.chip_gkr_info_ptr,
        chip_geq_state_ptr: input.chip_geq_state_ptr,
        geq_chip_indices_ptr: input.geq_chip_indices_ptr,
        dispatch_base_ptr: input.dispatch_base_ptr,
        jit_dispatch_base_ptr: input.jit_dispatch_base_ptr,
        layout_tracker,
        chip_layouts_dev,
        chip_alpha_offset: input.chip_alpha_offset,
        seq_tiers: input.seq_tiers,
        all_seq_static_ptr: input.all_seq_static_ptr,
        shard_max_reg: input.shard_max_reg,
        chip_pad_adj_dev: input.chip_pad_adj_dev,
        n_geq_chips: input.n_geq_chips,
        biv_dispatch: input.biv_dispatch,
        jit_biv_dispatches: input.jit_biv_dispatches,
        univar_dispatches: input.univar_dispatches,
        jit_univar_dispatches: input.jit_univar_dispatches,
        univar_round: input.univar_round,
        eq_buf_a: input.eq_buf_a,
        eq_buf_b: input.eq_buf_b,
        eq_cur_dim: input.eq_cur_dim,
        eq_in_a: input.eq_in_a,
        shared_output: input.shared_output,
        totals_buf: input.totals_buf,
        scan_block_counter,
        scan_flags,
        scan_values,
    }
}

// ============================================================================
// Outer driver — parallel to v1's `zerocheck`.
// ============================================================================

/// Run the shard's zerocheck sum-check and produce the per-chip opened values
/// the rest of the prover needs.
///
/// Initializes a `ZeroCheckJaggedPoly` from the shard's jagged trace + machine
/// bytecode, then drives one `evaluate_zerocheck` → `zerocheck_fix_last_variable`
/// round per variable, observing each round's univariate polynomial into the
/// challenger. At the end of the sum-check the final folded MLE yields one
/// evaluation per main+preprocessed column, which are packaged with the
/// corresponding heights/degrees into [`ShardOpenedValues`] alongside the
/// [`PartialSumcheckProof`] of the round transcript.
///
/// `machine_bytecode` must have been produced once at prover construction by
/// [`upload_machine_bytecode`] and may be reused across shards.
/// `logup_evaluations` supplies the precomputed batched LogUp opening that
/// seeds the per-chip claim; `batching_challenge` and
/// `gkr_opening_batch_randomness` are the round-zero Fiat–Shamir challenges
/// drawn before calling. `max_log_row_count` is the cluster's height bound,
/// shared by every chip's degree computation.
#[allow(clippy::too_many_arguments)]
pub fn zerocheck<A, C>(
    chips: &BTreeSet<Chip<Felt, A>>,
    machine_bytecode: &Arc<MachineBytecode>,
    trace_mle: &JaggedTraceMle<Felt, TaskScope>,
    batching_challenge: Ext,
    gkr_opening_batch_randomness: Ext,
    logup_evaluations: &LogUpEvaluations<Ext>,
    public_values: Vec<Felt>,
    challenger: &mut C,
    max_log_row_count: u32,
) -> (ShardOpenedValues<Felt, Ext>, PartialSumcheckProof<Ext>)
where
    A: ZerocheckAir<Felt, Ext>,
    C: FieldChallenger<Felt>,
{
    // Download `trace_mle.column_heights` once for the per-column demux at
    // the bottom of this function. This is the shard's input height vector
    // — set at trace construction and not mutated through the rounds.
    let data_input_heights: Vec<u32> = unsafe { trace_mle.column_heights.copy_into_host_vec() };
    let initial_heights = trace_mle
        .dense_data
        .main_table_index
        .values()
        .map(|trace_offset| trace_offset.poly_size as u32)
        .collect::<Vec<u32>>();

    let max_num_constraints =
        itertools::max(chips.iter().map(|chip| chip.num_constraints)).unwrap();
    let max_columns =
        itertools::max(chips.iter().map(|chip| chip.preprocessed_width() + chip.width())).unwrap();
    let total_preprocessed_columns = trace_mle.dense().preprocessed_cols;
    let mut powers_of_challenge =
        batching_challenge.powers().take(max_num_constraints).collect::<Vec<_>>();
    powers_of_challenge.reverse();
    let num_chips = chips.len();
    let debug_timing = std::env::var("SP1_GPU_ZEROCHECK_TIMING").is_ok();

    // `padded_row_adjustment` is now computed on device inside
    // `initialize_zerocheck_poly` (`zerocheck_pad_adj` kernel) — the host
    // CPU folder loop is gone.
    let t_setup = std::time::Instant::now();

    let gkr_powers =
        gkr_opening_batch_randomness.powers().skip(1).take(max_columns).collect::<Vec<_>>();

    let lambda: Ext = challenger.sample_ext_element();
    let powers_of_lambda =
        lambda.powers().take(num_chips).collect_vec().into_iter().rev().collect::<Vec<_>>();

    let mut claim = Ext::zero();
    let LogUpEvaluations { point: gkr_point, chip_openings } = logup_evaluations;
    for chip in chips.iter() {
        let ChipEvaluation {
            main_trace_evaluations: main_opening,
            preprocessed_trace_evaluations: prep_opening,
        } = chip_openings.get(chip.name()).unwrap();
        claim *= lambda;
        let addend = main_opening
            .evaluations()
            .as_slice()
            .iter()
            .chain(
                prep_opening
                    .as_ref()
                    .map_or_else(Vec::new, |mle| mle.evaluations().as_slice().to_vec())
                    .iter(),
            )
            .zip(gkr_powers.iter())
            .map(|(opening, power)| *opening * *power)
            .sum::<Ext>();
        claim += addend;
    }

    let t_pra_and_claim = t_setup.elapsed();

    // Select this shard's chips from the machine-wide bytecode (uploaded once
    // at prover construction). Cheap pointer-view clones — no device upload.
    let t_select = std::time::Instant::now();
    let mut selected_machine_indices: Vec<usize> = Vec::with_capacity(chips.len());
    let compiled_dev: Vec<CompiledChipDevice> = chips
        .iter()
        .enumerate()
        .map(|(shard_idx, chip)| {
            let m = *machine_bytecode
                .chip_index
                .get(chip.name())
                .expect("shard chip not present in machine bytecode");
            selected_machine_indices.push(m);
            let mut view = machine_bytecode.chips[m].clone();
            // Re-stamp to the shard-relative index used by the per-shard
            // arrays (`chip_heights`, `chip_alpha_offset`, …).
            view.chip_idx = shard_idx as u32;
            view
        })
        .collect();
    let jit_plan = machine_bytecode.get_or_compile_jit_plan(&selected_machine_indices);
    let t_select = t_select.elapsed();
    if debug_timing {
        tracing::info!(
            "zerocheck setup: num_chips={} pra+claim={:?} select={:?}",
            num_chips,
            t_pra_and_claim,
            t_select,
        );
    }

    // Determine fused-first-rounds eligibility up front so `initialize_zerocheck_poly`
    // can precompute the exact round dispatch tables and initial `partial_lagrange`.
    let has_column_tile = compiled_dev
        .iter()
        .any(|chip| chip.chunks.iter().any(|c| matches!(c.kind, ChunkKind::ColumnTile)));
    let use_fused_first_rounds = max_log_row_count >= 2
        && !has_column_tile
        && std::env::var("SP1_GPU_ZEROCHECK_LEGACY_FIRST_ROUNDS").is_err();
    if debug_timing {
        tracing::info!(
            "zerocheck: fused first rounds {} (has_column_tile={})",
            if use_fused_first_rounds { "ON" } else { "OFF" },
            has_column_tile,
        );
    }

    let mut main_poly = initialize_zerocheck_poly(
        trace_mle,
        chips,
        compiled_dev,
        jit_plan,
        machine_bytecode.clone(),
        &data_input_heights,
        initial_heights.clone(),
        public_values,
        powers_of_challenge,
        gkr_powers,
        powers_of_lambda,
        gkr_point.clone(),
        claim,
        use_fused_first_rounds,
        max_log_row_count,
    );

    let round_timing = std::env::var("SP1_GPU_ZEROCHECK_ROUND_TIMING").is_ok();
    let mut univariate_polys = vec![];
    let mut jagged_point: Point<Ext> = Point::from(vec![]);
    let t_eval_total = std::time::Instant::now();
    let mut total_fold = std::time::Duration::ZERO;
    let mut total_eval = std::time::Duration::ZERO;
    let mut total_chal = std::time::Duration::ZERO;

    let (mut next_poly, mut next_claim, remaining_rounds) = if use_fused_first_rounds {
        // Fused first two rounds: one bivariate pass over the base-field
        // trace yields both round messages; the second requires no kernel
        // launch at all.
        let t = std::time::Instant::now();
        let grid = evaluate_zerocheck_bivariate(&mut main_poly);
        if debug_timing {
            total_eval += t.elapsed();
        }
        if round_timing {
            tracing::info!("zerocheck rounds 0-1 (fused bivariate): eval={:?}", t.elapsed());
        }
        let (_, last_two) = main_poly.zeta.split_at(main_poly.zeta.dimension() - 2);
        let z_a = *last_two[0];
        let z_b = *last_two[1];

        let t = std::time::Instant::now();
        let first_msg = zerocheck_first_round_message_from_grid::<Felt, Ext>(
            &grid,
            z_a,
            z_b,
            main_poly.eq_adjustment,
        );
        debug_assert_eq!(
            first_msg.eval_one_plus_eval_zero(),
            main_poly.claim,
            "fused first round message inconsistent with the claim"
        );
        let (alpha, _claim_1) = challenger_update(&first_msg, challenger);
        univariate_polys.push(first_msg);
        jagged_point.add_dimension(alpha);

        let second_msg = zerocheck_second_round_message_from_grid::<Felt, Ext>(
            &grid,
            z_a,
            z_b,
            main_poly.eq_adjustment,
            alpha,
        );
        let (alpha_2, claim_2) = challenger_update(&second_msg, challenger);
        univariate_polys.push(second_msg);
        jagged_point.add_dimension(alpha_2);
        if debug_timing {
            total_chal += t.elapsed();
        }

        let t = std::time::Instant::now();
        let next_poly = zerocheck_fix_last_two_variables(main_poly, alpha, alpha_2, claim_2);
        if debug_timing {
            total_fold += t.elapsed();
        }
        if round_timing {
            // Drain the async double-fold so its cost is attributed here
            // rather than to the next round's eval window.
            next_poly.data.backend().synchronize_blocking().unwrap();
            tracing::info!("zerocheck folds 0+1 (fused double-fold): drain={:?}", t.elapsed());
        }
        (next_poly, claim_2, max_log_row_count - 2)
    } else {
        let t = std::time::Instant::now();
        let result = evaluate_zerocheck(&mut main_poly);
        if debug_timing {
            total_eval += t.elapsed();
        }
        if round_timing {
            tracing::info!("zerocheck round 0: eval={:?}", t.elapsed());
        }
        let t = std::time::Instant::now();
        let (point, next_claim) = challenger_update(&result, challenger);
        if debug_timing {
            total_chal += t.elapsed();
        }
        univariate_polys.push(result);
        jagged_point.add_dimension(point);
        let t = std::time::Instant::now();
        let next_poly = zerocheck_fix_last_variable(main_poly, point, next_claim);
        if debug_timing {
            total_fold += t.elapsed();
        }
        if round_timing {
            next_poly.data.backend().synchronize_blocking().unwrap();
            tracing::info!("zerocheck fold 0: drain={:?}", t.elapsed());
        }
        (next_poly, next_claim, max_log_row_count - 1)
    };

    for round in 0..remaining_rounds {
        let t = std::time::Instant::now();
        let result = evaluate_zerocheck(&mut next_poly);
        if debug_timing {
            total_eval += t.elapsed();
        }
        if round_timing {
            tracing::info!(
                "zerocheck round {}: eval={:?}",
                max_log_row_count - remaining_rounds + round,
                t.elapsed()
            );
        }
        let t = std::time::Instant::now();
        let (point, claim) = challenger_update(&result, challenger);
        next_claim = claim;
        if debug_timing {
            total_chal += t.elapsed();
        }
        univariate_polys.push(result);
        jagged_point.add_dimension(point);
        let t = std::time::Instant::now();
        next_poly = zerocheck_fix_last_variable(next_poly, point, next_claim);
        if debug_timing {
            total_fold += t.elapsed();
        }
        if round_timing {
            next_poly.data.backend().synchronize_blocking().unwrap();
            tracing::info!(
                "zerocheck fold {}: drain={:?}",
                max_log_row_count - remaining_rounds + round,
                t.elapsed()
            );
        }
    }
    if debug_timing {
        tracing::info!(
            "zerocheck: total={:?} eval={:?} fold={:?} chal={:?}",
            t_eval_total.elapsed(),
            total_eval,
            total_fold,
            total_chal
        );
    }

    // SAFETY: the per-round `zerocheck_fix_last_variable` chain above has
    // fully written `next_poly.data.dense`; `copy_into_host_vec` issues the
    // host download on the scope's stream, which serialises after the last
    // device write.
    let final_jagged_data =
        unsafe { next_poly.data.as_ref().dense_data.dense.copy_into_host_vec() };

    let mut idx = 0;
    let mut individual_column_evals = vec![Ext::zero(); data_input_heights.len()];
    for i in 0..data_input_heights.len() {
        if data_input_heights[i] != 0 {
            individual_column_evals[i] = final_jagged_data[idx];
            idx += 4;
        }
    }

    let mut preprocessed_ptr = 0;
    let mut main_ptr = total_preprocessed_columns;
    let mut opened_values: BTreeMap<String, ChipOpenedValues<Felt, Ext>> = BTreeMap::new();
    challenger.observe(Felt::from_canonical_usize(chips.len()));
    for (i, chip) in chips.iter().enumerate() {
        let preprocessed_width = chip.preprocessed_width();
        let preprocessed = AirOpenedValues {
            local: individual_column_evals[preprocessed_ptr..preprocessed_ptr + preprocessed_width]
                .to_vec(),
        };
        challenger.observe_variable_length_extension_slice(&preprocessed.local);
        preprocessed_ptr += preprocessed_width;
        let width = chip.width();
        let main =
            AirOpenedValues { local: individual_column_evals[main_ptr..main_ptr + width].to_vec() };
        challenger.observe_variable_length_extension_slice(&main.local);
        main_ptr += width;
        opened_values.insert(
            chip.air.name().to_string(),
            ChipOpenedValues {
                preprocessed,
                main,
                degree: Point::from_usize(
                    initial_heights[i] as usize,
                    (max_log_row_count + 1) as usize,
                ),
            },
        );
    }

    let partial_sumcheck_proof = PartialSumcheckProof {
        univariate_polys,
        claimed_sum: claim,
        point_and_eval: (jagged_point, next_claim),
    };
    let shard_open_values = ShardOpenedValues { chips: opened_values };
    (shard_open_values, partial_sumcheck_proof)
}

#[cfg(test)]
mod layout_tracker_tests {
    use super::ShardLayoutTracker;

    /// Build a tracker + matching `column_heights` for a synthetic shard
    /// layout. `chips` gives `(prep_width, main_width, prep_height_pair,
    /// main_height_pair)` per chip; `prep_padding` / `main_padding` give
    /// arbitrary-length padding column heights (matching the multi-col case
    /// the real tracegen path can emit).
    fn synthetic(
        chips: &[(u32, u32, u32, u32)],
        prep_padding: &[u32],
        main_padding: &[u32],
    ) -> (ShardLayoutTracker, Vec<u32>) {
        let chip_prep_w: Vec<u32> = chips.iter().map(|c| c.0).collect();
        let chip_main_w: Vec<u32> = chips.iter().map(|c| c.1).collect();
        let chip_prep_h_pair: Vec<u32> = chips.iter().map(|c| c.2).collect();
        let chip_main_h_pair: Vec<u32> = chips.iter().map(|c| c.3).collect();
        let prep_padding_h_pair: Vec<u32> = prep_padding.to_vec();
        let main_padding_h_pair: Vec<u32> = main_padding.to_vec();

        // Reconstruct the column_heights array that the device would hold:
        // [chip0 prep cols, ..., chipN prep cols, prep_padding cols, chip0
        //  main cols, ..., chipN main cols, main_padding cols].
        let mut column_heights = Vec::new();
        for (w, h) in chip_prep_w.iter().zip(chip_prep_h_pair.iter()) {
            for _ in 0..*w {
                column_heights.push(*h);
            }
        }
        column_heights.extend(prep_padding_h_pair.iter().copied());
        for (w, h) in chip_main_w.iter().zip(chip_main_h_pair.iter()) {
            for _ in 0..*w {
                column_heights.push(*h);
            }
        }
        column_heights.extend(main_padding_h_pair.iter().copied());

        let tracker = ShardLayoutTracker {
            chip_prep_h_pair,
            chip_main_h_pair,
            prep_padding_h_pair,
            main_padding_h_pair,
            chip_prep_w,
            chip_main_w,
        };
        (tracker, column_heights)
    }

    #[test]
    fn total_length_matches_column_heights_sum() {
        // Three chips, one prep-padding col, no main-padding (matches the
        // v1 +1 convention the production tests exercise).
        let (tracker, column_heights) =
            synthetic(&[(3, 7, 12, 12), (5, 4, 8, 8), (0, 2, 0, 16)], &[5], &[]);
        assert_eq!(tracker.total_length_pair(), column_heights.iter().sum::<u32>());
    }

    #[test]
    fn total_length_matches_with_multi_col_prep_padding() {
        // The bug we just fixed — real tracegen's `next_multiple > offset`
        // branch can emit multiple prep-padding cols. With the old hardcoded
        // `+1` convention `total_length_pair()` would miss the extras and
        // give the fold kernel a too-small `length` arg.
        let (tracker, column_heights) =
            synthetic(&[(3, 7, 12, 12), (5, 4, 8, 8)], &[1024, 1024, 1024, 512], &[]);
        assert_eq!(tracker.total_length_pair(), column_heights.iter().sum::<u32>());
    }

    #[test]
    fn total_length_matches_with_main_padding() {
        let (tracker, column_heights) = synthetic(&[(2, 3, 10, 10), (1, 1, 4, 4)], &[6], &[3, 1]);
        assert_eq!(tracker.total_length_pair(), column_heights.iter().sum::<u32>());
    }

    #[test]
    fn fold_stays_in_lockstep_with_element_wise_transform() {
        let (mut tracker, mut column_heights) = synthetic(
            &[(3, 7, 13, 14), (5, 4, 9, 6), (0, 2, 0, 17)],
            &[1024, 1024, 1024, 511],
            &[3, 1],
        );
        // Each round: device applies `h.div_ceil(4)*2` element-wise to
        // `column_heights`; tracker.fold() applies the same recurrence to
        // its per-section buffers. Verify they stay in lockstep across the
        // full fold sequence.
        for _round in 0..25 {
            tracker.fold();
            for h in column_heights.iter_mut() {
                *h = h.div_ceil(4) * 2;
            }
            assert_eq!(
                tracker.total_length_pair(),
                column_heights.iter().sum::<u32>(),
                "tracker drifted from device-equivalent column_heights",
            );
        }
    }

    #[test]
    fn chip_height_elements_uses_main_when_present_else_prep() {
        let (tracker, _) = synthetic(
            // (prep_w, main_w, prep_h_pair, main_h_pair)
            &[
                (3, 7, 10, 20), // main present → uses main height
                (5, 0, 8, 0),   // prep-only → uses prep height
                (0, 4, 0, 12),  // main-only → uses main height
            ],
            &[5],
            &[],
        );
        assert_eq!(tracker.chip_height_elements(0), 40); // 20 * 2
        assert_eq!(tracker.chip_height_elements(1), 16); // 8 * 2
        assert_eq!(tracker.chip_height_elements(2), 24); // 12 * 2
    }

    #[test]
    fn empty_padding_sections_are_handled() {
        // `from_chip_layout` skips emitting a padding column when the
        // corresponding padding size is zero — tracker must handle the
        // 0-length padding vec without panic.
        let (tracker, column_heights) = synthetic(&[(2, 3, 10, 10)], &[], &[]);
        assert_eq!(tracker.total_length_pair(), column_heights.iter().sum::<u32>());
        assert_eq!(tracker.total_length_pair(), 2 * 10 + 3 * 10);
    }
}
