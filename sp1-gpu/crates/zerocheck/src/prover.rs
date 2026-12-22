//! The GPU zerocheck prover.
//!
//! Constraint evaluation runs through the DAG-native IR in `sp1-gpu-air::ir`:
//! each chip's AIR is compiled once to flat bytecode (`compile_chips` +
//! `upload_machine_bytecode`), and the per-round sumcheck (`zerocheck` →
//! `evaluate_zerocheck` / `zerocheck_fix_last_variable`) interprets that
//! bytecode in fused CUDA kernels (`sp1-gpu-sys` `zerocheck/` kernels).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use itertools::Itertools;
use slop_air::{Air, BaseAir};
use slop_algebra::{
    interpolate_univariate_polynomial, AbstractExtensionField, AbstractField, ExtensionField,
    Field, UnivariatePolynomial,
};
use slop_alloc::{Buffer, HasBackend};
use slop_challenger::{FieldChallenger, VariableLengthChallenger};
use slop_multilinear::Point;
use slop_sumcheck::PartialSumcheckProof;
use slop_tensor::Tensor;

use sp1_gpu_air::ir::{
    analyze_constraints, build_dag, chunk_dag, enumerate_lowerings, lower_column_tile,
    lower_sequential, ChunkBudget, ChunkBytecode, ColumnTileBytecode, DagBuilder, Lowering,
};
use sp1_gpu_cudart::sys::kernels::{
    zerocheck_aggregate_partials_kernel, zerocheck_aggregate_partials_strided_kernel,
    zerocheck_column_tile_ext_kernel, zerocheck_column_tile_kb_kernel,
    zerocheck_fused_sequential_bivariate_kb_1024_kernel,
    zerocheck_fused_sequential_bivariate_kb_128_kernel,
    zerocheck_fused_sequential_bivariate_kb_256_kernel,
    zerocheck_fused_sequential_bivariate_kb_32_kernel,
    zerocheck_fused_sequential_bivariate_kb_512_kernel,
    zerocheck_fused_sequential_bivariate_kb_64_kernel, zerocheck_fused_sequential_ext_1024_kernel,
    zerocheck_fused_sequential_ext_128_kernel, zerocheck_fused_sequential_ext_256_kernel,
    zerocheck_fused_sequential_ext_32_kernel, zerocheck_fused_sequential_ext_512_kernel,
    zerocheck_fused_sequential_ext_64_kernel, zerocheck_fused_sequential_kb_1024_kernel,
    zerocheck_fused_sequential_kb_128_kernel, zerocheck_fused_sequential_kb_256_kernel,
    zerocheck_fused_sequential_kb_32_kernel, zerocheck_fused_sequential_kb_512_kernel,
    zerocheck_fused_sequential_kb_64_kernel, zerocheck_gkr_1d_eval_kernel,
    zerocheck_gkr_1d_fold_one_kernel, zerocheck_gkr_1d_fold_two_kernel,
    zerocheck_gkr_build_and_corners_kb_kernel,
};
use sp1_gpu_cudart::sys::runtime::KernelPtr;
use sp1_gpu_cudart::{args, DeviceBuffer, DeviceCopy, DevicePoint, TaskScope};
use sp1_gpu_utils::{Ext, Felt, JaggedTraceMle};
use sp1_hypercube::air::MachineAir;
use sp1_hypercube::prover::ZerocheckAir;
use sp1_hypercube::{
    AirOpenedValues, Chip, ChipEvaluation, ChipOpenedValues, LogUpEvaluations, ShardOpenedValues,
};

use crate::challenger_update;
use crate::grid::{
    zerocheck_first_round_message_from_grid, zerocheck_node_field,
    zerocheck_second_round_message_from_grid, ZEROCHECK_CONSTRAINT_NODES,
};
use crate::primitives::{
    evaluate_jagged_fix_last_two_variables, evaluate_jagged_fix_last_variable,
    JaggedFixLastVariableKernel,
};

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
    /// Chips of the same family share JIT modules.
    pub family: u32,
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
                        bc.asserts.len()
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
            family: i as u32,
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

    /// Returns true iff every column height in pair units is even, guaranteeing every
    /// prefix-summed column start offset (`start_indices[col] * 2`) and chip height in
    /// element units is a multiple of 4 (16-byte aligned when the base trace pointer is
    /// 16-byte aligned).
    #[inline]
    pub fn is_quad_aligned(&self) -> bool {
        self.chip_prep_h_pair
            .iter()
            .chain(self.chip_main_h_pair.iter())
            .chain(self.prep_padding_h_pair.iter())
            .chain(self.main_padding_h_pair.iter())
            .all(|&h| (h & 1) == 0)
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
    // Host offsets into MachineBytecode::host_flat_* for CPU small-round tail
    pub leaves_off: u32,
    pub consts_off: u32,
    pub publics_off: u32,
    pub instrs_off: u32,
    pub asserts_off: u32,
    // ColumnTile-only (dummy-but-valid pointer + zero count for Sequential)
    pub terms: *const sp1_gpu_air::ir::ColumnTermEntry,
    pub n_terms: u32,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum ChunkKind {
    Sequential,
    ColumnTile,
}

/// Compact host-side evaluator for a chip's `padded_row_adjustment` (the chip's
/// Sequential constraint bytecode evaluated at the all-zero trace, where every
/// `LoadLeaf` evaluates to 0). Compiled once at machine init with full constant
/// folding, so almost every chip collapses to a few constants/public ops and
/// evaluates in nanoseconds on the host with zero GPU launch or stream sync.
#[derive(Clone, Default)]
pub(crate) struct ZeroTraceEval {
    /// Non-zero constant asserts `(felt_val, chip_relative_alpha_idx)`.
    const_asserts: Vec<(Felt, u32)>,
    /// Live public-dependent DAG ops.
    ops: Vec<ZeroTraceOp>,
    /// Public-dependent asserts `(op_idx, chip_relative_alpha_idx)`.
    dyn_asserts: Vec<(usize, u32)>,
}

#[derive(Clone, Copy)]
enum ZeroTraceOp {
    Const(Felt),
    Public(u32),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Neg(usize),
}

impl ZeroTraceEval {
    fn from_chip(chip: &CompiledChip) -> Self {
        use sp1_gpu_air::ir::BcOp;

        #[derive(Clone, Copy)]
        enum Val {
            Const(Felt),
            Node(usize),
        }

        let mut raw_ops: Vec<ZeroTraceOp> = Vec::new();
        let mut const_asserts: Vec<(Felt, u32)> = Vec::new();
        let mut raw_dyn_asserts: Vec<(usize, u32)> = Vec::new();

        let to_node = |v: Val, ops: &mut Vec<ZeroTraceOp>| -> usize {
            match v {
                Val::Node(id) => id,
                Val::Const(c) => {
                    let id = ops.len();
                    ops.push(ZeroTraceOp::Const(c));
                    id
                }
            }
        };

        for chunk in &chip.chunks {
            let CompiledChunk::Sequential(bc) = chunk else {
                continue;
            };
            let mut regs = vec![Val::Const(Felt::zero()); (bc.max_reg as usize).max(1)];
            for instr in &bc.instrs {
                let res = match instr.opcode {
                    x if x == BcOp::LoadLeaf as u8 => Val::Const(Felt::zero()),
                    x if x == BcOp::LoadConst as u8 => Val::Const(bc.consts[instr.a as usize]),
                    x if x == BcOp::LoadPublic as u8 => {
                        let id = raw_ops.len();
                        raw_ops.push(ZeroTraceOp::Public(bc.publics[instr.a as usize]));
                        Val::Node(id)
                    }
                    x if x == BcOp::AddF as u8 => {
                        match (regs[instr.a as usize], regs[instr.b as usize]) {
                            (Val::Const(a), Val::Const(b)) => Val::Const(a + b),
                            (Val::Const(c), other) | (other, Val::Const(c))
                                if c == Felt::zero() =>
                            {
                                other
                            }
                            (va, vb) => {
                                let ia = to_node(va, &mut raw_ops);
                                let ib = to_node(vb, &mut raw_ops);
                                let id = raw_ops.len();
                                raw_ops.push(ZeroTraceOp::Add(ia, ib));
                                Val::Node(id)
                            }
                        }
                    }
                    x if x == BcOp::SubF as u8 => {
                        match (regs[instr.a as usize], regs[instr.b as usize]) {
                            (Val::Const(a), Val::Const(b)) => Val::Const(a - b),
                            (va, Val::Const(c)) if c == Felt::zero() => va,
                            (Val::Const(c), Val::Node(ib)) if c == Felt::zero() => {
                                let id = raw_ops.len();
                                raw_ops.push(ZeroTraceOp::Neg(ib));
                                Val::Node(id)
                            }
                            (va, vb) => {
                                let ia = to_node(va, &mut raw_ops);
                                let ib = to_node(vb, &mut raw_ops);
                                let id = raw_ops.len();
                                raw_ops.push(ZeroTraceOp::Sub(ia, ib));
                                Val::Node(id)
                            }
                        }
                    }
                    x if x == BcOp::MulF as u8 => {
                        match (regs[instr.a as usize], regs[instr.b as usize]) {
                            (Val::Const(a), Val::Const(b)) => Val::Const(a * b),
                            (Val::Const(c), _) | (_, Val::Const(c)) if c == Felt::zero() => {
                                Val::Const(Felt::zero())
                            }
                            (Val::Const(c), other) | (other, Val::Const(c)) if c == Felt::one() => {
                                other
                            }
                            (va, vb) => {
                                let ia = to_node(va, &mut raw_ops);
                                let ib = to_node(vb, &mut raw_ops);
                                let id = raw_ops.len();
                                raw_ops.push(ZeroTraceOp::Mul(ia, ib));
                                Val::Node(id)
                            }
                        }
                    }
                    x if x == BcOp::MulConst as u8 => {
                        let c = bc.consts[instr.b as usize];
                        match regs[instr.a as usize] {
                            Val::Const(a) => Val::Const(a * c),
                            _ if c == Felt::zero() => Val::Const(Felt::zero()),
                            va if c == Felt::one() => va,
                            va => {
                                let ia = to_node(va, &mut raw_ops);
                                let ib = to_node(Val::Const(c), &mut raw_ops);
                                let id = raw_ops.len();
                                raw_ops.push(ZeroTraceOp::Mul(ia, ib));
                                Val::Node(id)
                            }
                        }
                    }
                    x if x == BcOp::NegF as u8 => match regs[instr.a as usize] {
                        Val::Const(a) => Val::Const(-a),
                        Val::Node(ia) => {
                            let id = raw_ops.len();
                            raw_ops.push(ZeroTraceOp::Neg(ia));
                            Val::Node(id)
                        }
                    },
                    other => unreachable!("unsupported BcOp {other}"),
                };
                regs[instr.out as usize] = res;
            }
            for &(reg, alpha_idx) in &bc.asserts {
                match regs[reg as usize] {
                    Val::Const(c) => {
                        if c != Felt::zero() {
                            const_asserts.push((c, alpha_idx));
                        }
                    }
                    Val::Node(id) => raw_dyn_asserts.push((id, alpha_idx)),
                }
            }
        }

        if raw_dyn_asserts.is_empty() {
            return Self { const_asserts, ops: Vec::new(), dyn_asserts: Vec::new() };
        }

        // Dead-code elimination so only ops reachable from live dyn_asserts remain.
        let mut live = vec![false; raw_ops.len()];
        let mut stack: Vec<usize> = raw_dyn_asserts.iter().map(|&(id, _)| id).collect();
        for &id in &stack {
            live[id] = true;
        }
        while let Some(id) = stack.pop() {
            match raw_ops[id] {
                ZeroTraceOp::Add(a, b) | ZeroTraceOp::Sub(a, b) | ZeroTraceOp::Mul(a, b) => {
                    if !live[a] {
                        live[a] = true;
                        stack.push(a);
                    }
                    if !live[b] {
                        live[b] = true;
                        stack.push(b);
                    }
                }
                ZeroTraceOp::Neg(a) => {
                    if !live[a] {
                        live[a] = true;
                        stack.push(a);
                    }
                }
                ZeroTraceOp::Const(_) | ZeroTraceOp::Public(_) => {}
            }
        }

        let mut remap = vec![0usize; raw_ops.len()];
        let mut ops = Vec::new();
        for (old_id, &op) in raw_ops.iter().enumerate() {
            if !live[old_id] {
                continue;
            }
            remap[old_id] = ops.len();
            ops.push(match op {
                ZeroTraceOp::Add(a, b) => ZeroTraceOp::Add(remap[a], remap[b]),
                ZeroTraceOp::Sub(a, b) => ZeroTraceOp::Sub(remap[a], remap[b]),
                ZeroTraceOp::Mul(a, b) => ZeroTraceOp::Mul(remap[a], remap[b]),
                ZeroTraceOp::Neg(a) => ZeroTraceOp::Neg(remap[a]),
                other => other,
            });
        }
        let dyn_asserts = raw_dyn_asserts.into_iter().map(|(id, a)| (remap[id], a)).collect();

        Self { const_asserts, ops, dyn_asserts }
    }

    fn eval(&self, public_values: &[Felt], powers_of_alpha: &[Ext], chip_alpha_offset: u32) -> Ext {
        let mut acc = Ext::zero();
        for &(c, alpha_idx) in &self.const_asserts {
            acc += powers_of_alpha[(chip_alpha_offset + alpha_idx) as usize] * c;
        }
        if !self.dyn_asserts.is_empty() {
            let mut vals: Vec<Felt> = Vec::with_capacity(self.ops.len());
            for &op in &self.ops {
                let v = match op {
                    ZeroTraceOp::Const(c) => c,
                    ZeroTraceOp::Public(idx) => public_values[idx as usize],
                    ZeroTraceOp::Add(a, b) => vals[a] + vals[b],
                    ZeroTraceOp::Sub(a, b) => vals[a] - vals[b],
                    ZeroTraceOp::Mul(a, b) => vals[a] * vals[b],
                    ZeroTraceOp::Neg(a) => -vals[a],
                };
                vals.push(v);
            }
            for &(id, alpha_idx) in &self.dyn_asserts {
                let v = vals[id];
                if v != Felt::zero() {
                    acc += powers_of_alpha[(chip_alpha_offset + alpha_idx) as usize] * v;
                }
            }
        }
        acc
    }
}

/// Per-chip device views into the flat machine bytecode.
#[derive(Clone)]
pub(crate) struct CompiledChipDevice {
    pub chip_idx: u32,
    /// Stable index of this chip inside `MachineBytecode::chips` / `MachineJit`.
    pub machine_chip_idx: u32,
    pub main_width: u32,
    pub prep_width: u32,
    pub chunks: Vec<ChunkDeviceBufs>,
    /// Pre-folded host evaluator for `padded_row_adjustment`.
    pub zero_trace_eval: Arc<ZeroTraceEval>,
}

/// The whole machine's compiled v2 bytecode, uploaded once (at prover
/// construction) into a small fixed number of flat device buffers.
///
/// Every chunk of every chip is concatenated, per array type, into one of
/// the seven `flat_*` buffers; each chunk records pointers into them via
/// `ChunkDeviceBufs`. This replaces the old per-shard, per-chunk upload
/// (~7 tiny allocations × every chunk × every shard) with 7 allocations
/// uploaded exactly once per machine.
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
    // Host mirrors of flat Sequential bytecode arrays for the small-round CPU tail.
    pub(crate) host_flat_instrs: Vec<sp1_gpu_air::ir::DagInstr>,
    pub(crate) host_flat_leaves: Vec<sp1_gpu_air::ir::LeafRef>,
    pub(crate) host_flat_consts: Vec<Felt>,
    pub(crate) host_flat_publics: Vec<u32>,
    pub(crate) host_flat_assert_regs: Vec<u16>,
    pub(crate) host_flat_assert_alphas: Vec<u32>,
    /// One entry per machine chip, in machine chip order.
    pub(crate) chips: Vec<CompiledChipDevice>,
    /// Chip name → index into `chips`, for per-shard subset selection.
    pub(crate) chip_index: BTreeMap<String, usize>,
    /// Machine-wide lazy multi-chip batch native SSA CUDA JIT compiler/cache.
    pub(crate) jit: Option<Arc<crate::jit::MachineJit>>,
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
/// The chips of the first cluster form a family, as do others that are in the same `clusters`.
pub fn upload_machine_bytecode<A>(
    chips: &BTreeSet<Chip<Felt, A>>,
    clusters: &[BTreeSet<Chip<Felt, A>>],
    budget: ChunkBudget,
    scope: &TaskScope,
) -> MachineBytecode
where
    A: MachineAir<Felt> + for<'a> Air<DagBuilder<'a>>,
{
    let mut compiled = compile_chips(chips, budget);
    let mut families: Vec<Vec<bool>> = Vec::new();
    for (chip, compiled_chip) in chips.iter().zip(&mut compiled) {
        let mut membership: Vec<bool> = clusters.iter().map(|c| c.contains(chip)).collect();
        if membership.first() == Some(&true) {
            membership.truncate(1);
        }
        let family = families.iter().position(|m| *m == membership).unwrap_or_else(|| {
            families.push(membership);
            families.len() - 1
        });
        compiled_chip.family = family as u32;
    }
    upload_compiled_bytecode(compiled, scope)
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

    let chip_meta: Vec<(String, u32, u32, u32, Arc<ZeroTraceEval>)> = compiled
        .iter()
        .map(|c| {
            (
                c.name.clone(),
                c.chip_idx,
                c.main_width,
                c.prep_width,
                Arc::new(ZeroTraceEval::from_chip(c)),
            )
        })
        .collect();
    let families = compiled.iter().map(|c| c.family).collect();
    let machine_jit = crate::jit::prepare_machine_jit(compiled, families);

    let mut device_chips = Vec::with_capacity(chip_meta.len());
    let mut chip_index = BTreeMap::new();
    for ((name, chip_idx, main_width, prep_width, zero_trace_eval), offsets) in
        chip_meta.into_iter().zip(chip_offsets.iter())
    {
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
                leaves_off: o.leaves.0 as u32,
                consts_off: o.consts.0 as u32,
                publics_off: o.publics.0 as u32,
                instrs_off: o.instrs.0 as u32,
                asserts_off: o.assert_regs.0 as u32,
                n_terms: o.terms.1 as u32,
            })
            .collect();
        let machine_chip_idx = device_chips.len() as u32;
        chip_index.insert(name, device_chips.len());
        device_chips.push(CompiledChipDevice {
            chip_idx,
            machine_chip_idx,
            main_width,
            prep_width,
            chunks,
            zero_trace_eval,
        });
    }

    flat_instrs.shrink_to_fit();
    flat_leaves.shrink_to_fit();
    flat_consts.shrink_to_fit();
    flat_publics.shrink_to_fit();
    flat_assert_regs.shrink_to_fit();
    flat_assert_alphas.shrink_to_fit();

    MachineBytecode {
        _flat_instrs: flat_instrs_buf,
        _flat_leaves: flat_leaves_buf,
        _flat_consts: flat_consts_buf,
        _flat_publics: flat_publics_buf,
        _flat_assert_regs: flat_assert_regs_buf,
        _flat_assert_alphas: flat_assert_alphas_buf,
        _flat_terms: flat_terms_buf,
        host_flat_instrs: flat_instrs,
        host_flat_leaves: flat_leaves,
        host_flat_consts: flat_consts,
        host_flat_publics: flat_publics,
        host_flat_assert_regs: flat_assert_regs,
        host_flat_assert_alphas: flat_assert_alphas,
        chips: device_chips,
        chip_index,
        jit: machine_jit,
    }
}

// ============================================================================
// Per-round poly state (parallel to v1's ZeroCheckJaggedPoly).
// ============================================================================

pub(crate) struct ZeroCheckJaggedPoly<'b, K: Field> {
    pub data: Cow<'b, JaggedTraceMle<K, TaskScope>>,
    /// This shard's chips, as pointer-views into `machine_bytecode`.
    pub compiled: Vec<CompiledChipDevice>,
    /// The machine-wide flat bytecode the `compiled` views point into. Held
    /// here so the device buffers outlive every round of this shard.
    pub machine_bytecode: Arc<MachineBytecode>,
    pub eq_adjustment: Ext,
    pub zeta: Point<Ext>,
    pub claim: Ext,
    pub padded_row_adjustment_host: Vec<Ext>,
    pub public_values: Buffer<Felt, TaskScope>,
    pub powers_of_alpha: Buffer<Ext, TaskScope>,
    pub gkr_powers: Buffer<Ext, TaskScope>,
    pub powers_of_lambda: Buffer<Ext, TaskScope>,
    /// Structural tracker of `column_heights` for everything the *host*
    /// derives per round (input_length, new_total_length, chip_heights for
    /// dispatch). Not a per-element shadow — see `ShardLayoutTracker` for
    /// the storage shape and invariants. Initialised by a single setup-
    /// time download; advanced per fold via `fold()` (constant work per
    /// chip plus a tiny padding loop).
    pub layout_tracker: ShardLayoutTracker,
    /// Shard-static per-chip column layout (prep/main col indices + widths).
    /// Uploaded once at setup; consumed by the device chip-layouts kernel
    /// every round to compute `chip_layouts_dev`.
    pub chip_column_layouts_dev: Buffer<ChipColumnLayoutEntry, TaskScope>,
    pub chip_column_layouts_host: Vec<ChipColumnLayoutEntry>,
    /// Device-resident `ChipLayoutC[chip_idx]` consumed directly by every
    /// per-chip kernel (sequential / column_tile / gkr_sweep / geq). Written
    /// by the device chip-layouts kernel each round from the device-side
    /// `start_indices` + `column_heights` + shard-static
    /// `chip_column_layouts_dev`. Never round-trips to host.
    pub chip_layouts_dev: Buffer<ChipLayoutC, TaskScope>,
    /// Per-chip shift into the cluster's reversed `powers_of_alpha` table:
    /// `max_num_constraints - chip.num_constraints`. The compiled bytecode
    /// stores chip-relative alpha indices; this shift is applied at launch
    /// (see `compile_chips`). Indexed by `chip_idx`.
    pub chip_alpha_offset: Vec<u32>,
    /// Per-shard, per-tier precomputed kernel-launch state.
    pub seq_tiers: [SeqTierStatic; 2],
    /// Per-chip geq state on host. One entry per active chip, indexed by
    /// `chip_idx`. Updated in place on host after each fold in O(n_chips) (~100 ns)
    /// and evaluated in O(log N) closed form on CPU while GPU kernels execute.
    pub chip_geq_state_host: Vec<VirtualGeqStateC>,
    /// Per-chip `powers_of_lambda` on host for closed-form CPU GEQ evaluation.
    pub powers_of_lambda_host: Vec<Ext>,
    /// Chip indices that should receive a geq correction this shard —
    /// chips with at least one Sequential carrier and a non-zero `pad_adj`.
    pub geq_chip_indices_host: Vec<u32>,
    /// Per-chip GKR widths on device, indexed by `chip_idx`. Shard-static.
    pub chip_gkr_info_dev: Buffer<ChipGkrInfoC, TaskScope>,
    /// Pre-collapsed 1D GKR vector `G_r` (all chips combined with `powers_of_lambda` and
    /// `gkr_powers`), built once in round 0 and folded linearly each round.
    pub gkr_vec: Option<(Buffer<Ext, TaskScope>, u32)>,
    /// Reusable ping-pong scratch buffer for 1D GKR folds across univariate rounds.
    pub gkr_scratch: Option<Buffer<Ext, TaskScope>>,

    // ---- Per-round buffer caches (grow-only) ----
    //
    // The launcher's per-round host→device uploads (chip layouts, dispatch
    // tables) used to allocate a fresh `DeviceBuffer` every round. With
    // device-side allocator pools off, that's a CUDA malloc per upload per
    // round — small at current scale but linear in chips × rounds and pure
    // waste relative to reusing one buffer with `clear()` +
    // `extend_from_host_slice()`. These caches hold the prior round's
    // buffer and refill in place; only re-allocate when the new payload
    // exceeds the cached capacity.
    pub cached_seq_dispatch: [Option<Buffer<BlockDispatchC, TaskScope>>; 2],
    pub cached_jit_uni_items: Option<Buffer<crate::jit::UniBatchItem, TaskScope>>,
    pub cached_jit_biv_items: Option<Buffer<crate::jit::BivBatchItem, TaskScope>>,
    pub cached_accum_u64: Option<Buffer<u64, TaskScope>>,
    pub cached_shared_output: Option<Buffer<Ext, TaskScope>>,
    pub cached_totals_buf: Option<Buffer<Ext, TaskScope>>,

    // ---- Fold-metadata scan bookkeeping (per-shard, sized once) ----
    //
    // `jagged_fold_metadata` is a multi-block decoupled-lookback scan; it
    // needs three small auxiliary buffers (`block_counter`, `flags`,
    // `scan_values`). Sized once for `ceil(n_columns / SECTION_SIZE)` and
    // reset in place per fold. The fold transforms column heights but
    // leaves `n_columns` itself unchanged across rounds, so this single
    // allocation suffices for the whole shard.
    pub scan_block_counter: Buffer<u32, TaskScope>,
    pub scan_flags: Buffer<u32, TaskScope>,
    pub scan_values: Buffer<u32, TaskScope>,
}

/// Shard-static data for one fused-kernel tier (low-reg / high-reg).
///
/// The `ChunkStaticC` array is built once when the shard's chips are known
/// and uploaded once — the kernel reads from it every round without further
/// host involvement. `chip_indices` mirrors the static array so the per-round
/// dispatch builder can look up each chunk's current `chip_height` cheaply.
pub(crate) struct SeqTierStatic {
    /// Per-chunk static descriptors in tier order. Index `i` here corresponds
    /// to `chunk_id = i` in `BlockDispatchC`.
    pub static_host: Vec<ChunkStaticC>,
    /// Same length as `static_host`; the chip_idx for chunk `i`, kept in
    /// host memory so dispatch building can look up `chip_heights[chip_idx]`.
    pub chip_indices: Vec<u32>,
    /// Worst-case `max_reg` across all chunks in this tier — drives the
    /// kernel template choice at launch.
    pub max_reg: u16,
    /// Device buffer holding `static_host`; uploaded once per shard, reused
    /// every round.
    pub static_buf: Option<Buffer<ChunkStaticC, TaskScope>>,
}

/// Per-trace-element-type kernel selection. Round 0 uses `K = Felt`; rounds
/// 1+ use `K = Ext` after the trace is folded into the extension field.
pub(crate) trait EvalKernels<K: Field> {
    fn column_tile_kernel() -> KernelPtr;
    /// Tiered fused dispatch kernel. The launcher partitions chunks into
    /// tiers by their `max_reg` and launches one kernel per non-empty
    /// tier so each kernel's local register array is sized to its tier's
    /// worst case.
    fn fused_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr;
    /// True iff `K = Felt` (round-0 base-field trace).
    fn is_base_field() -> bool;
    /// Whether this trace element type uses the native SSA JIT univariate kernel (`Ext` only;
    /// round-0 base-field uses the fused bivariate kernel instead).
    fn supports_jit_uni() -> bool;
}

impl EvalKernels<Felt> for TaskScope {
    fn column_tile_kernel() -> KernelPtr {
        unsafe { zerocheck_column_tile_kb_kernel() }
    }
    fn fused_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
        unsafe {
            if max_reg_in_tier <= 32 {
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
    fn is_base_field() -> bool {
        true
    }
    fn supports_jit_uni() -> bool {
        false
    }
}

impl EvalKernels<Ext> for TaskScope {
    fn column_tile_kernel() -> KernelPtr {
        unsafe { zerocheck_column_tile_ext_kernel() }
    }
    fn fused_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
        unsafe {
            if max_reg_in_tier <= 32 {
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
    fn is_base_field() -> bool {
        false
    }
    fn supports_jit_uni() -> bool {
        true
    }
}

// ============================================================================
// Build the initial poly state for round 0.
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn initialize_zerocheck_poly<'b, A>(
    data: &'b JaggedTraceMle<Felt, TaskScope>,
    chips: &BTreeSet<Chip<Felt, A>>,
    compiled_chips_dev: Vec<CompiledChipDevice>,
    machine_bytecode: Arc<MachineBytecode>,
    initial_heights: Vec<u32>,
    public_values: &[Felt],
    powers_of_alpha: &[Ext],
    gkr_powers: Vec<Ext>,
    powers_of_lambda: &[Ext],
    zeta: Point<Ext>,
    claim: Ext,
) -> ZeroCheckJaggedPoly<'b, Felt>
where
    A: MachineAir<Felt>,
{
    let scope = data.dense().backend();

    // Build the per-chip host tracker once and derive the initial round's
    // chip_layouts from it. The tracker is updated per fold via the
    // `h.div_ceil(4)*2` recurrence — same transformation the device's fold
    // applies to `column_heights` element-wise — so the host stays in
    // lockstep without ever downloading from device.
    // Structural tracker of `column_heights` for the small amount of
    // per-round host work (length + dispatch heights). One setup download;
    // every subsequent fold advances it via `h.div_ceil(4)*2` on a few
    // KB-scale vectors — no per-round GPU sync.
    let layout_tracker = build_layout_tracker(chips, data);

    // Shard-static per-chip column layout entries, uploaded once. The
    // device chip-layouts kernel consumes them every round to write
    // `chip_layouts_dev` from the post-fold `start_indices` /
    // `column_heights` — keeping the per-chip ptr/height derivation
    // entirely on device.
    let chip_column_layouts_host = build_chip_column_layouts(chips);
    let chip_column_layouts_dev =
        DeviceBuffer::from_host_slice(&chip_column_layouts_host, scope).unwrap().into_inner();
    let mut chip_layouts_dev =
        Buffer::<ChipLayoutC, _>::with_capacity_in(chips.len(), scope.clone());
    // SAFETY: the chip-layouts kernel writes every slot before any
    // downstream kernel reads `chip_layouts_dev[chip_idx]`.
    unsafe { chip_layouts_dev.assume_init() };
    launch_chip_layouts_kernel(data, &chip_column_layouts_dev, &mut chip_layouts_dev);

    // Per-chip launch-time shift into the reversed `powers_of_alpha` table.
    let max_num_constraints =
        chips.iter().map(|c| c.num_constraints).max().unwrap_or(1).max(1) as u32;
    let chip_alpha_offset: Vec<u32> =
        chips.iter().map(|c| max_num_constraints - c.num_constraints as u32).collect();

    // Compute `padded_row_adjustment` directly on the host using each chip's
    // pre-folded `ZeroTraceEval` (all `LoadLeaf`s already folded to 0 at machine
    // init). Avoids launching the `zerocheck_pad_adj` interpreter kernel and
    // avoids a GPU→CPU stream synchronization per shard.
    let padded_row_adjustment: Vec<Ext> = compiled_chips_dev
        .iter()
        .map(|chip| {
            chip.zero_trace_eval.eval(
                public_values,
                powers_of_alpha,
                chip_alpha_offset[chip.chip_idx as usize],
            )
        })
        .collect();

    let public_values_device =
        DeviceBuffer::from_host_slice(public_values, scope).unwrap().into_inner();
    let powers_of_alpha_device =
        DeviceBuffer::from_host_slice(powers_of_alpha, scope).unwrap().into_inner();
    let gkr_powers_device =
        DeviceBuffer::from_host(&Buffer::from(gkr_powers), scope).unwrap().into_inner();
    let powers_of_lambda_device =
        DeviceBuffer::from_host_slice(powers_of_lambda, scope).unwrap().into_inner();

    let seq_tiers = build_seq_tiers(&compiled_chips_dev, &chip_alpha_offset, scope);

    // ---- Per-chip GKR info on device ----
    //
    // The GKR column sweep (formerly inlined in the carrier chunk) is now
    // its own kernel that runs uniformly for every chip with non-zero
    // width. This also fixes the latent gap where ColumnTile-only chips
    // never got GKR.
    let chip_gkr_info_host: Vec<ChipGkrInfoC> = compiled_chips_dev
        .iter()
        .map(|chip| ChipGkrInfoC { main_width: chip.main_width, prep_width: chip.prep_width })
        .collect();
    let chip_gkr_info_dev =
        DeviceBuffer::from_host_slice(&chip_gkr_info_host, scope).unwrap().into_inner();

    // ---- Per-chip geq state on host ----
    //
    // Initial state matches `VirtualGeq::new(initial_height, 1, 0, num_vars)`
    // per chip. Updated on host each fold and evaluated in O(log N) closed form.
    let num_vars = zeta.dimension() as u32;
    let chip_geq_state_host: Vec<VirtualGeqStateC> = initial_heights
        .iter()
        .map(|&h| VirtualGeqStateC {
            threshold: h,
            num_vars,
            geq_coefficient: Ext::one(),
            eq_coefficient: Ext::zero(),
        })
        .collect();

    // Filter chips that should get a geq correction: must have a Sequential
    // carrier (matches the predicate the old in-kernel geq gated on) and a
    // non-zero `pad_adj` (otherwise the contribution is identically zero).
    let geq_chip_indices_host: Vec<u32> = compiled_chips_dev
        .iter()
        .filter(|chip| {
            chip.chunks.iter().any(|c| matches!(c.kind, ChunkKind::Sequential))
                && padded_row_adjustment[chip.chip_idx as usize] != Ext::zero()
        })
        .map(|chip| chip.chip_idx)
        .collect();

    // Fold-metadata scan bookkeeping. `n_columns` is invariant across
    // folds (the fold transforms column heights but leaves the column
    // count unchanged), so a single allocation sized for it suffices for
    // every round.
    let section_size =
        unsafe { sp1_gpu_cudart::sys::kernels::jagged_fold_metadata_section_size() } as usize;
    let initial_n_blocks = data.column_heights.len().div_ceil(section_size).max(1);
    let scan_block_counter = {
        let mut b = Buffer::<u32, _>::with_capacity_in(1, scope.clone());
        b.write_bytes(0, std::mem::size_of::<u32>()).unwrap();
        b
    };
    let scan_flags = Buffer::<u32, _>::with_capacity_in(initial_n_blocks + 1, scope.clone());
    let scan_values = Buffer::<u32, _>::with_capacity_in(initial_n_blocks + 1, scope.clone());

    ZeroCheckJaggedPoly {
        data: Cow::Borrowed(data),
        compiled: compiled_chips_dev,
        machine_bytecode,
        eq_adjustment: Ext::one(),
        zeta,
        claim,
        padded_row_adjustment_host: padded_row_adjustment,
        public_values: public_values_device,
        powers_of_alpha: powers_of_alpha_device,
        gkr_powers: gkr_powers_device,
        powers_of_lambda: powers_of_lambda_device,
        layout_tracker,
        chip_column_layouts_dev,
        chip_column_layouts_host,
        chip_layouts_dev,
        chip_alpha_offset,
        seq_tiers,
        chip_geq_state_host,
        powers_of_lambda_host: powers_of_lambda.to_vec(),
        geq_chip_indices_host,
        chip_gkr_info_dev,
        gkr_vec: None,
        gkr_scratch: None,
        cached_seq_dispatch: [None, None],
        cached_jit_uni_items: None,
        cached_jit_biv_items: None,
        cached_accum_u64: None,
        cached_shared_output: None,
        cached_totals_buf: None,
        scan_block_counter,
        scan_flags,
        scan_values,
    }
}

// ============================================================================
// Per-shard tier construction. Decides the tier-split heuristic once per
// shard (it depends only on the chip max_reg distribution, which is shard-
// static) and uploads the per-tier ChunkStaticC arrays. The per-round
// launcher just builds dispatch tables on top of these.
// ============================================================================

/// Tier-split threshold and minority-ratio heuristic — see
/// `evaluate_zerocheck`'s old in-line decision for the motivation. Tier-split
/// only when the high-`max_reg` chunks are a small minority of all
/// Sequential chunks, otherwise the launch fragmentation cost outweighs the
/// per-thread footprint win.
const TIER_SPLIT_MAX_REG: u16 = 256;

fn build_seq_tiers(
    compiled: &[CompiledChipDevice],
    chip_alpha_offset: &[u32],
    scope: &TaskScope,
) -> [SeqTierStatic; 2] {
    let mut tier1_candidate_count = 0usize;
    let mut total_seq_count = 0usize;
    for chip in compiled.iter() {
        for chunk in chip.chunks.iter() {
            if matches!(chunk.kind, ChunkKind::Sequential) {
                total_seq_count += 1;
                if chunk.max_reg > TIER_SPLIT_MAX_REG {
                    tier1_candidate_count += 1;
                }
            }
        }
    }
    let do_tier_split = total_seq_count > 0
        && tier1_candidate_count > 0
        && tier1_candidate_count * 10 <= total_seq_count;

    let mut tiers: [SeqTierStatic; 2] = std::array::from_fn(|_| SeqTierStatic {
        static_host: Vec::new(),
        chip_indices: Vec::new(),
        max_reg: 0,
        static_buf: None,
    });

    for chip in compiled.iter() {
        let chip_idx = chip.chip_idx;
        for chunk in chip.chunks.iter() {
            if !matches!(chunk.kind, ChunkKind::Sequential) {
                continue;
            }
            let tier: usize =
                if do_tier_split && chunk.max_reg > TIER_SPLIT_MAX_REG { 1 } else { 0 };
            tiers[tier].max_reg = tiers[tier].max_reg.max(chunk.max_reg);
            tiers[tier].chip_indices.push(chip_idx);
            tiers[tier].static_host.push(ChunkStaticC {
                instrs: chunk.instrs,
                leaves: chunk.leaves,
                consts: chunk.consts,
                publics: chunk.publics,
                assert_regs: chunk.assert_regs,
                assert_alphas: chunk.assert_alphas,
                n_instrs: chunk.n_instrs,
                n_asserts: chunk.n_asserts,
                chip_idx,
                // GKR is pre-collapsed into a single 1D vector in round 0 and
                // evaluated/folded linearly across all subsequent rounds.
                gkr_main_width: 0,
                gkr_prep_width: 0,
                chip_alpha_offset: chip_alpha_offset[chip_idx as usize],
            });
        }
    }

    for tier in tiers.iter_mut() {
        if !tier.static_host.is_empty() {
            tier.static_buf =
                Some(DeviceBuffer::from_host_slice(&tier.static_host, scope).unwrap().into_inner());
        }
    }
    tiers
}

/// Refill a cached device buffer in place from a host slice, growing the
/// allocation only when capacity is insufficient. Returns a reference to
/// the (now-refilled) buffer.
fn refill_buffer<'a, T: Copy + DeviceCopy>(
    cache: &'a mut Option<Buffer<T, TaskScope>>,
    host_data: &[T],
    scope: &TaskScope,
) -> &'a Buffer<T, TaskScope> {
    let needed = host_data.len().max(1);
    if cache.as_ref().is_none_or(|b| b.capacity() < needed) {
        *cache = Some(Buffer::with_capacity_in(needed, scope.clone()));
    }
    let buf = cache.as_mut().unwrap();
    // SAFETY: set_len(0) shrinks the buffer's effective length to zero before
    // we refill via extend_from_host_slice. Shrinking len is always safe (no
    // new bytes claimed); the previous bytes are not dropped, but T: Copy so
    // there's nothing to drop.
    unsafe {
        buf.set_len(0);
    }
    buf.extend_from_host_slice(host_data).unwrap();
    cache.as_ref().unwrap()
}

/// Ensure a cached device buffer has at least `len` capacity and set its effective length to `len`
/// (uninitialized contents; caller must overwrite all `len` slots before reading).
fn ensure_uninit_buffer<'a, T: Copy + DeviceCopy>(
    cache: &'a mut Option<Buffer<T, TaskScope>>,
    len: usize,
    scope: &TaskScope,
) -> &'a mut Buffer<T, TaskScope> {
    let needed = len.max(1);
    if cache.as_ref().is_none_or(|b| b.capacity() < needed) {
        *cache = Some(Buffer::with_capacity_in(needed, scope.clone()));
    }
    let buf = cache.as_mut().unwrap();
    // SAFETY: capacity >= needed >= len and T: Copy. Caller guarantees every element in 0..len
    // is written by a GPU kernel before any read.
    unsafe {
        buf.set_len(needed);
    }
    buf
}

/// Build the shard-static `ChipColumnLayoutEntry` array — per-chip
/// column indices + widths within the flat `column_heights` array. Chip
/// widths don't change across rounds, so this runs once and lives on device
/// for every subsequent fold.
///
/// Layout convention (matching v1's evaluate_zerocheck): all chip prep
/// columns at the front, then one prep-padding column, then all chip main
/// columns. The padding column's height is data-dependent but it doesn't
/// belong to any chip; the device chip-layouts kernel reads its prefix-sum
/// contribution implicitly via `start_indices[main_col_idx]`.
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
    chip_column_layouts_dev: &Buffer<ChipColumnLayoutEntry, TaskScope>,
    chip_layouts_dev: &mut Buffer<ChipLayoutC, TaskScope>,
) {
    let n_chips = chip_column_layouts_dev.len() as u32;
    // CUDA rejects grid_dim = 0; an empty chip set means no per-chip work
    // anywhere downstream, so there's nothing to compute.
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
            chip_column_layouts_dev.as_ptr(),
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

/// Build the initial `ShardLayoutTracker` for a shard.
///
/// Chip widths are shard-static. Per-chip prep / main heights come from the
/// trace's table indices (host-known, no device sync). Padding column
/// heights need a single setup-time download of `column_heights` — the
/// padding section is data-dependent but small in column count, and the
/// download happens alongside other setup-time syncs (no extra cost).
/// From this point on the tracker advances entirely on host via the
/// `h.div_ceil(4)*2` recurrence — zero per-round device round-trips.
fn build_layout_tracker<A>(
    chips: &BTreeSet<Chip<Felt, A>>,
    data: &JaggedTraceMle<Felt, TaskScope>,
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

    // Padding column counts come from `TraceDenseData`'s explicit
    // `{prep,main}_padding_col_count` fields — both construction paths
    // (real `jagged_tracegen` and `from_chip_layout`) set them at trace
    // build time, so the host doesn't have to guess at the structure
    // (the real path emits more than one padding column when the "fill to
    // next stacking-multiple" loop allocates several).
    let n_prep_padding = data.dense_data.prep_padding_col_count;
    let n_main_padding = data.dense_data.main_padding_col_count;
    let total_prep_w: usize = chip_prep_w.iter().sum::<u32>() as usize;
    let total_main_w: usize = chip_main_w.iter().sum::<u32>() as usize;

    // Use host-tracked padding heights directly (zero GPU sync). Fall back to
    // a one-time D2H copy only for synthetic callers that did not populate them.
    let (prep_padding_h_pair, main_padding_h_pair) = if data.dense_data.prep_padding_heights.len()
        == n_prep_padding
        && data.dense_data.main_padding_heights.len() == n_main_padding
    {
        (data.dense_data.prep_padding_heights.clone(), data.dense_data.main_padding_heights.clone())
    } else {
        let column_heights: Vec<u32> = unsafe { data.0.column_heights.copy_into_host_vec() };
        debug_assert_eq!(
            column_heights.len(),
            total_prep_w + n_prep_padding + total_main_w + n_main_padding,
            "TraceDenseData padding col counts disagree with column_heights structure",
        );
        let prep_padding_start = total_prep_w;
        let prep_padding_end = prep_padding_start + n_prep_padding;
        let main_padding_start = prep_padding_end + total_main_w;
        (
            column_heights[prep_padding_start..prep_padding_end].to_vec(),
            column_heights[main_padding_start..].to_vec(),
        )
    };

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
// 32-bucket L2 `uint64_t` atomicAdd host reduction + O(log N) closed-form GEQ.
// ============================================================================

const ACCUM_BUCKETS: usize = 32;
const KB_MOD_U128: u128 = 0x7f00_0001;

/// Reduce `32 * N * 4` raw-Montgomery `u64` limb sums accumulated via GPU `atomicAdd`
/// into `N` canonical `Ext` values. Since `val_mont = (x * 2^32) mod P`, summing raw
/// `u32` Montgomery residues in `u128`, taking `% P`, and multiplying by `(2^32 mod P)^{-1}`
/// recovers the exact field sum with zero `unsafe` transmutation.
fn reduce_accum_u64_to_ext<const N: usize>(accum: &[u64]) -> [Ext; N] {
    debug_assert_eq!(accum.len(), ACCUM_BUCKETS * N * 4);
    let inv_r = Felt::from_canonical_u32(0x01ff_fffe).inverse();
    let mut out = [Ext::zero(); N];
    for e in 0..N {
        let mut limbs = [Felt::zero(); 4];
        for k in 0..4 {
            let mut sum: u128 = 0;
            for b in 0..ACCUM_BUCKETS {
                sum += accum[b * (N * 4) + e * 4 + k] as u128;
            }
            let raw_mont = (sum % KB_MOD_U128) as u32;
            limbs[k] = Felt::from_canonical_u32(raw_mont) * inv_r;
        }
        out[e] = Ext::from_base_slice(&limbs);
    }
    out
}

/// Exact `O(n)` closed-form evaluation of `(sum_{i=0}^{k-1} eq(point, i), eq(point, k))`,
/// matching `host_partial_lagrange` bit ordering (`point[0]` = MSB, `point[n - 1]` = LSB).
/// When `k >= (1 << n)`, returns `(Ext::one(), Ext::zero())`.
#[inline]
fn prefix_and_eq(point: &Point<Ext>, k: u32) -> (Ext, Ext) {
    let n = point.dimension();
    if k >= (1u32 << n) {
        return (Ext::one(), Ext::zero());
    }
    let one = Ext::one();
    let mut prefix_sum = Ext::zero();
    let mut prefix_prod = one;
    for j in 0..n {
        let z = *point[j];
        let one_m_z = one - z;
        if ((k >> (n - 1 - j)) & 1) != 0 {
            prefix_sum += prefix_prod * one_m_z;
            prefix_prod *= z;
        } else {
            prefix_prod *= one_m_z;
        }
    }
    (prefix_sum, prefix_prod)
}

/// Advance per-chip `VirtualGeqStateC` on host (`VirtualGeq::fix_last_variable`),
/// bit-for-bit identical to the former GPU `zerocheck_fix_geq_state` kernel.
fn fix_geq_state_host(states: &mut [VirtualGeqStateC], alpha: Ext) {
    let one_m_alpha = Ext::one() - alpha;
    for s in states.iter_mut() {
        assert!(s.num_vars > 0, "VirtualGeqState::fix_last_variable called with num_vars == 0");
        let new_eq = if (s.threshold & 1) == 0 {
            one_m_alpha * s.eq_coefficient
        } else {
            alpha * (s.eq_coefficient + s.geq_coefficient) - s.geq_coefficient
        };
        s.threshold >>= 1;
        s.eq_coefficient = new_eq;
        s.num_vars -= 1;
    }
}

/// Closed-form `O(n_geq_chips * log N)` univariate GEQ corrections (`-λ · pad_adj · S(e)`
/// for `e ∈ {0, 2, -1}`), replacing GPU `zerocheck_geq_corrections`.
fn compute_geq_corrections_uni(
    geq_chip_indices: &[u32],
    geq_states: &[VirtualGeqStateC],
    padded_row_adjustment: &[Ext],
    powers_of_lambda: &[Ext],
    chip_heights_fn: impl Fn(usize) -> u32,
    rest: &Point<Ext>,
) -> [Ext; 3] {
    let mut totals = [Ext::zero(); 3];
    if geq_chip_indices.is_empty() {
        return totals;
    }
    let row_limit = 1u32 << rest.dimension();
    for &chip_idx_u32 in geq_chip_indices {
        let chip_idx = chip_idx_u32 as usize;
        let s = geq_states[chip_idx];
        let in_limit = (chip_heights_fn(chip_idx) / 2).min(row_limit);
        let t = s.threshold >> 1;
        if in_limit == 0 || t >= in_limit {
            continue;
        }
        let (p_lim, _) = prefix_and_eq(rest, in_limit);
        let (p_t, eq_t) = prefix_and_eq(rest, t);
        let sum_from_t = p_lim - p_t;
        let sum_after_t = sum_from_t - eq_t;
        let (az, ao) = if (s.threshold & 1) == 0 {
            (
                sum_from_t * s.geq_coefficient + eq_t * s.eq_coefficient,
                sum_from_t * s.geq_coefficient,
            )
        } else {
            (
                sum_after_t * s.geq_coefficient,
                sum_from_t * s.geq_coefficient + eq_t * s.eq_coefficient,
            )
        };
        let s0 = az;
        let s1 = (ao + ao) - az;
        let s2 = (az + az) - ao;
        let coeff = powers_of_lambda[chip_idx] * padded_row_adjustment[chip_idx];
        totals[0] -= coeff * s0;
        totals[1] -= coeff * s1;
        totals[2] -= coeff * s2;
    }
    totals
}

#[inline]
fn biv_lin_interp(v0: Ext, v1: Ext, code: u8) -> Ext {
    match code {
        0 => v0,
        1 => v1,
        2 => (v1 + v1) - v0,
        _ => (v0 + v0) - v1,
    }
}

/// Closed-form `O(n_geq_chips * log N)` bivariate GEQ corrections (`-λ · pad_adj · S(node)`
/// for all 12 non-boolean nodes of `{0, 1, 2, -1}^2`), replacing GPU
/// `zerocheck_geq_corrections_bivariate`.
fn compute_geq_corrections_biv(
    geq_chip_indices: &[u32],
    geq_states: &[VirtualGeqStateC],
    padded_row_adjustment: &[Ext],
    powers_of_lambda: &[Ext],
    chip_heights_fn: impl Fn(usize) -> u32,
    rest: &Point<Ext>,
) -> [Ext; 12] {
    const NODES: [(u8, u8); 12] = [
        (0, 2),
        (0, 3),
        (1, 2),
        (1, 3),
        (2, 0),
        (2, 1),
        (2, 2),
        (2, 3),
        (3, 0),
        (3, 1),
        (3, 2),
        (3, 3),
    ];
    let mut totals = [Ext::zero(); 12];
    if geq_chip_indices.is_empty() {
        return totals;
    }
    let quad_limit = 1u32 << rest.dimension();
    for &chip_idx_u32 in geq_chip_indices {
        let chip_idx = chip_idx_u32 as usize;
        let s = geq_states[chip_idx];
        let in_limit = chip_heights_fn(chip_idx).div_ceil(4).min(quad_limit);
        let t = s.threshold >> 2;
        if in_limit == 0 || t >= in_limit {
            continue;
        }
        let r_mod = s.threshold & 3;
        let (p_lim, _) = prefix_and_eq(rest, in_limit);
        let (p_t, eq_t) = prefix_and_eq(rest, t);
        let sum_from_t = p_lim - p_t;
        let sum_after_t = sum_from_t - eq_t;
        let geq_from_t = sum_from_t * s.geq_coefficient;
        let geq_after_t = sum_after_t * s.geq_coefficient;
        let eq_boost = eq_t * s.eq_coefficient;
        let mut a = [Ext::zero(); 4];
        for c in 0..4u32 {
            a[c as usize] = if c < r_mod {
                geq_after_t
            } else if c == r_mod {
                geq_from_t + eq_boost
            } else {
                geq_from_t
            };
        }
        let coeff = powers_of_lambda[chip_idx] * padded_row_adjustment[chip_idx];
        for (e, &(ix, iy)) in NODES.iter().enumerate() {
            let t0 = biv_lin_interp(a[0], a[1], iy);
            let t1 = biv_lin_interp(a[2], a[3], iy);
            let sv = biv_lin_interp(t0, t1, ix);
            totals[e] -= coeff * sv;
        }
    }
    totals
}

// ============================================================================
// Linear 1D GKR pre-collapse builder (round 0).
// ============================================================================

struct GkrRound0Inputs {
    row_limit: u32,
    chip_layouts_ptr: *const ChipLayoutC,
    chip_gkr_info_ptr: *const ChipGkrInfoC,
    trace_ptr: *const Felt,
    gkr_powers_ptr: *const Ext,
    partial_lagrange_ptr: *const Ext,
    powers_of_lambda_ptr: *const Ext,
    corner_accum_u64_ptr: *mut u64,
}

/// Build the round-0 1D pre-collapsed GKR vector `G_0` across all active chips in a single
/// 1-thread-per-row coalesced pass over the base-field trace. When `partial_lagrange_ptr` and
/// `corner_accum_u64_ptr` are non-null, fuses the 4-corner bivariate GKR reduction directly into
/// the 32-bucket `uint64_t` accumulators at `corner_accum_u64_ptr`.
fn build_gkr_vec_round0(
    compiled: &[CompiledChipDevice],
    layout_tracker: &ShardLayoutTracker,
    inputs: GkrRound0Inputs,
    backend: &TaskScope,
) -> Option<(Buffer<Ext, TaskScope>, u32)> {
    const BLOCK: u32 = 256;
    let mut active: Vec<(u32, u32)> = compiled
        .iter()
        .filter(|c| c.main_width + c.prep_width > 0)
        .filter_map(|c| {
            let eff_h =
                layout_tracker.chip_height_elements(c.chip_idx as usize).min(inputs.row_limit);
            if eff_h > 0 {
                Some((c.chip_idx, eff_h))
            } else {
                None
            }
        })
        .collect();
    if active.is_empty() {
        return None;
    }
    // Sort descending by `eff_h` so threads break immediately once `row >= chip_eff_h[ci]`.
    active.sort_unstable_by_key(|a| std::cmp::Reverse(a.1));
    let n_quads_total = active[0].1.div_ceil(4);
    let n_elems = n_quads_total * 4;
    let n_active_chips = active.len() as u32;
    let chip_ids_host: Vec<u32> = active.iter().map(|&(id, _)| id).collect();
    let chip_eff_h_host: Vec<u32> = active.iter().map(|&(_, h)| h).collect();
    let chip_ids_dev = DeviceBuffer::from_host_slice(&chip_ids_host, backend).unwrap().into_inner();
    let chip_eff_h_dev =
        DeviceBuffer::from_host_slice(&chip_eff_h_host, backend).unwrap().into_inner();

    let mut gkr_out = Buffer::<Ext, _>::with_capacity_in(n_elems as usize, backend.clone());
    // SAFETY: `zerocheck_gkr_build_and_corners_kb` writes all `n_elems` entries.
    unsafe { gkr_out.assume_init() };
    let n_blocks = n_elems.div_ceil(BLOCK);
    unsafe {
        let args = args!(
            chip_ids_dev.as_ptr(),
            chip_eff_h_dev.as_ptr(),
            n_active_chips,
            n_elems,
            inputs.chip_layouts_ptr,
            inputs.chip_gkr_info_ptr,
            inputs.trace_ptr,
            inputs.gkr_powers_ptr,
            inputs.partial_lagrange_ptr,
            inputs.powers_of_lambda_ptr,
            gkr_out.as_mut_ptr(),
            inputs.corner_accum_u64_ptr
        );
        backend
            .launch_kernel(
                zerocheck_gkr_build_and_corners_kb_kernel(),
                (n_blocks, 1, 1),
                (BLOCK, 1, 1),
                &args,
                0,
            )
            .unwrap();
    }
    Some((gkr_out, n_elems))
}

// ============================================================================
// Per-round kernel launcher.
// ============================================================================

// SAFETY contract for the `unsafe` blocks in this function:
//
// * **Slot pointer arithmetic** (`shared_output_ptr.add(slot)`): every `slot`
//   is computed by the slot-counting pass above (`tier_slot[t]`, `ct_slots[i]`,
//   `geq_slot`, `gkr_slot`) which reserves exactly that many `Ext` cells in
//   `shared_output` via `total_slots`. `shared_output` is sized to
//   `total_slots.max(1)`; offsets are by construction in-bounds.
// * **`args!` tuples**: each tuple matches the C signature of the kernel it
//   feeds (`fused_sequential_kernel_for(max_reg)`, `zerocheck_geq_corrections`,
//   `zerocheck_gkr_1d_eval`, the per-chunk ColumnTile fallback) — these signatures are
//   declared in `sys/include/zerocheck/*.cuh`. Every pointer in the tuple is
//   live for the launch (kept alive by the borrows on `poly` and the local
//   buffers above the launch).
// * **`Tensor::assume_init`**: the matching kernel writes every reserved slot
//   before we read back; subsequent reads of `shared_output` only touch
//   slots reserved for already-launched kernels in this function.
// * **`copy_into_host_vec`**: all device writes are sequenced via `backend`'s
//   stream, so the final host copy at the end of the function reads only
//   initialized memory.
pub(crate) fn evaluate_zerocheck<'b, K: Field>(
    poly: &mut ZeroCheckJaggedPoly<'b, K>,
) -> UnivariatePolynomial<Ext>
where
    TaskScope: EvalKernels<K>,
{
    let backend = poly.data.backend();
    // Three evaluation points per univariate round (degree-2 polynomial
    // recovered by Lagrange interpolation downstream).
    const NUM_EVAL_POINT: usize = 3;
    // Cap on grid x-dim for the ColumnTile fallback. Beyond this, blocks
    // oversubscribe SMs and the per-block reduce overhead dominates.
    const MAX_GRID: u32 = 4096;
    // Block size per tier, keyed off the tier's worst-case `max_reg`: above
    // 128 the per-thread `regs[]` array crosses into a bigger MAX_REGS
    // template and we need a smaller block so enough warps still fit per SM
    // for latency hiding.
    const BLOCK_SIZE_LOW_REG: u32 = 256;
    const BLOCK_SIZE_HIGH_REG: u32 = 64;
    // Each thread handles this many rows from its tile (matches the old
    // grid-stride loop's `GRID_STRIDE_ROWS_PER_THREAD` so the reduce
    // overhead is amortised the same way). Tile size = block_size * this.
    const ROWS_PER_THREAD: u32 = 4;

    let (rest, last) = poly.zeta.split_at(poly.zeta.dimension() - 1);
    let last = *last[0];
    let rest_point = DevicePoint::from_host(&rest, backend).unwrap();
    let partial_lagrange = rest_point.partial_lagrange();
    let rest_point_dim = rest.dimension() as u32;

    let trace_ptr = poly.data.as_ref().dense_data.dense.as_ptr();
    let chip_layouts_ptr = poly.chip_layouts_dev.as_ptr();

    // Non-bivariate round-0 fallback (e.g. `max_log_row_count == 1`, ColumnTile, or legacy mode):
    // lazily build the 1D GKR pre-collapse vector `G_0` once from the base-field trace.
    if poly.gkr_vec.is_none() && <TaskScope as EvalKernels<K>>::is_base_field() {
        let row_limit = 1u32 << poly.zeta.dimension();
        poly.gkr_vec = build_gkr_vec_round0(
            &poly.compiled,
            &poly.layout_tracker,
            GkrRound0Inputs {
                row_limit,
                chip_layouts_ptr,
                chip_gkr_info_ptr: poly.chip_gkr_info_dev.as_ptr(),
                trace_ptr: trace_ptr.cast::<Felt>(),
                gkr_powers_ptr: poly.gkr_powers.as_ptr(),
                partial_lagrange_ptr: std::ptr::null(),
                powers_of_lambda_ptr: poly.powers_of_lambda.as_ptr(),
                corner_accum_u64_ptr: std::ptr::null_mut(),
            },
            backend,
        );
    }

    let block_size_for = |tier: usize| -> u32 {
        if poly.seq_tiers[tier].max_reg > 128 {
            BLOCK_SIZE_HIGH_REG
        } else {
            BLOCK_SIZE_LOW_REG
        }
    };

    // ---- Walk active chips for ColumnTile fallback launches ----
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

    // ---- Sequential chunks: multi-chip batched JIT native SSA + interpreter fallback ----
    let jit_min_rows: u32 = {
        static JIT_MIN_ROWS: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *JIT_MIN_ROWS.get_or_init(|| {
            std::env::var("SP1_GPU_ZC_JIT_MIN_ROWS")
                .ok()
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(128)
        })
    };
    struct JitUniBatchLaunch {
        func: *mut std::ffi::c_void,
        items_offset: usize,
        n_items: u32,
        total_tiles: u32,
    }
    let mut all_uni_items: Vec<crate::jit::UniBatchItem> = Vec::new();
    let mut jit_launches: Vec<JitUniBatchLaunch> = Vec::new();
    let mut chip_jit_handled = vec![false; poly.compiled.len()];
    if <TaskScope as EvalKernels<K>>::supports_jit_uni() {
        if let Some(machine_jit) = poly.machine_bytecode.jit.as_ref() {
            let mut chip_row_counts = vec![0u32; poly.compiled.len()];
            let mut chip_reqs: Vec<(u32, u32, bool)> = Vec::with_capacity(poly.compiled.len());
            for chip in poly.compiled.iter() {
                let chip_idx = chip.chip_idx;
                let row_count = poly.layout_tracker.chip_height_elements(chip_idx as usize) / 2;
                if row_count == 0 {
                    continue;
                }
                chip_row_counts[chip_idx as usize] = row_count;
                chip_reqs.push((chip_idx, chip.machine_chip_idx, row_count >= jit_min_rows));
            }
            if let Some(res) = machine_jit.resolve_shard_batches(&chip_reqs) {
                let n_batches = res.batch_kernels.len();
                let mut per_batch: Vec<Vec<(u32, u32, u32, u32, u32)>> =
                    (0..n_batches).map(|_| Vec::new()).collect();
                for (chip_idx, locs) in res.handled_chips {
                    let row_count = chip_row_counts[chip_idx as usize];
                    let tile_rows = crate::jit::adaptive_uni_tile_rows(row_count);
                    let rows_per_tile = tile_rows / crate::jit::JIT_TILE_SIZE;
                    let n_tiles = row_count.div_ceil(tile_rows);
                    for loc in locs.iter() {
                        per_batch[loc.batch_id].push((
                            chip_idx,
                            row_count,
                            n_tiles,
                            loc.local_group_id,
                            rows_per_tile,
                        ));
                    }
                    chip_jit_handled[chip_idx as usize] = true;
                }
                for (batch_id, mut entries) in per_batch.into_iter().enumerate() {
                    if entries.is_empty() {
                        continue;
                    }
                    let func = res.batch_kernels[batch_id].unwrap().uni_ext_batch;
                    // Longest-processing-time-first within each batch to avoid wave-tail stragglers.
                    entries.sort_unstable_by_key(|e| std::cmp::Reverse(e.2));
                    let items_offset = all_uni_items.len();
                    let n_items = entries.len() as u32;
                    let mut tile_cursor = 0u32;
                    for (chip_idx, row_count, n_tiles, group_id, rows_per_tile) in entries {
                        let tile_start = tile_cursor;
                        tile_cursor += n_tiles;
                        all_uni_items.push(crate::jit::UniBatchItem {
                            tile_end: tile_cursor,
                            tile_start,
                            chip_idx,
                            chip_alpha_offset: poly.chip_alpha_offset[chip_idx as usize],
                            row_count,
                            group_id,
                            rows_per_tile,
                            _pad1: 0,
                        });
                    }
                    jit_launches.push(JitUniBatchLaunch {
                        func,
                        items_offset,
                        n_items,
                        total_tiles: tile_cursor,
                    });
                }
            }
        }
    }
    let mut dispatch_tiers: [Vec<BlockDispatchC>; 2] = [Vec::new(), Vec::new()];
    for (t, tier) in poly.seq_tiers.iter().enumerate() {
        let interp_tile = block_size_for(t) * ROWS_PER_THREAD;
        for (chunk_idx_in_tier, &chip_idx) in tier.chip_indices.iter().enumerate() {
            if chip_jit_handled[chip_idx as usize] {
                continue;
            }
            let row_count = poly.layout_tracker.chip_height_elements(chip_idx as usize) / 2;
            if row_count == 0 {
                continue;
            }
            let mut row_offset = 0u32;
            while row_offset < row_count {
                let n_rows = (row_count - row_offset).min(interp_tile);
                dispatch_tiers[t].push(BlockDispatchC {
                    chunk_id: chunk_idx_in_tier as u32,
                    row_offset,
                    n_rows,
                });
                row_offset += interp_tile;
            }
        }
    }
    // Longest-processing-time-first ordering for multi-stream load balancing.
    jit_launches.sort_unstable_by_key(|a| std::cmp::Reverse(a.total_tiles));

    // ---- 1D pre-collapsed GKR evaluation sizing ----
    let gkr_eval_params: Option<(u32, u32)> = poly.gkr_vec.as_ref().and_then(|(_, n_elems)| {
        let row_limit = 1u32 << rest_point_dim;
        let n_pairs = n_elems.div_ceil(2).min(row_limit);
        if n_pairs == 0 {
            None
        } else {
            let n_blocks = n_pairs.div_ceil(1024).min(256).max(1);
            Some((*n_elems, n_blocks))
        }
    });

    // ---- 32-bucket L2 `uint64_t` atomicAdd accumulators (3 KiB) + optional fallback slots ----
    const UNI_ACCUM_U64_LEN: usize = ACCUM_BUCKETS * NUM_EVAL_POINT * 4;
    let need_accum_u64 = !jit_launches.is_empty() || gkr_eval_params.is_some();
    let accum_u64_ptr = if need_accum_u64 {
        let buf = ensure_uninit_buffer(&mut poly.cached_accum_u64, UNI_ACCUM_U64_LEN, backend);
        unsafe {
            buf.set_len(0);
        }
        buf.write_bytes(0, UNI_ACCUM_U64_LEN * std::mem::size_of::<u64>()).unwrap();
        buf.as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };

    let mut tier_slot: [usize; 2] = [0, 0];
    let mut fallback_slots: usize = 0;
    for t in 0..2 {
        tier_slot[t] = fallback_slots;
        fallback_slots += dispatch_tiers[t].len() * NUM_EVAL_POINT;
    }
    let mut ct_slots: Vec<(usize, u32)> = Vec::with_capacity(ct_launches.len());
    let ct_block_size: u32 = 128; // unchanged for ColumnTile fallback
    for &(_, chunk, row_count) in &ct_launches {
        let total = chunk.n_terms as u64 * row_count as u64;
        let n_blocks = if total == 0 {
            0
        } else {
            total.div_ceil(ct_block_size as u64).min(MAX_GRID as u64).max(1) as u32
        };
        ct_slots.push((fallback_slots, n_blocks));
        fallback_slots += (n_blocks as usize) * NUM_EVAL_POINT;
    }
    let shared_output_ptr = if fallback_slots > 0 {
        ensure_uninit_buffer(&mut poly.cached_shared_output, fallback_slots, backend).as_mut_ptr()
    } else {
        std::ptr::null_mut()
    };

    // ---- Launch Sequential chunks (batched JIT native SSA kernels + any interpreter tiers) ----
    let total_jit_tiles: u32 = jit_launches.iter().map(|l| l.total_tiles).sum();
    let jit_pool_guard = if jit_launches.len() > 1 && total_jit_tiles > 8 {
        Some(crate::jit::JitStreamPoolGuard::checkout())
    } else {
        None
    };
    let mut jit_n_aux: usize = 0;
    let raw_stream = backend.raw_stream();
    if !jit_launches.is_empty() {
        let items_dev_ptr =
            refill_buffer(&mut poly.cached_jit_uni_items, &all_uni_items, backend).as_ptr();
        let launch_one = |i: usize, stream: *mut std::ffi::c_void| {
            let launch = &jit_launches[i];
            unsafe {
                crate::jit::launch_jit_uni_batch(
                    launch.func,
                    launch.total_tiles,
                    stream,
                    crate::jit::UniBatchLaunchArgs {
                        chip_layouts: chip_layouts_ptr,
                        trace_data: trace_ptr.cast(),
                        public_values: poly.public_values.as_ptr(),
                        powers_of_alpha: poly.powers_of_alpha.as_ptr(),
                        partial_lagrange: partial_lagrange.as_ptr(),
                        powers_of_lambda: poly.powers_of_lambda.as_ptr(),
                        items: items_dev_ptr.add(launch.items_offset),
                        n_items: launch.n_items,
                        rest_point_dim,
                        accum_u64: accum_u64_ptr,
                    },
                );
            }
        };
        if let Some(pool) = jit_pool_guard.as_ref() {
            unsafe {
                jit_n_aux = pool.fan_out_begin(raw_stream, jit_launches.len(), launch_one);
            }
        } else {
            for i in 0..jit_launches.len() {
                launch_one(i, raw_stream);
            }
        }
    }
    for t in 0..2 {
        if dispatch_tiers[t].is_empty() {
            continue;
        }
        let bs = block_size_for(t);
        let dispatch_ptr =
            refill_buffer(&mut poly.cached_seq_dispatch[t], &dispatch_tiers[t], backend).as_ptr();
        let static_ptr = poly.seq_tiers[t].static_buf.as_ref().unwrap().as_ptr();
        let max_reg = poly.seq_tiers[t].max_reg;
        let out_ptr = unsafe { shared_output_ptr.add(tier_slot[t]) };
        let shmem_bytes = (bs as usize / 32).max(1) * std::mem::size_of::<Ext>();
        unsafe {
            let args = args!(
                dispatch_ptr,
                static_ptr,
                chip_layouts_ptr,
                trace_ptr,
                poly.public_values.as_ptr(),
                poly.powers_of_alpha.as_ptr(),
                partial_lagrange.as_ptr(),
                poly.powers_of_lambda.as_ptr(),
                poly.gkr_powers.as_ptr(),
                rest_point_dim,
                out_ptr
            );
            backend
                .launch_kernel(
                    <TaskScope as EvalKernels<K>>::fused_sequential_kernel_for(max_reg),
                    (dispatch_tiers[t].len() as u32, 1, 3),
                    (bs, 1, 1),
                    &args,
                    shmem_bytes,
                )
                .unwrap();
        }
    }

    // Launch any remaining ColumnTile chunks individually (typically zero
    // for current SP1 workloads).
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
            &poly.public_values,
            &poly.powers_of_alpha,
            poly.chip_alpha_offset[chip_idx as usize],
            partial_lagrange.as_ptr(),
            &poly.powers_of_lambda,
            chip_idx,
            rest_point_dim,
            0,
            row_count,
            n_blocks,
            ct_block_size,
            out_slot,
        );
    }

    // ---- 1D pre-collapsed GKR evaluation (direct atomicAdd into `accum_u64`) ----
    if let (Some((gkr_buf, _)), Some((n_elems, gkr_blocks))) =
        (poly.gkr_vec.as_ref(), gkr_eval_params)
    {
        const GKR_1D_BLOCK: u32 = 256;
        unsafe {
            let args = args!(
                gkr_buf.as_ptr(),
                n_elems,
                partial_lagrange.as_ptr(),
                rest_point_dim,
                accum_u64_ptr
            );
            backend
                .launch_kernel(
                    zerocheck_gkr_1d_eval_kernel(),
                    (gkr_blocks, 1, 1),
                    (GKR_1D_BLOCK, 1, 1),
                    &args,
                    0,
                )
                .unwrap();
        }
    }

    // Compute exact O(log N) closed-form per-chip GEQ corrections on CPU while GPU runs.
    let mut totals = compute_geq_corrections_uni(
        &poly.geq_chip_indices_host,
        &poly.chip_geq_state_host,
        &poly.padded_row_adjustment_host,
        &poly.powers_of_lambda_host,
        |idx| poly.layout_tracker.chip_height_elements(idx),
        &rest,
    );

    // Join JIT worker streams before downloading the 3 KiB 32-bucket accumulators.
    if let Some(pool) = jit_pool_guard.as_ref() {
        unsafe {
            pool.fan_out_join(raw_stream, jit_n_aux);
        }
    }

    // Fallback interpreter/ColumnTile aggregation (only when non-JIT chunks ran).
    if fallback_slots > 0 {
        let totals_buf = ensure_uninit_buffer(&mut poly.cached_totals_buf, NUM_EVAL_POINT, backend);
        const AGG_BLOCK_SIZE: u32 = 256;
        let shmem_bytes = (AGG_BLOCK_SIZE as usize / 32) * std::mem::size_of::<Ext>();
        unsafe {
            let args = args!(
                shared_output_ptr as *const Ext,
                (fallback_slots as u32),
                totals_buf.as_mut_ptr()
            );
            backend
                .launch_kernel(
                    zerocheck_aggregate_partials_kernel(),
                    (1u32, 1u32, 1u32),
                    (AGG_BLOCK_SIZE, 1u32, 1u32),
                    &args,
                    shmem_bytes,
                )
                .unwrap();
        }
        let fb_vec: Vec<Ext> = unsafe { totals_buf.copy_into_host_vec() };
        for e in 0..NUM_EVAL_POINT {
            totals[e] += fb_vec[e];
        }
    }

    if need_accum_u64 {
        let accum_host: Vec<u64> =
            unsafe { poly.cached_accum_u64.as_ref().unwrap().copy_into_host_vec() };
        let gpu_totals =
            reduce_accum_u64_to_ext::<NUM_EVAL_POINT>(&accum_host[..UNI_ACCUM_U64_LEN]);
        for e in 0..NUM_EVAL_POINT {
            totals[e] += gpu_totals[e];
        }
    }
    // `jit_pool_guard` is no longer needed once the stream sync above has completed all
    // worker-stream kernels.
    drop(jit_pool_guard);

    // Apply last_var_eq and eq_adjustment (mirror v1's evaluate_zerocheck).
    let mut xs = vec![Ext::from_canonical_u32(0), Ext::from_canonical_u32(2), -Ext::one()];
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

/// Launch a chunk against a caller-provided device output pointer.
/// All launches in a round write into one shared buffer; the caller does a
/// single sync + copy_into_host at the end.
#[allow(clippy::too_many_arguments)]
fn launch_chunk_into<K: Field>(
    scope: &TaskScope,
    chunk: &ChunkDeviceBufs,
    trace_ptr: *const K,
    chip_layouts_ptr: *const ChipLayoutC,
    public_values: &Buffer<Felt, TaskScope>,
    powers_of_alpha: &Buffer<Ext, TaskScope>,
    chip_alpha_offset: u32,
    partial_lagrange_ptr: *const Ext,
    powers_of_lambda: &Buffer<Ext, TaskScope>,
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
        // Sequential chunks are dispatched through the fused kernel
        // (`evaluate_zerocheck`); `launch_chunk_into` only ever sees ColumnTile.
        ChunkKind::Sequential => {
            unreachable!("Sequential chunks go through the fused kernel, not launch_chunk_into")
        }
        // SAFETY: `chip_alpha_offset` ≤ `powers_of_alpha.len()` — it is
        // `max_num_constraints - chip.num_constraints`, a slot index into
        // the reversed alpha table sized `max_num_constraints`. The shifted
        // pointer is only dereferenced on the GPU through the kernel's
        // `alpha_idx`-bounded reads. `args!` matches
        // `zerocheck_column_tile_<kb|ext>_kernel`'s C signature in
        // `sys/include/zerocheck/column_tile.cuh`; every pointer in the
        // tuple borrows from a caller-owned buffer that outlives the launch.
        ChunkKind::ColumnTile => unsafe {
            // ColumnTile chunks store chip-relative `alpha_idx`; shift the
            // `powers_of_alpha` base by the per-chip offset.
            let powers_of_alpha_shifted = powers_of_alpha.as_ptr().add(chip_alpha_offset as usize);
            let args = args!(
                chunk.terms,
                chunk.n_terms,
                chunk.leaves,
                chunk.consts,
                chunk.publics,
                trace_ptr,
                chip_layouts_ptr,
                public_values.as_ptr(),
                powers_of_alpha_shifted,
                partial_lagrange_ptr,
                powers_of_lambda.as_ptr(),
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

/// The tiered bivariate fused-sequential kernel for the first round's base-field trace.
fn bivariate_sequential_kernel_for(max_reg_in_tier: u16) -> KernelPtr {
    unsafe {
        if max_reg_in_tier <= 32 {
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

/// Evaluates the bivariate round polynomial of the fused first two rounds on the interpolation
/// grid `{0, 1, 2, 4}^2` of the last two variables, in a single pass over the base-field trace.
///
/// Returns `grid[ix][iy]` — the eq-weighted, lambda-RLC'ed sums over the trace quadruples at node
/// `(ZEROCHECK_NODE_XS[ix], ZEROCHECK_NODE_XS[iy])`, excluding the eq factors in the last two
/// variables and the `eq_adjustment` (which the message assembly applies). The four boolean
/// corners hold only the GKR opening batch: constraint values vanish on real rows there and the
/// padded rows' values cancel exactly against the geq correction, so neither is computed. The 12
/// non-boolean nodes hold constraint sums (via the bivariate bytecode kernel), the bilinearly
/// extended GKR batch, and the geq corrections.
///
/// The caller must ensure no active chip has a ColumnTile chunk — those only have a univariate
/// kernel — and that the poly has at least two variables.
pub(crate) fn evaluate_zerocheck_bivariate(
    poly: &mut ZeroCheckJaggedPoly<'_, Felt>,
) -> [[Ext; 4]; 4] {
    let backend = poly.data.backend();
    // The 12 non-boolean grid nodes evaluated by the constraint + geq kernels, and the 4 boolean
    // corners swept by the GKR corner kernel. Must match `bivariate.cuh`.
    const NUM_NODES: usize = 12;
    const NUM_CORNERS: usize = 4;
    const BLOCK_SIZE_LOW_REG: u32 = 256;
    const BLOCK_SIZE_HIGH_REG: u32 = 64;
    // One quadruple per thread; adjacent blocks evaluate the twelve nodes of each tile.
    const ROWS_PER_THREAD: u32 = 1;

    debug_assert!(poly.zeta.dimension() >= 2);
    let (rest, _) = poly.zeta.split_at(poly.zeta.dimension() - 2);
    let rest_point = DevicePoint::from_host(&rest, backend).unwrap();
    let partial_lagrange = rest_point.partial_lagrange();
    let rest_point_dim = rest.dimension() as u32;

    let trace_ptr = poly.data.as_ref().dense_data.dense.as_ptr();
    let chip_layouts_ptr = poly.chip_layouts_dev.as_ptr();

    let block_size_for = |tier: usize| -> u32 {
        if poly.seq_tiers[tier].max_reg > 128 {
            BLOCK_SIZE_HIGH_REG
        } else {
            BLOCK_SIZE_LOW_REG
        }
    };

    // ---- Sequential chunks over row QUADRUPLES: multi-chip batched JIT + interpreter fallback ----
    struct JitBivBatchLaunch {
        func: *mut std::ffi::c_void,
        items_offset: usize,
        n_items: u32,
        total_tiles: u32,
    }
    let mut all_biv_items: Vec<crate::jit::BivBatchItem> = Vec::new();
    let mut jit_launches: Vec<JitBivBatchLaunch> = Vec::new();
    let mut chip_jit_handled = vec![false; poly.compiled.len()];
    if let Some(machine_jit) = poly
        .machine_bytecode
        .jit
        .as_ref()
        .filter(|_| poly.layout_tracker.is_quad_aligned() && ((trace_ptr as usize) & 15) == 0)
    {
        let mut chip_heights = vec![(0u32, 0u32); poly.compiled.len()];
        let mut chip_reqs: Vec<(u32, u32, bool)> = Vec::with_capacity(poly.compiled.len());
        for chip in poly.compiled.iter() {
            let chip_idx = chip.chip_idx;
            let chip_height = poly.layout_tracker.chip_height_elements(chip_idx as usize);
            let quad_count = chip_height.div_ceil(4);
            if quad_count == 0 || (chip_height & 3) != 0 {
                continue;
            }
            chip_heights[chip_idx as usize] = (chip_height, quad_count);
            chip_reqs.push((chip_idx, chip.machine_chip_idx, true));
        }
        if let Some(res) = machine_jit.resolve_shard_batches(&chip_reqs) {
            let n_batches = res.batch_kernels.len();
            let mut per_batch: Vec<Vec<(u32, u32, u32, u32, u32, u32)>> =
                (0..n_batches).map(|_| Vec::new()).collect();
            for (chip_idx, locs) in res.handled_chips {
                let (chip_height, quad_count) = chip_heights[chip_idx as usize];
                let tile_quads = crate::jit::adaptive_biv_tile_quads(quad_count);
                let quads_per_tile = tile_quads / crate::jit::JIT_TILE_SIZE;
                let n_tiles = quad_count.div_ceil(tile_quads);
                for loc in locs.iter() {
                    per_batch[loc.batch_id].push((
                        chip_idx,
                        chip_height,
                        quad_count,
                        n_tiles,
                        loc.local_group_id,
                        quads_per_tile,
                    ));
                }
                chip_jit_handled[chip_idx as usize] = true;
            }
            for (batch_id, mut entries) in per_batch.into_iter().enumerate() {
                if entries.is_empty() {
                    continue;
                }
                let func = res.batch_kernels[batch_id].unwrap().biv_kb_batch;
                entries.sort_unstable_by_key(|e| std::cmp::Reverse(e.3));
                let items_offset = all_biv_items.len();
                let n_items = entries.len() as u32;
                let mut tile_cursor = 0u32;
                for (chip_idx, chip_height, quad_count, n_tiles, group_id, quads_per_tile) in
                    entries
                {
                    let tile_start = tile_cursor;
                    tile_cursor += n_tiles;
                    all_biv_items.push(crate::jit::BivBatchItem {
                        tile_end: tile_cursor,
                        tile_start,
                        chip_idx,
                        chip_alpha_offset: poly.chip_alpha_offset[chip_idx as usize],
                        chip_height,
                        quad_count,
                        group_id,
                        quads_per_tile,
                    });
                }
                jit_launches.push(JitBivBatchLaunch {
                    func,
                    items_offset,
                    n_items,
                    total_tiles: tile_cursor,
                });
            }
        }
    }
    let mut dispatch_tiers: [Vec<BlockDispatchC>; 2] = [Vec::new(), Vec::new()];
    for (t, tier) in poly.seq_tiers.iter().enumerate() {
        let interp_tile = block_size_for(t) * ROWS_PER_THREAD;
        for (chunk_idx_in_tier, &chip_idx) in tier.chip_indices.iter().enumerate() {
            if chip_jit_handled[chip_idx as usize] {
                continue;
            }
            let quad_count =
                poly.layout_tracker.chip_height_elements(chip_idx as usize).div_ceil(4);
            if quad_count == 0 {
                continue;
            }
            let mut row_offset = 0u32;
            while row_offset < quad_count {
                let n_rows = (quad_count - row_offset).min(interp_tile);
                dispatch_tiers[t].push(BlockDispatchC {
                    chunk_id: chunk_idx_in_tier as u32,
                    row_offset,
                    n_rows,
                });
                row_offset += interp_tile;
            }
        }
    }
    jit_launches.sort_unstable_by_key(|a| std::cmp::Reverse(a.total_tiles));

    // ---- 32-bucket L2 `uint64_t` atomicAdd accumulators (16 KiB: 12 nodes + 4 corners) ----
    const BIV_NODE_U64_LEN: usize = ACCUM_BUCKETS * NUM_NODES * 4;
    const BIV_CORNER_U64_LEN: usize = ACCUM_BUCKETS * NUM_CORNERS * 4;
    const BIV_TOTAL_U64_LEN: usize = BIV_NODE_U64_LEN + BIV_CORNER_U64_LEN;
    let accum_u64_ptr = {
        let buf = ensure_uninit_buffer(&mut poly.cached_accum_u64, BIV_TOTAL_U64_LEN, backend);
        unsafe {
            buf.set_len(0);
        }
        buf.write_bytes(0, BIV_TOTAL_U64_LEN * std::mem::size_of::<u64>()).unwrap();
        buf.as_mut_ptr()
    };
    let corner_accum_u64_ptr = unsafe { accum_u64_ptr.add(BIV_NODE_U64_LEN) };

    // Optional fallback buffer only when interpreter tiers are non-empty.
    let mut tier_slot: [usize; 2] = [0, 0];
    let mut fallback_node_slots: usize = 0;
    for t in 0..2 {
        tier_slot[t] = fallback_node_slots;
        fallback_node_slots += dispatch_tiers[t].len() * NUM_NODES;
    }
    let mut node_partials: Option<Tensor<Ext, TaskScope>> = if fallback_node_slots > 0 {
        let mut t = Tensor::with_sizes_in([fallback_node_slots], backend.clone());
        unsafe {
            t.assume_init();
        }
        Some(t)
    } else {
        None
    };
    let node_partials_ptr = node_partials.as_mut().map_or(std::ptr::null_mut(), |t| t.as_mut_ptr());

    // ---- Launch bivariate Sequential chunks (batched JIT + any interpreter tiers) ----
    let total_jit_tiles: u32 = jit_launches.iter().map(|l| l.total_tiles).sum();
    let jit_pool_guard = if jit_launches.len() > 1 && total_jit_tiles > 32 {
        Some(crate::jit::JitStreamPoolGuard::checkout())
    } else {
        None
    };
    let mut jit_n_aux: usize = 0;
    let raw_stream = backend.raw_stream();
    if !jit_launches.is_empty() {
        let items_dev_ptr =
            refill_buffer(&mut poly.cached_jit_biv_items, &all_biv_items, backend).as_ptr();
        let launch_one = |i: usize, stream: *mut std::ffi::c_void| {
            let launch = &jit_launches[i];
            unsafe {
                crate::jit::launch_jit_biv_batch(
                    launch.func,
                    launch.total_tiles,
                    stream,
                    crate::jit::BivBatchLaunchArgs {
                        chip_layouts: chip_layouts_ptr,
                        trace_data: trace_ptr,
                        public_values: poly.public_values.as_ptr(),
                        powers_of_alpha: poly.powers_of_alpha.as_ptr(),
                        partial_lagrange: partial_lagrange.as_ptr(),
                        powers_of_lambda: poly.powers_of_lambda.as_ptr(),
                        items: items_dev_ptr.add(launch.items_offset),
                        n_items: launch.n_items,
                        rest_point_dim,
                        accum_u64: accum_u64_ptr,
                    },
                );
            }
        };
        if let Some(pool) = jit_pool_guard.as_ref() {
            unsafe {
                jit_n_aux = pool.fan_out_begin(raw_stream, jit_launches.len(), launch_one);
            }
        } else {
            for i in 0..jit_launches.len() {
                launch_one(i, raw_stream);
            }
        }
    }
    for t in 0..2 {
        if dispatch_tiers[t].is_empty() {
            continue;
        }
        let bs = block_size_for(t);
        let dispatch_ptr =
            refill_buffer(&mut poly.cached_seq_dispatch[t], &dispatch_tiers[t], backend).as_ptr();
        let static_ptr = poly.seq_tiers[t].static_buf.as_ref().unwrap().as_ptr();
        let max_reg = poly.seq_tiers[t].max_reg;
        let out_ptr = unsafe { node_partials_ptr.add(tier_slot[t]) };
        let shmem_bytes = (bs as usize / 32).max(1) * std::mem::size_of::<Ext>();
        unsafe {
            let args = args!(
                dispatch_ptr,
                static_ptr,
                chip_layouts_ptr,
                trace_ptr,
                poly.public_values.as_ptr(),
                poly.powers_of_alpha.as_ptr(),
                partial_lagrange.as_ptr(),
                poly.powers_of_lambda.as_ptr(),
                rest_point_dim,
                out_ptr
            );
            backend
                .launch_kernel(
                    bivariate_sequential_kernel_for(max_reg),
                    ((dispatch_tiers[t].len() * NUM_NODES) as u32, 1, 1),
                    (bs, 1, 1),
                    &args,
                    shmem_bytes,
                )
                .unwrap();
        }
    }

    // ---- Build 1D pre-collapsed GKR vector G_0 + fused 4-corner atomicAdd reduction ----
    let row_limit = 1u32 << poly.zeta.dimension();
    poly.gkr_vec = build_gkr_vec_round0(
        &poly.compiled,
        &poly.layout_tracker,
        GkrRound0Inputs {
            row_limit,
            chip_layouts_ptr,
            chip_gkr_info_ptr: poly.chip_gkr_info_dev.as_ptr(),
            trace_ptr,
            gkr_powers_ptr: poly.gkr_powers.as_ptr(),
            partial_lagrange_ptr: partial_lagrange.as_ptr(),
            powers_of_lambda_ptr: poly.powers_of_lambda.as_ptr(),
            corner_accum_u64_ptr,
        },
        backend,
    );

    // Compute exact O(log N) closed-form per-chip bivariate GEQ corrections on CPU while GPU runs.
    let mut node_totals = compute_geq_corrections_biv(
        &poly.geq_chip_indices_host,
        &poly.chip_geq_state_host,
        &poly.padded_row_adjustment_host,
        &poly.powers_of_lambda_host,
        |idx| poly.layout_tracker.chip_height_elements(idx),
        &rest,
    );

    // Join JIT worker streams before downloading the 16 KiB 32-bucket accumulators.
    if let Some(pool) = jit_pool_guard.as_ref() {
        unsafe {
            pool.fan_out_join(raw_stream, jit_n_aux);
        }
    }

    if fallback_node_slots > 0 {
        let mut fb_totals_buf: Tensor<Ext, TaskScope> =
            Tensor::with_sizes_in([NUM_NODES], backend.clone());
        unsafe {
            fb_totals_buf.assume_init();
        }
        const AGG_BLOCK_SIZE: u32 = 256;
        let shmem_bytes = (AGG_BLOCK_SIZE as usize / 32) * std::mem::size_of::<Ext>();
        unsafe {
            let args = args!(
                node_partials_ptr as *const Ext,
                (fallback_node_slots as u32),
                (NUM_NODES as u32),
                fb_totals_buf.as_mut_ptr()
            );
            backend
                .launch_kernel(
                    zerocheck_aggregate_partials_strided_kernel(),
                    (NUM_NODES as u32, 1, 1),
                    (AGG_BLOCK_SIZE, 1, 1),
                    &args,
                    shmem_bytes,
                )
                .unwrap();
        }
        let fb_totals: Vec<Ext> = unsafe { fb_totals_buf.into_buffer().copy_into_host_vec() };
        for e in 0..NUM_NODES {
            node_totals[e] += fb_totals[e];
        }
    }

    // ---- Single host sync + copy of 16 KiB 32-bucket accumulators ----
    let accum_host: Vec<u64> =
        unsafe { poly.cached_accum_u64.as_ref().unwrap().copy_into_host_vec() };
    drop(jit_pool_guard);
    drop(node_partials);

    let gpu_node_totals = reduce_accum_u64_to_ext::<NUM_NODES>(&accum_host[..BIV_NODE_U64_LEN]);
    for e in 0..NUM_NODES {
        node_totals[e] += gpu_node_totals[e];
    }
    let corner =
        reduce_accum_u64_to_ext::<NUM_CORNERS>(&accum_host[BIV_NODE_U64_LEN..BIV_TOTAL_U64_LEN]);

    // ---- Assemble the grid ----
    //
    // Corner order: `c = 2x + y`, matching both the corner-sweep kernel's
    // row offset within the quadruple and the CPU prover's corner sums.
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
        let x = zerocheck_node_field::<Ext>(ix);
        let y = zerocheck_node_field::<Ext>(iy);
        let gkr_eval = gkr_00 + gkr_x * x + gkr_y * y + gkr_xy * (x * y);
        grid[ix][iy] = node_totals[e] + gkr_eval;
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

    // Per-fold lengths derived from the structural host tracker — no GPU
    // sync. The tracker holds per-chip prep/main heights + the few padding
    // column heights; `total_length_pair()` is O(n_chips) and matches
    // `Σ column_heights` exactly given the per-chip uniformity invariant.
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

    // Linearly fold the 1D pre-collapsed GKR vector in lockstep (ping-pong scratch).
    let scope = new_data.dense().backend();
    let (new_gkr_vec, new_gkr_scratch) = match input.gkr_vec {
        Some((gkr_in, n_elems)) => {
            let n_out = n_elems.div_ceil(2);
            if n_out == 0 {
                (None, input.gkr_scratch)
            } else {
                let mut gkr_out = match input.gkr_scratch {
                    Some(b) if b.capacity() >= n_out as usize => b,
                    _ => Buffer::<Ext, _>::with_capacity_in(n_out as usize, scope.clone()),
                };
                // SAFETY: `zerocheck_gkr_1d_fold_one` writes all `n_out` entries.
                unsafe {
                    gkr_out.set_len(n_out as usize);
                    const BS: u32 = 256;
                    let n_blocks = n_out.div_ceil(BS).min(1024).max(1);
                    let args = args!(gkr_in.as_ptr(), gkr_out.as_mut_ptr(), n_elems, point);
                    scope
                        .launch_kernel(
                            zerocheck_gkr_1d_fold_one_kernel(),
                            (n_blocks, 1, 1),
                            (BS, 1, 1),
                            &args,
                            0,
                        )
                        .unwrap();
                }
                (Some((gkr_out, n_out)), Some(gkr_in))
            }
        }
        None => (None, input.gkr_scratch),
    };

    // Mutate per-chip geq state in place on host (~100 ns, zero GPU launch).
    let mut chip_geq_state_host = input.chip_geq_state_host;
    fix_geq_state_host(&mut chip_geq_state_host, point);

    // Re-derive `chip_layouts_dev` on the device from the post-fold
    // `start_indices` + `column_heights`. The fold-metadata kernel above
    // has already updated those; this one-launch step writes
    // `chip_layouts_dev[chip_idx]` for every per-chip kernel to consume —
    // no host involvement after the metadata launches.
    let mut chip_layouts_dev = input.chip_layouts_dev;
    launch_chip_layouts_kernel(&new_data, &input.chip_column_layouts_dev, &mut chip_layouts_dev);

    ZeroCheckJaggedPoly {
        data: Cow::Owned(new_data),
        compiled: input.compiled,
        machine_bytecode: input.machine_bytecode,
        eq_adjustment,
        zeta: rest,
        claim,
        padded_row_adjustment_host: input.padded_row_adjustment_host,
        public_values: input.public_values,
        powers_of_alpha: input.powers_of_alpha,
        gkr_powers: input.gkr_powers,
        powers_of_lambda: input.powers_of_lambda,
        layout_tracker,
        chip_column_layouts_dev: input.chip_column_layouts_dev,
        chip_column_layouts_host: input.chip_column_layouts_host,
        chip_layouts_dev,
        chip_alpha_offset: input.chip_alpha_offset,
        seq_tiers: input.seq_tiers,
        chip_geq_state_host,
        powers_of_lambda_host: input.powers_of_lambda_host,
        geq_chip_indices_host: input.geq_chip_indices_host,
        chip_gkr_info_dev: input.chip_gkr_info_dev,
        gkr_vec: new_gkr_vec,
        gkr_scratch: new_gkr_scratch,
        cached_seq_dispatch: input.cached_seq_dispatch,
        cached_jit_uni_items: input.cached_jit_uni_items,
        cached_jit_biv_items: input.cached_jit_biv_items,
        cached_accum_u64: input.cached_accum_u64,
        cached_shared_output: input.cached_shared_output,
        cached_totals_buf: input.cached_totals_buf,
        scan_block_counter,
        scan_flags,
        scan_values,
    }
}

/// Fixes the last TWO variables in a single pass over the base-field trace —
/// used by the fused first-two-rounds driver, which holds both challenges
/// before any fold happens. Equivalent to two chained
/// [`zerocheck_fix_last_variable`] calls without materializing the
/// intermediate half-size extension trace.
///
/// `alpha_1` folds the last variable, `alpha_2` the second-to-last; `claim`
/// is the round-2 claim (the second round message evaluated at `alpha_2`).
pub(crate) fn zerocheck_fix_last_two_variables<'b>(
    input: ZeroCheckJaggedPoly<'b, Felt>,
    alpha_1: Ext,
    alpha_2: Ext,
    claim: Ext,
) -> ZeroCheckJaggedPoly<'b, Ext> {
    let (rest, last_two) = input.zeta.split_at(input.zeta.dimension() - 2);
    let z_a = *last_two[0];
    let z_b = *last_two[1];

    // Fold G_0 (4 * n_quads) -> G_2 (n_quads) and immediately free G_0 BEFORE allocating
    // the folded extension trace so peak VRAM never holds both G_0 and `new_data`.
    let scope_in = input.data.dense().backend();
    let new_gkr_vec = match input.gkr_vec {
        Some((gkr_in, n_elems)) => {
            let n_quads = n_elems / 4;
            if n_quads == 0 {
                drop(gkr_in);
                None
            } else {
                let mut gkr_out =
                    Buffer::<Ext, _>::with_capacity_in(n_quads as usize, scope_in.clone());
                // SAFETY: `zerocheck_gkr_1d_fold_two` writes all `n_quads` entries.
                unsafe {
                    gkr_out.assume_init();
                    const BS: u32 = 256;
                    let n_blocks = n_quads.div_ceil(BS).min(1024).max(1);
                    let args =
                        args!(gkr_in.as_ptr(), gkr_out.as_mut_ptr(), n_quads, alpha_1, alpha_2);
                    scope_in
                        .launch_kernel(
                            zerocheck_gkr_1d_fold_two_kernel(),
                            (n_blocks, 1, 1),
                            (BS, 1, 1),
                            &args,
                            0,
                        )
                        .unwrap();
                }
                drop(gkr_in);
                Some((gkr_out, n_quads))
            }
        }
        None => None,
    };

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
    // Both fixed eq factors, in fold order: the last coordinate against
    // `alpha_1`, then the second-to-last against `alpha_2`.
    let eq_1 = (Ext::one() - z_b) * (Ext::one() - alpha_1) + z_b * alpha_1;
    let eq_2 = (Ext::one() - z_a) * (Ext::one() - alpha_2) + z_a * alpha_2;
    let eq_adjustment = input.eq_adjustment * eq_1 * eq_2;

    // Mutate per-chip geq state in place on host, once per fixed variable.
    let mut chip_geq_state_host = input.chip_geq_state_host;
    fix_geq_state_host(&mut chip_geq_state_host, alpha_1);
    fix_geq_state_host(&mut chip_geq_state_host, alpha_2);

    let mut chip_layouts_dev = input.chip_layouts_dev;
    launch_chip_layouts_kernel(&new_data, &input.chip_column_layouts_dev, &mut chip_layouts_dev);

    ZeroCheckJaggedPoly {
        data: Cow::Owned(new_data),
        compiled: input.compiled,
        machine_bytecode: input.machine_bytecode,
        eq_adjustment,
        zeta: rest,
        claim,
        padded_row_adjustment_host: input.padded_row_adjustment_host,
        public_values: input.public_values,
        powers_of_alpha: input.powers_of_alpha,
        gkr_powers: input.gkr_powers,
        powers_of_lambda: input.powers_of_lambda,
        layout_tracker,
        chip_column_layouts_dev: input.chip_column_layouts_dev,
        chip_column_layouts_host: input.chip_column_layouts_host,
        chip_layouts_dev,
        chip_alpha_offset: input.chip_alpha_offset,
        seq_tiers: input.seq_tiers,
        chip_geq_state_host,
        powers_of_lambda_host: input.powers_of_lambda_host,
        geq_chip_indices_host: input.geq_chip_indices_host,
        chip_gkr_info_dev: input.chip_gkr_info_dev,
        gkr_vec: new_gkr_vec,
        gkr_scratch: None,
        cached_seq_dispatch: input.cached_seq_dispatch,
        cached_jit_uni_items: input.cached_jit_uni_items,
        cached_jit_biv_items: input.cached_jit_biv_items,
        cached_accum_u64: input.cached_accum_u64,
        cached_shared_output: input.cached_shared_output,
        cached_totals_buf: input.cached_totals_buf,
        scan_block_counter,
        scan_flags,
        scan_values,
    }
}

/// Host-side `partial_lagrange` matching `partial_lagrange_fast` in `mle.cu` bit-for-bit
/// (`point[0]` = MSB, `point[n - 1]` = LSB).
fn host_partial_lagrange(point: &Point<Ext>) -> Vec<Ext> {
    let n = point.dimension();
    let mut out = vec![Ext::zero(); 1usize << n];
    out[0] = Ext::one();
    for step in 0..n {
        let stride = 1usize << step;
        let z = *point[n - 1 - step];
        for t in 0..stride {
            let v = out[t];
            let vz = v * z;
            out[t] = v - vz;
            out[t + stride] = vz;
        }
    }
    out
}

struct CpuTailEvalInputs<'a> {
    public_values: &'a [Felt],
    powers_of_alpha: &'a [Ext],
    powers_of_lambda: &'a [Ext],
}

/// Finish the small-height tail rounds (`rounds_left <= cpu_tail_rounds`) of zerocheck
/// entirely on the host CPU after a single D2H copy, eliminating thousands of tiny-grid
/// per-chip GPU launches and per-round synchronous GPU round-trips.
fn run_zerocheck_cpu_tail<C: FieldChallenger<Felt>>(
    poly: ZeroCheckJaggedPoly<'_, Ext>,
    rounds_left: u32,
    inputs: CpuTailEvalInputs<'_>,
    challenger: &mut C,
    univariate_polys: &mut Vec<UnivariatePolynomial<Ext>>,
    jagged_point: &mut Point<Ext>,
) -> (Vec<Ext>, Ext) {
    let CpuTailEvalInputs { public_values, powers_of_alpha, powers_of_lambda } = inputs;
    use sp1_gpu_air::ir::bytecode::{LEAF_SOURCE_MAIN_LOCAL, LEAF_SOURCE_PREPROCESSED_LOCAL};
    use sp1_gpu_air::ir::BcOp;

    // Single D2H transfer of the small remaining trace + metadata on the shard's stream.
    let mut dense: Vec<Ext> = unsafe { poly.data.as_ref().dense_data.dense.copy_into_host_vec() };
    let mut col_starts: Vec<u32> = unsafe { poly.data.as_ref().start_indices.copy_into_host_vec() };
    let mut col_heights: Vec<u32> =
        unsafe { poly.data.as_ref().column_heights.copy_into_host_vec() };
    let mut chip_layouts: Vec<ChipLayoutC> = unsafe { poly.chip_layouts_dev.copy_into_host_vec() };
    let mut geq_states: Vec<VirtualGeqStateC> = poly.chip_geq_state_host;
    let mut gkr_vec: Option<Vec<Ext>> = poly.gkr_vec.as_ref().map(|(buf, n_elems)| {
        let mut v = unsafe { buf.copy_into_host_vec() };
        v.truncate(*n_elems as usize);
        v
    });

    let compiled = poly.compiled;
    let machine_bytecode = poly.machine_bytecode;
    let mut eq_adjustment = poly.eq_adjustment;
    let mut zeta = poly.zeta;
    let mut claim = poly.claim;
    let padded_row_adjustment = poly.padded_row_adjustment_host;
    let chip_column_layouts = poly.chip_column_layouts_host;
    let chip_alpha_offset = poly.chip_alpha_offset;
    let geq_chip_indices = poly.geq_chip_indices_host;

    // Drop all GPU buffers immediately so other shards can reuse VRAM while we run the CPU tail.
    drop(poly.data);
    drop(poly.public_values);
    drop(poly.powers_of_alpha);
    drop(poly.gkr_powers);
    drop(poly.powers_of_lambda);
    drop(poly.chip_column_layouts_dev);
    drop(poly.chip_layouts_dev);
    drop(poly.seq_tiers);
    drop(poly.chip_gkr_info_dev);
    drop(poly.gkr_vec);
    drop(poly.gkr_scratch);
    drop(poly.cached_seq_dispatch);
    drop(poly.cached_jit_uni_items);
    drop(poly.cached_jit_biv_items);
    drop(poly.cached_accum_u64);
    drop(poly.cached_shared_output);
    drop(poly.cached_totals_buf);
    drop(poly.scan_block_counter);
    drop(poly.scan_flags);
    drop(poly.scan_values);

    let flat_instrs = &machine_bytecode.host_flat_instrs;
    let flat_leaves = &machine_bytecode.host_flat_leaves;
    let flat_consts = &machine_bytecode.host_flat_consts;
    let flat_publics = &machine_bytecode.host_flat_publics;
    let flat_assert_regs = &machine_bytecode.host_flat_assert_regs;
    let flat_assert_alphas = &machine_bytecode.host_flat_assert_alphas;

    let max_reg = compiled
        .iter()
        .flat_map(|c| c.chunks.iter())
        .map(|ch| ch.max_reg as usize)
        .max()
        .unwrap_or(1)
        .max(1);
    let mut regs: Vec<[Ext; 3]> = vec![[Ext::zero(); 3]; max_reg];
    let mut next_dense: Vec<Ext> = Vec::with_capacity(dense.len());
    let mut next_col_heights: Vec<u32> = vec![0u32; col_heights.len()];
    let mut next_col_starts: Vec<u32> = vec![0u32; col_starts.len()];

    let op_load_leaf = BcOp::LoadLeaf as u8;
    let op_load_const = BcOp::LoadConst as u8;
    let op_load_public = BcOp::LoadPublic as u8;
    let op_add = BcOp::AddF as u8;
    let op_sub = BcOp::SubF as u8;
    let op_mul = BcOp::MulF as u8;
    let op_neg = BcOp::NegF as u8;
    let op_mul_const = BcOp::MulConst as u8;

    let eval_xs = [Ext::from_canonical_u32(0), Ext::from_canonical_u32(2), -Ext::one()];

    for _ in 0..rounds_left {
        let (rest, last) = zeta.split_at(zeta.dimension() - 1);
        let last = *last[0];
        let rest_point_dim = rest.dimension() as u32;
        let row_limit = 1u32 << rest_point_dim;
        let pl = host_partial_lagrange(&rest);

        let mut totals = [Ext::zero(); 3];

        // 1. Evaluate all chips' Sequential chunks across rows for e ∈ {0, 2, -1} in one pass.
        // Parallelize across `(chip, chunk, row_tile)` with rayon when there is enough work
        // (early tail rounds with `row_count >= 64`) so CPU tail finishes in <1ms overlapped
        // with other shards on GPU while keeping tiny rounds overhead-free on the current thread.
        const PAR_ROW_TILE: usize = 32;
        let total_instr_work: usize = compiled
            .iter()
            .map(|chip| {
                let lay = chip_layouts[chip.chip_idx as usize];
                let row_count = (lay.height / 2).min(row_limit) as usize;
                if row_count == 0 {
                    0
                } else {
                    chip.chunks
                        .iter()
                        .filter(|ch| matches!(ch.kind, ChunkKind::Sequential))
                        .map(|ch| ch.n_instrs as usize * row_count)
                        .sum::<usize>()
                }
            })
            .sum();

        #[derive(Clone, Copy)]
        struct CpuTailChunkSpec {
            chip_idx: usize,
            instrs_off: u32,
            n_instrs: u32,
            leaves_off: u32,
            consts_off: u32,
            publics_off: u32,
            asserts_off: u32,
            n_asserts: u32,
        }

        let eval_chunk_rows = |spec: CpuTailChunkSpec,
                               row_start: usize,
                               row_end: usize,
                               local_regs: &mut [[Ext; 3]]|
         -> [Ext; 3] {
            let lay = chip_layouts[spec.chip_idx];
            let h = lay.height as usize;
            let main_ptr = lay.main_ptr as usize;
            let prep_ptr = lay.preprocessed_ptr as usize;
            let alpha_off = chip_alpha_offset[spec.chip_idx] as usize;
            let instrs = &flat_instrs
                [spec.instrs_off as usize..spec.instrs_off as usize + spec.n_instrs as usize];
            let leaves = &flat_leaves[spec.leaves_off as usize..];
            let consts = &flat_consts[spec.consts_off as usize..];
            let publics = &flat_publics[spec.publics_off as usize..];
            let assert_regs = &flat_assert_regs
                [spec.asserts_off as usize..spec.asserts_off as usize + spec.n_asserts as usize];
            let assert_alphas = &flat_assert_alphas
                [spec.asserts_off as usize..spec.asserts_off as usize + spec.n_asserts as usize];
            let mut sum = [Ext::zero(); 3];

            for row_idx in row_start..row_end {
                let row2 = row_idx << 1;
                for instr in instrs {
                    let op = instr.opcode;
                    let out = instr.out as usize;
                    if op == op_load_leaf {
                        let leaf = leaves[instr.a as usize];
                        let base = if leaf.source == LEAF_SOURCE_MAIN_LOCAL {
                            main_ptr
                        } else {
                            debug_assert_eq!(leaf.source, LEAF_SOURCE_PREPROCESSED_LOCAL);
                            prep_ptr
                        };
                        let idx = base + (leaf.col as usize) * h + row2;
                        let z = dense[idx];
                        let o = dense[idx + 1];
                        let e2 = (o + o) - z;
                        let em1 = (z + z) - o;
                        local_regs[out] = [z, e2, em1];
                    } else if op == op_add {
                        let a = local_regs[instr.a as usize];
                        let b = local_regs[instr.b as usize];
                        local_regs[out] = [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
                    } else if op == op_sub {
                        let a = local_regs[instr.a as usize];
                        let b = local_regs[instr.b as usize];
                        local_regs[out] = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
                    } else if op == op_mul {
                        let a = local_regs[instr.a as usize];
                        let b = local_regs[instr.b as usize];
                        local_regs[out] = [a[0] * b[0], a[1] * b[1], a[2] * b[2]];
                    } else if op == op_mul_const {
                        let a = local_regs[instr.a as usize];
                        let c = consts[instr.b as usize];
                        local_regs[out] = [a[0] * c, a[1] * c, a[2] * c];
                    } else if op == op_load_const {
                        let c = Ext::from_base(consts[instr.a as usize]);
                        local_regs[out] = [c, c, c];
                    } else if op == op_neg {
                        let a = local_regs[instr.a as usize];
                        local_regs[out] = [-a[0], -a[1], -a[2]];
                    } else if op == op_load_public {
                        let p = Ext::from_base(public_values[publics[instr.a as usize] as usize]);
                        local_regs[out] = [p, p, p];
                    } else {
                        unreachable!("unsupported BcOp {op}");
                    }
                }

                let mut acc0 = Ext::zero();
                let mut acc1 = Ext::zero();
                let mut acc2 = Ext::zero();
                for k in 0..assert_regs.len() {
                    let alpha = powers_of_alpha[alpha_off + assert_alphas[k] as usize];
                    let r = local_regs[assert_regs[k] as usize];
                    acc0 += alpha * r[0];
                    acc1 += alpha * r[1];
                    acc2 += alpha * r[2];
                }
                let eq = pl[row_idx];
                sum[0] += acc0 * eq;
                sum[1] += acc1 * eq;
                sum[2] += acc2 * eq;
            }
            sum
        };

        if total_instr_work >= 16_384 {
            use rayon::prelude::*;
            let mut tasks: Vec<(CpuTailChunkSpec, usize, usize)> = Vec::new();
            for chip in &compiled {
                let chip_idx = chip.chip_idx as usize;
                let row_count = (chip_layouts[chip_idx].height / 2).min(row_limit) as usize;
                if row_count == 0 {
                    continue;
                }
                for chunk in &chip.chunks {
                    if !matches!(chunk.kind, ChunkKind::Sequential) {
                        continue;
                    }
                    let spec = CpuTailChunkSpec {
                        chip_idx,
                        instrs_off: chunk.instrs_off,
                        n_instrs: chunk.n_instrs,
                        leaves_off: chunk.leaves_off,
                        consts_off: chunk.consts_off,
                        publics_off: chunk.publics_off,
                        asserts_off: chunk.asserts_off,
                        n_asserts: chunk.n_asserts,
                    };
                    let mut r0 = 0usize;
                    while r0 < row_count {
                        let r1 = (r0 + PAR_ROW_TILE).min(row_count);
                        tasks.push((spec, r0, r1));
                        r0 = r1;
                    }
                }
            }
            let par_totals = tasks
                .into_par_iter()
                .fold(
                    || (vec![[Ext::zero(); 3]; max_reg], [Ext::zero(); 3]),
                    |(mut local_regs, mut acc), (spec, r0, r1)| {
                        let s = eval_chunk_rows(spec, r0, r1, &mut local_regs);
                        let lambda = powers_of_lambda[spec.chip_idx];
                        acc[0] += s[0] * lambda;
                        acc[1] += s[1] * lambda;
                        acc[2] += s[2] * lambda;
                        (local_regs, acc)
                    },
                )
                .map(|(_, acc)| acc)
                .reduce(|| [Ext::zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
            totals[0] += par_totals[0];
            totals[1] += par_totals[1];
            totals[2] += par_totals[2];
        } else {
            for chip in &compiled {
                let chip_idx = chip.chip_idx as usize;
                let row_count = (chip_layouts[chip_idx].height / 2).min(row_limit) as usize;
                if row_count == 0 {
                    continue;
                }
                let mut chip_sum = [Ext::zero(); 3];
                for chunk in &chip.chunks {
                    if !matches!(chunk.kind, ChunkKind::Sequential) {
                        continue;
                    }
                    let spec = CpuTailChunkSpec {
                        chip_idx,
                        instrs_off: chunk.instrs_off,
                        n_instrs: chunk.n_instrs,
                        leaves_off: chunk.leaves_off,
                        consts_off: chunk.consts_off,
                        publics_off: chunk.publics_off,
                        asserts_off: chunk.asserts_off,
                        n_asserts: chunk.n_asserts,
                    };
                    let s = eval_chunk_rows(spec, 0, row_count, &mut regs);
                    chip_sum[0] += s[0];
                    chip_sum[1] += s[1];
                    chip_sum[2] += s[2];
                }
                let lambda = powers_of_lambda[chip_idx];
                totals[0] += chip_sum[0] * lambda;
                totals[1] += chip_sum[1] * lambda;
                totals[2] += chip_sum[2] * lambda;
            }
        }

        // 2. Per-chip geq corrections in O(n_geq_chips * log N).
        let geq_totals = compute_geq_corrections_uni(
            &geq_chip_indices,
            &geq_states,
            &padded_row_adjustment,
            powers_of_lambda,
            |ci| chip_layouts[ci].height,
            &rest,
        );
        totals[0] += geq_totals[0];
        totals[1] += geq_totals[1];
        totals[2] += geq_totals[2];

        // 3. 1D GKR evaluation (mirrors `zerocheck_gkr_1d_eval`).
        if let Some(ref gkr) = gkr_vec {
            let n_elems = gkr.len();
            let n_pairs = n_elems.div_ceil(2).min(row_limit as usize);
            let mut sum0 = Ext::zero();
            let mut sum1 = Ext::zero();
            for i in 0..n_pairs {
                let eq = pl[i];
                let v0 = gkr[i << 1];
                let v1 = if (i << 1) + 1 < n_elems { gkr[(i << 1) + 1] } else { Ext::zero() };
                sum0 += v0 * eq;
                sum1 += v1 * eq;
            }
            totals[0] += sum0;
            totals[1] += (sum1 + sum1) - sum0;
            totals[2] += (sum0 + sum0) - sum1;
        }

        // 4. Interpolate round univariate polynomial and update challenger.
        let mut xs = Vec::with_capacity(5);
        xs.extend_from_slice(&eval_xs);
        let mut ys = Vec::with_capacity(5);
        for (&x, &t) in eval_xs.iter().zip(totals.iter()) {
            let last_var_eq = (Ext::one() - x) * (Ext::one() - last) + x * last;
            ys.push(t * last_var_eq * eq_adjustment);
        }
        xs.push(Ext::from_canonical_u32(1));
        ys.push(claim - ys[0]);
        xs.push((last - Ext::one()) / (last + last - Ext::one()));
        ys.push(Ext::zero());

        let result = interpolate_univariate_polynomial(&xs, &ys);
        let (point, next_claim) = challenger_update(&result, challenger);
        claim = next_claim;
        univariate_polys.push(result);
        jagged_point.add_dimension(point);

        // 5. Fold dense jagged trace, metadata, chip_layouts, gkr_vec, geq_states, eq_adjustment.
        let n_cols = col_heights.len();
        let mut acc_pair = 0u32;
        for c in 0..n_cols {
            next_col_starts[c] = acc_pair;
            let nh = col_heights[c].div_ceil(4) * 2;
            next_col_heights[c] = nh;
            acc_pair += nh;
        }
        next_col_starts[n_cols] = acc_pair;

        let new_dense_len = (acc_pair as usize) * 2;
        next_dense.clear();
        next_dense.resize(new_dense_len, Ext::zero());
        for c in 0..n_cols {
            let h_pair = col_heights[c] as usize;
            if h_pair == 0 {
                continue;
            }
            let in_base = (col_starts[c] as usize) * 2;
            let out_base = (next_col_starts[c] as usize) * 2;
            for r in 0..h_pair {
                let v0 = dense[in_base + (r << 1)];
                let v1 = dense[in_base + (r << 1) + 1];
                next_dense[out_base + r] = point * (v1 - v0) + v0;
            }
        }
        std::mem::swap(&mut dense, &mut next_dense);
        std::mem::swap(&mut col_heights, &mut next_col_heights);
        std::mem::swap(&mut col_starts, &mut next_col_starts);

        for (chip_idx, e) in chip_column_layouts.iter().enumerate() {
            let prep_ptr =
                if e.prep_width > 0 { (col_starts[e.prep_col_idx as usize] as u64) * 2 } else { 0 };
            let main_ptr =
                if e.main_width > 0 { (col_starts[e.main_col_idx as usize] as u64) * 2 } else { 0 };
            let height_pair = if e.main_width > 0 {
                col_heights[e.main_col_idx as usize]
            } else if e.prep_width > 0 {
                col_heights[e.prep_col_idx as usize]
            } else {
                0
            };
            chip_layouts[chip_idx] = ChipLayoutC {
                main_ptr,
                preprocessed_ptr: prep_ptr,
                height: height_pair * 2,
                _pad: 0,
            };
        }

        if let Some(ref mut gkr) = gkr_vec {
            let n_out = gkr.len().div_ceil(2);
            if n_out == 0 {
                gkr_vec = None;
            } else {
                for i in 0..n_out {
                    let v0 = gkr[i << 1];
                    let v1 = if (i << 1) + 1 < gkr.len() { gkr[(i << 1) + 1] } else { Ext::zero() };
                    gkr[i] = point * (v1 - v0) + v0;
                }
                gkr.truncate(n_out);
            }
        }

        fix_geq_state_host(&mut geq_states, point);

        let eq = (Ext::one() - last) * (Ext::one() - point) + last * point;
        eq_adjustment *= eq;
        zeta = rest;
    }

    (dense, claim)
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
    // Reconstruct `trace_mle.column_heights` on host for the per-column demux at
    // the bottom of this function — avoids a synchronous GPU stall at zerocheck entry.
    let data_input_heights: Vec<u32> = {
        let dense = &trace_mle.dense_data;
        let n_prep_pad = dense.prep_padding_col_count;
        let n_main_pad = dense.main_padding_col_count;
        let total_prep_w: usize = chips.iter().map(|c| c.preprocessed_width()).sum();
        let total_main_w: usize = chips.iter().map(|c| c.width()).sum();
        let expected_len = total_prep_w + n_prep_pad + total_main_w + n_main_pad;
        if dense.prep_padding_heights.len() == n_prep_pad
            && dense.main_padding_heights.len() == n_main_pad
            && expected_len == trace_mle.column_heights.len()
        {
            let mut heights = Vec::with_capacity(expected_len);
            for chip in chips.iter() {
                let w = chip.preprocessed_width();
                if w > 0 {
                    let h = (dense.preprocessed_table_index.get(chip.name()).unwrap().poly_size
                        as u32)
                        / 2;
                    heights.resize(heights.len() + w, h);
                }
            }
            heights.extend_from_slice(&dense.prep_padding_heights);
            for chip in chips.iter() {
                let w = chip.width();
                if w > 0 {
                    let h = (dense.main_table_index.get(chip.name()).unwrap().poly_size as u32) / 2;
                    heights.resize(heights.len() + w, h);
                }
            }
            heights.extend_from_slice(&dense.main_padding_heights);
            heights
        } else {
            unsafe { trace_mle.column_heights.copy_into_host_vec() }
        }
    };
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
    let compiled_dev: Vec<CompiledChipDevice> = chips
        .iter()
        .enumerate()
        .map(|(shard_idx, chip)| {
            let m = *machine_bytecode
                .chip_index
                .get(chip.name())
                .expect("shard chip not present in machine bytecode");
            let mut view = machine_bytecode.chips[m].clone();
            // Re-stamp to the shard-relative index used by the per-shard
            // arrays (`chip_heights`, `chip_alpha_offset`, …).
            view.chip_idx = shard_idx as u32;
            view
        })
        .collect();
    let t_select = t_select.elapsed();
    if debug_timing {
        tracing::info!(
            "zerocheck setup: num_chips={} pra+claim={:?} select={:?}",
            num_chips,
            t_pra_and_claim,
            t_select,
        );
    }

    let mut main_poly = initialize_zerocheck_poly(
        trace_mle,
        chips,
        compiled_dev,
        machine_bytecode.clone(),
        initial_heights.clone(),
        &public_values,
        &powers_of_challenge,
        gkr_powers,
        &powers_of_lambda,
        gkr_point.clone(),
        claim,
    );

    // Whether the fused first-two-rounds path applies: it needs at least two
    // variables and only Sequential chunks (ColumnTile has no bivariate
    // kernel — shards containing one fall back to the round-by-round path).
    // `SP1_GPU_ZEROCHECK_LEGACY_FIRST_ROUNDS` forces the round-by-round path
    // for A/B comparison.
    let has_column_tile = main_poly
        .compiled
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

    let round_timing = std::env::var("SP1_GPU_ZEROCHECK_ROUND_TIMING").is_ok();
    let mut univariate_polys = vec![];
    let mut jagged_point: Point<Ext> = Point::from(vec![]);
    let t_eval_total = std::time::Instant::now();
    let mut total_fold = std::time::Duration::ZERO;
    let mut total_eval = std::time::Duration::ZERO;
    let mut total_chal = std::time::Duration::ZERO;

    let (next_poly, mut next_claim, remaining_rounds) = if use_fused_first_rounds {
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

    let cpu_tail_rounds: u32 = {
        static CPU_TAIL_ROUNDS: OnceLock<u32> = OnceLock::new();
        *CPU_TAIL_ROUNDS.get_or_init(|| {
            std::env::var("SP1_GPU_ZC_CPU_TAIL_ROUNDS")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(6)
        })
    };

    let mut next_poly_opt = Some(next_poly);
    let mut final_jagged_data_opt: Option<Vec<Ext>> = None;

    for round in 0..remaining_rounds {
        let rounds_left = remaining_rounds - round;
        if !has_column_tile && cpu_tail_rounds > 0 && rounds_left <= cpu_tail_rounds {
            let t = std::time::Instant::now();
            let poly = next_poly_opt.take().unwrap();
            let (dense_host, tail_claim) = run_zerocheck_cpu_tail(
                poly,
                rounds_left,
                CpuTailEvalInputs {
                    public_values: &public_values,
                    powers_of_alpha: &powers_of_challenge,
                    powers_of_lambda: &powers_of_lambda,
                },
                challenger,
                &mut univariate_polys,
                &mut jagged_point,
            );
            next_claim = tail_claim;
            final_jagged_data_opt = Some(dense_host);
            if debug_timing {
                total_eval += t.elapsed();
            }
            if round_timing {
                tracing::info!(
                    "zerocheck cpu tail ({} rounds from round {}): {:?}",
                    rounds_left,
                    max_log_row_count - remaining_rounds + round,
                    t.elapsed()
                );
            }
            break;
        }
        let mut poly = next_poly_opt.take().unwrap();
        let t = std::time::Instant::now();
        let result = evaluate_zerocheck(&mut poly);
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
        let folded = zerocheck_fix_last_variable(poly, point, next_claim);
        if debug_timing {
            total_fold += t.elapsed();
        }
        if round_timing {
            folded.data.backend().synchronize_blocking().unwrap();
            tracing::info!(
                "zerocheck fold {}: drain={:?}",
                max_log_row_count - remaining_rounds + round,
                t.elapsed()
            );
        }
        next_poly_opt = Some(folded);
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
    let final_jagged_data = match final_jagged_data_opt {
        Some(v) => v,
        None => {
            let poly = next_poly_opt.take().unwrap();
            unsafe { poly.data.as_ref().dense_data.dense.copy_into_host_vec() }
        }
    };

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

#[cfg(test)]
mod host_geq_and_accum_tests {
    use super::{
        biv_lin_interp, compute_geq_corrections_biv, compute_geq_corrections_uni,
        fix_geq_state_host, host_partial_lagrange, prefix_and_eq, reduce_accum_u64_to_ext,
        VirtualGeqStateC, ACCUM_BUCKETS, KB_MOD_U128,
    };
    use slop_algebra::{AbstractExtensionField, AbstractField, PrimeField32};
    use slop_multilinear::Point;
    use sp1_gpu_utils::{Ext, Felt};

    fn make_ext(a: u32, b: u32, c: u32, d: u32) -> Ext {
        Ext::from_base_slice(&[
            Felt::from_canonical_u32(a),
            Felt::from_canonical_u32(b),
            Felt::from_canonical_u32(c),
            Felt::from_canonical_u32(d),
        ])
    }

    #[test]
    fn reduce_accum_u64_recovers_montgomery_sums() {
        const N: usize = 3;
        const R_MOD_P: u128 = 0x01ff_fffe;
        let mut accum = vec![0u64; ACCUM_BUCKETS * N * 4];
        let mut expected = [Ext::zero(); N];
        for b in 0..ACCUM_BUCKETS {
            for e in 0..N {
                let mut limbs = [Felt::zero(); 4];
                for k in 0..4 {
                    // Exercise multiple additions per bucket with values near P-1.
                    let mut bucket_sum: u64 = 0;
                    for rep in 0..5u64 {
                        let x = (((b as u64) * 1_000_003
                            + (e as u64) * 97_003
                            + (k as u64) * 31_337
                            + rep * 400_000_007)
                            % (KB_MOD_U128 as u64)) as u32;
                        let f = Felt::from_canonical_u32(x);
                        limbs[k] += f;
                        let raw_mont =
                            ((f.as_canonical_u32() as u128 * R_MOD_P) % KB_MOD_U128) as u64;
                        bucket_sum += raw_mont;
                    }
                    accum[b * (N * 4) + e * 4 + k] = bucket_sum;
                }
                expected[e] += Ext::from_base_slice(&limbs);
            }
        }
        assert_eq!(reduce_accum_u64_to_ext::<N>(&accum), expected);
    }

    #[test]
    fn prefix_and_eq_matches_host_partial_lagrange() {
        let rest = Point::from(vec![
            make_ext(11, 22, 33, 44),
            make_ext(55, 66, 77, 88),
            make_ext(99, 101, 102, 103),
            make_ext(7, 13, 19, 23),
            make_ext(501, 602, 703, 804),
        ]);
        let pl = host_partial_lagrange(&rest);
        let mut running = Ext::zero();
        for k in 0..=pl.len() {
            let (pref, eq) = prefix_and_eq(&rest, k as u32);
            assert_eq!(pref, running, "prefix mismatch at k={k}");
            let expected_eq = if k < pl.len() { pl[k] } else { Ext::zero() };
            assert_eq!(eq, expected_eq, "eq mismatch at k={k}");
            if k < pl.len() {
                running += pl[k];
            }
        }
        // Also test k > 2^n.
        assert_eq!(prefix_and_eq(&rest, (pl.len() + 7) as u32), (Ext::one(), Ext::zero()));
    }

    #[test]
    fn compute_geq_uni_and_biv_match_bruteforce() {
        let rest = Point::from(vec![
            make_ext(3, 5, 7, 11),
            make_ext(13, 17, 19, 23),
            make_ext(29, 31, 37, 41),
            make_ext(43, 47, 53, 59),
        ]);
        let pl = host_partial_lagrange(&rest);
        let row_limit = 1u32 << rest.dimension();

        // Cover even/odd thresholds, t == 0, t >= in_limit, height < 2*row_limit, non-multiple-of-4 height.
        let mut states = vec![
            VirtualGeqStateC {
                threshold: 0,
                num_vars: 6,
                geq_coefficient: Ext::one(),
                eq_coefficient: make_ext(2, 3, 4, 5),
            },
            VirtualGeqStateC {
                threshold: 1,
                num_vars: 6,
                geq_coefficient: make_ext(7, 0, 1, 2),
                eq_coefficient: make_ext(5, 6, 7, 8),
            },
            VirtualGeqStateC {
                threshold: 9,
                num_vars: 6,
                geq_coefficient: Ext::one(),
                eq_coefficient: make_ext(9, 1, 2, 3),
            },
            VirtualGeqStateC {
                threshold: 10,
                num_vars: 6,
                geq_coefficient: Ext::one(),
                eq_coefficient: make_ext(4, 5, 6, 7),
            },
            VirtualGeqStateC {
                threshold: 11,
                num_vars: 6,
                geq_coefficient: Ext::one(),
                eq_coefficient: make_ext(8, 9, 10, 11),
            },
            VirtualGeqStateC {
                threshold: 40,
                num_vars: 6,
                geq_coefficient: Ext::one(),
                eq_coefficient: Ext::zero(),
            },
        ];
        let heights = [20u32, 18, 22, 32, 14, 16];
        let pad_adj: Vec<Ext> =
            (0..states.len()).map(|i| make_ext(10 + i as u32, 20, 30, 40)).collect();
        let lambdas: Vec<Ext> =
            (0..states.len()).map(|i| make_ext(100 + i as u32, 200, 300, 400)).collect();
        let indices: Vec<u32> = (0..states.len() as u32).collect();

        // Check bivariate before any fold.
        let fast_biv = compute_geq_corrections_biv(
            &indices,
            &states,
            &pad_adj,
            &lambdas,
            |ci| heights[ci],
            &rest,
        );
        const NODES: [(u8, u8); 12] = [
            (0, 2),
            (0, 3),
            (1, 2),
            (1, 3),
            (2, 0),
            (2, 1),
            (2, 2),
            (2, 3),
            (3, 0),
            (3, 1),
            (3, 2),
            (3, 3),
        ];
        let mut ref_biv = [Ext::zero(); 12];
        for &ci_u32 in &indices {
            let ci = ci_u32 as usize;
            let s = states[ci];
            let in_limit = heights[ci].div_ceil(4).min(row_limit);
            let mut a = [Ext::zero(); 4];
            for q in 0..in_limit {
                let lagr = pl[q as usize];
                for c in 0..4u32 {
                    let idx = (q << 2) | c;
                    if idx > s.threshold {
                        a[c as usize] += lagr * s.geq_coefficient;
                    } else if idx == s.threshold {
                        a[c as usize] += lagr * (s.geq_coefficient + s.eq_coefficient);
                    }
                }
            }
            let coeff = lambdas[ci] * pad_adj[ci];
            for (e, &(ix, iy)) in NODES.iter().enumerate() {
                let t0 = biv_lin_interp(a[0], a[1], iy);
                let t1 = biv_lin_interp(a[2], a[3], iy);
                ref_biv[e] -= coeff * biv_lin_interp(t0, t1, ix);
            }
        }
        assert_eq!(fast_biv, ref_biv);

        // Check univariate across two folds.
        for round in 0..2u32 {
            let fast_uni = compute_geq_corrections_uni(
                &indices,
                &states,
                &pad_adj,
                &lambdas,
                |ci| heights[ci],
                &rest,
            );
            let mut ref_uni = [Ext::zero(); 3];
            for &ci_u32 in &indices {
                let ci = ci_u32 as usize;
                let s = states[ci];
                let in_limit = (heights[ci] / 2).min(row_limit);
                let mut az = Ext::zero();
                let mut ao = Ext::zero();
                for r in 0..in_limit {
                    let lagr = pl[r as usize];
                    let z = r << 1;
                    let o = z | 1;
                    if z > s.threshold {
                        az += lagr * s.geq_coefficient;
                    } else if z == s.threshold {
                        az += lagr * (s.geq_coefficient + s.eq_coefficient);
                    }
                    if o > s.threshold {
                        ao += lagr * s.geq_coefficient;
                    } else if o == s.threshold {
                        ao += lagr * (s.geq_coefficient + s.eq_coefficient);
                    }
                }
                let coeff = lambdas[ci] * pad_adj[ci];
                ref_uni[0] -= coeff * az;
                ref_uni[1] -= coeff * ((ao + ao) - az);
                ref_uni[2] -= coeff * ((az + az) - ao);
            }
            assert_eq!(fast_uni, ref_uni, "univariate mismatch at round {round}");
            fix_geq_state_host(&mut states, make_ext(71 + round, 73, 79, 83));
        }
    }
}
