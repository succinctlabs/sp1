//! Bytecode that the Sequential kernel interprets per chunk.
//!
//! Each `ChunkBytecode` is the lowered form of one `Chunk`+`SequentialPlan`:
//! - `leaves`  : per-leaf trace reference (which column, which source).
//!   Kernel loads `(zero, one)` pairs into shared memory at CTA preamble.
//! - `consts`  : pool of base-field constants. Indexed by `OpLoadConstF` instrs.
//! - `publics` : indices into the global public-values buffer.
//! - `instrs`  : flat bytecode in topological order. Each instr writes
//!   to `out`; reads from `a` / `b` are either reg slots,
//!   leaf-cache indices, or pool indices depending on opcode.
//! - `max_reg` : size of the per-lane register file (max-live count).
//! - `roots`   : the assertion roots, paired with their alpha index. The
//!   kernel reads each root reg, multiplies by `α^k`, and adds
//!   to the accumulator.
//!
//! Uses explicit leaf/const/public pools per chunk (rather than per-chip
//! globals), enabling shared-memory staging.

use crate::ir::analysis::ConstraintInfo;
use crate::ir::chunker::Chunk;
use crate::ir::dag::{ConstraintDag, DagNode, NodeId, TraceSource};
use crate::ir::lowering::SequentialPlan;
use crate::F;
use slop_algebra::{AbstractField, PrimeField32};
use std::collections::HashMap;

/// Bytecode opcodes for the per-row register-machine the fused sequential
/// kernel interprets. Must mirror the constants in `sequential.cuh`.
/// Assertions are emitted inline via `BcOp::Assert` immediately after their
/// root is computed so constraint roots don't pin registers live across the
/// entire chunk.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BcOp {
    /// out = lerp(leaf_cache[a].zero, leaf_cache[a].one, eval_pt[lane])
    LoadLeaf = 0,
    /// out = const_pool[a]
    LoadConst = 1,
    /// out = public_values[a]
    LoadPublic = 2,
    /// out = regs[a] + regs[b]
    AddF = 3,
    /// out = regs[a] - regs[b]
    SubF = 4,
    /// out = regs[a] * regs[b]
    MulF = 5,
    /// out = -regs[a]
    NegF = 6,
    /// out = regs[a] * const_pool[b].
    MulConst = 7,
    /// Inline assert: acc += powers_of_alpha[chip_alpha_offset + ((out << 16) | b)] * regs[a].
    Assert = 8,
    /// out = regs[a] + const_pool[b].
    AddConst = 9,
    /// out = regs[a] - const_pool[b].
    SubConst = 10,
    /// out = const_pool[b] - regs[a].
    ConstSub = 11,
    /// out = regs[a] * regs[a].
    Square = 12,
    /// out = regs[a]^3.
    Cube = 13,
}

/// One bytecode instruction. 8 bytes.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DagInstr {
    pub opcode: u8,
    pub _pad: u8,
    pub out: u16,
    pub a: u16,
    pub b: u16,
}

impl DagInstr {
    pub fn new(op: BcOp, out: u16, a: u16, b: u16) -> Self {
        Self { opcode: op as u8, _pad: 0, out, a, b }
    }
}

/// Source tag for `LeafRef.source`. The encoding mirrors the jagged-mle
/// column-variant tags (3 = PreprocessedNext, 5 = MainNext) but only the
/// local-row variants are reachable from constraint lowering. Kernels
/// branch on `source == LEAF_SOURCE_MAIN_LOCAL` to pick between the chip's
/// `main_ptr` / `preprocessed_ptr` — every per-chip CUDA kernel must use
/// the same constants (mirrored in `include/zerocheck/sequential.cuh`).
pub const LEAF_SOURCE_PREPROCESSED_LOCAL: u8 = 2;
pub const LEAF_SOURCE_MAIN_LOCAL: u8 = 4;

/// Trace reference for a leaf. The kernel uses this at CTA preamble to load
/// `(zero, one)` pairs into shared memory.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LeafRef {
    /// `LEAF_SOURCE_PREPROCESSED_LOCAL` or `LEAF_SOURCE_MAIN_LOCAL`. See
    /// the constants above for the encoding rationale.
    pub source: u8,
    pub _pad: u8,
    /// Column index within the chip's preprocessed or main trace.
    pub col: u32,
}

/// Lowered, ready-to-launch chunk.
#[derive(Debug, Default, Clone)]
pub struct ChunkBytecode {
    pub leaves: Vec<LeafRef>,
    pub consts: Vec<F>,
    pub publics: Vec<u32>,
    pub instrs: Vec<DagInstr>,
    /// (reg, alpha_index) per assertion in this chunk. The kernel applies
    /// `accumulator += alpha^k * regs[reg]` at the end. Kept separate
    /// from `instrs` so the schedule can drive the alpha-table read.
    pub asserts: Vec<(u16, u32)>,
    pub max_reg: u16,
    pub n_constraints: u32,
    /// If non-zero, the kernel appends a per-row GKR sweep after the bytecode
    /// and asserts pass — accumulating `Σ_i gkr_powers[i] · col_i(row)` over
    /// `gkr_main_width` main cols and `gkr_prep_width` prep cols. This fuses
    /// what would otherwise be a separate ColumnTile launch into the Sequential
    /// pass, sharing column loads with the constraint bytecode in L1.
    pub gkr_main_width: u32,
    pub gkr_prep_width: u32,
}

/// Lower one existing chunk, preserving its assertions and limiting scratch
/// slots to the unsimplified schedule's peak. All temporary metadata is local
/// to the chunk; the full chip DAG is neither changed nor copied.
pub fn lower_sequential(
    chunk: &Chunk,
    constraints: &[ConstraintInfo],
    dag: &ConstraintDag,
    plan: &SequentialPlan,
) -> ChunkBytecode {
    let original_max = liveness_allocate(chunk, constraints, dag, plan)
        .values()
        .copied()
        .max()
        .map_or(0, |r| r + 1);
    let local = compact_chunk(chunk, constraints, dag, plan, true);
    let bc = emit_chunk(&local);
    if bc.max_reg <= original_max {
        return bc;
    }
    // Aliasing can change lifetimes. Keep the original evaluation order if
    // the rewritten schedule ever needs more scratch on a different chip.
    let bc = emit_chunk(&compact_chunk(chunk, constraints, dag, plan, false));
    assert!(bc.max_reg <= original_max);
    bc
}

struct LocalChunk {
    nodes: Vec<DagNode>,
    roots: Vec<(NodeId, u32)>,
}

fn compact_chunk(
    chunk: &Chunk,
    constraints: &[ConstraintInfo],
    dag: &ConstraintDag,
    plan: &SequentialPlan,
    simplify: bool,
) -> LocalChunk {
    use DagNode::*;
    let mut nodes = Vec::with_capacity(plan.topo_order.len());
    let mut alias = HashMap::<NodeId, NodeId>::with_capacity(plan.topo_order.len());
    for &id in &plan.topo_order {
        let node = match dag.nodes[id as usize] {
            AddF { a, b } => AddF { a: alias[&a], b: alias[&b] },
            SubF { a, b } => SubF { a: alias[&a], b: alias[&b] },
            MulF { a, b } => MulF { a: alias[&a], b: alias[&b] },
            NegF { a } => NegF { a: alias[&a] },
            n @ (InputLeaf { .. } | ConstF { .. } | PublicValue { .. }) => n,
            n => panic!("Sequential kernel cannot lower node kind {n:?} (node id {id})"),
        };
        let get_const = |n: NodeId| match nodes[n as usize] {
            ConstF { value } => Some(value),
            _ => None,
        };
        let is_const =
            |n: NodeId, v: F| matches!(nodes[n as usize], ConstF { value } if value == v);
        enum Rewrite {
            Alias(NodeId),
            Node(DagNode),
        }
        let rewrite = if simplify {
            match node {
                MulF { a, b } => match (get_const(a), get_const(b)) {
                    (Some(ca), Some(cb)) => Some(Rewrite::Node(ConstF { value: ca * cb })),
                    (Some(ca), _) if ca == F::zero() => Some(Rewrite::Alias(a)),
                    (_, Some(cb)) if cb == F::zero() => Some(Rewrite::Alias(b)),
                    (Some(ca), _) if ca == F::one() => Some(Rewrite::Alias(b)),
                    (_, Some(cb)) if cb == F::one() => Some(Rewrite::Alias(a)),
                    (Some(ca), _) if ca == -F::one() => Some(Rewrite::Node(NegF { a: b })),
                    (_, Some(cb)) if cb == -F::one() => Some(Rewrite::Node(NegF { a })),
                    _ => None,
                },
                AddF { a, b } => match (get_const(a), get_const(b)) {
                    (Some(ca), Some(cb)) => Some(Rewrite::Node(ConstF { value: ca + cb })),
                    (Some(ca), _) if ca == F::zero() => Some(Rewrite::Alias(b)),
                    (_, Some(cb)) if cb == F::zero() => Some(Rewrite::Alias(a)),
                    _ => None,
                },
                SubF { a, b } => {
                    if a == b {
                        Some(Rewrite::Node(ConstF { value: F::zero() }))
                    } else {
                        match (get_const(a), get_const(b)) {
                            (Some(ca), Some(cb)) => Some(Rewrite::Node(ConstF { value: ca - cb })),
                            (_, Some(cb)) if cb == F::zero() => Some(Rewrite::Alias(a)),
                            (Some(ca), _) if ca == F::zero() => Some(Rewrite::Node(NegF { a: b })),
                            _ => None,
                        }
                    }
                }
                NegF { a } => {
                    if let Some(ca) = get_const(a) {
                        Some(Rewrite::Node(ConstF { value: -ca }))
                    } else if let NegF { a: inner } = nodes[a as usize] {
                        Some(Rewrite::Alias(inner))
                    } else if is_const(a, F::zero()) {
                        Some(Rewrite::Alias(a))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        } else {
            None
        };
        let local_id = match rewrite {
            Some(Rewrite::Alias(existing)) => existing,
            Some(Rewrite::Node(new_node)) => {
                let n = nodes.len() as NodeId;
                nodes.push(new_node);
                n
            }
            None => {
                let n = nodes.len() as NodeId;
                nodes.push(node);
                n
            }
        };
        alias.insert(id, local_id);
    }
    let roots = chunk
        .constraint_indices
        .iter()
        .map(|&ci| {
            let info = &constraints[ci];
            (alias[&info.root], info.alpha_index)
        })
        .collect();
    LocalChunk { nodes, roots }
}

#[derive(Clone, Copy)]
enum OpKind {
    LoadLeaf { source: TraceSource, col: u32 },
    LoadConst(F),
    LoadPublic(u32),
    Add(NodeId, NodeId),
    AddConst(NodeId, F),
    Sub(NodeId, NodeId),
    SubConst(NodeId, F),
    ConstSub(NodeId, F),
    Neg(NodeId),
    Mul(NodeId, NodeId),
    MulConst(NodeId, F),
    Square(NodeId),
    Cube(NodeId),
}

impl OpKind {
    fn children(self) -> [Option<NodeId>; 2] {
        match self {
            OpKind::LoadLeaf { .. } | OpKind::LoadConst(_) | OpKind::LoadPublic(_) => [None, None],
            OpKind::Add(a, b) | OpKind::Sub(a, b) | OpKind::Mul(a, b) => [Some(a), Some(b)],
            OpKind::AddConst(a, _)
            | OpKind::SubConst(a, _)
            | OpKind::ConstSub(a, _)
            | OpKind::Neg(a)
            | OpKind::MulConst(a, _)
            | OpKind::Square(a)
            | OpKind::Cube(a) => [Some(a), None],
        }
    }
}

fn classify_node(nodes: &[DagNode], id: NodeId) -> OpKind {
    use DagNode::*;
    match nodes[id as usize] {
        InputLeaf { source, col } => OpKind::LoadLeaf { source, col },
        ConstF { value } => OpKind::LoadConst(value),
        PublicValue { idx } => OpKind::LoadPublic(idx),
        NegF { a } => OpKind::Neg(a),
        AddF { a, b } => {
            if let ConstF { value } = nodes[b as usize] {
                OpKind::AddConst(a, value)
            } else if let ConstF { value } = nodes[a as usize] {
                OpKind::AddConst(b, value)
            } else {
                OpKind::Add(a, b)
            }
        }
        SubF { a, b } => {
            if let ConstF { value } = nodes[b as usize] {
                OpKind::SubConst(a, value)
            } else if let ConstF { value } = nodes[a as usize] {
                OpKind::ConstSub(b, value)
            } else {
                OpKind::Sub(a, b)
            }
        }
        MulF { a, b } => {
            if let ConstF { value } = nodes[b as usize] {
                OpKind::MulConst(a, value)
            } else if let ConstF { value } = nodes[a as usize] {
                OpKind::MulConst(b, value)
            } else if a == b {
                OpKind::Square(a)
            } else {
                OpKind::Mul(a, b)
            }
        }
        _ => unreachable!("compact_chunk rejects unsupported nodes"),
    }
}

fn emit_chunk(local: &LocalChunk) -> ChunkBytecode {
    // Prune after aliasing and operand fusion. Retain even constant-zero roots:
    // every original assertion and alpha index is emitted inline via BcOp::Assert.
    let nodes = &local.nodes;
    let mut ops: Vec<OpKind> =
        (0..nodes.len()).map(|i| classify_node(nodes, i as NodeId)).collect();

    let mut is_root = vec![false; nodes.len()];
    let mut roots_at: HashMap<usize, Vec<u32>> = HashMap::new();
    for &(n, alpha) in &local.roots {
        is_root[n as usize] = true;
        roots_at.entry(n as usize).or_default().push(alpha);
    }

    let mut live = vec![false; nodes.len()];
    let mut pending: Vec<_> = local.roots.iter().map(|&(n, _)| n).collect();
    while let Some(n) = pending.pop() {
        if std::mem::replace(&mut live[n as usize], true) {
            continue;
        }
        pending.extend(ops[n as usize].children().into_iter().flatten());
    }

    // Count uses of each live node so we can safely fuse single-use Square(x)
    // consumed by Mul(sq, x) into Cube(x).
    let mut uses = vec![0u32; nodes.len()];
    for (n, &is_live) in live.iter().enumerate() {
        if !is_live {
            continue;
        }
        for c in ops[n].children().into_iter().flatten() {
            uses[c as usize] += 1;
        }
    }
    for n in 0..nodes.len() {
        if !live[n] {
            continue;
        }
        if let OpKind::Mul(a, b) = ops[n] {
            for (sq, x) in [(a, b), (b, a)] {
                let sq_u = sq as usize;
                if !is_root[sq_u]
                    && uses[sq_u] == 1
                    && matches!(ops[sq_u], OpKind::Square(y) if y == x)
                {
                    ops[n] = OpKind::Cube(x);
                    live[sq_u] = false;
                    break;
                }
            }
        }
    }

    let topo: Vec<_> = (0..nodes.len()).filter(|&n| live[n]).collect();
    let mut last = vec![0; nodes.len()];
    for (i, &n) in topo.iter().enumerate() {
        last[n] = last[n].max(i);
        for c in ops[n].children().into_iter().flatten() {
            last[c as usize] = last[c as usize].max(i);
        }
    }

    // Linear-scan register allocation without pinning roots to topo.len():
    // inline BcOp::Assert consumes each root immediately after its definition.
    // A register whose last use is `i` can be reused as `out` for instruction `i`
    // because every bytecode op reads its source registers before writing `out`.
    let mut phys = vec![0u16; nodes.len()];
    let mut active = Vec::<(usize, u16)>::new();
    let mut free = Vec::new();
    let mut max_reg = 0u16;
    for (i, &n) in topo.iter().enumerate() {
        active.retain(|&(old, r)| {
            if last[old] <= i {
                free.push(r);
                false
            } else {
                true
            }
        });
        let r = free.pop().unwrap_or_else(|| {
            let r = max_reg;
            max_reg = max_reg.checked_add(1).expect("too many bytecode registers");
            r
        });
        phys[n] = r;
        active.push((n, r));
    }
    let reg = |n: NodeId| phys[n as usize];
    let mut bc = ChunkBytecode {
        max_reg,
        n_constraints: local.roots.len() as u32,
        ..ChunkBytecode::default()
    };
    let mut leaf_of = HashMap::new();
    let mut const_of = HashMap::new();
    let mut public_of = HashMap::new();
    for n in topo {
        let out = phys[n];
        let instr = match ops[n] {
            OpKind::LoadLeaf { source, col } => {
                let source = match source {
                    TraceSource::MainLocal => LEAF_SOURCE_MAIN_LOCAL,
                    TraceSource::PreprocessedLocal => LEAF_SOURCE_PREPROCESSED_LOCAL,
                };
                let idx = *leaf_of.entry((source, col)).or_insert_with(|| {
                    let idx = bc.leaves.len() as u16;
                    bc.leaves.push(LeafRef { source, _pad: 0, col });
                    idx
                });
                DagInstr::new(BcOp::LoadLeaf, out, idx, 0)
            }
            OpKind::LoadConst(value) => {
                let idx = const_index(value, &mut bc.consts, &mut const_of);
                DagInstr::new(BcOp::LoadConst, out, idx, 0)
            }
            OpKind::LoadPublic(idx) => {
                let pidx = *public_of.entry(idx).or_insert_with(|| {
                    let pidx = bc.publics.len() as u16;
                    bc.publics.push(idx);
                    pidx
                });
                DagInstr::new(BcOp::LoadPublic, out, pidx, 0)
            }
            OpKind::Add(a, b) => DagInstr::new(BcOp::AddF, out, reg(a), reg(b)),
            OpKind::AddConst(a, value) => {
                let idx = const_index(value, &mut bc.consts, &mut const_of);
                DagInstr::new(BcOp::AddConst, out, reg(a), idx)
            }
            OpKind::Sub(a, b) => DagInstr::new(BcOp::SubF, out, reg(a), reg(b)),
            OpKind::SubConst(a, value) => {
                let idx = const_index(value, &mut bc.consts, &mut const_of);
                DagInstr::new(BcOp::SubConst, out, reg(a), idx)
            }
            OpKind::ConstSub(a, value) => {
                let idx = const_index(value, &mut bc.consts, &mut const_of);
                DagInstr::new(BcOp::ConstSub, out, reg(a), idx)
            }
            OpKind::Neg(a) => DagInstr::new(BcOp::NegF, out, reg(a), 0),
            OpKind::Mul(a, b) => DagInstr::new(BcOp::MulF, out, reg(a), reg(b)),
            OpKind::MulConst(a, value) => {
                let idx = const_index(value, &mut bc.consts, &mut const_of);
                DagInstr::new(BcOp::MulConst, out, reg(a), idx)
            }
            OpKind::Square(a) => DagInstr::new(BcOp::Square, out, reg(a), 0),
            OpKind::Cube(a) => DagInstr::new(BcOp::Cube, out, reg(a), 0),
        };
        bc.instrs.push(instr);
        if let Some(alphas) = roots_at.get(&n) {
            for &alpha in alphas {
                bc.instrs.push(DagInstr::new(
                    BcOp::Assert,
                    (alpha >> 16) as u16,
                    out,
                    (alpha & 0xFFFF) as u16,
                ));
            }
        }
    }
    bc
}

fn const_index(value: F, pool: &mut Vec<F>, indices: &mut HashMap<u32, u16>) -> u16 {
    *indices.entry(value.as_canonical_u32()).or_insert_with(|| {
        let idx = pool.len() as u16;
        pool.push(value);
        idx
    })
}

/// Compute a `NodeId -> physical-register-slot` mapping by linear-scan over
/// the topological order, reusing slots whose previous occupant's last use
/// has passed.
///
/// Constraint roots are kept live to the very end so the post-topo assert
/// pass can still read them.
fn liveness_allocate(
    chunk: &Chunk,
    constraints: &[ConstraintInfo],
    dag: &ConstraintDag,
    plan: &SequentialPlan,
) -> HashMap<NodeId, u16> {
    let topo = &plan.topo_order;
    let pos_of: HashMap<NodeId, usize> = topo.iter().enumerate().map(|(i, &n)| (n, i)).collect();

    // Last-use position per node. Self-use (at the def site) counts as i.
    let mut last_use: HashMap<NodeId, usize> = HashMap::new();
    for (i, &node_id) in topo.iter().enumerate() {
        last_use.insert(node_id, i);
    }
    for (i, &node_id) in topo.iter().enumerate() {
        let node = &dag.nodes[node_id as usize];
        for child in node_children(node).into_iter().flatten() {
            if pos_of.contains_key(&child) {
                let e = last_use.entry(child).or_insert(0);
                if i > *e {
                    *e = i;
                }
            }
        }
    }
    // Constraint roots must remain live through the assert pass.
    let end = topo.len();
    for &ci in &chunk.constraint_indices {
        let root = constraints[ci].root;
        if pos_of.contains_key(&root) {
            last_use.insert(root, end);
        }
    }

    // Linear-scan: at each position, free regs whose occupants died before
    // this position; allocate from pool (else bump).
    let mut active: Vec<(u16, NodeId)> = Vec::new(); // (phys, node)
    let mut free_pool: Vec<u16> = Vec::new();
    let mut next_phys: u16 = 0;
    let mut phys_of: HashMap<NodeId, u16> = HashMap::new();

    for (i, &node_id) in topo.iter().enumerate() {
        // Free dead regs.
        active.retain(|&(p, n)| {
            if last_use[&n] < i {
                free_pool.push(p);
                false
            } else {
                true
            }
        });

        // Allocate.
        let phys = free_pool.pop().unwrap_or_else(|| {
            let p = next_phys;
            next_phys += 1;
            p
        });
        active.push((phys, node_id));
        phys_of.insert(node_id, phys);
    }

    phys_of
}

/// DAG-node child enumeration (returns the operand `NodeId`s).
fn node_children(node: &DagNode) -> [Option<NodeId>; 2] {
    use crate::ir::dag::DagNode::*;
    match *node {
        InputLeaf { .. }
        | PublicValue { .. }
        | GlobalCumulativeSum { .. }
        | ConstF { .. }
        | ConstEF { .. }
        | IsFirstRow
        | IsLastRow
        | IsTransition => [None, None],
        AddF { a, b }
        | SubF { a, b }
        | MulF { a, b }
        | AddEF { a, b }
        | SubEF { a, b }
        | MulEF { a, b }
        | EFAddF { a, b }
        | EFSubF { a, b }
        | EFMulF { a, b } => [Some(a), Some(b)],
        NegF { a } | NegEF { a } | EFFromF { a } => [Some(a), None],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{
        analyze_constraints, enumerate_lowerings, ConstraintRef, ConstraintShape, Lowering,
    };
    use slop_algebra::AbstractField;

    #[test]
    fn identities_preserve_assertions_and_scratch_bound() {
        use DagNode::*;
        let dag = ConstraintDag {
            nodes: vec![
                InputLeaf { source: TraceSource::MainLocal, col: 0 },
                ConstF { value: F::one() },
                ConstF { value: F::zero() },
                MulF { a: 0, b: 1 },
                AddF { a: 3, b: 2 },
                MulF { a: 0, b: 2 },
                InputLeaf { source: TraceSource::MainLocal, col: 1 },
                MulF { a: 6, b: 2 },
            ],
            constraints: [3, 4, 5, 7, 3]
                .into_iter()
                .enumerate()
                .map(|(i, root)| ConstraintRef { root, alpha_index: 17 + 3 * i as u32 })
                .collect(),
            preprocessed_width: 0,
            main_width: 2,
        };
        let infos = analyze_constraints(&dag);
        let chunk = Chunk {
            constraint_indices: (0..infos.len()).collect(),
            leafset: infos.iter().flat_map(|i| i.column_leaves.iter().copied()).collect(),
            depth_max: infos.iter().map(|i| i.depth).max().unwrap(),
            shape: ConstraintShape::General,
        };
        let plans = enumerate_lowerings(&chunk, &infos, &dag);
        let plan = plans
            .iter()
            .find_map(|p| match p {
                Lowering::Sequential(p) => Some(p),
                _ => None,
            })
            .unwrap();
        let original_max =
            liveness_allocate(&chunk, &infos, &dag, plan).values().copied().max().unwrap() + 1;
        let bc = lower_sequential(&chunk, &infos, &dag, plan);
        assert!(bc.max_reg <= original_max);
        assert_eq!(bc.max_reg, 1); // x is asserted & freed before zero is loaded!
        assert_eq!(bc.leaves.len(), 1);
        assert_eq!(bc.consts, vec![F::zero()]);
        assert!(bc.asserts.is_empty());
        // 2 value ops (LoadLeaf x, LoadConst 0) + 5 inline Assert ops.
        assert_eq!(bc.instrs.len(), 7);
        let mut alphas: Vec<u32> = bc
            .instrs
            .iter()
            .filter(|ins| ins.opcode == BcOp::Assert as u8)
            .map(|ins| ((ins.out as u32) << 16) | (ins.b as u32))
            .collect();
        alphas.sort();
        assert_eq!(alphas, [17, 20, 23, 26, 29]);
    }
}
