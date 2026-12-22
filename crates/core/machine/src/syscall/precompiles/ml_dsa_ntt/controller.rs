use super::{coefficient, B, Q};
use crate::{
    air::SP1CoreAirBuilder,
    memory::MemoryAccessCols,
    operations::{AddrAddOperation, AddressSlicePageProtOperation, SyscallAddrOperation},
    TrustMode, UserMode,
};
use slop_air::{Air, AirBuilder, BaseAir};
use slop_algebra::AbstractField;
use slop_matrix::Matrix;
use sp1_core_executor::{events::ML_DSA_ZETAS, ByteOpcode, SyscallCode};
use sp1_derive::AlignedBorrow;
use sp1_hypercube::{
    air::{AirInteraction, InteractionScope},
    InteractionKind, Word,
};
use sp1_primitives::consts::{PROT_READ, PROT_WRITE};
use std::{borrow::Borrow, marker::PhantomData};

pub struct MlDsaNttControlChip<M>(PhantomData<M>);

impl<M> MlDsaNttControlChip<M> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(AlignedBorrow)]
#[repr(C)]
pub(super) struct MlDsaNttControlCols<T, M: TrustMode> {
    pub real: T,
    pub first: T,
    pub last: T,
    pub clk: [T; 2],
    pub inverse: T,
    pub ptr: SyscallAddrOperation<T>,
    pub prot: M::SliceProtCols<T>,
    pub addr: AddrAddOperation<T>,
    pub memory: MemoryAccessCols<T>,
    pub output: Word<T>,
    pub diff_hi: [[T; 2]; 2],
    pub input_coeffs: [T; 2],
    pub idx: T,
    pub hi: [T; 8],
    pub lo: [T; 16],
    pub roots: [[T; 2]; 2],
    pub len: T,
    pub log_len: T,
}

impl<F, M: TrustMode> BaseAir<F> for MlDsaNttControlChip<M> {
    fn width(&self) -> usize {
        size_of::<MlDsaNttControlCols<u8, M>>()
    }
}

impl<AB: SP1CoreAirBuilder, M: TrustMode> Air<AB> for MlDsaNttControlChip<M> {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let local: &MlDsaNttControlCols<AB::Var, M> = (*local).borrow();
        for flag in [local.real, local.first, local.last, local.inverse] {
            builder.assert_bool(flag);
        }
        builder.when(local.first).assert_one(local.real);
        builder.when(local.first).assert_zero(local.idx);
        builder.when(local.last).assert_eq(local.idx, AB::Expr::from_canonical_u32(127));

        let ptr = SyscallAddrOperation::<AB::F>::eval(builder, 1024, local.ptr, local.first.into());
        let base = Word([ptr[0].into(), ptr[1].into(), ptr[2].into(), AB::Expr::zero()]);
        // Walk memory backwards so the first address is also the upper
        // endpoint for permission checks, including on a trapped syscall.
        let word_idx = AB::Expr::from_canonical_u32(127) - local.idx;
        AddrAddOperation::<AB::F>::eval(
            builder,
            base,
            Word([
                word_idx.clone() * AB::Expr::from_canonical_u32(8),
                AB::Expr::zero(),
                AB::Expr::zero(),
                AB::Expr::zero(),
            ]),
            local.addr,
            local.real.into(),
        );
        let mut ok = local.first.into();
        let mut trap = AB::Expr::zero();
        if !M::IS_TRUSTED {
            #[cfg(not(feature = "mprotect"))]
            builder.assert_zero(local.real);
            let local = main.row_slice(0);
            let local: &MlDsaNttControlCols<AB::Var, UserMode> = (*local).borrow();
            AddressSlicePageProtOperation::<AB::F>::eval(
                builder,
                local.clk[0].into(),
                local.clk[1].into(),
                &ptr.map(Into::into),
                &local.addr.value.map(Into::into),
                PROT_READ | PROT_WRITE,
                &local.prot,
                &mut ok,
                &mut trap,
            );
        }
        #[cfg(feature = "mprotect")]
        builder.assert_eq(
            builder.extract_public_values().is_untrusted_programs_enabled,
            AB::Expr::from_bool(!M::IS_TRUSTED),
        );
        builder.receive_syscall(
            local.clk[0],
            local.clk[1],
            AB::F::from_canonical_u32(SyscallCode::ML_DSA_NTT.syscall_id()),
            trap,
            ptr.map(Into::into),
            [local.inverse.into(), AB::Expr::zero(), AB::Expr::zero()],
            local.first,
            InteractionScope::Local,
        );

        // A successful syscall starts exactly one chain of 128 word accesses.
        // Each continuation must carry the same timestamp, address and direction.
        let active = local.real - local.first + ok;
        builder.assert_bool(active.clone());
        builder.when(local.last).assert_one(active.clone());
        let link = |idx, mult| {
            AirInteraction::new(
                vec![
                    local.clk[0].into(),
                    local.clk[1].into(),
                    ptr[0].into(),
                    ptr[1].into(),
                    ptr[2].into(),
                    local.inverse.into(),
                    idx,
                ],
                mult,
                InteractionKind::NttControl,
            )
        };
        builder.receive(link(local.idx.into(), local.real - local.first), InteractionScope::Local);
        builder.send(
            link(local.idx + AB::Expr::one(), active.clone() - local.last),
            InteractionScope::Local,
        );
        builder.eval_memory_access_write(
            local.clk[0],
            local.clk[1],
            &local.addr.value.map(Into::into),
            local.memory,
            local.output,
            active.clone(),
        );

        for i in 0..2 {
            let [prev, next] = [local.memory.prev_value, local.output]
                .map(|w| w[2 * i] + w[2 * i + 1] * AB::Expr::from_canonical_u32(1 << 16));
            // Both endpoints and their complements q-1-x must fit in 23 bits.
            for (side, word) in [local.memory.prev_value, local.output].iter().enumerate() {
                let hi = local.diff_hi[side][i];
                let diff_lo = AB::Expr::from_canonical_u32(Q - 1)
                    - word[2 * i]
                    - (word[2 * i + 1] + hi) * AB::Expr::from_canonical_u32(1 << 16);
                for (value, bits) in [
                    (word[2 * i].into(), 16),
                    (word[2 * i + 1].into(), 7),
                    (hi.into(), 7),
                    (diff_lo, 16),
                ] {
                    builder.send_byte(
                        AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                        value,
                        AB::Expr::from_canonical_u8(bits),
                        AB::Expr::zero(),
                        active.clone(),
                    );
                }
            }
            let input = local.input_coeffs[i];
            builder.assert_eq(input, prev.clone() + local.inverse * (next.clone() - prev.clone()));
            let index = word_idx.clone() * AB::Expr::from_canonical_u32(2)
                + AB::Expr::from_canonical_usize(i);
            builder.send(
                coefficient::<AB>(
                    local.clk,
                    AB::Expr::one(),
                    index.clone(),
                    input.into(),
                    active.clone(),
                ),
                InteractionScope::Local,
            );
            builder.receive(
                coefficient::<AB>(
                    local.clk,
                    AB::Expr::from_canonical_u32(256) + index,
                    AB::Expr::zero(),
                    prev + next - input,
                    active.clone(),
                ),
                InteractionScope::Local,
            );
        }

        // Amortize the fixed root table over the memory rows. Row i supplies
        // nodes i and i+128, with one lookup per butterfly in each node.
        let mut index = AB::Expr::zero();
        for (selectors, weight) in [(local.hi.as_slice(), 16), (local.lo.as_slice(), 1)] {
            let mut sum = AB::Expr::zero();
            for (i, &bit) in selectors.iter().enumerate() {
                builder.assert_bool(bit);
                sum = sum + bit;
                index = index + bit * AB::Expr::from_canonical_u32(i as u32 * weight);
            }
            builder.assert_eq(sum, active.clone());
        }
        builder.assert_eq(index, local.idx);
        let mut len = AB::Expr::zero();
        let mut log_len = AB::Expr::zero();
        let mut roots = [AB::Expr::zero(), AB::Expr::zero()];
        for k in 0usize..128 {
            let select = local.hi[k / 16] * local.lo[k % 16];
            if k != 0 {
                let log = 7 - k.ilog2();
                len = len + select.clone() * AB::Expr::from_canonical_u32(1 << log);
                log_len = log_len + select.clone() * AB::Expr::from_canonical_u32(log);
            }
            for (i, root) in roots.iter_mut().enumerate() {
                *root = root.clone()
                    + select.clone() * AB::Expr::from_canonical_u32(ML_DSA_ZETAS[k + 128 * i]);
            }
        }
        builder.assert_eq(local.len, len);
        builder.assert_eq(local.log_len, log_len);
        for i in 0..2 {
            let [lo, hi] = local.roots[i];
            builder.assert_eq(lo + hi * AB::Expr::from_canonical_u32(B), roots[i].clone());
            for (value, bits) in [(lo, 14), (hi, 9)] {
                builder.send_byte(
                    AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                    value,
                    AB::Expr::from_canonical_u8(bits),
                    AB::Expr::zero(),
                    active.clone(),
                );
            }
        }
        builder.send(
            AirInteraction::new(
                vec![
                    local.idx.into(),
                    local.len.into(),
                    local.log_len.into(),
                    local.roots[0][0].into(),
                    local.roots[0][1].into(),
                ],
                local.len.into(),
                InteractionKind::NttTwiddle,
            ),
            InteractionScope::Local,
        );
        builder.send(
            AirInteraction::new(
                vec![
                    local.idx + AB::Expr::from_canonical_u32(128),
                    AB::Expr::one(),
                    AB::Expr::zero(),
                    local.roots[1][0].into(),
                    local.roots[1][1].into(),
                ],
                active,
                InteractionKind::NttTwiddle,
            ),
            InteractionScope::Local,
        );
    }
}
