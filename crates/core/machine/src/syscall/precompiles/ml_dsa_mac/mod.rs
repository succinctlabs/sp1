mod trace;

use crate::{
    air::SP1CoreAirBuilder,
    memory::MemoryAccessCols,
    operations::{AddressSlicePageProtOperation, SyscallAddrOperation},
    TrustMode, UserMode,
};
use slop_air::{Air, AirBuilder, BaseAir};
use slop_algebra::{AbstractField, Field};
use slop_matrix::Matrix;
use sp1_core_executor::{events::ML_DSA_Q as Q, ByteOpcode, SyscallCode};
use sp1_derive::AlignedBorrow;
use sp1_hypercube::{
    air::{AirInteraction, InteractionScope::Local},
    InteractionKind, Word,
};
use sp1_primitives::consts::{PROT_READ, PROT_WRITE};
use std::{borrow::Borrow, marker::PhantomData};

pub struct MlDsaMacChip;

pub struct MlDsaSampleChip<M>(PhantomData<M>);

impl<M> MlDsaSampleChip<M> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct MlDsaSampleCols<T, M: TrustMode> {
    real: T,
    first: T,
    last: T,
    clk: [T; 2],
    ptr: SyscallAddrOperation<T>,
    prot: M::SliceProtCols<T>,
    idx: T,
    prefix: T,
    random: [MemoryAccessCols<T>; 3],
    count: MemoryAccessCols<T>,
    candidates: [Candidate<T>; 8],
}

#[repr(C)]
struct Candidate<T> {
    lo: T,
    hi: T,
    top: T,
    accept: T,
    diff_hi: T,
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct MlDsaMacCols<T> {
    real: T,
    last: T,
    clk: [T; 2],
    ptr: [T; 3],
    idx: T,
    z: MemoryAccessCols<T>,
    lanes: [Lane<T>; 2],
}

#[repr(C)]
struct Lane<T> {
    acc: MemoryAccessCols<T>,
    out: Word<T>,
    used: T,
    x: [T; 2],
    z_lo: T,
    carry: [T; 3],
}

impl<F, M: TrustMode> BaseAir<F> for MlDsaSampleChip<M> {
    fn width(&self) -> usize {
        size_of::<MlDsaSampleCols<u8, M>>()
    }
}

impl<F> BaseAir<F> for MlDsaMacChip {
    fn width(&self) -> usize {
        size_of::<MlDsaMacCols<u8>>()
    }
}

// The page-aligned base has a low limb at most 0xf000. All offsets fit
// within one page, so address additions never carry into another limb.
fn addr<AB: SP1CoreAirBuilder>(ptr: [AB::Var; 3], offset: AB::Expr) -> [AB::Expr; 3] {
    [ptr[0] + offset, ptr[1].into(), ptr[2].into()]
}

fn link<AB: SP1CoreAirBuilder>(
    clk: [AB::Var; 2],
    ptr: [AB::Var; 3],
    mac: bool,
    idx: AB::Expr,
    prefix: AB::Expr,
    mult: AB::Expr,
) -> AirInteraction<AB::Expr> {
    AirInteraction::new(
        vec![
            clk[0].into(),
            clk[1].into(),
            ptr[0].into(),
            ptr[1].into(),
            ptr[2].into(),
            AB::Expr::from_bool(mac),
            idx,
            prefix,
        ],
        mult,
        InteractionKind::MlDsaStream,
    )
}

fn value<AB: SP1CoreAirBuilder>(
    clk: [AB::Var; 2],
    idx: AB::Expr,
    x: AB::Expr,
    mult: AB::Expr,
) -> AirInteraction<AB::Expr> {
    AirInteraction::new(
        vec![clk[0].into(), clk[1].into(), idx, x],
        mult,
        InteractionKind::MlDsaValue,
    )
}

impl<AB: SP1CoreAirBuilder, M: TrustMode> Air<AB> for MlDsaSampleChip<M> {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let local: &MlDsaSampleCols<AB::Var, M> = (*local).borrow();
        for v in [local.real, local.first, local.last] {
            builder.assert_bool(v);
        }
        builder.when(local.first).assert_one(local.real);
        builder.when(local.first).assert_zero(local.idx);
        builder.when(local.first).assert_zero(local.prefix);
        builder.when(local.last).assert_eq(local.idx, AB::Expr::from_canonical_u32(31));
        let ptr = SyscallAddrOperation::<AB::F>::eval(builder, 3848, local.ptr, local.first.into());
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            ptr[0] * AB::F::from_canonical_u32(4096).inverse(),
            AB::Expr::from_canonical_u8(4),
            AB::Expr::zero(),
            local.first,
        );
        let mut ok = local.first.into();
        let mut trap = AB::Expr::zero();
        if !M::IS_TRUSTED {
            #[cfg(not(feature = "mprotect"))]
            builder.assert_zero(local.real);
            let local = main.row_slice(0);
            let local: &MlDsaSampleCols<AB::Var, UserMode> = (*local).borrow();
            AddressSlicePageProtOperation::<AB::F>::eval(
                builder,
                local.clk[0].into(),
                local.clk[1].into(),
                &ptr.map(Into::into),
                &addr::<AB>(ptr, AB::Expr::from_canonical_u32(3840)),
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
            AB::F::from_canonical_u32(SyscallCode::ML_DSA_MAC.syscall_id()),
            trap,
            ptr.map(Into::into),
            [AB::Expr::zero(), AB::Expr::zero(), AB::Expr::zero()],
            local.first,
            Local,
        );
        let active = local.real - local.first + ok.clone();
        builder.assert_bool(active.clone());
        builder.when(local.last).assert_one(active.clone());
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            local.idx,
            AB::Expr::from_canonical_u8(5),
            AB::Expr::zero(),
            active.clone(),
        );
        builder
            .send(link::<AB>(local.clk, ptr, true, AB::Expr::zero(), AB::Expr::zero(), ok), Local);
        builder.receive(
            link::<AB>(
                local.clk,
                ptr,
                false,
                local.idx.into(),
                local.prefix.into(),
                local.real - local.first,
            ),
            Local,
        );
        let mut n: AB::Expr = local.prefix.into();
        for (i, mem) in local.random.iter().enumerate() {
            builder.eval_memory_access_read(
                local.clk[0],
                local.clk[1],
                &addr::<AB>(
                    ptr,
                    local.idx * AB::Expr::from_canonical_u32(24)
                        + AB::Expr::from_canonical_u32(i as u32 * 8),
                ),
                *mem,
                active.clone(),
            );
        }
        // Every 48 bits contain two little-endian candidates. Split the
        // shared 16-bit limb at its byte boundary.
        let word = |i: usize| local.random[i / 4].prev_value[i % 4];
        for i in 0..4 {
            let [x, y] = &local.candidates[i * 2..i * 2 + 2] else { unreachable!() };
            let mid = word(3 * i + 1) - x.hi - x.top * AB::Expr::from_canonical_u32(128);
            let byte = mid * AB::F::from_canonical_u32(256).inverse();
            builder.send_byte(
                AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                byte.clone(),
                AB::Expr::from_canonical_u8(8),
                AB::Expr::zero(),
                active.clone(),
            );
            builder.assert_eq(x.lo, word(3 * i));
            builder.assert_eq(
                y.lo,
                byte + word(3 * i + 2) * AB::Expr::from_canonical_u32(256)
                    - y.hi * AB::Expr::from_canonical_u32(1 << 16)
                    - y.top * AB::Expr::from_canonical_u32(1 << 23),
            );
        }
        for candidate in &local.candidates {
            builder.assert_bool(candidate.top);
            builder.assert_bool(candidate.accept);
            builder.when_not(active.clone()).assert_zero(candidate.accept);
            // x - q + accept * 2^23 is in [0, 2^23) iff accept = [x < q].
            let x = candidate.lo + candidate.hi * AB::Expr::from_canonical_u32(1 << 16);
            let diff = x.clone() - AB::Expr::from_canonical_u32(Q)
                + candidate.accept * AB::Expr::from_canonical_u32(1 << 23);
            let diff_lo = diff - candidate.diff_hi * AB::Expr::from_canonical_u32(1 << 16);
            for (value, bits) in [
                (candidate.lo.into(), 16),
                (candidate.hi.into(), 7),
                (candidate.diff_hi.into(), 7),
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

            builder.send(value::<AB>(local.clk, n.clone(), x, candidate.accept.into()), Local);
            n = n + candidate.accept;
        }
        builder.send(
            link::<AB>(
                local.clk,
                ptr,
                false,
                local.idx + AB::Expr::one(),
                n.clone(),
                active - local.last,
            ),
            Local,
        );
        builder.eval_memory_access_write(
            local.clk[0],
            local.clk[1],
            &addr::<AB>(ptr, AB::Expr::from_canonical_u32(3840)),
            local.count,
            Word([n, AB::Expr::zero(), AB::Expr::zero(), AB::Expr::zero()]),
            local.last,
        );
    }
}

impl<AB: SP1CoreAirBuilder> Air<AB> for MlDsaMacChip {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let local: &MlDsaMacCols<AB::Var> = (*local).borrow();
        builder.assert_bool(local.real);
        builder.assert_bool(local.last);
        builder.when(local.last).assert_one(local.real);
        builder.when(local.last).assert_eq(local.idx, AB::Expr::from_canonical_u32(127));
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            local.idx,
            AB::Expr::from_canonical_u8(7),
            AB::Expr::zero(),
            local.real,
        );
        builder.receive(
            link::<AB>(
                local.clk,
                local.ptr,
                true,
                local.idx.into(),
                AB::Expr::zero(),
                local.real.into(),
            ),
            Local,
        );
        builder.send(
            link::<AB>(
                local.clk,
                local.ptr,
                true,
                local.idx + AB::Expr::one(),
                AB::Expr::zero(),
                local.real - local.last,
            ),
            Local,
        );
        builder.eval_memory_access_read(
            local.clk[0],
            local.clk[1],
            &addr::<AB>(
                local.ptr,
                local.idx * AB::Expr::from_canonical_u32(8) + AB::Expr::from_canonical_u32(768),
            ),
            local.z,
            local.real,
        );
        for (i, lane) in local.lanes.iter().enumerate() {
            let index =
                local.idx * AB::Expr::from_canonical_u32(2) + AB::Expr::from_canonical_usize(i);
            builder.eval_memory_access_write(
                local.clk[0],
                local.clk[1],
                &addr::<AB>(
                    local.ptr,
                    index.clone() * AB::Expr::from_canonical_u32(8)
                        + AB::Expr::from_canonical_u32(1792),
                ),
                lane.acc,
                lane.out,
                local.real,
            );
            builder.assert_bool(lane.used);
            builder.when_not(local.real).assert_zero(lane.used);
            for x in lane.x {
                builder.when_not(lane.used).assert_zero(x);
            }
            let [x0, x1] = lane.x;
            let radix = AB::Expr::from_canonical_u32(4096);
            builder.receive(
                value::<AB>(local.clk, index, x0 + x1 * radix.clone(), lane.used.into()),
                Local,
            );
            let z0 = lane.z_lo;
            let z_word = local.z.prev_value[2 * i]
                + local.z.prev_value[2 * i + 1] * AB::Expr::from_canonical_u32(1 << 16);
            let z1 = (z_word - z0) * AB::F::from_canonical_u32(4096).inverse();
            // A full u32 would have more than one representation in KoalaBear.
            // Constrain the high memory limb to 7 bits as well as the split limbs.
            for (value, bits) in [
                (local.z.prev_value[2 * i + 1].into(), 7),
                (x0.into(), 12),
                (x1.into(), 11),
                (z0.into(), 12),
                (z1.clone(), 11),
            ] {
                builder.send_byte(
                    AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                    value,
                    AB::Expr::from_canonical_u8(bits),
                    AB::Expr::zero(),
                    local.real,
                );
            }

            for limb in lane.out {
                builder.send_byte(
                    AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                    limb,
                    AB::Expr::from_canonical_u8(16),
                    AB::Expr::zero(),
                    local.real,
                );
            }

            // Enforce prev + x*z = out over the integers. Each product
            // uses radix 2^12, memory uses 2^16. At offsets 0, 12, 24 the
            // corresponding memory weights are 1, 16, 256. The last carry
            // reaches bit 48. All residual magnitudes are below 2^27.
            let [biased0, biased1, c2] = lane.carry;
            for carry in [biased0, biased1] {
                builder.send_byte(
                    AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                    carry,
                    AB::Expr::from_canonical_u8(13),
                    AB::Expr::zero(),
                    local.real,
                );
            }
            builder.assert_bool(c2);
            let c0 = biased0 - local.real * AB::Expr::from_canonical_u32(16);
            let c1 = biased1 - local.real * AB::Expr::from_canonical_u32(256);
            let prev = lane.acc.prev_value;
            builder.assert_eq(prev[0] - lane.out[0] + x0 * z0, c0.clone() * radix.clone());
            builder.assert_eq(
                (prev[1] - lane.out[1]) * AB::Expr::from_canonical_u32(16)
                    + x0 * z1.clone()
                    + x1 * z0
                    + c0,
                c1.clone() * radix,
            );
            builder.assert_eq(
                (prev[2] - lane.out[2]) * AB::Expr::from_canonical_u32(256) + x1 * z1 + c1,
                c2 * AB::Expr::from_canonical_u32(1 << 24),
            );
            builder.assert_eq(prev[3] + c2, lane.out[3]);
        }
    }
}
