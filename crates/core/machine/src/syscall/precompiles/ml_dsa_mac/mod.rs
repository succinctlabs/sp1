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
    /// The lowest 16 bits of the candidate.
    lo: T,
    /// The next 7 bits of the candidate.
    hi: T,
    /// The highest bit, discarded during sampling.
    top: T,
    /// Whether the masked 23 bit candidate is less than `Q`.
    accept: T,
    /// High limb of the comparison witness.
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
    /// The memory access to read the `z`.
    z: MemoryAccessCols<T>,
    lanes: [Lane<T>; 2],
}

#[repr(C)]
struct Lane<T> {
    /// The memory access to write the output.
    acc: MemoryAccessCols<T>,
    /// The computed result of `out == prev + x * z`.
    out: Word<T>,
    /// Whether the candidate actually exists or not.
    used: T,
    /// The candidate `x`.
    x: [T; 2],
    /// The low 12 bits of `z`.
    z_lo: T,
    /// The carry used to constrain the operation `out == prev + x * z`.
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
        // Check `real`, `first`, `last` are all boolean.
        for v in [local.real, local.first, local.last] {
            builder.assert_bool(v);
        }
        // Check `first == 1 => real == 1`.
        builder.when(local.first).assert_one(local.real);
        // Check `first == 1 => idx == 0`.
        builder.when(local.first).assert_zero(local.idx);
        // Check `first == 1 => prefix == 0`.
        builder.when(local.first).assert_zero(local.prefix);
        // Check `last == 1 => idx == 31`.
        builder.when(local.last).assert_eq(local.idx, AB::Expr::from_canonical_u32(31));

        let ptr = SyscallAddrOperation::<AB::F>::eval(builder, 3848, local.ptr, local.first.into());
        // Check `ptr[0]` is a multiple of `2^12` to ensure `4096`-byte align.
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

        // Receive the syscall accordingly.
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

        // Successful start: `real = 1, first = 1, ok = 1 => active = 1`.
        // Trapped start: `real = 1, first = 1, ok = 0 => active = 0`.
        // Continuation: `real = 1, first = 0, ok = 0 => active = 1`.
        // Padding: `real = 0, first = 0, ok = 0 => active = 0`.
        let active = local.real - local.first + ok.clone();
        builder.assert_bool(active.clone());
        // Check `last == 1 => active == 1`.
        builder.when(local.last).assert_one(active.clone());

        // Check that `idx` is 5 bits, so `0 <= idx < 32`.
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            local.idx,
            AB::Expr::from_canonical_u8(5),
            AB::Expr::zero(),
            active.clone(),
        );

        // Send `(clk, ptr, true, 0, 0)` with multiplicity `ok`, so on the first row without traps.
        builder
            .send(link::<AB>(local.clk, ptr, true, AB::Expr::zero(), AB::Expr::zero(), ok), Local);
        // Receive `(clk, ptr, false, idx, prefix)` with multiplicity `real - first`.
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
        // Read the three `u64` values at `ptr + idx * 24`.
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

        // Every 48 bits contain two little-endian candidates.
        // Split the shared 16-bit limb at its byte boundary.
        let word = |i: usize| local.random[i / 4].prev_value[i % 4];
        for i in 0..4 {
            // Set two candidates per three 16-bit limbs.
            let x = &local.candidates[2 * i];
            let y = &local.candidates[2 * i + 1];
            // Check `word(3 * i + 1) == byte * 256 + x_top * 128 + x_hi`.
            let mid = word(3 * i + 1) - x.hi - x.top * AB::Expr::from_canonical_u32(128);
            let byte = mid * AB::F::from_canonical_u32(256).inverse();
            // Check `byte` is a byte.
            builder.send_byte(
                AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                byte.clone(),
                AB::Expr::from_canonical_u8(8),
                AB::Expr::zero(),
                active.clone(),
            );
            // Check `x.lo == word(3 * i)`.
            builder.assert_eq(x.lo, word(3 * i));
            // Check `y := y.lo + y.hi * 2^16 + y.top * 2^23 == byte + 256 * word(3 * i + 2)`.
            builder.assert_eq(
                y.lo,
                byte + word(3 * i + 2) * AB::Expr::from_canonical_u32(256)
                    - y.hi * AB::Expr::from_canonical_u32(1 << 16)
                    - y.top * AB::Expr::from_canonical_u32(1 << 23),
            );
        }

        for candidate in &local.candidates {
            // Check `top` is boolean.
            builder.assert_bool(candidate.top);
            // Check that `accept` is boolean.
            builder.assert_bool(candidate.accept);
            // Check that `active == 0 => accept == 0`.
            builder.when_not(active.clone()).assert_zero(candidate.accept);
            // `x - q + accept * 2^23` is in `[0, 2^23)` iff `accept = [x < q]`.
            let x = candidate.lo + candidate.hi * AB::Expr::from_canonical_u32(1 << 16);
            let diff = x.clone() - AB::Expr::from_canonical_u32(Q)
                + candidate.accept * AB::Expr::from_canonical_u32(1 << 23);
            let diff_lo = diff - candidate.diff_hi * AB::Expr::from_canonical_u32(1 << 16);
            // Check `x` is 23 bits and `diff` is also 23 bits by a 16-bit, 7-bit decomposition.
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

            // Only if `accept` is true, send `(clk, n, x)`.
            builder.send(value::<AB>(local.clk, n.clone(), x, candidate.accept.into()), Local);
            // Increment the count of accepted values.
            n = n + candidate.accept;
        }

        // Send `(clk, ptr, false, idx + 1, n)` with multiplicity `active - last`.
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

        // Write the final count at the last row.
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
        // Check `real` is boolean.
        builder.assert_bool(local.real);
        // Check `last` is boolean.
        builder.assert_bool(local.last);
        // Check `last == 1 => real == 1`.
        builder.when(local.last).assert_one(local.real);
        // Check `last == 1 => idx == 127`.
        builder.when(local.last).assert_eq(local.idx, AB::Expr::from_canonical_u32(127));
        // Check `idx` is within 7 bits, so `0 <= idx < 128`.
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            local.idx,
            AB::Expr::from_canonical_u8(7),
            AB::Expr::zero(),
            local.real,
        );
        // Receive `(clk, ptr, true, idx, 0)` with multiplicity `real`.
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
        // Send `(clk, ptr, true, idx + 1, 0)` with multiplicity `real - last`.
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
        // Read the `z` value at `ptr + idx * 8 + 768`.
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

        // For each of the two candidates, handle the memory access and accumulator updates.
        for (i, lane) in local.lanes.iter().enumerate() {
            // The index of the accepted result is `2 * idx + i`.
            let index =
                local.idx * AB::Expr::from_canonical_u32(2) + AB::Expr::from_canonical_usize(i);
            // Read and write the memory at `ptr + 8 * index + 1792`.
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

            // `used` is whether there are remaining accepted candidates.
            builder.assert_bool(lane.used);
            // Check `real == 0 => used == 0`
            builder.when_not(local.real).assert_zero(lane.used);

            // Check `used == 0 => x == 0`.
            for x in lane.x {
                builder.when_not(lane.used).assert_zero(x);
            }
            // `lane.x` has the `12`, `11` bit decomposition of `x`.
            let [x0, x1] = lane.x;
            let radix = AB::Expr::from_canonical_u32(4096);
            // Receive the value of `x` with multiplicity `used`.
            builder.receive(
                value::<AB>(local.clk, index, x0 + x1 * radix.clone(), lane.used.into()),
                Local,
            );

            // `z0` is the low 12 bits of the full `z` value.
            let z0 = lane.z_lo;
            // Form the full `z` value as `z_word`.
            let z_word = local.z.prev_value[2 * i]
                + local.z.prev_value[2 * i + 1] * AB::Expr::from_canonical_u32(1 << 16);
            // `z1 = (z_word - z_0) / 2^12` is the top 11 bits of the full `z` value.
            let z1 = (z_word - z0) * AB::F::from_canonical_u32(4096).inverse();

            // Check `x0, z0` to be 12 bits, `x1, z1` to be 11 bits.
            // Also, check `z`'s high 16-bit limb to be 7 bits to ensure that `z` is 23 bits.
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

            // Check the output limbs are all valid 16-bit limbs.
            for limb in lane.out {
                builder.send_byte(
                    AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                    limb,
                    AB::Expr::from_canonical_u8(16),
                    AB::Expr::zero(),
                    local.real,
                );
            }

            // Check `out == prev + x * z` over the integers.
            let [biased0, biased1, c2] = lane.carry;
            // Check that the first two limbs of `carry` are 13 bits each.
            for carry in [biased0, biased1] {
                builder.send_byte(
                    AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                    carry,
                    AB::Expr::from_canonical_u8(13),
                    AB::Expr::zero(),
                    local.real,
                );
            }
            // Check that `c2` is boolean.
            builder.assert_bool(c2);
            // Enforce `-16 <= c0 < 2^13 - 16` and `-256 <= c1 < 2^13 - 256` with a shift.
            let c0 = biased0 - local.real * AB::Expr::from_canonical_u32(16);
            let c1 = biased1 - local.real * AB::Expr::from_canonical_u32(256);
            let prev = lane.acc.prev_value;

            // Assert `c0 * 2^12 == prev[0] - out[0] + x0 * z0`.
            // As both LHS and RHS have absolute values at most `2^25`, this holds over integers.
            // Also, the honest value of `c0` is within the range `[-16, 2^13 - 16)`.
            builder.assert_eq(prev[0] - lane.out[0] + x0 * z0, c0.clone() * radix.clone());

            // Assert `c1 * 2^12 == c0 + x0 * z1 + x1 * z0 + 16 * (prev[1] - out[1])`.
            // As both LHS and RHS have absolute values at most `2^25`, this holds over integers.
            // Also, the honest value of `c1` is within the range `[-256, 2^13 - 256)`.
            builder.assert_eq(
                (prev[1] - lane.out[1]) * AB::Expr::from_canonical_u32(16)
                    + x0 * z1.clone()
                    + x1 * z0
                    + c0,
                c1.clone() * radix,
            );

            // Assert `c2 * 2^24 == x1 * z1 + c1 + 256 * (prev[2] - out[2])`.
            // As both LHS and RHS have absolute values at most `2^25`, this holds over integers.
            // Also, the `-2^24 < RHS < 2 * 2^24`, so `c2` is boolean in the honest case.
            builder.assert_eq(
                (prev[2] - lane.out[2]) * AB::Expr::from_canonical_u32(256) + x1 * z1 + c1,
                c2 * AB::Expr::from_canonical_u32(1 << 24),
            );

            // Check `c2 == out[3] - prev[3]`, which completes the check of `out == prev + x * z`.
            builder.assert_eq(prev[3] + c2, lane.out[3]);
        }
    }
}
