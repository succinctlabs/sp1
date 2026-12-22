mod controller;
mod trace;

use crate::air::SP1CoreAirBuilder;
pub use controller::MlDsaNttControlChip;
use slop_air::{Air, BaseAir};
use slop_algebra::AbstractField;
use slop_matrix::Matrix;
use sp1_core_executor::{events::ML_DSA_Q as Q, ByteOpcode};
use sp1_derive::AlignedBorrow;
use sp1_hypercube::{
    air::{AirInteraction, InteractionScope},
    InteractionKind,
};
use std::borrow::Borrow;

pub struct MlDsaNttChip;

// Base 2^14 keeps even the low-limb product well below the KoalaBear modulus.
const B: u32 = 1 << 14;
const BIAS0: u32 = 12_288;
const BIAS1: u32 = 1024;

#[derive(AlignedBorrow)]
#[repr(C)]
struct MlDsaNttCols<T> {
    real: T,
    clk: [T; 2],
    k: T,
    j: T,
    len: T,
    log_len: T,
    x: [T; 2],
    y: [[T; 2]; 2],
    z: [[T; 2]; 3],
    gates: [Butterfly<T>; 4],
}

#[repr(C)]
struct Butterfly<T> {
    u: [T; 2],
    v: [T; 2],
    quotient: [T; 2],
    carry: [T; 2],
    wrap: T,
}

impl<F> BaseAir<F> for MlDsaNttChip {
    fn width(&self) -> usize {
        size_of::<MlDsaNttCols<u8>>()
    }
}

fn coefficient<AB: SP1CoreAirBuilder>(
    clk: [AB::Var; 2],
    k: AB::Expr,
    j: AB::Expr,
    value: AB::Expr,
    real: AB::Expr,
) -> AirInteraction<AB::Expr> {
    AirInteraction::new(
        vec![clk[0].into(), clk[1].into(), k, j, value],
        real,
        InteractionKind::NttCoefficient,
    )
}

impl<AB: SP1CoreAirBuilder> Air<AB> for MlDsaNttChip {
    fn eval(&self, builder: &mut AB) {
        let main = builder.main();
        let local = main.row_slice(0);
        let local: &MlDsaNttCols<AB::Var> = (*local).borrow();
        let real: AB::Expr = local.real.into();
        builder.assert_bool(local.real);
        let join = |limbs: [AB::Var; 2]| limbs[0] + limbs[1] * AB::Expr::from_canonical_u32(B);
        for limbs in &local.y {
            for (value, bits) in [(limbs[0], 14), (limbs[1], 9)] {
                builder.send_byte(
                    AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                    value,
                    AB::Expr::from_canonical_u8(bits),
                    AB::Expr::zero(),
                    real.clone(),
                );
            }
        }
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            local.j,
            local.log_len,
            AB::Expr::zero(),
            real.clone(),
        );

        // Fuse two levels of the binary transform tree. len is a quarter
        // of this node's polynomial. The first root is used twice.
        let twice = local.k + local.k;
        for (i, (k, len, log_len, mult)) in [
            (
                local.k.into(),
                local.len + local.len,
                local.log_len + AB::Expr::one(),
                local.real + local.real,
            ),
            (twice.clone(), local.len.into(), local.log_len.into(), real.clone()),
            (twice + AB::Expr::one(), local.len.into(), local.log_len.into(), real.clone()),
        ]
        .into_iter()
        .enumerate()
        {
            builder.receive(
                AirInteraction::new(
                    vec![k, len, log_len, local.z[i][0].into(), local.z[i][1].into()],
                    mult,
                    InteractionKind::NttTwiddle,
                ),
                InteractionScope::Local,
            );
        }
        let wire = |k, j, val| coefficient::<AB>(local.clk, k, j, val, real.clone());
        for (i, value) in [local.x[0].into(), local.x[1].into(), join(local.y[0]), join(local.y[1])]
            .into_iter()
            .enumerate()
        {
            builder.receive(
                wire(
                    local.k.into(),
                    local.j + local.len * AB::Expr::from_canonical_usize(i),
                    value,
                ),
                InteractionScope::Local,
            );
        }
        let [left, right, even, odd] = &local.gates;
        eval_gate(left, builder, real.clone(), local.x[0].into(), local.y[0], local.z[0]);
        eval_gate(right, builder, real.clone(), local.x[1].into(), local.y[1], local.z[0]);
        eval_gate(even, builder, real.clone(), join(left.u), right.u, local.z[1]);
        eval_gate(odd, builder, real.clone(), join(left.v), right.v, local.z[2]);
        for (i, value) in [even.u, even.v, odd.u, odd.v].into_iter().enumerate() {
            builder.send(
                wire(
                    local.k * AB::Expr::from_canonical_u32(4) + AB::Expr::from_canonical_usize(i),
                    local.j.into(),
                    join(value),
                ),
                InteractionScope::Local,
            );
        }
    }
}

fn eval_gate<AB: SP1CoreAirBuilder>(
    gate: &Butterfly<AB::Var>,
    builder: &mut AB,
    real: AB::Expr,
    x: AB::Expr,
    y: [AB::Var; 2],
    z: [AB::Var; 2],
) {
    let join = |limbs: [AB::Var; 2]| limbs[0] + limbs[1] * AB::Expr::from_canonical_u32(B);
    for limbs in [gate.quotient, gate.u, gate.v] {
        for (value, bits) in [(limbs[0], 14), (limbs[1], 9)] {
            builder.send_byte(
                AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
                value,
                AB::Expr::from_canonical_u8(bits),
                AB::Expr::zero(),
                real.clone(),
            );
        }
    }
    for (value, bits) in [(gate.carry[0], 15), (gate.carry[1], 12)] {
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            value,
            AB::Expr::from_canonical_u8(bits),
            AB::Expr::zero(),
            real.clone(),
        );
    }
    let u = join(gate.u);
    let v = join(gate.v);
    // x + yz = u + quotient*q over the integers. x is 23-bit by induction
    // from the memory inputs and the range checks on u and v. The three
    // residuals have magnitude < 2^30, 2^27 and 2^20 respectively.
    let [y0, y1] = y;
    let [z0, z1] = z;
    let [d0, d1] = gate.quotient;
    let c0 = gate.carry[0] - real.clone() * AB::Expr::from_canonical_u32(BIAS0);
    let c1 = gate.carry[1] - real * AB::Expr::from_canonical_u32(BIAS1);
    builder.assert_eq(
        y0 * z0 + x.clone() - u.clone() - d0 * AB::Expr::from_canonical_u32(Q % B),
        c0.clone() * AB::Expr::from_canonical_u32(B),
    );
    builder.assert_eq(
        y0 * z1 + y1 * z0 + c0
            - d0 * AB::Expr::from_canonical_u32(Q / B)
            - d1 * AB::Expr::from_canonical_u32(Q % B),
        c1.clone() * AB::Expr::from_canonical_u32(B),
    );
    builder.assert_eq(y1 * z1 + c1, d1 * AB::Expr::from_canonical_u32(Q / B));
    // v = x - yz mod q. Internal representatives need only be 23 bits.
    builder.assert_zero(gate.wrap * (gate.wrap - AB::Expr::one()) * (gate.wrap + AB::Expr::one()));
    builder.assert_eq(u + v, x.clone() + x + gate.wrap * AB::Expr::from_canonical_u32(Q));
}
