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
const BIAS0: u32 = 0x3000;
const BIAS1: u32 = 0x400;

#[derive(AlignedBorrow)]
#[repr(C)]
struct MlDsaNttCols<T> {
    /// Whether the row is a real row or a padding row.
    real: T,
    /// The clk of the NTT operation.
    clk: [T; 2],
    /// The node number of the NTT tree.
    k: T,
    /// The index of the array corresponding to the twiddle operations.
    j: T,
    /// A quarter of the length of the sub-NTT array.
    len: T,
    /// The base-2 logarithm of `len`.
    log_len: T,
    /// Two inputs in plain form.
    x: [T; 2],
    /// Two inputs in decomposed form.
    y: [[T; 2]; 2],
    /// The three roots in decomposed form.
    z: [[T; 2]; 3],
    /// Four butterfly gates.
    gates: [Butterfly<T>; 4],
}

#[repr(C)]
struct Butterfly<T> {
    /// Computed result of `x + y * twiddle (mod q)`.
    u: [T; 2],
    /// Computed result of `x - y * twiddle (mod q)`.
    v: [T; 2],
    /// The quotient of the operation.
    quotient: [T; 2],
    /// The carry result of the operation.
    carry: [T; 2],
    /// The integer value of `(u + v - 2 * x) / q`.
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
        // Check `real` is boolean.
        builder.assert_bool(local.real);

        let join = |limbs: [AB::Var; 2]| limbs[0] + limbs[1] * AB::Expr::from_canonical_u32(B);
        // Check that `y` limbs are in correct decomposed form with `14`, `9` bits each.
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

        // Check that `0 <= j < 2^log_len`, and `0 <= log_len <= 16`
        builder.send_byte(
            AB::Expr::from_canonical_u32(ByteOpcode::Range as u32),
            local.j,
            local.log_len,
            AB::Expr::zero(),
            real.clone(),
        );

        // Fuse two levels of the binary transform tree.
        // `len` is a quarter of this node's polynomial.
        // Here, the first root is used twice for the two twiddle operations at the top.
        let twice = local.k + local.k;
        for (i, (k, len, log_len, mult)) in [
            // (k, 2 * len, log_len + 1, 2 * real)
            (
                local.k.into(),
                local.len + local.len,
                local.log_len + AB::Expr::one(),
                local.real + local.real,
            ),
            // (2 * k, len, log_len, real)
            (twice.clone(), local.len.into(), local.log_len.into(), real.clone()),
            // (2 * k + 1, len, log_len, real)
            (twice + AB::Expr::one(), local.len.into(), local.log_len.into(), real.clone()),
        ]
        .into_iter()
        .enumerate()
        {
            // Receive the root information into `local.z` accordingly.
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
            // Receive the value information at `j, j + len, j + 2 * len, j + 3 * len`.
            builder.receive(
                wire(
                    local.k.into(),
                    local.j + local.len * AB::Expr::from_canonical_usize(i),
                    value,
                ),
                InteractionScope::Local,
            );
        }

        // Compute the butterfly gates.
        let [left, right, even, odd] = &local.gates;
        // `z[0]` is used to butterfly `x[0]` at `j` and `y[0]` at `j + 2 * len`.
        eval_gate(left, builder, real.clone(), local.x[0].into(), local.y[0], local.z[0]);
        // `z[0]` is used to butterfly `x[1]` at `j + len` and `y[1]` at `j + 3 * len`.
        eval_gate(right, builder, real.clone(), local.x[1].into(), local.y[1], local.z[0]);
        // `z[1]` is used to butterfly `left.u` at `j` and `right.u` at `j + len`.
        eval_gate(even, builder, real.clone(), join(left.u), right.u, local.z[1]);
        // `z[2]` is used to butterfly `left.v` at `j + 2 * len` and `right.v` at `j + 3 * len`.
        eval_gate(odd, builder, real.clone(), join(left.v), right.v, local.z[2]);
        // Send results at nodes `4 * k`, `4 * k + 1`, `4 * k + 2`, `4 * k + 3` at index `j`.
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

/// Compute the butterfly operation.
/// Here, `y`, `z` are in `14`, `9` bit decomposed form, and `real` is boolean.
/// `x` is also a 23-bit value. The output must be in `14`, `9` bit decomposed form.
fn eval_gate<AB: SP1CoreAirBuilder>(
    gate: &Butterfly<AB::Var>,
    builder: &mut AB,
    real: AB::Expr,
    x: AB::Expr,
    y: [AB::Var; 2],
    z: [AB::Var; 2],
) {
    let join = |limbs: [AB::Var; 2]| limbs[0] + limbs[1] * AB::Expr::from_canonical_u32(B);
    // Check that `quotient`, `u`, `v` are in `14`, `9` bit decomposed form.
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

    // Check that the `carry` are in `15`, `12` bits.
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
    let [y0, y1] = y;
    let [z0, z1] = z;
    let [d0, d1] = gate.quotient;
    let c0 = gate.carry[0] - real.clone() * AB::Expr::from_canonical_u32(BIAS0);
    let c1 = gate.carry[1] - real * AB::Expr::from_canonical_u32(BIAS1);
    // Check `u + d * q = x + y * z` and `u + v = 2 * x + wrap * q`.
    // Expand to `u + (d0 + d1 * B)(q0 + q1 * B) = x + (y0 + y1 * B)(z0 + z1 * B)`
    // Set `c0 = (y0 * z0 + x - u - d0 * q0) / B`.
    // LHS has maximum absolute value of at most `2^28 + 2^23`.
    // RHS has maximum absolute value of at most `2^15 * 2^14 = 2^29`.
    // For `LHS == RHS` over KoalaBear, they have to be equal as integers.
    // Also, the honest `c0` value is within `[-BIAS0, 2^15 - BIAS0)`.
    builder.assert_eq(
        y0 * z0 + x.clone() - u.clone() - d0 * AB::Expr::from_canonical_u32(Q % B),
        c0.clone() * AB::Expr::from_canonical_u32(B),
    );
    // Set `c1 = (y0 * z1 + y1 * z0 + c0 - d0 * q1 - d1 * q0) / B`.
    // LHS has maximum absolute value of at most `2^29` (much lower, in fact).
    // RHS has maximum absolute value of at most `2^26`.
    // For `LHS == RHS` over KoalaBear, they have to be equal as integers.
    // Also, the honest `c1` value is within `[-BIAS1, 2^12 - BIAS1)`.
    builder.assert_eq(
        y0 * z1 + y1 * z0 + c0
            - d0 * AB::Expr::from_canonical_u32(Q / B)
            - d1 * AB::Expr::from_canonical_u32(Q % B),
        c1.clone() * AB::Expr::from_canonical_u32(B),
    );
    // Check `c1 == d1 * q1 - y1 * z1`, which completes the `u + d * q == x + y * z` check.
    builder.assert_eq(y1 * z1 + c1, d1 * AB::Expr::from_canonical_u32(Q / B));
    // Check `wrap \in [-1, 0, 1]`.
    builder.assert_zero(gate.wrap * (gate.wrap - AB::Expr::one()) * (gate.wrap + AB::Expr::one()));
    // Check `u + v == 2 * x + wrap * q`. No KoalaBear overflows are possible here.
    builder.assert_eq(u + v, x.clone() + x + gate.wrap * AB::Expr::from_canonical_u32(Q));
}
