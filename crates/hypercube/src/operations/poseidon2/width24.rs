//! Width-24 Poseidon2 using the Plonky3 0.7.0 `KoalaBear` parameters.
use crate::air::SP1AirBuilder;
use slop_algebra::{AbstractField, PrimeField32};
use sp1_derive::AlignedBorrow;

#[path = "width24_constants.rs"]
mod constants;
use constants::{DIAGONAL, EXTERNAL, INTERNAL};

/// Number of field elements in the permutation state.
pub const GLOBAL_HASH_WIDTH: usize = 24;
/// Number of permutations used by the Global hash.
pub const GLOBAL_HASH_PERMUTATIONS: usize = 1;
/// State of the width-24 permutation.
pub type GlobalHashState<F> = [F; GLOBAL_HASH_WIDTH];
/// Permutation output retained for witness generation.
pub type GlobalHashOutputs<F> = [GlobalHashState<F>; GLOBAL_HASH_PERMUTATIONS];

fn external_layer<F: AbstractField>(state: &mut GlobalHashState<F>) {
    for block in state.as_chunks_mut::<4>().0 {
        crate::operations::poseidon2::air::apply_m_4_mut(block);
    }
    let sums: [F; 4] = core::array::from_fn(|k| {
        (0..GLOBAL_HASH_WIDTH).step_by(4).map(|j| state[j + k].clone()).sum()
    });
    for (i, x) in state.iter_mut().enumerate() {
        *x = x.clone() + sums[i % 4].clone();
    }
}

fn internal_layer<F: AbstractField>(state: &mut GlobalHashState<F>) {
    let sum: F = state.iter().cloned().sum();
    for (x, d) in state.iter_mut().zip(DIAGONAL) {
        *x = sum.clone() + x.clone() * F::from_canonical_u32(d);
    }
}

fn external_round<F: AbstractField>(state: &mut GlobalHashState<F>, r: usize) {
    if r == 0 {
        external_layer(state);
    }
    for (x, c) in state.iter_mut().zip(EXTERNAL[r]) {
        *x = (x.clone() + F::from_canonical_u32(c)).cube();
    }
    external_layer(state);
}

fn internal_round<F: AbstractField>(state: &mut GlobalHashState<F>, r: usize) {
    state[0] = (state[0].clone() + F::from_canonical_u32(INTERNAL[r])).cube();
    internal_layer(state);
}

/// Evaluate the width-24 permutation.
pub fn permute<F: PrimeField32>(mut state: GlobalHashState<F>) -> GlobalHashOutputs<F> {
    for r in 0..4 {
        external_round(&mut state, r);
    }
    for r in 0..23 {
        internal_round(&mut state, r);
    }
    for r in 4..8 {
        external_round(&mut state, r);
    }
    [state]
}

/// Columns for the width-24 Poseidon2 permutation.
#[derive(AlignedBorrow, Clone, Copy)]
#[repr(C)]
pub struct GlobalHashOperation<T: Copy> {
    /// State before each full round.
    pub external_rounds_state: [[T; GLOBAL_HASH_WIDTH]; 8],
    /// State before the partial rounds.
    pub internal_rounds_state: [T; GLOBAL_HASH_WIDTH],
    /// First state element after each partial round except the last.
    pub internal_rounds_s0: [T; 22],
    /// State after the final round.
    pub output_state: [T; GLOBAL_HASH_WIDTH],
}

impl<F: PrimeField32> GlobalHashOperation<F> {
    /// Populate the trace and check the expected output.
    pub fn populate(mut state: GlobalHashState<F>, outputs: GlobalHashOutputs<F>) -> Self {
        let mut cols = Self {
            external_rounds_state: [[F::zero(); GLOBAL_HASH_WIDTH]; 8],
            internal_rounds_state: [F::zero(); GLOBAL_HASH_WIDTH],
            internal_rounds_s0: [F::zero(); 22],
            output_state: [F::zero(); GLOBAL_HASH_WIDTH],
        };
        for r in 0..4 {
            cols.external_rounds_state[r] = state;
            external_round(&mut state, r);
        }
        cols.internal_rounds_state = state;
        for r in 0..23 {
            internal_round(&mut state, r);
            if r < 22 {
                cols.internal_rounds_s0[r] = state[0];
            }
        }
        for r in 4..8 {
            cols.external_rounds_state[r] = state;
            external_round(&mut state, r);
        }
        assert_eq!(state, outputs[0]);
        cols.output_state = state;
        cols
    }
}

/// Constrain every round of the permutation.
pub fn eval<AB: SP1AirBuilder + slop_air::PairBuilder>(
    builder: &mut AB,
    cols: &GlobalHashOperation<AB::Var>,
) {
    for r in 0..8 {
        let mut state = cols.external_rounds_state[r].map(Into::into);
        external_round(&mut state, r);
        let next = if r == 3 {
            &cols.internal_rounds_state
        } else if r == 7 {
            &cols.output_state
        } else {
            &cols.external_rounds_state[r + 1]
        };
        for (actual, expected) in next.iter().zip(state) {
            builder.assert_eq(*actual, expected);
        }
    }
    let mut state: GlobalHashState<AB::Expr> = cols.internal_rounds_state.map(Into::into);
    for r in 0..23 {
        // Load the previous witness before cubing to keep the constraint degree at three.
        if r > 0 {
            state[0] = cols.internal_rounds_s0[r - 1].into();
        }
        internal_round(&mut state, r);
        if r < 22 {
            builder.assert_eq(cols.internal_rounds_s0[r], state[0].clone());
        }
    }
    for (actual, expected) in cols.external_rounds_state[4].iter().zip(state) {
        builder.assert_eq(*actual, expected);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sp1_primitives::SP1Field;

    #[test]
    fn plonky3_width24_known_answer() {
        let state = constants::TEST_INPUT.map(SP1Field::from_canonical_u32);
        let output = constants::TEST_OUTPUT.map(SP1Field::from_canonical_u32);
        assert_eq!(permute(state), [output]);
        let cols = GlobalHashOperation::populate(state, [output]);
        assert_eq!(crate::debug::test_constraints(|b| eval(b, &cols)), [] as [usize; 0]);
    }
}
