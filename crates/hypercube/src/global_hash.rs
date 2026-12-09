//! Input encoding and rate extraction for the Global hash.
use crate::{
    air::SP1AirBuilder, global_curve_constants::GLOBAL_EXT_DEGREE, operations::poseidon2::width24,
};
use slop_air::AirBuilder;
use slop_algebra::{AbstractField, PrimeField32};

pub use width24::{
    permute, GlobalHashOperation, GlobalHashOutputs, GlobalHashState, GLOBAL_HASH_PERMUTATIONS,
    GLOBAL_HASH_WIDTH,
};

/// Number of field elements in the sponge rate.
pub const GLOBAL_HASH_RATE: usize = 16;
/// Domain tag stored in the capacity to identify Global hashes.
pub const GLOBAL_HASH_DOMAIN: u32 = 0x474c4f42;
/// Encode the fixed eight-field message and retry offset.
pub fn input<F: AbstractField>(message: [F; 8], offset: F) -> GlobalHashState<F> {
    let mut state = core::array::from_fn(|_| F::zero());
    for (entry, value) in state.iter_mut().zip(message) {
        *entry = value;
    }
    state[7] = state[7].clone() + F::from_canonical_u32(1 << 16) * offset;
    state[GLOBAL_HASH_RATE] = F::from_canonical_u32(GLOBAL_HASH_DOMAIN);
    state
}

/// Extract the field elements used for the curve's x-coordinate.
pub fn rate_output<F: Copy>(states: &GlobalHashOutputs<F>) -> [F; GLOBAL_EXT_DEGREE] {
    const {
        assert!(GLOBAL_EXT_DEGREE <= GLOBAL_HASH_RATE);
    }
    core::array::from_fn(|i| states[0][i])
}

impl<F: PrimeField32> GlobalHashOperation<F> {
    /// Valid permutation witnesses for padded rows.
    #[must_use]
    pub fn dummy() -> Self {
        let state = input([F::zero(); 8], F::zero());
        Self::populate(state, permute(state))
    }
}

impl<T: Copy> GlobalHashOperation<T> {
    /// Read the hash output used for the curve's x-coordinate.
    pub fn output(&self) -> [T; GLOBAL_EXT_DEGREE] {
        rate_output(&[self.output_state])
    }
}

/// Bind the encoded input and constrain the permutation.
pub fn eval<AB: SP1AirBuilder + slop_air::PairBuilder>(
    builder: &mut AB,
    cols: &GlobalHashOperation<AB::Var>,
    input: GlobalHashState<AB::Expr>,
    is_real: AB::Var,
) {
    for (actual, expected) in cols.external_rounds_state[0].iter().zip(input) {
        builder.when(is_real).assert_eq(*actual, expected);
    }
    width24::eval(builder, cols);
}
