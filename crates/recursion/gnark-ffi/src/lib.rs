mod koalabear;

pub mod ffi;
pub mod groth16_bls12_381;
pub mod plonk_bls12_381;
pub mod proof;
pub mod witness;

pub use groth16_bls12_381::*;
pub use plonk_bls12_381::*;
pub use proof::*;
pub use witness::*;

/// The global version for all components of SP1.
///
/// This string should be updated whenever any step in verifying an SP1 proof changes, including
/// core, recursion, and plonk. This string is used to download SP1 artifacts and the gnark
/// docker image.
const SP1_CIRCUIT_VERSION: &str = include_str!("../assets/SP1_CIRCUIT_VERSION");
