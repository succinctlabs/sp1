//! This crate provides verifiers for SP1 proofs in a `no_std` environment.
//!
//! Groth16 and Plonk verification are always available. Compressed proof types and verification
//! require the default `full` feature.

#![cfg_attr(not(any(feature = "std", test)), no_std)]
extern crate alloc;

use lazy_static::lazy_static;

lazy_static! {
    /// The PLONK verifying key for this SP1 version.
    pub static ref PLONK_VK_BYTES: &'static [u8] = include_bytes!("../vk-artifacts/plonk_vk.bin");
}

lazy_static! {
    /// The Groth16 verifying key for this SP1 version.
    pub static ref GROTH16_VK_BYTES: &'static [u8] = include_bytes!("../vk-artifacts/groth16_vk.bin");
}

lazy_static! {
    /// The VK merkle tree root as 32 bytes (big-endian bn254 representation).
    /// Precomputed from the recursion verifying key data for this SP1 version.
    pub static ref VK_ROOT_BYTES: [u8; 32] = [
        0x00, 0x99, 0x47, 0xc7, 0x32, 0xbe, 0xe5, 0x99, 0x79, 0xe0, 0x65, 0x2d, 0xd2, 0x29,
        0xec, 0x19, 0x25, 0xc3, 0x1a, 0x92, 0x97, 0x89, 0xf9, 0x70, 0x5d, 0xa2, 0xb4, 0x8b,
        0xe9, 0x40, 0x92, 0x0e,
    ];
}

#[cfg(feature = "full")]
mod recursion_vks;
#[cfg(feature = "full")]
pub use recursion_vks::VerifierRecursionVks;

#[cfg(feature = "full")]
pub mod compressed;

mod constants;
pub mod converter;
mod error;
#[cfg(feature = "full")]
mod proof;

mod utils;
pub use utils::*;

pub use groth16::{error::Groth16Error, Groth16Verifier};
#[cfg(feature = "full")]
pub use proof::*;
mod groth16;

#[cfg(feature = "ark")]
pub use groth16::ark_converter::*;

pub use plonk::{error::PlonkError, PlonkVerifier};
mod plonk;

#[cfg(all(test, feature = "full"))]
mod tests;
