use alloc::vec::Vec;

use crate::{
    constants::GROTH16_PROOF_LENGTH,
    converter::{
        unchecked_compressed_x_to_g1_point, unchecked_compressed_x_to_g2_point,
        uncompressed_bytes_to_g1_point, uncompressed_bytes_to_g2_point,
    },
    error::Error,
    groth16::{Groth16G1, Groth16G2, Groth16Proof, Groth16VerifyingKey},
};

use super::error::Groth16Error;

/// Load the Groth16 proof from the given byte slice.
///
/// The byte slice is represented as 2 uncompressed g1 points, and one uncompressed g2 point,
/// as outputted from Gnark.
pub(crate) fn load_groth16_proof_from_bytes(buffer: &[u8]) -> Result<Groth16Proof, Groth16Error> {
    if buffer.len() != GROTH16_PROOF_LENGTH {
        return Err(Groth16Error::GeneralError(Error::InvalidData));
    }

    let ar = uncompressed_bytes_to_g1_point(&buffer[..96])?;
    let bs = uncompressed_bytes_to_g2_point(&buffer[96..288])?;
    let krs = uncompressed_bytes_to_g1_point(&buffer[288..384])?;

    Ok(Groth16Proof { ar, bs, krs })
}

/// Load the Groth16 verification key from the given byte slice.
///
/// The gnark verification key includes a lot of extraneous information. We only extract the
/// necessary elements to verify a proof.
pub(crate) fn load_groth16_verifying_key_from_bytes(
    buffer: &[u8],
) -> Result<Groth16VerifyingKey, Groth16Error> {
    if buffer.len() < 436 {
        return Err(Groth16Error::GeneralError(Error::InvalidData));
    }
    // We don't need to check each compressed point because the Groth16 vkey is a public constant
    // that doesn't usually change. The party using the Groth16 vkey will usually clearly know
    // how the vkey was generated.
    let g1_alpha = unchecked_compressed_x_to_g1_point(&buffer[..48])?;
    let g2_beta = unchecked_compressed_x_to_g2_point(&buffer[96..192])?;
    let g2_gamma = unchecked_compressed_x_to_g2_point(&buffer[192..288])?;
    let g2_delta = unchecked_compressed_x_to_g2_point(&buffer[336..432])?;

    let num_k = u32::from_be_bytes([buffer[432], buffer[433], buffer[434], buffer[435]]);
    let mut k = Vec::new();
    let mut offset = 436;
    if (buffer.len() as u64) < (num_k as u64) * 48 + (offset as u64) {
        return Err(Groth16Error::GeneralError(Error::InvalidData));
    }
    for _ in 0..num_k {
        let point = unchecked_compressed_x_to_g1_point(&buffer[offset..offset + 48])?;
        k.push(point);
        offset += 48;
    }

    Ok(Groth16VerifyingKey {
        g1: Groth16G1 { alpha: g1_alpha, k },
        g2: Groth16G2 { beta: -g2_beta, gamma: g2_gamma, delta: g2_delta },
    })
}
