use ark_bls12_381::{Bls12_381, Fr, G1Affine, G2Affine};
use ark_ff::PrimeField;
use ark_groth16::{Proof, VerifyingKey};
use ark_serialize::{CanonicalDeserialize, Compress, Validate};
use thiserror::Error;

use alloc::vec::Vec;

#[derive(Error, Debug)]
pub enum ArkGroth16Error {
    #[error("G1 compression error")]
    G1CompressionError,
    #[error("G2 compression error")]
    G2CompressionError,
    #[error("Invalid input")]
    InvalidInput,
}

/// Decompress a G1 point.
fn decompress_g1(g1_bytes: &[u8]) -> Result<G1Affine, ArkGroth16Error> {
    G1Affine::deserialize_with_mode(g1_bytes, Compress::Yes, Validate::No)
        .map_err(|_| ArkGroth16Error::G1CompressionError)
}

/// Decompress a G2 point.
fn decompress_g2(g2_bytes: &[u8]) -> Result<G2Affine, ArkGroth16Error> {
    G2Affine::deserialize_with_mode(g2_bytes, Compress::Yes, Validate::No)
        .map_err(|_| ArkGroth16Error::G2CompressionError)
}

// arkworks does not check that an uncompressed BLS12-381 point is on the curve.
fn checked_uncompressed_point<T: CanonicalDeserialize>(buf: &[u8]) -> Option<T> {
    let point = T::deserialize_with_mode(buf, Compress::No, Validate::No).ok()?;
    point.check().ok()?;
    Some(point)
}

/// Load a Groth16 proof from bytes in the arkworks format.
pub fn load_ark_proof_from_bytes(buffer: &[u8]) -> Result<Proof<Bls12_381>, ArkGroth16Error> {
    if buffer.len() != 384 {
        return Err(ArkGroth16Error::InvalidInput);
    }
    Ok(Proof::<Bls12_381> {
        a: checked_uncompressed_point(&buffer[..96]).ok_or(ArkGroth16Error::G1CompressionError)?,
        b: checked_uncompressed_point(&buffer[96..288])
            .ok_or(ArkGroth16Error::G2CompressionError)?,
        c: checked_uncompressed_point(&buffer[288..384])
            .ok_or(ArkGroth16Error::G1CompressionError)?,
    })
}

/// Load a Groth16 verifying key from bytes in the arkworks format.
pub fn load_ark_groth16_verifying_key_from_bytes(
    buffer: &[u8],
) -> Result<VerifyingKey<Bls12_381>, ArkGroth16Error> {
    if buffer.len() < 436 {
        return Err(ArkGroth16Error::InvalidInput);
    }
    // Note that g1_beta and g1_delta are not used in the verification process.
    let alpha_g1 = decompress_g1(&buffer[..48])?;
    let beta_g2 = decompress_g2(&buffer[96..192])?;
    let gamma_g2 = decompress_g2(&buffer[192..288])?;
    let delta_g2 = decompress_g2(&buffer[336..432])?;

    let num_k = u32::from_be_bytes([buffer[432], buffer[433], buffer[434], buffer[435]]);
    let mut k = Vec::new();
    let mut offset = 436;
    if (buffer.len() as u64) < (num_k as u64) * 48 + (offset as u64) + 4 {
        return Err(ArkGroth16Error::InvalidInput);
    }
    for _ in 0..num_k {
        let point = decompress_g1(&buffer[offset..offset + 48])?;
        k.push(point);
        offset += 48;
    }

    let num_of_array_of_public_and_commitment_committed = u32::from_be_bytes([
        buffer[offset],
        buffer[offset + 1],
        buffer[offset + 2],
        buffer[offset + 3],
    ]);
    offset += 4;

    for _ in 0..num_of_array_of_public_and_commitment_committed {
        if (buffer.len() as u64) < (offset as u64) + 4 {
            return Err(ArkGroth16Error::InvalidInput);
        }
        let num = u32::from_be_bytes([
            buffer[offset],
            buffer[offset + 1],
            buffer[offset + 2],
            buffer[offset + 3],
        ]);
        offset += 4;
        for _ in 0..num {
            offset += 4;
        }
    }

    Ok(VerifyingKey { alpha_g1, beta_g2, gamma_g2, delta_g2, gamma_abc_g1: k })
}

/// Load the public inputs from the bytes in the arkworks format.
///
/// This reads the vkey hash and the committed values digest as big endian Fr elements.
pub fn load_ark_public_inputs_from_bytes(
    vkey_hash: &[u8; 32],
    committed_values_digest: &[u8; 32],
    exit_code: &[u8; 32],
    vk_root: &[u8; 32],
    proof_nonce: &[u8; 32],
) -> [Fr; 5] {
    [
        Fr::from_be_bytes_mod_order(vkey_hash),
        Fr::from_be_bytes_mod_order(committed_values_digest),
        Fr::from_be_bytes_mod_order(exit_code),
        Fr::from_be_bytes_mod_order(vk_root),
        Fr::from_be_bytes_mod_order(proof_nonce),
    ]
}
