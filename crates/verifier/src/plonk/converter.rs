use crate::{
    constants::{
        PLONK_CLAIMED_VALUES_COUNT, PLONK_CLAIMED_VALUES_OFFSET, PLONK_VK_PAIRING_LINES_LENGTH,
        PLONK_Z_SHIFTED_OPENING_H_OFFSET, PLONK_Z_SHIFTED_OPENING_VALUE_OFFSET,
    },
    converter::{
        be_bytes_to_fr, unchecked_compressed_x_to_g1_point, unchecked_compressed_x_to_g2_point,
        uncompressed_bytes_to_g1_point,
    },
    error::Error,
};
use alloc::vec::Vec;
use bls12_381::G1Affine as AffineG1;

use super::{
    error::PlonkError,
    kzg::{self, BatchOpeningProof, OpeningProof},
    verify::PlonkVerifyingKey,
    PlonkProof,
};

pub(crate) fn load_plonk_verifying_key_from_bytes(
    buffer: &[u8],
) -> Result<PlonkVerifyingKey, PlonkError> {
    // Verifying key for SP1 proofs have this size.
    if buffer.len() != 49200 {
        return Err(PlonkError::InvalidVerifyingKey);
    }

    // gnark's key header: a zero marker, then format version 1.
    if buffer[..16] != [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] {
        return Err(PlonkError::InvalidVerifyingKey);
    }
    let buffer = &buffer[16..];

    let size = u64::from_be_bytes([
        buffer[0], buffer[1], buffer[2], buffer[3], buffer[4], buffer[5], buffer[6], buffer[7],
    ]) as usize;
    let size_inv = be_bytes_to_fr(&buffer[8..40])?;
    let generator = be_bytes_to_fr(&buffer[40..72])?;

    let nb_public_variables = u64::from_be_bytes([
        buffer[72], buffer[73], buffer[74], buffer[75], buffer[76], buffer[77], buffer[78],
        buffer[79],
    ]) as usize;

    let coset_shift = be_bytes_to_fr(&buffer[80..112])?;
    let s0 = unchecked_compressed_x_to_g1_point(&buffer[112..160])?;
    let s1 = unchecked_compressed_x_to_g1_point(&buffer[160..208])?;
    let s2 = unchecked_compressed_x_to_g1_point(&buffer[208..256])?;
    let ql = unchecked_compressed_x_to_g1_point(&buffer[256..304])?;
    let qr = unchecked_compressed_x_to_g1_point(&buffer[304..352])?;
    let qm = unchecked_compressed_x_to_g1_point(&buffer[352..400])?;
    let qo = unchecked_compressed_x_to_g1_point(&buffer[400..448])?;
    let qk = unchecked_compressed_x_to_g1_point(&buffer[448..496])?;
    let num_qcp = u32::from_be_bytes([buffer[496], buffer[497], buffer[498], buffer[499]]);

    // Verifying key for SP1 proofs have this size.
    if num_qcp != 1 {
        return Err(PlonkError::InvalidVerifyingKey);
    }

    let mut qcp = Vec::new();
    let mut offset = 500;

    for _ in 0..num_qcp {
        let point = unchecked_compressed_x_to_g1_point(&buffer[offset..offset + 48])?;
        qcp.push(point);
        offset += 48;
    }

    let g1 = unchecked_compressed_x_to_g1_point(&buffer[offset..offset + 48])?;
    let g2_0 = unchecked_compressed_x_to_g2_point(&buffer[offset + 48..offset + 144])?;
    let g2_1 = unchecked_compressed_x_to_g2_point(&buffer[offset + 144..offset + 240])?;

    offset += 240 + PLONK_VK_PAIRING_LINES_LENGTH;

    let num_commitment_constraint_indexes = u32::from_be_bytes([
        buffer[offset],
        buffer[offset + 1],
        buffer[offset + 2],
        buffer[offset + 3],
    ]) as usize;

    // Verifying key for SP1 proofs have this size.
    if num_commitment_constraint_indexes != 1 {
        return Err(PlonkError::InvalidVerifyingKey);
    }

    let mut commitment_constraint_indexes = Vec::new();
    offset += 4;
    for _ in 0..num_commitment_constraint_indexes {
        let index = u64::from_be_bytes([
            buffer[offset],
            buffer[offset + 1],
            buffer[offset + 2],
            buffer[offset + 3],
            buffer[offset + 4],
            buffer[offset + 5],
            buffer[offset + 6],
            buffer[offset + 7],
        ]) as usize;
        commitment_constraint_indexes.push(index);
        offset += 8;
    }

    let result = PlonkVerifyingKey {
        size,
        size_inv,
        generator,
        nb_public_variables,
        kzg: kzg::KZGVerifyingKey { g2: [g2_0, g2_1], g1 },
        coset_shift,
        s: [s0, s1, s2],
        ql,
        qr,
        qm,
        qo,
        qk,
        qcp,
        commitment_constraint_indexes,
    };

    Ok(result)
}

/// See https://github.com/Consensys/gnark/blob/v0.16.5/backend/plonk/bls12-381/solidity.go
/// for how the proof is serialized.
pub(crate) fn load_plonk_proof_from_bytes(
    buffer: &[u8],
    num_bsb22_commitments: usize,
) -> Result<PlonkProof, PlonkError> {
    // Verifying key for SP1 proofs have this size.
    if num_bsb22_commitments != 1 {
        return Err(PlonkError::InvalidVerifyingKey);
    }

    if buffer.len()
        != PLONK_CLAIMED_VALUES_OFFSET
            + PLONK_CLAIMED_VALUES_COUNT * 32
            + PLONK_Z_SHIFTED_OPENING_VALUE_OFFSET
            + PLONK_Z_SHIFTED_OPENING_H_OFFSET
            + num_bsb22_commitments * 32
            + num_bsb22_commitments * 96
    {
        return Err(PlonkError::GeneralError(Error::InvalidData));
    }

    let lro0 = uncompressed_bytes_to_g1_point(&buffer[..96])?;
    let lro1 = uncompressed_bytes_to_g1_point(&buffer[96..192])?;
    let lro2 = uncompressed_bytes_to_g1_point(&buffer[192..288])?;
    let h0 = uncompressed_bytes_to_g1_point(&buffer[288..384])?;
    let h1 = uncompressed_bytes_to_g1_point(&buffer[384..480])?;
    let h2 = uncompressed_bytes_to_g1_point(&buffer[480..576])?;

    // Stores l_at_zeta, r_at_zeta, o_at_zeta, s 1_at_zeta, s2_at_zeta, bsb22_commitments
    let mut claimed_values = Vec::with_capacity(PLONK_CLAIMED_VALUES_COUNT + num_bsb22_commitments);
    let mut offset = PLONK_CLAIMED_VALUES_OFFSET;
    for _ in 0..PLONK_CLAIMED_VALUES_COUNT {
        let value = be_bytes_to_fr(&buffer[offset..offset + 32])?;
        claimed_values.push(value);
        offset += 32;
    }

    let z = uncompressed_bytes_to_g1_point(&buffer[offset..offset + 96])?;
    let z_shifted_opening_value = be_bytes_to_fr(&buffer[offset + 96..offset + 128])?;
    offset += PLONK_Z_SHIFTED_OPENING_VALUE_OFFSET;

    let batched_proof_h = uncompressed_bytes_to_g1_point(&buffer[offset..offset + 96])?;
    let z_shifted_opening_h = uncompressed_bytes_to_g1_point(&buffer[offset + 96..offset + 192])?;
    offset += PLONK_Z_SHIFTED_OPENING_H_OFFSET;

    for _ in 0..num_bsb22_commitments {
        let commitment = be_bytes_to_fr(&buffer[offset..offset + 32])?;
        claimed_values.push(commitment);
        offset += 32;
    }

    let mut bsb22_commitments = Vec::with_capacity(num_bsb22_commitments);
    for _ in 0..num_bsb22_commitments {
        let commitment = uncompressed_bytes_to_g1_point(&buffer[offset..offset + 96])?;
        bsb22_commitments.push(commitment);
        offset += 96;
    }

    let result = PlonkProof {
        lro: [lro0, lro1, lro2],
        z,
        h: [h0, h1, h2],
        bsb22_commitments,
        batched_proof: BatchOpeningProof { h: batched_proof_h, claimed_values },
        z_shifted_opening: OpeningProof {
            h: z_shifted_opening_h,
            claimed_value: z_shifted_opening_value,
        },
    };

    Ok(result)
}

pub(crate) fn g1_to_bytes(g1: &AffineG1) -> Result<Vec<u8>, PlonkError> {
    Ok(g1.to_uncompressed().to_vec())
}
