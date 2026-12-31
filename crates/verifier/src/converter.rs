use bls12_381::{G1Affine as AffineG1, G2Affine as AffineG2, Scalar as Fr};

use crate::error::Error;

/// Converts a compressed G1 point to an AffineG1 point, without a subgroup check.
pub fn unchecked_compressed_x_to_g1_point(buf: &[u8]) -> Result<AffineG1, Error> {
    let bytes = buf.try_into().map_err(|_| Error::InvalidXLength)?;
    Option::from(AffineG1::from_compressed_unchecked(bytes)).ok_or(Error::InvalidPoint)
}

/// Converts an uncompressed G1 point to an AffineG1 point in the subgroup.
pub fn uncompressed_bytes_to_g1_point(buf: &[u8]) -> Result<AffineG1, Error> {
    let bytes = buf.try_into().map_err(|_| Error::InvalidXLength)?;
    Option::from(AffineG1::from_uncompressed(bytes)).ok_or(Error::InvalidPoint)
}

/// Converts a compressed G2 point to an AffineG2 point, without a subgroup check.
pub fn unchecked_compressed_x_to_g2_point(buf: &[u8]) -> Result<AffineG2, Error> {
    let bytes = buf.try_into().map_err(|_| Error::InvalidXLength)?;
    Option::from(AffineG2::from_compressed_unchecked(bytes)).ok_or(Error::InvalidPoint)
}

/// Converts an uncompressed G2 point to an AffineG2 point in the subgroup.
pub fn uncompressed_bytes_to_g2_point(buf: &[u8]) -> Result<AffineG2, Error> {
    let bytes = buf.try_into().map_err(|_| Error::InvalidXLength)?;
    Option::from(AffineG2::from_uncompressed(bytes)).ok_or(Error::InvalidPoint)
}

pub(crate) fn be_bytes_to_fr(buf: &[u8]) -> Result<Fr, Error> {
    let mut bytes: [u8; 32] = buf.try_into().map_err(|_| Error::InvalidXLength)?;
    bytes.reverse();
    Option::from(Fr::from_bytes(&bytes)).ok_or(Error::InvalidData)
}

pub(crate) fn be_bytes_to_fr_mod_order(buf: &[u8]) -> Result<Fr, Error> {
    let mut wide = [0u8; 64];
    let le = wide.get_mut(..buf.len()).ok_or(Error::FailedToGetFrFromRandomBytes)?;
    le.copy_from_slice(buf);
    le.reverse();
    Ok(Fr::from_bytes_wide(&wide))
}

pub(crate) fn fr_to_be_bytes(x: &Fr) -> [u8; 32] {
    let mut bytes = x.to_bytes();
    bytes.reverse();
    bytes
}
