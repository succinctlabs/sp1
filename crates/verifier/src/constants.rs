pub(crate) const VK_HASH_PREFIX_LENGTH: usize = 4;
pub(crate) const GROTH16_PROOF_LENGTH: usize = 384;
pub(crate) const PLONK_CLAIMED_VALUES_COUNT: usize = 5;
pub(crate) const PLONK_CLAIMED_VALUES_OFFSET: usize = 576;
pub(crate) const PLONK_Z_SHIFTED_OPENING_VALUE_OFFSET: usize = 128;
pub(crate) const PLONK_Z_SHIFTED_OPENING_H_OFFSET: usize = 192;
/// gnark stores, for 2 points in G2, 2 pairing lines of 2 Fp2 coefficients per Miller loop step.
pub(crate) const PLONK_VK_PAIRING_LINES_LENGTH: usize = 2 * 2 * 63 * 2 * 96;
