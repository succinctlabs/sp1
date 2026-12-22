mod bigint;
mod bls12381;
mod bn254;
mod debug;
mod ed25519;
mod fptower;
mod halt;
mod io;
mod keccak_permute;
mod memory;
mod ml_dsa_ntt;
mod mprotect;
#[cfg(feature = "lib")]
mod poseidon2;
mod secp256k1;
mod secp256r1;
mod sha_compress;
mod sha_extend;
mod sys;
mod u256x2048_mul;
mod uint256_mul;
mod uint256_ops;
mod unconstrained;
#[cfg(feature = "verify")]
mod verify;

pub use bigint::*;
pub use bls12381::*;
pub use bn254::*;
pub use debug::*;
pub use ed25519::*;
pub use fptower::*;
pub use halt::*;
pub use io::*;
pub use keccak_permute::*;

#[cfg(target_os = "zkvm")]
pub use memory::*;

pub use ml_dsa_ntt::*;
pub use mprotect::*;
#[cfg(feature = "lib")]
pub use poseidon2::*;
pub use secp256k1::*;
pub use secp256r1::*;
pub use sha_compress::*;
pub use sha_extend::*;
pub use sys::*;
pub use u256x2048_mul::*;
pub use uint256_mul::*;
pub use uint256_ops::*;
pub use unconstrained::*;
#[cfg(feature = "verify")]
pub use verify::*;

/// These codes MUST match the codes in `core/src/runtime/syscall.rs`. There is a derived test
/// that checks that the enum is consistent with the syscalls.
///
/// Halts the program.
pub const HALT: u32 = 0x00_00_00_00;

/// Writes to a file descriptor. Currently only used for `STDOUT/STDERR`.
pub const WRITE: u32 = 0x00_00_00_02;

/// Enter an unconstrained execution block.
pub const ENTER_UNCONSTRAINED: u32 = 0x00_00_00_03;

/// Exit an unconstrained execution block.
pub const EXIT_UNCONSTRAINED: u32 = 0x00_00_00_04;

/// Executes `SHA_EXTEND`.
pub const SHA_EXTEND: u32 = 0x00_30_01_05;

/// Executes `SHA_COMPRESS`.
pub const SHA_COMPRESS: u32 = 0x00_01_01_06;

/// Executes `ED_ADD`.
pub const ED_ADD: u32 = 0x00_01_01_07;

/// Executes `ED_DECOMPRESS`.
pub const ED_DECOMPRESS: u32 = 0x00_00_01_08;

/// Executes `KECCAK_PERMUTE`.
pub const KECCAK_PERMUTE: u32 = 0x00_01_01_09;

/// Executes `SECP256K1_ADD`.
pub const SECP256K1_ADD: u32 = 0x00_01_01_0A;

/// Executes `SECP256K1_DOUBLE`.
pub const SECP256K1_DOUBLE: u32 = 0x00_00_01_0B;

/// Executes `K256_DECOMPRESS`.
pub const SECP256K1_DECOMPRESS: u32 = 0x00_00_01_0C;

/// Executes `SECP256R1_ADD`.
pub const SECP256R1_ADD: u32 = 0x00_01_01_2C;

/// Executes `SECP256R1_DOUBLE`.
pub const SECP256R1_DOUBLE: u32 = 0x00_00_01_2D;

/// Executes `SECP256R1_DECOMPRESS`.
pub const SECP256R1_DECOMPRESS: u32 = 0x00_00_01_2E;

/// Executes `U256XU2048_MUL`.
pub const U256XU2048_MUL: u32 = 0x00_01_01_2F;

/// Executes `BN254_ADD`.
pub const BN254_ADD: u32 = 0x00_01_01_0E;

/// Executes `BN254_DOUBLE`.
pub const BN254_DOUBLE: u32 = 0x00_00_01_0F;

/// Executes the `COMMIT` precompile.
pub const COMMIT: u32 = 0x00_00_00_10;

/// Executes the `COMMIT_DEFERRED_PROOFS` precompile.
pub const COMMIT_DEFERRED_PROOFS: u32 = 0x00_00_00_1A;

/// Executes the `VERIFY_SP1_PROOF` precompile.
pub const VERIFY_SP1_PROOF: u32 = 0x00_00_00_1B;

/// Executes `HINT_LEN`.
pub const HINT_LEN: u32 = 0x00_00_00_F0;

/// Executes `HINT_READ`.
pub const HINT_READ: u32 = 0x00_00_00_F1;

/// Executes `BLS12381_DECOMPRESS`.
pub const BLS12381_DECOMPRESS: u32 = 0x00_00_01_1C;

/// Executes the `UINT256_MUL` precompile.
pub const UINT256_MUL: u32 = 0x00_01_01_1D;

/// Executes the `BLS12381_ADD` precompile.
pub const BLS12381_ADD: u32 = 0x00_01_01_1E;

/// Executes the `BLS12381_DOUBLE` precompile.
pub const BLS12381_DOUBLE: u32 = 0x00_00_01_1F;

/// Executes the `BLS12381_FP_ADD` precompile.
pub const BLS12381_FP_ADD: u32 = 0x00_01_01_20;

/// Executes the `BLS12381_FP_SUB` precompile.
pub const BLS12381_FP_SUB: u32 = 0x00_01_01_21;

/// Executes the `BLS12381_FP_MUL` precompile.
pub const BLS12381_FP_MUL: u32 = 0x00_01_01_22;

/// Executes the `BLS12381_FP2_ADD` precompile.
pub const BLS12381_FP2_ADD: u32 = 0x00_01_01_23;

/// Executes the `BLS12381_FP2_SUB` precompile.
pub const BLS12381_FP2_SUB: u32 = 0x00_01_01_24;

/// Executes the `BLS12381_FP2_MUL` precompile.
pub const BLS12381_FP2_MUL: u32 = 0x00_01_01_25;

/// Executes the `BN254_FP_ADD` precompile.
pub const BN254_FP_ADD: u32 = 0x00_01_01_26;

/// Executes the `BN254_FP_SUB` precompile.
pub const BN254_FP_SUB: u32 = 0x00_01_01_27;

/// Executes the `BN254_FP_MUL` precompile.
pub const BN254_FP_MUL: u32 = 0x00_01_01_28;

/// Executes the `BN254_FP2_ADD` precompile.
pub const BN254_FP2_ADD: u32 = 0x00_01_01_29;

/// Executes the `BN254_FP2_SUB` precompile.
pub const BN254_FP2_SUB: u32 = 0x00_01_01_2A;

/// Executes the `BN254_FP2_MUL` precompile.
pub const BN254_FP2_MUL: u32 = 0x00_01_01_2B;

/// Executes the `UINT256_ADD_CARRY` precompile.
pub const UINT256_ADD_CARRY: u32 = 0x00_01_01_30;

/// Executes the `UINT256_MUL_CARRY` precompile.
pub const UINT256_MUL_CARRY: u32 = 0x00_01_01_31;

/// Executes the `MPROTECT` syscall.
#[allow(clippy::mistyped_literal_suffixes)]
pub const MPROTECT: u32 = 0x00_00_01_32;

/// Executes the `POSEIDON2` permutation syscall.
pub const POSEIDON2: u32 = 0x00_00_01_33;

/// Executes an ML-DSA forward or inverse NTT.
pub const ML_DSA_NTT: u32 = 0x00_00_01_3A;

/// Executes a fused ML-DSA sample and multiply-accumulate.
pub const ML_DSA_MAC: u32 = 0x00_00_01_37;

/// Executes the `SIG_RETURN` syscall.
#[allow(clippy::mistyped_literal_suffixes)]
pub const SIG_RETURN: u32 = 0x00_00_01_34;

/// Executes the `HINT_MPROTECT_FLUSH` syscall.
pub const HINT_MPROTECT_FLUSH: u32 = 0x00_00_00_35;

/// Executes `KECCAK_PERMUTE_12`.
pub const KECCAK_PERMUTE_12: u32 = 0x00_00_01_36;

/// Executes the `DUMP_ELF` syscall.
pub const DUMP_ELF: u32 = 0x00_00_00_40;

/// Executes the `INSERT_PROFILER_SYMBOLS` syscall.
pub const INSERT_PROFILER_SYMBOLS: u32 = 0x00_00_00_41;

/// Executes the `DELETE_PROFILER_SYMBOLS` syscall.
pub const DELETE_PROFILER_SYMBOLS: u32 = 0x00_00_00_42;
