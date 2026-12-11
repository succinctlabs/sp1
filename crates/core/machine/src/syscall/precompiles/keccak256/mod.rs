mod air;
pub mod columns;
pub mod constants;
mod controller;
mod trace;

pub const STATE_SIZE: usize = 25;
pub const BITS_PER_LIMB: usize = 16;

// The permutation state is 25 u64's.  Our word size is 64 bits, so it is 25 words.
pub const STATE_NUM_WORDS: usize = STATE_SIZE;

/// The syscalls that the Keccak chips serve.
const SYSCALLS: [SyscallCode; 2] = [SyscallCode::KECCAK_PERMUTE, SyscallCode::KECCAK_PERMUTE_12];

pub struct KeccakPermuteChip;

impl KeccakPermuteChip {
    pub const fn new() -> Self {
        Self {}
    }
}

use std::marker::PhantomData;

use sp1_core_executor::SyscallCode;

use crate::TrustMode;

/// Implements the controller for the KeccakPermuteChip, which receives the syscalls and sends it to
/// the chip.
#[derive(Default)]
pub struct KeccakPermuteControlChip<M: TrustMode> {
    _marker: PhantomData<M>,
}

#[cfg(test)]
mod permute_tests {
    use std::sync::Arc;

    use sp1_core_executor::Program;
    use test_artifacts::KECCAK_PERMUTE_ELF;

    use crate::{
        io::SP1Stdin,
        utils::{self},
    };

    const KECCAK_P12_APPLIED_25_TIMES_TO_ZERO: [u64; 25] = [
        0x84EC0EDB21C043CE,
        0x8F5ECA02C556B0BF,
        0x39994CBB745CE61C,
        0x607751F87B1840F9,
        0x2E5F84E9A246B3D8,
        0x4917F787EBDBA5A7,
        0xFFCF7BF0F8636100,
        0x307FB4F6BFBC5DFB,
        0xFE4D3A5F541EFB4F,
        0x07D887AF69758394,
        0xD9163903B6D827B7,
        0x2FED6CAF16FECEB7,
        0x0CA217B45325C2C5,
        0x0F42CBBB09F86AAE,
        0x4F0F4DB3ED5E7A5A,
        0x97D724F6AE3BF6FF,
        0x5ED80906539A4F11,
        0x8DFDC52492E8022E,
        0xB544A57ED17AA62C,
        0x2A12A510D9938017,
        0x7D2361FE1CC51F0A,
        0xA5BB16D38CF432DF,
        0xB7EE80D218F6DF05,
        0xA394BA5DFAFE5C57,
        0x2180234C29F026A7,
    ];

    #[tokio::test]
    pub async fn test_keccak_permute_program_prove() {
        utils::setup_logger();
        let program = Arc::new(Program::from(&KECCAK_PERMUTE_ELF).unwrap());
        let stdin = SP1Stdin::new();
        let mut public_values = utils::run_test(program, stdin).await.unwrap();
        assert_eq!(public_values.read::<[u64; 25]>(), KECCAK_P12_APPLIED_25_TIMES_TO_ZERO);
    }
}
