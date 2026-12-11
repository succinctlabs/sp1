#![no_main]
sp1_zkvm::entrypoint!(main);

use sp1_zkvm::syscalls::{syscall_keccak_permute, syscall_keccak_permute_12};

pub fn main() {
    for _ in 0..25 {
        let mut state = [1u64; 25];
        syscall_keccak_permute(&mut state);
        println!("{:?}", state);
    }

    let mut state = [0u64; 25];
    for _ in 0..25 {
        syscall_keccak_permute_12(&mut state);
    }
    sp1_zkvm::io::commit(&state);
}
