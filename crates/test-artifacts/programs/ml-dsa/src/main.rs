#![no_main]
sp1_zkvm::entrypoint!(main);

use sp1_zkvm::syscalls::{syscall_ml_dsa_mac, syscall_ml_dsa_ntt, MlDsaMac};

pub fn main() {
    let mut buf =
        MlDsaMac { random: [0x0101_0101_0101_0101; 96], z: [0; 256], acc: [7; 256], count: 0 };
    // Transform X, so the outputs are the odd powers of the root of unity.
    buf.z[1] = 1;
    let original = buf.z;
    syscall_ml_dsa_ntt(&mut buf.z, false);

    // Reject 0xffffff, mask 0x800002 to 2, then accept 254 copies of 0x010101.
    buf.random[0] = u64::from_le_bytes([0xff, 0xff, 0xff, 2, 0, 0x80, 1, 1]);
    syscall_ml_dsa_mac(&mut buf);
    syscall_ml_dsa_ntt(&mut buf.z, true);
    assert_eq!(buf.z, original);
    sp1_zkvm::io::commit(&buf.count);
    sp1_zkvm::io::commit(&buf.acc.as_slice());
}
