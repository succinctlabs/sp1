/// Transform 256 canonical ML-DSA coefficients (each less than 8,380,417) in place.
/// The polynomial must be 8-byte aligned. The inverse includes the factor 1/256.
#[allow(unused_variables)]
#[no_mangle]
pub extern "C" fn syscall_ml_dsa_ntt(poly: &mut [u32; 256], inverse: bool) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        assert!(poly.as_ptr().cast::<u64>().is_aligned());
        core::arch::asm!(
            "ecall",
            in("t0") crate::syscalls::ML_DSA_NTT,
            in("a0") poly.as_mut_ptr(),
            in("a1") inverse as u64,
        );
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Page-aligned scratch space for the ML-DSA sampler and multiply-accumulate.
#[repr(C, align(4096))]
pub struct MlDsaMac {
    /// 768 bytes of consecutive SHAKE128 output.
    pub random: [u64; 96],
    /// One NTT polynomial with 23-bit coefficients.
    pub z: [u32; 256],
    /// Running unreduced sums. Updates must fit in u64.
    pub acc: [u64; 256],
    /// Number of accepted candidates. Entries after this prefix stay unchanged.
    pub count: u64,
}

/// Compact the accepted coefficients and add their pointwise product with z.
#[allow(unused_variables)]
#[no_mangle]
pub extern "C" fn syscall_ml_dsa_mac(buf: &mut MlDsaMac) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        core::arch::asm!("ecall", in("t0") crate::syscalls::ML_DSA_MAC,
            in("a0") buf as *mut MlDsaMac, in("a1") 0u64);
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}
