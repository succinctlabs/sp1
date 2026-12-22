use deepsize2::DeepSizeOf;
use serde::{Deserialize, Serialize};

use crate::events::memory::{
    MemoryLocalEvent, MemoryReadRecord, MemoryWriteRecord, PageProtLocalEvent, PageProtRecord,
};

/// Records for an in-place ML-DSA transform. The syscall event holds the address and direction.
#[derive(Default, Debug, Clone, Serialize, Deserialize, DeepSizeOf)]
pub struct MlDsaNttEvent {
    /// Packed coefficient pairs in order.
    pub memory_records: Vec<MemoryWriteRecord>,
    /// Permissions for the polynomial's pages.
    pub page_prot_records: Vec<PageProtRecord>,
    /// Local memory accesses.
    pub local_mem_access: Vec<MemoryLocalEvent>,
    /// Local page table accesses.
    pub local_page_prot_access: Vec<PageProtLocalEvent>,
}

/// Memory records for the page-aligned ML-DSA arithmetic syscalls.
#[derive(Default, Debug, Clone, Serialize, Deserialize, DeepSizeOf)]
pub struct MlDsaMacEvent {
    /// SHAKE output and z coefficients.
    pub inputs: Vec<MemoryReadRecord>,
    /// Updated accumulator and accepted coefficient count.
    pub outputs: Vec<MemoryWriteRecord>,
    /// Access to the aligned scratch page.
    pub page_prot_records: Vec<PageProtRecord>,
    /// Local memory accesses.
    pub local_mem_access: Vec<MemoryLocalEvent>,
    /// Local page table accesses.
    pub local_page_prot_access: Vec<PageProtLocalEvent>,
}

/// ML-DSA coefficient modulus.
pub const ML_DSA_Q: u32 = 8_380_417;

/// Powers of the primitive 512th root in FIPS 204 bit-reversed order.
pub const ML_DSA_ZETAS: [u32; 256] = {
    let mut table = [0; 256];
    let mut i = 0;
    let mut z = 1u64;
    while i < 256 {
        table[(i as u8).reverse_bits() as usize] = z as u32;
        z = z * 1753 % ML_DSA_Q as u64;
        i += 1;
    }
    table
};

/// Forward NTT with a callback on each butterfly's inputs for trace generation.
pub fn ml_dsa_forward(poly: &mut [u32; 256], mut visit: impl FnMut(usize, usize, u32, u32)) {
    for (k, &z) in ML_DSA_ZETAS.iter().enumerate().skip(1) {
        let len = 128 >> k.ilog2();
        let start = 2 * len * k - 256;
        for j in 0..len {
            let i = start + j;
            let (x, y) = (poly[i], poly[i + len]);
            visit(k, j, x, y);
            let t = (u64::from(z) * u64::from(y) % u64::from(ML_DSA_Q)) as u32;
            poly[i] = (x + t) % ML_DSA_Q;
            poly[i + len] = (x + ML_DSA_Q - t) % ML_DSA_Q;
        }
    }
}
