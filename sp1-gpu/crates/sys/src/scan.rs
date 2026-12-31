use crate::runtime::KernelPtr;

extern "C" {
    pub fn curve_scan_local_kernel() -> KernelPtr;
    pub fn curve_scan_offsets_kernel() -> KernelPtr;
}
