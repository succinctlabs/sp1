use core::mem::{size_of, MaybeUninit};

use sp1_core_executor::{
    events::{MemoryReadRecord, MemoryWriteRecord, PrecompileEvent, SyscallEvent},
    ExecutionRecord, SyscallCode,
};
use sp1_core_machine::syscall::precompiles::sha256::{ShaCompressChip, ShaExtendChip};
use sp1_gpu_cudart::{TaskScope, TracegenRiscvSha256Kernel};

use super::core_ops::{launch_packed_kernel, pack_events_into};
use crate::{CudaTracegenAir, F};

macro_rules! impl_packed_precompile_chip {
    ($chip:ident, $syscall:expr, $packed:ty, $pack_fn:ident, $kernel_fn:path) => {
        impl CudaTracegenAir<F> for $chip {
            fn packed_device_events_len(&self, input: &ExecutionRecord) -> Option<(usize, usize)> {
                let nb_events = input.get_precompile_events($syscall).len();
                Some((nb_events * (size_of::<$packed>() / size_of::<F>()), nb_events))
            }

            fn pack_device_events_into(&self, input: &ExecutionRecord, dst: &mut [MaybeUninit<F>]) {
                pack_events_into(input.get_precompile_events($syscall), dst, $pack_fn);
            }

            unsafe fn launch_packed_tracegen_device_into(
                &self,
                dst_ptr: usize,
                height: usize,
                events_device_ptr: *const u8,
                nb_events: usize,
                scope: &TaskScope,
            ) {
                launch_packed_kernel(
                    dst_ptr,
                    height,
                    events_device_ptr,
                    nb_events,
                    false,
                    $kernel_fn,
                    scope,
                );
            }
        }
    };
}

impl_packed_precompile_chip!(
    ShaExtendChip,
    SyscallCode::SHA_EXTEND,
    ShaExtendGpuEvent,
    pack_sha_extend_event,
    TaskScope::tracegen_riscv_sha_extend_kernel
);

impl_packed_precompile_chip!(
    ShaCompressChip,
    SyscallCode::SHA_COMPRESS,
    ShaCompressGpuEvent,
    pack_sha_compress_event,
    TaskScope::tracegen_riscv_sha_compress_kernel
);

fn pack_sha_extend_event((syscall, event): &(SyscallEvent, PrecompileEvent)) -> ShaExtendGpuEvent {
    let PrecompileEvent::ShaExtend(ev) = event else { unreachable!() };
    if syscall.trap_error.is_some() {
        return ShaExtendGpuEvent {
            is_real: 0,
            clk: 0,
            w_ptr: 0,
            rows: [ShaExtendGpuRow::default(); 48],
        };
    }
    ShaExtendGpuEvent {
        is_real: 1,
        clk: ev.clk,
        w_ptr: ev.w_ptr,
        rows: core::array::from_fn(|j| {
            let records = &ev.memory_records[j];
            ShaExtendGpuRow {
                w_i_minus_15: records.w_i_minus_15_reads.into(),
                w_i_minus_2: records.w_i_minus_2_reads.into(),
                w_i_minus_16: records.w_i_minus_16_reads.into(),
                w_i_minus_7: records.w_i_minus_7_reads.into(),
                w_i: records.w_i_write.into(),
                timestamp: records.w_i_write.timestamp,
            }
        }),
    }
}

fn pack_sha_compress_event(
    (syscall, event): &(SyscallEvent, PrecompileEvent),
) -> ShaCompressGpuEvent {
    let PrecompileEvent::ShaCompress(ev) = event else { unreachable!() };
    if syscall.trap_error.is_some() {
        return ShaCompressGpuEvent {
            is_real: 0,
            clk: 0,
            w_ptr: 0,
            h_ptr: 0,
            h_read_timestamp: 0,
            w_read_timestamp: 0,
            h_write_timestamp: 0,
            h_read: [Sha256MemAccess::default(); 8],
            w_read: [Sha256MemAccess::default(); 64],
            h_write: [Sha256MemAccess::default(); 8],
        };
    }
    ShaCompressGpuEvent {
        is_real: 1,
        clk: ev.clk,
        w_ptr: ev.w_ptr,
        h_ptr: ev.h_ptr,
        h_read_timestamp: ev.h_read_records[0].timestamp,
        w_read_timestamp: ev.w_i_read_records[0].timestamp,
        h_write_timestamp: ev.h_write_records[0].timestamp,
        h_read: ev.h_read_records.map(Into::into),
        w_read: core::array::from_fn(|i| ev.w_i_read_records[i].into()),
        h_write: ev.h_write_records.map(Into::into),
    }
}

// Must match the structs in `sp1-gpu/crates/sys/lib/tracegen/riscv/sha256.cu`.

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Sha256MemAccess {
    prev_value: u64,
    prev_timestamp: u64,
}

impl From<MemoryReadRecord> for Sha256MemAccess {
    fn from(record: MemoryReadRecord) -> Self {
        Self { prev_value: record.value, prev_timestamp: record.prev_timestamp }
    }
}

impl From<MemoryWriteRecord> for Sha256MemAccess {
    fn from(record: MemoryWriteRecord) -> Self {
        Self { prev_value: record.prev_value, prev_timestamp: record.prev_timestamp }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ShaExtendGpuRow {
    w_i_minus_15: Sha256MemAccess,
    w_i_minus_2: Sha256MemAccess,
    w_i_minus_16: Sha256MemAccess,
    w_i_minus_7: Sha256MemAccess,
    w_i: Sha256MemAccess,
    timestamp: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ShaExtendGpuEvent {
    is_real: u64,
    clk: u64,
    w_ptr: u64,
    rows: [ShaExtendGpuRow; 48],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ShaCompressGpuEvent {
    is_real: u64,
    clk: u64,
    w_ptr: u64,
    h_ptr: u64,
    h_read_timestamp: u64,
    w_read_timestamp: u64,
    h_write_timestamp: u64,
    h_read: [Sha256MemAccess; 8],
    w_read: [Sha256MemAccess; 64],
    h_write: [Sha256MemAccess; 8],
}

#[cfg(test)]
mod tests {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use slop_alloc::Buffer;
    use slop_tensor::Tensor;
    use sp1_core_executor::{
        events::{
            MemoryReadRecord, MemoryWriteRecord, PrecompileEvent, ShaCompressEvent, ShaExtendEvent,
            ShaExtendMemoryRecords, SyscallEvent,
        },
        ExecutionRecord, SyscallCode, TrapError,
    };
    use sp1_core_machine::syscall::precompiles::sha256::{
        ShaCompressChip, ShaExtendChip, SHA_COMPRESS_K,
    };
    use sp1_gpu_cudart::{DeviceMle, TaskScope};

    use crate::{CudaTracegenAir, F};

    fn read(rng: &mut StdRng, value: u32, timestamp: u64) -> MemoryReadRecord {
        let max_diff = 1 << rng.gen_range(1..26);
        MemoryReadRecord {
            value: value as u64,
            timestamp,
            prev_timestamp: timestamp - rng.gen_range(1..=max_diff),
            prev_page_prot_record: None,
        }
    }

    fn write(rng: &mut StdRng, value: u32, timestamp: u64) -> MemoryWriteRecord {
        let prev = read(rng, 0, timestamp);
        MemoryWriteRecord {
            prev_timestamp: prev.prev_timestamp,
            prev_page_prot_record: None,
            prev_value: rng.gen(),
            timestamp,
            value: value as u64,
        }
    }

    fn extend_event(rng: &mut StdRng, clk: u64) -> ShaExtendEvent {
        let mut w: [u32; 64] = rng.gen::<[u32; 32]>().repeat(2).try_into().unwrap();
        let memory_records = (16..64)
            .map(|i| {
                let ts = clk + i as u64 - 16;
                let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
                let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
                w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
                ShaExtendMemoryRecords {
                    w_i_minus_15_reads: read(rng, w[i - 15], ts),
                    w_i_minus_2_reads: read(rng, w[i - 2], ts),
                    w_i_minus_16_reads: read(rng, w[i - 16], ts),
                    w_i_minus_7_reads: read(rng, w[i - 7], ts),
                    w_i_write: write(rng, w[i], ts),
                }
            })
            .collect();
        let w_ptr = rng.gen_range(1u64 << 17..1 << 47) & !7;
        ShaExtendEvent { clk, w_ptr, memory_records, ..Default::default() }
    }

    fn compress_event(rng: &mut StdRng, clk: u64) -> ShaCompressEvent {
        let h: [u32; 8] = rng.gen();
        let w: Vec<u32> = (0..64).map(|_| rng.gen()).collect();
        let mut v = h;
        for (w, k) in w.iter().zip(SHA_COMPRESS_K) {
            let s1 = v[4].rotate_right(6) ^ v[4].rotate_right(11) ^ v[4].rotate_right(25);
            let ch = (v[4] & v[5]) ^ (!v[4] & v[6]);
            let temp1 = v[7].wrapping_add(s1).wrapping_add(ch).wrapping_add(k).wrapping_add(*w);
            let s0 = v[0].rotate_right(2) ^ v[0].rotate_right(13) ^ v[0].rotate_right(22);
            let maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            v.rotate_right(1);
            v[4] = v[4].wrapping_add(temp1);
            v[0] = temp1.wrapping_add(s0).wrapping_add(maj);
        }
        ShaCompressEvent {
            clk,
            w_ptr: rng.gen_range(1u64 << 17..1 << 47) & !7,
            h_ptr: rng.gen_range(1u64 << 17..1 << 47) & !7,
            h,
            h_read_records: h.map(|x| read(rng, x, clk)),
            w_i_read_records: w.iter().map(|&x| read(rng, x, clk + 1)).collect(),
            h_write_records: core::array::from_fn(|i| write(rng, h[i].wrapping_add(v[i]), clk + 2)),
            w,
            ..Default::default()
        }
    }

    async fn assert_matches_cpu<C>(chip: &C, record: &ExecutionRecord, scope: &TaskScope)
    where
        C: CudaTracegenAir<F, Record = ExecutionRecord>,
    {
        let cpu = Tensor::<F>::from(chip.generate_trace(record, &mut ExecutionRecord::default()));
        let (height, width) = (cpu.sizes()[0], cpu.sizes()[1]);

        let (packed_felts, nb_events) = chip.packed_device_events_len(record).unwrap();
        let mut packed = Vec::<u64>::with_capacity(packed_felts / 2);
        let gpu = unsafe {
            let felts = core::slice::from_raw_parts_mut(packed.as_mut_ptr().cast(), packed_felts);
            chip.pack_device_events_into(record, felts);
            packed.set_len(packed_felts / 2);
            let mut events =
                Buffer::<u64, TaskScope>::with_capacity_in(packed.len(), scope.clone());
            events.extend_from_host_slice(&packed).unwrap();
            let mut trace = Tensor::<F, TaskScope>::with_sizes_in([width, height], scope.clone());
            trace.assume_init();
            chip.launch_packed_tracegen_device_into(
                trace.as_mut_ptr() as usize,
                height,
                events.as_ptr().cast(),
                nb_events,
                scope,
            );
            DeviceMle::from(trace).to_host().unwrap().into_guts()
        };

        let rows = cpu.as_slice().chunks(width).zip(gpu.as_slice().chunks(width));
        for (row, (cpu, gpu)) in rows.enumerate() {
            for col in 0..width {
                assert_eq!(cpu[col], gpu[col], "{} at row={row}, col={col}", chip.name());
            }
        }
    }

    #[tokio::test]
    async fn test_sha256_tracegen_matches_cpu() {
        sp1_gpu_cudart::spawn(move |scope| async move {
            let mut rng = StdRng::seed_from_u64(0x5A5A_1234);
            for num_events in [1usize, 5, 64] {
                let mut record = ExecutionRecord::default();
                for i in 0..num_events {
                    let clk = (rng.gen_range(8u64..1 << 20) << 24) + (1 << 24) - (i as u64 % 60);
                    let trap_error = (i % 5 == 3).then_some(TrapError::PagePermissionViolation(1));
                    let syscall = |syscall_code| SyscallEvent {
                        pc: 0,
                        next_pc: 4,
                        clk,
                        should_send: true,
                        syscall_code,
                        syscall_id: 0,
                        arg1: 0,
                        arg2: 0,
                        op_a_value: 0,
                        exit_code: 0,
                        sig_return_pc_record: None,
                        trap_result: None,
                        trap_error,
                    };
                    let extend = PrecompileEvent::ShaExtend(extend_event(&mut rng, clk));
                    let compress = PrecompileEvent::ShaCompress(compress_event(&mut rng, clk));
                    let events = &mut record.precompile_events.events;
                    for (code, event) in
                        [(SyscallCode::SHA_EXTEND, extend), (SyscallCode::SHA_COMPRESS, compress)]
                    {
                        events.entry(code).or_default().push((syscall(code), event));
                    }
                }
                assert_matches_cpu(&ShaExtendChip, &record, &scope).await;
                assert_matches_cpu(&ShaCompressChip::default(), &record, &scope).await;
            }
        })
        .await
        .unwrap();
    }
}
