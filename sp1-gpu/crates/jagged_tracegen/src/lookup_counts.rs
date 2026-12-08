//! Shard-local lookup accumulator. All copies, counts and table patches use the same TaskScope.
use crate::Trace;
use slop_air::{BaseAir, PairCol, VirtualPairCol};
use slop_algebra::PrimeField32;
use slop_alloc::Buffer;
use slop_multilinear::Mle;
use slop_tensor::Tensor;
use sp1_gpu_cudart::sys::kernels::{trace_lookup_count, trace_lookup_finalize};
use sp1_gpu_cudart::{args, DeviceBuffer, TaskScope};
use sp1_gpu_tracegen::CudaTracegenAir;
use sp1_gpu_utils::Felt;
use sp1_hypercube::{air::MachineAir, InteractionKind, Machine};
use std::collections::BTreeMap;

// Six byte-operation columns and two 64K range-table segments, matching
// traceLookupCount/traceLookupFinalize in tracegen.cu.
const NUM_BINS: usize = 8 * (1 << 16);
// Eight independent histograms avoid serializing concentrated lookup values.
// This costs 16 MiB per active shard, including both byte and range counts.
const REPLICAS: u32 = 8;

struct LookupExpressions {
    /// Where the chip's words and offsets start in those of the shard.
    words: usize,
    offsets: usize,
    interactions: u32,
    width: usize,
}

pub(crate) struct LookupCounts {
    expressions: BTreeMap<String, LookupExpressions>,
    // Keep metadata alive until all launches on the TaskScope have consumed it.
    words: Buffer<u32, TaskScope>,
    offsets: Buffer<u32, TaskScope>,
    counters: Tensor<u32, TaskScope>,
    replicas: u32,
    scope: TaskScope,
}
impl LookupCounts {
    pub(crate) fn new<A: CudaTracegenAir<Felt>>(
        machine: &Machine<Felt, A>,
        record: &A::Record,
        scope: &TaskScope,
    ) -> Self {
        let replicas = REPLICAS;
        let mut expressions = BTreeMap::new();
        let (mut all_words, mut all_offsets) = (Vec::new(), Vec::new());
        for chip in machine.chips() {
            if !chip.included(record) || matches!(chip.name(), "Byte" | "Range") {
                continue;
            }
            let mut words = Vec::new();
            let mut offsets = Vec::new();
            for lookup in chip.sends().iter().filter(|x| x.kind == InteractionKind::Byte) {
                assert_eq!(lookup.values.len(), 4);
                for expr in lookup.values.iter().chain([&lookup.multiplicity]) {
                    encode(expr, chip.width(), &mut words, &mut offsets);
                }
            }
            if offsets.is_empty() {
                continue;
            }
            let count = offsets.len() as u32 / 5;
            expressions.insert(
                chip.name().to_string(),
                LookupExpressions {
                    words: all_words.len(),
                    offsets: all_offsets.len(),
                    interactions: count,
                    width: chip.width(),
                },
            );
            all_words.extend(words);
            all_offsets.extend(offsets);
        }
        Self {
            expressions,
            words: DeviceBuffer::from_host_slice(&all_words, scope).unwrap().into_inner(),
            offsets: DeviceBuffer::from_host_slice(&all_offsets, scope).unwrap().into_inner(),
            counters: Tensor::zeros_in([replicas as usize * NUM_BINS], scope.clone()),
            replicas,
            scope: scope.clone(),
        }
    }
    pub(crate) fn count(&mut self, name: &str, trace: &Mle<Felt, TaskScope>) {
        let Some(expressions) = self.expressions.get(name) else {
            return;
        };
        assert_eq!(trace.num_polynomials(), expressions.width);
        let rows = trace.num_non_zero_entries();
        if rows == 0 {
            return;
        }
        // Each selected trace is counted exactly once. Device atomics reject u32 overflow;
        // finalization rejects totals outside the field, including host-owned counts.
        let args = args!(
            trace.guts().as_ptr(),
            rows,
            unsafe { self.words.as_ptr().add(expressions.words) },
            unsafe { self.offsets.as_ptr().add(expressions.offsets) },
            self.counters.as_mut_ptr(),
            self.replicas
        );
        unsafe {
            self.scope
                .launch_kernel(
                    trace_lookup_count(),
                    (rows.div_ceil(256).min(1024) as u32, expressions.interactions, 1u32),
                    256,
                    &args,
                    0,
                )
                .unwrap();
        }
    }
    pub(crate) fn finalize(&self, traces: &mut BTreeMap<String, Trace>) {
        let Trace::Real(byte) = traces.get_mut("Byte").unwrap() else {
            panic!("missing Byte");
        };
        assert_eq!(byte.num_polynomials(), 6);
        assert_eq!(byte.num_non_zero_entries(), 1 << 16);
        let byte_ptr = byte.guts_mut().as_mut_ptr();
        let Trace::Real(range) = traces.get_mut("Range").unwrap() else {
            panic!("missing Range");
        };
        assert_eq!(range.num_polynomials(), 1);
        assert_eq!(range.num_non_zero_entries(), 1 << 17);
        let range_ptr = range.guts_mut().as_mut_ptr();
        let args = args!(self.counters.as_ptr(), byte_ptr, range_ptr, self.replicas);
        unsafe {
            self.scope.launch_kernel(trace_lookup_finalize(), 256, 256, &args, 0).unwrap();
        }
    }
}
fn encode(expr: &VirtualPairCol<Felt>, width: usize, words: &mut Vec<u32>, offsets: &mut Vec<u32>) {
    offsets.push(words.len() as u32);
    words.extend([expr.constant.as_canonical_u32(), expr.column_weights.len() as u32]);
    for (col, weight) in &expr.column_weights {
        let PairCol::Main(col) = col else {
            panic!("lookup requires preprocessed trace");
        };
        assert!(*col < width, "lookup column outside trace width");
        words.extend([*col as u32, weight.as_canonical_u32()]);
    }
}
