//! Shard-local lookup accumulator. All copies, counts and table patches use the same TaskScope.
use crate::Trace;
use slop_air::{BaseAir, PairCol, VirtualPairCol};
use slop_algebra::PrimeField32;
use slop_multilinear::Mle;
use slop_tensor::Tensor;
use sp1_gpu_cudart::sys::kernels::{trace_lookup_count, trace_lookup_finalize};
use sp1_gpu_cudart::sys::runtime::{cuda_malloc, cuda_mem_copy_host_to_device};
use sp1_gpu_cudart::{args, CudaError, TaskScope};
use sp1_gpu_tracegen::CudaTracegenAir;
use sp1_gpu_utils::Felt;
use sp1_hypercube::{air::MachineAir, InteractionKind, Machine};
use std::any::TypeId;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

// Six byte-operation columns and two 64K range-table segments, matching
// traceLookupCount/traceLookupFinalize in tracegen.cu.
const NUM_BINS: usize = 8 * (1 << 16);
// Eight independent histograms avoid serializing concentrated lookup values.
// This costs 16 MiB per active shard, including both byte and range counts.
const REPLICAS: u32 = 8;

#[derive(Clone, Copy)]
struct CachedLookupExpr {
    words_ptr: usize,
    offsets_ptr: usize,
    interactions: u32,
    width: usize,
}

struct CachedLookupTable {
    expressions: HashMap<String, CachedLookupExpr>,
}

type LookupCacheKey = (TypeId, Vec<(String, usize, usize)>);

static LOOKUP_EXPR_CACHE: OnceLock<Mutex<HashMap<LookupCacheKey, Arc<CachedLookupTable>>>> =
    OnceLock::new();

fn cached_lookup_table<A: CudaTracegenAir<Felt> + 'static>(
    machine: &Machine<Felt, A>,
) -> Arc<CachedLookupTable> {
    let key: LookupCacheKey = (
        TypeId::of::<A>(),
        machine
            .chips()
            .iter()
            .map(|chip| {
                let byte_sends =
                    chip.sends().iter().filter(|x| x.kind == InteractionKind::Byte).count();
                (chip.name().to_string(), chip.width(), byte_sends)
            })
            .collect(),
    );

    let cache = LOOKUP_EXPR_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(table) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Arc::clone(table);
    }

    let mut packed = Vec::<u32>::new();
    let mut entries = Vec::<(String, usize, usize, u32, usize)>::new();
    for chip in machine.chips() {
        if matches!(chip.name(), "Byte" | "Range") {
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
        let words_off = packed.len();
        packed.extend_from_slice(&words);
        let offsets_off = packed.len();
        packed.extend_from_slice(&offsets);
        entries.push((chip.name().to_string(), words_off, offsets_off, count, chip.width()));
    }

    let mut expressions = HashMap::with_capacity(entries.len());
    if !packed.is_empty() {
        let bytes = packed.len() * std::mem::size_of::<u32>();
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        unsafe {
            CudaError::result_from_ffi(cuda_malloc(&mut dev_ptr as *mut *mut c_void, bytes))
                .expect("cuda_malloc failed for cached lookup expressions");
            CudaError::result_from_ffi(cuda_mem_copy_host_to_device(
                dev_ptr,
                packed.as_ptr() as *const c_void,
                bytes,
            ))
            .expect("cuda_mem_copy_host_to_device failed for cached lookup expressions");
        }
        let base = dev_ptr as *const u32;
        for (name, words_off, offsets_off, interactions, width) in entries {
            expressions.insert(
                name,
                CachedLookupExpr {
                    words_ptr: unsafe { base.add(words_off) as usize },
                    offsets_ptr: unsafe { base.add(offsets_off) as usize },
                    interactions,
                    width,
                },
            );
        }
    }

    let table = Arc::new(CachedLookupTable { expressions });
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    Arc::clone(guard.entry(key).or_insert(table))
}

pub(crate) struct LookupCounts {
    table: Arc<CachedLookupTable>,
    counters: Tensor<u32, TaskScope>,
    replicas: u32,
    scope: TaskScope,
}
impl LookupCounts {
    pub(crate) fn new<A: CudaTracegenAir<Felt> + 'static>(
        machine: &Machine<Felt, A>,
        _record: &A::Record,
        scope: &TaskScope,
    ) -> Self {
        let replicas = REPLICAS;
        let table = cached_lookup_table(machine);
        Self {
            table,
            counters: Tensor::zeros_in([replicas as usize * NUM_BINS], scope.clone()),
            replicas,
            scope: scope.clone(),
        }
    }
    pub(crate) fn count(&mut self, name: &str, trace: &Mle<Felt, TaskScope>) {
        unsafe {
            self.count_raw(
                name,
                trace.guts().as_ptr(),
                trace.num_non_zero_entries(),
                trace.num_polynomials(),
            );
        }
    }

    pub(crate) unsafe fn count_raw(
        &self,
        name: &str,
        trace_ptr: *const Felt,
        rows: usize,
        width: usize,
    ) {
        let Some(expressions) = self.table.expressions.get(name) else {
            return;
        };
        assert_eq!(width, expressions.width);
        if rows == 0 {
            return;
        }
        // Each selected trace is counted exactly once. Device atomics reject u32 overflow;
        // finalization rejects totals outside the field, including host-owned counts.
        let counters_ptr = self.counters.as_ptr() as *mut u32;
        let args = args!(
            trace_ptr,
            rows,
            expressions.words_ptr as *const u32,
            expressions.offsets_ptr as *const u32,
            counters_ptr,
            self.replicas
        );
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
        unsafe {
            self.finalize_raw(byte_ptr, range_ptr);
        }
    }

    pub(crate) unsafe fn finalize_raw(&self, byte_ptr: *mut Felt, range_ptr: *mut Felt) {
        let args = args!(self.counters.as_ptr(), byte_ptr, range_ptr, self.replicas);
        self.scope.launch_kernel(trace_lookup_finalize(), 256, 256, &args, 0).unwrap();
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
