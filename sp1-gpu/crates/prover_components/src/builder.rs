use std::sync::Arc;

use sp1_core_machine::riscv::RiscvAir;
use sp1_gpu_cudart::{cuda_memory_info, cuda_pool_available_memory, TaskScope};

use sp1_core_executor::{SP1CoreOpts, ELEMENT_THRESHOLD};
use sp1_gpu_shard_prover::CudaShardProver;
use sp1_hypercube::{prover::ProverSemaphore, InnerSC, Machine, MachineVerifier};
use sp1_primitives::{SP1Field, SP1GlobalContext};
use sp1_prover::{
    worker::SP1WorkerBuilder, CompressAir, ReadyWrapProverBuilder, SP1ProverComponents,
    CORE_LOG_STACKING_HEIGHT,
};

pub const RECURSION_TRACE_ALLOCATION: usize = 1 << 27;
pub const SHRINK_TRACE_ALLOCATION: usize = 1 << 25;

/// Taken from "Total number of Cells" when generating traces for wrap. Plus an extra 5%.
pub const WRAP_TRACE_ALLOCATION: usize = 85_376_340;

use crate::{
    components::{new_cuda_prover_with_buffers, trace_buffers},
    new_cuda_prover, CudaProverCoreComponents, CudaProverRecursionComponents,
    SP1CudaProverComponents,
};

pub fn local_gpu_opts() -> SP1CoreOpts {
    let mut opts = SP1CoreOpts::default();

    let log2_shard_size = 24;
    opts.shard_size = 1 << log2_shard_size;

    let gb = 1024.0 * 1024.0 * 1024.0;

    // Get the amount of memory on the GPU.
    let gpu_memory_gb: usize = (((cuda_memory_info().unwrap().1 as f64) / gb).ceil() as usize) + 4;

    if gpu_memory_gb < 24 {
        panic!("Unsupported GPU memory: {gpu_memory_gb}, must be at least 24GB");
    }

    let shard_threshold = if !opts.full_size_shards && gpu_memory_gb <= 30 {
        ELEMENT_THRESHOLD - (1 << 26) - (1 << 25) - (1 << 24)
    } else {
        ELEMENT_THRESHOLD
    };

    tracing::debug!("Shard threshold: {shard_threshold}");
    opts.sharding_threshold.element_threshold = shard_threshold;

    opts.global_dependencies_opt = true;
    opts.recompute_gkr_trace = false;
    opts.drop_ldes = true;

    opts
}

/// Create a [SP1CudaProverWorkerBuilder] with a default machine.
pub async fn cuda_worker_builder(scope: TaskScope) -> SP1WorkerBuilder<SP1CudaProverComponents> {
    cuda_worker_builder_with_machine(scope, RiscvAir::machine()).await
}

fn core_trace_allocation(opts: &SP1CoreOpts) -> usize {
    opts.sharding_threshold.element_threshold as usize + (1 << CORE_LOG_STACKING_HEIGHT)
}

pub async fn core_prover_and_verifier(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> (
    CudaShardProver<SP1GlobalContext, CudaProverCoreComponents>,
    MachineVerifier<SP1GlobalContext, InnerSC<RiscvAir<SP1Field>>>,
) {
    let opts = local_gpu_opts();
    let core_verifier = SP1CudaProverComponents::core_verifier(machine);
    (
        new_cuda_prover(
            &core_verifier,
            core_trace_allocation(&opts),
            4,
            opts.recompute_gkr_trace,
            opts.drop_ldes,
            scope,
        )
        .await,
        core_verifier,
    )
}

pub async fn recursion_prover_and_verifier(
    scope: TaskScope,
) -> (
    CudaShardProver<SP1GlobalContext, CudaProverRecursionComponents>,
    MachineVerifier<SP1GlobalContext, InnerSC<CompressAir<SP1Field>>>,
) {
    let opts = local_gpu_opts();
    let recursion_verifier = SP1CudaProverComponents::compress_verifier();
    (
        new_cuda_prover(
            &recursion_verifier,
            RECURSION_TRACE_ALLOCATION,
            4,
            false,
            opts.drop_ldes,
            scope,
        )
        .await,
        recursion_verifier,
    )
}

/// Same as [`cuda_worker_builder`] but with a custom machine.
pub async fn cuda_worker_builder_with_machine(
    scope: TaskScope,
    machine: Machine<SP1Field, RiscvAir<SP1Field>>,
) -> SP1WorkerBuilder<SP1CudaProverComponents> {
    // A permit is a small part of a recursion proof: with coarser ones, what rounding gives each
    // proof adds up to a proof less that runs next to a core shard.
    const DEVICE_PERMITS: u32 = 96;
    let prover_permits = if cuda_pool_available_memory().unwrap_or(0) >= 16usize << 30 {
        // Gnark keeps its key on the device between requests, and cached recursion keys live in
        // the pool: count the pool's reusable pages and what is still free on the device. What a
        // proof takes is an estimate, so an eighth of that stays out of the budget (capped at 2 GiB
        // on >= 28 GiB GPUs so cached normalize setups do not trigger a reserve cliff).
        ProverSemaphore::with_trace_budget(DEVICE_PERMITS, || {
            static HIGH_VRAM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let high_vram =
                *HIGH_VRAM.get_or_init(|| cuda_memory_info().is_ok_and(|(_, t)| t >= 28usize << 30));
            cuda_pool_available_memory().map_or(0, |available| {
                let reserve = if high_vram { 3usize << 30 } else { available / 8 };
                available.saturating_sub(reserve) / DEVICE_PERMITS as usize
            })
        })
    } else {
        ProverSemaphore::new(1)
    };

    // Get the core options.
    let opts = local_gpu_opts();

    // Now that all major recursion main traces (including MemoryVar and MemoryConst) run on GPU,
    // host buffers only hold small PublicValues main traces and MemoryVar/MemoryConst preprocessed
    // traces (< 10M Felts in compress, with safe overflow fallback for Wrap). Use 3 x 64 MiB
    // buffers instead of 3 x 128 MiB to save 192 MiB pinned RAM while allowing concurrent shards.
    let buffers = trace_buffers(1 << 24, 3);
    let core_verifier = SP1CudaProverComponents::core_verifier(machine.clone());
    let core_trace_buffers = std::env::var("SP1_CORE_TRACE_BUFFERS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(2)
        .max(1);
    // With Global, KeccakPermute, and the top 8 RISC-V core chips generated directly on GPU using
    // compact 48B/56B packed events, sizing each pinned buffer to half of core_trace_allocation
    // (~540 MiB x 2) prevents core shards from overflowing into chunked 2 MiB pageable H2D staging.
    let core_host_buffer_elems = core_trace_allocation(&opts) / 2;
    let core_buffers = trace_buffers(core_host_buffer_elems, core_trace_buffers);
    let core_prover = Arc::new(new_cuda_prover_with_buffers(
        &core_verifier,
        core_trace_allocation(&opts),
        core_buffers,
        opts.recompute_gkr_trace,
        opts.drop_ldes,
        scope.clone(),
    ));
    let recursion_prover = Arc::new(new_cuda_prover_with_buffers(
        &SP1CudaProverComponents::compress_verifier(),
        RECURSION_TRACE_ALLOCATION,
        buffers.clone(),
        false,
        opts.drop_ldes,
        scope.clone(),
    ));

    let shrink_verifier = SP1CudaProverComponents::shrink_verifier();
    let shrink_prover = Arc::new(new_cuda_prover_with_buffers(
        &shrink_verifier,
        SHRINK_TRACE_ALLOCATION,
        buffers.clone(),
        false,
        opts.drop_ldes,
        scope.clone(),
    ));

    let wrap_verifier = SP1CudaProverComponents::wrap_verifier();
    let wrap_prover = Arc::new(new_cuda_prover_with_buffers(
        &wrap_verifier,
        WRAP_TRACE_ALLOCATION,
        buffers,
        false,
        opts.drop_ldes,
        scope,
    ));

    let base_builder = SP1WorkerBuilder::new_with_machine(machine)
        .with_core_opts(opts)
        .with_config(|config| {
            // Keep splicing, core proving, and recursion execution ahead of the GPU so the
            // device stays saturated without mid-run stalls while keeping host RAM under 16 GiB.
            let controller = &mut config.controller_config;
            if std::env::var_os("SP1_WORKER_NUM_SPLICING_WORKERS").is_none() {
                controller.num_splicing_workers = 4;
                if std::env::var_os("SP1_WORKER_GLOBAL_MEMORY_BUFFER_SIZE").is_none() {
                    controller.global_memory_buffer_size = 2 * controller.num_splicing_workers;
                }
            }
            if std::env::var_os("SP1_WORKER_SPLICING_BUFFER_SIZE").is_none() {
                controller.splicing_buffer_size = 4;
            }
            if std::env::var_os("SP1_WORKER_NUMBER_OF_SEND_SPLICE_WORKERS_PER_SPLICE").is_none() {
                controller.number_of_send_splice_workers_per_splice = 4;
            }

            // A shard gives its record up when it gets the device, and its worker stays with it
            // until its normalize proof. More workers than records keep the device busy while
            // keeping host memory strictly under 16 GiB.
            let core = &mut config.prover_config.core_prover_config;
            if std::env::var_os("SP1_WORKER_NUM_CORE_WORKERS").is_none() {
                core.num_core_workers = 16;
            }
            if std::env::var_os("SP1_WORKER_NUM_RECORD_SLOTS").is_none() {
                core.num_record_slots = 6;
            }
            if std::env::var_os("SP1_WORKER_NORMALIZE_PROGRAM_CACHE_SIZE").is_none() {
                core.normalize_program_cache_size = 48;
            }

            let recursion = &mut config.prover_config.recursion_prover_config;
            if std::env::var_os("SP1_WORKER_NUM_RECURSION_EXECUTOR_WORKERS").is_none() {
                recursion.num_recursion_executor_workers = 8;
            }
            if std::env::var_os("SP1_WORKER_RECURSION_EXECUTOR_BUFFER_SIZE").is_none() {
                recursion.recursion_executor_buffer_size = 8;
            }
            if std::env::var_os("SP1_WORKER_NUM_PREPARE_REDUCE_WORKERS").is_none() {
                recursion.num_prepare_reduce_workers = 8;
            }
            if std::env::var_os("SP1_WORKER_PREPARE_REDUCE_BUFFER_SIZE").is_none() {
                recursion.prepare_reduce_buffer_size = 8;
            }
            if std::env::var_os("SP1_WORKER_NUM_RECURSION_PROVER_WORKERS").is_none() {
                recursion.num_recursion_prover_workers = 12;
            }
            if std::env::var_os("SP1_WORKER_RECURSION_PROVER_BUFFER_SIZE").is_none() {
                recursion.recursion_prover_buffer_size = 12;
            }

            // Local GPU recursion verifies every intermediate proof inside its parent circuit,
            // and the caller verifies the final compressed proof. Skip redundant CPU verification
            // of intermediate shards unless explicitly requested.
            if std::env::var_os("SP1_WORKER_VERIFY_INTERMEDIATES").is_none() {
                core.verify_intermediates = false;
                recursion.verify_intermediates = false;
            }
        })
        .with_core_air_prover(core_prover, prover_permits.clone())
        .with_compress_air_prover(recursion_prover, prover_permits.clone())
        .with_shrink_air_prover(shrink_prover, prover_permits.clone())
        .with_wrap_air_prover(ReadyWrapProverBuilder::new(wrap_prover), prover_permits);

    #[cfg(feature = "experimental")]
    {
        if cfg!(feature = "mprotect") {
            return base_builder.without_vk_verification();
        }
        if let Ok(setting) = std::env::var("WITHOUT_VK_VERIFICATION") {
            if setting == "1" || setting == "true" {
                return base_builder.without_vk_verification();
            }
        }
    }
    base_builder
}
