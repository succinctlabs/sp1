#[cfg(not(target_env = "msvc"))]
use tikv_jemallocator::Jemalloc;

#[cfg(not(target_env = "msvc"))]
#[global_allocator]
static GLOBAL: Jemalloc = Jemalloc;

// jemalloc reads this C string before main. Release the short-lived trace pages between stages.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
#[export_name = "_rjem_malloc_conf"]
static JEMALLOC_CONF: &u8 =
    &c"narenas:8,background_thread:true,dirty_decay_ms:250,muzzy_decay_ms:250,thp:always"
        .to_bytes_with_nul()[0];

use clap::Parser;
use server::Server;
use sp1_gpu_cudart::run_in_place;

mod server;

#[derive(Debug, Parser)]
struct Args {
    #[clap(long)]
    version: bool,
}

fn default_worker_threads() -> Option<usize> {
    let logical = std::thread::available_parallelism().ok()?.get();
    // On high-SMT hosts (e.g. 32C/64T Threadripper), oversubscribing 64 Rayon + 64 Tokio threads
    // thrashes crossbeam_epoch / work-stealing and adds ~700 MiB of per-thread allocator arenas.
    if logical >= 48 {
        Some((logical / 2).clamp(16, 32))
    } else {
        None
    }
}

#[allow(clippy::print_stdout)]
fn main() {
    if std::env::var("SP1_GPU_TRACE_SPANS").is_ok_and(|v| v == "1") {
        tracing_subscriber::fmt()
            .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
            .init();
    } else {
        tracing_subscriber::fmt::init();
    }

    let args = Args::parse();

    if args.version {
        println!("{}", sp1_primitives::SP1_CRATE_VERSION);
        return;
    }

    // Prevent Hyper-Q false stream serialization across concurrent TaskPool, zerocheck aux,
    // and low-priority Pass2 streams (default is 8 hardware work queues).
    if std::env::var_os("CUDA_DEVICE_MAX_CONNECTIONS").is_none() {
        std::env::set_var("CUDA_DEVICE_MAX_CONNECTIONS", "32");
    }

    let worker_threads = default_worker_threads();
    if std::env::var_os("RAYON_NUM_THREADS").is_none() {
        if let Some(n) = worker_threads {
            let _ = rayon::ThreadPoolBuilder::new().num_threads(n).build_global();
        }
    }

    let mut rt_builder = tokio::runtime::Builder::new_multi_thread();
    rt_builder.enable_all();
    if let Some(n) = worker_threads {
        rt_builder.worker_threads(n);
    }
    let rt = rt_builder.build().expect("failed to build tokio runtime");

    rt.block_on(async {
        let cuda_device_id = std::env::var("CUDA_VISIBLE_DEVICES")
            .expect("CUDA_VISIBLE_DEVICES must be set")
            .parse()
            .expect("Expected only one CUDA device as a u32");

        let server = Server { cuda_device_id };

        if let Err(e) = run_in_place(|scope| server.run(scope)).await.await {
            eprintln!("Error running server: {e}");
        }
    });
}
