use rand::{rngs::StdRng, Rng, SeedableRng};
use serde::{Deserialize, Serialize};
use sha2_v0_9_8::{Digest, Sha256};
use std::{ffi::OsStr, path::PathBuf};

pub mod utils;

/// How many items to generate for the corpus.
pub const DEFAULT_CORPUS_COUNT: u8 = 100;

/// The maximum length of an item in the corpus, if applicable.
pub const DEFAULT_CORPUS_MAX_LEN: usize = 100;

/// A lock for the benchmark file.
pub static BENCH_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

pub static SERIAL_SEMAPHORE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

const BENCHMARK_SEED: u64 = 0x535031;

/// Start a fresh stream per test so test order cannot change the benchmark corpus.
pub fn test_rng() -> StdRng {
    rng_for_run(
        std::env::var_os("SP1_PATCH_BENCH").is_some(),
        std::env::var_os("SP1_PATCH_TEST_SEED").as_deref(),
    )
}

fn rng_for_run(benchmark: bool, test_seed: Option<&OsStr>) -> StdRng {
    match (benchmark, test_seed) {
        (true, Some(_)) => panic!("SP1_PATCH_TEST_SEED and SP1_PATCH_BENCH are mutually exclusive"),
        (true, None) => StdRng::seed_from_u64(BENCHMARK_SEED),
        (false, None) => StdRng::from_entropy(),
        (false, Some(value)) => {
            let seed = value
                .to_str()
                .and_then(|s| s.parse::<u64>().ok())
                .expect("SP1_PATCH_TEST_SEED must be a decimal u64");
            StdRng::seed_from_u64(seed)
        }
    }
}

#[derive(Serialize, Deserialize)]
pub struct BenchEntry {
    pub name: String,
    pub cycles: u64,
    /// Older base revisions recorded only the name and cycle count.
    pub benchmark: Option<Benchmark>,
}

#[derive(Serialize, Deserialize)]
pub struct Benchmark {
    pub seed: u64,
    pub input_sha256: String,
    pub elf_sha256: String,
}

impl Benchmark {
    fn new(stdin: &sp1_sdk::SP1Stdin, elf: &[u8]) -> Self {
        // Serialize the entire input so different read boundaries also change the digest.
        let input = bincode::serialize(stdin).expect("serialize benchmark input");
        Self {
            seed: BENCHMARK_SEED,
            input_sha256: format!("{:x}", Sha256::digest(&input)),
            elf_sha256: format!("{:x}", Sha256::digest(elf)),
        }
    }

    /// Capture the input before the executor consumes it. Ordinary tests skip hashing.
    pub fn capture(stdin: &sp1_sdk::SP1Stdin, elf: &[u8]) -> Option<(PathBuf, Self)> {
        let path = std::env::var_os("SP1_PATCH_BENCH")?;
        Some((path.into(), Self::new(stdin, elf)))
    }
}

pub fn write_cycles(file: PathBuf, name: &str, cycles: u64, benchmark: Benchmark) {
    // Take the lock to ensure thread safety.
    let _lock = BENCH_LOCK.lock();

    // Deserialize the file so we can append to it correctly.
    let mut entries: Vec<BenchEntry> = if file.is_file() {
        let str = std::fs::read_to_string(&file).unwrap();

        if str.is_empty() {
            vec![]
        } else {
            serde_json::from_str(&str).unwrap()
        }
    } else {
        vec![]
    };

    entries.push(BenchEntry { name: name.to_string(), cycles, benchmark: Some(benchmark) });

    // Re-serialize the file.
    std::fs::write(file, serde_json::to_string(&entries).unwrap()).unwrap();
}

static CPU_PROVER: tokio::sync::OnceCell<sp1_sdk::cpu::CpuProver> =
    tokio::sync::OnceCell::const_new();

pub async fn sp1_cpu_prover() -> &'static sp1_sdk::cpu::CpuProver {
    CPU_PROVER.get_or_init(sp1_sdk::cpu::CpuProver::new).await
}

static SETUP_ONCE: tokio::sync::OnceCell<()> = tokio::sync::OnceCell::const_new();

pub async fn setup() {
    #[allow(unexpected_cfgs)]
    SETUP_ONCE
        .get_or_init(|| async {
            #[cfg(tokio_unstable)]
            console_subscriber::init();
            #[cfg(not(tokio_unstable))]
            sp1_sdk::utils::setup_logger();
        })
        .await;
}

/// Append common edge cases to the corpus.
///
/// Like all 0s or all 1s or the empty string.
pub fn add_hash_fn_edge_cases(corpus: &mut Vec<Vec<u8>>) {
    let max_len = DEFAULT_CORPUS_COUNT;
    corpus.push(vec![]);

    // push inputs of all 0s
    for len in 1..=max_len {
        corpus.push(vec![0; len as usize]);
    }

    // push inputs of all 255s
    for len in 1..=max_len {
        corpus.push(vec![255; len as usize]);
    }
}

/// Generate `count` random preimages with bounded length `len`.
pub fn random_preimages_with_bounded_len(count: u8, len: usize) -> Vec<Vec<u8>> {
    let mut rng = test_rng();
    (0..count)
        .map(|_| {
            let len = rng.gen_range(0..usize::from(len));
            (0..len).map(|_| rng.gen()).collect()
        })
        .collect()
}

pub fn random_prehash() -> [u8; 32] {
    let prehash = rand::random::<[u8; 32]>();

    let mut sha = sha2_v0_9_8::Sha256::new();
    sha.update(prehash);

    sha.finalize().into()
}

#[doc(inline)]
pub use sp1_test_macro::sp1_test;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeded_runs_repeat_inputs() {
        let first = random_preimages_with_bounded_len(100, 100);
        let second = random_preimages_with_bounded_len(100, 100);
        if std::env::var_os("SP1_PATCH_BENCH").is_some()
            || std::env::var_os("SP1_PATCH_TEST_SEED").is_some()
        {
            assert_eq!(first, second);
        } else {
            assert_ne!(first, second);
        }
    }

    #[test]
    fn correctness_seed_controls_the_input_stream() {
        let sample = |seed: &str| rng_for_run(false, Some(OsStr::new(seed))).gen::<[u8; 32]>();
        assert_eq!(sample("80"), sample("80"));
        assert_ne!(sample("80"), sample("81"));
        assert_eq!(
            rng_for_run(true, None).gen::<[u8; 32]>(),
            StdRng::seed_from_u64(BENCHMARK_SEED).gen::<[u8; 32]>()
        );
    }

    #[test]
    #[should_panic(expected = "SP1_PATCH_TEST_SEED must be a decimal u64")]
    fn invalid_correctness_seed_fails() {
        let _ = rng_for_run(false, Some(OsStr::new("not-a-seed")));
    }

    #[test]
    #[should_panic(expected = "mutually exclusive")]
    fn correctness_seed_cannot_change_a_benchmark() {
        let _ = rng_for_run(true, Some(OsStr::new("80")));
    }

    #[test]
    fn benchmark_tracks_elf_and_input_boundaries_independently() {
        let stdin = sp1_sdk::SP1Stdin::from(&[1, 2]);
        let a = Benchmark::new(&stdin, b"old");
        let b = Benchmark::new(&stdin, b"new");
        assert_eq!(a.input_sha256, b.input_sha256);
        assert_ne!(a.elf_sha256, b.elf_sha256);

        let mut split = sp1_sdk::SP1Stdin::from(&[1]);
        split.write_slice(&[2]);
        let c = Benchmark::new(&split, b"new");
        assert_ne!(b.input_sha256, c.input_sha256);
        assert_eq!(b.elf_sha256, c.elf_sha256);
    }
}
