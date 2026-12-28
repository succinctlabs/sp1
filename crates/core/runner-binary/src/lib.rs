use serde::{Deserialize, Serialize};
use sp1_core_executor::Program;
use std::{collections::VecDeque, sync::Arc};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Input {
    pub program: Arc<Program>,
    pub is_debug: bool,
    pub max_trace_size: Option<u64>,
    pub input: VecDeque<Vec<u8>>,
    pub shm_slot_size: usize,
    pub id: String,
    pub max_memory_size: usize,
    pub memory_limit: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NextRun {
    pub id: String,
    pub input: VecDeque<Vec<u8>>,
}

/// Borrowing counterpart to [`NextRun`] with an identical wire representation so the parent
/// can stream cached-run inputs to the child without cloning them.
#[derive(Debug, Serialize)]
pub struct NextRunRef<'a> {
    pub id: &'a str,
    pub input: &'a VecDeque<Vec<u8>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Output {
    pub public_values_stream: Vec<u8>,
    pub hints: Vec<(u64, Vec<u8>)>,
    pub global_clk: u64,
    pub clk: u64,
    pub exit_code: u32,
    pub public_value_digest: [u32; sp1_jit::PUBLIC_VALUE_DIGEST_WORDS],
}

/// Sentinel line emitted on stderr after each run so the parent's stderr reader thread
/// flushes all guest output lines before returning from a persistent-child run.
pub const STDERR_SYNC_SENTINEL: &str = "\x1eSP1_RUNNER_STDERR_SYNC\x1e";

#[cfg(test)]
mod tests {
    use super::{NextRun, NextRunRef};
    use std::collections::VecDeque;

    #[test]
    fn next_run_ref_matches_next_run_wire_format() {
        let mut input = VecDeque::new();
        input.push_back(vec![1, 2, 3, 4]);
        input.push_back(vec![]);
        input.push_back(vec![9; 128]);
        let owned = NextRun { id: "sp1_test_run".to_string(), input };
        let borrowed = NextRunRef { id: &owned.id, input: &owned.input };

        let owned_bytes = bincode::serialize(&Some(&owned)).expect("serialize NextRun");
        let borrowed_bytes = bincode::serialize(&Some(borrowed)).expect("serialize NextRunRef");
        assert_eq!(owned_bytes, borrowed_bytes);

        let decoded: Option<NextRun> =
            bincode::deserialize(&borrowed_bytes).expect("deserialize NextRun");
        assert_eq!(decoded, Some(owned));
    }
}
