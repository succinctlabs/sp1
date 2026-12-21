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

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NextRun {
    pub id: String,
    pub input: VecDeque<Vec<u8>>,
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
