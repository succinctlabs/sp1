use base64::{engine::general_purpose::URL_SAFE, Engine};
use sp1_core_executor::{
    publish_output_line, ExecutionError, MinimalTranspiler, Opcode, OutputConsumers, Program,
    UnsafeMemory, DEFAULT_MEMORY_LIMIT, DEFAULT_TRACE_CHUNK_SLOTS,
};
use sp1_core_executor_runner_binary::{Input, NextRunRef, Output, STDERR_SYNC_SENTINEL};
use sp1_jit::{
    memory::SharedMemory,
    shm::{ShmTraceRing, TraceResult},
    trace_capacity, MemValue, MinimalTrace, TraceChunkRaw,
};
use sp1_primitives::consts::MAX_JIT_LOG_ADDR;
use std::{
    collections::VecDeque,
    io::{BufRead, BufReader, BufWriter, Write},
    os::unix::process::ExitStatusExt,
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
    ptr::NonNull,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Condvar, Mutex,
    },
    thread::{self, JoinHandle},
    time::Duration,
};
use sysinfo::{Pid, System};

const MEMORY_MONITOR_INTERAL_MILLIS: u64 = 100;
const CONSUMER_TIMEOUT_MILLIS: u64 = 100;

struct StderrSync {
    state: Mutex<(u64, bool)>,
    cvar: Condvar,
}

impl StderrSync {
    fn new() -> Self {
        Self { state: Mutex::new((0, false)), cvar: Condvar::new() }
    }

    fn mark_run_flushed(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.0 += 1;
        self.cvar.notify_all();
    }

    fn mark_closed(&self) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        guard.1 = true;
        self.cvar.notify_all();
    }

    fn wait_for_run(&self, expected_run: u64) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while guard.0 < expected_run && !guard.1 {
            guard = self.cvar.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
    }
}

struct PersistentChild {
    child: Child,
    stdin: Option<BufWriter<ChildStdin>>,
    stdout: BufReader<ChildStdout>,
    log_thread: JoinHandle<()>,
    monitor: Arc<MonitorState>,
    stderr_sync: Arc<StderrSync>,
    runs_started: u64,
    running: bool,
}

impl PersistentChild {
    fn kill_and_reap(mut self) {
        self.monitor.stop.store(true, Ordering::SeqCst);
        drop(self.stdin.take());
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = self.log_thread.join();
    }
}

/// Minimal trace native executor that runs SP1 program in child process
pub struct MinimalExecutorRunner {
    input: Input,

    memory: SharedMemory,
    consumer: Option<ShmTraceRing>,

    process: Option<PersistentChild>,
    output: Option<Result<Output, ExecutionError>>,
    output_consumers: Arc<Mutex<OutputConsumers>>,

    global_clk: u64,
    clk: u64,
}

impl MinimalExecutorRunner {
    /// Create a new minimal executor and transpile the program.
    ///
    /// # Arguments
    ///
    /// * `program` - The program to execute.
    /// * `is_debug` - Whether to compile the program with debugging.
    /// * `max_trace_size` - The maximum trace size in terms of [`MemValue`]s. If not set tracing
    ///   will be disabled.
    /// * `memory_limit` - The memory limit bytes. If not set, the default value(24 GB) will be used.
    /// * `shm_slot_size` - Share trace ring buffer slot size
    #[must_use]
    pub fn new(
        program: Arc<Program>,
        is_debug: bool,
        max_trace_size: Option<u64>,
        memory_limit: u64,
        shm_slot_size: usize,
    ) -> Self {
        let id = format!("sp1_{}", URL_SAFE.encode(uuid::Uuid::new_v4().as_bytes()));
        let input = Input {
            program,
            is_debug,
            max_trace_size,
            input: VecDeque::new(),
            shm_slot_size,
            id,
            max_memory_size: 2_u64.pow(MAX_JIT_LOG_ADDR as u32) as usize,
            memory_limit,
        };
        let (memory, consumer) = create(&input);

        Self {
            input,
            consumer,
            memory,
            process: None,
            output: None,
            output_consumers: Arc::new(Mutex::new(OutputConsumers::default())),
            global_clk: 0,
            clk: 0,
        }
    }

    /// Redirect guest output to the configured channels.
    pub fn set_output_consumers(&mut self, consumers: OutputConsumers) {
        *self.output_consumers.lock().unwrap_or_else(|e| e.into_inner()) = consumers;
    }

    /// Create a new minimal executor with no tracing or debugging.
    #[must_use]
    pub fn simple(program: Arc<Program>) -> Self {
        // When no tracing is on, we don't need SHM slots.
        Self::new(program, false, None, DEFAULT_MEMORY_LIMIT, 0)
    }

    /// Create a new tracing minimal executor with default configs
    ///
    /// # Arguments
    ///
    /// * `program` - The program to execute.
    /// * `max_trace_size` - The maximum trace size in terms of [`MemValue`]s. If not set, it will
    ///   be set to 2 gb worth of memory events.
    #[must_use]
    pub fn simple_tracing(program: Arc<Program>, max_trace_size: u64) -> Self {
        Self::new(
            program,
            false,
            Some(max_trace_size),
            DEFAULT_MEMORY_LIMIT,
            DEFAULT_TRACE_CHUNK_SLOTS,
        )
    }

    /// Create a new minimal executor with debugging.
    #[must_use]
    pub fn debug(program: Arc<Program>) -> Self {
        // When no tracing is on, we don't need SHM slots.
        Self::new(program, true, None, DEFAULT_MEMORY_LIMIT, 0)
    }

    /// Add input to the executor.
    pub fn with_input(&mut self, input: &[u8]) {
        // Input can only be added when the current run hasn't been started yet.
        assert!(!self.process.as_ref().is_some_and(|p| p.running));
        self.input.input.push_back(input.to_vec());
    }

    /// Execute the program. Returning a trace chunk if the program has not completed.
    pub fn execute_chunk(&mut self) -> Option<TraceChunkRaw> {
        self.try_execute_chunk().expect("execute chunk")
    }

    fn ensure_running(&mut self) -> Result<(), ExecutionError> {
        // Fast path: reuse an idle persistent child process that already has this program
        // JIT-transpiled, avoiding child spawn, bincode Program serialization, and re-transpile.
        if let Some(proc) = self.process.as_mut() {
            if proc.running {
                return Ok(());
            }
            let next = NextRunRef { id: &self.input.id, input: &self.input.input };
            let send_ok = proc.stdin.as_mut().is_some_and(|writer| {
                bincode::serialize_into(&mut *writer, &Some(next)).is_ok() && writer.flush().is_ok()
            });
            if send_ok {
                self.input.input = VecDeque::new();
                proc.runs_started += 1;
                proc.running = true;
                return Ok(());
            }
            // Idle child died unexpectedly; reap and fall through to spawn a fresh child.
            if let Some(dead) = self.process.take() {
                dead.kill_and_reap();
            }
        }

        // Start a fresh child process.
        let (mut child, monitor) = spawn_restricted(
            Command::new(crate::binary::get_binary_path()),
            self.input.memory_limit,
        )
        .map_err(|e| ExecutionError::Other(format!("failed to spawn child process: {e}")))?;

        // Start draining stderr before sending input. The input write is blocking, so a
        // child that fills its stderr pipe first would deadlock the exchange; draining
        // from the start also preserves its diagnostics if it dies before reading input.
        let stderr = child.stderr.take().expect("open stderr");
        let id = self.input.id.clone();
        let output_consumers = self.output_consumers.clone();
        let stderr_sync = Arc::new(StderrSync::new());
        let stderr_sync_thread = stderr_sync.clone();
        let log_handle = thread::spawn(move || {
            let reader = BufReader::new(stderr);
            for l in reader.lines().map_while(Result::ok) {
                if l == STDERR_SYNC_SENTINEL {
                    stderr_sync_thread.mark_run_flushed();
                    continue;
                }
                let consumers = output_consumers.lock().unwrap_or_else(|e| e.into_inner()).clone();
                if !redirect_output(&consumers, &l) {
                    tracing::debug!("CHILD {}: {}", id, l);
                }
            }
            stderr_sync_thread.mark_closed();
        });

        // Send the initial program + input, keeping stdin and stdout open for subsequent runs.
        let stdin = child.stdin.take().expect("open stdin");
        let stdout = child.stdout.take().expect("open stdout");
        let mut writer = BufWriter::new(stdin);
        let send_result = match bincode::serialize_into(&mut writer, &self.input) {
            Ok(()) => writer.flush().map_err(|e| e.to_string()),
            Err(e) => Err(e.to_string()),
        };
        if let Err(send_err) = send_result {
            drop(writer);
            let _ = child.kill();
            let status = child.wait().expect("wait for child to exit");
            monitor.stop.store(true, Ordering::SeqCst);
            let _ = log_handle.join();
            let error = if status.success() {
                ExecutionError::Other(format!("failed sending input to child: {send_err}"))
            } else {
                child_exit_error(&status, &monitor)
            };
            self.output = Some(Err(error.clone()));
            return Err(error);
        }

        self.input.input = VecDeque::new();
        self.process = Some(PersistentChild {
            child,
            stdin: Some(writer),
            stdout: BufReader::new(stdout),
            log_thread: log_handle,
            monitor,
            stderr_sync,
            runs_started: 1,
            running: true,
        });
        Ok(())
    }

    /// Try executing the program, when errors happen, returns ExecutionError with more
    /// diagnosis information.
    pub fn try_execute_chunk(&mut self) -> Result<Option<TraceChunkRaw>, ExecutionError> {
        match &self.output {
            Some(Ok(_)) => return Ok(None),
            Some(Err(e)) => return Err(e.clone()),
            None => (),
        }

        self.ensure_running()?;

        if let Some(consumer) = &self.consumer {
            // Looking for the next chunk
            loop {
                match consumer.access(Duration::from_millis(CONSUMER_TIMEOUT_MILLIS)) {
                    TraceResult::Data(guard) => {
                        let chunk = unsafe { TraceChunkRaw::from_shm(guard) };
                        self.global_clk = chunk.global_clk_end();
                        self.clk = chunk.clk_end();

                        return Ok(Some(chunk));
                    }
                    TraceResult::Finished => {
                        self.wait_for_success()?;
                        return Ok(None);
                    }
                    TraceResult::Crashed(details) => {
                        // Process logs, they might provide insight into why the program crashed.
                        let mut proc = self.process.take().unwrap();
                        proc.monitor.stop.store(true, Ordering::SeqCst);
                        drop(proc.stdin.take());
                        let _ = proc.child.wait();
                        proc.log_thread.join().expect("wait for log thread to finish");
                        let opcode = match details.operation {
                            1 => Opcode::LD,
                            2 => Opcode::SD,
                            _ => Opcode::UNIMP,
                        };
                        let error = match details.signal {
                            libc::SIGSEGV => {
                                ExecutionError::InvalidMemoryAccess(opcode, details.addr)
                            }
                            // SIGILL: child hit a JIT `unimp` (see sp1-jit's unimp handler).
                            libc::SIGILL => ExecutionError::Unimplemented(),
                            _ => ExecutionError::Other(format!(
                                "Child native executor crashed, details: {details:?}"
                            )),
                        };

                        self.output = Some(Err(error.clone()));
                        return Err(error);
                    }
                    TraceResult::Timeout => {
                        // Consumer times out, we will need to check if child process is still running.
                        if let Some(status) =
                            self.process.as_mut().unwrap().child.try_wait().expect("try wait")
                        {
                            if status.success() {
                                // The child exited cleanly; read its output and drop the exited handle.
                                let res = self.wait_for_success();
                                if let Some(exited) = self.process.take() {
                                    exited.monitor.stop.store(true, Ordering::SeqCst);
                                    let _ = exited.log_thread.join();
                                }
                                res?;
                                return Ok(None);
                            }
                            // The child terminates with some errors. We still want to process logs.
                            let mut proc = self.process.take().unwrap();
                            proc.monitor.stop.store(true, Ordering::SeqCst);
                            drop(proc.stdin.take());
                            proc.log_thread.join().expect("wait for log thread to finish");
                            // Child process is terminated, let's find out why
                            if status.signal() == Some(libc::SIGBUS) {
                                tracing::warn!("SIGBUS signal is received, there is a chance /dev/shm is full!");
                            }
                            let error = child_exit_error(&status, &proc.monitor);
                            self.output = Some(Err(error.clone()));
                            return Err(error);
                        }
                        // Child process is still running, we spin and try again.
                        std::hint::spin_loop();
                    }
                }
            }
        } else {
            // Tracing mode is disabled, wait for run completion output
            self.wait_for_success()?;
            Ok(None)
        }
    }

    fn wait_for_success(&mut self) -> Result<(), ExecutionError> {
        // Read the run's output over stdout while keeping the persistent child alive for reuse.
        let output: Result<Output, _> = {
            let proc = self.process.as_mut().unwrap();
            bincode::deserialize_from(&mut proc.stdout)
        };

        match output {
            Ok(output) => {
                if let Some(proc) = self.process.as_mut() {
                    proc.stderr_sync.wait_for_run(proc.runs_started);
                    proc.running = false;
                }
                self.global_clk = output.global_clk;
                self.clk = output.clk;
                self.output = Some(Ok(output));
                Ok(())
            }
            // Child crashed or closed stdout prematurely: reap and map exit signal to typed error.
            Err(_) => {
                let mut proc = self.process.take().unwrap();
                drop(proc.stdin.take());
                let status = proc.child.wait().expect("wait for child to exit");
                proc.monitor.stop.store(true, Ordering::SeqCst);
                proc.log_thread.join().expect("wait for log thread to finish");
                let error = child_exit_error(&status, &proc.monitor);
                self.output = Some(Err(error.clone()));
                Err(error)
            }
        }
    }

    fn output(&self) -> &Output {
        self.output
            .as_ref()
            .expect("Process is still running")
            .as_ref()
            .expect("Process terminated with error state")
    }

    fn take_output(self) -> Output {
        self.output
            .clone()
            .expect("Process is still running")
            .expect("Process terminated with error state")
    }

    /// Get the registers of the JIT function.
    #[must_use]
    pub fn registers(&self) -> [u64; 32] {
        todo!()
    }

    /// Get the program counter of the JIT function.
    #[must_use]
    pub fn pc(&self) -> u64 {
        todo!()
    }

    /// Check if the program has halted.
    #[must_use]
    pub fn is_done(&self) -> bool {
        self.output.is_some()
    }

    /// Get the current value at an address.
    #[must_use]
    pub fn get_memory_value(&self, addr: u64) -> MemValue {
        unsafe { self.unsafe_memory().get(addr) }
    }

    /// Get the program of the JIT function.
    #[must_use]
    pub fn program(&self) -> Arc<Program> {
        self.input.program.clone()
    }

    /// Get the current clock of the JIT function.
    ///
    /// This clock is incremented by 8 or 256 depending on the instruction.
    #[must_use]
    pub fn clk(&self) -> u64 {
        self.clk
    }

    /// Get the global clock of the JIT function.
    ///
    /// This clock is incremented by 1 per instruction.
    #[must_use]
    pub fn global_clk(&self) -> u64 {
        self.global_clk
    }

    /// Get the exit code of the JIT function.
    #[must_use]
    pub fn exit_code(&self) -> u32 {
        self.output().exit_code
    }

    /// Get the public values stream of the JIT function.
    #[must_use]
    pub fn public_values_stream(&self) -> &Vec<u8> {
        &self.output().public_values_stream
    }

    /// Consume self, and return the public values stream.
    #[must_use]
    pub fn into_public_values_stream(self) -> Vec<u8> {
        self.take_output().public_values_stream
    }

    /// Get the public value digest words committed by the guest via `COMMIT` syscalls.
    #[must_use]
    pub fn public_value_digest(&self) -> [u32; sp1_jit::PUBLIC_VALUE_DIGEST_WORDS] {
        self.output().public_value_digest
    }

    /// Get the hints of the JIT function.
    #[must_use]
    pub fn hints(&self) -> &[(u64, Vec<u8>)] {
        &self.output().hints
    }

    /// Get the lengths of all the hints.
    #[must_use]
    pub fn hint_lens(&self) -> Vec<usize> {
        self.output().hints.iter().map(|(_, hint)| hint.len()).collect()
    }

    /// Get the page protection record for a specific page index.
    /// The native executor does not track page protection, so this always returns None.
    #[must_use]
    pub fn get_page_prot_record(&self, _page_idx: u64) -> Option<sp1_jit::PageProtValue> {
        None
    }

    /// Get an unsafe memory view of the JIT function.
    ///
    /// This allows reading without lifetime and mutability constraints.
    #[must_use]
    #[allow(clippy::cast_ptr_alignment)]
    pub fn unsafe_memory(&self) -> UnsafeMemory {
        let entry_ptr = self.memory.as_ptr() as *mut MemValue;
        UnsafeMemory::new(NonNull::new(entry_ptr).unwrap())
    }

    pub fn reset(&mut self) {
        // Only kill the child if a previous run was aborted mid-flight; if the previous run
        // completed cleanly (`running == false`), keep the transpiled child alive for reuse.
        if self.process.as_ref().is_some_and(|p| p.running) {
            if let Some(proc) = self.process.take() {
                proc.kill_and_reap();
            }
        }
        self.output = None;
        self.input.input = VecDeque::new();
        self.input.id = format!("sp1_{}", URL_SAFE.encode(uuid::Uuid::new_v4().as_bytes()));

        let (memory, consumer) = create(&self.input);
        self.memory = memory;
        self.consumer = consumer;

        self.global_clk = 0;
        self.clk = 0;
    }
}

fn redirect_output(consumers: &OutputConsumers, line: &str) -> bool {
    let (sender, content) = if let Some(content) = line.strip_prefix("stdout: ") {
        (&consumers.stdout, content)
    } else if let Some(content) = line.strip_prefix("stderr: ") {
        (&consumers.stderr, content)
    } else {
        return false;
    };
    let Some(sender) = sender else {
        return false;
    };

    publish_output_line(sender, content)
}

// Create partial field variables, so the common logic can be shared
// between `MinimalExecutor::new` and `MinimalExecutor::reset`.
fn create(input: &Input) -> (SharedMemory, Option<ShmTraceRing>) {
    let transpiler =
        MinimalTranspiler::new(input.max_memory_size, input.is_debug, input.max_trace_size);
    let memory_buffer_size = transpiler.memory_buffer_size();
    let memory = SharedMemory::create_readonly(&input.id, memory_buffer_size)
        .expect("create shm file for memory");

    let trace_buf_size = trace_capacity(input.max_trace_size);
    let consumer = if trace_buf_size > 0 {
        Some(
            ShmTraceRing::create(&input.id, input.shm_slot_size, trace_buf_size)
                .expect("create shm file for traces"),
        )
    } else {
        None
    };

    (memory, consumer)
}

/// State shared between the RSS monitor thread and the parent's child-reaping paths.
///
/// `killed` attributes a `SIGKILL` to our monitor; `rss_bytes` is the RSS reading that
/// triggered the kill. `stop` is set by the parent when it reaps or kills the child,
/// narrowing the window in which the monitor could kill a recycled PID.
struct MonitorState {
    killed: AtomicBool,
    rss_bytes: AtomicU64,
    stop: AtomicBool,
}

/// Maps a dead child's exit status to a typed [`ExecutionError`] instead of panicking.
///
/// A `SIGKILL` is split by `monitor.killed`: if our RSS monitor sent it, the sampled RSS
/// exceeded the limit ([`ExecutionError::KilledByMemoryMonitor`]); otherwise it was an
/// external kill, e.g. the OS OOM-killer ([`ExecutionError::ChildKilled`]).
fn child_exit_error(status: &std::process::ExitStatus, monitor: &MonitorState) -> ExecutionError {
    match (status.code(), status.signal()) {
        (_, Some(libc::SIGKILL)) if monitor.killed.load(Ordering::SeqCst) => {
            ExecutionError::KilledByMemoryMonitor(
                monitor.rss_bytes.load(Ordering::SeqCst) / 1024 / 1024,
            )
        }
        (_, Some(libc::SIGKILL)) => ExecutionError::ChildKilled(),
        (_, Some(libc::SIGILL)) => ExecutionError::Unimplemented(),
        (code, signal) => ExecutionError::Other(format!(
            "Child native executor terminated abnormally, code: {code:?}, signal: {signal:?}"
        )),
    }
}

/// Spawns a process with piped I/O and an RSS memory monitor thread.
fn spawn_restricted(
    mut cmd: Command,
    limit_bytes: u64,
) -> std::io::Result<(Child, Arc<MonitorState>)> {
    cmd.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped());

    // Disable core dumps for the child by temporarily zeroing RLIMIT_CORE in the
    // parent (inherited via posix_spawn). Avoids pre_exec which forces fork().
    let child = unsafe {
        let mut old_limit: libc::rlimit = std::mem::zeroed();
        libc::getrlimit(libc::RLIMIT_CORE, &mut old_limit);

        let zero = libc::rlimit { rlim_cur: 0, rlim_max: 0 };
        libc::setrlimit(libc::RLIMIT_CORE, &zero);
        let result = cmd.spawn();
        libc::setrlimit(libc::RLIMIT_CORE, &old_limit);

        result
    }?;
    let child_pid = child.id();

    let monitor_state = Arc::new(MonitorState {
        killed: AtomicBool::new(false),
        rss_bytes: AtomicU64::new(0),
        stop: AtomicBool::new(false),
    });
    let monitor = monitor_state.clone();

    // Start the Background Memory Monitor (The Enforcer)
    thread::spawn(move || {
        let mut sys = System::new();
        let pid = Pid::from_u32(child_pid);
        let poll_interval = Duration::from_millis(MEMORY_MONITOR_INTERAL_MILLIS);

        loop {
            if monitor.stop.load(Ordering::SeqCst) {
                break; // The parent is done with the child; a later poll could hit a recycled PID.
            }

            // Refresh only this specific process for performance
            if !sys.refresh_process(pid) {
                break; // Process is finished or gone
            }

            if let Some(proc) = sys.process(pid) {
                // .memory() returns the Resident Set Size (RSS) in bytes
                let current_rss = proc.memory();

                if current_rss > limit_bytes && !monitor.stop.load(Ordering::SeqCst) {
                    tracing::warn!(
                        "Monitor: PID {} exceeded limit ({} MB > {} MB). Sending SIGKILL.",
                        child_pid,
                        current_rss / 1024 / 1024,
                        limit_bytes / 1024 / 1024
                    );

                    // Record the reading and flag before killing so the kill is attributable
                    // to us, not the OOM-killer.
                    monitor.rss_bytes.store(current_rss, Ordering::SeqCst);
                    monitor.killed.store(true, Ordering::SeqCst);
                    // Kill the process immediately
                    unsafe {
                        libc::kill(child_pid as i32, libc::SIGKILL);
                    }
                    break;
                }
            }
            thread::sleep(poll_interval);
        }
    });
    Ok((child, monitor_state))
}

impl Drop for MinimalExecutorRunner {
    fn drop(&mut self) {
        if let Some(proc) = self.process.take() {
            proc.kill_and_reap();
        }
    }
}

#[cfg(test)]
mod child_exit_error_tests {
    use super::child_exit_error;
    use super::MonitorState;
    use sp1_core_executor::ExecutionError;
    use std::os::unix::process::ExitStatusExt;
    use std::process::ExitStatus;
    use std::sync::atomic::{AtomicBool, AtomicU64};

    // A wait()-style status for a process killed by `signal` (low 7 bits on Unix).
    fn signaled(signal: i32) -> ExitStatus {
        ExitStatus::from_raw(signal)
    }

    fn monitor(killed: bool, rss_bytes: u64) -> MonitorState {
        MonitorState {
            killed: AtomicBool::new(killed),
            rss_bytes: AtomicU64::new(rss_bytes),
            stop: AtomicBool::new(false),
        }
    }

    #[test]
    fn sigkill_by_our_monitor_carries_the_rss_reading() {
        // Our RSS monitor sent the SIGKILL at a 25 GiB reading.
        assert!(matches!(
            child_exit_error(&signaled(libc::SIGKILL), &monitor(true, 25 * 1024 * 1024 * 1024)),
            ExecutionError::KilledByMemoryMonitor(25600)
        ));
    }

    #[test]
    fn external_sigkill_is_child_killed() {
        // OOM-killer / external SIGKILL
        assert!(matches!(
            child_exit_error(&signaled(libc::SIGKILL), &monitor(false, 0)),
            ExecutionError::ChildKilled()
        ));
    }

    #[test]
    fn sigill_is_unimplemented() {
        assert!(matches!(
            child_exit_error(&signaled(libc::SIGILL), &monitor(false, 0)),
            ExecutionError::Unimplemented()
        ));
    }
}
