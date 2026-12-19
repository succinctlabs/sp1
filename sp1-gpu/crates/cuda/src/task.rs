use std::{
    alloc::Layout,
    ffi::c_void,
    future::{Future, IntoFuture},
    mem::MaybeUninit,
    ops::Deref,
    pin::Pin,
    ptr::{self, NonNull},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex, OnceLock, Weak,
    },
    task::{Context, Poll},
    time::Duration,
};

use futures::{future::MapOkOrElse, TryFutureExt};
use pin_project::pin_project;
use slop_alloc::{
    mem::{CopyDirection, CopyError, DeviceMemory},
    AllocError, Allocator, Backend, Buffer, Slice,
};
use slop_futures::queue::{AcquireWorkerError, TryAcquireWorkerError, Worker, WorkerQueue};
use sp1_gpu_sys::runtime::{
    cuda_device_get_default_mem_pool, cuda_free_async, cuda_malloc_async,
    cuda_mem_pool_set_release_threshold, cuda_stream_synchronize, CudaDevice, CudaMemPool,
    CudaStreamHandle, Dim3, KernelPtr,
};
use thiserror::Error;
use tokio::{sync::oneshot, task::JoinHandle};

use crate::{cuda_memory_info, DeviceCopy, PinnedBuffer, ToDevice};

use super::{
    stream::{StreamRef, INTERVAL_MS},
    sync::CudaSend,
    CudaError, CudaEvent, CudaStream, IntoDevice, StreamCallbackFuture,
};

const DEFAULT_NUM_TASKS: usize = 64;
const H2D_STAGING_HALF_BYTES: usize = 64 * 1024;
const LARGE_H2D_STAGING_HALF_BYTES: usize = 2 * 1024 * 1024;
const NUM_LARGE_H2D_RINGS: usize = 4;
const D2H_STAGING_BYTES: usize = 64 * 1024;
const LARGE_D2H_STAGING_HALF_BYTES: usize = 2 * 1024 * 1024;
const NUM_LARGE_D2H_RINGS: usize = 4;

static GLOBAL_TASK_POOL: OnceLock<Arc<TaskPool>> = OnceLock::new();

static POOL_ID: AtomicUsize = AtomicUsize::new(0);

pub struct TaskPoolBuilder {
    device: CudaDevice,
    mem_release_threshold: u64,
    capacity: Option<usize>,
}

pub(crate) fn global_task_pool() -> &'static Arc<TaskPool> {
    GLOBAL_TASK_POOL.get_or_init(|| Arc::new(TaskPoolBuilder::new().build().unwrap()))
}

pub struct SpawnHandle<T> {
    handle: JoinHandle<Result<T, CudaError>>,
}

impl<T> SpawnHandle<T> {
    pub fn abort(&self) {
        self.handle.abort();
    }
}

#[derive(Debug, Error)]
pub enum SpawnError {
    #[error("join handle panicked with error: {0}")]
    JoinError(#[from] tokio::task::JoinError),
    #[error("cuda error: {0}")]
    CudaError(#[from] CudaError),
    #[error("failed to acquire a task from the pool")]
    TaskSpawnError(#[from] TaskSpawnError),
}

fn map_ok_value<T>(e: Result<T, CudaError>) -> Result<T, SpawnError> {
    e.map_err(SpawnError::CudaError)
}

fn map_err_value<T>(e: tokio::task::JoinError) -> Result<T, SpawnError> {
    Err(SpawnError::JoinError(e))
}

impl<T> IntoFuture for SpawnHandle<T> {
    type Output = Result<T, SpawnError>;

    type IntoFuture = MapOkOrElse<
        JoinHandle<Result<T, CudaError>>,
        fn(Result<T, CudaError>) -> Result<T, SpawnError>,
        fn(tokio::task::JoinError) -> Result<T, SpawnError>,
    >;

    fn into_future(self) -> Self::IntoFuture {
        self.handle.map_ok_or_else(map_err_value, map_ok_value)
    }
}

pub fn spawn<F, Fut>(f: F) -> SpawnHandle<Fut::Output>
where
    F: FnOnce(TaskScope) -> Fut + Send + 'static,
    Fut: Future + Send + 'static,
    Fut::Output: Send + 'static,
{
    let pool = global_task_pool();
    pool.spawn(f)
}

/// Run a task on the task pool.
///
/// The future returned by this function will wait for the task to finish.
pub async fn run_in_place<F, Fut, R>(f: F) -> TaskHandle<R>
where
    F: FnOnce(TaskScope) -> Fut,
    Fut: Future<Output = R>,
{
    let pool = global_task_pool();
    pool.run(f).await
}

/// Run a task on the task pool.
///
/// The future returned by this function will wait for the task to finish.
pub fn run_sync_in_place<F, R>(f: F) -> Result<R, CudaError>
where
    F: FnOnce(TaskScope) -> R,
{
    let pool = global_task_pool();
    pool.run_sync(f)
}

#[derive(Debug, Clone, Error)]
pub enum TaskPoolBuildError {
    #[error("failed to create CUDA stream: {0}")]
    StreamCreationFailed(CudaError),

    #[error("failed to create CUDA event: {0}")]
    EventCreationFailed(CudaError),

    #[error("failed to push task back into pool")]
    PushTaskFailed,
}

#[derive(Debug, Clone, Error)]
pub enum GlobalTaskPoolBuildError {
    #[error("failed to build global task pool")]
    BuildFailed(#[from] TaskPoolBuildError),
    #[error("global task pool already initialized")]
    AlreadyInitialized,
}

impl TaskPoolBuilder {
    pub fn new() -> Self {
        Self { capacity: None, device: CudaDevice(0), mem_release_threshold: u64::MAX }
    }

    pub fn num_tasks(mut self, num_tasks: usize) -> Self {
        self.capacity = Some(num_tasks);
        self
    }

    pub fn device(mut self, device: CudaDevice) -> Self {
        assert!(device.0 == 0, "only device 0 is supported at the moment");
        self.device = device;
        self
    }

    /// Sets the memory release threshold for the associated device.
    ///
    /// # Warning
    /// This setting will affect the memory release threshold for the entire device, not just the
    /// current task pool being built.
    pub fn mem_release_threshold(mut self, threshold: u64) -> Self {
        self.mem_release_threshold = threshold;
        self
    }

    fn allocate_new_id(&self) -> usize {
        let id = POOL_ID.fetch_add(1, Ordering::Relaxed);
        if id > usize::MAX / 2 {
            std::process::abort();
        }
        id
    }

    pub fn build(self) -> Result<TaskPool, TaskPoolBuildError> {
        let id = self.allocate_new_id();
        let num_tasks = self.capacity.unwrap_or(DEFAULT_NUM_TASKS);

        // Set the memory release threshold
        unsafe {
            let mut mem_pool = CudaMemPool(ptr::null_mut());
            CudaError::result_from_ffi(cuda_device_get_default_mem_pool(
                &mut mem_pool,
                self.device,
            ))
            .unwrap();
            CudaError::result_from_ffi(cuda_mem_pool_set_release_threshold(
                mem_pool,
                self.mem_release_threshold,
            ))
            .unwrap();
        };

        let mut tasks = Vec::with_capacity(num_tasks);
        for (i, _) in (0..num_tasks).enumerate() {
            let stream = CudaStream::create().map_err(TaskPoolBuildError::StreamCreationFailed)?;
            let end_event = CudaEvent::create().map_err(TaskPoolBuildError::EventCreationFailed)?;
            let h2d_staging =
                Mutex::new(H2dStagingRing::new().map_err(TaskPoolBuildError::EventCreationFailed)?);
            let d2h_staging =
                Mutex::new(D2hStaging::new().map_err(TaskPoolBuildError::EventCreationFailed)?);
            tasks.push(Task { owner_id: id, id: i, stream, end_event, h2d_staging, d2h_staging });
        }

        // Pre-warm the CUDA default mempool once at startup so subsequent `cudaMallocAsync` calls
        // reuse already-mapped pool slabs instead of triggering synchronous driver `cuMemCreate` /
        // `cuMemMap` stalls mid-proof. `cuda_pool_available_memory()` counts `reserved - used` as
        // available, so pre-warming preserves permit accounting on both 24 GiB and 32 GiB GPUs.
        if self.mem_release_threshold > 0 && !tasks.is_empty() {
            if let Ok((free, total)) = cuda_memory_info() {
                let default_prewarm_mib: usize = if total >= 28usize << 30 {
                    25_600
                } else if total >= 20usize << 30 {
                    18_432
                } else {
                    0
                };
                let prewarm_mib = std::env::var("SP1_CUDA_PREWARM_MIB")
                    .ok()
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(default_prewarm_mib);
                let reserve = if total >= 28usize << 30 { 3usize << 30 } else { 2usize << 30 };
                let max_safe = free.saturating_sub(reserve);
                let prewarm_bytes = (prewarm_mib << 20).min(max_safe) & !((256usize << 20) - 1);
                if prewarm_bytes > 0 {
                    unsafe {
                        let stream_handle = tasks[0].stream.0;
                        let mut ptr: *mut c_void = ptr::null_mut();
                        if CudaError::result_from_ffi(cuda_malloc_async(
                            &mut ptr as *mut *mut c_void,
                            prewarm_bytes,
                            stream_handle,
                        ))
                        .is_ok()
                            && !ptr.is_null()
                        {
                            let _ = CudaError::result_from_ffi(cuda_free_async(ptr, stream_handle));
                            let _ =
                                CudaError::result_from_ffi(cuda_stream_synchronize(stream_handle));
                        }
                    }
                }
            }
        }

        let inner = Arc::new(WorkerQueue::new(tasks));

        Ok(TaskPool { inner })
    }

    pub fn build_global(self) -> Result<(), GlobalTaskPoolBuildError> {
        let pool = self.build()?;
        GLOBAL_TASK_POOL
            .set(Arc::new(pool))
            .map_err(|_| GlobalTaskPoolBuildError::AlreadyInitialized)
    }
}

impl Default for TaskPoolBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct TaskPool {
    inner: Arc<WorkerQueue<Task>>,
}

struct OwnedTask {
    inner: Worker<Task>,
}

impl std::fmt::Debug for OwnedTask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "OwnedTask {{ inner: {:?} }}", self.inner.deref())
    }
}

#[derive(Debug, Error)]
#[error("failed to acquire a task from the pool")]
pub enum TaskSpawnError {
    AcquireError(#[from] AcquireWorkerError),
}

#[derive(Debug, Error)]
#[error("failed to acquire a task from the pool")]
pub enum TrySpawnError {
    TryAcquireError(#[from] TryAcquireWorkerError),
}

impl TaskPool {
    async fn task(inner: Arc<WorkerQueue<Task>>) -> Result<OwnedTask, TaskSpawnError> {
        let worker = inner.clone().pop().await.map_err(TaskSpawnError::AcquireError)?;
        Ok(OwnedTask { inner: worker })
    }

    fn try_task(inner: Arc<WorkerQueue<Task>>) -> Result<OwnedTask, TrySpawnError> {
        let worker = inner.clone().try_pop().map_err(TrySpawnError::TryAcquireError)?;
        Ok(OwnedTask { inner: worker })
    }

    /// Spawn a task on the task pool.
    ///
    /// This function will not block the current thread.
    pub fn spawn<F, Fut>(&self, f: F) -> SpawnHandle<Fut::Output>
    where
        F: FnOnce(TaskScope) -> Fut + Send + 'static,
        Fut: Future + Send + 'static,
        Fut::Output: Send + 'static,
    {
        let queue = self.inner.clone();
        let handle = tokio::spawn(async move {
            let task = TaskPool::task(queue).await.expect("failed to acquire a task from the pool");
            task.run(f).await.await
        });
        SpawnHandle { handle }
    }

    pub fn spawn_blocking<F, R>(&self, f: F) -> SpawnHandle<R>
    where
        F: FnOnce(TaskScope) -> R + Send + 'static,
        R: Send + 'static,
    {
        let queue = self.inner.clone();
        let handle = tokio::task::spawn_blocking(move || {
            let task = TaskPool::try_task(queue).expect("failed to acquire a task from the pool");
            let task = Arc::new(task);
            task.run_sync(f)
        });
        SpawnHandle { handle }
    }

    /// Run a task on the task pool.
    ///
    /// The future returned by this function will wait for the task to finish.
    pub async fn run<F, Fut, R>(&self, f: F) -> TaskHandle<R>
    where
        F: FnOnce(TaskScope) -> Fut,
        Fut: Future<Output = R>,
    {
        let queue = self.inner.clone();
        let task = TaskPool::task(queue).await.expect("failed to acquire a task from the pool");
        task.run(f).await
    }

    pub fn run_sync<F, R>(&self, f: F) -> Result<R, CudaError>
    where
        F: FnOnce(TaskScope) -> R,
    {
        let queue = self.inner.clone();
        let task = TaskPool::try_task(queue).expect("failed to acquire a task from the pool");
        let task = Arc::new(task);
        task.run_sync(f)
    }
}

#[derive(Debug)]
pub struct TaskScope(Weak<OwnedTask>);

impl Clone for TaskScope {
    fn clone(&self) -> Self {
        TaskScope(self.0.clone())
    }
}

impl Deref for TaskScope {
    type Target = Task;

    #[inline]
    fn deref(&self) -> &Self::Target {
        unsafe { &(*self.0.as_ptr()).inner }
    }
}

unsafe impl Backend for TaskScope {}

unsafe extern "C" fn sleep(ptr: *mut c_void) {
    let time = unsafe { Box::from_raw(ptr as *mut Duration) };
    std::thread::sleep(*time);
}

unsafe extern "C" fn sync_host(ptr: *mut c_void) {
    let tx = unsafe { Box::from_raw(ptr as *mut oneshot::Sender<bool>) };
    let _ = tx.send(true);
}

impl TaskScope {
    /// Allocates a buffer in this scope on the device.
    ///
    /// This call is not blocking. Upon successful completion, it will return a buffer with a memory
    /// that is guaranteed to be available in the scope of the task but without any absolute
    /// guarantee relative to the host or any other task.
    ///
    /// Other tasks may try to allocate memory concurrently. In order to guarantee enough memory
    /// for all expected work, the user must ensure some limit on task calls by e.g. using a
    /// semaphore.
    #[inline]
    pub fn alloc<T>(&self, capacity: usize) -> Buffer<T, Self> {
        Buffer::with_capacity_in(capacity, self.clone())
    }

    /// Tries to allocate a buffer in this scope on the device.
    #[inline]
    pub fn try_alloc<T>(
        &self,
        capacity: usize,
    ) -> Result<Buffer<T, Self>, slop_alloc::TryReserveError> {
        Buffer::try_with_capacity_in(capacity, self.clone())
    }

    /// Launches a host function in this task.
    ///
    /// # Safety
    ///
    /// The function essentially executes an extern call in `C`. The safety assumption of an extern.  
    /// The user must ensure the pointer is valid and that the data remains valid as this call will
    /// be asynchronous.
    #[inline]
    pub unsafe fn launch_host_fn(
        &self,
        host_fn: unsafe extern "C" fn(*mut c_void),
        data: *mut c_void,
    ) -> Result<(), CudaError> {
        self.launch_host_fn_uncheked(Some(host_fn), data)
    }

    /// Launches a kernel in this task.
    ///
    /// # Safety
    /// The caller must ensure that:
    /// - The kernel ptr is valid.
    /// - The arguments are passed correctly across the FFI interface.
    /// - The data lives whitin the scope of the current task.
    pub unsafe fn launch_kernel(
        &self,
        kernel: KernelPtr,
        grid_dim: impl Into<Dim3>,
        block_dim: impl Into<Dim3>,
        args: &[*mut c_void],
        shared_mem: usize,
    ) -> Result<(), CudaError> {
        self.stream().launch_kernel(kernel, grid_dim, block_dim, args, shared_mem)
    }

    /// Returns the raw `cudaStream_t` (`CUstream`) handle for this task's stream.
    #[inline]
    pub fn raw_stream(&self) -> *mut c_void {
        unsafe { self.stream().raw_handle() }
    }

    /// Sends the CUDA task to sleep for **at least** the given duration.
    ///
    /// This function will not block the calling host thread. The function does a small allocation
    /// so the sleep time might be slightly longer than the given duration for very short times.
    pub fn sleep(&self, time: Duration) {
        let time_ptr = Box::into_raw(Box::new(time));
        unsafe {
            self.launch_host_fn(sleep, time_ptr as *mut c_void).unwrap();
        }
    }

    /// Copies data between slices using CudaMemCpyAsync
    ///
    /// # Safety
    /// The caller must ensure that the data is valid and that the data remains valid as this call
    pub unsafe fn copy<T: DeviceCopy>(
        &self,
        dst: &mut Slice<T, Self>,
        src: &Slice<T, Self>,
    ) -> Result<(), CopyError> {
        dst.copy_from_slice(src, self)
    }

    /// Asynchronously copies `size` bytes from pinned host memory `src` into device memory `dst`
    /// on this task's stream without synchronizing the host thread.
    ///
    /// # Safety
    /// `src` must point to valid pinned host memory that remains alive and unmodified until the
    /// stream completes this copy, and `dst` must point to at least `size` bytes of valid device
    /// memory on this stream.
    #[inline]
    pub unsafe fn copy_from_pinned_host_async(
        &self,
        src: *const u8,
        dst: *mut u8,
        size: usize,
    ) -> Result<(), CopyError> {
        if size == 0 {
            return Ok(());
        }
        self.stream.copy_nonoverlapping(src, dst, size, CopyDirection::HostToDevice)
    }

    /// Waits for all work enqueued so far in this task to finish.
    ///
    /// This function can be useful in case there is work to be enqueued but for some reason this
    /// work cannot be done using [Self::launch_host_fn].
    pub async fn synchronize(&self) -> Result<(), CudaError> {
        let (tx, mut rx) = oneshot::channel::<bool>();
        let mut interval = tokio::time::interval(Duration::from_millis(INTERVAL_MS));

        // Launch the host function to signal the main thread that the task is done
        let tx = Box::new(tx);
        let tx_ptr = Box::into_raw(tx);
        unsafe {
            self.launch_host_fn(sync_host, tx_ptr as *mut c_void)?;
        }

        // Wait for the host function to signal the main thread that the task is done while
        // simultaneously polling the stream in the interval to catch any errors.
        loop {
            tokio::select! {
                _ = interval.tick() => {
                     match unsafe { self.stream().query() } {
                        Ok(()) => {break;}
                        Err(CudaError::NotReady) => {}
                        Err(e) => {
                            return Err(e);
                        }

                    }
                }
                _ = &mut rx => {
                    break;
                }
            }
        }

        Ok(())
    }

    /// Enqueues a host-side notification on this stream that resolves when all previously
    /// enqueued stream operations complete, without blocking the caller or stalling the stream.
    pub fn on_stream_complete(&self) -> Result<oneshot::Receiver<bool>, CudaError> {
        let (tx, rx) = oneshot::channel::<bool>();
        let tx_ptr = Box::into_raw(Box::new(tx));
        if let Err(e) = unsafe { self.launch_host_fn(sync_host, tx_ptr as *mut c_void) } {
            unsafe {
                drop(Box::from_raw(tx_ptr));
            }
            return Err(e);
        }
        Ok(rx)
    }

    /// Joins this task into another task.
    ///
    /// The other task will wait for the current task to finish.
    #[inline]
    unsafe fn join(self, parent: &TaskScope) -> Result<(), CudaError> {
        parent.stream.wait_unchecked(&self.end_event)
    }

    /// Copies data from the host to the device.
    #[inline]
    pub fn into_device<T: IntoDevice>(&self, data: T) -> Result<T::Output, CopyError> {
        T::into_device_in(data, self)
    }

    #[inline]
    pub fn to_device<T: ToDevice>(&self, data: &T) -> Result<T::Output, CopyError> {
        T::to_device_in(data, self)
    }

    /// Waits for all work enqueued so far in this task to finish.
    ///
    /// This function can be useful in case there is work to be enqueued but for some reason this
    /// work cannot be done using [Self::launch_host_fn].
    #[inline]
    pub fn synchronize_blocking(&self) -> Result<(), CudaError> {
        // The access to the stream is safe and therefore synchronize is safe.
        unsafe { self.stream_synchronize() }
    }

    /// # Safety
    pub unsafe fn handle(&self) -> CudaStreamHandle {
        self.stream.0
    }

    pub fn owner(&self) -> TaskPool {
        TaskPool { inner: self.0.upgrade().unwrap().inner.owner().clone() }
    }

    fn owner_queue(&self) -> Arc<WorkerQueue<Task>> {
        self.0.upgrade().unwrap().inner.owner().clone()
    }

    /// Spawns a new task from the current task pool.
    ///
    /// The task starting point will have a "happens before" relationship with the current task when
    /// the spawn is called. The handle can be used to wait for the child task to finish.
    pub fn spawn<F, Fut>(&self, f: F) -> SpawnHandle<Fut::Output>
    where
        F: FnOnce(TaskScope) -> Fut + Send + 'static,
        Fut: Future + Send + 'static,
        Fut::Output: CudaSend + 'static,
    {
        let parent = self.clone();
        let handle = tokio::spawn(async move { parent.run_in_place(f).await });
        SpawnHandle { handle }
    }

    /// Runs a task in place in a new stream.
    ///
    /// Awaiting this task will peform the device calls and synchronize the end of this task to
    /// the parent, but does not do host synchronization.
    pub async fn run_in_place<F, Fut>(&self, f: F) -> Result<Fut::Output, CudaError>
    where
        F: FnOnce(TaskScope) -> Fut,
        Fut: Future,
        Fut::Output: CudaSend,
    {
        let parent = self.clone();
        let task = TaskPool::task(parent.owner_queue()).await.unwrap();
        unsafe {
            // Use the task's end event to synchronize the parent task.
            // This is safe because this is the first time this task is being run so we know
            // there are no other copies that record anything on this event at the same time.
            parent.stream.record_unchecked(&task.inner.end_event)?;
            task.inner.stream.wait_unchecked(&task.inner.end_event)?
        };
        let handle = task.run(f).await;
        handle.join(&parent)
    }
}

impl StreamRef for TaskScope {
    #[inline]
    unsafe fn stream(&self) -> &CudaStream {
        &self.stream
    }
}

struct H2dStagingRing {
    buf: PinnedBuffer<u8>,
    half_events: [CudaEvent; 2],
    half_in_use: [bool; 2],
    cur_half: usize,
    offset: usize,
}

impl std::fmt::Debug for H2dStagingRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("H2dStagingRing")
            .field("cur_half", &self.cur_half)
            .field("offset", &self.offset)
            .finish()
    }
}

impl H2dStagingRing {
    fn new() -> Result<Self, CudaError> {
        Ok(Self {
            buf: PinnedBuffer::with_capacity(2 * H2D_STAGING_HALF_BYTES),
            half_events: [CudaEvent::create()?, CudaEvent::create()?],
            half_in_use: [false, false],
            cur_half: 0,
            offset: 0,
        })
    }

    #[inline]
    unsafe fn stage_and_copy(
        &mut self,
        stream: &CudaStream,
        src: *const u8,
        dst: *mut u8,
        size: usize,
    ) -> Result<(), CopyError> {
        let aligned = size.next_multiple_of(16);
        if self.offset + aligned > H2D_STAGING_HALF_BYTES {
            stream.record_unchecked(&self.half_events[self.cur_half]).map_err(|_| CopyError)?;
            self.half_in_use[self.cur_half] = true;
            self.cur_half ^= 1;
            self.offset = 0;
            if self.half_in_use[self.cur_half] {
                self.half_events[self.cur_half].synchronize().map_err(|_| CopyError)?;
                self.half_in_use[self.cur_half] = false;
            }
        }
        let staged =
            self.buf.as_mut_ptr().add(self.cur_half * H2D_STAGING_HALF_BYTES + self.offset);
        ptr::copy_nonoverlapping(src, staged, size);
        stream.copy_nonoverlapping(staged, dst, size, CopyDirection::HostToDevice)?;
        self.offset += aligned;
        Ok(())
    }
}

struct LargeH2dStagingRing {
    buf: PinnedBuffer<u8>,
    half_events: [CudaEvent; 2],
    half_in_use: [bool; 2],
    cur_half: usize,
}

impl LargeH2dStagingRing {
    fn new() -> Result<Self, CudaError> {
        Ok(Self {
            buf: PinnedBuffer::with_capacity(2 * LARGE_H2D_STAGING_HALF_BYTES),
            half_events: [CudaEvent::create()?, CudaEvent::create()?],
            half_in_use: [false, false],
            cur_half: 0,
        })
    }

    #[inline]
    unsafe fn stage_and_copy_chunked(
        &mut self,
        stream: &CudaStream,
        src: *const u8,
        dst: *mut u8,
        size: usize,
    ) -> Result<(), CopyError> {
        let mut off = 0usize;
        while off < size {
            let chunk = (size - off).min(LARGE_H2D_STAGING_HALF_BYTES);
            let h = self.cur_half;
            if self.half_in_use[h] {
                self.half_events[h].synchronize().map_err(|_| CopyError)?;
                self.half_in_use[h] = false;
            }
            let staged = self.buf.as_mut_ptr().add(h * LARGE_H2D_STAGING_HALF_BYTES);
            ptr::copy_nonoverlapping(src.add(off), staged, chunk);
            stream.copy_nonoverlapping(staged, dst.add(off), chunk, CopyDirection::HostToDevice)?;
            stream.record_unchecked(&self.half_events[h]).map_err(|_| CopyError)?;
            self.half_in_use[h] = true;
            self.cur_half ^= 1;
            off += chunk;
        }
        Ok(())
    }
}

static LARGE_H2D_POOL: OnceLock<[Mutex<LargeH2dStagingRing>; NUM_LARGE_H2D_RINGS]> =
    OnceLock::new();
static LARGE_H2D_RR: AtomicUsize = AtomicUsize::new(0);

fn large_h2d_pool() -> &'static [Mutex<LargeH2dStagingRing>; NUM_LARGE_H2D_RINGS] {
    LARGE_H2D_POOL.get_or_init(|| {
        std::array::from_fn(|_| {
            Mutex::new(LargeH2dStagingRing::new().expect("failed to init large H2D staging ring"))
        })
    })
}

#[inline]
unsafe fn stage_and_copy_large_h2d(
    stream: &CudaStream,
    src: *const u8,
    dst: *mut u8,
    size: usize,
) -> Result<(), CopyError> {
    let pool = large_h2d_pool();
    let start = LARGE_H2D_RR.fetch_add(1, Ordering::Relaxed) % NUM_LARGE_H2D_RINGS;
    for i in 0..NUM_LARGE_H2D_RINGS {
        if let Ok(mut ring) = pool[(start + i) % NUM_LARGE_H2D_RINGS].try_lock() {
            return ring.stage_and_copy_chunked(stream, src, dst, size);
        }
    }
    let mut ring = pool[start].lock().unwrap_or_else(|e| e.into_inner());
    ring.stage_and_copy_chunked(stream, src, dst, size)
}

struct D2hStaging {
    buf: PinnedBuffer<u8>,
    event: CudaEvent,
}

impl std::fmt::Debug for D2hStaging {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("D2hStaging").finish()
    }
}

impl D2hStaging {
    fn new() -> Result<Self, CudaError> {
        Ok(Self {
            buf: PinnedBuffer::with_capacity(D2H_STAGING_BYTES),
            event: CudaEvent::create()?,
        })
    }

    #[inline]
    unsafe fn copy_and_unstage(
        &mut self,
        stream: &CudaStream,
        src: *const u8,
        dst: *mut u8,
        size: usize,
    ) -> Result<(), CopyError> {
        let staged = self.buf.as_mut_ptr();
        stream.copy_nonoverlapping(src, staged, size, CopyDirection::DeviceToHost)?;
        stream.record_unchecked(&self.event).map_err(|_| CopyError)?;
        self.event.synchronize().map_err(|_| CopyError)?;
        ptr::copy_nonoverlapping(staged, dst, size);
        Ok(())
    }
}

struct LargeD2hStagingRing {
    buf: PinnedBuffer<u8>,
    half_events: [CudaEvent; 2],
}

impl LargeD2hStagingRing {
    fn new() -> Result<Self, CudaError> {
        Ok(Self {
            buf: PinnedBuffer::with_capacity(2 * LARGE_D2H_STAGING_HALF_BYTES),
            half_events: [CudaEvent::create()?, CudaEvent::create()?],
        })
    }

    #[inline]
    unsafe fn copy_and_unstage_chunked(
        &mut self,
        stream: &CudaStream,
        src: *const u8,
        dst: *mut u8,
        size: usize,
    ) -> Result<(), CopyError> {
        let mut prev: Option<(usize, usize, usize)> = None;
        let mut cur_half = 0usize;
        let mut off = 0usize;
        while off < size {
            let chunk = (size - off).min(LARGE_D2H_STAGING_HALF_BYTES);
            let h = cur_half;
            let staged = self.buf.as_mut_ptr().add(h * LARGE_D2H_STAGING_HALF_BYTES);
            stream.copy_nonoverlapping(
                src.add(off),
                staged,
                chunk,
                CopyDirection::DeviceToHost,
            )?;
            stream.record_unchecked(&self.half_events[h]).map_err(|_| CopyError)?;
            if let Some((prev_h, prev_off, prev_chunk)) = prev {
                self.half_events[prev_h].synchronize().map_err(|_| CopyError)?;
                let prev_staged = self.buf.as_mut_ptr().add(prev_h * LARGE_D2H_STAGING_HALF_BYTES);
                ptr::copy_nonoverlapping(prev_staged, dst.add(prev_off), prev_chunk);
            }
            prev = Some((h, off, chunk));
            cur_half ^= 1;
            off += chunk;
        }
        if let Some((prev_h, prev_off, prev_chunk)) = prev {
            self.half_events[prev_h].synchronize().map_err(|_| CopyError)?;
            let prev_staged = self.buf.as_mut_ptr().add(prev_h * LARGE_D2H_STAGING_HALF_BYTES);
            ptr::copy_nonoverlapping(prev_staged, dst.add(prev_off), prev_chunk);
        }
        Ok(())
    }
}

static LARGE_D2H_POOL: OnceLock<[Mutex<LargeD2hStagingRing>; NUM_LARGE_D2H_RINGS]> =
    OnceLock::new();
static LARGE_D2H_RR: AtomicUsize = AtomicUsize::new(0);

fn large_d2h_pool() -> &'static [Mutex<LargeD2hStagingRing>; NUM_LARGE_D2H_RINGS] {
    LARGE_D2H_POOL.get_or_init(|| {
        std::array::from_fn(|_| {
            Mutex::new(LargeD2hStagingRing::new().expect("failed to init large D2H staging ring"))
        })
    })
}

#[inline]
unsafe fn stage_and_copy_large_d2h(
    stream: &CudaStream,
    src: *const u8,
    dst: *mut u8,
    size: usize,
) -> Result<(), CopyError> {
    let pool = large_d2h_pool();
    let start = LARGE_D2H_RR.fetch_add(1, Ordering::Relaxed) % NUM_LARGE_D2H_RINGS;
    for i in 0..NUM_LARGE_D2H_RINGS {
        if let Ok(mut ring) = pool[(start + i) % NUM_LARGE_D2H_RINGS].try_lock() {
            return ring.copy_and_unstage_chunked(stream, src, dst, size);
        }
    }
    let mut ring = pool[start].lock().unwrap_or_else(|e| e.into_inner());
    ring.copy_and_unstage_chunked(stream, src, dst, size)
}

#[derive(Debug)]
pub struct Task {
    pub(crate) owner_id: usize,
    pub(crate) id: usize,
    pub(crate) stream: CudaStream,
    end_event: CudaEvent,
    h2d_staging: Mutex<H2dStagingRing>,
    d2h_staging: Mutex<D2hStaging>,
}

impl PartialEq for Task {
    fn eq(&self, other: &Self) -> bool {
        self.owner_id == other.owner_id && self.id == other.id
    }
}

impl Eq for Task {}

impl StreamRef for Task {
    #[inline]
    unsafe fn stream(&self) -> &CudaStream {
        &self.stream
    }
}

impl Drop for Task {
    fn drop(&mut self) {
        unsafe {
            self.end_event.query().expect("attempting to drop a task that did not finish");
            self.stream.query().expect("attempting to drop a task that did not finish");
        }
    }
}

impl IntoFuture for Task {
    type Output = Result<(), CudaError>;
    type IntoFuture = StreamCallbackFuture<Self>;

    fn into_future(self) -> Self::IntoFuture {
        StreamCallbackFuture::new(self)
    }
}

unsafe impl Allocator for TaskScope {
    #[inline]
    unsafe fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        self.stream.allocate(layout)
    }

    #[inline]
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // SAFETY: the safety contract must be upheld by the caller
        self.stream.deallocate(ptr, layout)
    }
}

impl DeviceMemory for TaskScope {
    #[inline]
    unsafe fn copy_nonoverlapping(
        &self,
        src: *const u8,
        dst: *mut u8,
        size: usize,
        direction: CopyDirection,
    ) -> Result<(), CopyError> {
        if size == 0 {
            return Ok(());
        }
        if direction == CopyDirection::HostToDevice {
            if size <= H2D_STAGING_HALF_BYTES {
                let mut ring = self.h2d_staging.lock().unwrap_or_else(|e| e.into_inner());
                return ring.stage_and_copy(&self.stream, src, dst, size);
            }
            return stage_and_copy_large_h2d(&self.stream, src, dst, size);
        }
        if direction == CopyDirection::DeviceToHost {
            if size <= D2H_STAGING_BYTES {
                let mut staging = self.d2h_staging.lock().unwrap_or_else(|e| e.into_inner());
                return staging.copy_and_unstage(&self.stream, src, dst, size);
            }
            return stage_and_copy_large_d2h(&self.stream, src, dst, size);
        }
        self.stream.copy_nonoverlapping(src, dst, size, direction)?;
        // Buffer and Tensor expose their host data immediately after this call. A
        // borrowed host slice can also be dropped or reused as soon as it returns.
        if direction != CopyDirection::DeviceToDevice {
            self.synchronize_blocking().map_err(|_| CopyError)?;
        }
        Ok(())
    }

    #[inline]
    unsafe fn write_bytes(&self, dst: *mut u8, value: u8, size: usize) -> Result<(), CopyError> {
        self.stream.write_bytes(dst, value, size)
    }
}

// // Implement CanCopyFrom for TaskScope to copy from CpuBackend
// impl<T: DeviceCopy> CanCopyFrom<Buffer<T>, slop_alloc::CpuBackend> for TaskScope {
//     type Output = Buffer<T, TaskScope>;

//     fn copy_into(
//         &self,
//         value: Buffer<T>,
//     ) -> impl std::future::Future<Output = Result<Self::Output, CopyError>> + Send + Sync {
//         let result = DeviceBuffer::from_host(&value, self).map(|b| b.into_inner());
//         std::future::ready(result)
//     }
// }

// // Implement CanCopyFromRef for TaskScope to copy Point from CpuBackend
// impl<T: DeviceCopy> CanCopyFromRef<Point<T>, slop_alloc::CpuBackend> for TaskScope {
//     type Output = Point<T, TaskScope>;

//     fn copy_to(
//         &self,
//         value: &Point<T>,
//     ) -> impl std::future::Future<Output = Result<Self::Output, CopyError>> + Send + Sync {
//         let result =
//             DeviceBuffer::from_host(value.values(), self).map(|b| Point::new(b.into_inner()));
//         std::future::ready(result)
//     }
// }

// // Implement CanCopyIntoRef for TaskScope to copy Point to CpuBackend
// impl<T: DeviceCopy> CanCopyIntoRef<Point<T, TaskScope>, slop_alloc::CpuBackend> for TaskScope {
//     type Output = Point<T>;

//     fn copy_to_dst(
//         dst: &slop_alloc::CpuBackend,
//         value: &Point<T, TaskScope>,
//     ) -> impl std::future::Future<Output = Result<Self::Output, CopyError>> + Send + Sync {
//         let _ = dst;
//         let result =
//             DeviceBuffer::from_raw(value.values().clone()).to_host().map(|v| Point::new(v.into()));
//         std::future::ready(result)
//     }
// }

impl OwnedTask {
    fn is_finished(&self) -> Result<bool, CudaError> {
        self.inner.end_event.query().map(|()| true).or_else(|e| match e {
            CudaError::NotReady => Ok(false),
            e => Err(e),
        })
    }

    async fn run<F, Fut, R>(self, f: F) -> TaskHandle<R>
    where
        F: FnOnce(TaskScope) -> Fut,
        Fut: Future<Output = R>,
    {
        let strong_ptr = Arc::new(self);
        let scope = TaskScope(Arc::downgrade(&strong_ptr));
        let value = f(scope.clone()).await;
        unsafe { scope.stream.record_unchecked(&scope.end_event).unwrap() };
        TaskHandle { task: strong_ptr, scope, value }
    }

    fn run_sync<F, R>(self: Arc<Self>, f: F) -> Result<R, CudaError>
    where
        F: FnOnce(TaskScope) -> R,
    {
        let scope = TaskScope(Arc::downgrade(&self));
        let output = f(scope.clone());
        unsafe {
            scope.stream.record_unchecked(&scope.end_event)?;
            scope.end_event.synchronize()?;
        };
        Ok(output)
    }
}

impl StreamRef for OwnedTask {
    #[inline]
    unsafe fn stream(&self) -> &CudaStream {
        self.inner.stream()
    }
}

impl IntoFuture for TaskScope {
    type Output = Result<(), CudaError>;
    type IntoFuture = StreamCallbackFuture<Self>;

    fn into_future(self) -> Self::IntoFuture {
        StreamCallbackFuture::new(self)
    }
}

pub struct TaskHandle<T> {
    task: Arc<OwnedTask>,
    scope: TaskScope,
    value: T,
}

impl<T> TaskHandle<T> {
    pub fn join(self, parent: &TaskScope) -> Result<T, CudaError>
    where
        T: CudaSend,
    {
        // See [TaskHandle::join] for the explanation of safety. Here this is a bit more complex,
        // but the eventual panic still applies. This is enough in most cases.
        unsafe {
            self.scope.join(parent)?;
            let value = self.value.send_to_scope(parent);
            // Return the value to the caller.
            Ok(value)
        }
    }

    pub fn is_finished(&self) -> Result<bool, CudaError> {
        self.task.is_finished()
    }
}

#[pin_project]
pub struct StreamHandleFuture<T> {
    #[pin]
    callback: StreamCallbackFuture<Arc<OwnedTask>>,
    value: MaybeUninit<T>,
}

impl<T> Future for StreamHandleFuture<T> {
    type Output = Result<T, CudaError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        this.callback.poll(cx).map(|res| {
            res.map(|_| {
                let uinit = MaybeUninit::uninit();
                let ret = std::mem::replace(this.value, uinit);
                // We assume that JoinHandleFuture is created from a JoinHandle, so the value is
                // always initialized.
                unsafe { ret.assume_init() }
            })
        })
    }
}

impl<T> IntoFuture for TaskHandle<T> {
    type Output = Result<T, CudaError>;
    type IntoFuture = StreamHandleFuture<T>;

    #[inline]
    fn into_future(self) -> Self::IntoFuture {
        StreamHandleFuture {
            callback: StreamCallbackFuture::new(self.task),
            value: MaybeUninit::new(self.value),
        }
    }
}

#[cfg(test)]
mod tests {

    use crate::TaskPoolBuilder;

    #[tokio::test]
    async fn test_global_task_pool() {
        crate::spawn(|_| async {}).await.unwrap();
    }

    #[tokio::test]
    async fn test_local_pool() {
        let num_workers = 10;
        let num_callers = 100;
        let pool = TaskPoolBuilder::new().num_tasks(num_workers).build().unwrap();

        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
        let mut handles = Vec::new();
        for _ in 0..num_callers {
            let pool = pool.clone();
            let tx = tx.clone();
            let handle = pool.spawn(|_| async move {
                tokio::time::sleep(tokio::time::Duration::from_millis(10)).await;
                tx.send(true).unwrap();
            });

            handles.push(handle);
        }
        drop(tx);

        let mut count = 0;
        while let Some(flag) = rx.recv().await {
            assert!(flag);
            count += 1;
        }

        for handle in handles {
            handle.await.unwrap();
        }

        assert_eq!(count, num_callers);
    }
}
