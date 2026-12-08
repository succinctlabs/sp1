use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use thiserror::Error;
use tokio::sync::{AcquireError, OwnedSemaphorePermit, Semaphore};
use tracing::Span;

/// What the handles of a semaphore share with its permits.
#[derive(Debug)]
struct Device {
    /// The underlying semaphore.
    sem: Arc<Semaphore>,
    /// The permits of the semaphore.
    permits: usize,
    /// Samples the bytes that one permit stands for, if proofs hold the device side by side.
    bytes_per_permit: Option<fn() -> usize>,
    wave: Mutex<Wave>,
}

/// The proofs that count their permits in the same bytes.
#[derive(Debug, Default)]
struct Wave {
    /// The proofs that wait for permits or hold them.
    proofs: usize,
    /// The bytes that one permit stands for.
    budget: usize,
}

/// A proof that waits for permits or holds them.
#[derive(Debug)]
struct Counted {
    device: Arc<Device>,
    /// The bytes that one permit stands for until the proof is done.
    budget: usize,
}

impl Counted {
    fn new(device: &Arc<Device>) -> Self {
        let mut wave = device.wave.lock().unwrap();
        // A busy device would count what its proofs hold twice, and a proof that waits has
        // counted its permits already: the bytes of a permit change only on an idle device.
        if wave.proofs == 0 {
            wave.budget = device.bytes_per_permit.map_or(1, |sample| sample().max(1));
        }
        wave.proofs += 1;
        Self { device: device.clone(), budget: wave.budget }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.device.wave.lock().unwrap().proofs -= 1;
    }
}

/// A permit for the prover.
#[derive(Debug)]
pub struct ProverPermit {
    /// The underlying permit.
    permit: OwnedSemaphorePermit,
    /// The turn of a large workspace on the device, which it gives up with its permit.
    _turn: Option<OwnedSemaphorePermit>,
    proof: Counted,
    /// The span for the permit lifetime.
    span: Span,
    /// The time the permit was acquired.
    time: tokio::time::Instant,
}

impl ProverPermit {
    /// Release the permit and return the duration it was held for.
    #[must_use]
    pub fn release(self) -> Duration {
        self.time.elapsed()
    }

    /// Whether other proofs may hold the device at the same time.
    #[must_use]
    pub fn shares_device(&self) -> bool {
        self.proof.device.bytes_per_permit.is_some()
    }

    /// Take `bytes` more of a shared device, or all that is left of it, if that is free now.
    pub fn try_grow(&mut self, bytes: usize) -> bool {
        let device = &self.proof.device;
        // A proof that gets all that is left has the device to itself, whatever it takes.
        let permits =
            bytes.div_ceil(self.proof.budget).min(device.permits - self.permit.num_permits());
        if permits == 0 {
            return true;
        }
        let Ok(more) = device.sem.clone().try_acquire_many_owned(permits as u32) else {
            return false;
        };
        self.permit.merge(more);
        true
    }
}

impl Drop for ProverPermit {
    fn drop(&mut self) {
        let duration = self.time.elapsed();
        tracing::debug!(parent: &self.span, "permit acquired for {:?} ", duration);
    }
}

/// A semaphore for the prover.
#[derive(Debug, Clone)]
pub struct ProverSemaphore {
    device: Arc<Device>,
    ordinary_weight: u32,
    /// Whether a trace takes the whole device, whatever its workspace.
    exclusive: bool,
    /// Held by the one large workspace that proves.
    turn: Arc<Semaphore>,
    /// Held by the one large workspace that uploads before its turn.
    upload: Arc<Semaphore>,
    /// Given back when this handle is granted a permit.
    slot: Option<Arc<OwnedSemaphorePermit>>,
}

impl ProverSemaphore {
    fn with_permits(
        permits: usize,
        ordinary_weight: u32,
        bytes_per_permit: Option<fn() -> usize>,
    ) -> Self {
        Self {
            device: Arc::new(Device {
                sem: Arc::new(Semaphore::new(permits)),
                permits,
                bytes_per_permit,
                wave: Mutex::default(),
            }),
            ordinary_weight,
            exclusive: false,
            turn: Arc::new(Semaphore::new(1)),
            upload: Arc::new(Semaphore::new(1)),
            slot: None,
        }
    }

    /// Create a new prover semaphore with the given number of permits.
    #[must_use]
    #[inline]
    pub fn new(max_permits: usize) -> Self {
        Self::with_permits(max_permits, 1, None)
    }

    /// A handle that gives `slot` back when it is granted a permit.
    #[must_use]
    pub fn releasing(mut self, slot: OwnedSemaphorePermit) -> Self {
        self.slot = Some(Arc::new(slot));
        self
    }

    /// A handle that takes the whole device, whatever the workspace of its trace.
    #[must_use]
    pub fn exclusive(mut self) -> Self {
        self.exclusive = true;
        self
    }

    /// Share a device between traces in proportion to their estimated workspace.
    #[must_use]
    pub fn with_trace_budget(permits: u32, bytes_per_permit: fn() -> usize) -> Self {
        assert!(permits > 0);
        Self::with_permits(permits as usize, permits, Some(bytes_per_permit))
    }

    /// Whether independent trace workspaces may run on different streams.
    #[must_use]
    pub fn allows_concurrent_traces(&self) -> bool {
        !self.exclusive && self.device.bytes_per_permit.is_some()
    }

    /// Acquire the permits for a shard with its own trace workspace of `estimate()` bytes.
    pub async fn acquire_for_trace(
        self,
        estimate: impl FnOnce() -> usize,
    ) -> Result<ProverPermit, ProverAcquireError> {
        Ok(self.acquire_for_upload(estimate, 0, || ()).await?.0)
    }

    /// As `acquire_for_trace`. A large workspace runs `upload`, of `ahead` bytes, before its turn.
    pub async fn acquire_for_upload<T>(
        self,
        estimate: impl FnOnce() -> usize,
        ahead: usize,
        upload: impl FnOnce() -> T,
    ) -> Result<(ProverPermit, T), ProverAcquireError> {
        if !self.allows_concurrent_traces() {
            let weight = self.ordinary_weight;
            let permit = self.acquire_many(weight).await?;
            return Ok((permit, upload()));
        }
        let proof = Counted::new(&self.device);
        let (bytes, budget) = (estimate(), proof.budget);
        let weight = bytes.div_ceil(budget).clamp(1, self.ordinary_weight as usize) as u32;
        tracing::debug!(bytes, budget, permits = weight, "admitting independent trace");
        if weight <= self.ordinary_weight / 3 {
            let permit = self.acquire_counted(weight, proof, None).await?;
            return Ok((permit, upload()));
        }
        // The large workspaces that wait hold the permits of one upload between them, and leave
        // room for any other request that waits with them.
        let early = (ahead.div_ceil(budget) as u32).min(self.ordinary_weight / 3);
        let uploading = self.upload.clone().acquire_owned().await?;
        let uploaded_to = self.device.sem.clone().acquire_many_owned(early).await?;
        let uploaded = upload();
        // A large workspace waits for its turn. Queued for its permits instead, it would hold
        // back every smaller request behind it.
        let turn = self.turn.clone().acquire_owned().await?;
        let mut permit = self.acquire_counted(weight - early, proof, Some(turn)).await?;
        permit.permit.merge(uploaded_to);
        drop(uploading);
        Ok((permit, uploaded))
    }

    /// Acquire a permit.
    #[inline]
    pub async fn acquire(self) -> Result<ProverPermit, ProverAcquireError> {
        let weight = self.ordinary_weight;
        self.acquire_many(weight).await
    }

    /// Acquire multiple permits.
    #[inline]
    pub async fn acquire_many(self, n: u32) -> Result<ProverPermit, ProverAcquireError> {
        // An upload holds permits while it waits for more, which this request may need too.
        let _uploading = match self.device.bytes_per_permit {
            Some(_) => Some(self.upload.clone().acquire_owned().await?),
            None => None,
        };
        let proof = Counted::new(&self.device);
        self.acquire_counted(n, proof, None).await
    }

    async fn acquire_counted(
        self,
        n: u32,
        proof: Counted,
        turn: Option<OwnedSemaphorePermit>,
    ) -> Result<ProverPermit, ProverAcquireError> {
        let span = tracing::Span::current();
        let permit = self.device.sem.clone().acquire_many_owned(n).await?;
        drop(self.slot);
        let time = tokio::time::Instant::now();
        Ok(ProverPermit { permit, _turn: turn, proof, span, time })
    }
}

/// An error that occurs when acquiring a permit.
#[derive(Debug, Error)]
#[error("failed to acquire permit")]
pub struct ProverAcquireError(#[from] AcquireError);

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    #[tokio::test]
    async fn a_handle_gives_its_slot_back_when_it_is_granted_a_permit() {
        let slots = Arc::new(Semaphore::new(1));
        let permits = ProverSemaphore::new(1);
        let held = permits.clone().acquire().await.unwrap();
        let slot = slots.clone().acquire_owned().await.unwrap();
        let waiting = tokio::spawn(permits.releasing(slot).acquire());
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert_eq!(slots.available_permits(), 0);
        drop(held);
        let _permit = waiting.await.unwrap().unwrap();
        assert_eq!(slots.available_permits(), 1);
    }

    fn hundred_bytes_a_permit() -> usize {
        100
    }

    fn free(permits: &ProverSemaphore) -> usize {
        permits.device.sem.available_permits()
    }

    async fn let_ready_tasks_run() {
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test]
    async fn a_trace_takes_its_share_of_the_device() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let small = permits.clone().acquire_for_trace(|| 250).await.unwrap();
        assert_eq!(free(&permits), 21);
        drop(small);
        let all = permits.clone().acquire_for_trace(|| 1 << 40).await.unwrap();
        assert_eq!(free(&permits), 0);
        drop(all);
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn an_exclusive_handle_takes_the_whole_device() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let exclusive = permits.clone().exclusive();
        assert!(!exclusive.allows_concurrent_traces());
        let all = exclusive.acquire_for_trace(|| unreachable!()).await.unwrap();
        assert_eq!(free(&permits), 0);
        drop(all);
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_proof_takes_more_of_the_device_only_while_it_is_free() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let mut large = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        let small = permits.clone().acquire_for_trace(|| 300).await.unwrap();
        assert!(large.try_grow(400));
        assert_eq!(free(&permits), 7);
        assert!(!large.try_grow(800));
        assert_eq!(free(&permits), 7);
        drop((large, small));
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_proof_that_is_alone_takes_the_rest_of_the_device() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let mut large = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        assert!(large.try_grow(1 << 40));
        assert_eq!(free(&permits), 0);
        assert!(large.try_grow(1 << 40));
        drop(large);
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_trace_that_waited_grows_by_the_bytes_of_its_permits() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let first = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        let second = tokio::spawn(permits.clone().acquire_for_trace(|| 1000));
        let_ready_tasks_run().await;
        drop(first);
        let mut second = second.await.unwrap().unwrap();
        assert!(second.try_grow(400));
        assert_eq!(free(&permits), 10);
    }

    fn fewer_bytes_at_each_sample() -> usize {
        static SAMPLES: AtomicUsize = AtomicUsize::new(0);
        100 >> SAMPLES.fetch_add(1, Ordering::Relaxed)
    }

    #[tokio::test]
    async fn a_permit_stands_for_the_same_bytes_until_the_device_is_idle() {
        let permits = ProverSemaphore::with_trace_budget(24, fewer_bytes_at_each_sample);
        let first = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        let second = tokio::spawn(permits.clone().acquire_for_trace(|| 1000));
        let_ready_tasks_run().await;
        drop(first);
        let second = second.await.unwrap().unwrap();
        let small = permits.clone().acquire_for_trace(|| 300).await.unwrap();
        assert_eq!(free(&permits), 11);
        drop((second, small));
        let _next = permits.clone().acquire_for_trace(|| 300).await.unwrap();
        assert_eq!(free(&permits), 18);
    }

    #[tokio::test]
    async fn a_regular_semaphore_does_not_ask_for_the_size_of_a_trace() {
        let regular = ProverSemaphore::new(2);
        let one = regular.clone().acquire_for_trace(|| unreachable!()).await.unwrap();
        assert_eq!(free(&regular), 1);
        drop(one);
        assert_eq!(free(&regular), 2);
    }

    #[tokio::test]
    async fn a_large_trace_waits_for_its_turn_without_holding_back_a_small_one() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let first = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        let second = tokio::spawn(permits.clone().acquire_for_trace(|| 1000));
        let_ready_tasks_run().await;
        assert!(!second.is_finished());

        let small = permits.clone().acquire_for_trace(|| 300).await.unwrap();
        assert_eq!(free(&permits), 11);
        drop(first);
        let second = second.await.unwrap().unwrap();
        assert_eq!(free(&permits), 11);
        drop((second, small));
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_large_trace_uploads_before_its_turn() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let first = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        let handle = permits.clone();
        let second =
            tokio::spawn(handle.clone().acquire_for_upload(|| 1000, 150, move || free(&handle)));
        let third = tokio::spawn(permits.clone().acquire_for_upload(|| 1000, 150, || ()));
        let_ready_tasks_run().await;
        assert!(!second.is_finished());
        assert_eq!(free(&permits), 12);

        drop(first);
        let (second, free_at_upload) = second.await.unwrap().unwrap();
        assert_eq!(free_at_upload, 12);
        let_ready_tasks_run().await;
        assert!(!third.is_finished());
        assert_eq!(free(&permits), 12);
        drop(second);
        let _third = third.await.unwrap().unwrap();
        assert_eq!(free(&permits), 14);
    }

    #[tokio::test]
    async fn a_trace_that_takes_the_whole_device_waits_for_an_upload_to_get_its_turn() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let first = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        let second = tokio::spawn(permits.clone().acquire_for_upload(|| 1000, 150, || ()));
        let_ready_tasks_run().await;
        let all = tokio::spawn(permits.clone().exclusive().acquire_for_trace(|| unreachable!()));
        let_ready_tasks_run().await;

        drop(first);
        let (second, ()) = second.await.unwrap().unwrap();
        drop(second);
        let all = all.await.unwrap().unwrap();
        assert_eq!(free(&permits), 0);
        drop(all);
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_small_trace_uploads_once_it_has_its_permits() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred_bytes_a_permit);
        let all = permits.clone().acquire_for_trace(|| 1 << 40).await.unwrap();
        let handle = permits.clone();
        let small =
            tokio::spawn(handle.clone().acquire_for_upload(|| 300, 150, move || free(&handle)));
        let_ready_tasks_run().await;
        assert!(!small.is_finished());
        drop(all);
        let (_small, free_at_upload) = small.await.unwrap().unwrap();
        assert_eq!(free_at_upload, 21);
    }
}
