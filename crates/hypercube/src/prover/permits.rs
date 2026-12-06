use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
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
    /// The bytes that one permit stands for, or zero until the next request samples them.
    budget: AtomicUsize,
    /// The permits that are held.
    outstanding: AtomicUsize,
    /// Whether proofs hold the device side by side.
    shared: bool,
}

impl Device {
    /// Count permits that were given back, and have an idle device sample its budget again.
    fn give_back(&self, permits: usize) {
        if self.outstanding.fetch_sub(permits, Ordering::AcqRel) == permits {
            self.budget.store(0, Ordering::Relaxed);
        }
    }
}

/// A permit for the prover.
#[derive(Debug)]
pub struct ProverPermit {
    /// The underlying permit, until it is given back.
    permit: Option<OwnedSemaphorePermit>,
    /// The turn of a large workspace on the device, which it gives up with its permit.
    turn: Option<OwnedSemaphorePermit>,
    device: Arc<Device>,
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
        self.device.shared
    }

    /// Take `bytes` more of a shared device, or all that is left of it, if that is free now.
    pub fn try_grow(&mut self, bytes: usize) -> bool {
        let held = self.permit.as_ref().map_or(0, OwnedSemaphorePermit::num_permits);
        let budget = self.device.budget.load(Ordering::Relaxed).max(1);
        // A proof that gets all that is left has the device to itself, whatever it takes.
        let permits = bytes.div_ceil(budget).min(self.device.permits - held);
        if permits == 0 {
            return true;
        }
        let Ok(more) = self.device.sem.clone().try_acquire_many_owned(permits as u32) else {
            return false;
        };
        self.device.outstanding.fetch_add(permits, Ordering::AcqRel);
        match self.permit.as_mut() {
            Some(held) => held.merge(more),
            None => self.permit = Some(more),
        }
        true
    }
}

impl Drop for ProverPermit {
    fn drop(&mut self) {
        let duration = self.time.elapsed();
        tracing::debug!(parent: &self.span, "permit acquired for {:?} ", duration);
        let Some(permit) = self.permit.take() else {
            return;
        };
        let permits = permit.num_permits();
        drop(permit);
        self.turn.take();
        self.device.give_back(permits);
    }
}

/// A semaphore for the prover.
#[derive(Debug, Clone)]
pub struct ProverSemaphore {
    device: Arc<Device>,
    ordinary_weight: u32,
    bytes_per_permit: Option<fn() -> usize>,
    /// Held by the one large workspace that proves.
    turn: Arc<Semaphore>,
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
                budget: AtomicUsize::new(0),
                outstanding: AtomicUsize::new(0),
                shared: bytes_per_permit.is_some(),
            }),
            ordinary_weight,
            bytes_per_permit,
            turn: Arc::new(Semaphore::new(1)),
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
        self.bytes_per_permit = None;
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
        self.bytes_per_permit.is_some()
    }

    /// The permits that a workspace of `bytes` takes, or the whole device with a regular semaphore.
    fn weight(&self, bytes: usize) -> u32 {
        let Some(bytes_per_permit) = self.bytes_per_permit else {
            return self.ordinary_weight;
        };
        // Outstanding permits already account for active workspaces. Sampling
        // free device bytes again mid-wave would charge for those allocations twice.
        let mut budget = self.device.budget.load(Ordering::Relaxed);
        if budget == 0 {
            budget = bytes_per_permit().max(1);
            self.device.budget.store(budget, Ordering::Relaxed);
        }
        let permits = bytes.div_ceil(budget).clamp(1, self.ordinary_weight as usize) as u32;
        tracing::debug!(bytes, budget, permits, "admitting independent trace");
        permits
    }

    /// Acquire the permits for a shard with its own trace workspace of `estimate()` bytes.
    pub async fn acquire_for_trace(
        self,
        estimate: impl FnOnce() -> usize,
    ) -> Result<ProverPermit, ProverAcquireError> {
        if self.bytes_per_permit.is_none() {
            let weight = self.ordinary_weight;
            return self.acquire_many(weight).await;
        }
        let weight = self.weight(estimate());
        if weight <= self.ordinary_weight / 3 {
            return self.acquire_many(weight).await;
        }
        // A large workspace waits for its turn. Queued for its permits instead, it would hold
        // back every smaller request behind it.
        let turn = self.turn.clone().acquire_owned().await?;
        let mut permit = self.acquire_many(weight).await?;
        permit.turn = Some(turn);
        Ok(permit)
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
        let span = tracing::Span::current();
        let permit = self.device.sem.clone().acquire_many_owned(n).await?;
        self.device.outstanding.fetch_add(permit.num_permits(), Ordering::AcqRel);
        drop(self.slot);
        let time = tokio::time::Instant::now();
        Ok(ProverPermit { permit: Some(permit), turn: None, device: self.device, span, time })
    }
}

/// An error that occurs when acquiring a permit.
#[derive(Debug, Error)]
#[error("failed to acquire permit")]
pub struct ProverAcquireError(#[from] AcquireError);

#[cfg(test)]
mod tests {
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
}
