use std::{
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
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
    /// The cells that one permit stands for. Zero until it is sampled, which the next request
    /// does once the device has been idle.
    budget: AtomicUsize,
    /// The permits that are held.
    outstanding: AtomicUsize,
}

impl Device {
    /// Take the cells of a key that was set up out of the budget. The key stays on the device,
    /// and the budget was sampled without it: the shards that are admitted until it is sampled
    /// again would otherwise be given the key's memory.
    fn keep(&self, cells: usize) {
        let share = cells.div_ceil(self.permits);
        let mut budget = self.budget.load(Ordering::Relaxed);
        // A budget that is about to be sampled will have the key in what it reads.
        while budget != 0 {
            let kept = budget.saturating_sub(share).max(1);
            match self.budget.compare_exchange_weak(
                budget,
                kept,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(current) => budget = current,
            }
        }
    }

    /// Count permits that were given back. When none is left, the device is idle, and the next
    /// request samples the budget again.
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
    /// The turn of a staged shard on the device, which it gives up with its permit.
    turn: Option<OwnedSemaphorePermit>,
    /// The cells of the key that the permit is for, which stay on the device.
    key: usize,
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
        if self.key != 0 {
            self.device.keep(self.key);
        }
        self.device.give_back(permits);
    }
}

/// A shard with large host traces that gets ready while the one before it proves.
#[derive(Debug)]
pub struct StagedTrace {
    #[allow(dead_code)]
    stage: OwnedSemaphorePermit,
}

/// A semaphore for the prover.
#[derive(Debug, Clone)]
pub struct ProverSemaphore {
    device: Arc<Device>,
    ordinary_weight: u32,
    cells_per_permit: Option<fn() -> usize>,
    /// Dropped when this handle is next granted a permit.
    on_acquire: Option<Arc<Mutex<Option<OwnedSemaphorePermit>>>>,
    /// Held by the one shard that generates large host traces ahead of its turn.
    staging: Arc<Semaphore>,
    /// Held by the one staged shard that proves.
    turn: Arc<Semaphore>,
}

impl ProverSemaphore {
    fn with_permits(
        permits: usize,
        ordinary_weight: u32,
        cells_per_permit: Option<fn() -> usize>,
    ) -> Self {
        Self {
            device: Arc::new(Device {
                sem: Arc::new(Semaphore::new(permits)),
                permits,
                budget: AtomicUsize::new(0),
                outstanding: AtomicUsize::new(0),
            }),
            ordinary_weight,
            cells_per_permit,
            on_acquire: None,
            staging: Arc::new(Semaphore::new(1)),
            turn: Arc::new(Semaphore::new(1)),
        }
    }

    /// Create a new prover semaphore with the given number of permits.
    #[must_use]
    #[inline]
    pub fn new(max_permits: usize) -> Self {
        Self::with_permits(max_permits, 1, None)
    }

    /// Share a device between traces in proportion to their estimated workspace.
    /// Operations using a cached mutable key acquire the entire budget.
    #[must_use]
    pub fn with_trace_budget(permits: u32, cells_per_permit: fn() -> usize) -> Self {
        assert!(permits > 0);
        Self::with_permits(permits as usize, permits, Some(cells_per_permit))
    }

    /// A handle that gives `slot` back when it is next granted a permit. A shard's host memory
    /// peaks while it waits for the device, so what bounds the shards that wait can admit the
    /// next one from then on.
    #[must_use]
    pub fn releasing(mut self, slot: Arc<Mutex<Option<OwnedSemaphorePermit>>>) -> Self {
        self.on_acquire = Some(slot);
        self
    }

    /// Whether independent trace workspaces may run on different streams.
    pub fn allows_concurrent_traces(&self) -> bool {
        self.cells_per_permit.is_some()
    }

    /// The permits that a workspace of `cells` takes. The whole device with a regular semaphore.
    fn weight(&self, cells: usize) -> u32 {
        let Some(cells_per_permit) = self.cells_per_permit else {
            return self.ordinary_weight;
        };
        // Outstanding permits already account for active workspaces. Sampling
        // free device bytes again mid-wave would charge for those allocations twice.
        let mut budget = self.device.budget.load(Ordering::Relaxed);
        if budget == 0 {
            budget = cells_per_permit().max(1);
            self.device.budget.store(budget, Ordering::Relaxed);
        }
        let permits = cells.div_ceil(budget).clamp(1, self.ordinary_weight as usize) as u32;
        tracing::debug!(cells, budget, permits, "admitting independent trace");
        permits
    }

    /// Acquire resources for a shard with its own trace workspace. With a regular
    /// semaphore there is no need to compute the shard's size.
    pub async fn acquire_for_trace(
        self,
        estimate: impl FnOnce() -> usize,
    ) -> Result<ProverPermit, ProverAcquireError> {
        if self.cells_per_permit.is_none() {
            let weight = self.ordinary_weight;
            return self.acquire_many(weight).await;
        }
        let weight = self.weight(estimate());
        if weight <= self.ordinary_weight / 3 {
            return self.acquire_many(weight).await;
        }
        // A workspace that takes much of the device waits for its turn like a staged shard does.
        // Queued for its permits instead, it would hold back every smaller request behind it
        // until the shard that proves is done, and the recursion proofs would fall behind. It
        // takes the place of the staged shard until it has its permits: the rows of a shard
        // that waits for the turn could be what its workspace lacks.
        let staged = self.staging.clone().acquire_owned().await?;
        let turn = self.turn.clone().acquire_owned().await?;
        let mut permit = self.acquire_many(weight).await?;
        permit.turn = Some(turn);
        drop(staged);
        Ok(permit)
    }

    /// Acquire resources to set up a key that takes `cells` of a shared device, and keeps them
    /// when the setup is over: they are out of the budget from then on.
    pub async fn acquire_for_key(self, cells: usize) -> Result<ProverPermit, ProverAcquireError> {
        let key = if self.cells_per_permit.is_some() { cells } else { 0 };
        let mut permit = self.acquire_for_trace(|| cells).await?;
        permit.key = key;
        Ok(permit)
    }

    /// Let a shard with large host traces get ready ahead of its turn on the device. One such
    /// shard at a time generates its rows, so that no more than those wait in host memory.
    /// A regular semaphore has no device to share, and stages nothing.
    pub async fn stage(&self) -> Result<Option<StagedTrace>, ProverAcquireError> {
        if self.cells_per_permit.is_none() {
            return Ok(None);
        }
        let stage = self.staging.clone().acquire_owned().await?;
        Ok(Some(StagedTrace { stage }))
    }

    /// Acquire the room that the rows of a staged shard take on the device, next to the shard
    /// that proves.
    pub async fn acquire_rows(self, cells: usize) -> Result<ProverPermit, ProverAcquireError> {
        let weight = self.weight(cells);
        self.acquire_many(weight).await
    }

    /// Give a staged shard its turn: the rest of a workspace of `cells`, once the staged shard
    /// before it has proven. Two such shards together would leave no room for the recursion
    /// proofs that keep up with them. The next shard starts on its rows from here on.
    pub async fn promote(
        self,
        staged: StagedTrace,
        mut permit: ProverPermit,
        cells: usize,
    ) -> Result<ProverPermit, ProverAcquireError> {
        let turn = self.turn.clone().acquire_owned().await?;
        let held = permit.permit.as_ref().map_or(0, OwnedSemaphorePermit::num_permits) as u32;
        let weight = self.weight(cells);
        if weight > held {
            let rest = self.device.sem.clone().acquire_many_owned(weight - held).await?;
            self.device.outstanding.fetch_add(rest.num_permits(), Ordering::AcqRel);
            match permit.permit.as_mut() {
                Some(held) => held.merge(rest),
                None => permit.permit = Some(rest),
            }
        }
        permit.turn = Some(turn);
        drop(staged);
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
        if let Some(slot) = &self.on_acquire {
            slot.lock().unwrap().take();
        }
        let time = tokio::time::Instant::now();
        Ok(ProverPermit {
            permit: Some(permit),
            turn: None,
            key: 0,
            device: self.device,
            span,
            time,
        })
    }
}

/// An error that occurs when acquiring a permit.
#[derive(Debug, Error)]
#[error("failed to acquire permit")]
pub struct ProverAcquireError(#[from] AcquireError);

#[cfg(test)]
mod tests {
    use super::*;

    /// A budget of a hundred cells a permit.
    fn hundred() -> usize {
        100
    }

    fn free(permits: &ProverSemaphore) -> usize {
        permits.device.sem.available_permits()
    }

    /// Lets the tasks that can run do so.
    async fn settle() {
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test]
    async fn a_handle_gives_its_slot_back_when_it_is_granted_a_permit() {
        let slots = Arc::new(Semaphore::new(1));
        let permits = ProverSemaphore::new(1);
        let held = permits.clone().acquire().await.unwrap();
        let slot = Arc::new(Mutex::new(Some(slots.clone().acquire_owned().await.unwrap())));
        let waiting = tokio::spawn(permits.releasing(slot).acquire());
        settle().await;
        assert_eq!(slots.available_permits(), 0);
        drop(held);
        let _permit = waiting.await.unwrap().unwrap();
        assert_eq!(slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn a_trace_takes_its_share_of_the_device() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred);
        let small = permits.clone().acquire_for_trace(|| 250).await.unwrap();
        assert_eq!(free(&permits), 21);
        drop(small);
        let all = permits.clone().acquire_for_trace(|| 1 << 40).await.unwrap();
        assert_eq!(free(&permits), 0);
        drop(all);
        assert_eq!(free(&permits), 24);

        // A regular semaphore does not ask for the size of the trace.
        let regular = ProverSemaphore::new(2);
        let one = regular.clone().acquire_for_trace(|| unreachable!()).await.unwrap();
        assert_eq!(free(&regular), 1);
        assert!(regular.stage().await.unwrap().is_none());
        drop(one);
        assert_eq!(free(&regular), 2);
    }

    #[tokio::test]
    async fn a_staged_shard_proves_after_the_one_before_it() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred);
        let staged = permits.stage().await.unwrap().unwrap();
        let rows = permits.clone().acquire_rows(200).await.unwrap();
        let first = permits.clone().promote(staged, rows, 1100).await.unwrap();
        assert_eq!(free(&permits), 13);

        // The rows of the next shard are on the device while the first one proves, and a
        // recursion proof fits next to both.
        let staged = permits.stage().await.unwrap().unwrap();
        let rows = permits.clone().acquire_rows(200).await.unwrap();
        let recursion = permits.clone().acquire_for_trace(|| 300).await.unwrap();
        assert_eq!(free(&permits), 8);
        let third = tokio::spawn({
            let permits = permits.clone();
            async move { permits.stage().await }
        });
        let second = tokio::spawn(permits.clone().promote(staged, rows, 1100));
        settle().await;
        assert!(!second.is_finished() && !third.is_finished());

        drop(first);
        let second = second.await.unwrap().unwrap();
        assert_eq!(free(&permits), 10);
        assert!(third.await.unwrap().unwrap().is_some());
        drop((second, recursion));
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_large_trace_waits_for_its_turn() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred);
        let first = permits.clone().acquire_for_trace(|| 1000).await.unwrap();
        let second = tokio::spawn(permits.clone().acquire_for_trace(|| 1000));
        settle().await;
        assert!(!second.is_finished());

        // The one that waits does not hold back a smaller request.
        let small = permits.clone().acquire_for_trace(|| 300).await.unwrap();
        assert_eq!(free(&permits), 11);
        drop(first);
        let second = second.await.unwrap().unwrap();
        assert_eq!(free(&permits), 11);
        drop((second, small));
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_large_trace_and_a_staged_shard_do_not_wait_for_each_other() {
        let permits = ProverSemaphore::with_trace_budget(24, hundred);
        let first = permits.clone().acquire_for_trace(|| 2000).await.unwrap();

        // The staged shard has its rows and waits for the turn. The large trace comes after it,
        // and would not fit next to those rows.
        let staged = permits.stage().await.unwrap().unwrap();
        let rows = permits.clone().acquire_rows(400).await.unwrap();
        let second = tokio::spawn(permits.clone().promote(staged, rows, 2000));
        let third = tokio::spawn(permits.clone().acquire_for_trace(|| 2200));
        settle().await;
        assert!(!second.is_finished() && !third.is_finished());

        drop(first);
        let second = second.await.unwrap().unwrap();
        settle().await;
        assert!(!third.is_finished());
        drop(second);
        drop(third.await.unwrap().unwrap());
        assert_eq!(free(&permits), 24);
    }

    #[tokio::test]
    async fn a_key_stays_out_of_the_budget_until_the_device_is_idle() {
        static SAMPLES: AtomicUsize = AtomicUsize::new(0);
        fn sampled() -> usize {
            SAMPLES.fetch_add(1, Ordering::Relaxed);
            100
        }

        let permits = ProverSemaphore::with_trace_budget(24, sampled);
        let staged = permits.stage().await.unwrap().unwrap();
        let rows = permits.clone().acquire_rows(300).await.unwrap();
        drop(permits.clone().acquire_for_key(240).await.unwrap());
        assert_eq!(SAMPLES.load(Ordering::Relaxed), 1);
        assert_eq!(free(&permits), 21);

        // The key took ten cells of each permit. It holds no permit itself: the shard gets the
        // whole device when that is what its workspace takes.
        let proof = permits.clone().acquire_for_trace(|| 270).await.unwrap();
        assert_eq!(free(&permits), 18);
        drop(proof);
        let shard = permits.clone().promote(staged, rows, 1 << 40).await.unwrap();
        assert_eq!(free(&permits), 0);

        // Once nothing proves, the budget is sampled again with the key on the device.
        drop(shard);
        let proof = permits.clone().acquire_for_trace(|| 300).await.unwrap();
        assert_eq!(SAMPLES.load(Ordering::Relaxed), 2);
        assert_eq!(free(&permits), 21);
        drop(proof);

        let regular = ProverSemaphore::new(1);
        drop(regular.clone().acquire_for_key(240).await.unwrap());
        assert_eq!(free(&regular), 1);
    }
}
