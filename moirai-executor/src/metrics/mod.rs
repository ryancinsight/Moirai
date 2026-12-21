//! Performance metrics and monitoring for the executor system.
//!
//! This module provides comprehensive metrics collection and reporting
//! for monitoring executor performance and identifying bottlenecks.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use moirai_core::time::AtomicDuration;

/// Percentage conversion factor to maintain precision across metrics
const PERCENTAGE_PRECISION_FACTOR: f64 = 100.0;

/// Maximum success rate when no tasks have failed
const MAX_SUCCESS_RATE: f64 = 100.0;

/// Default utilization when no workers are available
const DEFAULT_UTILIZATION: f64 = 0.0;

/// Nanoseconds after a metrics epoch [`Instant`].
///
/// Not a [`Duration`]: callers read it only by adding it back to the same
/// origin. A duration cannot be stored here.
///
/// ```compile_fail
/// use moirai_executor::metrics::AtomicOriginOffset;
/// use std::sync::atomic::Ordering;
/// use std::time::Duration;
/// let offset = AtomicOriginOffset::new();
/// offset.store(Duration::from_nanos(1), Ordering::Relaxed);
/// ```
#[derive(Debug)]
pub struct AtomicOriginOffset {
    nanos: AtomicU64,
}

impl AtomicOriginOffset {
    /// An offset of zero, meaning "at the origin instant".
    #[must_use]
    pub const fn new() -> Self {
        Self {
            nanos: AtomicU64::new(0),
        }
    }

    /// Store a nanosecond offset measured from an origin.
    pub(crate) fn store_nanos(&self, nanos: u64, order: Ordering) {
        self.nanos.store(nanos, order);
    }

    /// `origin` plus the stored offset.
    ///
    /// A stored offset that does not fit in an [`Instant`] yields `origin`,
    /// matching the previous `checked_add(...).unwrap_or(origin)` read.
    #[must_use]
    pub fn instant_after(&self, origin: Instant, order: Ordering) -> Instant {
        origin
            .checked_add(Duration::from_nanos(self.nanos.load(order)))
            .unwrap_or(origin)
    }
}

impl Default for AtomicOriginOffset {
    fn default() -> Self {
        Self::new()
    }
}

/// Executor performance metrics.
///
/// Every field is written by a real production path; untracked quantities
/// (process memory, CPU utilization) deliberately have no fields here.
#[derive(Debug)]
pub struct ExecutorMetrics {
    // Task counters
    /// Tasks accepted by the executor.
    pub tasks_spawned: AtomicU64,
    /// Tasks whose body ran to completion.
    pub tasks_completed: AtomicU64,
    /// Tasks whose body panicked or reported failure.
    pub tasks_failed: AtomicU64,
    /// Tasks whose cancel request was honored before the body ran.
    pub tasks_cancelled: AtomicU64,

    // Timing metrics
    /// Accumulated task body execution time.
    pub total_execution_time: AtomicDuration,

    // Thread pool metrics
    /// Workers currently running a task body.
    pub active_workers: AtomicUsize,
    /// Workers parked waiting for work.
    pub idle_workers: AtomicUsize,
    /// Workers owned by the pool.
    pub total_workers: AtomicUsize,

    // Queue metrics
    /// Tasks queued and not yet started.
    pub pending_tasks: AtomicUsize,
    /// High-water mark of the pending queue.
    pub max_queue_depth: AtomicUsize,

    // System metrics
    /// Executor construction instant; the metrics epoch.
    pub started_at: Instant,
    /// Last metrics update, as an offset after [`Self::started_at`].
    pub last_updated_offset: AtomicOriginOffset,
}

impl ExecutorMetrics {
    /// Create new metrics tracker
    pub fn new() -> Self {
        let now = Instant::now();
        Self {
            tasks_spawned: AtomicU64::new(0),
            tasks_completed: AtomicU64::new(0),
            tasks_failed: AtomicU64::new(0),
            tasks_cancelled: AtomicU64::new(0),
            total_execution_time: AtomicDuration::new(Duration::ZERO),
            active_workers: AtomicUsize::new(0),
            idle_workers: AtomicUsize::new(0),
            total_workers: AtomicUsize::new(0),
            pending_tasks: AtomicUsize::new(0),
            max_queue_depth: AtomicUsize::new(0),
            started_at: now,
            last_updated_offset: AtomicOriginOffset::new(),
        }
    }

    /// Record a new task being spawned
    pub fn record_task_spawned(&self) {
        self.tasks_spawned.fetch_add(1, Ordering::Relaxed);
        self.update_timestamp();
    }

    /// Record a task completion with execution time
    pub fn record_task_completed(&self, execution_time: Duration) {
        self.tasks_completed.fetch_add(1, Ordering::Relaxed);
        self.total_execution_time
            .fetch_add(execution_time, Ordering::Relaxed);

        self.update_timestamp();
    }

    /// Record a task failure
    pub fn record_task_failed(&self) {
        self.tasks_failed.fetch_add(1, Ordering::Relaxed);
        self.update_timestamp();
    }

    /// Record a task whose cancel request was honored before its body ran.
    pub fn record_task_cancelled(&self) {
        self.tasks_cancelled.fetch_add(1, Ordering::Relaxed);
        self.update_timestamp();
    }

    /// Update worker count metrics
    pub fn update_worker_counts(&self, active: usize, idle: usize, total: usize) {
        self.active_workers.store(active, Ordering::Relaxed);
        self.idle_workers.store(idle, Ordering::Relaxed);
        self.total_workers.store(total, Ordering::Relaxed);
        self.update_timestamp();
    }

    /// Update queue metrics
    pub fn update_queue_metrics(&self, pending: usize) {
        self.pending_tasks.store(pending, Ordering::Relaxed);

        // Update max queue depth if this is a new maximum
        let current_max = self.max_queue_depth.load(Ordering::Relaxed);
        if pending > current_max {
            self.max_queue_depth.store(pending, Ordering::Relaxed);
        }

        self.update_timestamp();
    }

    /// Get current throughput (tasks per second)
    pub fn throughput(&self) -> f64 {
        let elapsed = self.started_at.elapsed().as_secs_f64();
        if elapsed > 0.0 {
            self.tasks_completed.load(Ordering::Relaxed) as f64 / elapsed
        } else {
            0.0
        }
    }

    /// Get success rate as percentage
    pub fn success_rate(&self) -> f64 {
        let completed = self.tasks_completed.load(Ordering::Relaxed);
        let failed = self.tasks_failed.load(Ordering::Relaxed);
        let total = completed + failed;

        if total > 0 {
            (completed as f64 / total as f64) * PERCENTAGE_PRECISION_FACTOR
        } else {
            MAX_SUCCESS_RATE
        }
    }

    /// Get average task duration
    pub fn average_task_duration(&self) -> Duration {
        let completed = self.tasks_completed.load(Ordering::Relaxed);
        let total_nanos = self.total_execution_time.load(Ordering::Relaxed).as_nanos() as u64;
        let average = total_nanos.checked_div(completed).unwrap_or(0);

        Duration::from_nanos(average)
    }

    /// Get worker utilization percentage
    pub fn worker_utilization(&self) -> f64 {
        let total = self.total_workers.load(Ordering::Relaxed);
        if total > 0 {
            let active = self.active_workers.load(Ordering::Relaxed);
            (active as f64 / total as f64) * PERCENTAGE_PRECISION_FACTOR
        } else {
            DEFAULT_UTILIZATION
        }
    }

    /// Get uptime
    pub fn uptime(&self) -> Duration {
        self.started_at.elapsed()
    }

    /// Get the last metrics update timestamp.
    pub fn last_updated(&self) -> Instant {
        self.last_updated_offset
            .instant_after(self.started_at, Ordering::Relaxed)
    }

    /// Tasks accepted by the executor.
    ///
    /// The counter getters read with `Relaxed` ordering, as the recorders
    /// write them. For a set of values read together, take a
    /// [`snapshot`](Self::snapshot).
    ///
    /// ```
    /// use moirai_executor::metrics::ExecutorMetrics;
    /// use std::time::Duration;
    ///
    /// let metrics = ExecutorMetrics::new();
    /// metrics.record_task_spawned();
    /// metrics.record_task_completed(Duration::from_micros(3));
    /// metrics.update_worker_counts(1, 3, 4);
    /// metrics.update_queue_metrics(5);
    ///
    /// assert_eq!(metrics.tasks_spawned(), 1);
    /// assert_eq!(metrics.tasks_completed(), 1);
    /// assert_eq!(metrics.tasks_failed(), 0);
    /// assert_eq!(metrics.total_execution_time(), Duration::from_micros(3));
    /// assert_eq!(metrics.total_workers(), 4);
    /// assert_eq!(metrics.max_queue_depth(), 5);
    /// ```
    #[must_use]
    pub fn tasks_spawned(&self) -> u64 {
        self.tasks_spawned.load(Ordering::Relaxed)
    }

    /// Tasks whose body ran to completion.
    #[must_use]
    pub fn tasks_completed(&self) -> u64 {
        self.tasks_completed.load(Ordering::Relaxed)
    }

    /// Tasks whose body panicked or reported failure.
    #[must_use]
    pub fn tasks_failed(&self) -> u64 {
        self.tasks_failed.load(Ordering::Relaxed)
    }

    /// Tasks whose cancel request was honored before the body ran.
    #[must_use]
    pub fn tasks_cancelled(&self) -> u64 {
        self.tasks_cancelled.load(Ordering::Relaxed)
    }

    /// Accumulated task body execution time.
    #[must_use]
    pub fn total_execution_time(&self) -> Duration {
        self.total_execution_time.load(Ordering::Relaxed)
    }

    /// Workers currently running a task body.
    #[must_use]
    pub fn active_workers(&self) -> usize {
        self.active_workers.load(Ordering::Relaxed)
    }

    /// Workers parked waiting for work.
    #[must_use]
    pub fn idle_workers(&self) -> usize {
        self.idle_workers.load(Ordering::Relaxed)
    }

    /// Workers owned by the pool.
    #[must_use]
    pub fn total_workers(&self) -> usize {
        self.total_workers.load(Ordering::Relaxed)
    }

    /// Tasks queued and not yet started.
    #[must_use]
    pub fn pending_tasks(&self) -> usize {
        self.pending_tasks.load(Ordering::Relaxed)
    }

    /// High-water mark of the pending queue.
    #[must_use]
    pub fn max_queue_depth(&self) -> usize {
        self.max_queue_depth.load(Ordering::Relaxed)
    }

    /// Executor construction instant; the metrics epoch.
    #[must_use]
    pub fn started_at(&self) -> Instant {
        self.started_at
    }

    /// Read every metric into a plain value.
    ///
    /// Each counter is read once with `Relaxed` ordering. Counters written
    /// concurrently may be read at slightly different moments, so the
    /// snapshot is consistent per field, not across fields.
    ///
    /// ```
    /// use moirai_executor::metrics::ExecutorMetrics;
    ///
    /// let metrics = ExecutorMetrics::new();
    /// metrics.record_task_spawned();
    /// metrics.record_task_cancelled();
    ///
    /// let snapshot = metrics.snapshot();
    /// assert_eq!(snapshot.tasks_spawned(), 1);
    /// assert_eq!(snapshot.tasks_cancelled(), 1);
    /// assert_eq!(snapshot.started_at(), metrics.started_at());
    /// assert!(snapshot.last_updated() >= snapshot.started_at());
    /// ```
    #[must_use]
    pub fn snapshot(&self) -> ExecutorMetricsSnapshot {
        // A task is counted as spawned before it can finish, so read the
        // terminal counters first: under load the snapshot then does not
        // show more finished tasks than spawned ones in the common case. The
        // counters are independent relaxed atomics, so the snapshot is not
        // an atomic cut across them.
        let tasks_completed = self.tasks_completed();
        let tasks_failed = self.tasks_failed();
        let tasks_cancelled = self.tasks_cancelled();
        ExecutorMetricsSnapshot {
            tasks_spawned: self.tasks_spawned(),
            tasks_completed,
            tasks_failed,
            tasks_cancelled,
            total_execution_time: self.total_execution_time(),
            active_workers: self.active_workers(),
            idle_workers: self.idle_workers(),
            total_workers: self.total_workers(),
            pending_tasks: self.pending_tasks(),
            max_queue_depth: self.max_queue_depth(),
            started_at: self.started_at,
            last_updated: self.last_updated(),
        }
    }

    /// Update the last updated timestamp
    fn update_timestamp(&self) {
        self.last_updated_offset
            .store_nanos(elapsed_nanos_since(self.started_at), Ordering::Relaxed);
    }

    /// Reset all metrics (useful for testing)
    pub fn reset(&self) {
        self.tasks_spawned.store(0, Ordering::Relaxed);
        self.tasks_completed.store(0, Ordering::Relaxed);
        self.tasks_failed.store(0, Ordering::Relaxed);
        self.tasks_cancelled.store(0, Ordering::Relaxed);
        self.total_execution_time
            .store(Duration::ZERO, Ordering::Relaxed);
        self.active_workers.store(0, Ordering::Relaxed);
        self.idle_workers.store(0, Ordering::Relaxed);
        self.total_workers.store(0, Ordering::Relaxed);
        self.pending_tasks.store(0, Ordering::Relaxed);
        self.max_queue_depth.store(0, Ordering::Relaxed);
        self.update_timestamp();
    }
}

/// Point-in-time copy of [`ExecutorMetrics`], from
/// [`ExecutorMetrics::snapshot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExecutorMetricsSnapshot {
    tasks_spawned: u64,
    tasks_completed: u64,
    tasks_failed: u64,
    tasks_cancelled: u64,
    total_execution_time: Duration,
    active_workers: usize,
    idle_workers: usize,
    total_workers: usize,
    pending_tasks: usize,
    max_queue_depth: usize,
    started_at: Instant,
    last_updated: Instant,
}

impl ExecutorMetricsSnapshot {
    /// Tasks accepted by the executor.
    #[must_use]
    pub const fn tasks_spawned(&self) -> u64 {
        self.tasks_spawned
    }

    /// Tasks whose body ran to completion.
    #[must_use]
    pub const fn tasks_completed(&self) -> u64 {
        self.tasks_completed
    }

    /// Tasks whose body panicked or reported failure.
    #[must_use]
    pub const fn tasks_failed(&self) -> u64 {
        self.tasks_failed
    }

    /// Tasks whose cancel request was honored before the body ran.
    #[must_use]
    pub const fn tasks_cancelled(&self) -> u64 {
        self.tasks_cancelled
    }

    /// Accumulated task body execution time.
    #[must_use]
    pub const fn total_execution_time(&self) -> Duration {
        self.total_execution_time
    }

    /// Workers running a task body.
    #[must_use]
    pub const fn active_workers(&self) -> usize {
        self.active_workers
    }

    /// Workers parked waiting for work.
    #[must_use]
    pub const fn idle_workers(&self) -> usize {
        self.idle_workers
    }

    /// Workers owned by the pool.
    #[must_use]
    pub const fn total_workers(&self) -> usize {
        self.total_workers
    }

    /// Tasks queued and not yet started.
    #[must_use]
    pub const fn pending_tasks(&self) -> usize {
        self.pending_tasks
    }

    /// High-water mark of the pending queue.
    #[must_use]
    pub const fn max_queue_depth(&self) -> usize {
        self.max_queue_depth
    }

    /// Executor construction instant; the metrics epoch.
    #[must_use]
    pub const fn started_at(&self) -> Instant {
        self.started_at
    }

    /// Last metrics update.
    #[must_use]
    pub const fn last_updated(&self) -> Instant {
        self.last_updated
    }
}

fn elapsed_nanos_since(origin: Instant) -> u64 {
    origin.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

impl Default for ExecutorMetrics {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::ExecutorMetrics;
    use std::sync::atomic::Ordering;
    use std::time::Duration;

    #[test]
    fn accumulated_time_matches_integer_nanosecond_division() {
        let metrics = ExecutorMetrics::new();
        metrics.record_task_completed(Duration::from_nanos(10));
        metrics.record_task_completed(Duration::from_nanos(21));
        assert_eq!(
            metrics.total_execution_time.load(Ordering::Relaxed),
            Duration::from_nanos(31)
        );
        assert_eq!(metrics.average_task_duration(), Duration::from_nanos(15));
    }

    #[test]
    fn last_updated_offset_adds_back_onto_the_same_origin() {
        let metrics = ExecutorMetrics::new();
        metrics
            .last_updated_offset
            .store_nanos(1_500, Ordering::Relaxed);
        assert_eq!(
            metrics.last_updated(),
            metrics.started_at + Duration::from_nanos(1_500)
        );
    }
}
