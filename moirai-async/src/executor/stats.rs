use std::time::Duration;

use moirai_core::time::AtomicDuration;
use std::sync::atomic::AtomicU64;

/// Statistics for async executor performance monitoring.
#[derive(Debug, Default)]
pub(super) struct AsyncExecutorStats {
    pub(super) tasks_spawned: AtomicU64,
    pub(super) tasks_completed: AtomicU64,
    pub(super) total_execution_time: AtomicDuration,
    /// Currently untracked: no executor path increments this counter, so it
    /// always reads 0. The increment sites belong in the waker/poll paths of
    /// `executor/core.rs`/`executor/waker.rs`; wiring is pending there.
    pub(super) waker_notifications: AtomicU64,
    /// Currently untracked: no executor path increments this counter, so it
    /// always reads 0. The increment sites belong in the reactor dispatch path
    /// of `executor/core.rs`; wiring is pending there.
    pub(super) io_operations: AtomicU64,
    pub(super) tasks_pending: AtomicU64,
}

/// Public statistics structure for monitoring executor performance.
#[derive(Debug, Clone)]
pub struct ExecutorStats {
    /// Total number of tasks spawned
    pub tasks_spawned: u64,
    /// Total number of tasks completed
    pub tasks_completed: u64,
    /// Number of tasks currently pending
    pub tasks_pending: u64,
    /// Total task execution time.
    pub total_execution_time: Duration,
    /// Number of waker notifications sent.
    ///
    /// Currently untracked: the executor does not increment this counter yet,
    /// so it always reads 0 (pending wiring in the executor core/waker paths).
    pub waker_notifications: u64,
    /// Number of I/O operations processed.
    ///
    /// Currently untracked: the executor does not increment this counter yet,
    /// so it always reads 0 (pending wiring in the executor core).
    pub io_operations: u64,
}

impl ExecutorStats {
    /// Total number of tasks spawned.
    ///
    /// ```
    /// use moirai_async::AsyncExecutor;
    ///
    /// let executor = AsyncExecutor::new().expect("executor starts");
    /// assert_eq!(executor.block_on(async { 2 + 2 }), 4);
    /// let stats = executor.stats();
    /// assert!(stats.tasks_spawned() >= stats.tasks_completed());
    /// assert_eq!(stats.io_operations(), 0);
    /// ```
    #[must_use]
    pub const fn tasks_spawned(&self) -> u64 {
        self.tasks_spawned
    }

    /// Total number of tasks completed.
    #[must_use]
    pub const fn tasks_completed(&self) -> u64 {
        self.tasks_completed
    }

    /// Number of tasks pending when the statistics were taken.
    #[must_use]
    pub const fn tasks_pending(&self) -> u64 {
        self.tasks_pending
    }

    /// Total task execution time.
    #[must_use]
    pub const fn total_execution_time(&self) -> Duration {
        self.total_execution_time
    }

    /// Number of waker notifications sent (untracked today; reads 0).
    #[must_use]
    pub const fn waker_notifications(&self) -> u64 {
        self.waker_notifications
    }

    /// Number of I/O operations processed (untracked today; reads 0).
    #[must_use]
    pub const fn io_operations(&self) -> u64 {
        self.io_operations
    }
}
