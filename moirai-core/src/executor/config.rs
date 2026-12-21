//! Configuration settings for executor behavior.

use crate::platform::String;

use super::placement::WorkerPlacement;

/// Default aggregate bound for worker admission queues (tasks, not bytes).
/// Sized for burst absorption across all workers before producers observe
/// backpressure.
pub const DEFAULT_GLOBAL_QUEUE_CAPACITY: usize = 8192;
/// Default initial slot count for each worker's resizable local priority queue.
///
/// This is a retained-storage policy, not an admission bound. The Chase-Lev
/// queues grow when full and normalize this value to a supported power of two.
pub const DEFAULT_LOCAL_QUEUE_INITIAL_CAPACITY: usize = 128;

/// Configuration settings for executor behavior and performance characteristics.
///
/// This struct encapsulates all tunable parameters that affect executor operation,
/// including thread pool sizes, queue capacities, and various performance optimizations.
#[allow(clippy::module_name_repetitions)]
pub struct ExecutorConfig {
    /// Number of worker threads for parallel tasks
    pub worker_threads: usize,
    /// Number of threads dedicated to async tasks
    pub async_threads: usize,
    /// Maximum aggregate size of the workers' external admission queues.
    ///
    /// Executor construction partitions this bound across workers without
    /// exceeding it. The value must supply at least two slots per worker.
    pub max_global_queue_size: usize,
    /// Initial slot count for each resizable per-worker local priority queue.
    ///
    /// Values below the deque minimum normalize upward. Local queues grow when
    /// full; [`Self::max_global_queue_size`] is the external admission bound.
    pub local_queue_initial_capacity: usize,
    /// Thread name prefix for worker threads
    pub thread_name_prefix: String,
    /// Whether each worker is confined to one logical processor.
    ///
    /// [`WorkerPlacement::Pinned`] can fail executor construction; see
    /// [`ExecutorError::WorkerPlacementFailed`](crate::error::ExecutorError::WorkerPlacementFailed).
    pub worker_placement: WorkerPlacement,
    /// Whether to enable metrics collection
    #[cfg(feature = "metrics")]
    pub enable_metrics: bool,
    /// Task cleanup configuration
    pub cleanup: CleanupConfig,
}

impl Default for ExecutorConfig {
    fn default() -> Self {
        Self {
            worker_threads: super::logical_parallelism(),
            async_threads: (super::logical_parallelism() / 4).max(1),
            max_global_queue_size: DEFAULT_GLOBAL_QUEUE_CAPACITY,
            local_queue_initial_capacity: DEFAULT_LOCAL_QUEUE_INITIAL_CAPACITY,
            thread_name_prefix: "moirai-worker".into(),
            worker_placement: WorkerPlacement::default(),
            #[cfg(feature = "metrics")]
            enable_metrics: true,
            cleanup: CleanupConfig::default(),
        }
    }
}

impl ExecutorConfig {
    /// Number of worker threads for parallel tasks.
    ///
    /// Build a configuration with [`ExecutorBuilder`](super::ExecutorBuilder)
    /// and read it back through these getters:
    ///
    /// ```
    /// use moirai_core::executor::{CleanupConfig, ExecutorBuilder, WorkerPlacement};
    ///
    /// let config = ExecutorBuilder::new()
    ///     .worker_threads(2)
    ///     .async_threads(1)
    ///     .max_global_queue_size(64)
    ///     .local_queue_initial_capacity(16)
    ///     .thread_name_prefix("app-worker")
    ///     .worker_placement(WorkerPlacement::Unbound)
    ///     .cleanup_config(CleanupConfig::default().with_max_retained_tasks(2_048))
    ///     .into_config();
    ///
    /// assert_eq!(config.worker_threads(), 2);
    /// assert_eq!(config.async_threads(), 1);
    /// assert_eq!(config.max_global_queue_size(), 64);
    /// assert_eq!(config.local_queue_initial_capacity(), 16);
    /// assert_eq!(config.thread_name_prefix(), "app-worker");
    /// assert_eq!(config.worker_placement(), WorkerPlacement::Unbound);
    /// assert_eq!(config.cleanup().max_retained_tasks(), 2_048);
    /// ```
    #[must_use]
    pub const fn worker_threads(&self) -> usize {
        self.worker_threads
    }

    /// Number of threads dedicated to async tasks.
    #[must_use]
    pub const fn async_threads(&self) -> usize {
        self.async_threads
    }

    /// Maximum aggregate size of the workers' external admission queues.
    #[must_use]
    pub const fn max_global_queue_size(&self) -> usize {
        self.max_global_queue_size
    }

    /// Initial slot count for each resizable per-worker local priority queue.
    #[must_use]
    pub const fn local_queue_initial_capacity(&self) -> usize {
        self.local_queue_initial_capacity
    }

    /// Thread name prefix for worker threads.
    #[must_use]
    pub fn thread_name_prefix(&self) -> &str {
        &self.thread_name_prefix
    }

    /// Whether each worker is confined to one logical processor.
    #[must_use]
    pub const fn worker_placement(&self) -> WorkerPlacement {
        self.worker_placement
    }

    /// Whether metrics collection is enabled.
    #[cfg(feature = "metrics")]
    #[must_use]
    pub const fn metrics_enabled(&self) -> bool {
        self.enable_metrics
    }

    /// Completed-task retention configuration.
    #[must_use]
    pub const fn cleanup(&self) -> &CleanupConfig {
        &self.cleanup
    }
}

/// Configuration for completed-task retention.
///
/// The executor releases the state of finished tasks in whole blocks of 1,024
/// tasks as it registers new ones, so retained memory follows the spawn rate
/// without a background thread. A block is released once every task in it has
/// finished and either its newest completion is older than
/// `task_retention_duration` or more than `max_retained_tasks` finished tasks
/// are retained. One long-running task therefore keeps its own block resident.
///
/// A released task still reports as completed to `wait_for_task` and accepts
/// `cancel_task` as a no-op; only its status and statistics are gone, so
/// `task_status` and `task_stats` return `None`.
#[derive(Debug, Clone)]
pub struct CleanupConfig {
    /// How long finished-task metadata stays observable.
    ///
    /// # Default: 5 minutes
    pub task_retention_duration: core::time::Duration,

    /// Whether the executor releases finished-task metadata at all.
    ///
    /// When disabled every task's metadata is retained for the executor's
    /// lifetime and memory grows with the number of tasks spawned.
    /// # Default: true
    pub enable_automatic_cleanup: bool,

    /// Most finished tasks retained regardless of age, rounded up to whole
    /// blocks of 1,024 tasks.
    ///
    /// This is the hard bound on retained memory for a workload that finishes
    /// tasks faster than `task_retention_duration` elapses.
    /// # Default: 10,000 tasks
    pub max_retained_tasks: usize,
}

impl Default for CleanupConfig {
    fn default() -> Self {
        Self {
            task_retention_duration: core::time::Duration::from_mins(5),
            enable_automatic_cleanup: true,
            max_retained_tasks: 10_000,
        }
    }
}

impl CleanupConfig {
    /// Set how long finished-task metadata stays observable.
    ///
    /// ```
    /// use core::time::Duration;
    /// use moirai_core::executor::CleanupConfig;
    ///
    /// let cleanup = CleanupConfig::default()
    ///     .with_task_retention_duration(Duration::from_secs(30))
    ///     .with_automatic_cleanup(true)
    ///     .with_max_retained_tasks(4_096);
    ///
    /// assert_eq!(cleanup.task_retention_duration(), Duration::from_secs(30));
    /// assert!(cleanup.automatic_cleanup_enabled());
    /// assert_eq!(cleanup.max_retained_tasks(), 4_096);
    /// ```
    #[must_use]
    pub const fn with_task_retention_duration(mut self, duration: core::time::Duration) -> Self {
        self.task_retention_duration = duration;
        self
    }

    /// Set whether the executor releases finished-task metadata at all.
    #[must_use]
    pub const fn with_automatic_cleanup(mut self, enabled: bool) -> Self {
        self.enable_automatic_cleanup = enabled;
        self
    }

    /// Set the most finished tasks retained regardless of age.
    #[must_use]
    pub const fn with_max_retained_tasks(mut self, tasks: usize) -> Self {
        self.max_retained_tasks = tasks;
        self
    }

    /// How long finished-task metadata stays observable.
    #[must_use]
    pub const fn task_retention_duration(&self) -> core::time::Duration {
        self.task_retention_duration
    }

    /// Whether the executor releases finished-task metadata at all.
    #[must_use]
    pub const fn automatic_cleanup_enabled(&self) -> bool {
        self.enable_automatic_cleanup
    }

    /// Most finished tasks retained regardless of age.
    #[must_use]
    pub const fn max_retained_tasks(&self) -> usize {
        self.max_retained_tasks
    }
}
