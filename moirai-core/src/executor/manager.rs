//! Task management and status tracking.

use crate::error::ExecutorResult;
use crate::platform::Instant;
use crate::{Priority, TaskId};

/// Task management and monitoring capabilities.
///
/// This trait provides operations for managing and monitoring running tasks.
/// It follows the Interface Segregation Principle by separating management
/// concerns from spawning concerns.
///
/// # Behavior Guarantees
/// - All operations are thread-safe and non-blocking where possible
/// - Task state is eventually consistent across all observers
/// - Cancellation is cooperative and may not be immediate
/// - Statistics are updated atomically and consistently
///
/// # Performance Characteristics
/// - Status queries: O(1) lookup time, < 50ns typical latency
/// - Cancellation: O(1) operation, cooperative completion
/// - Statistics: Atomic operations, minimal overhead
pub trait TaskManager: Send + Sync + 'static {
    /// Request cancellation of a task.
    ///
    /// Queued work skips execution. Async work is dropped at a poll boundary
    /// without help from its event source; a poll already returning its
    /// result may complete instead. Running synchronous and blocking closures
    /// are not forcibly interrupted. Cancelling a settled task succeeds
    /// without changing its outcome.
    ///
    /// # Arguments
    /// * `id` - The unique identifier of the task to cancel
    ///
    /// # Errors
    /// Returns an executor error when the task id is unknown.
    fn cancel_task(&self, id: TaskId) -> ExecutorResult<()>;

    /// Get the current status of a task.
    ///
    /// # Behavior Guarantees
    /// - Returns None if task ID is not found
    /// - Status is eventually consistent across threads
    /// - Completed tasks may be garbage collected after timeout
    /// - Status transitions are monotonic (no backwards moves)
    ///
    /// # Performance Characteristics
    /// - O(1) lookup time using hash table
    /// - Latency: < 50ns for status query
    /// - Memory: Minimal overhead for status tracking
    /// - Non-blocking: Never blocks calling thread
    fn task_status(&self, id: TaskId) -> Option<TaskStatus>;

    /// Wait for a task to settle, optionally bounded by a timer.
    ///
    /// Completion includes success, failure, and cancellation; collect the task
    /// handle to inspect its result. A positive timeout wakes the wait at its
    /// deadline, ends only the wait, and leaves the underlying task running.
    /// Completion already visible when polled wins a simultaneous deadline
    /// observation. Waking is event-driven, with no busy polling.
    ///
    /// # Errors
    /// - `SpawnFailed(TaskError::Timeout)` when the deadline expires first.
    /// - `SpawnFailed(TaskError::ExecutionFailed(TaskErrorKind::Io))` when the
    ///   deadline timer cannot be armed.
    /// - `SpawnFailed(TaskError::InvalidOperation)` for an unknown task.
    fn wait_for_task(
        &self,
        id: TaskId,
        timeout: Option<core::time::Duration>,
    ) -> impl core::future::Future<Output = ExecutorResult<()>> + Send;

    /// Get statistics about task execution.
    ///
    /// # Behavior Guarantees
    /// - Returns None if task ID is not found or stats not enabled
    /// - Statistics are eventually consistent
    /// - Timing measurements use high-resolution monotonic clock
    /// - Memory usage tracking depends on executor configuration
    ///
    /// # Performance Characteristics
    /// - Lookup: O(1) hash table access
    /// - Overhead: ~100 bytes per task when metrics enabled
    /// - Collection cost: < 5% runtime overhead when enabled
    fn task_stats(&self, id: TaskId) -> Option<TaskStats>;
}

/// Status of a task within the executor.
///
/// Task status transitions follow a strict state machine:
/// Queued → Running → (Completed | Cancelled | Failed)
///
/// # State Transitions
/// - Queued: Initial state when task is spawned
/// - Running: Task is currently executing on a worker thread
/// - Completed: Task finished successfully
/// - Cancelled: Task was cancelled before or during execution
/// - Failed: Task encountered an error or panic
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TaskStatus {
    /// Task is queued but not yet started
    ///
    /// # Guarantees
    /// - Task will eventually transition to Running
    /// - Cancellation is possible in this state
    /// - Memory has been allocated for task execution
    Queued,

    /// Task is currently running
    ///
    /// # Guarantees
    /// - Task is actively executing on a worker thread
    /// - Cancellation is cooperative in this state
    /// - Progress is being made toward completion
    Running,

    /// Task completed successfully
    ///
    /// # Guarantees
    /// - Task result is available via task handle
    /// - No further state transitions possible
    /// - Resources have been cleaned up
    Completed,

    /// Task ended without a result
    ///
    /// Reached when a cancel request is honored, or when the executor discards
    /// the task before it finishes (for example at shutdown). The task's handle
    /// resolves to `TaskError::Cancelled` in both cases.
    ///
    /// # Guarantees
    /// - Task did not complete normally
    /// - Cancellation was requested and honored, or the task was discarded
    /// - Resources have been cleaned up
    Cancelled,

    /// Task failed with an error
    ///
    /// # Guarantees
    /// - Task encountered an unrecoverable error
    /// - Error information is available via task handle
    /// - Resources have been cleaned up
    Failed,
}

impl core::fmt::Display for TaskStatus {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Queued => write!(f, "Queued"),
            Self::Running => write!(f, "Running"),
            Self::Completed => write!(f, "Completed"),
            Self::Cancelled => write!(f, "Cancelled"),
            Self::Failed => write!(f, "Failed"),
        }
    }
}

/// Detailed statistics about a specific task.
///
/// Task statistics report the lifecycle timing the executor actually
/// tracks: spawn, start, and completion timestamps from a monotonic
/// high-resolution clock, plus the derived execution duration.
#[derive(Debug, Clone)]
pub struct TaskStats {
    /// Task identifier
    pub id: TaskId,
    /// Current status
    pub status: TaskStatus,
    /// Priority level
    pub priority: Priority,
    /// When the task was spawned
    pub spawn_time: Instant,
    /// When the task started executing (if started)
    pub start_time: Option<Instant>,
    /// When the task completed (if completed)
    pub completion_time: Option<Instant>,
    /// Wall-clock interval from start to completion, or zero when either
    /// instant is absent.
    ///
    /// Filled from the same monotonic instants as [`Self::execution_time`].
    /// It is not accounted CPU time.
    pub elapsed: core::time::Duration,
}

impl TaskStats {
    /// Statistics for a task that has not started: no start or completion
    /// instant and a zero elapsed interval.
    ///
    /// Executors fill the remaining lifecycle fields with the `with_*`
    /// setters.
    ///
    /// ```
    /// use moirai_core::executor::{TaskStats, TaskStatus};
    /// use moirai_core::platform::Instant;
    /// use moirai_core::{Priority, TaskId};
    ///
    /// let spawned = Instant::now();
    /// let started = Instant::now();
    /// let finished = Instant::now();
    /// let stats = TaskStats::new(TaskId::new(7), TaskStatus::Completed, Priority::High, spawned)
    ///     .with_start_time(Some(started))
    ///     .with_completion_time(Some(finished))
    ///     .with_elapsed(finished.duration_since(started));
    ///
    /// assert_eq!(stats.id(), TaskId::new(7));
    /// assert_eq!(stats.status(), TaskStatus::Completed);
    /// assert_eq!(stats.priority(), Priority::High);
    /// assert_eq!(stats.spawn_time(), spawned);
    /// assert_eq!(stats.start_time(), Some(started));
    /// assert_eq!(stats.completion_time(), Some(finished));
    /// assert_eq!(stats.execution_time(), Some(stats.elapsed()));
    /// ```
    #[must_use]
    pub const fn new(
        id: TaskId,
        status: TaskStatus,
        priority: Priority,
        spawn_time: Instant,
    ) -> Self {
        Self {
            id,
            status,
            priority,
            spawn_time,
            start_time: None,
            completion_time: None,
            elapsed: core::time::Duration::ZERO,
        }
    }

    /// Set when the task started executing, or `None` if it has not.
    #[must_use]
    pub const fn with_start_time(mut self, start_time: Option<Instant>) -> Self {
        self.start_time = start_time;
        self
    }

    /// Set when the task completed, or `None` if it has not.
    #[must_use]
    pub const fn with_completion_time(mut self, completion_time: Option<Instant>) -> Self {
        self.completion_time = completion_time;
        self
    }

    /// Set the wall-clock interval from start to completion.
    #[must_use]
    pub const fn with_elapsed(mut self, elapsed: core::time::Duration) -> Self {
        self.elapsed = elapsed;
        self
    }

    /// Task identifier.
    #[must_use]
    pub const fn id(&self) -> TaskId {
        self.id
    }

    /// Status when the statistics were taken.
    #[must_use]
    pub const fn status(&self) -> TaskStatus {
        self.status
    }

    /// Priority level.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// When the task was spawned.
    #[must_use]
    pub const fn spawn_time(&self) -> Instant {
        self.spawn_time
    }

    /// When the task started executing, if it has.
    #[must_use]
    pub const fn start_time(&self) -> Option<Instant> {
        self.start_time
    }

    /// When the task completed, if it has.
    #[must_use]
    pub const fn completion_time(&self) -> Option<Instant> {
        self.completion_time
    }

    /// Wall-clock interval from start to completion, or zero when either
    /// instant is absent.
    #[must_use]
    pub const fn elapsed(&self) -> core::time::Duration {
        self.elapsed
    }

    /// Returns the total execution time of the task, if available.
    ///
    /// # Returns
    /// `Some(duration)` if the task has completed execution, `None` if still running or queued.
    #[must_use]
    pub fn execution_time(&self) -> Option<core::time::Duration> {
        match (&self.start_time, &self.completion_time) {
            (Some(start), Some(end)) => Some(end.duration_since(*start)),
            _ => None,
        }
    }

    /// Returns the time the task spent in the queue before execution.
    ///
    /// # Returns
    /// - `Some(duration_since_spawn)` if task is still queued
    /// - `Some(queue_duration)` if task has started execution
    /// - `None` if timing information is unavailable
    #[must_use]
    pub fn queue_time(&self) -> Option<core::time::Duration> {
        match &self.start_time {
            Some(start) => Some(start.duration_since(self.spawn_time)),
            None => Some(Instant::now().duration_since(self.spawn_time)),
        }
    }

    /// Returns whether the task is currently active (queued or running).
    #[must_use]
    pub fn is_active(&self) -> bool {
        matches!(self.status, TaskStatus::Queued | TaskStatus::Running)
    }

    /// Returns whether the task has reached a terminal state.
    #[must_use]
    pub fn is_finished(&self) -> bool {
        matches!(
            self.status,
            TaskStatus::Completed | TaskStatus::Cancelled | TaskStatus::Failed
        )
    }
}
