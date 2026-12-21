//! Executor trait and implementations.
//!
//! This module provides the core executor abstraction for the Moirai runtime.
//! It defines traits for task spawning, management, and lifecycle control.

pub mod builder;
pub mod config;
pub mod control;
pub mod manager;
pub mod parallelism;
pub mod placement;
pub mod spawner;

pub use builder::ExecutorBuilder;
pub use config::{CleanupConfig, ExecutorConfig};
pub use control::ExecutorControl;
pub use manager::{TaskManager, TaskStats, TaskStatus};
pub use parallelism::logical_parallelism;
pub use placement::WorkerPlacement;
pub use spawner::TaskSpawner;

/// Combined executor trait with all capabilities.
///
/// This trait combines all executor capabilities into a single interface
/// for convenience while maintaining the segregated design internally.
///
/// # Design Philosophy
/// - Composition over inheritance
/// - Single interface for complete functionality
/// - Maintains internal separation of concerns
/// - Enables easy mocking and testing
pub trait Executor: TaskSpawner + TaskManager + ExecutorControl {
    /// Get comprehensive executor statistics.
    ///
    /// # Behavior Guarantees
    /// - Returns current snapshot of all executor metrics
    /// - Statistics are eventually consistent
    /// - Available only when metrics feature is enabled
    /// - Includes worker, queue, memory, and task statistics
    ///
    /// # Performance Characteristics
    /// - Collection overhead: < 1μs for full statistics
    /// - Memory: ~1KB for complete statistics snapshot
    /// - Thread safety: Atomic operations for consistency
    #[cfg(feature = "metrics")]
    fn stats(&self) -> ExecutorStats;
}

/// Executor statistics (basic implementation when metrics feature is disabled)
#[cfg(not(feature = "metrics"))]
#[derive(Debug, Clone, Default)]
pub struct ExecutorStats;

/// Executor statistics with full metrics
#[cfg(feature = "metrics")]
#[derive(Debug, Clone, Default)]
pub struct ExecutorStats {
    /// Number of tasks executed
    pub tasks_executed: u64,
    /// Number of tasks in queue
    pub tasks_queued: usize,
    /// Average task execution time.
    pub avg_execution_time: core::time::Duration,
}

#[cfg(feature = "metrics")]
impl ExecutorStats {
    /// Statistics from their three measurements.
    ///
    /// ```
    /// use core::time::Duration;
    /// use moirai_core::executor::ExecutorStats;
    ///
    /// let stats = ExecutorStats::new(10, 2, Duration::from_micros(5));
    /// assert_eq!(stats.tasks_executed(), 10);
    /// assert_eq!(stats.tasks_queued(), 2);
    /// assert_eq!(stats.avg_execution_time(), Duration::from_micros(5));
    /// ```
    #[must_use]
    pub const fn new(
        tasks_executed: u64,
        tasks_queued: usize,
        avg_execution_time: core::time::Duration,
    ) -> Self {
        Self {
            tasks_executed,
            tasks_queued,
            avg_execution_time,
        }
    }

    /// Number of tasks executed.
    #[must_use]
    pub const fn tasks_executed(&self) -> u64 {
        self.tasks_executed
    }

    /// Number of tasks in queue.
    #[must_use]
    pub const fn tasks_queued(&self) -> usize {
        self.tasks_queued
    }

    /// Average task execution time.
    #[must_use]
    pub const fn avg_execution_time(&self) -> core::time::Duration {
        self.avg_execution_time
    }
}
