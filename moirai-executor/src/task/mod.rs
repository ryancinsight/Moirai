//! Task management and execution abstractions.
//!
//! This module provides types and functionality for task lifecycle management,
//! specifically per-task metadata tracking consumed by the task registry.

use std::time::{Duration, Instant};

use moirai_core::Priority;

/// Task metadata for tracking and debugging
#[derive(Debug, Clone)]
pub struct TaskMetadata {
    /// Executor-unique task identifier.
    pub id: u64,
    /// Instant the task was accepted.
    pub created_at: Instant,
    /// Instant the body started, once running.
    pub started_at: Option<Instant>,
    /// Instant the body finished, once complete.
    pub completed_at: Option<Instant>,
    /// Worker that executed the body, once assigned.
    pub worker_id: Option<usize>,
    /// Priority the task was spawned with.
    pub priority: Priority,
    /// True when the task ended without producing a result: a cancel request
    /// was honored before the body ran, or the task was discarded unfinished.
    pub cancelled: bool,
}

impl TaskMetadata {
    /// Create new task metadata
    pub fn new(id: u64) -> Self {
        Self {
            id,
            created_at: Instant::now(),
            started_at: None,
            completed_at: None,
            worker_id: None,
            priority: Priority::Normal,
            cancelled: false,
        }
    }

    /// Mark task as started
    pub fn mark_started(&mut self, worker_id: usize) {
        self.started_at = Some(Instant::now());
        self.worker_id = Some(worker_id);
    }

    /// Mark task as completed
    pub fn mark_completed(&mut self) {
        self.completed_at = Some(Instant::now());
    }

    /// Executor-unique task identifier.
    ///
    /// ```
    /// use moirai_executor::TaskMetadata;
    ///
    /// let mut metadata = TaskMetadata::new(3);
    /// metadata.mark_started(1);
    /// metadata.mark_completed();
    /// assert_eq!(metadata.id(), 3);
    /// assert_eq!(metadata.worker_id(), Some(1));
    /// assert!(metadata.started_at().is_some());
    /// assert!(metadata.completed_at() >= metadata.started_at());
    /// assert!(!metadata.cancelled());
    /// ```
    #[must_use]
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Instant the task was accepted.
    #[must_use]
    pub const fn created_at(&self) -> Instant {
        self.created_at
    }

    /// Instant the body started, once running.
    #[must_use]
    pub const fn started_at(&self) -> Option<Instant> {
        self.started_at
    }

    /// Instant the body finished, once complete.
    #[must_use]
    pub const fn completed_at(&self) -> Option<Instant> {
        self.completed_at
    }

    /// Worker that executed the body, once assigned.
    #[must_use]
    pub const fn worker_id(&self) -> Option<usize> {
        self.worker_id
    }

    /// Priority the task was spawned with.
    #[must_use]
    pub const fn priority(&self) -> Priority {
        self.priority
    }

    /// Whether the task ended without producing a result.
    #[must_use]
    pub const fn cancelled(&self) -> bool {
        self.cancelled
    }

    /// Get task execution duration.
    ///
    /// The nanosecond count of this duration is what task statistics store in
    /// `elapsed`. For every interval that fits in `u64` nanoseconds the two
    /// are the same value.
    pub fn execution_duration(&self) -> Option<Duration> {
        match (self.started_at, self.completed_at) {
            (Some(start), Some(end)) => Some(end.duration_since(start)),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_duration_nanoseconds_match_the_elapsed_field() {
        let start = Instant::now();
        let nanos = 1_500_u64;
        let mut metadata = TaskMetadata::new(7);
        metadata.started_at = Some(start);
        metadata.completed_at = Some(start + Duration::from_nanos(nanos));
        let duration = metadata
            .execution_duration()
            .expect("start and completion are ordered");
        let historical = duration.as_nanos() as u64;
        assert_eq!(historical, nanos);
        assert_eq!(Duration::from_nanos(historical), duration);
    }
}
