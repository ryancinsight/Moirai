use std::sync::Arc;
use std::time::Duration;
use std::{future::Future, pin::Pin};

use moirai_core::{
    error::{ExecutorError, ExecutorResult, TaskError, TaskErrorKind},
    executor::{TaskManager, TaskStats, TaskStatus},
    task::TaskId,
};

use super::{HybridExecutor, async_state::AsyncTasks};
use crate::registry::CancelOutcome;
use crate::schedule::WorkScheduler;

impl<S: WorkScheduler> TaskManager for HybridExecutor<S> {
    /// Cooperative cancellation.
    ///
    /// Contract: a queued task that has not started skips its body when a
    /// worker dequeues it — the task completes with `TaskError::Cancelled` and
    /// status `Cancelled`. A started async task spawned via `spawn_async` is
    /// woken by the executor, which retains it between polls, and observes the
    /// request at its next poll boundary, dropping the future and completing
    /// with `TaskError::Cancelled`; its event source need not wake it. A poll
    /// already returning its value may complete instead. A started sync or blocking
    /// task is **not** preempted and runs to completion. Cancelling an
    /// already-completed task is a no-op `Ok(())`. An unknown task ID is an
    /// error.
    fn cancel_task(&self, id: TaskId) -> ExecutorResult<()> {
        match AsyncTasks::cancel(&self.task_registry, id.0) {
            Some(CancelOutcome::Requested | CancelOutcome::AlreadyCompleted) => Ok(()),
            None => Err(ExecutorError::SpawnFailed(TaskError::InvalidOperation)),
        }
    }

    /// Status from the task registry's lifecycle state.
    ///
    /// `Queued` until a worker starts the body, `Running` until the task
    /// settles, then exactly one terminal state. `Cancelled` when the handle
    /// resolves to `TaskError::Cancelled`. `Failed` when it resolves to any
    /// other `TaskError` — a panic in the body, in a capture's or the async
    /// future's destructor (ADR 0084), or typed resource exhaustion — the
    /// tasks the executor's `failed` metric counts. `Completed` when it
    /// resolves to the task's output, including a closure that returned an
    /// `Err` value. The failure is published with the completion, so a task
    /// is never reported `Completed` and later `Failed`. `None` for an
    /// unknown id or one the retention policy released.
    fn task_status(&self, id: TaskId) -> Option<TaskStatus> {
        self.task_registry.status(id.0)
    }

    /// Event-driven completion wait.
    ///
    /// The future registers a completion waker with the task registry and
    /// returns `Pending`; `mark_completed`/`mark_cancelled` wake it exactly
    /// (no polling loop and no thread-blocking sleep). A timeout owns one PAL
    /// timer, which wakes the same task when its deadline expires.
    /// Completion is observed before the deadline on every poll, so a task
    /// already published as complete wins a simultaneous timeout observation.
    fn wait_for_task(
        &self,
        id: TaskId,
        timeout: Option<core::time::Duration>,
    ) -> impl core::future::Future<Output = ExecutorResult<()>> + Send {
        let registry = Arc::clone(&self.task_registry);
        let mut timer = timeout.map(moirai_pal::timer::sleep);

        std::future::poll_fn(move |context| {
            match registry.completion(id.0) {
                Some(true) => {
                    // Drop the timer now so its driver entry is cancelled
                    // instead of staying until the deadline while the wait
                    // is kept.
                    timer = None;
                    return std::task::Poll::Ready(Ok(()));
                }
                Some(false) => {}
                None => {
                    return std::task::Poll::Ready(Err(ExecutorError::SpawnFailed(
                        TaskError::InvalidOperation,
                    )));
                }
            }
            if let Some(timer) = timer.as_mut() {
                match Pin::new(timer).poll(context) {
                    std::task::Poll::Ready(Ok(())) => {
                        return std::task::Poll::Ready(Err(ExecutorError::SpawnFailed(
                            TaskError::Timeout,
                        )));
                    }
                    std::task::Poll::Ready(Err(_)) => {
                        return std::task::Poll::Ready(Err(ExecutorError::SpawnFailed(
                            TaskError::ExecutionFailed(TaskErrorKind::Io),
                        )));
                    }
                    std::task::Poll::Pending => {}
                }
            }

            registry.register_waker(id.0, context.waker());
            // Re-check after registration: completion publishes the timestamp
            // before taking the waker, so a completion that raced ahead of the
            // registration is visible here and must not be lost.
            if registry.is_completed(id.0) {
                timer = None;
                return std::task::Poll::Ready(Ok(()));
            }

            std::task::Poll::Pending
        })
    }

    /// Statistics limited to what the executor actually tracks.
    ///
    /// `priority` is the value recorded at spawn; timing fields come from the
    /// registry's lifecycle timestamps.
    fn task_stats(&self, id: TaskId) -> Option<TaskStats> {
        self.task_registry
            .metadata_with_status(id.0)
            .map(|(metadata, status)| {
                TaskStats::new(id, status, metadata.priority, metadata.created_at)
                    .with_start_time(metadata.started_at)
                    .with_completion_time(metadata.completed_at)
                    .with_elapsed(metadata.execution_duration().unwrap_or(Duration::ZERO))
            })
    }
}
