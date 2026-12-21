use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use moirai_core::{
    Priority,
    error::ExecutorResult,
    executor::TaskSpawner,
    task::{Task, TaskHandle, TaskId, TaskResultSender},
};

use super::{
    HybridExecutor, MetricsRef,
    async_state::{Admission, AsyncFutureState},
    result::{TaskEnd, cancel_task_result, send_task_result},
};
use crate::schedule::{BlockingTask, SyncTask, WorkScheduler};

impl<S: WorkScheduler> HybridExecutor<S> {
    /// Spawn a future whose completion needs no task handle.
    ///
    /// The future runs on the same scheduler as [`TaskSpawner::spawn_async`]
    /// with the same task tracking, panic isolation, and shutdown behavior.
    /// A future can publish its own result without allocating a blocking
    /// task result slot as well.
    ///
    /// # Errors
    ///
    /// Returns the scheduler's admission error if shutdown or queue
    /// saturation prevents the first poll from being queued.
    pub fn spawn_async_detached<F>(&self, future: F) -> ExecutorResult<()>
    where
        F: Future<Output = ()> + Send + 'static,
    {
        self.spawn_async_job(future, false, |_| ((), None))
    }

    /// Admit a future and its first poll; `retained` futures carry a result
    /// handle and are owned by the executor until they settle.
    fn spawn_async_job<F, H>(
        &self,
        future: F,
        retained: bool,
        result: impl FnOnce(TaskId) -> (H, Option<TaskResultSender<F::Output>>),
    ) -> ExecutorResult<H>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let (handle, state) = if retained {
            let (task_id, lifecycle, cell) = self.register_retained_task();
            let (handle, result_sender) = result(task_id);
            // A handle-bearing task is retained by the executor between polls,
            // so cancellation and shutdown settle it without its event source.
            // SAFETY: `cell` was registered with `lifecycle`, and the
            // scheduler clone keeps the registry alive for the task, as
            // `register_retained_task` documents.
            let (state, admission) = unsafe {
                AsyncFutureState::new_tracked(
                    self.scheduler.clone(),
                    future,
                    lifecycle,
                    result_sender,
                    Arc::clone(&self.metrics),
                    &self.async_tasks,
                    cell,
                )?
            };
            if admission == Admission::Closing {
                // Shutdown closed concurrently and its sweep may have missed
                // this task: cancel it as the sweep would, before the first
                // admission, so it settles cancelled without being polled.
                let _ = self.task_registry.request_cancel(task_id.0);
            }
            (handle, state)
        } else {
            let (task_id, lifecycle) = self.register_scheduled_task(Priority::Normal)?;
            let (handle, result_sender) = result(task_id);
            // A detached future has no handle or id to cancel by; only its
            // wakers keep it alive, as before.
            let state = AsyncFutureState::new(
                self.scheduler.clone(),
                future,
                lifecycle,
                result_sender,
                Arc::clone(&self.metrics),
            );
            (handle, state)
        };
        if let Err(error) = Arc::clone(&state).schedule() {
            // The unpolled future drops with the last reference; a concurrent
            // shutdown snapshot may briefly hold one and settles it cancelled.
            state.untrack();
            drop(state);
            return Err(error);
        }

        self.metrics.record_task_spawned();
        Ok(handle)
    }

    /// `Task`-typed adapter over the canonical closure-based
    /// [`HybridExecutor::spawn_result`] path, shared by `spawn` and
    /// `spawn_with_priority`: the task executes inside the same
    /// cancellation-aware scheduled job with panic containment, lifecycle
    /// timing, and result publication.
    fn spawn_task_job<T>(
        &self,
        task: T,
        priority: Priority,
        locality_hint: Option<usize>,
    ) -> ExecutorResult<TaskHandle<T::Output>>
    where
        T: Task + Send + 'static,
        T::Output: Send + 'static,
    {
        self.spawn_result::<SyncTask, _>(priority, locality_hint, move || task.execute())
    }
}

impl<S: WorkScheduler> TaskSpawner for HybridExecutor<S> {
    fn spawn<T>(&self, task: T) -> ExecutorResult<TaskHandle<T::Output>>
    where
        T: Task + Send + 'static,
        T::Output: Send + 'static,
    {
        let priority = task.context().priority;
        self.spawn_task_job(task, priority, None)
    }

    fn spawn_async<F>(&self, future: F) -> ExecutorResult<TaskHandle<F::Output>>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        self.spawn_async_job(future, true, |task_id| {
            let (handle, sender) = TaskHandle::new_pending(task_id);
            (handle, Some(sender))
        })
    }

    fn spawn_blocking<F, R>(&self, func: F) -> ExecutorResult<TaskHandle<R>>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        // No caller-supplied priority exists on this surface, so the spawn
        // records the default priority rather than a fabricated one.
        self.spawn_result::<BlockingTask, _>(Priority::Normal, None, func)
    }

    fn spawn_detached<F>(&self, func: F) -> ExecutorResult<()>
    where
        F: FnOnce() + Send + 'static,
    {
        // No result is collected, so no `TaskHandle::new_pending` and therefore
        // no `Arc<TaskResultSlot>` heap allocation or atomic refcount — the win
        // over routing through `spawn_result`. Lifecycle tracking and metrics
        // are preserved so shutdown drain and counters stay accurate.
        let (_task_id, lifecycle) = self.register_scheduled_task(Priority::Normal)?;
        let metrics = MetricsRef::new(&self.metrics);

        self.scheduler
            .schedule::<BlockingTask, _>(Priority::Normal, None, move |worker_id| {
                // Detached work shares the result path without a handle, so
                // metrics, capture destruction, and waiter notification follow
                // the same order as `spawn_result`.
                match lifecycle.start_unless_cancelled(worker_id) {
                    Ok(running) => {
                        let result = catch_unwind(AssertUnwindSafe(func));
                        let completion = running.finish(result.is_err());
                        send_task_result(
                            TaskEnd::Completed(result),
                            None::<TaskResultSender<()>>,
                            metrics.get(),
                            completion,
                        );
                    }
                    Err(lifecycle) => {
                        cancel_task_result(
                            func,
                            None::<TaskResultSender<()>>,
                            metrics.get(),
                            lifecycle,
                        );
                    }
                }
            })?;

        self.metrics.record_task_spawned();
        Ok(())
    }

    fn spawn_with_priority<T>(
        &self,
        task: T,
        priority: Priority,
        locality_hint: Option<usize>,
    ) -> ExecutorResult<TaskHandle<T::Output>>
    where
        T: Task + Send + 'static,
        T::Output: Send + 'static,
    {
        self.spawn_task_job(task, priority, locality_hint)
    }
}
