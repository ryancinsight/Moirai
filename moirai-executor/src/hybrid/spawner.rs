use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use moirai_core::{
    Priority,
    error::ExecutorResult,
    executor::TaskSpawner,
    task::{Task, TaskHandle, TaskId, TaskResultSender},
};

use super::{HybridExecutor, MetricsRef, async_state::AsyncFutureState};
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
        self.spawn_async_job(future, |_| ((), None))
    }

    fn spawn_async_job<F, H>(
        &self,
        future: F,
        result: impl FnOnce(TaskId) -> (H, Option<TaskResultSender<F::Output>>),
    ) -> ExecutorResult<H>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        let (task_id, lifecycle) = self.register_scheduled_task(Priority::Normal)?;
        let (handle, result_sender) = result(task_id);
        let state = if result_sender.is_some() {
            let state = AsyncFutureState::new_cancellable(
                self.scheduler.clone(),
                future,
                lifecycle,
                result_sender,
                Arc::clone(&self.metrics),
                (task_id.0, Arc::clone(&self.async_cancel_wakers)),
            );
            let weak = Arc::downgrade(&state);
            let erased: std::sync::Weak<dyn super::async_state::CancelWake> = weak;
            self.async_cancel_wakers.insert(task_id.0, erased);
            state
        } else {
            AsyncFutureState::new(
                self.scheduler.clone(),
                future,
                lifecycle,
                result_sender,
                Arc::clone(&self.metrics),
            )
        };
        // On `Err`, `schedule` drops `state` (removing `task_id` in `Drop`)
        // unless a concurrent `cancel_task` already upgraded and removed it.
        state.schedule()?;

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
        self.spawn_async_job(future, |task_id| {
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
                let running = match lifecycle.start_unless_cancelled(worker_id) {
                    Ok(running) => running,
                    Err(completion) => {
                        completion.notify();
                        metrics.get().record_task_cancelled();
                        return;
                    }
                };
                // Catch here (not only at the job level) so `complete()` runs and
                // the executor-level completed/failed metric is recorded, matching
                // `send_task_result`.
                match catch_unwind(AssertUnwindSafe(func)) {
                    Ok(()) => {
                        metrics
                            .get()
                            .record_task_completed(running.complete().notify());
                    }
                    Err(_) => {
                        running.complete().notify();
                        metrics.get().record_task_failed();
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
