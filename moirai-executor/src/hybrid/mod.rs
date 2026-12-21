//! Main hybrid executor implementation.
//!
//! `HybridExecutor` exposes one public execution surface while delegating sync,
//! async, and blocking work to one scheduler facade. Sync and async-ready work
//! use the compute worker pool; blocking work uses the facade's bounded lane.
//! The work-shape choice is encoded by zero-sized marker types in
//! `crate::schedule`.

use std::{
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use moirai_core::{
    Priority,
    error::ExecutorResult,
    executor::ExecutorConfig,
    task::{TaskHandle, TaskId, TaskResultSender},
};

use self::result::{Spawned, run_spawned};
use crate::{
    metrics::ExecutorMetrics,
    registry::{
        RetainedCell, RetentionPolicy, SchedulerStateLease, TaskLifecycleToken, TaskRegistry,
    },
    schedule::{SchedulerScope, SyncTask, ThreadScheduler, WorkClass, WorkScheduler},
};

mod async_state;
mod collect;
pub(crate) mod control;
pub(crate) mod manager;
mod result;
#[cfg(test)]
mod result_tests;
#[cfg(test)]
mod retention_tests;
pub(crate) mod spawner;
#[cfg(test)]
mod tests;

#[derive(Clone, Copy)]
struct MetricsRef {
    metrics: NonNull<ExecutorMetrics>,
}

// SAFETY: `MetricsRef` points at `HybridExecutor.metrics`. Construction retains
// the metrics Arc in the scheduler's lifetime owner, and each scheduled job
// retains scheduler state until its final metrics access completes.
unsafe impl Send for MetricsRef {}

impl MetricsRef {
    #[inline]
    fn new(metrics: &Arc<ExecutorMetrics>) -> Self {
        Self {
            metrics: NonNull::from(metrics.as_ref()),
        }
    }

    #[inline]
    fn get(self) -> &'static ExecutorMetrics {
        // SAFETY: see the `Send` impl invariant. The returned reference is used
        // only inside scheduled jobs that complete before executor destruction.
        unsafe { self.metrics.as_ref() }
    }
}

/// Main hybrid executor that coordinates sync, async, and blocking tasks.
///
/// Generic over the work-stealing runtime `S` behind the
/// [`WorkScheduler`] seam; the default
/// [`ThreadScheduler`] backs the production runtime, while the parameter lets a
/// substitute (e.g. a single-threaded `wasm32` scheduler) be plugged in without
/// touching this façade.
pub struct HybridExecutor<S: WorkScheduler = ThreadScheduler> {
    config: ExecutorConfig,
    scheduler: S,
    task_registry: Arc<TaskRegistry>,
    async_tasks: Arc<async_state::AsyncTasks>,
    metrics: Arc<ExecutorMetrics>,
    shutdown_signal: Arc<AtomicBool>,
}

impl HybridExecutor<ThreadScheduler> {
    /// Create a new hybrid executor with the given configuration.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::InvalidConfiguration`](moirai_core::error::ExecutorError::InvalidConfiguration)
    /// when the configured global admission bound cannot supply at least two
    /// slots per worker,
    /// [`ExecutorError::InvalidLocalQueueInitialCapacity`](moirai_core::error::ExecutorError::InvalidLocalQueueInitialCapacity)
    /// when local capacity
    /// cannot normalize or form the required deque allocation layouts, or
    /// propagates scheduler construction failures.
    pub fn new(config: ExecutorConfig) -> ExecutorResult<Self> {
        let scheduler = ThreadScheduler::from_executor_config(&config)?;
        let task_registry = Arc::new(
            RetentionPolicy::from_cleanup(&config.cleanup)
                .map_or_else(TaskRegistry::new, TaskRegistry::with_retention),
        );
        let metrics = Arc::new(ExecutorMetrics::new());
        scheduler.retain_lifetime_owner((Arc::clone(&task_registry), Arc::clone(&metrics)));
        metrics.update_worker_counts(0, scheduler.worker_count(), scheduler.worker_count());

        Ok(Self {
            config,
            scheduler,
            task_registry,
            async_tasks: Arc::new(async_state::AsyncTasks::new()),
            metrics,
            shutdown_signal: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Run a scoped fan-out directly on the unified scheduler.
    ///
    /// This path is for completion-only work that does not require per-task
    /// result handles or lifecycle metadata. It preserves borrowing semantics
    /// by waiting for all spawned jobs before returning.
    ///
    /// `scope` is inherent to the default [`ThreadScheduler`] backing because its
    /// signature exposes a concrete [`SchedulerScope`] borrow handle, which is
    /// outside the substitutable [`WorkScheduler`]
    /// seam.
    pub fn scope<'scope, C, F>(&'scope self, body: F) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: FnOnce(&SchedulerScope<'scope, C>) -> ExecutorResult<()>,
    {
        self.scheduler.scope::<C, _>(Priority::Normal, None, body)
    }
}

impl<S: WorkScheduler> HybridExecutor<S> {
    /// Get executor configuration.
    pub fn config(&self) -> &ExecutorConfig {
        &self.config
    }

    /// Shutdown the executor gracefully.
    ///
    /// Cancels live async tasks at their poll boundaries, then drains queued
    /// work and joins the workers; see [`ExecutorControl::shutdown`].
    ///
    /// [`ExecutorControl::shutdown`]: moirai_core::executor::ExecutorControl::shutdown
    pub fn shutdown(&mut self) -> ExecutorResult<()> {
        self.shutdown_and_settle();
        Ok(())
    }

    /// Close admission, settle live async tasks, and join the scheduler.
    ///
    /// Shared by every shutdown entry point and by executor destruction.
    fn shutdown_and_settle(&self) {
        self.shutdown_signal.store(true, Ordering::Release);
        self.async_tasks.shutdown(&self.task_registry);
        self.scheduler.shutdown();
    }

    /// Get executor metrics.
    pub fn metrics(&self) -> &ExecutorMetrics {
        self.refresh_scheduler_metrics();
        &self.metrics
    }

    /// Submit an untyped synchronous job.
    pub fn submit_task<F>(&self, task: F) -> ExecutorResult<TaskId>
    where
        F: FnOnce() + Send + 'static,
    {
        self.spawn_result::<SyncTask, _>(Priority::Normal, None, task)
            .map(|handle| handle.id())
    }

    /// Spawn a closure on the compute workers and return its handle.
    ///
    /// The closure runs as a synchronous task at `priority`, with
    /// `locality_hint` naming a preferred worker, through the same path as
    /// [`TaskSpawner::spawn`](moirai_core::executor::TaskSpawner::spawn): it
    /// honors queued-task cancellation, contains panics, and records
    /// lifecycle timing. Unlike `spawn`, the closure needs no
    /// [`Task`](moirai_core::Task) wrapper, so it carries no task context
    /// into the job's inline storage. Use
    /// [`spawn_blocking`](moirai_core::executor::TaskSpawner::spawn_blocking)
    /// for work that blocks.
    ///
    /// # Errors
    ///
    /// Returns an error under the same conditions as `spawn`, for example
    /// when the executor is shutting down.
    pub fn spawn_compute<F, R>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        func: F,
    ) -> ExecutorResult<TaskHandle<R>>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.spawn_result::<SyncTask, _>(priority, locality_hint, func)
    }

    /// Canonical result-producing spawn path shared by every closure-based
    /// spawn surface (`spawn_blocking`, `submit_task`, and — via a
    /// task-executing sibling in `spawner` — the `Task`-typed surfaces).
    ///
    /// Registers the task at `priority`, allocates its pending handle, and
    /// schedules one job that honors queued-task cancellation, contains
    /// panics, records lifecycle timing, and publishes the result.
    pub(super) fn spawn_result<C, R>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        func: impl FnOnce() -> R + Send + 'static,
    ) -> ExecutorResult<TaskHandle<R>>
    where
        C: WorkClass,
        R: Send + 'static,
    {
        let (lifecycle, handle, result_sender) = self.register_result_task::<R>(priority)?;
        match self.schedule_spawned::<C, R>(
            priority,
            locality_hint,
            lifecycle,
            Some(result_sender),
            func,
        ) {
            Ok(()) => Ok(handle),
            Err(error) => Err(error),
        }
    }

    /// Schedule one job that settles a registered closure through
    /// [`run_spawned`]: it honors queued-task cancellation, contains panics,
    /// records lifecycle timing, and publishes the result to `result_sender`
    /// when one is present.
    ///
    /// Settlement is compiled once: the job hands it the closure and sender as
    /// a [`Spawned`] table, so each closure type compiles only that table and
    /// the job.
    pub(super) fn schedule_spawned<C, R>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        lifecycle: TaskLifecycleToken<SchedulerStateLease>,
        result_sender: Option<TaskResultSender<R>>,
        func: impl FnOnce() -> R + Send + 'static,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
        R: Send + 'static,
    {
        let metrics = MetricsRef::new(&self.metrics);
        // The job captures the lifecycle token, the closure, the sender, and
        // the metrics in that order, so a job dropped unrun destroys them in
        // that order.
        let scheduled =
            self.scheduler
                .schedule::<C, _>(priority, locality_hint, move |worker_id| {
                    run_spawned(
                        lifecycle,
                        worker_id,
                        &mut Spawned::new(func, result_sender),
                        metrics.get(),
                    );
                });
        if scheduled.is_ok() {
            self.metrics.record_task_spawned();
        }
        scheduled
    }

    /// Register a result-bearing task at `priority` and allocate its pending
    /// handle; compiled once per output type.
    fn register_result_task<R>(
        &self,
        priority: Priority,
    ) -> ExecutorResult<(
        TaskLifecycleToken<SchedulerStateLease>,
        TaskHandle<R>,
        TaskResultSender<R>,
    )> {
        let (task_id, lifecycle) = self.register_scheduled_task(priority)?;
        let (handle, result_sender) = TaskHandle::new_pending(task_id);
        Ok((lifecycle, handle, result_sender))
    }

    /// Run indexed work in worker-sized chunks on the unified scheduler.
    ///
    /// This path avoids per-item task handles and lifecycle metadata when the
    /// caller only needs completion for a bounded index domain.
    pub fn for_each_indexed<'scope, C, F>(&'scope self, count: usize, task: F) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: Fn(usize) + Send + Sync + 'scope,
    {
        self.scheduler
            .for_each_indexed::<C, _>(Priority::Normal, None, count, task)
    }

    /// [`for_each_indexed`](Self::for_each_indexed), except that an executor
    /// that is shutting down runs the work on the calling thread instead of
    /// returning [`ExecutorError::ShuttingDown`](moirai_core::error::ExecutorError::ShuttingDown).
    ///
    /// Refusal only happens before any item ran, so the inline run visits each
    /// index exactly once.
    ///
    /// # Errors
    ///
    /// Returns an executor error if any chunk panics.
    pub fn for_each_indexed_or_inline<'scope, C, F>(
        &'scope self,
        count: usize,
        task: F,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: Fn(usize) + Send + Sync + 'scope,
    {
        self.scheduler
            .for_each_indexed_or_inline::<C, _>(Priority::Normal, None, count, task)
    }

    /// Run indexed map/reduce in worker-sized chunks on the unified scheduler.
    pub fn map_reduce_indexed<'scope, C, T, Map, Reduce>(
        &'scope self,
        count: usize,
        identity: T,
        map: Map,
        reduce: Reduce,
    ) -> ExecutorResult<T>
    where
        C: WorkClass,
        T: Send + Clone + 'scope,
        Map: Fn(usize) -> T + Send + Sync + 'scope,
        Reduce: Fn(T, T) -> T + Send + Sync + 'scope,
    {
        self.scheduler.map_reduce_indexed::<C, _, _, _>(
            Priority::Normal,
            None,
            count,
            identity,
            map,
            reduce,
        )
    }

    /// [`map_reduce_indexed`](Self::map_reduce_indexed), except that an
    /// executor that is shutting down runs the reduction on the calling thread
    /// instead of returning
    /// [`ExecutorError::ShuttingDown`](moirai_core::error::ExecutorError::ShuttingDown).
    ///
    /// # Errors
    ///
    /// Returns an executor error if any chunk panics.
    pub fn map_reduce_indexed_or_inline<'scope, C, T, Map, Reduce>(
        &'scope self,
        count: usize,
        identity: T,
        map: Map,
        reduce: Reduce,
    ) -> ExecutorResult<T>
    where
        C: WorkClass,
        T: Send + Clone + 'scope,
        Map: Fn(usize) -> T + Send + Sync + 'scope,
        Reduce: Fn(T, T) -> T + Send + Sync + 'scope,
    {
        self.scheduler.map_reduce_indexed_or_inline::<C, _, _, _>(
            Priority::Normal,
            None,
            count,
            identity,
            map,
            reduce,
        )
    }

    /// Get the number of active workers.
    pub fn active_workers(&self) -> usize {
        self.scheduler.active_workers()
    }

    /// Get the total number of workers.
    pub fn total_workers(&self) -> usize {
        self.scheduler.worker_count()
    }

    /// Get pending task count across all workers.
    pub fn pending_tasks(&self) -> usize {
        self.scheduler.pending_tasks()
    }

    /// Returns true when queued or active scheduler work exists.
    pub fn has_work(&self) -> bool {
        self.scheduler.has_work()
    }

    /// Wait until queued and active scheduler work completes without shutting down workers.
    pub fn join(&self) -> ExecutorResult<()> {
        self.scheduler.join()?;
        self.refresh_scheduler_metrics();
        Ok(())
    }

    fn register_scheduled_task(
        &self,
        priority: Priority,
    ) -> ExecutorResult<(TaskId, TaskLifecycleToken<SchedulerStateLease>)> {
        let registry = &self.task_registry;
        // SAFETY: the returned lease borrows registry storage and never owns
        // it. Synchronous and blocking lifecycle tokens move into
        // scheduler-owned jobs; `spawn_async` moves the same token into an
        // `AsyncFutureState`, which wakers (`Arc` clones) may keep alive
        // outside any scheduler-owned job. Both placements retire the lease
        // before the registry is released: (a) `AsyncFutureState` declares its
        // `scheduler` handle as its last field, so the lifecycle lease drops
        // before the handle that keeps the scheduler, and through it the
        // registry, alive; (b) `HybridExecutor::new` installs the registry and
        // metrics as the scheduler's lifetime owner (`retain_lifetime_owner`),
        // so they outlive every scheduler handle. Each worker holds scheduler
        // state until its current job returns, including re-entrant
        // destruction.
        let (task_id, lifecycle) = unsafe { registry.register_next_scheduled_task() };
        lifecycle.set_priority(priority);
        Ok((TaskId::new(task_id), lifecycle))
    }

    /// Register an async task the executor will retain, at normal priority,
    /// with the retention cell beside its slot.
    ///
    /// The lease and the cell borrow registry storage on the same terms as
    /// [`Self::register_scheduled_task`]: the task's scheduler handle keeps
    /// the registry alive, and a block retires only after its tokens and
    /// retentions are released.
    fn register_retained_task(
        &self,
    ) -> (
        TaskId,
        TaskLifecycleToken<SchedulerStateLease>,
        NonNull<RetainedCell>,
    ) {
        // SAFETY: as in `register_scheduled_task`; the async future state that
        // receives the token and cell declares its scheduler handle last.
        let (task_id, lifecycle, cell) =
            unsafe { self.task_registry.register_next_retained_task() };
        lifecycle.set_priority(Priority::Normal);
        (TaskId::new(task_id), lifecycle, cell)
    }

    /// Register an async task at normal priority: retained, with its
    /// retention cell, or detached, without one.
    ///
    /// The lease and cell borrow registry storage on the terms of
    /// [`Self::register_retained_task`].
    fn register_async_task(
        &self,
        retained: bool,
    ) -> ExecutorResult<(
        TaskId,
        TaskLifecycleToken<SchedulerStateLease>,
        Option<NonNull<RetainedCell>>,
    )> {
        if retained {
            let (task_id, lifecycle, cell) = self.register_retained_task();
            Ok((task_id, lifecycle, Some(cell)))
        } else {
            let (task_id, lifecycle) = self.register_scheduled_task(Priority::Normal)?;
            Ok((task_id, lifecycle, None))
        }
    }

    fn refresh_scheduler_metrics(&self) {
        let snapshot = self.scheduler.metrics();
        self.metrics.update_worker_counts(
            snapshot.active_workers,
            snapshot
                .worker_count
                .saturating_sub(snapshot.active_workers),
            snapshot.worker_count,
        );
        self.metrics.update_queue_metrics(snapshot.pending_tasks);
    }
}

impl<S: WorkScheduler> Drop for HybridExecutor<S> {
    fn drop(&mut self) {
        self.shutdown_and_settle();
    }
}
