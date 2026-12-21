use crate::{MoiraiBuilder, MoiraiScope};
#[cfg(feature = "metrics")]
use moirai_core::executor::Executor;
use moirai_core::{
    Priority, Task, TaskHandle,
    error::*,
    executor::{ExecutorControl, TaskSpawner},
};
use moirai_executor::{BlockingTask, HybridExecutor, SyncTask};
use std::{future::Future, sync::Arc, time::Duration};

/// The main Moirai runtime that provides a unified interface for hybrid concurrency.
///
/// This is the primary entry point for using Moirai. It provides methods for spawning
/// both async and parallel tasks, managing their execution, and coordinating between
/// different execution models.
///
/// # Examples
///
/// ```
/// use moirai::Moirai;
/// use std::sync::atomic::{AtomicU32, Ordering};
/// use std::sync::Arc;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// // Create a new runtime
/// let runtime = Moirai::new()?;
///
/// // Spawn a parallel task
/// let counter = Arc::new(AtomicU32::new(0));
/// let counter_clone = counter.clone();
/// let handle = runtime.spawn_fn(move || {
///     for _ in 0..1000 {
///         counter_clone.fetch_add(1, Ordering::Relaxed);
///     }
///     counter_clone.load(Ordering::Relaxed)
/// });
///
/// // Spawn an async task
/// let async_handle = runtime.spawn_async(async {
///     // Simulate some async work
///     std::thread::sleep(std::time::Duration::from_millis(10));
///     "async task completed"
/// });
///
/// // The tasks will execute concurrently
/// println!("Tasks spawned, runtime is working...");
///
/// // Shutdown gracefully
/// runtime.shutdown();
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct Moirai {
    pub(crate) executor: Arc<HybridExecutor>,
}

impl Moirai {
    /// Create a new Moirai runtime with default configuration.
    ///
    /// # Errors
    ///
    /// Returns an error if the runtime cannot be initialized.
    pub fn new() -> ExecutorResult<Self> {
        Self::builder().build()
    }

    /// Create a builder for configuring the Moirai runtime.
    #[must_use]
    pub fn builder() -> MoiraiBuilder {
        MoiraiBuilder::new()
    }

    fn spawn_or_panic<T>(
        &self,
        result: ExecutorResult<TaskHandle<T>>,
        message: &'static str,
    ) -> TaskHandle<T> {
        result.expect(message)
    }

    fn dispatch_or_panic(&self, result: ExecutorResult<()>, message: &'static str) {
        result.expect(message);
    }

    /// Spawn a task for parallel execution.
    ///
    /// This is a convenience method for spawning CPU-bound tasks.
    ///
    /// # Panics
    ///
    /// Panics if the executor fails to spawn the task, which should not happen
    /// under normal circumstances unless the runtime is shutting down.
    pub fn spawn<T>(&self, task: T) -> TaskHandle<T::Output>
    where
        T: Task,
    {
        self.spawn_or_panic(self.executor.spawn(task), "Failed to spawn task")
    }

    /// Spawn a parallel task using a closure.
    ///
    /// The task runs on the work-stealing compute workers at
    /// [`Priority::Normal`], through the same path as [`spawn`](Self::spawn).
    /// Use [`spawn_blocking`](Self::spawn_blocking) for work that blocks on
    /// I/O, locks held elsewhere, or another task's `join`, so it does not
    /// occupy a compute worker.
    ///
    /// # Panics
    ///
    /// Panics if the executor fails to spawn the task, which should not happen
    /// under normal circumstances unless the runtime is shutting down.
    pub fn spawn_fn<F, R>(&self, func: F) -> TaskHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.spawn_or_panic(
            self.executor.spawn_compute(Priority::Normal, None, func),
            "Failed to spawn task",
        )
    }

    /// Spawn an async task for execution.
    ///
    /// The task will be executed on the async thread pool.
    ///
    /// # Panics
    ///
    /// Panics if the executor fails to spawn the async task, which should not happen
    /// under normal circumstances unless the runtime is shutting down.
    pub fn spawn_async<F>(&self, future: F) -> TaskHandle<F::Output>
    where
        F: Future + Send + 'static,
        F::Output: Send + 'static,
    {
        self.spawn_or_panic(
            self.executor.spawn_async(future),
            "Failed to spawn async task",
        )
    }

    /// Spawn a blocking task that may block the current thread.
    ///
    /// Use this for I/O-bound or blocking operations.
    ///
    /// # Panics
    ///
    /// Panics if the executor fails to spawn the blocking task, which should not happen
    /// under normal circumstances unless the runtime is shutting down.
    pub fn spawn_blocking<F, R>(&self, func: F) -> TaskHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.spawn_or_panic(
            self.executor.spawn_blocking(func),
            "Failed to spawn blocking task",
        )
    }

    /// Spawn a fire-and-forget closure whose result is discarded.
    ///
    /// This is the cheapest dispatch path: it returns no handle and skips the
    /// per-task result-slot allocation that [`spawn_fn`](Self::spawn_fn)
    /// performs, making it the right choice for background work whose output is
    /// not needed (event handlers, logging, cache warming). The task is still
    /// drained on [`shutdown`](Self::shutdown).
    ///
    /// # Panics
    ///
    /// Panics if the executor fails to spawn the task, which should not happen
    /// unless the runtime is shutting down.
    pub fn spawn_detached<F>(&self, func: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.dispatch_or_panic(
            self.executor.spawn_detached(func),
            "Failed to spawn detached task",
        );
    }

    /// Run a completion-only scoped fan-out on the unified scheduler.
    ///
    /// Use this when tasks only need to publish side effects through borrowed
    /// synchronization primitives and the caller must wait for all tasks before
    /// continuing. Scoped jobs may be coalesced and start after the scope body
    /// has finished registering work.
    ///
    /// # Errors
    ///
    /// Returns an executor error if the runtime is shutting down or if a scoped
    /// task panics.
    pub fn scope<'scope, F>(&'scope self, body: F) -> ExecutorResult<()>
    where
        F: FnOnce(&MoiraiScope<'scope>) -> ExecutorResult<()>,
    {
        self.executor.scope::<BlockingTask, _>(body)
    }

    /// Run indexed work in worker-sized chunks on the unified scheduler.
    ///
    /// Use this for CPU-bound data-parallel fan-out where the caller needs
    /// completion, not one task handle per item. Work executes through the
    /// compute-worker pool; potentially blocking work belongs on [`Self::scope`].
    /// The closure may borrow data that lives for the call because all chunks
    /// complete before this method returns.
    ///
    /// # Errors
    ///
    /// Returns an executor error if the runtime is shutting down or if any
    /// chunk panics.
    pub fn for_each_indexed<'scope, F>(&'scope self, count: usize, task: F) -> ExecutorResult<()>
    where
        F: Fn(usize) + Send + Sync + 'scope,
    {
        self.executor.for_each_indexed::<SyncTask, _>(count, task)
    }

    /// Run indexed map/reduce in worker-sized chunks on the unified scheduler.
    ///
    /// `identity` must be the neutral element for `reduce`. Use this for
    /// CPU-bound indexed data-parallel reductions where per-item task handles
    /// are not required. Work executes through the compute-worker pool.
    ///
    /// # Errors
    ///
    /// Returns an executor error if the runtime is shutting down or if any
    /// chunk panics.
    pub fn map_reduce_indexed<'scope, T, Map, Reduce>(
        &'scope self,
        count: usize,
        identity: T,
        map: Map,
        reduce: Reduce,
    ) -> ExecutorResult<T>
    where
        T: Send + Clone + 'scope,
        Map: Fn(usize) -> T + Send + Sync + 'scope,
        Reduce: Fn(T, T) -> T + Send + Sync + 'scope,
    {
        self.executor
            .map_reduce_indexed::<SyncTask, _, _, _>(count, identity, map, reduce)
    }

    /// [`for_each_indexed`](Self::for_each_indexed), except that a runtime that
    /// is shutting down runs the work on the calling thread instead of
    /// returning an error.
    ///
    /// # Errors
    ///
    /// Returns an executor error if any chunk panics.
    pub fn for_each_indexed_or_inline<'scope, F>(
        &'scope self,
        count: usize,
        task: F,
    ) -> ExecutorResult<()>
    where
        F: Fn(usize) + Send + Sync + 'scope,
    {
        self.executor
            .for_each_indexed_or_inline::<SyncTask, _>(count, task)
    }

    /// [`map_reduce_indexed`](Self::map_reduce_indexed), except that a runtime
    /// that is shutting down runs the reduction on the calling thread instead
    /// of returning an error.
    ///
    /// # Errors
    ///
    /// Returns an executor error if any chunk panics.
    pub fn map_reduce_indexed_or_inline<'scope, T, Map, Reduce>(
        &'scope self,
        count: usize,
        identity: T,
        map: Map,
        reduce: Reduce,
    ) -> ExecutorResult<T>
    where
        T: Send + Clone + 'scope,
        Map: Fn(usize) -> T + Send + Sync + 'scope,
        Reduce: Fn(T, T) -> T + Send + Sync + 'scope,
    {
        self.executor
            .map_reduce_indexed_or_inline::<SyncTask, _, _, _>(count, identity, map, reduce)
    }

    /// Collect `len` values in order, running `chunk(index, range)` once per
    /// `chunk_size` output chunk; see
    /// [`HybridExecutor::map_collect_chunks_or_inline`](moirai_executor::HybridExecutor::map_collect_chunks_or_inline).
    ///
    /// # Errors
    ///
    /// Returns an executor error if a chunk panics or yields the wrong number
    /// of values.
    pub fn map_collect_chunks_or_inline<'scope, R, F, I>(
        &'scope self,
        len: usize,
        chunk_size: std::num::NonZeroUsize,
        chunk: F,
    ) -> ExecutorResult<Vec<R>>
    where
        R: Send + 'scope,
        F: Fn(usize, std::ops::Range<usize>) -> I + Send + Sync + 'scope,
        I: IntoIterator<Item = R>,
    {
        self.executor
            .map_collect_chunks_or_inline::<SyncTask, _, _, _>(len, chunk_size, chunk)
    }

    /// Spawn a task with a specific priority.
    ///
    /// Higher priority tasks will be executed before lower priority tasks.
    ///
    /// # Panics
    ///
    /// Panics if the executor fails to spawn the task with priority, which should not happen
    /// under normal circumstances unless the runtime is shutting down.
    pub fn spawn_with_priority<T>(&self, task: T, priority: Priority) -> TaskHandle<T::Output>
    where
        T: Task,
    {
        self.spawn_or_panic(
            self.executor.spawn_with_priority(task, priority, None),
            "Failed to spawn task with priority",
        )
    }

    /// Spawn a closure with priority as a task (convenience method).
    pub fn spawn_fn_with_priority<F, R>(&self, f: F, priority: Priority) -> TaskHandle<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        self.spawn_or_panic(
            self.executor.spawn_compute(priority, None, f),
            "Failed to spawn task with priority",
        )
    }

    /// Block the current thread until the future completes.
    ///
    /// This is useful for running async code from synchronous contexts.
    pub fn block_on<F>(&self, future: F) -> F::Output
    where
        F: Future,
    {
        self.executor.block_on(future)
    }

    /// Try to run pending tasks without blocking.
    ///
    /// Returns `true` if any tasks were executed, `false` if no work was available.
    #[must_use]
    pub fn try_run(&self) -> bool {
        self.executor.try_run()
    }

    /// Returns true when queued or active runtime work exists.
    #[must_use]
    pub fn has_work(&self) -> bool {
        self.executor.has_work()
    }

    /// Wait until queued and active runtime work completes without shutting down workers.
    ///
    /// Use this as a non-destructive process-fusion barrier when producers have
    /// finished submitting a batch and the runtime should process all available
    /// work before the caller continues. New tasks submitted after this method
    /// observes quiescence belong to a later batch.
    ///
    /// # Errors
    ///
    /// Returns an executor error if the scheduler join operation fails.
    pub fn join(&self) -> ExecutorResult<()> {
        self.executor.join()
    }

    /// Shutdown the runtime gracefully.
    ///
    /// Cancels live async tasks at their poll boundaries, then drains queued
    /// and active tasks before shutting down the thread pools. Running
    /// synchronous and blocking closures finish first. Calling this on the
    /// process-global handle returned by [`crate::global()`] is a no-op so
    /// shared parallel helpers remain usable.
    pub fn shutdown(&self) {
        if crate::global::is_global_executor(&self.executor) {
            return;
        }
        self.executor.shutdown();
    }

    /// Shutdown the runtime, waiting up to `timeout` for drain completion.
    ///
    /// Signals shutdown, cancels live async tasks at their poll boundaries,
    /// and waits up to `timeout` for queued and active tasks to finish.
    /// Running tasks are **not** forcefully terminated; if the
    /// timeout expires first, this method returns while draining continues in
    /// the background. Calling this on [`crate::global()`] is a no-op.
    pub fn shutdown_timeout(&self, timeout: Duration) {
        if crate::global::is_global_executor(&self.executor) {
            return;
        }
        self.executor.shutdown_timeout(timeout);
    }

    /// Check if the runtime is shutting down.
    #[must_use]
    pub fn is_shutting_down(&self) -> bool {
        self.executor.is_shutting_down()
    }

    /// Get the number of worker threads.
    #[must_use]
    pub fn worker_count(&self) -> usize {
        self.executor.worker_count()
    }

    /// Get the current load (number of pending tasks).
    #[must_use]
    pub fn load(&self) -> usize {
        self.executor.load()
    }

    /// Get runtime statistics.
    #[cfg(feature = "metrics")]
    #[must_use]
    pub fn stats(&self) -> moirai_core::executor::ExecutorStats {
        self.executor.stats()
    }

    /// Create a channel for communication, bounded at
    /// [`DEFAULT_CHANNEL_CAPACITY`].
    ///
    /// Bounded is the default because an unbounded queue converts a slow
    /// consumer into unbounded memory growth: a full channel blocks its
    /// producer (or returns [`ChannelError::Full`] from `try_send`) instead of
    /// allocating. Use [`Self::bounded_channel`] when the right capacity is
    /// known; the unbounded queue remains available as
    /// `moirai_core::channel::unbounded`, whose documentation states the cost.
    ///
    /// [`DEFAULT_CHANNEL_CAPACITY`]: moirai_core::channel::DEFAULT_CHANNEL_CAPACITY
    /// [`ChannelError::Full`]: moirai_core::channel::ChannelError::Full
    #[must_use]
    pub fn channel<T: Send + 'static>(
        &self,
    ) -> (
        moirai_core::channel::MpmcSender<T>,
        moirai_core::channel::MpmcReceiver<T>,
    ) {
        moirai_core::channel::mpmc(moirai_core::channel::DEFAULT_CHANNEL_CAPACITY)
    }

    /// Create a bounded channel with an explicit capacity.
    #[must_use]
    pub fn bounded_channel<T: Send + 'static>(
        &self,
        capacity: usize,
    ) -> (
        moirai_core::channel::MpmcSender<T>,
        moirai_core::channel::MpmcReceiver<T>,
    ) {
        moirai_core::channel::mpmc(capacity)
    }
}

impl Default for Moirai {
    fn default() -> Self {
        Self::new().expect("Failed to create default Moirai runtime")
    }
}
mod manager;
mod spawner;
