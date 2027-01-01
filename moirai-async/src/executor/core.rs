#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use moirai_core::{Priority, TaskId};
use moirai_pal::reactor::IoReactor;
use moirai_utils::CacheAligned;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use crate::executor::handle::AsyncHandle;
use crate::executor::stats::{AsyncExecutorStats, ExecutorStats};
use crate::executor::task::{STATE_COMPLETED, STATE_QUEUED, STATE_RUNNING, TaskRef};

/// Unwind guard active while a worker holds `STATE_RUNNING` on a task.
///
/// If polling the inline future (or dropping it on `Poll::Ready`) panics, this
/// guard marks the task `STATE_COMPLETED`, ensures the inline future is dropped
/// at most once, and decrements `tasks_pending` so stale wakers never re-poll
/// a panicked future and pending-task accounting never leaks.
struct PollPanicGuard<'a> {
    task: &'a TaskRef,
    stats: &'a AsyncExecutorStats,
    disarmed: bool,
}

impl Drop for PollPanicGuard<'_> {
    fn drop(&mut self) {
        if self.disarmed {
            return;
        }
        // Publish COMPLETED atomically via RMW so it stays ordered with
        // concurrent `fetch_or(STATE_QUEUED)` wakes, and any waker fired inside
        // `Future::drop` observes completion immediately.
        self.task
            .header()
            .state
            .swap(STATE_COMPLETED, Ordering::AcqRel);
        self.stats.tasks_pending.fetch_sub(1, Ordering::Relaxed);
        // SAFETY: we hold exclusive `STATE_RUNNING` access to the inline
        // future; `drop_future_inline` guards against double-drop via
        // `future_live.swap(false)`.
        unsafe { self.task.drop_future_inline() };
    }
}

/// Shared executor state reached through a single `Arc`/`Weak` by every
/// [`TaskRef`], eliminating one `Weak` field and one extra atomic upgrade per
/// wake.
pub(super) struct ExecutorShared {
    /// Also accessible when the last external waker cancels a pending task.
    pub(super) stats: AsyncExecutorStats,
    /// Platform-specific I/O reactor.
    pub(super) reactor: IoReactor,
    /// Run queue for ready tasks.
    pub(super) run_queue: moirai_utils::queue::LockFreeQueue<TaskRef>,
    /// True only while the executor thread is about to enter or inside a
    /// blocking `reactor.run_iteration(None)`. Paired with `enqueue` via a
    /// `SeqCst` Dekker handshake so wakes arriving while the executor is awake
    /// skip the `eventfd`/`kevent` syscall completely.
    pub(super) reactor_parked: CacheAligned<AtomicBool>,
}

// A root result may be published by another driver or closed by the last
// external waker, without enqueuing a task. Pair its release with the same
// park handshake used by the run queue. Reuse the executor allocation.
impl std::task::Wake for ExecutorShared {
    fn wake(self: Arc<Self>) {
        std::sync::atomic::fence(Ordering::SeqCst);
        self.wake_reactor_if_parked();
    }
}

impl ExecutorShared {
    /// Publish before checking the paired reactor park flag.
    pub(super) fn enqueue(&self, task: TaskRef) {
        self.run_queue.enqueue(task);
        std::sync::atomic::fence(Ordering::SeqCst);
        self.wake_reactor_if_parked();
    }

    /// Wake the reactor only if it is (or may be) parked in a blocking wait.
    #[inline]
    pub(super) fn wake_reactor_if_parked(&self) {
        if self.reactor_parked.load(Ordering::Acquire) {
            let _ = self.reactor.wake();
        }
    }
}

/// Native async executor with access to the PAL I/O reactor.
pub struct AsyncExecutor {
    /// Consolidated shared state (reactor + run queue + park flag).
    pub(super) shared: Arc<ExecutorShared>,
    /// Executor running state
    running: Arc<AtomicBool>,
    /// Monotonic task identifier source.
    next_task_id: AtomicU64,
}

impl AsyncExecutor {
    /// Create a new native async executor with a PAL I/O reactor handle.
    pub fn new() -> std::io::Result<Self> {
        let reactor = IoReactor::new()?;
        let shared = Arc::new(ExecutorShared {
            stats: AsyncExecutorStats::default(),
            reactor,
            run_queue: moirai_utils::queue::LockFreeQueue::new(),
            reactor_parked: CacheAligned::new(AtomicBool::new(false)),
        });

        Ok(Self {
            shared,
            running: Arc::new(AtomicBool::new(false)),
            next_task_id: AtomicU64::new(0),
        })
    }

    /// Spawn an async task with default priority.
    pub fn spawn<F, T>(&self, future: F) -> AsyncHandle<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        self.spawn_with_priority(future, Priority::Normal)
    }

    /// Spawn an async task with specified priority.
    pub fn spawn_with_priority<F, T>(&self, future: F, _priority: Priority) -> AsyncHandle<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let task_id = TaskId::new(self.next_task_id.fetch_add(1, Ordering::Relaxed));
        let (task, handle_task) = TaskRef::allocate(future, Arc::downgrade(&self.shared));
        // Account before publication, since a concurrent poll can finish immediately.
        self.shared
            .stats
            .tasks_spawned
            .fetch_add(1, Ordering::Relaxed);
        self.shared
            .stats
            .tasks_pending
            .fetch_add(1, Ordering::Relaxed);
        self.shared.enqueue(task);

        AsyncHandle {
            task_id,
            task: handle_task,
        }
    }

    /// Run the native async executor and poll the PAL reactor between task passes.
    pub fn run(&self) -> std::io::Result<()> {
        // Relaxed: publishes nothing. This store carries no data — the thread
        // that writes it is the same thread that then reads it in the loop
        // below, and a concurrent `stop()` racing it is lost under any
        // ordering (SeqCst included), because the race is on which store lands
        // last, not on visibility. Single-location writes are coherent at
        // Relaxed, so every other thread still converges on the final value.
        self.running.store(true, Ordering::Relaxed);

        self.shared.reactor.with_active(|| {
            // Acquire: pairs with the Release store in `stop()`. This is the
            // load that decides to exit, so it must also make everything the
            // stopping thread wrote before requesting shutdown visible to the
            // code that runs after this loop. On x86-64 an Acquire load is a
            // plain `mov` — the SeqCst it replaces cost a full barrier on
            // every iteration of a hot poll loop for an edge Acquire supplies.
            while self.running.load(Ordering::Acquire) {
                self.process_pending_tasks();

                let has_tasks = self.shared.stats.tasks_pending.load(Ordering::Acquire) > 0;

                if !has_tasks {
                    // Acquire: also an exit decision, so it needs the same
                    // edge as the loop condition — this `break` skips the
                    // Acquire at the top of the next iteration.
                    if !self.running.load(Ordering::Acquire) {
                        break;
                    }
                    self.park_reactor_until_wake(|| false)?;
                } else {
                    let run_queue_empty = self.shared.run_queue.is_empty();
                    if run_queue_empty {
                        self.park_reactor_until_wake(|| false)?;
                    } else {
                        self.shared
                            .reactor
                            .run_iteration(Some(std::time::Duration::from_millis(0)))?;
                    }
                }
            }
            Ok(())
        })
    }

    /// Publish the park flag and fence before rechecking every wake source.
    /// If a root result arrived before its waker saw the flag, this recheck
    /// observes it even when the run queue is empty.
    fn park_reactor_until_wake(&self, root_done: impl FnOnce() -> bool) -> std::io::Result<()> {
        self.shared.reactor_parked.store(true, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        let outcome = if root_done()
            || !self.shared.run_queue.is_empty()
            || !self.running.load(Ordering::Acquire)
        {
            Ok(())
        } else {
            self.shared.reactor.run_iteration(None)
        };
        self.shared.reactor_parked.store(false, Ordering::Release);
        outcome
    }

    /// Stop the async executor.
    pub fn stop(&self) -> std::io::Result<()> {
        // Release: the one edge in this flag's protocol. Everything this
        // thread wrote before deciding to shut down must be visible to the
        // executor thread once it observes `false` through the Acquire loads
        // in `run`. Release is exactly that and no more; SeqCst would
        // additionally place this store in a global total order with unrelated
        // atomics, which no reader of this flag consults.
        self.running.store(false, Ordering::SeqCst);
        self.shared.reactor.stop()
    }

    /// Process all pending tasks.
    pub(crate) fn process_pending_tasks(&self) {
        while let Some(task) = self.shared.run_queue.try_dequeue() {
            let header = task.header();

            // Atomically claim `STATE_RUNNING` and clear `STATE_QUEUED`.
            // If the task is already `COMPLETED` or another thread somehow
            // holds `RUNNING`, skip polling without touching the future.
            let mut state = header.state.load(Ordering::Acquire);
            let claimed = loop {
                if (state & (STATE_COMPLETED | STATE_RUNNING)) != 0 {
                    break false;
                }
                match header.state.compare_exchange_weak(
                    state,
                    (state & !STATE_QUEUED) | STATE_RUNNING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break true,
                    Err(actual) => state = actual,
                }
            };
            if !claimed {
                continue;
            }

            let task_start = Instant::now();
            let ready = {
                let waker = task.waker_ref();
                let mut context = Context::from_waker(&waker);

                let mut panic_guard = PollPanicGuard {
                    task: &task,
                    stats: &self.shared.stats,
                    disarmed: false,
                };

                // SAFETY: we exclusively transitioned `STATE_RUNNING` from 0 -> 1
                // while `STATE_COMPLETED == 0`, so no other thread can poll or
                // drop the inline future concurrently.
                let ready = unsafe { task.poll_inline(&mut context) };
                panic_guard.disarmed = true;
                ready
            };

            if ready {
                // `poll_task_storage` already published `STATE_COMPLETED` via
                // `AcqRel` swap before `result_slot.complete(output)`.
                debug_assert_ne!(
                    task.header().state.load(Ordering::Relaxed) & STATE_COMPLETED,
                    0
                );
                self.shared
                    .stats
                    .tasks_completed
                    .fetch_add(1, Ordering::Relaxed);
                self.shared
                    .stats
                    .tasks_pending
                    .fetch_sub(1, Ordering::Relaxed);
                self.shared
                    .stats
                    .total_execution_time
                    .fetch_add(task_start.elapsed(), Ordering::Relaxed);
                drop(task);
            } else {
                // Release `STATE_RUNNING`. If a wake arrived during the poll
                // (setting `STATE_QUEUED`), clear `STATE_RUNNING` while keeping
                // `STATE_QUEUED` and transfer this queue `TaskRef` directly
                // back into `run_queue` with zero extra refcount traffic.
                let mut post = task.header().state.load(Ordering::Acquire);
                loop {
                    if (post & STATE_QUEUED) != 0 {
                        match task.header().state.compare_exchange_weak(
                            post,
                            STATE_QUEUED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => {
                                self.shared.enqueue(task);
                                break;
                            }
                            Err(actual) => post = actual,
                        }
                    } else {
                        match task.header().state.compare_exchange_weak(
                            post,
                            0,
                            Ordering::Release,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => {
                                drop(task);
                                break;
                            }
                            Err(actual) => post = actual,
                        }
                    }
                }
            }
        }
    }

    /// Get current executor statistics.
    pub fn stats(&self) -> ExecutorStats {
        ExecutorStats {
            tasks_spawned: self.shared.stats.tasks_spawned.load(Ordering::Relaxed),
            tasks_completed: self.shared.stats.tasks_completed.load(Ordering::Relaxed),
            tasks_pending: self.shared.stats.tasks_pending.load(Ordering::Relaxed),
            total_execution_time: self
                .shared
                .stats
                .total_execution_time
                .load(Ordering::Relaxed),
            waker_notifications: self
                .shared
                .stats
                .waker_notifications
                .load(Ordering::Relaxed),
            io_operations: self.shared.stats.io_operations.load(Ordering::Relaxed),
        }
    }

    /// Block on a future, running the executor until it completes.
    pub fn block_on<F, T>(&self, future: F) -> T
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let handle = self.spawn(future);
        let wake = Waker::from(Arc::clone(&self.shared));
        let mut cx = Context::from_waker(&wake);
        let mut pin_handle = std::pin::pin!(handle);

        struct RunningGuard<'a>(&'a std::sync::atomic::AtomicBool);
        impl Drop for RunningGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Relaxed);
            }
        }

        // Relaxed on both stores: `block_on` drives the loop on this thread and
        // never reads the flag, so neither store carries a happens-before
        // obligation. The guard ensures `running` resets even if `poll` panics.
        self.running.store(true, Ordering::Relaxed);
        let _running_guard = RunningGuard(&self.running);

        self.shared.reactor.with_active(|| {
            loop {
                self.process_pending_tasks();

                match pin_handle.as_mut().poll(&mut cx) {
                    Poll::Ready(result) => return result,
                    Poll::Pending => {}
                }

                let timeout = if self.shared.run_queue.is_empty() {
                    None
                } else {
                    Some(std::time::Duration::from_millis(0))
                };
                let result = if timeout.is_none() {
                    self.park_reactor_until_wake(|| pin_handle.task.result_slot().is_completed())
                } else {
                    self.shared.reactor.run_iteration(timeout)
                };
                if let Err(error) = result {
                    match error.kind() {
                        std::io::ErrorKind::Interrupted | std::io::ErrorKind::WouldBlock => {
                            continue;
                        }
                        _ => panic!("async executor reactor failed during block_on: {error}"),
                    }
                }
            }
        })
    }

    /// Get access to the underlying I/O reactor for advanced operations.
    pub fn reactor(&self) -> &IoReactor {
        &self.shared.reactor
    }
}

impl Default for AsyncExecutor {
    fn default() -> Self {
        Self::new().expect("Failed to create default AsyncExecutor")
    }
}

#[cfg(test)]
mod tests;
