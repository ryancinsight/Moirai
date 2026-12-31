#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use moirai_core::{Priority, TaskId};
use moirai_pal::reactor::IoReactor;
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

/// Native async executor with access to the PAL I/O reactor.
pub struct AsyncExecutor {
    /// Platform-specific I/O reactor
    reactor: Arc<IoReactor>,
    /// Run queue for ready tasks
    run_queue: Arc<moirai_utils::queue::LockFreeQueue<TaskRef>>,
    /// Runtime statistics
    stats: AsyncExecutorStats,
    /// Executor running state
    running: Arc<AtomicBool>,
    /// Monotonic task identifier source.
    next_task_id: AtomicU64,
}

impl AsyncExecutor {
    /// Create a new native async executor with a PAL I/O reactor handle.
    pub fn new() -> std::io::Result<Self> {
        let reactor = Arc::new(IoReactor::new()?);

        Ok(Self {
            reactor,
            run_queue: Arc::new(moirai_utils::queue::LockFreeQueue::new()),
            stats: AsyncExecutorStats::default(),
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
    ///
    /// Allocates a single backing `TaskStorage<F, T>` holding the task header,
    /// inline `AsyncResultSlot<T>`, and inline future `F` with zero `Mutex`
    /// allocation and no wrapper future state machine.
    pub fn spawn_with_priority<F, T>(&self, future: F, _priority: Priority) -> AsyncHandle<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let task_id = TaskId::new(self.next_task_id.fetch_add(1, Ordering::Relaxed));
        let (task, handle_task) = TaskRef::allocate(
            future,
            Arc::downgrade(&self.run_queue),
            Arc::downgrade(&self.reactor),
        );

        self.run_queue.enqueue(task);

        self.stats.tasks_spawned.fetch_add(1, Ordering::Relaxed);
        self.stats.tasks_pending.fetch_add(1, Ordering::Relaxed);

        let _ = self.reactor.wake();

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

        self.reactor.with_active(|| {
            // Acquire: pairs with the Release store in `stop()`. This is the
            // load that decides to exit, so it must also make everything the
            // stopping thread wrote before requesting shutdown visible to the
            // code that runs after this loop.
            while self.running.load(Ordering::Acquire) {
                self.process_pending_tasks();

                let has_tasks = self.stats.tasks_pending.load(Ordering::Acquire) > 0;

                if !has_tasks {
                    if !self.running.load(Ordering::Acquire) {
                        break;
                    }
                    moirai_core::memory::quiescent_maintenance_throttled();
                    self.reactor.run_iteration(None)?;
                } else {
                    let run_queue_empty = self.run_queue.is_empty();
                    if run_queue_empty {
                        moirai_core::memory::quiescent_maintenance_throttled();
                        self.reactor.run_iteration(None)?;
                    } else {
                        self.reactor
                            .run_iteration(Some(std::time::Duration::from_millis(0)))?;
                    }
                }
            }
            Ok(())
        })
    }

    /// Stop the async executor.
    pub fn stop(&self) -> std::io::Result<()> {
        // Release: pairs with Acquire loads in `run`.
        self.running.store(false, Ordering::Release);
        self.reactor.stop()
    }

    /// Process all pending tasks.
    pub(crate) fn process_pending_tasks(&self) {
        while let Some(task) = self.run_queue.try_dequeue() {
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
                    stats: &self.stats,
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
                self.stats.tasks_completed.fetch_add(1, Ordering::Relaxed);
                self.stats.tasks_pending.fetch_sub(1, Ordering::Relaxed);
                self.stats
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
                                self.run_queue.enqueue(task);
                                let _ = self.reactor.wake();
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
            tasks_spawned: self.stats.tasks_spawned.load(Ordering::Relaxed),
            tasks_completed: self.stats.tasks_completed.load(Ordering::Relaxed),
            tasks_pending: self.stats.tasks_pending.load(Ordering::Relaxed),
            total_execution_time: self.stats.total_execution_time.load(Ordering::Relaxed),
            waker_notifications: self.stats.waker_notifications.load(Ordering::Relaxed),
            io_operations: self.stats.io_operations.load(Ordering::Relaxed),
        }
    }

    /// Block on a future, running the executor until it completes.
    pub fn block_on<F, T>(&self, future: F) -> T
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        struct RunningGuard<'a>(&'a AtomicBool);
        impl Drop for RunningGuard<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Relaxed);
            }
        }

        let handle = self.spawn(future);
        let mut cx = Context::from_waker(Waker::noop());
        let mut pin_handle = std::pin::pin!(handle);

        self.running.store(true, Ordering::Relaxed);
        let _running_guard = RunningGuard(&self.running);

        self.reactor.with_active(|| {
            loop {
                self.process_pending_tasks();

                match pin_handle.as_mut().poll(&mut cx) {
                    Poll::Ready(result) => return result,
                    Poll::Pending => {}
                }

                if self.run_queue.is_empty() {
                    moirai_core::memory::quiescent_maintenance_throttled();
                    self.reactor.run_iteration(None).ok();
                } else {
                    self.reactor
                        .run_iteration(Some(std::time::Duration::from_millis(0)))
                        .ok();
                }
            }
        })
    }

    /// Get access to the underlying I/O reactor for advanced operations.
    pub fn reactor(&self) -> &IoReactor {
        &self.reactor
    }
}

impl Default for AsyncExecutor {
    fn default() -> Self {
        Self::new().expect("Failed to create default AsyncExecutor")
    }
}

#[cfg(test)]
mod tests;
