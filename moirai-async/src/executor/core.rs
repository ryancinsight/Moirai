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
use crate::executor::result_slot::AsyncResultSlot;
use crate::executor::stats::{AsyncExecutorStats, ExecutorStats};
use crate::executor::task::{AsyncTask, ErasedTaskFuture};

/// Shared executor state reached through a single `Arc`/`Weak` by every
/// [`AsyncTask`], eliminating one `Weak` field and one extra atomic upgrade per
/// wake.
pub(super) struct ExecutorShared {
    /// Platform-specific I/O reactor.
    pub(super) reactor: IoReactor,
    /// Run queue for ready tasks.
    pub(super) run_queue: moirai_utils::queue::LockFreeQueue<Arc<AsyncTask>>,
    /// True only while the executor thread is about to enter or inside a
    /// blocking `reactor.run_iteration(None)`. Paired with `enqueue` via a
    /// `SeqCst` Dekker handshake so wakes arriving while the executor is awake
    /// skip the `eventfd`/`kevent` syscall completely.
    pub(super) reactor_parked: CacheAligned<AtomicBool>,
}

impl ExecutorShared {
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
        let reactor = IoReactor::new()?;
        let shared = Arc::new(ExecutorShared {
            reactor,
            run_queue: moirai_utils::queue::LockFreeQueue::new(),
            reactor_parked: CacheAligned::new(AtomicBool::new(false)),
        });

        Ok(Self {
            shared,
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
    pub fn spawn_with_priority<F, T>(&self, future: F, _priority: Priority) -> AsyncHandle<T>
    where
        F: Future<Output = T> + Send + 'static,
        T: Send + 'static,
    {
        let task_id = TaskId::new(self.next_task_id.fetch_add(1, Ordering::Relaxed));
        let result_slot = Arc::new(AsyncResultSlot::new());
        let completion_slot = Arc::clone(&result_slot);

        let wrapped_future = async move {
            let result = future.await;
            completion_slot.complete(result);
        };

        let task = Arc::new(AsyncTask {
            future: std::cell::UnsafeCell::new(ErasedTaskFuture::new(wrapped_future)),
            future_lock: std::sync::Mutex::new(()),
            shared: Arc::downgrade(&self.shared),
            is_queued: AtomicBool::new(true),
            completed: AtomicBool::new(false),
        });

        self.shared.run_queue.enqueue(task);

        self.stats.tasks_spawned.fetch_add(1, Ordering::Relaxed);
        self.stats.tasks_pending.fetch_add(1, Ordering::Relaxed);

        std::sync::atomic::fence(Ordering::SeqCst);
        self.shared.wake_reactor_if_parked();

        AsyncHandle {
            task_id,
            result_slot,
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

                let has_tasks = self.stats.tasks_pending.load(Ordering::Acquire) > 0;

                if !has_tasks {
                    // Acquire: also an exit decision, so it needs the same
                    // edge as the loop condition — this `break` skips the
                    // Acquire at the top of the next iteration.
                    if !self.running.load(Ordering::Acquire) {
                        break;
                    }
                    self.park_reactor_until_wake()?;
                } else {
                    let run_queue_empty = self.shared.run_queue.is_empty();
                    if run_queue_empty {
                        self.park_reactor_until_wake()?;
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

    /// Dekker-guarded blocking reactor wait: publishes `reactor_parked = true`
    /// with `SeqCst`, re-checks `run_queue` and `running`, and clears the flag
    /// unconditionally before returning.
    fn park_reactor_until_wake(&self) -> std::io::Result<()> {
        self.shared.reactor_parked.store(true, Ordering::Release);
        std::sync::atomic::fence(Ordering::SeqCst);
        let outcome = if !self.shared.run_queue.is_empty() || !self.running.load(Ordering::Acquire)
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
            // Release + SeqCst fence forms the consumer half of the Dekker
            // handshake with `AsyncTask::wake_by_ref`: this clear cannot sink
            // below the future's `ready.load(Acquire)` inside `poll`.
            task.is_queued.store(false, Ordering::Release);
            std::sync::atomic::fence(Ordering::SeqCst);

            // Borrowed waker avoids an `Arc::clone` + `Arc::drop` atomic pair
            // on every poll; cloning it inside a future mints a standard owning
            // `Waker` backed by `Arc<AsyncTask>`.
            let waker = crate::executor::waker::borrowed_waker(&task);
            let mut context = Context::from_waker(&waker);
            let track_time = self.stats.tasks_pending.load(Ordering::Relaxed) > 0;
            let task_start = if track_time {
                Some(Instant::now())
            } else {
                None
            };

            // A wake can race a completion (the waker passed its `completed`
            // check just before the task finished on another path), so this is
            // the authoritative guard: never poll a future that already
            // returned `Ready` — doing so panics with "resumed after
            // completion".
            //
            // The check must happen *under* `future_lock`, together with the
            // poll it guards. `is_queued` is cleared above so a self-wake during
            // this poll can re-enqueue, which means a second polling thread can
            // dequeue the same task while this one still holds the lock; if that
            // thread tested `completed` before the lock, it would block, observe
            // the completion only after acquiring the lock, and then poll the
            // finished future anyway. Testing inside the critical section makes
            // the guard and the poll atomic with respect to the completing
            // writer below.
            let Ok(_lock) = task.future_lock.lock() else {
                // A prior poll panicked while holding `future_lock`; mark the task
                // completed once and never re-poll the panicked future.
                if !task.completed.swap(true, Ordering::AcqRel) {
                    self.stats.tasks_pending.fetch_sub(1, Ordering::Relaxed);
                }
                continue;
            };

            if task.completed.load(Ordering::Acquire) {
                continue;
            }

            // SAFETY: `_lock` (`task.future_lock`) grants exclusive access to
            // `task.future` for the duration of this poll, and the `completed`
            // check under the same guard ensures a finished or panicked future
            // is never polled again.
            let future_mut = unsafe { &mut *task.future.get() };
            match future_mut.poll(&mut context) {
                std::task::Poll::Ready(()) => {
                    task.completed.store(true, Ordering::Release);
                    self.stats.tasks_completed.fetch_add(1, Ordering::Relaxed);
                    self.stats.tasks_pending.fetch_sub(1, Ordering::Relaxed);

                    if let Some(start) = task_start {
                        self.stats
                            .total_execution_time
                            .fetch_add(start.elapsed(), Ordering::Relaxed);
                    }
                }
                std::task::Poll::Pending => {}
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
        let handle = self.spawn(future);
        let mut cx = Context::from_waker(Waker::noop());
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
                    self.park_reactor_until_wake()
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
