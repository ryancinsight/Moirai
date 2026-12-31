#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use moirai_core::{Priority, TaskId};
use moirai_pal::reactor::IoReactor;
use std::future::Future;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll, Waker};
use std::time::Instant;

use crate::executor::handle::AsyncHandle;
use crate::executor::result_slot::AsyncResultSlot;
use crate::executor::stats::{AsyncExecutorStats, ExecutorStats};
use crate::executor::task::{AsyncTask, ErasedTaskFuture};

/// Native async executor with access to the PAL I/O reactor.
pub struct AsyncExecutor {
    /// Platform-specific I/O reactor
    reactor: Arc<IoReactor>,
    /// Run queue for ready tasks
    run_queue: Arc<moirai_utils::queue::LockFreeQueue<Arc<AsyncTask>>>,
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
            run_queue: Arc::downgrade(&self.run_queue),
            reactor: Arc::downgrade(&self.reactor),
            is_queued: AtomicBool::new(true),
            completed: AtomicBool::new(false),
        });

        self.run_queue.enqueue(task);

        self.stats.tasks_spawned.fetch_add(1, Ordering::Relaxed);
        self.stats.tasks_pending.fetch_add(1, Ordering::Relaxed);

        let _ = self.reactor.wake();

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

        self.reactor.with_active(|| {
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
                    self.reactor.run_iteration(None)?;
                } else {
                    let run_queue_empty = self.run_queue.is_empty();
                    if run_queue_empty {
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
        // Release: the one edge in this flag's protocol. Everything this
        // thread wrote before deciding to shut down must be visible to the
        // executor thread once it observes `false` through the Acquire loads
        // in `run`. Release is exactly that and no more; SeqCst would
        // additionally place this store in a global total order with unrelated
        // atomics, which no reader of this flag consults.
        self.running.store(false, Ordering::Release);
        self.reactor.stop()
    }

    /// Process all pending tasks.
    pub(crate) fn process_pending_tasks(&self) {
        while let Some(task) = self.run_queue.try_dequeue() {
            // Release + SeqCst fence forms the consumer half of the Dekker
            // handshake with `AsyncTask::wake_by_ref`: this clear cannot sink
            // below the future's `ready.load(Acquire)` inside `poll`.
            task.is_queued.store(false, Ordering::Release);
            std::sync::atomic::fence(Ordering::SeqCst);

            let waker = Waker::from(Arc::clone(&task));
            let mut context = Context::from_waker(&waker);
            let task_start = Instant::now();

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

                    self.stats
                        .total_execution_time
                        .fetch_add(task_start.elapsed(), Ordering::Relaxed);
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

        self.reactor.with_active(|| {
            loop {
                self.process_pending_tasks();

                match pin_handle.as_mut().poll(&mut cx) {
                    Poll::Ready(result) => return result,
                    Poll::Pending => {}
                }

                let timeout = if self.run_queue.is_empty() {
                    None
                } else {
                    Some(std::time::Duration::from_millis(0))
                };
                if let Err(error) = self.reactor.run_iteration(timeout) {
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
