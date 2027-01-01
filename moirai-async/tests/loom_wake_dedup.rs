//! Loom model of the async executor's 3-bit lock-free task state machine
//! (`STATE_QUEUED | STATE_RUNNING | STATE_COMPLETED`).
//!
//! Verifies under all thread interleavings that:
//! 1. Concurrent wake + poll (`Pending` -> idle or re-enqueue) never loses a
//!    wake, never double-enqueues, and never allows two workers to poll the
//!    inline future simultaneously (`UnsafeCell` race check).
//! 2. Concurrent wake + completion (`Ready` -> `COMPLETED`) never re-enqueues
//!    or polls a completed task.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-async --test loom_wake_dedup --release`
//!
//! Under a normal build the `#![cfg(loom)]` gate makes this file empty.

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicUsize, Ordering, fence};
use loom::thread;

const STATE_QUEUED: u8 = 1 << 0;
const STATE_RUNNING: u8 = 1 << 1;
const STATE_COMPLETED: u8 = 1 << 2;

struct TaskStateModel {
    state: AtomicU8,
    queue_entries: AtomicUsize,
    ready_flag: AtomicBool,
    /// Models exclusive mutable access to the inline future during poll.
    future_state: UnsafeCell<usize>,
    completed_polls: AtomicUsize,
}

impl TaskStateModel {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(STATE_QUEUED),
            queue_entries: AtomicUsize::new(1),
            ready_flag: AtomicBool::new(false),
            future_state: UnsafeCell::new(0),
            completed_polls: AtomicUsize::new(0),
        }
    }

    fn wake(&self) {
        // Unconditional `AcqRel` `fetch_or(STATE_QUEUED)` puts every wake into
        // `state`'s atomic modification order, eliminating the store-buffer
        // lost-wakeup race between writing external readiness (`Release`) and
        // observing `STATE_QUEUED` with a plain `Acquire` load.
        let prev = self.state.fetch_or(STATE_QUEUED, Ordering::AcqRel);
        if (prev & (STATE_COMPLETED | STATE_QUEUED | STATE_RUNNING)) == 0 {
            let prev_q = self.queue_entries.fetch_add(1, Ordering::AcqRel);
            assert_eq!(prev_q, 0, "wake must never duplicate a live queue entry");
        }
    }

    fn poll_once(&self) -> bool {
        if self
            .queue_entries
            .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return false;
        }

        let mut state = self.state.load(Ordering::Acquire);
        let claimed = loop {
            if (state & (STATE_COMPLETED | STATE_RUNNING)) != 0 {
                break false;
            }
            match self.state.compare_exchange_weak(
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
            return false;
        }

        // Exclusive mutable access to the modeled inline future: Loom's
        // UnsafeCell panics immediately on any concurrent access / data race.
        let ready = self.future_state.with_mut(|ptr| {
            // SAFETY: exclusive ownership under `STATE_RUNNING`.
            unsafe { *ptr += 1 };
            self.ready_flag.load(Ordering::Acquire)
        });

        if ready {
            self.state.swap(STATE_COMPLETED, Ordering::AcqRel);
            let prev = self.completed_polls.fetch_add(1, Ordering::AcqRel);
            assert_eq!(prev, 0, "task must never complete more than once");
            true
        } else {
            let mut post = self.state.load(Ordering::Acquire);
            loop {
                if (post & STATE_QUEUED) != 0 {
                    match self.state.compare_exchange_weak(
                        post,
                        STATE_QUEUED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            let prev = self.queue_entries.fetch_add(1, Ordering::AcqRel);
                            assert_eq!(prev, 0, "self re-enqueue must not duplicate queue entry");
                            break;
                        }
                        Err(actual) => post = actual,
                    }
                } else {
                    match self.state.compare_exchange_weak(
                        post,
                        0,
                        Ordering::Release,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break,
                        Err(actual) => post = actual,
                    }
                }
            }
            false
        }
    }
}

#[test]
fn concurrent_poll_and_wake_never_lose_wake_or_double_poll() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let model = Arc::new(TaskStateModel::new());

        let m_waker = Arc::clone(&model);
        let waker = thread::spawn(move || {
            m_waker.ready_flag.store(true, Ordering::Release);
            m_waker.wake();
        });

        let m_poller = Arc::clone(&model);
        let poller = thread::spawn(move || {
            while m_poller.poll_once() || m_poller.queue_entries.load(Ordering::Acquire) > 0 {
                if m_poller.completed_polls.load(Ordering::Acquire) > 0 {
                    break;
                }
            }
        });

        waker.join().expect("waker returned");
        poller.join().expect("model thread returned");

        // Drain any remaining queued entry after both threads join.
        while model.queue_entries.load(Ordering::Acquire) > 0 {
            model.poll_once();
        }

        assert_eq!(
            model.completed_polls.load(Ordering::Acquire),
            1,
            "wake + ready_flag must always drive the task to completion exactly once"
        );
        assert_eq!(model.queue_entries.load(Ordering::Acquire), 0);
        assert_ne!(
            model.state.load(Ordering::Acquire) & STATE_COMPLETED,
            0,
            "completed task must keep STATE_COMPLETED set"
        );
    });
}

#[test]
fn stale_wake_racing_completion_never_requeues_or_repolls() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        let model = Arc::new(TaskStateModel::new());
        model.ready_flag.store(true, Ordering::Release);

        let m_waker = Arc::clone(&model);
        let waker = thread::spawn(move || {
            m_waker.wake();
        });

        let m_poller = Arc::clone(&model);
        let poller = thread::spawn(move || {
            m_poller.poll_once();
        });

        waker.join().expect("waker returned");
        poller.join().expect("model thread returned");

        assert_eq!(model.completed_polls.load(Ordering::Acquire), 1);
        assert_eq!(model.queue_entries.load(Ordering::Acquire), 0);
        assert_ne!(
            model.state.load(Ordering::Acquire) & STATE_COMPLETED,
            0,
            "completed task must keep STATE_COMPLETED set"
        );
    });
}

/// Models the single-allocation `TaskStorage<F, T>` split-refcount teardown:
/// `task_refs` gates dropping the inline future (`UnsafeCell`), `total_refs`
/// gates freeing the whole storage (including inline `result_slot`), and owned
/// `wake()` transfers its `(task_refs, total_refs)` directly into the queue on
/// `0 -> STATE_QUEUED` without touching refcounts.
struct SplitRefStorageModel {
    task_refs: AtomicU32,
    total_refs: AtomicU32,
    state: AtomicU8,
    future_live: AtomicBool,
    result_ready: AtomicBool,
    queue_entries: AtomicUsize,
    future: UnsafeCell<usize>,
    result_slot: UnsafeCell<Option<usize>>,
    future_drops: AtomicUsize,
    deallocs: AtomicUsize,
}

impl SplitRefStorageModel {
    fn new() -> Self {
        // Initial: 1 queue TaskRef (task_refs=1, total_refs=1) + 1 AsyncHandle (total_refs=1)
        // + 1 stashed Waker (task_refs=1, total_refs=1) => task_refs=2, total_refs=3.
        Self {
            task_refs: AtomicU32::new(2),
            total_refs: AtomicU32::new(3),
            state: AtomicU8::new(STATE_QUEUED),
            future_live: AtomicBool::new(true),
            result_ready: AtomicBool::new(false),
            queue_entries: AtomicUsize::new(1),
            future: UnsafeCell::new(0),
            result_slot: UnsafeCell::new(None),
            future_drops: AtomicUsize::new(0),
            deallocs: AtomicUsize::new(0),
        }
    }

    fn decrement_total_ref(&self) {
        let prev = self.total_refs.fetch_sub(1, Ordering::Release);
        assert!(prev >= 1, "total_refs underflow");
        if prev == 1 {
            fence(Ordering::Acquire);
            if self.future_live.swap(false, Ordering::Relaxed) {
                self.future.with_mut(|ptr| unsafe { *ptr = usize::MAX });
                self.future_drops.fetch_add(1, Ordering::Relaxed);
            }
            // Exclusive access to `result_slot` on final deallocation.
            self.result_slot.with_mut(|ptr| unsafe { *ptr = None });
            let prev_dealloc = self.deallocs.fetch_add(1, Ordering::Relaxed);
            assert_eq!(prev_dealloc, 0, "TaskStorage must deallocate exactly once");
        }
    }

    fn decrement_task_ref(&self) {
        let prev_task = self.task_refs.fetch_sub(1, Ordering::Release);
        assert!(prev_task >= 1, "task_refs underflow");
        if prev_task == 1 {
            fence(Ordering::Acquire);
            if self.future_live.swap(false, Ordering::Relaxed) {
                // Exclusive access to `future` when last task/waker ref drops.
                self.future.with_mut(|ptr| unsafe { *ptr = usize::MAX });
                self.future_drops.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.decrement_total_ref();
    }

    /// Models `wake_owned_raw`: consumes one `(task_refs, total_refs)` pair,
    /// either transferring it directly to `run_queue` or releasing it.
    fn wake_owned(&self) {
        let prev = self.state.fetch_or(STATE_QUEUED, Ordering::AcqRel);
        if (prev & (STATE_COMPLETED | STATE_QUEUED | STATE_RUNNING)) == 0 {
            let prev_q = self.queue_entries.fetch_add(1, Ordering::AcqRel);
            assert_eq!(prev_q, 0, "owned wake must not duplicate queue entry");
        } else {
            self.decrement_task_ref();
        }
    }

    fn poll_and_release_if_queued(&self, complete_now: bool) {
        if self
            .queue_entries
            .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return;
        }

        let mut state = self.state.load(Ordering::Acquire);
        let claimed = loop {
            if (state & (STATE_COMPLETED | STATE_RUNNING)) != 0 {
                break false;
            }
            match self.state.compare_exchange_weak(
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
            self.decrement_task_ref();
            return;
        }

        if complete_now {
            self.future.with_mut(|ptr| unsafe { *ptr += 1 });
            self.future_live.store(false, Ordering::Relaxed);
            self.future.with_mut(|ptr| unsafe { *ptr = usize::MAX });
            self.future_drops.fetch_add(1, Ordering::Relaxed);
            self.state.swap(STATE_COMPLETED, Ordering::AcqRel);
            self.result_slot.with_mut(|ptr| unsafe { *ptr = Some(42) });
            self.result_ready.store(true, Ordering::Release);
            self.decrement_task_ref();
        } else {
            self.future.with_mut(|ptr| unsafe { *ptr += 1 });
            let mut post = self.state.load(Ordering::Acquire);
            loop {
                if (post & STATE_QUEUED) != 0 {
                    match self.state.compare_exchange_weak(
                        post,
                        STATE_QUEUED,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            let prev_q = self.queue_entries.fetch_add(1, Ordering::AcqRel);
                            assert_eq!(prev_q, 0);
                            break;
                        }
                        Err(actual) => post = actual,
                    }
                } else {
                    match self.state.compare_exchange_weak(
                        post,
                        0,
                        Ordering::Release,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => {
                            self.decrement_task_ref();
                            break;
                        }
                        Err(actual) => post = actual,
                    }
                }
            }
        }
    }

    fn handle_poll_and_drop(&self) -> Option<usize> {
        let taken = if self.result_ready.load(Ordering::Acquire) {
            self.result_slot.with(|ptr| unsafe { *ptr })
        } else {
            None
        };
        self.decrement_total_ref();
        taken
    }
}

#[test]
fn split_refcount_concurrent_wake_poll_and_handle_teardown_are_race_free() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let storage = Arc::new(SplitRefStorageModel::new());

        let s_waker = Arc::clone(&storage);
        let t_waker = thread::spawn(move || {
            s_waker.wake_owned();
        });

        let s_poller = Arc::clone(&storage);
        let t_poller = thread::spawn(move || {
            // Poll once returning Pending (releases or self-requeues), then
            // complete on any subsequent queued entry.
            s_poller.poll_and_release_if_queued(false);
            s_poller.poll_and_release_if_queued(true);
        });

        let s_handle = Arc::clone(&storage);
        let t_handle = thread::spawn(move || s_handle.handle_poll_and_drop());

        t_waker.join().expect("waker returned");
        t_poller.join().expect("model thread returned");
        let observed = t_handle.join().expect("model thread returned");
        if let Some(val) = observed {
            assert_eq!(val, 42);
        }

        // Drain any remaining queued TaskRef left in the run queue on executor drop.
        if storage
            .queue_entries
            .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            storage.decrement_task_ref();
        }

        assert_eq!(storage.task_refs.load(Ordering::Acquire), 0);
        assert_eq!(storage.total_refs.load(Ordering::Acquire), 0);
        assert_eq!(
            storage.future_drops.load(Ordering::Acquire),
            1,
            "inline future must drop exactly once"
        );
        assert_eq!(
            storage.deallocs.load(Ordering::Acquire),
            1,
            "single TaskStorage allocation must free exactly once"
        );
    });
}

#[test]
fn reactor_parked_dekker_handshake_never_loses_wakeup() {
    loom::model(|| {
        let queue_non_empty = Arc::new(AtomicBool::new(false));
        let reactor_parked = Arc::new(AtomicBool::new(false));
        let woke_reactor = Arc::new(AtomicBool::new(false));

        let e_queue = Arc::clone(&queue_non_empty);
        let e_parked = Arc::clone(&reactor_parked);
        let executor = thread::spawn(move || {
            e_parked.store(true, Ordering::Release);
            loom::sync::atomic::fence(Ordering::SeqCst);
            let saw_work = e_queue.load(Ordering::Acquire);
            // Only clear `reactor_parked` here if we did NOT enter the blocking
            // wait. In production, when `saw_work` is false the executor stays
            // inside `reactor.run_iteration(None)` with `reactor_parked == true`
            // until woken, and only clears it after returning (where it
            // re-drains `run_queue`).
            if saw_work {
                e_parked.store(false, Ordering::Release);
            }
            saw_work
        });

        let w_queue = Arc::clone(&queue_non_empty);
        let w_parked = Arc::clone(&reactor_parked);
        let w_woke = Arc::clone(&woke_reactor);
        let waker = thread::spawn(move || {
            w_queue.store(true, Ordering::Release);
            loom::sync::atomic::fence(Ordering::SeqCst);
            if w_parked.load(Ordering::Acquire) {
                w_woke.store(true, Ordering::SeqCst);
            }
        });

        let saw_work = executor.join().expect("executor returned");
        waker.join().expect("waker returned");
        let did_wake = woke_reactor.load(Ordering::SeqCst);
        assert!(
            saw_work || did_wake,
            "lost wakeup: executor parked without seeing work and waker did not wake reactor"
        );
    });
}
