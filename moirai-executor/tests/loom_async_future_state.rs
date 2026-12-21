//! Exhaustive Loom model of `AsyncFutureState`'s phase machine and cells.
//!
//! Mirrors `moirai-executor/src/hybrid/async_state/{phase,future_state,
//! admission,polling,completion}.rs`: exact phase constants, `Acquire`/
//! `Release`/`AcqRel` orderings on `state` (except `swap` for `store` at
//! `ASYNC_COMPLETED` per `tokio-rs/loom#389`), `ASYNC_INLINE_REPOLL_LIMIT = 1`,
//! and loom-tracked `UnsafeCell`s for `lifecycle`, `future_polls`,
//! `future_present`, and `result_sender`. Any unsynchronized cell access fails
//! the Loom run. A published cancel flag models the cancelling wake that the
//! executor's retention cell (`registry/retained.rs`) can deliver before first
//! admission.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-executor --test loom_async_future_state --release`

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use loom::thread;

const ASYNC_IDLE: u8 = 0;
const ASYNC_QUEUED: u8 = 1;
const ASYNC_POLLING: u8 = 2;
const ASYNC_NOTIFIED: u8 = 3;
const ASYNC_COMPLETED: u8 = 4;
const ASYNC_INLINE_REPOLL_LIMIT: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lifecycle {
    Registered,
    Running,
    Completed,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TaskResult {
    Ready(usize),
    ResourceExhausted,
    Cancelled,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Enqueue {
    Admitted,
    ResourceExhausted,
    ShuttingDown,
}

struct ModelState {
    lifecycle: UnsafeCell<Lifecycle>,
    future_polls: UnsafeCell<usize>,
    future_present: UnsafeCell<bool>,
    result_sender: UnsafeCell<Option<TaskResult>>,
    state: AtomicU8,
    drop_count: AtomicUsize,
    // The registry cancel flag, published before a cancelling wake.
    cancel_requested: AtomicBool,
}

impl ModelState {
    fn new(initial: u8) -> Self {
        Self {
            lifecycle: UnsafeCell::new(Lifecycle::Registered),
            future_polls: UnsafeCell::new(0),
            future_present: UnsafeCell::new(true),
            result_sender: UnsafeCell::new(None),
            state: AtomicU8::new(initial),
            drop_count: AtomicUsize::new(0),
            cancel_requested: AtomicBool::new(false),
        }
    }

    fn cas(&self, from: u8, to: u8) -> Result<u8, u8> {
        self.state
            .compare_exchange(from, to, Ordering::AcqRel, Ordering::Acquire)
    }

    fn claim_enqueue(&self) -> bool {
        loop {
            match self.state.load(Ordering::Acquire) {
                ASYNC_IDLE if self.cas(ASYNC_IDLE, ASYNC_QUEUED).is_ok() => return true,
                ASYNC_IDLE => {}
                ASYNC_POLLING if self.cas(ASYNC_POLLING, ASYNC_NOTIFIED).is_ok() => return false,
                ASYNC_POLLING => {}
                _ => return false,
            }
        }
    }

    fn complete(&self, result: TaskResult, cancelled: bool) {
        let dropped = self.future_present.with_mut(|present| {
            // SAFETY: `state` grants exclusive poll or rejected-queue access.
            unsafe {
                let was = *present;
                *present = false;
                was
            }
        });
        if dropped {
            self.drop_count.fetch_add(1, Ordering::Relaxed);
        }
        // Production (`completion.rs:81`) uses `store(ASYNC_COMPLETED, Release)`
        // and `ASYNC_COMPLETED` is strictly absorbing. Under write-write
        // coherence (`W_poll <mo W_comp`), C++20 `[atomics.order]/10` (`W_notif`
        // reads `W_poll`, forcing `W_poll <mo W_notif <mo W_comp`), and write-read
        // coherence, a post-join load cannot observe `NOTIFIED`. Loom 0.7.2
        // misses that `mo` edge on `State::store` (`tokio-rs/loom#389`).
        // `swap` forces the edge; note RMW `swap(Release)` extends an earlier
        // release sequence unlike `store`, which is vacuous here because
        // wakers write no cells and `assert_terminal` runs post-join.
        let prev = self.state.swap(ASYNC_COMPLETED, Ordering::Release);
        assert!(
            matches!(prev, ASYNC_QUEUED | ASYNC_POLLING | ASYNC_NOTIFIED),
            "completed from unexpected state {prev}"
        );
        let lc = if cancelled {
            Lifecycle::Cancelled
        } else {
            Lifecycle::Completed
        };
        // SAFETY: exclusive poll/rejected-queue owner; no concurrent observer
        // reads `lifecycle` or `result_sender` upon seeing `ASYNC_COMPLETED`.
        self.lifecycle.with_mut(|p| unsafe { *p = lc });
        self.result_sender.with_mut(|slot| {
            // SAFETY: same negative invariant as `lifecycle` above.
            unsafe {
                assert!((*slot).is_none(), "result published more than once");
                *slot = Some(result);
            }
        });
    }

    fn complete_exhausted(&self) {
        assert_eq!(self.state.load(Ordering::Acquire), ASYNC_QUEUED);
        self.complete(TaskResult::ResourceExhausted, false);
    }

    fn reject_queued(&self, enqueue: Enqueue) {
        match enqueue {
            Enqueue::ResourceExhausted => self.complete_exhausted(),
            Enqueue::ShuttingDown => self.complete(TaskResult::Cancelled, true),
            Enqueue::Admitted => {}
        }
    }

    /// Drives the future; returns `true` when `reschedule_notified` admitted a
    /// successor poll job that the caller models.
    fn poll(
        this: &Arc<Self>,
        step: &impl Fn(&Arc<Self>, usize) -> Option<usize>,
        enqueue: Enqueue,
    ) -> bool {
        if this.cas(ASYNC_QUEUED, ASYNC_POLLING).is_err() {
            return false;
        }
        // Production `poll` honors a published cancel before the first poll.
        if this.cancel_requested.load(Ordering::Acquire) {
            this.complete(TaskResult::Cancelled, true);
            return false;
        }
        this.lifecycle.with_mut(|lc| {
            // SAFETY: exclusive poll owner selected by `QUEUED -> POLLING`.
            unsafe {
                if *lc == Lifecycle::Registered {
                    *lc = Lifecycle::Running;
                }
            }
        });

        let mut inline_repolls = 0usize;
        loop {
            let poll_idx = this.future_polls.with_mut(|p| {
                // SAFETY: exclusive poll owner; `future` is initialized.
                unsafe {
                    *p += 1;
                    *p
                }
            });
            if let Some(value) = step(this, poll_idx) {
                this.complete(TaskResult::Ready(value), false);
                return false;
            }
            match this.cas(ASYNC_POLLING, ASYNC_IDLE) {
                Ok(_) => return false,
                Err(ASYNC_NOTIFIED) if inline_repolls < ASYNC_INLINE_REPOLL_LIMIT => {
                    if this.cas(ASYNC_NOTIFIED, ASYNC_POLLING).is_ok() {
                        inline_repolls += 1;
                        continue;
                    }
                    return false;
                }
                Err(ASYNC_NOTIFIED) => {
                    if this.cas(ASYNC_NOTIFIED, ASYNC_QUEUED).is_err() {
                        return false;
                    }
                    this.reject_queued(enqueue);
                    return matches!(enqueue, Enqueue::Admitted);
                }
                Err(_) => return false,
            }
        }
    }

    fn schedule_wake(
        this: &Arc<Self>,
        enqueue: Enqueue,
        depth_available: bool,
        step: &impl Fn(&Arc<Self>, usize) -> Option<usize>,
    ) -> bool {
        if !this.claim_enqueue() {
            return false;
        }
        match enqueue {
            Enqueue::Admitted => true,
            Enqueue::ResourceExhausted if depth_available => Self::poll(this, step, enqueue),
            _ => {
                this.reject_queued(enqueue);
                false
            }
        }
    }

    fn assert_terminal(&self, result: TaskResult, lifecycle: Lifecycle, polls: usize) {
        assert_eq!(self.state.load(Ordering::Acquire), ASYNC_COMPLETED);
        assert_eq!(self.drop_count.load(Ordering::Relaxed), 1);
        self.future_present
            // SAFETY: terminal check runs after all worker threads join.
            .with(|p| assert!(!unsafe { *p }, "future remained present"));
        self.lifecycle
            // SAFETY: terminal check runs after all worker threads join.
            .with(|lc| assert_eq!(unsafe { *lc }, lifecycle));
        self.result_sender
            // SAFETY: terminal check runs after all worker threads join.
            .with(|slot| assert_eq!(unsafe { *slot }, Some(result)));
        self.future_polls
            // SAFETY: terminal check runs after all worker threads join.
            .with(|p| assert_eq!(unsafe { *p }, polls));
    }
}

fn spawn_waker(state: &Arc<ModelState>, target: usize, value: usize) -> thread::JoinHandle<()> {
    let w = Arc::clone(state);
    let step = move |_: &Arc<ModelState>, n: usize| (n >= target).then_some(value);
    thread::spawn(move || {
        if ModelState::schedule_wake(&w, Enqueue::Admitted, true, &step) {
            assert!(!ModelState::poll(&w, &step, Enqueue::Admitted));
        }
    })
}

#[test]
fn wake_races_pending_poll_exclusive_cells_and_no_lost_wakeup() {
    loom::model(|| {
        let s = Arc::new(ModelState::new(ASYNC_QUEUED));
        let waker = std::cell::Cell::new(None);
        let step = |st: &Arc<ModelState>, n: usize| {
            if n == 1 {
                waker.set(Some(spawn_waker(st, 2, 42))); // Wakers mint inside `poll`.
            }
            (n >= 2).then_some(42)
        };
        assert!(!ModelState::poll(&s, &step, Enqueue::Admitted));
        assert!(waker.take().is_some_and(|h| h.join().is_ok()));
        s.assert_terminal(TaskResult::Ready(42), Lifecycle::Completed, 2);
    });
}

#[test]
fn inline_repoll_limit_transfers_notified_to_reschedule() {
    loom::model(|| {
        let s = Arc::new(ModelState::new(ASYNC_QUEUED));
        let waker = std::cell::Cell::new(None);
        let step = |st: &Arc<ModelState>, n: usize| {
            if n == 1 {
                assert!(!st.claim_enqueue()); // Consumes ASYNC_INLINE_REPOLL_LIMIT (1).
            } else if n == 2 {
                waker.set(Some(spawn_waker(st, 3, 7)));
            }
            (n >= 3).then_some(7)
        };
        let next = ModelState::poll(&s, &step, Enqueue::Admitted).then(|| {
            let s3 = Arc::clone(&s);
            let step3 = |_: &Arc<ModelState>, n: usize| (n >= 3).then_some(7);
            thread::spawn(move || assert!(!ModelState::poll(&s3, &step3, Enqueue::Admitted)))
        });
        assert!(waker.take().is_some_and(|h| h.join().is_ok()));
        if let Some(h) = next {
            assert!(h.join().is_ok());
        }
        s.assert_terminal(TaskResult::Ready(7), Lifecycle::Completed, 3);
    });
}

fn check_rejected_wake(enqueue: Enqueue, depth_ok: bool, res: TaskResult, lc: Lifecycle, n: usize) {
    loom::model(move || {
        let s = Arc::new(ModelState::new(ASYNC_IDLE));
        let s2 = Arc::clone(&s);
        let step = |_: &Arc<ModelState>, _: usize| Some(9);
        let t = thread::spawn(move || {
            assert!(!ModelState::schedule_wake(&s2, enqueue, depth_ok, &step));
        });
        assert!(!ModelState::schedule_wake(&s, enqueue, depth_ok, &step));
        assert!(t.join().is_ok());
        s.assert_terminal(res, lc, n);
    });
}

#[test]
fn rejected_wake_admission_polls_inline_with_depth_budget() {
    check_rejected_wake(
        Enqueue::ResourceExhausted,
        true,
        TaskResult::Ready(9),
        Lifecycle::Completed,
        1,
    );
}

#[test]
fn rejected_wake_admission_exhausts_without_depth_budget() {
    check_rejected_wake(
        Enqueue::ResourceExhausted,
        false,
        TaskResult::ResourceExhausted,
        Lifecycle::Completed,
        0,
    );
}

#[test]
fn rejected_wake_admission_shutdown_cancels_cleanly() {
    check_rejected_wake(
        Enqueue::ShuttingDown,
        true,
        TaskResult::Cancelled,
        Lifecycle::Cancelled,
        0,
    );
}

/// The executor's live task table exposes a waker before the spawner's first
/// admission. A shutdown publishes cancellation and wakes through it while the
/// spawner claims `IDLE -> QUEUED`, has that admission refused, and reverts to
/// `IDLE`. Whoever wins, the future is never polled, cell access stays
/// exclusive, and the task either settles cancelled once or stays idle for its
/// final reference to drop.
fn check_refused_spawn_races_cancelling_wake(wake: Enqueue) {
    loom::model(move || {
        let s = Arc::new(ModelState::new(ASYNC_IDLE));
        let never_polled = |_: &Arc<ModelState>, _: usize| -> Option<usize> {
            panic!("a cancelled task must not be polled")
        };
        let shutdown = {
            let s = Arc::clone(&s);
            thread::spawn(move || {
                s.cancel_requested.store(true, Ordering::Release);
                if ModelState::schedule_wake(&s, wake, true, &never_polled) {
                    assert!(!ModelState::poll(&s, &never_polled, Enqueue::Admitted));
                }
            })
        };
        if s.claim_enqueue() {
            // `schedule` reverts a refused first admission; the spawner
            // touches no cell.
            s.state.store(ASYNC_IDLE, Ordering::Release);
        }
        assert!(shutdown.join().is_ok());

        if s.state.load(Ordering::Acquire) == ASYNC_COMPLETED {
            s.assert_terminal(TaskResult::Cancelled, Lifecycle::Cancelled, 0);
        } else {
            assert_eq!(s.state.load(Ordering::Acquire), ASYNC_IDLE);
            assert_eq!(s.drop_count.load(Ordering::Relaxed), 0);
            s.future_polls
                // SAFETY: checked after every thread joined.
                .with(|p| assert_eq!(unsafe { *p }, 0));
        }
    });
}

#[test]
fn refused_spawn_races_admitted_cancelling_table_wake() {
    check_refused_spawn_races_cancelling_wake(Enqueue::Admitted);
}

#[test]
fn refused_spawn_races_shutdown_refused_table_wake() {
    check_refused_spawn_races_cancelling_wake(Enqueue::ShuttingDown);
}

#[test]
fn refused_spawn_races_saturated_cancelling_table_wake() {
    check_refused_spawn_races_cancelling_wake(Enqueue::ResourceExhausted);
}
