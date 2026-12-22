//! Test-only pool instrumentation. A gate holds workers inside a job, so a
//! test can pin every stage of a job's life. Counters record jobs run and
//! jobs disposed.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use super::BlockingPool;

/// Upper wait for a pool stage to be reached. Every job the tests gate
/// finishes in microseconds once released; the bound only catches a hang.
pub(crate) const STAGE_LIMIT: Duration = Duration::from_secs(10);

/// A snapshot of a pool's progress.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Progress {
    /// Jobs running right now.
    pub(crate) live: usize,
    /// Jobs that started running so far.
    pub(crate) started: usize,
    /// Jobs a worker finished with, run or skipped, after releasing the
    /// job's admission slot.
    pub(crate) disposed: usize,
}

struct HookState {
    /// Jobs still to fail with an injected panic.
    panics: usize,
    closed: bool,
    live: usize,
    started: usize,
    disposed: usize,
    submitted: usize,
}

impl HookState {
    fn progress(&self) -> Progress {
        Progress {
            live: self.live,
            started: self.started,
            disposed: self.disposed,
        }
    }
}

/// One pool's gate and counters.
pub(crate) struct Hooks {
    state: Mutex<HookState>,
    changed: Condvar,
    peak: AtomicUsize,
}

/// Marks one worker as inside a job for its lifetime.
pub(crate) struct Running<'a>(&'a Hooks);

impl Drop for Running<'_> {
    fn drop(&mut self) {
        self.0.state().live -= 1;
        self.0.changed.notify_all();
    }
}

impl Hooks {
    pub(super) const fn new() -> Self {
        Self {
            state: Mutex::new(HookState {
                panics: 0,
                closed: false,
                live: 0,
                started: 0,
                disposed: 0,
                submitted: 0,
            }),
            changed: Condvar::new(),
            peak: AtomicUsize::new(0),
        }
    }

    fn state(&self) -> MutexGuard<'_, HookState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Enter a job: count it, panic if one is injected, and wait while the
    /// gate is closed.
    pub(super) fn enter(&self) -> Running<'_> {
        let mut state = self.state();
        if state.panics > 0 {
            state.panics -= 1;
            drop(state);
            panic!("injected blocking-pool job panic");
        }
        state.live += 1;
        state.started += 1;
        // Relaxed: every writer holds `state`'s mutex, which totally orders
        // the updates, and an atomic read-modify-write reads the latest
        // value in modification order, so the running maximum is exact.
        // Observers gain the happens-before edge through the same mutex, the
        // condvar, or a join — the load below relies on one of those.
        self.peak.fetch_max(state.live, Ordering::Relaxed);
        self.changed.notify_all();
        while state.closed {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        Running(self)
    }

    /// Count submissions before a worker can observe the job.
    pub(super) fn submitted(&self) {
        self.state().submitted += 1;
    }

    /// A failed channel send did not publish the counted job.
    pub(super) fn cancel_submission(&self) {
        self.state().submitted -= 1;
        self.changed.notify_all();
    }

    fn wait_idle(&self, limit: Duration) -> (usize, Progress) {
        let (state, _) = self
            .changed
            .wait_timeout_while(self.state(), limit, |state| {
                state.submitted != state.disposed
            })
            .unwrap_or_else(PoisonError::into_inner);
        (state.submitted, state.progress())
    }

    fn clear_injections(&self) {
        let mut state = self.state();
        state.closed = false;
        state.panics = 0;
        self.changed.notify_all();
    }

    /// Record that a worker finished with a job and released its slot.
    pub(super) fn disposed(&self) {
        self.state().disposed += 1;
        self.changed.notify_all();
    }

    /// Make the next `count` jobs panic inside the worker.
    pub(crate) fn inject_panics(&self, count: usize) {
        self.state().panics = count;
    }

    /// Highest number of jobs observed running at once.
    ///
    /// Relaxed: a correct reader holds a happens-before edge from the pool —
    /// the state mutex, the condvar, or a join — which is what makes the
    /// latest maximum visible; the load itself needs no ordering edge.
    pub(crate) fn peak(&self) -> usize {
        self.peak.load(Ordering::Relaxed)
    }

    /// Hold (`true`) or release (`false`) workers once they enter a job.
    pub(crate) fn set_gate_closed(&self, closed: bool) {
        self.state().closed = closed;
        self.changed.notify_all();
    }

    /// Current progress, without waiting.
    pub(crate) fn progress(&self) -> Progress {
        self.state().progress()
    }

    /// Wait until `reached` holds for the pool's progress, or [`STAGE_LIMIT`]
    /// passes. Returns the last progress observed.
    pub(crate) fn wait_until(&self, reached: impl Fn(Progress) -> bool) -> Progress {
        let (state, _) = self
            .changed
            .wait_timeout_while(self.state(), STAGE_LIMIT, |state| {
                !reached(state.progress())
            })
            .unwrap_or_else(PoisonError::into_inner);
        state.progress()
    }
}

/// Exclusive use of a process-wide pool in tests, including ordinary jobs
/// that affect another test's gates and counters.
pub(crate) struct PoolScope {
    pool: &'static BlockingPool,
    _lock: MutexGuard<'static, ()>,
}

impl PoolScope {
    /// A completion replies before retiring the worker's admission and
    /// counter. Do not carry those tails into the next test's baseline.
    pub(crate) fn settle(&self) {
        let (submitted, progress) = self.pool.hooks().wait_idle(STAGE_LIMIT);
        let (free, total) = (self.pool.free_admissions(), self.pool.admissions());
        if !std::thread::panicking() {
            assert!(
                submitted == progress.disposed && progress.live == 0 && free == total,
                "test left shared-pool work: submitted={submitted}, disposed={}, live={}, slots={free}/{total}",
                progress.disposed,
                progress.live,
            );
        }
    }
}

impl Drop for PoolScope {
    fn drop(&mut self) {
        // Release test-only gates even when an assertion unwinds. Never
        // panic a second time on that unwind.
        self.pool.hooks().clear_injections();
        self.settle();
    }
}

/// Serialize every test that uses a process-wide pool and its hook state.
pub(crate) fn exclusive(pool: &'static BlockingPool) -> PoolScope {
    static EXCLUSIVE: Mutex<()> = Mutex::new(());
    let scope = PoolScope {
        pool,
        _lock: EXCLUSIVE.lock().unwrap_or_else(PoisonError::into_inner),
    };
    scope.settle();
    scope
}

#[test]
fn idle_accounting_includes_skipped_jobs_and_reply_retirement_tails() {
    let hooks = Hooks::new();
    assert_eq!(hooks.wait_idle(Duration::ZERO), (0, hooks.progress()));

    hooks.submitted();
    let running = hooks.enter();
    drop(running);
    // The job finished running; it may have sent its reply already, but
    // the worker has not disposed of it (released its admission slot).
    let (submitted, progress) = hooks.wait_idle(Duration::ZERO);
    assert_eq!((submitted, progress.live, progress.disposed), (1, 0, 0));
    hooks.disposed();
    assert_eq!(hooks.wait_idle(Duration::ZERO), (1, hooks.progress()));
    assert_eq!(hooks.progress().disposed, 1);

    hooks.submitted();
    // A queued job that was abandoned skips enter, but must still retire.
    let (submitted, progress) = hooks.wait_idle(Duration::ZERO);
    assert_eq!((submitted, progress.started, progress.disposed), (2, 1, 1));
    hooks.disposed();
    assert_eq!(hooks.progress().disposed, 2);

    hooks.submitted();
    hooks.cancel_submission();
    assert_eq!(hooks.wait_idle(Duration::ZERO), (2, hooks.progress()));
    assert_eq!(hooks.progress().disposed, 2);
}
