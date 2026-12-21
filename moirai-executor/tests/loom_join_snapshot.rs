//! loom model of the `is_quiescent` snapshot against a running job that admits a
//! child and then finishes.
//!
//! `is_quiescent` reads `pending` and `active` as separate atoms. A worker
//! running job J admits a child C (`pending` 0 -> 1), finishes J
//! (`active` 1 -> 0), then starts C (`active` 0 -> 1, `pending` 1 -> 0). A joiner
//! whose `pending` load lands before the admission and whose `active` load lands
//! after J finished reads 0 twice while C has not run: `join()` returns early.
//!
//! Production closes the window by bracketing the counter loads with the
//! completion epoch (`completed_tasks + failed_tasks`), which J bumps after its
//! admissions and before its `active` decrement. This model mirrors that
//! protocol over loom atoms and checks that a quiescent verdict always means C
//! has finished.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-executor --test loom_join_snapshot --release`

#![cfg(loom)]

use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use loom::thread;

struct Counters {
    pending: AtomicUsize,
    /// Starts at 1: the worker is already running job J.
    active: AtomicUsize,
    completed: AtomicUsize,
    child_done: AtomicBool,
}

impl Counters {
    fn new() -> Self {
        Self {
            pending: AtomicUsize::new(0),
            active: AtomicUsize::new(1),
            completed: AtomicUsize::new(0),
            child_done: AtomicBool::new(false),
        }
    }

    /// The worker: J admits C and finishes, then the worker runs C.
    fn run_parent_then_child(&self) {
        // J's body: admit C (`admit_to_worker`).
        self.pending.fetch_add(1, Ordering::SeqCst);
        // J finishes (`execute_job_with_counters`).
        self.completed.fetch_add(1, Ordering::SeqCst);
        self.active.fetch_sub(1, Ordering::SeqCst);
        // The worker pops C.
        self.active.fetch_add(1, Ordering::Release);
        self.pending.fetch_sub(1, Ordering::Release);
        self.child_done.store(true, Ordering::Release);
        self.completed.fetch_add(1, Ordering::SeqCst);
        self.active.fetch_sub(1, Ordering::SeqCst);
    }

    /// `is_quiescent` as production evaluates it.
    fn is_quiescent(&self) -> bool {
        let epoch = self.completed.load(Ordering::SeqCst);
        self.pending.load(Ordering::SeqCst) == 0
            && self.active.load(Ordering::SeqCst) == 0
            && self.completed.load(Ordering::SeqCst) == epoch
    }
}

/// A quiescent verdict must mean every admitted job has run. Without the
/// epoch bracket the interleaving described in the module docs reaches
/// `quiescent && !child_done`.
#[test]
fn quiescent_verdict_never_misses_a_child_admitted_by_a_finishing_job() {
    loom::model(|| {
        let counters = Arc::new(Counters::new());
        let worker = {
            let counters = Arc::clone(&counters);
            thread::spawn(move || counters.run_parent_then_child())
        };

        if counters.is_quiescent() {
            assert!(
                counters.child_done.load(Ordering::Acquire),
                "join() would return while the child job is still queued"
            );
        }

        worker.join().unwrap();
    });
}
