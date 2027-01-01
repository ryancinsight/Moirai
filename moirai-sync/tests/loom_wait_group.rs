//! Loom model of `WaitGroup`'s atomic counter + condvar slow-path protocol.
//!
//! The production `WaitGroup` (`src/sync/wait_group.rs`) updates `counter`
//! lock-free via `AcqRel` CAS loops in `add`/`done`, checks `counter` lock-free
//! via `Acquire` in `wait()`, and synchronizes the `1 -> 0` transition through
//! `wait_lock` + `Condvar::notify_all`. This model keeps those exact orderings
//! and uses Loom `UnsafeCell` payloads to verify both:
//! 1. No lost wakeups when `done()` transitions `1 -> 0` concurrently with `wait()`.
//! 2. Every write performed before `done()` happens-before `wait()` returns,
//!    including on the lock-free `counter == 0` fast path and across rounds.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-sync --test loom_wait_group --release`

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::atomic::{AtomicU64, Ordering};
use loom::sync::{Arc, Condvar, Mutex};
use loom::thread;

struct ModelWaitGroup {
    counter: AtomicU64,
    wait_lock: Mutex<()>,
    cond: Condvar,
}

impl ModelWaitGroup {
    fn new() -> Self {
        Self {
            counter: AtomicU64::new(0),
            wait_lock: Mutex::new(()),
            cond: Condvar::new(),
        }
    }

    fn add(&self, delta: u64) {
        if delta == 0 {
            return;
        }
        let mut current = self.counter.load(Ordering::Relaxed);
        loop {
            let next = current
                .checked_add(delta)
                .expect("WaitGroup counter overflow");
            match self.counter.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    fn done(&self) {
        let mut current = self.counter.load(Ordering::Relaxed);
        loop {
            assert!(current != 0, "WaitGroup counter decremented below zero");
            match self.counter.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    if current == 1 {
                        let _guard = self.wait_lock.lock().expect("wait_lock");
                        self.cond.notify_all();
                    }
                    return;
                }
                Err(actual) => current = actual,
            }
        }
    }

    fn wait(&self) {
        if self.counter.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self.wait_lock.lock().expect("wait_lock");
        while self.counter.load(Ordering::Acquire) > 0 {
            guard = self.cond.wait(guard).expect("condvar wait");
        }
    }
}

/// Two workers write independent cells and call `done()` while a waiter runs
/// `wait()`. Verifies no lost wakeup on the `1 -> 0` transition and full
/// happens-before visibility of both workers' writes on both the fast and
/// condvar wait paths.
#[test]
fn loom_wait_group_two_workers_done_publishes_to_wait() {
    loom::model(|| {
        let wg = Arc::new(ModelWaitGroup::new());
        let cell_a = Arc::new(UnsafeCell::new(0usize));
        let cell_b = Arc::new(UnsafeCell::new(0usize));

        wg.add(2);

        let t1 = {
            let wg = Arc::clone(&wg);
            let cell_a = Arc::clone(&cell_a);
            thread::spawn(move || {
                cell_a.with_mut(|ptr| unsafe { *ptr = 11 });
                wg.done();
            })
        };

        let t2 = {
            let wg = Arc::clone(&wg);
            let cell_b = Arc::clone(&cell_b);
            thread::spawn(move || {
                cell_b.with_mut(|ptr| unsafe { *ptr = 22 });
                wg.done();
            })
        };

        wg.wait();
        // Both writes must be visible immediately when `wait()` returns,
        // without joining the worker threads first.
        let a = cell_a.with(|ptr| unsafe { *ptr });
        let b = cell_b.with(|ptr| unsafe { *ptr });
        assert_eq!((a, b), (11, 22));

        t1.join().expect("t1");
        t2.join().expect("t2");
    });
}

/// Concurrent `add(1)` + `done()` + `wait()` across a reusable two-round cycle
/// verifies that a late `notify_all` from round 1 cannot cause round 2's
/// `wait()` to return early or lose round 2's wakeup.
#[test]
fn loom_wait_group_concurrent_add_and_two_round_reuse() {
    loom::model(|| {
        let wg = Arc::new(ModelWaitGroup::new());
        let payload = Arc::new(UnsafeCell::new(0usize));

        // Round 1: worker spawns a nested `add(1)` before finishing its own unit.
        wg.add(1);
        let t1 = {
            let wg = Arc::clone(&wg);
            let payload = Arc::clone(&payload);
            thread::spawn(move || {
                wg.add(1);
                payload.with_mut(|ptr| unsafe { *ptr = 1 });
                wg.done();
                wg.done();
            })
        };

        wg.wait();
        assert_eq!(payload.with(|ptr| unsafe { *ptr }), 1);

        // Round 2 starts immediately after round 1's `wait()` returns — even if
        // `t1` has not yet entered/exited `wait_lock` for round 1's `notify_all`.
        wg.add(1);
        let payload_r2 = Arc::new(UnsafeCell::new(0usize));
        let t2 = {
            let wg = Arc::clone(&wg);
            let payload_r2 = Arc::clone(&payload_r2);
            thread::spawn(move || {
                payload_r2.with_mut(|ptr| unsafe { *ptr = 2 });
                wg.done();
            })
        };

        wg.wait();
        assert_eq!(payload_r2.with(|ptr| unsafe { *ptr }), 2);

        t1.join().expect("t1");
        t2.join().expect("t2");
    });
}
