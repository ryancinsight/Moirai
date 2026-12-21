//! Exhaustive Loom models of executor retention of live async tasks.
//!
//! Mirrors `moirai-executor/src/registry/retained.rs` (the retention cell:
//! null, a header pointer, or that pointer with the lock bit) and
//! `moirai-executor/src/hybrid/async_state/tasks.rs` (the admission flag and
//! its fence pairing), with the same orderings. Three handoffs are checked:
//!
//! - a spawn publishing its retention while shutdown closes admission either
//!   observes the close (and cancels its own task) or is observed by the
//!   sweep, so no admitted task escapes shutdown;
//! - a reader minting a waker under the lock bit never touches the task after
//!   its remover released the retention;
//! - a block retirement scan that reads the token flag, then the cell, frees
//!   storage only after the remover's last access to it.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-executor --test loom_async_retention --release`

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use loom::thread;

const EMPTY: usize = 0;
const LOCKED: usize = 1;
/// A stand-in header address: non-null and even.
const HEADER: usize = 8;

/// The retention cell word.
struct Cell(AtomicUsize);

impl Cell {
    fn new(word: usize) -> Self {
        Self(AtomicUsize::new(word))
    }

    fn publish(&self) {
        self.0.store(HEADER, Ordering::Release);
    }

    /// `RetainedCell::take`.
    fn take(&self) -> bool {
        loop {
            let current = self.0.load(Ordering::Acquire);
            if current == EMPTY {
                return false;
            }
            if current & LOCKED == 0 {
                if self
                    .0
                    .compare_exchange(current, EMPTY, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    return true;
                }
            } else {
                thread::yield_now();
            }
        }
    }

    /// `RetainedCell::waker`: `mint` runs while the lock bit is held.
    fn mint(&self, mint: impl FnOnce()) -> bool {
        loop {
            let current = self.0.load(Ordering::Acquire);
            if current == EMPTY {
                return false;
            }
            if current & LOCKED != 0 {
                thread::yield_now();
                continue;
            }
            if self
                .0
                .compare_exchange(
                    current,
                    current | LOCKED,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_err()
            {
                continue;
            }
            mint();
            self.0.store(current, Ordering::Release);
            return true;
        }
    }

    fn is_empty(&self) -> bool {
        self.0.load(Ordering::Acquire) == EMPTY
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Admission {
    Refused,
    Open,
    Closing,
}

/// `Retention::publish`.
fn publish(closed: &AtomicBool, cell: &Cell) -> Admission {
    if closed.load(Ordering::Acquire) {
        return Admission::Refused;
    }
    cell.publish();
    fence(Ordering::SeqCst);
    if closed.load(Ordering::Relaxed) {
        Admission::Closing
    } else {
        Admission::Open
    }
}

/// `AsyncTasks::close_and_snapshot` over one cell.
fn close_and_snapshot(closed: &AtomicBool, cell: &Cell) -> bool {
    closed.store(true, Ordering::Relaxed);
    fence(Ordering::SeqCst);
    cell.mint(|| {})
}

#[test]
fn loom_admitted_retention_is_never_missed_by_shutdown() {
    loom::model(|| {
        let closed = Arc::new(AtomicBool::new(false));
        let cell = Arc::new(Cell::new(EMPTY));

        let spawner = {
            let closed = Arc::clone(&closed);
            let cell = Arc::clone(&cell);
            thread::spawn(move || publish(&closed, &cell))
        };
        let swept = close_and_snapshot(&closed, &cell);
        let admission = spawner.join().unwrap();

        match admission {
            // An admitted task that saw admission open must be in the sweep.
            Admission::Open => assert!(swept, "shutdown missed an admitted task"),
            // A spawn that observed the close cancels itself; the sweep may
            // or may not have seen it, and cancellation is idempotent.
            Admission::Closing => {}
            Admission::Refused => assert!(!swept, "a refused spawn retains nothing"),
        }
    });
}

#[test]
fn loom_concurrent_shutdowns_each_see_or_cover_the_spawn() {
    loom::model(|| {
        let closed = Arc::new(AtomicBool::new(false));
        let cell = Arc::new(Cell::new(EMPTY));

        let shutdown = {
            let closed = Arc::clone(&closed);
            let cell = Arc::clone(&cell);
            thread::spawn(move || close_and_snapshot(&closed, &cell))
        };
        let spawner = {
            let closed = Arc::clone(&closed);
            let cell = Arc::clone(&cell);
            thread::spawn(move || publish(&closed, &cell))
        };
        let swept_here = close_and_snapshot(&closed, &cell);
        let swept_there = shutdown.join().unwrap();
        if spawner.join().unwrap() == Admission::Open {
            assert!(
                swept_here && swept_there,
                "every shutdown that returns sees an admitted task"
            );
        }
    });
}

#[test]
fn loom_minting_never_outlives_release() {
    loom::model(|| {
        let cell = Arc::new(Cell::new(HEADER));
        // The retained task: minting reads it, release destroys it.
        let task = Arc::new(UnsafeCell::new(0_usize));

        let reader = {
            let cell = Arc::clone(&cell);
            let task = Arc::clone(&task);
            // SAFETY: loom checks that this read is ordered before the write
            // below; a race fails the model.
            thread::spawn(move || {
                cell.mint(|| {
                    let _ = task.with(|count| unsafe { *count });
                })
            })
        };

        assert!(cell.take(), "the remover owns the retention");
        // Releasing the last reference destroys the task.
        // SAFETY: as above; loom reports an unordered reader.
        task.with_mut(|count| unsafe { *count = usize::MAX });
        reader.join().unwrap();
        assert!(cell.is_empty());
    });
}

#[test]
fn loom_block_retires_only_after_the_removers_last_access() {
    loom::model(|| {
        let cell = Arc::new(Cell::new(EMPTY));
        let token_active = Arc::new(AtomicBool::new(true));
        // Block storage: the task reaches it through raw pointers, and a
        // retirement frees it.
        let block = Arc::new(UnsafeCell::new(()));

        let task = {
            let cell = Arc::clone(&cell);
            let token_active = Arc::clone(&token_active);
            let block = Arc::clone(&block);
            thread::spawn(move || {
                // Registration publishes retention while the token is active;
                // settlement retires the token, then releases retention last.
                block.with(|_| ());
                cell.publish();
                token_active.store(false, Ordering::Release);
                block.with(|_| ());
                assert!(cell.take());
            })
        };

        // `TaskStateBlock::is_settled`: the token flag first, then the cell.
        // Reading the cell first could see it empty before publication and
        // free the block under the task.
        let settled = !token_active.load(Ordering::Acquire) && cell.is_empty();
        if settled {
            block.with_mut(|_| ());
        }
        task.join().unwrap();
    });
}
