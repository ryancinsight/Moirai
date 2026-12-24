//! Bounded model of the scoped-completion lifetime handshake.
//!
//! A scheduler scope owns its completion counter, mutex, and condition
//! variable on the caller's stack. The final completion must therefore hold
//! the wait lock before publishing a zero count. A waiter that observes zero
//! acquires the same lock before destroying the state, which proves that the
//! completion thread has finished every access to that state.
//!
//! The model explores one final completion racing one waiter. This is the
//! minimal state that exposed the lifetime violation; non-final decrements do
//! not authorize destruction.
//!
//! A second model covers the wake: the completion signals only a waiter that
//! marked itself parked, and both sides touch that mark under the wait lock.
//! Loom reports a deadlock if any interleaving parks the waiter unsignalled.

#![cfg(loom)]

use loom::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
};
use loom::thread;

struct ScopeState {
    pending: AtomicUsize,
    wait_lock: Mutex<()>,
    completion_released_state: AtomicBool,
}

#[test]
fn zero_publication_happens_inside_wait_lock() {
    loom::model(|| {
        let state = Arc::new(ScopeState {
            pending: AtomicUsize::new(1),
            wait_lock: Mutex::new(()),
            completion_released_state: AtomicBool::new(false),
        });

        let completion_state = Arc::clone(&state);
        let completion = thread::spawn(move || {
            let _guard = completion_state.wait_lock.lock().unwrap();
            assert_eq!(
                completion_state.pending.compare_exchange(
                    1,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire
                ),
                Ok(1)
            );
            completion_state
                .completion_released_state
                .store(true, Ordering::Release);
        });

        while state.pending.load(Ordering::Acquire) != 0 {
            thread::yield_now();
        }
        let _guard = state.wait_lock.lock().unwrap();
        assert!(
            state.completion_released_state.load(Ordering::Acquire),
            "zero must not authorize destruction before completion releases state"
        );
        drop(_guard);

        completion.join().unwrap();
    });
}

struct ParkState {
    pending: AtomicUsize,
    waiter_parked: AtomicBool,
    wait_lock: Mutex<()>,
    wait_signal: Condvar,
}

#[test]
fn final_completion_signals_every_parked_waiter() {
    loom::model(|| {
        let state = Arc::new(ParkState {
            pending: AtomicUsize::new(2),
            waiter_parked: AtomicBool::new(false),
            wait_lock: Mutex::new(()),
            wait_signal: Condvar::new(),
        });

        // Two jobs: one release that is not final, one that is.
        let releases: Vec<_> = (0..2)
            .map(|_| {
                let state = Arc::clone(&state);
                thread::spawn(move || {
                    loop {
                        let pending = state.pending.load(Ordering::Acquire);
                        if pending == 1 {
                            let _guard = state.wait_lock.lock().unwrap();
                            let waiter_parked = state.waiter_parked.load(Ordering::Relaxed);
                            if state
                                .pending
                                .compare_exchange(1, 0, Ordering::AcqRel, Ordering::Acquire)
                                .is_ok()
                            {
                                if waiter_parked {
                                    state.wait_signal.notify_all();
                                }
                                return;
                            }
                        } else if state
                            .pending
                            .compare_exchange(
                                pending,
                                pending - 1,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            return;
                        }
                    }
                })
            })
            .collect();

        let mut guard = state.wait_lock.lock().unwrap();
        while state.pending.load(Ordering::Acquire) != 0 {
            state.waiter_parked.store(true, Ordering::Relaxed);
            guard = state.wait_signal.wait(guard).unwrap();
        }
        drop(guard);

        for release in releases {
            release.join().unwrap();
        }
    });
}
