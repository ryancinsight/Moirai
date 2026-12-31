//! Loom model of the async executor's `is_queued` wake-deduplication protocol.
//!
//! The production queue publishes task ownership through each slot's
//! Release/Acquire sequence. `is_queued` is a separate one-bit protocol: the
//! consumer clears it after removing the current entry, and a waker atomically
//! claims the false state before adding one replacement entry. The flag carries
//! no task data, so both flag operations use Relaxed ordering; the atomic
//! read-modify-write still gives the two state transitions one modification
//! order.
//!
//! This model covers the race between dequeue/clear and wake/swap. It asserts
//! that the waker contributes either no replacement (the consumer owns the
//! existing entry) or exactly one replacement (the waker observes the clear),
//! never a duplicate or a lost queue entry. The abstract queue counter uses
//! SeqCst only to make the model's post-join accounting observable; it is not a
//! claim about the production queue's slot ordering, which is tested by its
//! own Release/Acquire protocol models.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo nextest run -p moirai-async --test loom_wake_dedup --release`
//!
//! Under a normal build the `#![cfg(loom)]` gate makes this file empty.

#![cfg(loom)]

use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use loom::thread;

struct WakeDedup {
    is_queued: AtomicBool,
    queue_entries: AtomicUsize,
}

impl WakeDedup {
    fn new() -> Self {
        Self {
            is_queued: AtomicBool::new(true),
            queue_entries: AtomicUsize::new(1),
        }
    }

    fn dequeue_and_clear(&self) {
        assert_eq!(
            self.queue_entries.fetch_sub(1, Ordering::SeqCst),
            1,
            "the modeled consumer owns the initial queue entry"
        );
        self.is_queued.store(false, Ordering::Relaxed);
    }

    fn wake_and_maybe_enqueue(&self) -> bool {
        let claimed = !self.is_queued.swap(true, Ordering::Relaxed);
        if claimed {
            self.queue_entries.fetch_add(1, Ordering::SeqCst);
        }
        claimed
    }
}

#[test]
fn dequeue_clear_and_wake_swap_never_duplicate_or_lose_entry() {
    loom::model(|| {
        let protocol = Arc::new(WakeDedup::new());

        let consumer_protocol = Arc::clone(&protocol);
        let consumer = thread::spawn(move || consumer_protocol.dequeue_and_clear());

        let waker_protocol = Arc::clone(&protocol);
        let waker = thread::spawn(move || waker_protocol.wake_and_maybe_enqueue());

        consumer.join().unwrap();
        let claimed = waker.join().unwrap();

        let entries = protocol.queue_entries.load(Ordering::SeqCst);
        assert!(
            entries <= 1,
            "wake deduplication produced {entries} queue entries"
        );
        let expected_entries = if claimed { 1 } else { 0 };
        assert_eq!(
            entries, expected_entries,
            "the wake claim and queue entry count diverged"
        );
    });
}

#[test]
fn readiness_release_acquire_with_seqcst_fences_never_loses_wakeup() {
    loom::model(|| {
        let ready = Arc::new(AtomicBool::new(false));
        let is_queued = Arc::new(AtomicBool::new(true));
        let enqueued = Arc::new(AtomicBool::new(false));

        let c_ready = Arc::clone(&ready);
        let c_queued = Arc::clone(&is_queued);
        let consumer = thread::spawn(move || {
            c_queued.store(false, Ordering::Release);
            loom::sync::atomic::fence(Ordering::SeqCst);
            c_ready.load(Ordering::Acquire)
        });

        let w_ready = Arc::clone(&ready);
        let w_queued = Arc::clone(&is_queued);
        let w_enqueued = Arc::clone(&enqueued);
        let waker = thread::spawn(move || {
            w_ready.store(true, Ordering::Release);
            loom::sync::atomic::fence(Ordering::SeqCst);
            if !w_queued.swap(true, Ordering::AcqRel) {
                w_enqueued.store(true, Ordering::SeqCst);
            }
        });

        let saw_ready = consumer.join().unwrap();
        waker.join().unwrap();
        let did_enqueue = enqueued.load(Ordering::SeqCst);
        assert!(
            saw_ready || did_enqueue,
            "lost wakeup: consumer saw ready=false and waker did not re-enqueue"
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

        let saw_work = executor.join().unwrap();
        waker.join().unwrap();
        let did_wake = woke_reactor.load(Ordering::SeqCst);
        assert!(
            saw_work || did_wake,
            "lost wakeup: executor parked without seeing work and waker did not wake reactor"
        );
    });
}
