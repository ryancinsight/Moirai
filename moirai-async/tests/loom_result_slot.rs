//! loom exhaustive-interleaving model of `AsyncResultSlot`'s producer/consumer
//! protocol (`moirai-utils/src/result_cell.rs`, run on the async side through
//! the thin `AsyncResultSlot` adapter).
//!
//! The production slot stores its result in `UnsafeCell<MaybeUninit<T>>` and its
//! waiter in `UnsafeCell<Option<W>>`. This model represents those payloads as an
//! `Option<u32>` and an occupancy boolean so loom can track their accesses; it
//! proves the *state protocol*, not the production storage representation or
//! `Option` destruction. The model covers the seven-state `AtomicU8` and the exact
//! `Acquire`/`Release`/`Relaxed` orderings of `complete`, `try_take_ready`,
//! `register_waker` and `take_waiter` — over loom-tracked cells, plus the
//! `check -> register -> re-check` sequence that `AsyncHandle::poll` wraps them
//! in, and the waiter removal a dropped handle runs. loom enumerates every producer/consumer interleaving and checks
//! the invariants the hand proof in `result_slot.rs` claims:
//!
//! - **publication**: acquiring a terminal state sees an empty waiter slot,
//!   even before the producer joins;
//! - **exactly-once**: the result is delivered once — never lost, never taken
//!   twice;
//! - **no lost wakeup**: a consumer that parks (polls to `Pending`) is always
//!   woken, so it is guaranteed to be re-polled and take the result.
//!
//! loom's `UnsafeCell` additionally fails the run on any unsynchronized access to
//! the `result`/`waiter` cells, so the model also proves the state transitions
//! serialize every cell access (the property the per-site `// Safety:` comments
//! assert).
//!
//! Keep the orderings here in sync with the production code: any change to the
//! `Acquire`/`Release`/`Relaxed` on `state`, or to the poll sequence, must be
//! mirrored.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-async --test loom_result_slot --release`
//!
//! Under a normal build the `#![cfg(loom)]` gate makes this file empty, so it
//! never affects the standard test suite or pulls in the `loom` dependency.

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use loom::thread;

const PENDING: u8 = 0;
const WAITING: u8 = 1;
const UPDATING_WAKER: u8 = 2;
const WRITING: u8 = 3;
const READY: u8 = 4;
const TAKEN: u8 = 5;
const CLOSED: u8 = 6;

const VALUE: u32 = 0xA5A5_5A5A;

/// Model of `AsyncResultSlot<u32>`: the `state` atomic plus the two payload
/// cells, using the production orderings. `woken` models the effect of
/// `Waker::wake` so the no-lost-wakeup invariant is observable after the run.
struct Slot {
    result: UnsafeCell<Option<u32>>,
    state: AtomicU8,
    /// `true` == a waker is currently registered in the cell.
    waiter: UnsafeCell<bool>,
    woken: AtomicBool,
}

impl Slot {
    fn new() -> Self {
        Self {
            result: UnsafeCell::new(None),
            state: AtomicU8::new(PENDING),
            waiter: UnsafeCell::new(false),
            woken: AtomicBool::new(false),
        }
    }

    /// Mirror of `AsyncResultSlot::complete` + `begin_completion`. Returns whether
    /// it observed a registered waiter (the `waiting` branch).
    fn complete(&self, value: u32) -> bool {
        self.finish(Some(value))
    }

    fn finish(&self, value: Option<u32>) -> bool {
        let waiting = loop {
            match self.state.load(Ordering::Acquire) {
                PENDING => {
                    if self
                        .state
                        .compare_exchange(PENDING, WRITING, Ordering::Relaxed, Ordering::Acquire)
                        .is_ok()
                    {
                        break false;
                    }
                }
                WAITING => {
                    if self
                        .state
                        .compare_exchange(WAITING, WRITING, Ordering::Acquire, Ordering::Acquire)
                        .is_ok()
                    {
                        break true;
                    }
                }
                // The consumer holds the waiter cell mid-swap; yield so loom
                // advances the consumer instead of enumerating unbounded spin
                // iterations (the production code spins with `spin_loop`).
                UPDATING_WAKER => thread::yield_now(),
                // A single producer completes once, so it never observes its own
                // WRITING or the post-completion READY/TAKEN at the loop head.
                other => unreachable!("producer saw unexpected state {other}"),
            }
        };

        let terminal = if let Some(value) = value {
            // SAFETY: the producer exclusively owns WRITING.
            self.result.with_mut(|p| unsafe { *p = Some(value) });
            READY
        } else {
            CLOSED
        };
        let wake_waiter = if waiting {
            // WAITING -> WRITING acquired the consumer's release of the waiter;
            // take it under WRITING before publishing READY or CLOSED.
            let registered = self.waiter.with_mut(|p| unsafe {
                let was = *p;
                *p = false; // take moves the waker out of the cell
                was
            });
            assert!(registered, "producer read an unregistered waiter cell");
            true
        } else {
            false
        };
        self.state.store(terminal, Ordering::Release);

        if wake_waiter {
            self.woken.store(true, Ordering::Release);
        }
        waiting
    }

    /// Mirror of `AsyncResultSlot::try_take_ready`.
    fn try_take_ready(&self) -> Option<u32> {
        if self
            .state
            .compare_exchange(READY, TAKEN, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            // READY was published only after `complete` emptied `self.waiter`,
            // so observing READY must see `waiter == false` with no data race.
            self.waiter
                .with(|p| assert!(!unsafe { *p }, "waiter must be cleared before READY"));
            // READY -> TAKEN is the unique consumer transition: read once.
            self.result.with_mut(|p| unsafe { (*p).take() })
        } else {
            None
        }
    }

    /// Mirror of `AsyncResultSlot::register_waker`.
    fn register_waker(&self) {
        loop {
            let observed = match self.state.load(Ordering::Acquire) {
                PENDING => PENDING,
                WAITING => WAITING,
                // WRITING (producer writing) or UPDATING_WAKER (unreachable with a
                // single consumer): yield so loom advances the producer instead of
                // enumerating unbounded spin iterations.
                WRITING | UPDATING_WAKER => {
                    thread::yield_now();
                    continue;
                }
                // READY / TAKEN / CLOSED: already terminal; do not register.
                _ => return,
            };

            if self
                .state
                .compare_exchange(
                    observed,
                    UPDATING_WAKER,
                    Ordering::Acquire,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }

            // UPDATING_WAKER excludes the producer while one install handles
            // both an empty and an occupied waiter slot.
            let replaced = self.waiter.with_mut(|p| unsafe {
                let previous = *p;
                *p = true;
                previous
            });
            assert_eq!(replaced, observed == WAITING);
            self.state.store(WAITING, Ordering::Release);
            return;
        }
    }
}

impl Slot {
    /// Mirror of `ResultCell::take_waiter` (`remove_waiter`): the consumer takes
    /// a parked waiter back when it abandons the result. Returns whether it
    /// removed one; `false` leaves the wake to the producer.
    fn take_waiter(&self) -> bool {
        loop {
            match self.state.load(Ordering::Acquire) {
                WAITING => {}
                // Unreachable with a single serialized consumer.
                UPDATING_WAKER => {
                    thread::yield_now();
                    continue;
                }
                _ => return false,
            }
            if self
                .state
                .compare_exchange(
                    WAITING,
                    UPDATING_WAKER,
                    Ordering::Acquire,
                    Ordering::Acquire,
                )
                .is_err()
            {
                continue;
            }
            let removed = self.waiter.with_mut(|p| unsafe {
                let was = *p;
                *p = false;
                was
            });
            assert!(removed, "WAITING owns a registered waiter");
            self.state.store(PENDING, Ordering::Release);
            return true;
        }
    }
}

/// The consumer's `AsyncHandle::poll` body: check, register, re-check.
fn poll(slot: &Slot) -> Option<u32> {
    if let Some(v) = slot.try_take_ready() {
        return Some(v);
    }
    slot.register_waker();
    slot.try_take_ready()
}

/// Assert exactly-once delivery and no lost wakeup after both threads join.
///
/// `took` is what the consumer's `poll` returned across the run.
fn assert_delivered_once(slot: &Slot, took: Option<u32>) {
    match took {
        Some(v) => {
            // Delivered straight to a poll. Exactly-once: nothing remains.
            assert_eq!(v, VALUE);
            assert_eq!(slot.try_take_ready(), None, "result taken twice");
        }
        None => {
            // Parked. No lost wakeup: the consumer must have been woken, and the
            // guaranteed re-poll takes the single result.
            assert!(
                slot.woken.load(Ordering::Relaxed),
                "lost wakeup: consumer parked but was never woken"
            );
            assert_eq!(slot.try_take_ready(), Some(VALUE), "result lost");
            assert_eq!(slot.try_take_ready(), None, "result taken twice");
        }
    }
}

/// `complete` races a single `poll` (check -> register -> re-check).
#[test]
fn complete_races_first_poll() {
    loom::model(|| {
        let slot = Arc::new(Slot::new());

        let producer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || slot.complete(VALUE))
        };
        let consumer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || poll(&slot))
        };

        producer.join().unwrap();
        let took = consumer.join().unwrap();

        // Both children joined: the main thread now has exclusive access.
        assert_delivered_once(&slot, took);
    });
}

/// `complete` races a consumer that polls twice, so the second poll re-registers
/// through `WAITING -> UPDATING_WAKER -> WAITING` against the producer — exercising
/// the waiter-install-under-claim and the producer's spin past `UPDATING_WAKER`.
#[test]
fn complete_races_reregistering_poll() {
    loom::model(|| {
        let slot = Arc::new(Slot::new());

        let producer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || slot.complete(VALUE))
        };
        let consumer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || {
                if let Some(v) = poll(&slot) {
                    return Some(v);
                }
                // A spurious re-poll is always permitted; here it drives the
                // re-registration path.
                poll(&slot)
            })
        };

        producer.join().unwrap();
        let took = consumer.join().unwrap();

        assert_delivered_once(&slot, took);
    });
}

/// Completion races a dropped handle removing its parked waiter: exactly one of
/// them owns the waiter. A removed waiter is never woken; a waiter the producer
/// claimed first is woken once. The result is published either way.
#[test]
fn complete_races_waiter_removal() {
    loom::model(|| {
        let slot = Arc::new(Slot::new());
        // The consumer parked before it was dropped.
        slot.register_waker();

        let producer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || slot.complete(VALUE))
        };
        let remover = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || slot.take_waiter())
        };

        let waited = producer.join().expect("invariant: producer completes");
        let removed = remover.join().expect("invariant: remover completes");

        assert_ne!(waited, removed, "the waiter has exactly one owner");
        assert_eq!(slot.woken.load(Ordering::Relaxed), !removed);
        assert!(
            slot.waiter.with(|p| !unsafe { *p }),
            "no waiter is retained"
        );
        assert_eq!(slot.try_take_ready(), Some(VALUE), "result lost");
        assert_eq!(slot.try_take_ready(), None, "result taken twice");
    });
}

/// A consumer removes its waiter and then polls again (a handle moved between
/// tasks), racing completion: the later poll still observes the result or is
/// woken for it.
#[test]
fn removal_then_reregistration_preserves_publication() {
    loom::model(|| {
        let slot = Arc::new(Slot::new());
        slot.register_waker();

        let producer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || slot.complete(VALUE))
        };
        let consumer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || {
                slot.take_waiter();
                poll(&slot)
            })
        };

        producer.join().expect("invariant: producer completes");
        let took = consumer.join().expect("invariant: consumer completes");

        assert_delivered_once(&slot, took);
    });
}

/// Observe the waiter through publication alone. Joining first would hide
/// an extraction performed after the release.
#[test]
fn publication_orders_waiter_extraction() {
    loom::model(|| {
        let slot = Arc::new(Slot::new());
        slot.register_waker();
        let producer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || slot.complete(VALUE))
        };
        while slot.state.load(Ordering::Acquire) != READY {
            thread::yield_now();
        }
        // SAFETY: the sole registration returned and WRITING ended.
        assert!(slot.waiter.with(|p| unsafe { !*p }));
        assert_eq!(slot.try_take_ready(), Some(VALUE));
        assert!(producer.join().expect("producer returned"));
        assert!(slot.woken.load(Ordering::Relaxed));
    });
}

#[test]
fn close_races_registration_and_recheck() {
    loom::model(|| {
        let slot = Arc::new(Slot::new());
        let producer = {
            let slot = Arc::clone(&slot);
            thread::spawn(move || slot.finish(None))
        };
        slot.register_waker();
        let parked = slot.state.load(Ordering::Acquire) != CLOSED;
        while slot.state.load(Ordering::Acquire) != CLOSED {
            thread::yield_now();
        }
        // SAFETY: registration returned and closure acquired the producer release.
        assert!(slot.waiter.with(|p| unsafe { !*p }));
        assert_eq!(slot.try_take_ready(), None);
        let claimed = producer.join().expect("producer returned");
        assert!(!parked || claimed);
        assert_eq!(slot.woken.load(Ordering::Relaxed), claimed);
        // SAFETY: the producer has joined.
        assert!(slot.result.with(|p| unsafe { (*p).is_none() }));
    });
}

/// The last external waker can close the root task without enqueuing any
/// runnable. Either block_on sees that closure after setting its park flag,
/// or the root's result waker must interrupt the reactor.
#[test]
fn close_interrupts_block_on_without_queue_traffic() {
    loom::model(|| {
        let slot = Arc::new(Slot::new());
        slot.register_waker();
        let parked = Arc::new(AtomicBool::new(false));
        let producer = {
            let slot = Arc::clone(&slot);
            let parked = Arc::clone(&parked);
            thread::spawn(move || {
                assert!(slot.finish(None));
                loom::sync::atomic::fence(Ordering::SeqCst);
                parked.load(Ordering::Acquire)
            })
        };
        parked.store(true, Ordering::Release);
        loom::sync::atomic::fence(Ordering::SeqCst);
        let observed = slot.state.load(Ordering::Acquire) == CLOSED;
        let interrupted = producer.join().expect("producer returned");
        assert!(observed || interrupted);
    });
}
