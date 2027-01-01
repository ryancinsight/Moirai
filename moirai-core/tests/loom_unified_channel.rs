//! Loom model of `UnifiedChannel`'s packed `overflow_gate` synchronizing
//! lock-free ring enqueues against locked overflow transitions.
//!
//! Mirrors the production `moirai_core::channel::unified::core::UnifiedChannel`
//! protocol:
//! - Fast-path `try_send`: `Acquire` check of `OVERFLOW_ACTIVE`, `AcqRel`
//!   `fetch_add(1)` on `overflow_gate`, re-check `OVERFLOW_ACTIVE`, ring
//!   enqueue, `Release` `fetch_sub(1)`.
//! - Slow-path `try_send`: lock `overflow_queue`, `AcqRel` `fetch_or(OVERFLOW_ACTIVE)`,
//!   wait until `fast_senders == 0` (`Acquire`), drain overflow into ring while
//!   keeping `OVERFLOW_ACTIVE` set, try ring if overflow empty else push to
//!   overflow, and clear `OVERFLOW_ACTIVE` (`Release`) on unlock iff overflow
//!   is empty.
//! - `recv`: snapshot `had_overflow = (overflow_gate.load(Acquire) & OVERFLOW_ACTIVE) != 0`
//!   *before* polling ring so a concurrent drain moving an overflow item into
//!   the ring cannot cause a false `Empty`; when ring is empty and overflow was
//!   or is active, lock overflow and check ring BEFORE popping overflow.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-core --test loom_unified_channel --release`

#![cfg(loom)]

use std::collections::VecDeque;

use loom::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use loom::sync::{Arc, Mutex, MutexGuard};
use loom::thread;

const OVERFLOW_ACTIVE: usize = 1 << (usize::BITS - 1);
const FAST_SENDER_MASK: usize = !OVERFLOW_ACTIVE;

struct FastSenderGuard<'a>(&'a AtomicUsize);

impl Drop for FastSenderGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct OverflowLockGuard<'a, T> {
    gate: &'a AtomicUsize,
    overflow: MutexGuard<'a, VecDeque<T>>,
}

impl<T> Drop for OverflowLockGuard<'_, T> {
    fn drop(&mut self) {
        if self.overflow.is_empty() {
            self.gate.fetch_and(!OVERFLOW_ACTIVE, Ordering::Release);
        }
    }
}

/// Bounded 1-slot MPMC ring modeled under Loom so interleavings stay tractable
/// while faithfully allowing concurrent fast-path ring enqueues and dequeues.
struct ModelRing<T> {
    capacity: usize,
    items: Mutex<VecDeque<T>>,
}

impl<T> ModelRing<T> {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity,
            items: Mutex::new(VecDeque::with_capacity(capacity)),
        }
    }

    fn try_enqueue(&self, value: T) -> Result<(), T> {
        let mut guard = self.items.lock().unwrap();
        if guard.len() >= self.capacity {
            return Err(value);
        }
        guard.push_back(value);
        Ok(())
    }

    fn try_dequeue(&self) -> Option<T> {
        self.items.lock().unwrap().pop_front()
    }
}

struct ModelUnifiedChannel<T> {
    ring_buffer: ModelRing<T>,
    overflow_queue: Mutex<VecDeque<T>>,
    overflow_gate: AtomicUsize,
    overflow_count: AtomicUsize,
    max_pool_size: usize,
    is_closed: AtomicBool,
}

impl<T> ModelUnifiedChannel<T> {
    fn new(ring_capacity: usize, max_pool_size: usize) -> Self {
        Self {
            ring_buffer: ModelRing::with_capacity(ring_capacity),
            overflow_queue: Mutex::new(VecDeque::new()),
            overflow_gate: AtomicUsize::new(0),
            overflow_count: AtomicUsize::new(0),
            max_pool_size,
            is_closed: AtomicBool::new(false),
        }
    }

    fn try_send(&self, mut message: T) -> Result<(), T> {
        if self.is_closed.load(Ordering::Acquire) {
            return Err(message);
        }

        if (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) == 0 {
            let prev = self.overflow_gate.fetch_add(1, Ordering::AcqRel);
            let guard = FastSenderGuard(&self.overflow_gate);
            if (prev & OVERFLOW_ACTIVE) == 0 {
                if self.is_closed.load(Ordering::Acquire) {
                    return Err(message);
                }
                let res = self.ring_buffer.try_enqueue(message);
                drop(guard);
                match res {
                    Ok(()) => return Ok(()),
                    Err(msg) => {
                        if self.max_pool_size == 0 {
                            return Err(msg);
                        }
                        message = msg;
                    }
                }
            } else {
                drop(guard);
            }
        }

        let overflow = self.overflow_queue.lock().unwrap();
        if self.is_closed.load(Ordering::Acquire) {
            return Err(message);
        }
        if self.max_pool_size == 0 {
            return Err(message);
        }

        self.overflow_gate
            .fetch_or(OVERFLOW_ACTIVE, Ordering::AcqRel);
        let mut guard = OverflowLockGuard {
            gate: &self.overflow_gate,
            overflow,
        };
        while (self.overflow_gate.load(Ordering::Acquire) & FAST_SENDER_MASK) != 0 {
            thread::yield_now();
        }

        self.drain_locked_keep_gate(&mut guard.overflow);

        if guard.overflow.is_empty() {
            match self.ring_buffer.try_enqueue(message) {
                Ok(()) => return Ok(()),
                Err(msg) => message = msg,
            }
        }

        if guard.overflow.len() < self.max_pool_size {
            guard.overflow.push_back(message);
            self.overflow_count
                .store(guard.overflow.len(), Ordering::Release);
            Ok(())
        } else {
            Err(message)
        }
    }

    fn recv(&self) -> Option<T> {
        let had_overflow = (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) != 0;

        if let Some(msg) = self.ring_buffer.try_dequeue() {
            if (had_overflow || (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) != 0)
                && let Ok(mut overflow) = self.overflow_queue.try_lock()
            {
                self.drain_locked(&mut overflow);
            }
            return Some(msg);
        }

        if had_overflow || (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) != 0 {
            let mut overflow = self.overflow_queue.lock().unwrap();
            if let Some(msg) = self.ring_buffer.try_dequeue() {
                self.drain_locked(&mut overflow);
                return Some(msg);
            }
            if let Some(msg) = overflow.pop_front() {
                self.overflow_count.store(overflow.len(), Ordering::Release);
                self.drain_locked(&mut overflow);
                return Some(msg);
            }
            if overflow.is_empty() {
                self.overflow_gate
                    .fetch_and(!OVERFLOW_ACTIVE, Ordering::Release);
            }
        }

        None
    }

    fn drain_locked_keep_gate(&self, overflow: &mut VecDeque<T>) {
        while let Some(item) = overflow.pop_front() {
            match self.ring_buffer.try_enqueue(item) {
                Ok(()) => {}
                Err(item) => {
                    overflow.push_front(item);
                    break;
                }
            }
        }
        self.overflow_count.store(overflow.len(), Ordering::Release);
    }

    fn drain_locked(&self, overflow: &mut VecDeque<T>) {
        self.drain_locked_keep_gate(overflow);
        if overflow.is_empty() {
            self.overflow_gate
                .fetch_and(!OVERFLOW_ACTIVE, Ordering::Release);
        }
    }

    fn close_and_drain(&self) -> Vec<T> {
        self.is_closed.store(true, Ordering::Release);
        let (mut drained_ring, drained_overflow) = {
            let overflow = self.overflow_queue.lock().unwrap();
            self.overflow_gate
                .fetch_or(OVERFLOW_ACTIVE, Ordering::AcqRel);
            let mut guard = OverflowLockGuard {
                gate: &self.overflow_gate,
                overflow,
            };
            while (self.overflow_gate.load(Ordering::Acquire) & FAST_SENDER_MASK) != 0 {
                thread::yield_now();
            }
            let mut drained_ring = Vec::new();
            while let Some(item) = self.ring_buffer.try_dequeue() {
                drained_ring.push(item);
            }
            let drained_overflow = std::mem::take(&mut *guard.overflow);
            self.overflow_count.store(0, Ordering::Release);
            (drained_ring, drained_overflow)
        };
        drained_ring.extend(drained_overflow);
        drained_ring
    }
}

#[test]
fn mpmc_overflow_gate_forbids_fifo_inversion_across_ring_and_overflow() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        // Pre-fill ring(cap=1) with 1, then Producer A sends 2 (must enter
        // overflow) and signals Producer B via an atomic handoff to send 3,
        // while Consumer pops 1 concurrently. Because 2 completed before 3
        // started, every interleaving must deliver [1, 2, 3] in exact order.
        let ch = Arc::new(ModelUnifiedChannel::new(1, 4));
        assert!(ch.try_send(1usize).is_ok());

        let handoff = Arc::new(AtomicBool::new(false));

        let ch_a = Arc::clone(&ch);
        let h_a = Arc::clone(&handoff);
        let t_a = thread::spawn(move || {
            assert!(ch_a.try_send(2).is_ok());
            h_a.store(true, Ordering::Release);
        });

        let ch_b = Arc::clone(&ch);
        let h_b = Arc::clone(&handoff);
        let t_b = thread::spawn(move || {
            if h_b.load(Ordering::Acquire) {
                assert!(ch_b.try_send(3).is_ok());
                true
            } else {
                false
            }
        });

        // Concurrently dequeue 1 while A/B race across ring and overflow.
        let first = ch.recv();
        assert_eq!(first, Some(1));

        t_a.join().unwrap();
        let b_sent = t_b.join().unwrap();
        if !b_sent {
            assert!(ch.try_send(3).is_ok());
        }

        let second = ch.recv();
        let third = ch.recv();
        assert_eq!(
            (first, second, third),
            (Some(1), Some(2), Some(3)),
            "FIFO order violated across ring/overflow transition"
        );
        assert_eq!(ch.recv(), None);
        assert_eq!(ch.overflow_gate.load(Ordering::Acquire), 0);
    });
}

#[test]
fn recv_never_reports_false_empty_while_concurrent_drain_moves_overflow_to_ring() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        // Set up ring = [1], overflow = [2], then pop 1 WITHOUT draining so
        // ring = [], overflow = [2], OVERFLOW_ACTIVE = 1. Now T1 calls
        // try_send(3) (which drains 2 into ring and clears OVERFLOW_ACTIVE
        // once ring holds [2, 3]), while T2 calls recv(). Because 2 was
        // present throughout T2's recv(), T2 must NEVER return None.
        let ch = Arc::new(ModelUnifiedChannel::new(2, 4));
        assert!(ch.try_send(1usize).is_ok());
        assert!(ch.try_send(2usize).is_ok());
        assert!(ch.try_send(3usize).is_ok()); // goes to overflow
        // Drain ring items 1 and 2 directly so ring is empty while overflow holds [3].
        assert_eq!(ch.ring_buffer.try_dequeue(), Some(1));
        assert_eq!(ch.ring_buffer.try_dequeue(), Some(2));
        assert_ne!(
            ch.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE,
            0
        );

        let ch_prod = Arc::clone(&ch);
        let t_prod = thread::spawn(move || {
            assert!(ch_prod.try_send(4).is_ok());
        });

        let got = ch.recv();
        assert_eq!(
            got,
            Some(3),
            "recv must never return None or overtake 3 while 3 is drained into ring"
        );

        t_prod.join().unwrap();
        assert_eq!(ch.recv(), Some(4));
        assert_eq!(ch.recv(), None);
        assert_eq!(ch.overflow_gate.load(Ordering::Acquire), 0);
    });
}

#[test]
fn try_send_racing_close_and_drain_accounts_for_all_items_and_clears_gate() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        // Pre-populate ring(1) + overflow(1) = [1, 2], then race Producer
        // calling try_send(3) against Receiver dropping (`close_and_drain`).
        let ch = Arc::new(ModelUnifiedChannel::new(1, 4));
        assert!(ch.try_send(1usize).is_ok());
        assert!(ch.try_send(2usize).is_ok());

        let ch_prod = Arc::clone(&ch);
        let t_prod = thread::spawn(move || ch_prod.try_send(3));

        let mut accounted = ch.close_and_drain();
        let send_res = t_prod.join().unwrap();
        match send_res {
            Ok(()) => {
                // Any fast-path send that succeeded must have serialized before
                // `close_and_drain` drained the ring; nothing may remain
                // stranded after `close_and_drain` returns.
            }
            Err(rejected) => accounted.push(rejected),
        }

        assert_eq!(
            ch.recv(),
            None,
            "no item may remain stranded in ring/overflow after close_and_drain"
        );
        accounted.sort_unstable();
        assert_eq!(accounted, vec![1, 2, 3]);
        assert_eq!(ch.overflow_gate.load(Ordering::Acquire), 0);
        assert_eq!(ch.overflow_count.load(Ordering::Acquire), 0);
    });
}

#[test]
fn non_pooling_try_send_racing_close_and_drain_leaves_zero_stranded_items() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(3);
    builder.check(|| {
        // Bounded-only channel (`max_pool_size == 0`) with 1 free slot: race
        // fast-path `try_send(2)` against final receiver `close_and_drain()`.
        let ch = Arc::new(ModelUnifiedChannel::new(2, 0));
        assert!(ch.try_send(1usize).is_ok());

        let ch_prod = Arc::clone(&ch);
        let t_prod = thread::spawn(move || ch_prod.try_send(2));

        let mut accounted = ch.close_and_drain();
        if let Err(rejected) = t_prod.join().unwrap() {
            accounted.push(rejected);
        }

        assert_eq!(
            ch.recv(),
            None,
            "bounded non-pooling channel must not strand items after close_and_drain"
        );
        accounted.sort_unstable();
        assert_eq!(accounted, vec![1, 2]);
        assert_eq!(ch.overflow_gate.load(Ordering::Acquire), 0);
        assert_eq!(ch.overflow_count.load(Ordering::Acquire), 0);
    });
}
