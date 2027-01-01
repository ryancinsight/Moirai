//! Loom model of `LockFreeQueue`'s sequence-number protocol (Vyukov MPMC ring).
//!
//! The production ring (`src/queue/ring.rs`) keeps one sequence word per slot.
//! A producer wins the `tail` CAS, writes the payload and publishes it with a
//! Release store of `pos + 1`. A consumer acquires that sequence, wins the
//! `head` CAS (Release), moves the payload out and reopens the slot with a
//! Release store of `pos + ring_len`. `holds_capacity` acquires `head` to
//! bound occupancy by the requested capacity, which may be smaller than the
//! ring. This model keeps exactly those orderings, with payloads in loom
//! `UnsafeCell`s so any unsynchronized payload access fails the model, and
//! checks that every item is delivered exactly once.
//!
//! Spin waits call `loom::thread::yield_now` so loom can schedule the thread
//! they wait on. Each scenario is searched exhaustively (no preemption bound).
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo nextest run -p moirai-utils --test loom_mpmc_queue --release`

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicUsize, Ordering};
use loom::thread;
use std::cmp::Ordering as CmpOrdering;

struct Slot {
    sequence: AtomicUsize,
    data: UnsafeCell<usize>,
}

/// Mirror of `LockFreeQueue` with the production atomic orderings.
struct Ring {
    slots: Vec<Slot>,
    mask: usize,
    ring_len: usize,
    capacity: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
}

impl Ring {
    fn with_capacity(capacity: usize) -> Self {
        let ring_len = capacity.next_power_of_two().max(2);
        Self {
            slots: (0..ring_len)
                .map(|i| Slot {
                    sequence: AtomicUsize::new(i),
                    data: UnsafeCell::new(0),
                })
                .collect(),
            mask: ring_len - 1,
            ring_len,
            capacity,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    fn holds_capacity(&self, pos: usize) -> bool {
        let queued = pos.wrapping_sub(self.head.load(Ordering::Acquire));
        (self.capacity..=self.ring_len).contains(&queued)
    }

    fn try_enqueue(&self, item: usize) -> Result<(), usize> {
        let mut pos = self.tail.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & self.mask];
            let seq = slot.sequence.load(Ordering::Acquire);
            match (seq.wrapping_sub(pos) as isize).cmp(&0) {
                CmpOrdering::Equal => {
                    if self.capacity != self.ring_len && self.holds_capacity(pos) {
                        return Err(item);
                    }
                    match self.tail.compare_exchange_weak(
                        pos,
                        pos.wrapping_add(1),
                        Ordering::Release,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            // SAFETY: the tail CAS grants this producer the
                            // slot's generation, as in production.
                            slot.data.with_mut(|data| unsafe { *data = item });
                            slot.sequence.store(pos.wrapping_add(1), Ordering::Release);
                            return Ok(());
                        }
                        Err(actual) => pos = actual,
                    }
                }
                CmpOrdering::Less => {
                    if self.holds_capacity(pos) {
                        return Err(item);
                    }
                    // A claimed slot is not reopened yet: let its consumer run.
                    thread::yield_now();
                    pos = self.tail.load(Ordering::Relaxed);
                }
                CmpOrdering::Greater => pos = self.tail.load(Ordering::Relaxed),
            }
        }
    }

    fn try_dequeue(&self) -> Option<usize> {
        let mut pos = self.head.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & self.mask];
            let seq = slot.sequence.load(Ordering::Acquire);
            match (seq.wrapping_sub(pos.wrapping_add(1)) as isize).cmp(&0) {
                CmpOrdering::Equal => {
                    match self.head.compare_exchange_weak(
                        pos,
                        pos.wrapping_add(1),
                        Ordering::Release,
                        Ordering::Relaxed,
                    ) {
                        Ok(_) => {
                            // SAFETY: the head CAS grants this consumer the
                            // published payload, as in production.
                            let item = slot.data.with(|data| unsafe { *data });
                            slot.sequence
                                .store(pos.wrapping_add(self.ring_len), Ordering::Release);
                            return Some(item);
                        }
                        Err(actual) => pos = actual,
                    }
                }
                CmpOrdering::Less => return None,
                CmpOrdering::Greater => pos = self.head.load(Ordering::Relaxed),
            }
        }
    }

    fn enqueue(&self, mut item: usize) {
        loop {
            match self.try_enqueue(item) {
                Ok(()) => return,
                Err(returned) => {
                    item = returned;
                    thread::yield_now();
                }
            }
        }
    }

    fn dequeue(&self) -> usize {
        loop {
            if let Some(item) = self.try_dequeue() {
                return item;
            }
            thread::yield_now();
        }
    }

    fn len(&self) -> usize {
        loop {
            let tail = self.tail.load(Ordering::Acquire);
            let head = self.head.load(Ordering::Acquire);
            if self.tail.load(Ordering::Relaxed) == tail {
                return tail.wrapping_sub(head).min(self.capacity);
            }
            thread::yield_now();
        }
    }
}

fn bounded() -> loom::model::Builder {
    // The full interleaving space of these scenarios is small enough to
    // search without a preemption bound.
    loom::model::Builder::new()
}

/// Two producers race the tail CAS; the consumer sees both payloads once.
#[test]
fn loom_mpmc_two_producers_deliver_each_item_once() {
    bounded().check(|| {
        let ring = Arc::new(Ring::with_capacity(2));
        let producers: Vec<_> = [1usize, 2]
            .into_iter()
            .map(|item| {
                let ring = Arc::clone(&ring);
                thread::spawn(move || ring.enqueue(item))
            })
            .collect();
        let mut seen = [ring.dequeue(), ring.dequeue()];
        for producer in producers {
            producer.join().expect("producer");
        }
        seen.sort_unstable();
        assert_eq!(seen, [1, 2]);
        assert_eq!(ring.try_dequeue(), None);
    });
}

/// Capacity one on a two-slot ring: the producer waits for each reopen and
/// wraps the ring, and the consumer receives every item in order.
#[test]
fn loom_mpmc_capacity_one_wraps_in_order() {
    bounded().check(|| {
        let ring = Arc::new(Ring::with_capacity(1));
        let producer = {
            let ring = Arc::clone(&ring);
            thread::spawn(move || {
                for item in 1..=3 {
                    ring.enqueue(item);
                }
            })
        };
        let received = [ring.dequeue(), ring.dequeue(), ring.dequeue()];
        producer.join().expect("producer");
        assert_eq!(received, [1, 2, 3]);
    });
}

/// Two consumers race the head CAS; each claimed payload is read once.
#[test]
fn loom_mpmc_two_consumers_claim_distinct_items() {
    bounded().check(|| {
        let ring = Arc::new(Ring::with_capacity(2));
        ring.enqueue(10);
        ring.enqueue(20);
        let consumers: Vec<_> = (0..2)
            .map(|_| {
                let ring = Arc::clone(&ring);
                thread::spawn(move || ring.dequeue())
            })
            .collect();
        let mut seen: Vec<usize> = consumers
            .into_iter()
            .map(|consumer| consumer.join().expect("consumer"))
            .collect();
        seen.sort_unstable();
        assert_eq!(seen, [10, 20]);
    });
}

/// Capacity equal to the ring length (the production default shape): the
/// producer wraps a full ring, so its write must see the consumer's reopen.
#[test]
fn loom_mpmc_full_ring_wraps_through_reopen() {
    bounded().check(|| {
        let ring = Arc::new(Ring::with_capacity(2));
        let producer = {
            let ring = Arc::clone(&ring);
            thread::spawn(move || {
                for item in 1..=3 {
                    ring.enqueue(item);
                }
            })
        };
        let received = [ring.dequeue(), ring.dequeue(), ring.dequeue()];
        producer.join().expect("producer");
        assert_eq!(received, [1, 2, 3]);
    });
}

/// A concurrent reader calling `len()` while a single worker enqueues and
/// immediately dequeues one item at a time must never observe `len > 1` (or
/// underflow-wrapped `capacity`).
#[test]
fn loom_mpmc_len_never_overcounts_single_item_churn() {
    bounded().check(|| {
        let ring = Arc::new(Ring::with_capacity(2));
        let worker = {
            let ring = Arc::clone(&ring);
            thread::spawn(move || {
                for item in 1..=2 {
                    assert_eq!(ring.try_enqueue(item), Ok(()));
                    assert_eq!(ring.try_dequeue(), Some(item));
                }
            })
        };
        let len = ring.len();
        assert!(
            len <= 1,
            "queue with <= 1 item at a time reported len={len}"
        );
        worker.join().expect("worker");
    });
}
