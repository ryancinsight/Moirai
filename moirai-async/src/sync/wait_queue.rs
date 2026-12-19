//! Shared waiter-queue state machine for the async sync primitives.
//!
//! `Notify`, `Semaphore`, and `RwLock` (read and write queues) all require the
//! same mechanics: FIFO-ordered waiter registration keyed by a monotonic id,
//! grant hand-off to the oldest pending waiter (or a batch), a three-phase
//! poll (granted-check → primitive-specific admission → register), and
//! grant restoration when a granted-but-unconsumed future is cancelled.
//! [`WaitQueue`] owns those mechanics once; each primitive keeps only its
//! admission predicate (permit counter, reader/writer state, notify flag) and
//! its grant-restoration policy in its own `poll`/`Drop` bodies.
//!
//! The queue is keyed by a monotonic `u64` id (a `BTreeMap` rather than a
//! linear `VecDeque`) so per-waiter `poll`/drop lookups and removals are
//! O(log n) instead of O(n) — the primitive's state lock is held for less
//! time per operation under contention. Monotonic ids keep in-order iteration
//! FIFO, so grants go to the oldest waiter first.
//!
//! Grant semantics (verified by the pre-consolidation sync-primitive tests,
//! which pass unmodified against this implementation):
//! - a grant marks the entry with its payload and leaves it in the queue; the
//!   entry is removed when the waiter consumes it ([`WaitQueue::poll_waiter`]
//!   returning [`WaiterPoll::Granted`]) or is cancelled
//!   ([`WaitQueue::deregister`]);
//! - [`WaitQueue::deregister`] returns the unconsumed grant payload so the caller
//!   can restore it (re-grant a permit, release a lock) instead of losing it;
//! - [`WaitQueue::grant_all`] marks every pending waiter, returning their wakers,
//!   for batch admission (reader batches, `notify_waiters`).

use std::collections::{BTreeMap, VecDeque};
use std::task::Waker;

/// FIFO waiter queue generic over the grant payload `G`.
///
/// `G` carries whatever the granting side must hand to the waiter (e.g. a
/// notification kind); use `()` when the grant itself is the only signal.
///
/// # Implementation notes
///
/// Waiters are stored in a `BTreeMap` keyed by a monotonic id so that
/// per-waiter lookup, poll, and cancellation are O(log n).  A separate
/// `VecDeque<u64>` keeps the ids of *pending* waiters in FIFO order, which
/// lets `grant_oldest` run in amortized O(1) instead of scanning every waiter.
/// Ids of cancelled waiters are left in the pending queue and skipped lazily
/// when they reach the front; this avoids an O(n) removal cost on the
/// cancellation hot path. Whenever `waiters` drains empty, `pending` is
/// cleared in O(1) so stale cancelled ids cannot accumulate across idle
/// cycles (`waiters.is_empty() => pending.is_empty()`).
pub(crate) struct WaitQueue<G> {
    waiters: BTreeMap<u64, WaitEntry<G>>,
    /// Ids of waiters that are still pending, in registration order.
    pending: VecDeque<u64>,
    next_id: u64,
}

struct WaitEntry<G> {
    waker: Waker,
    /// `Some(payload)` once the entry has been granted; `None` while pending.
    granted: Option<G>,
}

/// Outcome of polling a registered waiter.
pub(crate) enum WaiterPoll<G> {
    /// The waiter had been granted; its entry has been removed and the grant
    /// payload is returned for consumption.
    Granted(G),
    /// Still pending; the stored waker has been refreshed.
    Pending,
    /// The registration is gone (id absent); the caller retries its admission
    /// predicate and re-registers.
    NotRegistered,
}

impl<G> WaitQueue<G> {
    pub(crate) const fn new() -> Self {
        Self {
            waiters: BTreeMap::new(),
            pending: VecDeque::new(),
            next_id: 0,
        }
    }

    /// `true` when no waiter (pending or granted) is registered.
    pub(crate) fn is_empty(&self) -> bool {
        self.waiters.is_empty()
    }

    /// Register a fresh pending waiter, returning its id.
    pub(crate) fn register(&mut self, waker: Waker) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.waiters.insert(
            id,
            WaitEntry {
                waker,
                granted: None,
            },
        );
        self.pending.push_back(id);
        id
    }

    /// Grant `payload` to the oldest pending waiter and return its waker to
    /// wake. Returns `None` (dropping `payload`) if no waiter is pending, in
    /// which case the caller applies its no-waiter policy (store a permit,
    /// bump an availability counter, ...).
    pub(crate) fn grant_oldest(&mut self, payload: G) -> Option<Waker> {
        while let Some(&id) = self.pending.front() {
            match self.waiters.get_mut(&id) {
                Some(entry) if entry.granted.is_none() => {
                    entry.granted = Some(payload);
                    self.pending.pop_front();
                    return Some(entry.waker.clone());
                }
                _ => {
                    self.pending.pop_front();
                }
            }
        }
        None
    }

    /// Grant a clone of `payload` to every pending waiter, returning their
    /// wakers. The returned length is the number of waiters granted.
    pub(crate) fn grant_all(&mut self, payload: G) -> Vec<Waker>
    where
        G: Clone,
    {
        let mut wakers = Vec::with_capacity(self.pending.len());
        for id in self.pending.drain(..) {
            if let Some(entry) = self.waiters.get_mut(&id)
                && entry.granted.is_none()
            {
                entry.granted = Some(payload.clone());
                wakers.push(entry.waker.clone());
            }
        }
        wakers
    }

    /// Poll a registered waiter: consume its grant if present (removing the
    /// entry), otherwise refresh its waker.
    pub(crate) fn poll_waiter(&mut self, id: u64, waker: &Waker) -> WaiterPoll<G> {
        let Some(entry) = self.waiters.get_mut(&id) else {
            return WaiterPoll::NotRegistered;
        };
        if entry.granted.is_none() {
            // A task repolled for an unrelated reason arrives with its own
            // waker again; replacing it would clone (and, for a task waker,
            // allocate) on every poll for no change. `will_wake` skips the
            // store when the stored waker already wakes the same task.
            if !entry.waker.will_wake(waker) {
                entry.waker = waker.clone();
            }
            return WaiterPoll::Pending;
        }
        let entry = self
            .waiters
            .remove(&id)
            .expect("invariant: entry present, checked above");
        if self.waiters.is_empty() {
            self.pending.clear();
        }
        WaiterPoll::Granted(
            entry
                .granted
                .expect("invariant: grant present, checked above"),
        )
    }

    /// Remove a waiter (cancellation or post-acquire cleanup). Returns the
    /// unconsumed grant payload if the entry had been granted, so the caller
    /// can restore it; `None` if the entry was pending or absent.
    pub(crate) fn deregister(&mut self, id: u64) -> Option<G> {
        let granted = self.waiters.remove(&id).and_then(|entry| entry.granted);
        if self.waiters.is_empty() {
            self.pending.clear();
        }
        granted
    }
}

#[cfg(test)]
mod tests {
    use super::{WaitQueue, WaiterPoll};
    use std::{
        sync::{Arc, Mutex},
        task::{Wake, Waker},
    };

    struct OrderedWake {
        id: usize,
        order: Arc<Mutex<Vec<usize>>>,
    }

    impl Wake for OrderedWake {
        fn wake(self: Arc<Self>) {
            self.order
                .lock()
                .expect("wake-order lock must remain available")
                .push(self.id);
        }

        fn wake_by_ref(self: &Arc<Self>) {
            self.order
                .lock()
                .expect("wake-order lock must remain available")
                .push(self.id);
        }
    }

    fn noop_waker() -> Waker {
        Waker::noop().clone()
    }

    fn ordered_waker(id: usize, order: &Arc<Mutex<Vec<usize>>>) -> Waker {
        Waker::from(Arc::new(OrderedWake {
            id,
            order: Arc::clone(order),
        }))
    }

    #[test]
    fn cancelled_head_does_not_block_fifo_grant() {
        let mut queue = WaitQueue::new();
        let cancelled = queue.register(noop_waker());
        let active = queue.register(noop_waker());

        assert_eq!(queue.deregister(cancelled), None);
        assert!(queue.grant_oldest(17_u8).is_some());
        assert!(matches!(
            queue.poll_waiter(active, &noop_waker()),
            WaiterPoll::Granted(17)
        ));
        assert!(queue.is_empty());
    }

    #[test]
    fn grant_all_preserves_every_pending_payload() {
        let mut queue = WaitQueue::new();
        let first = queue.register(noop_waker());
        let second = queue.register(noop_waker());

        assert_eq!(queue.grant_all(29_u8).len(), 2);
        assert!(matches!(
            queue.poll_waiter(first, &noop_waker()),
            WaiterPoll::Granted(29)
        ));
        assert!(matches!(
            queue.poll_waiter(second, &noop_waker()),
            WaiterPoll::Granted(29)
        ));
        assert!(queue.is_empty());
    }

    #[test]
    fn grant_all_skips_cancelled_ids_and_preserves_wake_order() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut queue = WaitQueue::new();
        let first = queue.register(ordered_waker(1, &order));
        let cancelled = queue.register(ordered_waker(2, &order));
        let third = queue.register(ordered_waker(3, &order));

        assert_eq!(queue.deregister(cancelled), None);
        for waker in queue.grant_all(31_u8) {
            waker.wake();
        }

        assert_eq!(
            *order.lock().expect("wake-order lock must remain available"),
            vec![1, 3]
        );
        assert!(matches!(
            queue.poll_waiter(first, &noop_waker()),
            WaiterPoll::Granted(31)
        ));
        assert!(matches!(
            queue.poll_waiter(cancelled, &noop_waker()),
            WaiterPoll::NotRegistered
        ));
        assert!(matches!(
            queue.poll_waiter(third, &noop_waker()),
            WaiterPoll::Granted(31)
        ));
        assert!(queue.is_empty());
    }

    #[test]
    fn deregister_draining_last_waiter_clears_pending_queue() {
        let mut queue: WaitQueue<()> = WaitQueue::new();
        let id = queue.register(noop_waker());
        assert_eq!(queue.deregister(id), None);
        assert!(queue.is_empty());
        assert!(queue.pending.is_empty());
    }

    #[test]
    fn consuming_last_grant_behind_cancelled_waiter_clears_pending_queue() {
        let mut queue = WaitQueue::new();
        let granted = queue.register(noop_waker());
        assert!(queue.grant_oldest(7_u8).is_some());
        let cancelled = queue.register(noop_waker());
        assert_eq!(queue.deregister(cancelled), None);
        assert!(matches!(
            queue.poll_waiter(granted, &noop_waker()),
            WaiterPoll::Granted(7)
        ));
        assert!(queue.is_empty());
        assert!(queue.pending.is_empty());
    }
}
