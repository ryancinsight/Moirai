//! Shared waiter-queue state machine for the async sync primitives.
//!
//! `Notify`, `Semaphore`, `Mutex`, `Condvar`, `mpsc`, and `RwLock` share the
//! same FIFO registration, grant hand-off, three-phase poll, and cancellation
//! grant-restoration mechanics. [`WaitQueue`] stores waiters in a single
//! generational `Vec` slab with an intrusive `u32` doubly-linked pending list
//! and a `u32` free list: O(1) register/grant/poll/deregister, zero
//! per-waiter heap allocation once warmed, `Waker` move (no clone) on grant,
//! and 32-bit slot generations packed into `u64` tokens to reject stale IDs.

use core::mem;
use std::task::Waker;

const NONE: u32 = u32::MAX;

/// FIFO waiter queue generic over the grant payload `G`.
pub(crate) struct WaitQueue<G> {
    slots: Vec<Slot<G>>,
    pending_head: u32,
    pending_tail: u32,
    free_head: u32,
    active_len: u32,
    pending_len: u32,
}

enum Slot<G> {
    /// `(generation, next_free)`
    Vacant(u32, u32),
    /// `(generation, prev, next, waker)`
    Pending(u32, u32, u32, Waker),
    /// `(generation, payload)`
    Granted(u32, G),
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(core::mem::size_of::<WaitQueue<()>>() == 48);
    assert!(core::mem::size_of::<Slot<()>>() == 32);
};

/// Outcome of polling a registered waiter.
pub(crate) enum WaiterPoll<G> {
    /// The waiter had been granted; its slot has been recycled.
    Granted(G),
    /// Still pending; the stored waker has been refreshed if changed.
    Pending,
    /// The registration is gone (absent or stale generation).
    NotRegistered,
}

#[inline]
fn encode_id(index: u32, generation: u32) -> u64 {
    (u64::from(generation) << 32) | u64::from(index)
}

#[inline]
fn decode_id(id: u64) -> (u32, u32) {
    let idx = u32::try_from(id & u64::from(u32::MAX)).expect("masked to u32");
    (idx, u32::try_from(id >> 32).expect("shifted to u32"))
}

#[inline]
fn as_index(index: u32) -> usize {
    usize::try_from(index).expect("u32 index fits in usize")
}

impl<G> WaitQueue<G> {
    pub(crate) const fn new() -> Self {
        Self {
            slots: Vec::new(),
            pending_head: NONE,
            pending_tail: NONE,
            free_head: NONE,
            active_len: 0,
            pending_len: 0,
        }
    }

    /// `true` when no waiter (pending or granted) is registered.
    pub(crate) fn is_empty(&self) -> bool {
        self.active_len == 0
    }

    /// Register a fresh pending waiter at the FIFO tail, returning its token.
    pub(crate) fn register(&mut self, waker: Waker) -> u64 {
        let prev = self.pending_tail;
        let (idx_u32, generation) = if self.free_head != NONE {
            let idx_u32 = self.free_head;
            let slot = &mut self.slots[as_index(idx_u32)];
            let Slot::Vacant(generation, next_free) = *slot else {
                unreachable!("free_head must reference a Vacant slot");
            };
            self.free_head = next_free;
            *slot = Slot::Pending(generation, prev, NONE, waker);
            (idx_u32, generation)
        } else {
            let idx_u32 = u32::try_from(self.slots.len()).expect("wait queue capacity exhausted");
            assert!(idx_u32 != NONE, "wait queue capacity exhausted");
            self.slots.push(Slot::Pending(0, prev, NONE, waker));
            (idx_u32, 0)
        };
        if prev != NONE {
            self.set_link(prev, false, idx_u32);
        } else {
            self.pending_head = idx_u32;
        }
        self.pending_tail = idx_u32;
        self.active_len += 1;
        self.pending_len += 1;
        encode_id(idx_u32, generation)
    }

    /// Grant `payload` to the oldest pending waiter, moving its waker out.
    pub(crate) fn grant_oldest(&mut self, payload: G) -> Option<Waker> {
        let idx_u32 = self.pending_head;
        if idx_u32 == NONE {
            return None;
        }
        let slot = &mut self.slots[as_index(idx_u32)];
        let Slot::Pending(generation, ..) = *slot else {
            unreachable!("pending_head must reference a Pending slot");
        };
        let Slot::Pending(_, _, next, waker) =
            mem::replace(slot, Slot::Granted(generation, payload))
        else {
            unreachable!("pending_head must reference a Pending slot");
        };
        self.pending_head = next;
        if next != NONE {
            self.set_link(next, true, NONE);
        } else {
            self.pending_tail = NONE;
        }
        self.pending_len -= 1;
        Some(waker)
    }

    /// Grant a clone of `payload` to every pending waiter, moving wakers out.
    pub(crate) fn grant_all(&mut self, payload: G) -> Vec<Waker>
    where
        G: Clone,
    {
        let mut wakers = Vec::with_capacity(as_index(self.pending_len));
        while self.pending_head != NONE {
            // Clone before mutating links so a panicking `G::clone` leaves queue intact.
            if let Some(waker) = self.grant_oldest(payload.clone()) {
                wakers.push(waker);
            }
        }
        wakers
    }

    /// Poll a registered waiter: consume its grant or refresh its waker.
    pub(crate) fn poll_waiter(&mut self, id: u64, waker: &Waker) -> WaiterPoll<G> {
        let (idx_u32, expected) = decode_id(id);
        match self.slots.get_mut(as_index(idx_u32)) {
            Some(Slot::Pending(generation, _, _, stored)) if *generation == expected => {
                if !stored.will_wake(waker) {
                    *stored = waker.clone();
                }
                return WaiterPoll::Pending;
            }
            Some(Slot::Granted(generation, _)) if *generation == expected => {}
            _ => return WaiterPoll::NotRegistered,
        }
        let Slot::Granted(_, payload) = self.release_slot(idx_u32, expected) else {
            unreachable!("slot verified Granted above");
        };
        WaiterPoll::Granted(payload)
    }

    /// Remove a waiter, returning any unconsumed grant payload.
    pub(crate) fn deregister(&mut self, id: u64) -> Option<G> {
        let (idx_u32, expected) = decode_id(id);
        let (prev, next, is_granted) = match self.slots.get(as_index(idx_u32)) {
            Some(Slot::Pending(generation, prev, next, _)) if *generation == expected => {
                (*prev, *next, false)
            }
            Some(Slot::Granted(generation, _)) if *generation == expected => (NONE, NONE, true),
            _ => return None,
        };
        if !is_granted {
            if prev != NONE {
                self.set_link(prev, false, next);
            } else {
                self.pending_head = next;
            }
            if next != NONE {
                self.set_link(next, true, prev);
            } else {
                self.pending_tail = prev;
            }
            self.pending_len -= 1;
        }
        match self.release_slot(idx_u32, expected) {
            Slot::Granted(_, payload) => Some(payload),
            Slot::Pending(..) => None,
            Slot::Vacant(..) => unreachable!("slot verified occupied above"),
        }
    }

    fn set_link(&mut self, idx: u32, is_prev: bool, value: u32) {
        let Slot::Pending(_, prev, next, _) = &mut self.slots[as_index(idx)] else {
            unreachable!("pending link must reference a Pending slot");
        };
        if is_prev {
            *prev = value;
        } else {
            *next = value;
        }
    }

    fn release_slot(&mut self, idx_u32: u32, generation: u32) -> Slot<G> {
        let next_free = self.free_head;
        let old = mem::replace(
            &mut self.slots[as_index(idx_u32)],
            Slot::Vacant(generation.wrapping_add(1), next_free),
        );
        self.free_head = idx_u32;
        self.active_len -= 1;
        old
    }
}

#[cfg(test)]
mod tests {
    use super::{NONE, WaitQueue, WaiterPoll};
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
        assert_eq!(
            (queue.pending_len, queue.pending_head, queue.pending_tail),
            (0, NONE, NONE)
        );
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
        assert_eq!(
            (queue.pending_len, queue.pending_head, queue.pending_tail),
            (0, NONE, NONE)
        );
    }

    #[test]
    fn stale_id_after_slot_reuse_is_rejected() {
        let mut queue: WaitQueue<()> = WaitQueue::new();
        let stale = queue.register(noop_waker());
        assert_eq!(queue.deregister(stale), None);
        let live = queue.register(noop_waker());
        assert_ne!(stale, live);
        assert!(matches!(
            queue.poll_waiter(stale, &noop_waker()),
            WaiterPoll::NotRegistered
        ));
        assert_eq!(queue.deregister(stale), None);
        assert!(matches!(
            queue.poll_waiter(live, &noop_waker()),
            WaiterPoll::Pending
        ));
    }

    #[test]
    fn deregister_head_middle_tail_preserves_fifo_order() {
        let order = Arc::new(Mutex::new(Vec::new()));
        let mut queue = WaitQueue::new();
        let ids: Vec<u64> = (0..5)
            .map(|i| queue.register(ordered_waker(i, &order)))
            .collect();
        for i in [0, 2, 4] {
            assert_eq!(queue.deregister(ids[i]), None);
        }
        queue.grant_oldest(1_u8).expect("id 1").wake_by_ref();
        queue.grant_oldest(3_u8).expect("id 3").wake_by_ref();
        assert!(queue.grant_oldest(9_u8).is_none());
        assert_eq!(
            *order.lock().expect("wake-order lock must remain available"),
            vec![1, 3]
        );
    }

    #[test]
    fn grant_moves_waker_without_cloning() {
        let wake = Arc::new(OrderedWake {
            id: 42,
            order: Arc::new(Mutex::new(Vec::new())),
        });
        let mut queue = WaitQueue::new();
        let _id = queue.register(Waker::from(Arc::clone(&wake)));
        assert_eq!(Arc::strong_count(&wake), 2);
        let granted = queue.grant_oldest(1_u8).expect("waiter must be granted");
        assert_eq!(Arc::strong_count(&wake), 2);
        drop(granted);
        assert_eq!(Arc::strong_count(&wake), 1);
    }

    #[test]
    fn cancel_churn_reuses_slots_without_unbounded_growth() {
        let mut queue: WaitQueue<()> = WaitQueue::new();
        let live = queue.register(noop_waker());
        for _ in 0..100 {
            let transient = queue.register(noop_waker());
            assert_eq!(queue.deregister(transient), None);
        }
        assert!(queue.slots.len() <= 2 && queue.pending_len == 1);
        assert_eq!(queue.deregister(live), None);
        assert!(queue.is_empty());
    }
}
