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
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::task::Waker;

/// Acquire `mutex`, recovering the inner guard when a previous holder panicked
/// (for example, a user `Waker::clone` or `Waker::drop` unwinding inside the
/// lock).
///
/// Every sync primitive in `crate::sync` mutates waiter-queue state only
/// through panic-safe transitions (or closes the channel on unwind in `Watch`),
/// so all operations — including `Future::drop` cleanup paths — must recover
/// rather than skipping cleanup or propagating a poison panic.
#[inline]
pub(crate) fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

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

/// Outcome of deregistering a waiter with optional grant forwarding.
pub(crate) enum DeregisterOutcome<G> {
    /// The waiter held no unconsumed grant.
    NoGrant,
    /// Its grant was forwarded to the oldest pending waiter, whose waker must be woken outside the lock.
    Forwarded(Waker),
    /// It held a grant that was not forwarded (no pending waiter or predicate rejected it).
    Unforwarded(G),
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

    /// Remove a waiter and forward its unconsumed grant to the oldest pending
    /// waiter when `should_forward` accepts it.
    pub(crate) fn deregister_and_forward_if(
        &mut self,
        id: u64,
        should_forward: impl FnOnce(&G) -> bool,
    ) -> DeregisterOutcome<G> {
        let Some(grant) = self.deregister(id) else {
            return DeregisterOutcome::NoGrant;
        };
        if should_forward(&grant) && self.pending_head != NONE {
            let waker = self
                .grant_oldest(grant)
                .expect("pending_head != NONE guarantees a pending waiter");
            DeregisterOutcome::Forwarded(waker)
        } else {
            DeregisterOutcome::Unforwarded(grant)
        }
    }

    /// Remove a waiter and unconditionally forward any unconsumed grant to the
    /// oldest pending waiter.
    pub(crate) fn deregister_and_forward(&mut self, id: u64) -> DeregisterOutcome<G> {
        self.deregister_and_forward_if(id, |_| true)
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
pub(super) fn counting_waker() -> (
    std::sync::Arc<std::sync::atomic::AtomicUsize>,
    std::task::Waker,
) {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    struct Count(Arc<AtomicUsize>);
    impl std::task::Wake for Count {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }
    let wakes = Arc::new(AtomicUsize::new(0));
    let waker = std::task::Waker::from(Arc::new(Count(Arc::clone(&wakes))));
    (wakes, waker)
}

#[cfg(test)]
pub(super) fn panicking_clone_waker() -> std::task::Waker {
    use std::task::{RawWaker, RawWakerVTable};

    fn clone(_: *const ()) -> RawWaker {
        panic!("injected waker clone panic");
    }
    fn wake(_: *const ()) {}
    fn wake_by_ref(_: *const ()) {}
    fn drop_waker(_: *const ()) {}

    static VTABLE: RawWakerVTable = RawWakerVTable::new(clone, wake, wake_by_ref, drop_waker);
    // SAFETY: `VTABLE` is a `'static` vtable whose null data pointer is never
    // dereferenced; `wake`, `wake_by_ref`, and `drop` are no-ops, and `clone`
    // unwinds without leaking resources.
    unsafe { Waker::from_raw(RawWaker::new(std::ptr::null(), &VTABLE)) }
}

#[cfg(test)]
mod tests;
