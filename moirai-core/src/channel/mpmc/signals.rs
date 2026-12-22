//! The MPMC channel's element-type-free half: lock, condvars, close flag and
//! waiter counts.
//!
//! None of this state mentions `T`, so it lives in two non-generic structs —
//! [`MpmcLock`] (mutex and condvars) and [`MpmcWaiters`] (close flag and
//! waiter counts), split so the channel can place its deque next to the mutex
//! word — and every routine that touches only them, written against the
//! [`MpmcSignals`] view (handle counting and close fan-out, the condvar slow
//! paths, the notifier's lock-and-signal tail), compiles once
//! in this crate instead of once per element type in every caller. What stays
//! generic in [`MpmcChannel`](super::MpmcChannel) is the element traffic
//! itself: the ring's `try_enqueue`/`try_dequeue`, the unbounded deque's
//! push/pop, and the spin loops around them. The slow paths reach that
//! element traffic through a `&mut dyn FnMut() -> bool` attempt, an indirect
//! call paid only after the spin budget is spent and the thread is about to
//! park.
//!
//! The protocol is unchanged by the split; the comments on each routine name
//! the ordering each step relies on. `tests/loom_mpmc_waiter.rs` models the
//! bounded waiter/notifier pair.

use super::{MPMC_BLOCK_SPINS, MpmcControl, block::backoff_step};
use crate::channel::CHANNEL_STORE_LOAD_ORDER;
use moirai_utils::CacheAligned;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering, fence};
use std::sync::{Condvar, Mutex, MutexGuard};

/// Close flag and waiter counts of one MPMC channel: the lock-free half of
/// its signalling, read on every ring push and pop.
pub(super) struct MpmcWaiters {
    /// Channel-closed flag, isolated onto its own destructive-interference
    /// sector so slow-path mutex/condvar traffic never invalidates the bounded
    /// lock-free fast path's `Acquire` load.
    pub(super) closed: CacheAligned<AtomicBool>,
    /// Parked-sender count, isolated onto its own destructive-interference
    /// sector so producer/consumer Dekker loads and waiter updates never
    /// false-share with `closed` or `receiver_waiter_count`.
    pub(super) sender_waiter_count: CacheAligned<AtomicUsize>,
    /// Parked-receiver count, isolated onto its own destructive-interference
    /// sector so producer/consumer Dekker loads and waiter updates never
    /// false-share with `closed` or `sender_waiter_count`.
    pub(super) receiver_waiter_count: CacheAligned<AtomicUsize>,
}

const _: () = {
    use core::mem::{align_of, offset_of};
    use moirai_utils::DESTRUCTIVE_INTERFERENCE_SIZE;

    let sector = DESTRUCTIVE_INTERFERENCE_SIZE;
    assert!(align_of::<MpmcWaiters>() == sector);
    let closed = offset_of!(MpmcWaiters, closed) / sector;
    let sender = offset_of!(MpmcWaiters, sender_waiter_count) / sector;
    let receiver = offset_of!(MpmcWaiters, receiver_waiter_count) / sector;
    assert!(closed != sender && closed != receiver && sender != receiver);
};

/// The channel mutex and its two condvars: the blocking half of the
/// signalling. Not sector-aligned, so the channel can lay its unbounded deque
/// on the same line as the mutex word (see `MpmcChannel`).
pub(super) struct MpmcLock {
    /// The channel mutex. It guards [`MpmcControl`] and, on the unbounded
    /// path, the channel's item deque (see `MpmcChannel::lock_queue`).
    pub(super) mutex: Mutex<MpmcControl>,
    /// Signalled when a slot frees; parked senders wait here.
    pub(super) not_full: Condvar,
    /// Signalled when an item arrives or the channel closes; parked receivers
    /// wait here.
    pub(super) not_empty: Condvar,
}

/// A view of one channel's [`MpmcLock`] and [`MpmcWaiters`].
///
/// Two pointers passed by value: every routine on it is element-type-free, so
/// it compiles once in this crate whatever channels its callers instantiate.
#[derive(Clone, Copy)]
pub(super) struct MpmcSignals<'a> {
    pub(super) lock: &'a MpmcLock,
    pub(super) waiters: &'a MpmcWaiters,
}

/// How one park round of a bounded slow path ended.
pub(super) enum ParkRound {
    /// The attempt made under the lock succeeded.
    Done,
    /// The channel is closed; the caller reports `ChannelError::Closed`.
    Closed,
    /// The thread parked and was woken; the caller retries from the top.
    Woken,
}

impl MpmcWaiters {
    /// An open channel with no parked thread.
    pub(super) fn new() -> Self {
        Self {
            closed: CacheAligned::new(AtomicBool::new(false)),
            sender_waiter_count: CacheAligned::new(AtomicUsize::new(0)),
            receiver_waiter_count: CacheAligned::new(AtomicUsize::new(0)),
        }
    }
}

impl MpmcLock {
    /// Fresh lock for a channel with `capacity` and no handles yet.
    pub(super) fn new(capacity: Option<usize>) -> Self {
        Self {
            mutex: Mutex::new(MpmcControl {
                closed: false,
                capacity,
                sender_count: 0,
                receiver_count: 0,
            }),
            not_full: Condvar::new(),
            not_empty: Condvar::new(),
        }
    }
}

impl<'a> MpmcSignals<'a> {
    /// Take the channel mutex, recovering the state from a poisoned lock.
    #[inline]
    pub(super) fn lock(self) -> MutexGuard<'a, MpmcControl> {
        self.lock
            .mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The lock-free close flag.
    #[inline]
    pub(super) fn is_closed(self) -> bool {
        self.waiters.closed.0.load(Ordering::Acquire)
    }

    /// Record the first sender and receiver of a freshly built pair.
    pub(super) fn init_handles(self) {
        let mut control = self.lock();
        control.sender_count = 1;
        control.receiver_count = 1;
    }

    /// Count one more sender handle.
    pub(super) fn add_sender(self) {
        self.lock().sender_count += 1;
    }

    /// Count one more receiver handle.
    pub(super) fn add_receiver(self) {
        self.lock().receiver_count += 1;
    }

    /// Drop one sender handle; the last one closes the channel and wakes every
    /// parked receiver.
    pub(super) fn release_sender(self) {
        let mut control = self.lock();
        control.sender_count -= 1;
        if control.sender_count == 0 {
            control.closed = true;
            self.waiters.closed.0.store(true, Ordering::Release);
            self.lock.not_empty.notify_all();
        }
    }

    /// Drop one receiver handle; the last one closes the channel and wakes
    /// every parked sender.
    pub(super) fn release_receiver(self) {
        let mut control = self.lock();
        control.receiver_count -= 1;
        if control.receiver_count == 0 {
            control.closed = true;
            self.waiters.closed.0.store(true, Ordering::Release);
            self.lock.not_full.notify_all();
        }
    }

    /// Wake one parked receiver after a lock-free push.
    ///
    /// SeqCst, load-bearing: this is the notifier half of a store-buffer
    /// (Dekker) pair with [`Self::park_receiver_round`]'s registration. Here
    /// the queue write precedes the counter read; there the counter write
    /// precedes the queue read. If either side could reorder Store→Load, this
    /// side reads "no waiters" while that side reads "still empty", and a
    /// receiver parks forever on an item that is already queued. Acquire is
    /// insufficient — it orders Load→Load and Load→Store, never Store→Load.
    /// The queue is lock-free, so the channel mutex orders neither side. The
    /// waiter half gets that barrier from its `SeqCst` RMW; this half does not
    /// — `try_enqueue` ends in a plain release store and a `SeqCst` load is an
    /// ordinary `mov` on x86-64 — so the fence is explicit.
    ///
    /// The fence and the counter read are taken on every push, never gated on
    /// the ring having been empty: occupancy observed before the slot is
    /// published says nothing about occupancy when a receiver re-checks. A
    /// receiver can drain the items ahead of this push in that window, find
    /// this slot still unpublished, and park; skipping the notify then strands
    /// it, and a sender that fills the ring behind it parks on `not_full` too.
    /// `tests/loom_mpmc_waiter.rs` enumerates both interleavings
    /// (`notifier_without_the_store_load_barrier_loses_the_wakeup`,
    /// `occupancy_read_before_publish_loses_the_wakeup`).
    ///
    /// Inlined into each caller's fast path; only the lock-and-signal tail,
    /// reached when a receiver is parked, is an out-of-line shared call.
    #[inline]
    pub(super) fn wake_receiver_after_push(self) {
        fence(CHANNEL_STORE_LOAD_ORDER);
        if self
            .waiters
            .receiver_waiter_count
            .0
            .load(CHANNEL_STORE_LOAD_ORDER)
            > 0
        {
            self.notify_receiver_locked();
        }
    }

    /// Wake one parked sender after a successful pop.
    ///
    /// The mirror of [`Self::wake_receiver_after_push`], and the notifier half
    /// of the Dekker pair with [`Self::park_sender_round`]'s registration.
    #[inline]
    pub(super) fn wake_sender_after_pop(self) {
        fence(CHANNEL_STORE_LOAD_ORDER);
        if self
            .waiters
            .sender_waiter_count
            .0
            .load(CHANNEL_STORE_LOAD_ORDER)
            > 0
        {
            self.notify_sender_locked();
        }
    }

    /// Signal `not_empty` under the channel mutex.
    #[cold]
    #[inline(never)]
    fn notify_receiver_locked(self) {
        let _guard = self.lock();
        self.lock.not_empty.notify_one();
    }

    /// Signal `not_full` under the channel mutex.
    #[cold]
    #[inline(never)]
    fn notify_sender_locked(self) {
        let _guard = self.lock();
        self.lock.not_full.notify_one();
    }

    /// Wake one parked receiver after a push made under the channel mutex and
    /// already released (the unbounded path).
    #[inline]
    pub(super) fn notify_receiver_if_parked(self) {
        if self.waiters.receiver_waiter_count.0.load(Ordering::Acquire) > 0 {
            self.lock.not_empty.notify_one();
        }
    }

    /// Wake one parked sender after a pop made under the channel mutex and
    /// already released (the unbounded path).
    #[inline]
    pub(super) fn notify_sender_if_parked(self) {
        if self.waiters.sender_waiter_count.0.load(Ordering::Acquire) > 0 {
            self.lock.not_full.notify_one();
        }
    }

    /// One park round of the bounded send path, run once the spin budget is
    /// spent: lock, register as a waiter, retry `attempt` (the ring push)
    /// under the lock, and park on `not_full` if it still fails.
    ///
    /// `attempt` returns `true` once it has pushed the caller's value. It is
    /// called at most once per round, with the channel mutex held.
    pub(super) fn park_sender_round(self, attempt: &mut dyn FnMut() -> bool) -> ParkRound {
        let guard = self.lock();

        if self.is_closed() || guard.closed {
            return ParkRound::Closed;
        }

        // Register *before* the re-check, never after: the counter must be
        // visible to any receiver that frees a slot from here on, or that
        // receiver reads zero and skips the notify while this thread goes
        // on to park. SeqCst, load-bearing: this is the waiter half of the
        // Dekker pair described on `wake_sender_after_pop`. The explicit fence
        // is the Store→Load barrier separating the registration from the
        // `attempt` below: the C++/Rust memory model orders an SC fence
        // against the notifier's SC fence, but gives a bare SC
        // read-modify-write no such force over a later non-SC load. x86-64
        // supplies it in hardware; the fence makes the guarantee portable, and
        // it costs nothing on the hot path because this branch runs only after
        // the spin budget is spent.
        self.waiters
            .sender_waiter_count
            .0
            .fetch_add(1, CHANNEL_STORE_LOAD_ORDER);
        fence(CHANNEL_STORE_LOAD_ORDER);

        if attempt() {
            // No fence here: this push holds the channel mutex, and a
            // receiver registers (and re-checks the queue) under that
            // same mutex, so the mutex orders the two sides.
            //
            // Relaxed: deregistration. No happens-before edge is
            // needed — the counter only ever gates a `notify_one`, so
            // a receiver still reading the pre-decrement value takes
            // the mutex and signals a condvar nobody waits on. A
            // spurious notify is free; a missed one is a hang, and
            // only the increment above can be missed.
            self.waiters
                .sender_waiter_count
                .0
                .fetch_sub(1, Ordering::Relaxed);
            drop(guard);
            // Relaxed: unlike the fast path, this push happened while holding
            // the channel mutex, and a receiver registers (and re-checks the
            // queue) while holding that same mutex. Either it registered
            // before this thread took the lock — then its `fetch_add`
            // happens-before this load through the mutex and the load
            // observes it — or it takes the lock afterwards, and its own
            // re-check finds the item this thread just pushed. Neither branch
            // parks.
            if self.waiters.receiver_waiter_count.0.load(Ordering::Relaxed) > 0 {
                self.lock.not_empty.notify_one();
            }
            return ParkRound::Done;
        }

        let guard = self
            .lock
            .not_full
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Relaxed: deregistration, as above.
        self.waiters
            .sender_waiter_count
            .0
            .fetch_sub(1, Ordering::Relaxed);
        drop(guard);
        ParkRound::Woken
    }

    /// One park round of the bounded receive path, run once the spin budget
    /// is spent: lock, register as a waiter, retry `attempt` (the ring pop)
    /// under the lock, report a close, and park on `not_empty` otherwise.
    ///
    /// `attempt` returns `true` once it has popped an item into the caller's
    /// slot. It is called at most once per round, with the channel mutex held.
    pub(super) fn park_receiver_round(self, attempt: &mut dyn FnMut() -> bool) -> ParkRound {
        let guard = self.lock();

        // Register *before* the re-check below. The order was once inverted
        // here (re-check, then register) while the send path registered
        // first, and the asymmetry was a lost wakeup: a producer could push
        // and read `receiver_waiter_count == 0` between this thread's failed
        // pop and its `fetch_add`, skip the notify, and leave this thread
        // parked on a queue that already holds its item. Registering first
        // makes the producer's counter read and this thread's queue read a
        // Dekker pair that `SeqCst` closes.
        //
        // SeqCst, load-bearing: waiter half of the pair. The fence is the
        // Store→Load barrier before the `attempt` that follows (see
        // `park_sender_round` for why the registration alone is not one).
        self.waiters
            .receiver_waiter_count
            .0
            .fetch_add(1, CHANNEL_STORE_LOAD_ORDER);
        fence(CHANNEL_STORE_LOAD_ORDER);

        if attempt() {
            // Relaxed: deregistration (see `park_sender_round`).
            self.waiters
                .receiver_waiter_count
                .0
                .fetch_sub(1, Ordering::Relaxed);
            // Relaxed: this pop and the matching sender registration both
            // happen under the channel mutex, which supplies the edge —
            // a sender that registered earlier is visible through the
            // lock, and one that registers later re-checks the queue slot
            // this pop just freed.
            if self.waiters.sender_waiter_count.0.load(Ordering::Relaxed) > 0 {
                self.lock.not_full.notify_one();
            }
            drop(guard);
            return ParkRound::Done;
        }

        if self.is_closed() || guard.closed {
            // Relaxed: deregistration on the error exit.
            self.waiters
                .receiver_waiter_count
                .0
                .fetch_sub(1, Ordering::Relaxed);
            return ParkRound::Closed;
        }

        let guard = self
            .lock
            .not_empty
            .wait(guard)
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Relaxed: deregistration (see `park_sender_round`).
        self.waiters
            .receiver_waiter_count
            .0
            .fetch_sub(1, Ordering::Relaxed);
        drop(guard);
        ParkRound::Woken
    }

    /// Hold the channel mutex until `blocked` stops holding, backing off for
    /// [`MPMC_BLOCK_SPINS`] rounds before parking on `condvar`.
    ///
    /// `waiters` is the count the opposite side consults before it notifies, so
    /// it is incremented before the wait and decremented after it: a waiter that
    /// is not counted is a waiter that is never woken.
    ///
    /// `blocked` is evaluated only while this function holds `guard` — its
    /// callers rely on that to read the deque the mutex guards — and receives
    /// the guarded control block.
    pub(super) fn wait_while(
        self,
        mut guard: MutexGuard<'a, MpmcControl>,
        condvar: &Condvar,
        waiters: &AtomicUsize,
        blocked: &dyn Fn(&MpmcControl) -> bool,
    ) -> MutexGuard<'a, MpmcControl> {
        let mut round = 0;

        while blocked(&guard) {
            if round < MPMC_BLOCK_SPINS {
                // Released across the backoff so the opposite side can take it
                // and publish the transition this thread is waiting for.
                drop(guard);
                backoff_step(&mut round);
                guard = self.lock();
            } else {
                waiters.fetch_add(1, Ordering::AcqRel);
                guard = condvar
                    .wait(guard)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                waiters.fetch_sub(1, Ordering::AcqRel);
            }
        }

        guard
    }
}
