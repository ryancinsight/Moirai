use super::recv::MpmcReceiver;
use super::send::MpmcSender;
use super::signals::{MpmcLock, MpmcSignals, MpmcWaiters, ParkRound};
use super::{MPMC_BLOCK_SPINS, MpmcControl, block::backoff_step};
use crate::channel::error::{Channel, ChannelError, Result};
use moirai_utils::queue::LockFreeQueue;
use std::cell::UnsafeCell;
use std::collections::VecDeque;
use std::sync::{Arc, MutexGuard};

mod roles;

/// Multi-Producer Multi-Consumer channel with bounded capacity
/// Uses mutex-based implementation for simplicity and correctness.
///
/// The shared state lives *directly* in this struct rather than behind a field
/// per `Arc`: [`MpmcSender`]/[`MpmcReceiver`] already share one handle through
/// `Arc<MpmcChannel<T>>`, so a channel costs one allocation plus the bounded
/// ring's slot array. Every operation reaches the mutex, condvars, both waiter
/// counters and the ring through that single handle, with no second
/// indirection on the send/receive paths.
///
/// The state that does not mention `T` — mutex, condvars, close flag and
/// waiter counts — is the non-generic `MpmcLock` and `MpmcWaiters`, driven
/// through the non-generic `MpmcSignals` view, so the handle bookkeeping and
/// every condvar slow path compile once; only the element operations and
/// their spin loops are instantiated per `T`.
///
/// `repr(C)` fixes the order so the unbounded deque shares a cache line with
/// the mutex word and the control block's `closed` flag, the three things an
/// unbounded send or receive touches under the lock; the waiter counts keep
/// their own sectors ahead of them.
#[repr(C)]
pub struct MpmcChannel<T> {
    pub(super) waiters: MpmcWaiters,
    /// Items of the unbounded path. Guarded by `lock.mutex`: reached only
    /// through a [`Locked`] from [`Self::lock_queue`], which holds that lock.
    /// Empty for life on a bounded channel.
    queue: UnsafeCell<VecDeque<T>>,
    pub(super) lock: MpmcLock,
    pub(super) bounded: Option<LockFreeQueue<T>>,
}

const _: () = {
    use core::mem::offset_of;
    use moirai_utils::DESTRUCTIVE_INTERFERENCE_SIZE;

    let sector = DESTRUCTIVE_INTERFERENCE_SIZE;
    let waiters_end = offset_of!(MpmcChannel<u64>, waiters) + size_of::<MpmcWaiters>();
    let queue = offset_of!(MpmcChannel<u64>, queue);
    let lock = offset_of!(MpmcChannel<u64>, lock);
    // The mutex never shares a sector with a waiter count or the close flag.
    assert!(queue >= waiters_end && lock >= waiters_end);
    // The deque sits in the mutex's sector.
    assert!(queue / sector == lock / sector);
};

// SAFETY: the one field that is not already `Sync` for `T: Send` is the
// `UnsafeCell` deque, and every access to it goes through a `Locked`, which
// holds this channel's mutex for as long as it lives.
// That is exactly the discipline `Mutex<VecDeque<T>>` enforces, and
// `Mutex<VecDeque<T>>` is `Sync` for `T: Send`, which is the bound the
// previous all-in-the-mutex layout derived automatically. `Send` still derives
// automatically under the same `T: Send` bound.
unsafe impl<T: Send> Sync for MpmcChannel<T> {}

/// Slots preallocated for an unbounded channel's mutex-guarded deque.
///
/// The unbounded path is the only one that stores items in `MpmcState::queue`,
/// and it has no capacity to size that allocation from. One `VecDeque` growth
/// step reallocates and moves every element while the channel mutex is held,
/// so the first few sends are paid for up front; 16 covers the short-burst
/// case without committing memory a mostly-idle channel never uses.
const UNBOUNDED_PREALLOCATED_SLOTS: usize = 16;

impl<T> MpmcChannel<T> {
    /// Create a new MPMC channel with optional capacity
    pub fn new(capacity: Option<usize>) -> Self {
        // Deliberately asymmetric, and not the inversion it looks like: a
        // bounded channel stores nothing in `queue`. Every `Channel` method
        // dispatches on `self.bounded` first, and `bounded` is `Some`
        // exactly when `capacity` is, so for a bounded channel this deque
        // stays empty for life and preallocating `capacity` slots for it
        // would reserve a second copy of the ring that is never written.
        // Items live in the lock-free `LockFreeQueue`, which allocates
        // its ring in `LockFreeQueue::with_capacity` below.
        let queue = if capacity.is_some() {
            VecDeque::new()
        } else {
            VecDeque::with_capacity(UNBOUNDED_PREALLOCATED_SLOTS)
        };

        Self {
            waiters: MpmcWaiters::new(),
            queue: UnsafeCell::new(queue),
            lock: MpmcLock::new(capacity),
            bounded: capacity.map(LockFreeQueue::with_capacity),
        }
    }

    /// Create an unbounded channel
    pub fn unbounded() -> Self {
        Self::new(None)
    }

    /// Create a bounded channel with given capacity
    pub fn bounded(capacity: usize) -> Self {
        Self::new(Some(capacity))
    }

    /// Create a channel pair for ergonomic usage
    pub fn channel(capacity: Option<usize>) -> (MpmcSender<T>, MpmcReceiver<T>) {
        let channel = Arc::new(Self::new(capacity));
        channel.signals().init_handles();

        (
            MpmcSender {
                channel: channel.clone(),
            },
            MpmcReceiver { channel },
        )
    }

    /// The element-type-free signalling of this channel.
    #[inline]
    pub(super) fn signals(&self) -> MpmcSignals<'_> {
        MpmcSignals {
            lock: &self.lock,
            waiters: &self.waiters,
        }
    }

    /// Take the channel mutex together with the unbounded deque it guards.
    #[inline]
    pub(super) fn lock_queue(&self) -> Locked<'_, T> {
        let signals = self.signals();
        Locked {
            guard: signals.lock(),
            queue: &self.queue,
            signals,
        }
    }

    fn send_bounded(&self, queue: &LockFreeQueue<T>, mut value: T) -> Result<()>
    where
        T: Send,
    {
        let mut spin_count = 0;

        loop {
            if self.signals().is_closed() {
                return Err(ChannelError::Closed);
            }

            match queue.try_enqueue(value) {
                Ok(()) => {
                    self.signals().wake_receiver_after_push();
                    return Ok(());
                }
                Err(returned) => {
                    value = returned;
                }
            }

            if spin_count < MPMC_BLOCK_SPINS {
                // The ring paths spend a round without releasing anything: they
                // hold no lock, so unlike the mutex paths there is nothing to
                // re-acquire afterwards.
                backoff_step(&mut spin_count);
                continue;
            }

            // Fallback to condvar wait to prevent CPU contention and
            // busy-looping. The round itself (lock, register, re-check, park)
            // is element-type-free; only the push it retries is per `T`.
            let mut pending = Some(value);
            let round = self.signals().park_sender_round(&mut || {
                let Some(item) = pending.take() else {
                    return true;
                };
                match queue.try_enqueue(item) {
                    Ok(()) => true,
                    Err(returned) => {
                        pending = Some(returned);
                        false
                    }
                }
            });
            // `pending` is emptied only by a push that succeeded.
            let Some(returned) = pending else {
                return Ok(());
            };
            if matches!(round, ParkRound::Closed) {
                return Err(ChannelError::Closed);
            }
            value = returned;
        }
    }

    fn recv_bounded(&self, queue: &LockFreeQueue<T>) -> Result<T>
    where
        T: Send,
    {
        let mut spin_count = 0;

        loop {
            if let Some(value) = queue.try_dequeue() {
                self.signals().wake_sender_after_pop();
                return Ok(value);
            }

            if self.signals().is_closed() {
                if queue.is_empty() {
                    return Err(ChannelError::Closed);
                }
                std::hint::spin_loop();
                continue;
            }

            if spin_count < MPMC_BLOCK_SPINS {
                // The ring paths spend a round without releasing anything: they
                // hold no lock, so unlike the mutex paths there is nothing to
                // re-acquire afterwards.
                backoff_step(&mut spin_count);
                continue;
            }

            // Fallback to condvar wait to prevent CPU contention and
            // busy-looping. As on the send side, only the pop is per `T`.
            let mut popped = None;
            let round = self.signals().park_receiver_round(&mut || {
                popped = queue.try_dequeue();
                popped.is_some()
            });
            // `popped` is filled exactly when the round's attempt succeeded.
            if let Some(value) = popped {
                return Ok(value);
            }
            if matches!(round, ParkRound::Closed) {
                return Err(ChannelError::Closed);
            }
        }
    }
}

/// The channel mutex held, paired with the unbounded deque it guards.
///
/// Built only by [`MpmcChannel::lock_queue`], which takes the guard and the
/// deque from the same channel, so holding a `Locked` proves the deque's
/// mutex is held; the fields stay private to this module so nothing else can
/// pair a guard with another channel's deque.
pub(super) struct Locked<'a, T> {
    guard: MutexGuard<'a, MpmcControl>,
    queue: &'a UnsafeCell<VecDeque<T>>,
    /// The same channel's signals, so a wait can only ever re-take the lock
    /// that guards `queue`.
    signals: MpmcSignals<'a>,
}

impl<'a, T> Locked<'a, T> {
    /// The guarded control block.
    #[inline]
    pub(super) fn control(&self) -> &MpmcControl {
        &self.guard
    }

    /// The deque, read under the lock.
    #[inline]
    pub(super) fn queue(&self) -> &VecDeque<T> {
        // SAFETY: `self.guard` holds the mutex that guards `self.queue` (both
        // come from one channel in `lock_queue`), and every access to the
        // deque goes through a `Locked`, so no writer can run concurrently;
        // on this thread `queue_mut` needs `&mut self` and so cannot overlap
        // this borrow.
        unsafe { &*self.queue.get() }
    }

    /// The deque, mutated under the lock.
    #[inline]
    pub(super) fn queue_mut(&mut self) -> &mut VecDeque<T> {
        // SAFETY: as for `queue`; `&mut self` makes this the only borrow of
        // the deque on this thread, and the held mutex excludes all others.
        unsafe { &mut *self.queue.get() }
    }

    /// Wait on `not_empty` until the deque holds an item or the channel is
    /// closed, through the shared, element-type-free wait loop.
    pub(super) fn wait_for_item(self) -> Self {
        let Self {
            guard,
            queue,
            signals,
        } = self;
        let guard = signals.wait_while(
            guard,
            &signals.lock.not_empty,
            &signals.waiters.receiver_waiter_count.0,
            // SAFETY: `wait_while` evaluates the predicate only while it holds
            // the guard it was given, and `signals` is `queue`'s own channel's
            // (both are set together in `lock_queue`), so this read is under
            // the lock.
            &|control| unsafe { (*queue.get()).is_empty() } && !control.closed,
        );
        Self {
            guard,
            queue,
            signals,
        }
    }
}

impl<T: Send> Channel<T> for MpmcChannel<T> {
    fn send(&self, value: T) -> Result<()> {
        if let Some(queue) = &self.bounded {
            return self.send_bounded(queue, value);
        }
        self.send_unbounded(value)
    }

    fn try_send(&self, value: T) -> Result<()> {
        if let Some(queue) = &self.bounded {
            if self.signals().is_closed() {
                return Err(ChannelError::Closed);
            }
            queue.try_enqueue(value).map_err(|_| ChannelError::Full)?;
            // The mutex is not held here, so nothing else orders this
            // Store->Load; the helper's fence supplies it.
            self.signals().wake_receiver_after_push();
            return Ok(());
        }
        self.try_send_unbounded(value)
    }

    fn recv(&self) -> Result<T> {
        if let Some(queue) = &self.bounded {
            return self.recv_bounded(queue);
        }
        self.recv_unbounded()
    }

    fn try_recv(&self) -> Result<T> {
        if let Some(queue) = &self.bounded {
            if let Some(value) = queue.try_dequeue() {
                self.signals().wake_sender_after_pop();
                return Ok(value);
            }
            if self.signals().is_closed() {
                if let Some(value) = queue.try_dequeue() {
                    self.signals().wake_sender_after_pop();
                    return Ok(value);
                }
                if !queue.is_empty() {
                    return Err(ChannelError::Empty);
                }
                return Err(ChannelError::Closed);
            }
            return Err(ChannelError::Empty);
        }
        self.try_recv_unbounded()
    }

    fn is_empty(&self) -> bool {
        if let Some(queue) = &self.bounded {
            return queue.is_empty();
        }
        self.is_empty_unbounded()
    }

    fn is_full(&self) -> bool {
        if let Some(queue) = &self.bounded {
            return queue.is_full();
        }
        self.is_full_unbounded()
    }

    fn capacity(&self) -> Option<usize> {
        if let Some(queue) = &self.bounded {
            return Some(queue.capacity());
        }
        self.capacity_unbounded()
    }
}
