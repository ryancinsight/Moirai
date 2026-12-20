//! Wait-free single-`AtomicU8` state machine backing `oneshot`.

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicU8, Ordering};
use core::task::{Context, Poll, Waker};

const RX_TASK: u8 = 1 << 0;
const RX_LOCKED: u8 = 1 << 1;
const TX_TASK: u8 = 1 << 2;
const TX_LOCKED: u8 = 1 << 3;
const VALUE_SENT: u8 = 1 << 4;
const TX_CLOSED: u8 = 1 << 5;
const RX_CLOSED: u8 = 1 << 6;

struct WakeOnDrop(Option<Waker>);
impl Drop for WakeOnDrop {
    fn drop(&mut self) {
        if let Some(waker) = self.0.take() {
            waker.wake();
        }
    }
}

struct UnlockGuard<'a> {
    state: &'a AtomicU8,
    lock: u8,
    armed: bool,
}
impl Drop for UnlockGuard<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.state.fetch_and(!self.lock, Ordering::Release);
        }
    }
}

/// Shared state backing one `Sender`/`Receiver` pair.
///
/// Omits `Drop` intentionally: `value: MaybeUninit<T>` is initialized at most
/// once and consumed/dropped by the owning half across `send`/`finish_closed`/`close`.
pub(super) struct Channel<T> {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<T>>,
    rx_waker: UnsafeCell<Option<Waker>>,
    tx_waker: UnsafeCell<Option<Waker>>,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(core::mem::size_of::<Channel<u32>>() == 40);
    assert!(core::mem::size_of::<Channel<u64>>() <= 48);
};

// SAFETY: At most one `Sender` and one `Receiver` access the channel concurrently.
// Transfers at most one `T` across Release/Acquire on `state` and serializes
// `rx_waker`/`tx_waker` via lock and close bits.
unsafe impl<T: Send> Send for Channel<T> {}
// SAFETY: Shared references synchronize all cell accesses through `state` under
// the unique-half serialization contract above.
unsafe impl<T: Send> Sync for Channel<T> {}

impl<T> Channel<T> {
    pub(super) const fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            value: UnsafeCell::new(MaybeUninit::uninit()),
            rx_waker: UnsafeCell::new(None),
            tx_waker: UnsafeCell::new(None),
        }
    }

    #[inline]
    pub(super) fn is_closed(&self) -> bool {
        (self.state.load(Ordering::Acquire) & RX_CLOSED) != 0
    }

    #[cfg(test)]
    pub(super) fn has_locked_slot(&self) -> bool {
        (self.state.load(Ordering::Acquire) & (RX_LOCKED | TX_LOCKED)) != 0
    }

    fn cas_lock(&self, mut cur: u8, lock: u8, closed: u8) -> Result<u8, u8> {
        loop {
            if (cur & closed) != 0 {
                return Err(cur);
            }
            match self.state.compare_exchange_weak(
                cur,
                cur | lock,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(cur),
                Err(next) => cur = next,
            }
        }
    }

    /// # Safety
    /// Caller holds `lock` with exclusive access to `slot`; `s` has `lock` set.
    unsafe fn unlock(
        &self,
        mut s: u8,
        slot: &UnsafeCell<Option<Waker>>,
        task: u8,
        lock: u8,
        closed: u8,
        set: u8,
    ) -> Result<u8, u8> {
        loop {
            if (s & closed) != 0 {
                // SAFETY: Peer set `closed` while `lock` was held; we reclaim `slot`.
                let dropped = unsafe { (*slot.get()).take() };
                let final_s = self.state.fetch_and(!(lock | task), Ordering::AcqRel);
                drop(dropped);
                return Err(final_s);
            }
            let next = (s & !lock) | set;
            match self
                .state
                .compare_exchange_weak(s, next, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => return Ok(next),
                Err(actual) => s = actual,
            }
        }
    }

    /// # Safety
    /// `prev` came from publishing `peer_closed` with `AcqRel`.
    unsafe fn take_peer_waker(
        prev: u8,
        slot: &UnsafeCell<Option<Waker>>,
        task: u8,
        lock: u8,
    ) -> WakeOnDrop {
        let w = if (prev & lock) == 0 && (prev & task) != 0 {
            // SAFETY: Peer close is published and peer `lock` was observed clear.
            unsafe { (*slot.get()).take() }
        } else {
            None
        };
        WakeOnDrop(w)
    }

    /// # Safety
    /// Caller is the unique writer half for `slot`, serialized externally.
    unsafe fn clear_waker(
        &self,
        slot: &UnsafeCell<Option<Waker>>,
        task: u8,
        lock: u8,
        closed: u8,
    ) -> (Option<Waker>, bool) {
        let mut cur = self.state.load(Ordering::Relaxed);
        while (cur & closed) == 0 && (cur & task) != 0 {
            match self.state.compare_exchange_weak(
                cur,
                cur | lock,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: `lock` is held while `closed` was observed clear.
                    let w = unsafe { (*slot.get()).take() };
                    self.state.fetch_and(!(lock | task), Ordering::Release);
                    return (w, false);
                }
                Err(actual) => cur = actual,
            }
        }
        (None, (cur & closed) != 0)
    }

    /// # Safety
    /// Caller is the unique writer half for `slot`, serialized externally.
    unsafe fn register_waker(
        &self,
        slot: &UnsafeCell<Option<Waker>>,
        task: u8,
        lock: u8,
        closed: u8,
        cx_waker: &Waker,
    ) -> Result<(), u8> {
        let mut cur = self.state.load(Ordering::Acquire);
        if (cur & closed) != 0 {
            return Err(cur);
        }
        if (cur & task) != 0 {
            let locked = self.cas_lock(cur, lock, closed)?;
            let mut guard = UnlockGuard {
                state: &self.state,
                lock,
                armed: true,
            };
            // SAFETY: `lock` is held with `closed` clear; `guard` clears `lock` on unwind.
            let same = unsafe {
                (*slot.get())
                    .as_ref()
                    .is_some_and(|w| w.will_wake(cx_waker))
            };
            guard.armed = false;
            // SAFETY: Caller acquired `lock` above.
            cur = unsafe { self.unlock(locked | lock, slot, task, lock, closed, 0) }?;
            if same {
                return Ok(());
            }
        }
        let new_waker = cx_waker.clone();
        let locked = match self.cas_lock(cur, lock, closed) {
            Ok(s) => s,
            Err(s) => {
                drop(new_waker);
                return Err(s);
            }
        };
        // SAFETY: `lock` is held with `closed` clear.
        let prev = unsafe { (*slot.get()).replace(new_waker) };
        // SAFETY: Caller acquired `lock` above; `prev` drops after release.
        let res = unsafe { self.unlock(locked | lock, slot, task, lock, closed, task) };
        drop(prev);
        res.map(|_| ())
    }

    /// # Safety
    /// `state` loaded with `Acquire` and `TX_CLOSED` set; called at most once.
    unsafe fn finish_closed(&self, state: u8) -> Result<T, ()> {
        if (state & VALUE_SENT) != 0 {
            // SAFETY: Unique consumption after `TX_CLOSED | VALUE_SENT`.
            Ok(unsafe { (*self.value.get()).assume_init_read() })
        } else {
            Err(())
        }
    }

    /// # Safety
    /// Called at most once by the unique sender before `drop_sender`.
    pub(super) unsafe fn send(&self, value: T) -> Result<(), T> {
        // SAFETY: Unique sender half.
        let (tx_reg, closed) =
            unsafe { self.clear_waker(&self.tx_waker, TX_TASK, TX_LOCKED, RX_CLOSED) };
        if closed {
            drop(tx_reg);
            return Err(value);
        }
        // SAFETY: Unique sender writing before `VALUE_SENT | TX_CLOSED`.
        unsafe { (*self.value.get()).write(value) };
        let prev = self
            .state
            .fetch_or(VALUE_SENT | TX_CLOSED, Ordering::AcqRel);
        if (prev & RX_CLOSED) != 0 {
            // SAFETY: Receiver saw `VALUE_SENT == 0` before setting `RX_CLOSED`.
            let value = unsafe { (*self.value.get()).assume_init_read() };
            drop(tx_reg);
            return Err(value);
        }
        // SAFETY: `TX_CLOSED` just published with `AcqRel`.
        let _wake = unsafe { Self::take_peer_waker(prev, &self.rx_waker, RX_TASK, RX_LOCKED) };
        drop(tx_reg);
        Ok(())
    }

    /// # Safety
    /// Called at most once by the unique sender if `send` was not called.
    pub(super) unsafe fn drop_sender(&self) {
        // SAFETY: Unique sender half.
        let (tx_reg, _) =
            unsafe { self.clear_waker(&self.tx_waker, TX_TASK, TX_LOCKED, RX_CLOSED) };
        let prev = self.state.fetch_or(TX_CLOSED, Ordering::AcqRel);
        let _wake = if (prev & RX_CLOSED) == 0 {
            // SAFETY: `TX_CLOSED` just published with `AcqRel`.
            unsafe { Self::take_peer_waker(prev, &self.rx_waker, RX_TASK, RX_LOCKED) }
        } else {
            WakeOnDrop(None)
        };
        drop(tx_reg);
    }

    /// # Safety
    /// Serialized by `&mut Sender` before `send`/`drop_sender`.
    #[inline]
    pub(super) unsafe fn poll_closed(&self, cx: &mut Context<'_>) -> Poll<()> {
        // SAFETY: Serialized sender access to `tx_waker`.
        match unsafe {
            self.register_waker(&self.tx_waker, TX_TASK, TX_LOCKED, RX_CLOSED, cx.waker())
        } {
            Ok(()) => Poll::Pending,
            Err(_) => Poll::Ready(()),
        }
    }

    /// # Safety
    /// Serialized by `&mut Receiver` before `close` or another terminal read.
    #[inline]
    pub(super) unsafe fn poll_recv(&self, cx: &mut Context<'_>) -> Poll<Result<T, ()>> {
        // SAFETY: Serialized receiver access to `rx_waker`.
        match unsafe {
            self.register_waker(&self.rx_waker, RX_TASK, RX_LOCKED, TX_CLOSED, cx.waker())
        } {
            Ok(()) => Poll::Pending,
            // SAFETY: `register_waker` observed `TX_CLOSED` with `Acquire`.
            Err(s) => Poll::Ready(unsafe { self.finish_closed(s) }),
        }
    }

    /// # Safety
    /// Serialized by `&mut Receiver` before `close` or another terminal read.
    #[inline]
    pub(super) unsafe fn try_recv(&self) -> Poll<Result<T, ()>> {
        let s = self.state.load(Ordering::Acquire);
        if (s & TX_CLOSED) == 0 {
            return Poll::Pending;
        }
        // SAFETY: `s` was loaded with `Acquire` and has `TX_CLOSED` set.
        Poll::Ready(unsafe { self.finish_closed(s) })
    }

    /// # Safety
    /// Called at most once by the unique receiver if no terminal read consumed it.
    pub(super) unsafe fn close(&self) {
        // SAFETY: Unique receiver half.
        let (rx_reg, _) =
            unsafe { self.clear_waker(&self.rx_waker, RX_TASK, RX_LOCKED, TX_CLOSED) };
        let prev = self.state.fetch_or(RX_CLOSED, Ordering::AcqRel);
        // SAFETY: Sender saw `RX_CLOSED == 0` when publishing `VALUE_SENT`.
        let discarded =
            ((prev & VALUE_SENT) != 0).then(|| unsafe { (*self.value.get()).assume_init_read() });
        // SAFETY: `RX_CLOSED` just published with `AcqRel`.
        let _wake = unsafe { Self::take_peer_waker(prev, &self.tx_waker, TX_TASK, TX_LOCKED) };
        drop((rx_reg, discarded));
    }

    /// # Safety
    /// Serialized by `&mut Receiver` before `close` or a terminal read.
    #[inline]
    pub(super) unsafe fn clear_rx_waker(&self) {
        // SAFETY: Serialized receiver access to `rx_waker`.
        drop(unsafe {
            self.clear_waker(&self.rx_waker, RX_TASK, RX_LOCKED, TX_CLOSED)
                .0
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::AtomicUsize;
    use std::task::{RawWaker, RawWakerVTable};

    const ITERS: usize = if cfg!(miri) { 8 } else { 64 };
    struct DropCnt(Arc<AtomicUsize>);
    impl Drop for DropCnt {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    static CLONE_VT: RawWakerVTable = RawWakerVTable::new(
        |p| {
            // SAFETY: `p` came from `Arc::into_raw` on a live `Arc<AtomicUsize>`.
            unsafe {
                (&*p.cast::<AtomicUsize>()).fetch_add(1, Ordering::Relaxed);
                Arc::increment_strong_count(p.cast::<AtomicUsize>());
            }
            RawWaker::new(p, &CLONE_VT)
        },
        // SAFETY: Consumes one strong count owned by this `RawWaker`.
        |p| drop(unsafe { Arc::from_raw(p.cast::<AtomicUsize>()) }),
        |_| {},
        // SAFETY: Consumes one strong count owned by this `RawWaker`.
        |p| drop(unsafe { Arc::from_raw(p.cast::<AtomicUsize>()) }),
    );

    #[test]
    fn layout_send_sync_no_reclone_and_clear() {
        #[cfg(target_pointer_width = "64")]
        const _: () = assert!(core::mem::size_of::<Channel<u32>>() <= 48);
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<Channel<core::cell::Cell<u32>>>();
        let clones = Arc::new(AtomicUsize::new(0));
        // SAFETY: `CLONE_VT` upholds the `RawWakerVTable` contract.
        let w = unsafe {
            Waker::from_raw(RawWaker::new(
                Arc::into_raw(Arc::clone(&clones)).cast(),
                &CLONE_VT,
            ))
        };
        let mut cx = Context::from_waker(&w);
        let ch = Channel::<u32>::new();
        // SAFETY: Single-threaded test owns both halves uniquely.
        unsafe {
            assert!(!ch.is_closed() && ch.try_recv().is_pending());
            assert!(ch.poll_recv(&mut cx).is_pending() && ch.poll_recv(&mut cx).is_pending());
            assert!(ch.poll_closed(&mut cx).is_pending() && ch.poll_closed(&mut cx).is_pending());
            assert_eq!(clones.load(Ordering::Relaxed), 2);
            ch.clear_rx_waker();
            ch.close();
            assert!(ch.is_closed());
            ch.drop_sender();
        }
        assert!(!ch.has_locked_slot());
    }

    #[test]
    fn concurrent_send_and_close_drops_once() {
        for _ in 0..ITERS {
            let (drops, ch) = (Arc::new(AtomicUsize::new(0)), Arc::new(Channel::new()));
            let (tx, rx, p) = (
                Arc::clone(&ch),
                Arc::clone(&ch),
                DropCnt(Arc::clone(&drops)),
            );
            std::thread::scope(|s| {
                s.spawn(move || {
                    // SAFETY: Thread exclusively owns the sender half.
                    unsafe { drop(tx.send(p)) };
                });
                s.spawn(move || {
                    // SAFETY: Thread exclusively owns the receiver half.
                    unsafe { rx.close() };
                });
            });
            assert_eq!(drops.load(Ordering::Relaxed), 1);
            assert!(!ch.has_locked_slot());
        }
    }
}
