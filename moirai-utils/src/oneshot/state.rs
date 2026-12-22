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
            unsafe { clear_waker::<TX_TASK, TX_LOCKED, RX_CLOSED>(&self.state, &self.tx_waker) };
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
        let _wake = unsafe { take_peer_waker::<RX_TASK, RX_LOCKED>(prev, &self.rx_waker) };
        drop(tx_reg);
        Ok(())
    }

    /// # Safety
    /// Called at most once by the unique sender if `send` was not called.
    pub(super) unsafe fn drop_sender(&self) {
        // SAFETY: forwarded from this method's contract.
        unsafe { drop_sender_raw(&self.state, &self.rx_waker, &self.tx_waker) };
    }

    /// # Safety
    /// Serialized by `&mut Sender` before `send`/`drop_sender`.
    #[inline]
    pub(super) unsafe fn poll_closed(&self, cx: &mut Context<'_>) -> Poll<()> {
        // SAFETY: Serialized sender access to `tx_waker`.
        match unsafe {
            register_waker::<TX_TASK, TX_LOCKED, RX_CLOSED>(&self.state, &self.tx_waker, cx.waker())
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
            register_waker::<RX_TASK, RX_LOCKED, TX_CLOSED>(&self.state, &self.rx_waker, cx.waker())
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
            unsafe { clear_waker::<RX_TASK, RX_LOCKED, TX_CLOSED>(&self.state, &self.rx_waker) };
        let prev = self.state.fetch_or(RX_CLOSED, Ordering::AcqRel);
        // SAFETY: Sender saw `RX_CLOSED == 0` when publishing `VALUE_SENT`.
        let discarded =
            ((prev & VALUE_SENT) != 0).then(|| unsafe { (*self.value.get()).assume_init_read() });
        // SAFETY: `RX_CLOSED` just published with `AcqRel`.
        let _wake = unsafe { take_peer_waker::<TX_TASK, TX_LOCKED>(prev, &self.tx_waker) };
        drop((rx_reg, discarded));
    }

    /// # Safety
    /// Serialized by `&mut Receiver` before `close` or a terminal read.
    #[inline]
    pub(super) unsafe fn clear_rx_waker(&self) {
        // SAFETY: Serialized receiver access to `rx_waker`.
        drop(unsafe {
            clear_waker::<RX_TASK, RX_LOCKED, TX_CLOSED>(&self.state, &self.rx_waker).0
        });
    }
}

// ── Waker machine (independent of `T`) ──────────────────────────────────────
//
// These functions touch only the state word and one waker slot, never the
// value, so they are free functions over field references rather than
// `Channel<T>` methods: each `T` reuses one copy per half instead of compiling
// its own. The bit roles are const parameters, so each half still gets the
// constant-folded machine it had as a method. A shared header struct would
// pad `Channel<u32>` past its 40-byte layout assert, so the fields stay inline.

fn cas_lock<const LOCK: u8, const CLOSED: u8>(state: &AtomicU8, mut cur: u8) -> Result<u8, u8> {
    loop {
        if (cur & CLOSED) != 0 {
            return Err(cur);
        }
        match state.compare_exchange_weak(cur, cur | LOCK, Ordering::Acquire, Ordering::Acquire) {
            Ok(_) => return Ok(cur),
            Err(next) => cur = next,
        }
    }
}

/// # Safety
/// Caller holds `LOCK` with exclusive access to `slot`; `s` has `LOCK` set.
unsafe fn unlock<const TASK: u8, const LOCK: u8, const CLOSED: u8, const SET: u8>(
    state: &AtomicU8,
    mut s: u8,
    slot: &UnsafeCell<Option<Waker>>,
) -> Result<u8, u8> {
    loop {
        if (s & CLOSED) != 0 {
            // SAFETY: Peer set `CLOSED` while `LOCK` was held; we reclaim `slot`.
            let dropped = unsafe { (*slot.get()).take() };
            let final_s = state.fetch_and(!(LOCK | TASK), Ordering::AcqRel);
            drop(dropped);
            return Err(final_s);
        }
        let next = (s & !LOCK) | SET;
        match state.compare_exchange_weak(s, next, Ordering::Release, Ordering::Relaxed) {
            Ok(_) => return Ok(next),
            Err(actual) => s = actual,
        }
    }
}

/// # Safety
/// `prev` came from publishing the peer's closed bit with `AcqRel`.
unsafe fn take_peer_waker<const TASK: u8, const LOCK: u8>(
    prev: u8,
    slot: &UnsafeCell<Option<Waker>>,
) -> WakeOnDrop {
    let w = if (prev & LOCK) == 0 && (prev & TASK) != 0 {
        // SAFETY: Peer close is published and peer `LOCK` was observed clear.
        unsafe { (*slot.get()).take() }
    } else {
        None
    };
    WakeOnDrop(w)
}

/// # Safety
/// Caller is the unique writer half for `slot`, serialized externally.
unsafe fn clear_waker<const TASK: u8, const LOCK: u8, const CLOSED: u8>(
    state: &AtomicU8,
    slot: &UnsafeCell<Option<Waker>>,
) -> (Option<Waker>, bool) {
    let mut cur = state.load(Ordering::Relaxed);
    while (cur & CLOSED) == 0 && (cur & TASK) != 0 {
        match state.compare_exchange_weak(cur, cur | LOCK, Ordering::Acquire, Ordering::Relaxed) {
            Ok(_) => {
                // SAFETY: `LOCK` is held while `CLOSED` was observed clear.
                let w = unsafe { (*slot.get()).take() };
                state.fetch_and(!(LOCK | TASK), Ordering::Release);
                return (w, false);
            }
            Err(actual) => cur = actual,
        }
    }
    (None, (cur & CLOSED) != 0)
}

/// # Safety
/// Caller is the unique writer half for `slot`, serialized externally.
unsafe fn register_waker<const TASK: u8, const LOCK: u8, const CLOSED: u8>(
    state: &AtomicU8,
    slot: &UnsafeCell<Option<Waker>>,
    cx_waker: &Waker,
) -> Result<(), u8> {
    let mut cur = state.load(Ordering::Acquire);
    if (cur & CLOSED) != 0 {
        return Err(cur);
    }
    if (cur & TASK) != 0 {
        let locked = cas_lock::<LOCK, CLOSED>(state, cur)?;
        let mut guard = UnlockGuard {
            state,
            lock: LOCK,
            armed: true,
        };
        // SAFETY: `LOCK` is held with `CLOSED` clear; `guard` clears `LOCK` on unwind.
        let same = unsafe {
            (*slot.get())
                .as_ref()
                .is_some_and(|w| w.will_wake(cx_waker))
        };
        guard.armed = false;
        // SAFETY: Caller acquired `LOCK` above.
        cur = unsafe { unlock::<TASK, LOCK, CLOSED, 0>(state, locked | LOCK, slot) }?;
        if same {
            return Ok(());
        }
    }
    let new_waker = cx_waker.clone();
    let locked = match cas_lock::<LOCK, CLOSED>(state, cur) {
        Ok(s) => s,
        Err(s) => {
            drop(new_waker);
            return Err(s);
        }
    };
    // SAFETY: `LOCK` is held with `CLOSED` clear.
    let prev = unsafe { (*slot.get()).replace(new_waker) };
    // SAFETY: Caller acquired `LOCK` above; `prev` drops after release.
    let res = unsafe { unlock::<TASK, LOCK, CLOSED, TASK>(state, locked | LOCK, slot) };
    drop(prev);
    res.map(|_| ())
}

/// The sender's drop without a send: never touches the value.
///
/// # Safety
/// Called at most once by the unique sender if `send` was not called.
unsafe fn drop_sender_raw(
    state: &AtomicU8,
    rx_waker: &UnsafeCell<Option<Waker>>,
    tx_waker: &UnsafeCell<Option<Waker>>,
) {
    // SAFETY: Unique sender half.
    let (tx_reg, _) = unsafe { clear_waker::<TX_TASK, TX_LOCKED, RX_CLOSED>(state, tx_waker) };
    let prev = state.fetch_or(TX_CLOSED, Ordering::AcqRel);
    let _wake = if (prev & RX_CLOSED) == 0 {
        // SAFETY: `TX_CLOSED` just published with `AcqRel`.
        unsafe { take_peer_waker::<RX_TASK, RX_LOCKED>(prev, rx_waker) }
    } else {
        WakeOnDrop(None)
    };
    drop(tx_reg);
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
