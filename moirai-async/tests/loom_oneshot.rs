//! Loom exhaustive-interleaving model of `moirai-utils/src/oneshot/state.rs`.
//!
//! Mirrors the 7-bit `AtomicU8` state machine and exact `Acquire`/`Release`/
//! `AcqRel`/`Relaxed` orderings across five scenarios:
//! 1. `send` vs `poll_recv` (no lost value or wakeup)
//! 2. `send` vs `poll_recv` waker replacement (`!will_wake` unlock -> relock)
//! 3. `send` vs `close` (value dropped/consumed exactly once)
//! 4. `poll_closed` vs `close` (no lost sender-close wakeup)
//! 5. `drop_sender` vs `clear_rx_waker` (registered waker retired once)
//!
//! Uses `compare_exchange` instead of `compare_exchange_weak` so Loom does not
//! explore unbounded spurious-failure branches (preserving identical orderings).
//! Omits `UnlockGuard` because tag comparison cannot panic. Parked-path tests
//! `join()` before checking `woken` so the peer's `take_peer_waker` has run.
//!
//! Run: `RUSTFLAGS="--cfg loom" cargo nextest run --locked -p moirai-async --test loom_oneshot --release`

#![cfg(loom)]

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use loom::thread;

const RX_TASK: u8 = 1 << 0;
const RX_LOCKED: u8 = 1 << 1;
const TX_TASK: u8 = 1 << 2;
const TX_LOCKED: u8 = 1 << 3;
const VALUE_SENT: u8 = 1 << 4;
const TX_CLOSED: u8 = 1 << 5;
const RX_CLOSED: u8 = 1 << 6;
const VALUE: u32 = 42;

#[derive(Copy, Clone)]
struct Side {
    is_rx: bool,
    task: u8,
    lock: u8,
    closed: u8,
}

const RX: Side = Side {
    is_rx: true,
    task: RX_TASK,
    lock: RX_LOCKED,
    closed: TX_CLOSED,
};
const TX: Side = Side {
    is_rx: false,
    task: TX_TASK,
    lock: TX_LOCKED,
    closed: RX_CLOSED,
};

struct Channel {
    state: AtomicU8,
    value: UnsafeCell<Option<u32>>,
    rx_waker: UnsafeCell<Option<u8>>,
    tx_waker: UnsafeCell<Option<u8>>,
    value_drops: AtomicUsize,
    cloned: [AtomicUsize; 2],
    retired: [AtomicUsize; 2],
    woken: [AtomicU8; 2],
}

impl Channel {
    fn new() -> Self {
        Self {
            state: AtomicU8::new(0),
            value: UnsafeCell::new(None),
            rx_waker: UnsafeCell::new(None),
            tx_waker: UnsafeCell::new(None),
            value_drops: AtomicUsize::new(0),
            cloned: [AtomicUsize::new(0), AtomicUsize::new(0)],
            retired: [AtomicUsize::new(0), AtomicUsize::new(0)],
            woken: [AtomicU8::new(0), AtomicU8::new(0)],
        }
    }

    fn idx(side: Side) -> usize {
        usize::from(!side.is_rx)
    }

    fn slot(&self, side: Side) -> &UnsafeCell<Option<u8>> {
        if side.is_rx {
            &self.rx_waker
        } else {
            &self.tx_waker
        }
    }

    fn has_locked_slot(&self) -> bool {
        (self.state.load(Ordering::Acquire) & (RX_LOCKED | TX_LOCKED)) != 0
    }

    fn retire_waker(&self, side: Side, waker: Option<u8>, wake: bool) {
        let Some(tag) = waker else { return };
        let i = Self::idx(side);
        if wake {
            self.woken[i].fetch_or(1 << tag, Ordering::Release);
        }
        self.retired[i].fetch_add(1, Ordering::Relaxed);
    }

    fn cas_lock(&self, mut cur: u8, side: Side) -> Result<u8, u8> {
        loop {
            if (cur & side.closed) != 0 {
                return Err(cur);
            }
            match self.state.compare_exchange(
                cur,
                cur | side.lock,
                Ordering::Acquire,
                Ordering::Acquire,
            ) {
                Ok(_) => return Ok(cur),
                Err(next) => cur = next,
            }
        }
    }

    fn unlock(&self, mut s: u8, side: Side, set: u8) -> Result<u8, u8> {
        loop {
            if (s & side.closed) != 0 {
                // SAFETY: Peer set `closed` while `lock` was held; we reclaim `slot`.
                let dropped = self.slot(side).with_mut(|p| unsafe { (*p).take() });
                let final_s = self
                    .state
                    .fetch_and(!(side.lock | side.task), Ordering::AcqRel);
                self.retire_waker(side, dropped, false);
                return Err(final_s);
            }
            let next = (s & !side.lock) | set;
            match self
                .state
                .compare_exchange(s, next, Ordering::Release, Ordering::Relaxed)
            {
                Ok(_) => return Ok(next),
                Err(actual) => s = actual,
            }
        }
    }

    fn take_peer_waker(&self, prev: u8, peer: Side) {
        if (prev & peer.lock) == 0 && (prev & peer.task) != 0 {
            // SAFETY: Peer close is published and peer `lock` was observed clear.
            let w = self.slot(peer).with_mut(|p| unsafe { (*p).take() });
            self.retire_waker(peer, w, true);
        }
    }

    fn clear_waker(&self, side: Side) -> (Option<u8>, bool) {
        let mut cur = self.state.load(Ordering::Relaxed);
        while (cur & side.closed) == 0 && (cur & side.task) != 0 {
            match self.state.compare_exchange(
                cur,
                cur | side.lock,
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    // SAFETY: `lock` is held while `closed` was observed clear.
                    let w = self.slot(side).with_mut(|p| unsafe { (*p).take() });
                    self.state
                        .fetch_and(!(side.lock | side.task), Ordering::Release);
                    return (w, false);
                }
                Err(actual) => cur = actual,
            }
        }
        (None, (cur & side.closed) != 0)
    }

    fn register_waker(&self, side: Side, tag: u8) -> Result<(), u8> {
        let mut cur = self.state.load(Ordering::Acquire);
        if (cur & side.closed) != 0 {
            return Err(cur);
        }
        if (cur & side.task) != 0 {
            let locked = self.cas_lock(cur, side)?;
            // SAFETY: `lock` is held with `closed` clear.
            let same = self.slot(side).with(|p| unsafe { (*p) == Some(tag) });
            cur = self.unlock(locked | side.lock, side, 0)?;
            if same {
                return Ok(());
            }
        }
        self.cloned[Self::idx(side)].fetch_add(1, Ordering::Relaxed);
        let locked = match self.cas_lock(cur, side) {
            Ok(s) => s,
            Err(s) => {
                self.retire_waker(side, Some(tag), false);
                return Err(s);
            }
        };
        // SAFETY: `lock` is held with `closed` clear.
        let prev = self.slot(side).with_mut(|p| unsafe { (*p).replace(tag) });
        let res = self.unlock(locked | side.lock, side, side.task);
        self.retire_waker(side, prev, false);
        res.map(|_| ())
    }

    fn finish_closed(&self, state: u8) -> Result<u32, ()> {
        if (state & VALUE_SENT) == 0 {
            return Err(());
        }
        // SAFETY: Unique consumption after `TX_CLOSED | VALUE_SENT`.
        let v = self
            .value
            .with_mut(|p| unsafe { (*p).take().expect("value set") });
        self.value_drops.fetch_add(1, Ordering::Relaxed);
        Ok(v)
    }

    fn send(&self, val: u32) -> Result<(), u32> {
        let (tx_reg, closed) = self.clear_waker(TX);
        if closed {
            self.retire_waker(TX, tx_reg, false);
            return Err(val);
        }
        // SAFETY: Unique sender writing before `VALUE_SENT | TX_CLOSED`.
        self.value.with_mut(|p| unsafe { *p = Some(val) });
        let prev = self
            .state
            .fetch_or(VALUE_SENT | TX_CLOSED, Ordering::AcqRel);
        if (prev & RX_CLOSED) != 0 {
            // SAFETY: Receiver saw `VALUE_SENT == 0` before setting `RX_CLOSED`.
            let returned = self
                .value
                .with_mut(|p| unsafe { (*p).take().expect("value owned") });
            self.retire_waker(TX, tx_reg, false);
            return Err(returned);
        }
        self.retire_waker(TX, tx_reg, false);
        self.take_peer_waker(prev, RX);
        Ok(())
    }

    fn drop_sender(&self) {
        let (tx_reg, _) = self.clear_waker(TX);
        let prev = self.state.fetch_or(TX_CLOSED, Ordering::AcqRel);
        self.retire_waker(TX, tx_reg, false);
        if (prev & RX_CLOSED) == 0 {
            self.take_peer_waker(prev, RX);
        }
    }

    fn poll_closed(&self, tag: u8) -> bool {
        self.register_waker(TX, tag).is_err()
    }

    fn poll_recv(&self, tag: u8) -> Option<Result<u32, ()>> {
        self.register_waker(RX, tag)
            .err()
            .map(|s| self.finish_closed(s))
    }

    fn try_recv(&self) -> Option<Result<u32, ()>> {
        let s = self.state.load(Ordering::Acquire);
        ((s & TX_CLOSED) != 0).then(|| self.finish_closed(s))
    }

    fn close(&self) {
        let (rx_reg, _) = self.clear_waker(RX);
        let prev = self.state.fetch_or(RX_CLOSED, Ordering::AcqRel);
        if (prev & VALUE_SENT) != 0 {
            // SAFETY: Sender saw `RX_CLOSED == 0` when publishing `VALUE_SENT`.
            let _ = self
                .value
                .with_mut(|p| unsafe { (*p).take().expect("value published") });
            self.value_drops.fetch_add(1, Ordering::Relaxed);
        }
        self.retire_waker(RX, rx_reg, false);
        self.take_peer_waker(prev, TX);
    }

    fn clear_rx_waker(&self) {
        let (w, _) = self.clear_waker(RX);
        self.retire_waker(RX, w, false);
    }

    fn assert_clean(&self) {
        assert!(!self.has_locked_slot());
        for i in 0..2 {
            assert_eq!(
                self.retired[i].load(Ordering::Relaxed),
                self.cloned[i].load(Ordering::Relaxed)
            );
        }
    }

    fn assert_send_outcome(&self, polled: Option<Result<u32, ()>>, wake_mask: u8) {
        match polled {
            Some(res) => assert_eq!(res, Ok(VALUE)),
            None => {
                assert_ne!(self.woken[0].load(Ordering::Acquire) & wake_mask, 0);
                assert_eq!(self.try_recv(), Some(Ok(VALUE)));
            }
        }
        assert_eq!(self.value_drops.load(Ordering::Relaxed), 1);
        self.assert_clean();
    }
}

#[test]
fn send_vs_poll_recv_never_loses_value_or_wakeup() {
    loom::model(|| {
        let ch = Arc::new(Channel::new());
        let tx = Arc::clone(&ch);
        let t = thread::spawn(move || assert_eq!(tx.send(VALUE), Ok(())));
        let polled = ch.poll_recv(1);
        t.join().expect("sender");
        ch.assert_send_outcome(polled, 1 << 1);
    });
}

#[test]
fn send_vs_poll_recv_waker_replacement_never_loses_wakeup() {
    loom::model(|| {
        let ch = Arc::new(Channel::new());
        assert!(ch.poll_recv(1).is_none());
        let tx = Arc::clone(&ch);
        let t = thread::spawn(move || assert_eq!(tx.send(VALUE), Ok(())));
        let polled = ch.poll_recv(2);
        t.join().expect("sender");
        ch.assert_send_outcome(polled, 1 << 2);
    });
}

#[test]
fn send_vs_close_consumes_value_exactly_once() {
    loom::model(|| {
        let ch = Arc::new(Channel::new());
        let (tx, rx) = (Arc::clone(&ch), Arc::clone(&ch));
        let t1 = thread::spawn(move || {
            if tx.send(VALUE).is_err() {
                tx.value_drops.fetch_add(1, Ordering::Relaxed);
            }
        });
        let t2 = thread::spawn(move || rx.close());
        t1.join().expect("sender");
        t2.join().expect("receiver");
        assert_eq!(ch.value_drops.load(Ordering::Relaxed), 1);
        // SAFETY: Both threads have joined.
        assert!(ch.value.with(|p| unsafe { (*p).is_none() }));
        ch.assert_clean();
    });
}

#[test]
fn poll_closed_vs_close_never_loses_wakeup() {
    loom::model(|| {
        let ch = Arc::new(Channel::new());
        let rx = Arc::clone(&ch);
        let t = thread::spawn(move || rx.close());
        let ready = ch.poll_closed(1);
        t.join().expect("receiver");
        if !ready {
            assert_ne!(ch.woken[1].load(Ordering::Acquire) & (1 << 1), 0);
        }
        assert_eq!(ch.retired[1].load(Ordering::Relaxed), 1);
        ch.assert_clean();
    });
}

#[test]
fn drop_sender_vs_clear_rx_waker_retires_waker_exactly_once() {
    loom::model(|| {
        let ch = Arc::new(Channel::new());
        assert!(ch.poll_recv(1).is_none());
        let (tx, rx) = (Arc::clone(&ch), Arc::clone(&ch));
        let t1 = thread::spawn(move || tx.drop_sender());
        let t2 = thread::spawn(move || rx.clear_rx_waker());
        t1.join().expect("sender");
        t2.join().expect("receiver");
        assert_eq!(ch.retired[0].load(Ordering::Relaxed), 1);
        ch.assert_clean();
    });
}
