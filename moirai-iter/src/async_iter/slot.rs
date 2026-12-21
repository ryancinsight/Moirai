//! Inline storage for the one user future an adapter or terminal has in flight.
//!
//! A user future must be polled where it will stay, because it may not move
//! once polled. [`FutSlot`] places each future in the adapter, polls it there,
//! and drops it in place when it completes. Unlike an `Option<Fut>`, the slot
//! records occupancy only when a future returns `Pending`: a future that is
//! ready on its first poll is written, polled and dropped without the slot
//! ever being marked live, so the all-ready path stores no discriminant.

use std::future::Future;
use std::mem::{self, MaybeUninit};
use std::pin::Pin;
use std::task::{Context, Poll};

/// One structurally pinned user future, or nothing.
///
/// `live` is `true` exactly when `fut` holds a future that has returned
/// `Pending` (or panicked) and has not been dropped yet.
pub(super) struct FutSlot<Fut> {
    fut: MaybeUninit<Fut>,
    live: bool,
}

impl<Fut> FutSlot<Fut> {
    /// An empty slot.
    pub(super) const fn new() -> Self {
        Self {
            fut: MaybeUninit::uninit(),
            live: false,
        }
    }

    /// Whether a future from an earlier poll is waiting to be resumed.
    #[inline]
    pub(super) fn is_live(&self) -> bool {
        self.live
    }

    /// Drop the held future, if any, in place.
    fn clear(&mut self) {
        if self.live {
            // Cleared first, so a panicking destructor is not run twice.
            self.live = false;
            // SAFETY: `live` proved the future initialized; it is dropped in
            // place, so its pinned memory is never reused before its drop.
            unsafe { self.fut.assume_init_drop() };
        }
    }
}

/// Marks the slot live if a poll unwinds, so the slot's `Drop` disposes of the
/// future exactly as it would one that had returned `Pending`.
struct LiveOnUnwind<'a>(&'a mut bool);

impl Drop for LiveOnUnwind<'_> {
    fn drop(&mut self) {
        *self.0 = true;
    }
}

impl<Fut: Future> FutSlot<Fut> {
    /// Place `fut` in the slot and poll it once where it lives.
    ///
    /// A ready output leaves the slot empty with the future already dropped;
    /// `Pending` keeps the future for [`poll_live`](Self::poll_live).
    #[inline]
    pub(super) fn start(
        mut self: Pin<&mut Self>,
        fut: Fut,
        cx: &mut Context<'_>,
    ) -> Poll<Fut::Output> {
        // SAFETY: `clear` only drops the held future in place.
        unsafe { self.as_mut().get_unchecked_mut() }.clear();
        // SAFETY: the slot was just cleared.
        unsafe { self.place_and_poll(fut, cx) }
    }

    /// Write `fut` into the slot and poll it there.
    ///
    /// # Safety
    ///
    /// The slot must not be live, or the held future would be overwritten
    /// without being dropped.
    #[inline]
    unsafe fn place_and_poll(
        self: Pin<&mut Self>,
        fut: Fut,
        cx: &mut Context<'_>,
    ) -> Poll<Fut::Output> {
        // SAFETY: the slot never moves `fut` out; the future is only polled
        // through a pinned reference and dropped in place.
        let this = unsafe { self.get_unchecked_mut() };
        debug_assert!(!this.live, "invariant: a live future is never overwritten");
        let fut = this.fut.write(fut);
        let armed = LiveOnUnwind(&mut this.live);
        // SAFETY: the slot is pinned and `fut` is its structurally pinned
        // field, written just above and not moved until it is dropped.
        let poll = unsafe { Pin::new_unchecked(&mut *fut) }.poll(cx);
        mem::forget(armed);
        match poll {
            // SAFETY: the future was written above and is still initialized;
            // `live` is `false`, so nothing else drops it.
            Poll::Ready(_) => unsafe { this.fut.assume_init_drop() },
            Poll::Pending => this.live = true,
        }
        poll
    }

    /// Borrow the slot for a run of [`Vacant::start`] calls, if it is empty.
    #[inline]
    pub(super) fn vacant(self: Pin<&mut Self>) -> Option<Vacant<'_, Fut>> {
        (!self.live).then_some(Vacant {
            slot: self,
            pending: false,
        })
    }

    /// Resume the future that an earlier [`start`](Self::start) left pending.
    ///
    /// # Panics
    ///
    /// Panics if the slot holds no future.
    #[inline]
    pub(super) fn poll_live(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Fut::Output> {
        // SAFETY: as in `start`, the future is never moved out of the slot.
        let this = unsafe { self.get_unchecked_mut() };
        assert!(this.live, "invariant: a live future is resumed");
        // SAFETY: `live` proved the future initialized, and it is pinned in
        // place. If the poll unwinds, `live` stays set for `Drop`.
        let poll = unsafe { Pin::new_unchecked(this.fut.assume_init_mut()) }.poll(cx);
        if poll.is_ready() {
            this.clear();
        }
        poll
    }
}

/// A slot borrowed while empty, for a drain that starts one future per item.
///
/// It tracks occupancy in a local flag, so starting a future checks a value
/// the compiler keeps in a register instead of re-reading the slot.
pub(super) struct Vacant<'a, Fut> {
    slot: Pin<&'a mut FutSlot<Fut>>,
    pending: bool,
}

impl<Fut: Future> Vacant<'_, Fut> {
    /// Whether a started future returned `Pending` and now occupies the slot.
    #[inline]
    pub(super) fn is_pending(&self) -> bool {
        self.pending
    }

    /// As [`FutSlot::start`], without re-reading the slot's occupancy.
    ///
    /// # Panics
    ///
    /// Panics if an earlier start on this borrow returned `Pending`.
    #[inline]
    pub(super) fn start(&mut self, fut: Fut, cx: &mut Context<'_>) -> Poll<Fut::Output> {
        assert!(!self.pending, "invariant: a pending slot is not restarted");
        // SAFETY: the slot was empty when borrowed, every `Ready` start leaves
        // it empty, and the first `Pending` start makes the assert above fail
        // before any further write.
        let poll = unsafe { self.slot.as_mut().place_and_poll(fut, cx) };
        self.pending = poll.is_pending();
        poll
    }
}

impl<Fut> Drop for FutSlot<Fut> {
    fn drop(&mut self) {
        self.clear();
    }
}
