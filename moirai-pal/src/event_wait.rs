//! The event-wait seam a GUI event loop uses to make Moirai work progress.
//!
//! Moirai's reactor (epoll, kqueue, `WSAPoll`) and its timer heap run on their
//! own driver threads and report readiness by waking a [`Waker`]. A GUI thread
//! that owns an operating-system event queue therefore needs exactly two
//! things to drive Moirai futures beside its windows (ADR 0096):
//!
//! 1. a [`Waker`] whose wake interrupts the GUI thread's wait, so readiness,
//!    timer deadlines and cross-thread wakes all reach it as one signal, and
//! 2. a finite or unbounded wait that returns when either that signal fires or
//!    the operating system has GUI input for the thread.
//!
//! [`EventWait`] is that wait. On Windows it waits on the calling thread's
//! message queue (`MsgWaitForMultipleObjectsEx` with `QS_ALLINPUT` and
//! `MWMO_INPUTAVAILABLE`) together with an auto-reset event that its
//! [`WakeHandle`] sets, so posted, sent and input messages all end the wait.
//! On other native targets Moirai owns no GUI queue, and the wait ends only on
//! a wake or the deadline.
//!
//! A loop that Moirai does not own (winit, an AppKit or UIKit run loop, the
//! browser event loop) keeps its own wait and supplies its wake primitive
//! instead: [`WakeHandle::from_target`] turns any [`WakeTarget`], such as
//! winit's `EventLoopProxy` or a `CFRunLoopSource` signal, into the same
//! handle and [`Waker`]. No timer deadline has to be exported for that,
//! because Moirai's timer worker fires the waker when a deadline passes.
//!
//! The seam holds no window, surface, view or presentation type, and it is
//! not generic: every wake goes through one `dyn WakeTarget` call.

use std::fmt;
use std::sync::Arc;
use std::task::{Wake, Waker};
#[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
mod wait;
#[cfg(windows)]
pub(crate) mod windows;

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;

#[cfg(not(target_arch = "wasm32"))]
pub use wait::EventWait;

/// The operation a [`WakeHandle`] performs to make an event loop take a turn.
///
/// Implement it for a foreign event loop's own wake primitive. `wake` may be
/// called from any thread, repeatedly and after the loop has exited; it must
/// not block and must not run the loop's work inline.
pub trait WakeTarget: Send + Sync + 'static {
    /// Ask the target loop to return from its wait and poll its work.
    fn wake(&self);
}

/// A cloneable, thread-safe handle that interrupts one event loop's wait.
///
/// It comes from [`EventWait::wake_handle`] or, for a loop Moirai does not
/// own, from [`WakeHandle::from_target`]. [`WakeHandle::waker`] adapts it to a
/// [`Waker`] so Moirai's reactor, timers and channels can wake the loop.
#[derive(Clone)]
pub struct WakeHandle {
    target: Arc<dyn WakeTarget>,
}

impl WakeHandle {
    /// Wrap a foreign event loop's wake primitive.
    #[must_use]
    pub fn from_target(target: Arc<dyn WakeTarget>) -> Self {
        Self { target }
    }

    /// Interrupt the paired wait, or make the next one return at once.
    ///
    /// Wakes before the wait are not lost: the next wait reports
    /// [`WaitOutcome::Woken`]. Several wakes before one wait coalesce into one
    /// outcome.
    pub fn wake(&self) {
        self.target.wake();
    }

    /// A [`Waker`] that calls [`Self::wake`].
    ///
    /// Each call allocates one adapter; a loop polling many futures should
    /// create the waker once and clone it.
    #[must_use]
    pub fn waker(&self) -> Waker {
        Waker::from(Arc::new(WakerAdapter(Arc::clone(&self.target))))
    }
}

impl fmt::Debug for WakeHandle {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("WakeHandle").finish_non_exhaustive()
    }
}

impl From<WakeHandle> for Waker {
    fn from(handle: WakeHandle) -> Self {
        handle.waker()
    }
}

struct WakerAdapter(Arc<dyn WakeTarget>);

impl Wake for WakerAdapter {
    fn wake(self: Arc<Self>) {
        self.0.wake();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.wake();
    }
}

/// Why an [`EventWait`] wait returned.
///
/// Non-exhaustive: a later wait source, such as a descriptor set, may add an
/// outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum WaitOutcome {
    /// A [`WakeHandle`] or its [`Waker`] fired since the previous wait
    /// consumed a wake; poll the loop's Moirai futures.
    Woken,
    /// The operating system has GUI input for this thread (Windows message
    /// queue); drain it. Input stays pending until it is removed, so a wait
    /// that reports [`Self::Woken`] first reports it on the next call.
    OsInput,
    /// The deadline passed with neither a wake nor OS input.
    TimedOut,
}

/// The Win32 `INFINITE` wait value; finite waits stay strictly below it.
#[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
pub(crate) const INFINITE_MILLISECONDS: u32 = u32::MAX;

/// Milliseconds for one finite operating-system wait of at least `remaining`.
///
/// Rounds up so the wait never returns before the deadline only to spin on a
/// zero-length retry, and stays below [`INFINITE_MILLISECONDS`] so a long
/// finite wait is never read as an unbounded one. Longer remainders are
/// served by repeated waits.
#[cfg(any(windows, all(test, not(target_arch = "wasm32"))))]
pub(crate) fn finite_wait_milliseconds(remaining: Duration) -> u32 {
    let rounded = remaining.as_nanos().div_ceil(1_000_000);
    u32::try_from(rounded).map_or(INFINITE_MILLISECONDS - 1, |milliseconds| {
        milliseconds.min(INFINITE_MILLISECONDS - 1)
    })
}
