//! Platform-agnostic timer and timeout operations.
//!
//! Native timers share one process-wide deadline heap served by a single,
//! lazily started worker thread (the `driver` module), so any number of
//! pending timers costs one thread. The async layer's `Delay`, `Timeout` and
//! `Interval` are built on [`Timer`], so they share the same driver.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

/// Typed events emitted by the shared timer driver.
pub mod diagnostics;
mod driver;
mod registration;

use driver::{TimerDriver, TimerEntry};
use registration::WakerSlot;

/// Synchronization primitives, swapped for loom's under `--cfg loom`.
mod sync {
    #[cfg(loom)]
    pub(super) use loom::sync::{
        Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    };
    #[cfg(not(loom))]
    pub(super) use std::sync::{
        Condvar, Mutex, MutexGuard,
        atomic::{AtomicBool, Ordering},
    };
}

/// Largest admitted timer duration before overflow protection clamps it.
///
/// About 100 years: effectively "never". Network protocols requiring an exact
/// deadline reject larger durations.
pub const MAX_TIMER_DURATION: Duration = Duration::from_secs(100 * 365 * 24 * 60 * 60);

/// Compute `base + duration` without panicking on absurd durations.
///
/// `Instant + Duration` panics on overflow, so a near-`Duration::MAX` input
/// (a caller using `Duration::MAX` as "never") would abort. The duration is
/// clamped to [`MAX_TIMER_DURATION`], which `checked_add` then resolves
/// without overflowing `Instant` (a library must not panic on
/// input-dependent paths). `unwrap_or(base)` is a non-panicking degenerate
/// fallback; it is unreachable on any real platform, where `Instant` has
/// decades of headroom.
#[must_use]
pub fn clamped_deadline(base: Instant, duration: Duration) -> Instant {
    base.checked_add(duration.min(MAX_TIMER_DURATION))
        .unwrap_or(base)
}

/// Platform-agnostic one-shot timer future.
///
/// The first pending poll schedules the timer on the shared native driver;
/// later polls only replace the stored waker when it would wake a different
/// task. Dropping a pending timer cancels its heap entry and releases its
/// waker before `drop` returns, unless the driver is already firing it, in
/// which case the driver wakes and drops that waker once.
///
/// The driver's worker is a thread of the process that first polled a
/// pending timer. A child created by `fork` after that point has no worker,
/// so timers in the child never fire; create timers in the child only
/// before the parent's first pending poll, or `exec` after forking.
pub struct Timer {
    deadline: Instant,
    entry: Option<TimerEntry>,
}

impl Timer {
    /// Create a timer that completes after `duration`.
    ///
    /// Durations beyond [`MAX_TIMER_DURATION`] are clamped to it.
    #[must_use]
    pub fn new(duration: Duration) -> Self {
        Self::until(clamped_deadline(Instant::now(), duration))
    }

    /// Create a timer that completes at `deadline`.
    #[must_use]
    pub fn until(deadline: Instant) -> Self {
        Self {
            deadline,
            entry: None,
        }
    }

    /// Return the absolute completion deadline.
    #[must_use]
    pub fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Move the deadline to `duration` from now.
    ///
    /// A scheduled entry is cancelled and its waker woken, so the task that
    /// awaits this timer polls again and schedules the new deadline.
    pub fn reset(&mut self, duration: Duration) {
        self.reset_at(clamped_deadline(Instant::now(), duration));
    }

    /// Move the deadline to `deadline`; see [`Self::reset`].
    pub fn reset_at(&mut self, deadline: Instant) {
        self.deadline = deadline;
        if let Some(waker) = self.cancel_entry() {
            waker.wake();
        }
    }

    /// Cancel the scheduled entry, if any, and return the waker it held. The
    /// caller wakes or drops it after every driver lock is released.
    fn cancel_entry(&mut self) -> Option<std::task::Waker> {
        self.entry.take().and_then(TimerEntry::cancel)
    }

    /// Poll against the driver `driver` yields, which is consulted only when
    /// a still-pending timer must be scheduled.
    fn poll_on(
        &mut self,
        cx: &mut Context<'_>,
        driver: impl FnOnce() -> io::Result<&'static TimerDriver>,
    ) -> Poll<io::Result<()>> {
        if Instant::now() >= self.deadline {
            drop(self.cancel_entry());
            return Poll::Ready(Ok(()));
        }
        match &self.entry {
            Some(entry) => {
                // Completion wins: the driver takes the waker only when it
                // fires, after the deadline has passed.
                if entry.replace_waker(cx.waker()) == WakerSlot::Consumed {
                    self.entry = None;
                    return Poll::Ready(Ok(()));
                }
            }
            None => {
                // The driver is started before the waker is cloned, so a
                // spawn failure retains nothing of the task.
                let driver = match driver() {
                    Ok(driver) => driver,
                    Err(error) => return Poll::Ready(Err(error)),
                };
                self.entry = Some(TimerEntry::schedule(driver, self.deadline, cx.waker()));
            }
        }
        Poll::Pending
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        drop(self.cancel_entry());
    }
}

impl Future for Timer {
    type Output = io::Result<()>;

    /// # Errors
    ///
    /// Returns the thread-spawn error when the shared driver's worker cannot
    /// be started, as on `wasm32-unknown-unknown`, which has no threads. A
    /// timer whose deadline has passed completes without the driver.
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.get_mut().poll_on(cx, driver::global)
    }
}

/// Create a timer that completes after the specified duration.
pub fn sleep(duration: Duration) -> Timer {
    Timer::new(duration)
}

#[cfg(test)]
#[path = "timer/tests.rs"]
mod tests;
