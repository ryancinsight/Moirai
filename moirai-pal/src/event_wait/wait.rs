//! The thread-bound wait and its wake signal.

use std::io;
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::Waker;
use std::time::{Duration, Instant};

use super::{WaitOutcome, WakeHandle, WakeTarget};
use crate::timer::clamped_deadline;

/// A thread-bound wait for Moirai wakes and, on Windows, GUI messages.
///
/// Create it on the thread that runs the event loop; it cannot leave that
/// thread, because on Windows it waits on the creating thread's message
/// queue. Hand [`Self::wake_handle`] or
/// [`Self::waker`] to other threads and to the futures the loop polls.
///
/// A typical turn polls the loop's futures with [`Self::waker`], drains OS
/// input, then calls [`Self::wait_until`] with the loop's next own deadline
/// (an animation frame, a caret blink) or `None`.
///
/// ```
/// use std::time::Duration;
/// use moirai_pal::event_wait::{EventWait, WaitOutcome};
///
/// let wait = EventWait::new()?;
/// let handle = wait.wake_handle();
/// let other = std::thread::spawn(move || handle.wake());
/// assert_eq!(wait.wait(Some(Duration::from_secs(30)))?, WaitOutcome::Woken);
/// # other.join().expect("waking thread");
/// # Ok::<(), std::io::Error>(())
/// ```
///
/// The wait stays on its thread:
///
/// ```compile_fail
/// fn send<T: Send>(_: T) {}
/// send(moirai_pal::event_wait::EventWait::new());
/// ```
///
/// and cannot be shared between threads either:
///
/// ```compile_fail
/// fn share<T: Sync>(_: &T) {}
/// let wait = moirai_pal::event_wait::EventWait::new().expect("event wait");
/// share(&wait);
/// ```
pub struct EventWait {
    signal: Arc<Signal>,
    /// On Windows the signal is tied to this thread's message queue.
    _thread_bound: PhantomData<*const ()>,
}

/// The state a [`WakeHandle`] shares with its [`EventWait`].
struct Signal {
    /// Set by a wake, consumed by a wait. The OS primitive below only ends a
    /// blocked wait; this flag is what the wait reports, so a stale OS signal
    /// is a spurious return that the wait loop absorbs.
    notified: AtomicBool,
    #[cfg(windows)]
    event: super::windows::WakeEvent,
    /// Wakes a blocked wait. A private condition variable rather than the
    /// thread's park token, so the wait neither consumes nor is ended by
    /// another park user's unpark on the same thread.
    #[cfg(not(windows))]
    lock: std::sync::Mutex<()>,
    #[cfg(not(windows))]
    condvar: std::sync::Condvar,
}

impl WakeTarget for Signal {
    fn wake(&self) {
        // AcqRel: the release half publishes the waker's prior writes to the
        // wait that consumes the flag; only the first of coalesced wakes pays
        // for the OS signal.
        if !self.notified.swap(true, Ordering::AcqRel) {
            #[cfg(windows)]
            self.event.set();
            #[cfg(not(windows))]
            {
                // Taking the lock orders this notify after a waiter that
                // checked the flag under it has started waiting, so the
                // notify cannot fall between its check and its wait.
                drop(
                    self.lock
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
                self.condvar.notify_one();
            }
        }
    }
}

/// What one blocking step observed.
enum Blocked {
    /// The wake primitive fired (possibly stale); recheck the flag.
    Signaled,
    /// The thread's GUI queue holds input.
    #[cfg(windows)]
    OsInput,
    /// The step's time elapsed.
    Elapsed,
}

impl EventWait {
    /// Create a wait bound to the calling thread.
    ///
    /// # Errors
    /// On Windows, returns the operating-system error when the wake event
    /// cannot be created. Other targets do not fail.
    pub fn new() -> io::Result<Self> {
        Ok(Self {
            signal: Arc::new(Signal {
                notified: AtomicBool::new(false),
                #[cfg(windows)]
                event: super::windows::WakeEvent::new()?,
                #[cfg(not(windows))]
                lock: std::sync::Mutex::new(()),
                #[cfg(not(windows))]
                condvar: std::sync::Condvar::new(),
            }),
            _thread_bound: PhantomData,
        })
    }

    /// A handle that interrupts this wait from any thread.
    #[must_use]
    pub fn wake_handle(&self) -> WakeHandle {
        let target: Arc<dyn WakeTarget> = Arc::clone(&self.signal) as Arc<dyn WakeTarget>;
        WakeHandle::from_target(target)
    }

    /// A [`Waker`] that interrupts this wait; poll the loop's futures with it.
    #[must_use]
    pub fn waker(&self) -> Waker {
        self.wake_handle().waker()
    }

    /// Wait at most `timeout` (`None`: until a wake or OS input).
    ///
    /// A zero timeout checks once without blocking. Timeouts beyond
    /// [`crate::timer::MAX_TIMER_DURATION`] are clamped to it.
    ///
    /// # Errors
    /// Returns the operating-system error when the native wait fails.
    pub fn wait(&self, timeout: Option<Duration>) -> io::Result<WaitOutcome> {
        self.wait_until(timeout.map(|timeout| clamped_deadline(Instant::now(), timeout)))
    }

    /// Wait until `deadline` (`None`: until a wake or OS input).
    ///
    /// A pending wake is reported before OS input, and both before the
    /// deadline: a deadline already passed still reports a pending wake or
    /// input. The wait never returns [`WaitOutcome::TimedOut`] before the
    /// deadline, even when the native wait's resolution ends it early.
    ///
    /// # Errors
    /// Returns the operating-system error when the native wait fails.
    pub fn wait_until(&self, deadline: Option<Instant>) -> io::Result<WaitOutcome> {
        loop {
            if self.signal.notified.swap(false, Ordering::AcqRel) {
                return Ok(WaitOutcome::Woken);
            }
            let remaining =
                deadline.map(|deadline| deadline.saturating_duration_since(Instant::now()));
            match self.block(remaining)? {
                #[cfg(windows)]
                Blocked::OsInput => return Ok(WaitOutcome::OsInput),
                Blocked::Signaled => {}
                Blocked::Elapsed if remaining.is_some_and(|remaining| remaining.is_zero()) => {
                    return Ok(if self.signal.notified.swap(false, Ordering::AcqRel) {
                        WaitOutcome::Woken
                    } else {
                        WaitOutcome::TimedOut
                    });
                }
                // The native wait ended before the deadline; finish it with
                // a fresh remainder (at least a zero-length check).
                Blocked::Elapsed => {}
            }
        }
    }

    #[cfg(windows)]
    fn block(&self, remaining: Option<Duration>) -> io::Result<Blocked> {
        let milliseconds = remaining.map_or(
            super::INFINITE_MILLISECONDS,
            super::finite_wait_milliseconds,
        );
        Ok(
            match super::windows::wait_message_queue(Some(&self.signal.event), milliseconds)? {
                super::windows::QueueWait::Handle => Blocked::Signaled,
                super::windows::QueueWait::Input => Blocked::OsInput,
                super::windows::QueueWait::Elapsed => Blocked::Elapsed,
            },
        )
    }

    #[cfg(not(windows))]
    #[expect(
        clippy::unnecessary_wraps,
        reason = "the signature is shared with the fallible Windows wait"
    )]
    fn block(&self, remaining: Option<Duration>) -> io::Result<Blocked> {
        // Moirai owns no GUI queue here. The flag is rechecked under the
        // lock, so a wake that lands after the caller's check is not lost; a
        // spurious return is absorbed by the wait loop's recheck.
        if remaining.is_some_and(|remaining| remaining.is_zero()) {
            return Ok(Blocked::Elapsed);
        }
        let guard = self
            .signal
            .lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.signal.notified.load(Ordering::Acquire) {
            return Ok(Blocked::Signaled);
        }
        match remaining {
            Some(remaining) => {
                let (_guard, result) = self
                    .signal
                    .condvar
                    .wait_timeout(guard, remaining)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                Ok(if result.timed_out() {
                    Blocked::Elapsed
                } else {
                    Blocked::Signaled
                })
            }
            None => {
                drop(
                    self.signal
                        .condvar
                        .wait(guard)
                        .unwrap_or_else(std::sync::PoisonError::into_inner),
                );
                Ok(Blocked::Signaled)
            }
        }
    }
}

impl std::fmt::Debug for EventWait {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("EventWait")
            .field("woken", &self.signal.notified.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}
