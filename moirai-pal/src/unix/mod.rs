//! Unix platform implementations for async I/O.

#[cfg(target_os = "linux")]
pub mod epoll;

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
))]
pub mod kqueue;

use std::io::{self, ErrorKind};
use std::time::{Duration, Instant};

/// How long a platform poll started at `start` may still wait.
///
/// `None` is an infinite wait. `Some(ZERO)` means the timeout already
/// elapsed: poll once without blocking. This is the single place that converts
/// a caller timeout into per-retry waits, so a signal-interrupted syscall
/// (`EINTR`) retries with the remaining budget instead of surfacing as a
/// terminal driver failure.
pub(crate) fn remaining_wait(timeout: Option<Duration>, start: Instant) -> Option<Duration> {
    timeout.map(|duration| {
        duration
            .checked_sub(start.elapsed())
            .filter(|left| *left > Duration::ZERO)
            .unwrap_or(Duration::ZERO)
    })
}

/// What a failed platform poll means for the retry loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WaitOutcome {
    /// `EINTR` with budget remaining (or no deadline): poll again.
    Retry,
    /// `EINTR` after the bounded wait elapsed: report the empty timeout result.
    TimedOut,
    /// Every other error, including `EINTR` on an infinite wait that cannot
    /// expire: report the driver failure.
    Failed,
}

/// Classify a failed `epoll_wait`/`kevent` for the caller's loop.
///
/// A signal landing after the requested wait has already elapsed surfaces as
/// `EINTR`; the caller asked for a bounded wait, so the correct observable
/// result is the empty timeout, not a terminal interruption. Infinite waits
/// always retry, because they cannot expire.
pub(crate) fn classify_wait_error(
    error: &io::Error,
    timeout: Option<Duration>,
    start: Instant,
) -> WaitOutcome {
    if error.kind() != ErrorKind::Interrupted {
        return WaitOutcome::Failed;
    }
    match remaining_wait(timeout, start) {
        None => WaitOutcome::Retry,
        Some(remaining) if remaining > Duration::ZERO => WaitOutcome::Retry,
        Some(_) => WaitOutcome::TimedOut,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn interrupted() -> io::Error {
        io::Error::from(ErrorKind::Interrupted)
    }

    #[test]
    fn an_interruption_with_budget_remaining_retries() {
        let start = Instant::now();
        assert_eq!(
            classify_wait_error(&interrupted(), Some(Duration::from_secs(1)), start),
            WaitOutcome::Retry
        );
    }

    #[test]
    fn an_interruption_after_the_budget_is_a_timeout() {
        assert_eq!(
            classify_wait_error(&interrupted(), Some(Duration::ZERO), Instant::now()),
            WaitOutcome::TimedOut
        );
    }

    #[test]
    fn an_infinite_wait_always_retries_an_interruption() {
        assert_eq!(
            classify_wait_error(&interrupted(), None, Instant::now()),
            WaitOutcome::Retry
        );
    }

    #[test]
    fn a_non_interrupted_error_is_always_reported() {
        let error = io::Error::from(ErrorKind::ConnectionReset);
        assert_eq!(
            classify_wait_error(&error, Some(Duration::ZERO), Instant::now()),
            WaitOutcome::Failed
        );
    }
}
