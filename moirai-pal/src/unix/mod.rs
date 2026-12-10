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
    match timeout {
        None => None,
        Some(duration) => Some(
            duration
                .checked_sub(start.elapsed())
                .filter(|left| *left > Duration::ZERO)
                .unwrap_or(Duration::ZERO),
        ),
    }
}

/// Whether a failed platform poll may retry instead of reporting the error.
///
/// Only `Interrupted` errors with remaining budget (or no deadline) retry; an
/// exhausted timeout reports the interruption instead of spinning forever.
pub(crate) fn retry_interrupted(
    error: &io::Error,
    timeout: Option<Duration>,
    start: Instant,
) -> bool {
    if error.kind() != ErrorKind::Interrupted {
        return false;
    }
    match remaining_wait(timeout, start) {
        // An infinite wait always has more time to give.
        None => true,
        Some(remaining) => remaining > Duration::ZERO,
    }
}
