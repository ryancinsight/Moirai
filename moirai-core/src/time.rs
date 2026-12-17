//! Atomic storage for a wall-clock [`Duration`].
//!
//! Moirai's executor and reactor clocks are operating-system monotonic time.
//! Those intervals stay [`Duration`](core::time::Duration). This cell keeps the
//! historical `AtomicU64` nanosecond representation so a value that already fit
//! in `u64` nanoseconds round-trips exactly.

use core::sync::atomic::{AtomicU64, Ordering};
use core::time::Duration;

/// Atomic cell of a [`Duration`], stored as nanoseconds.
///
/// `store` and `fetch_add` keep `duration.as_nanos() as u64`: the low 64 bits,
/// matching the previous raw `AtomicU64` fields. [`Duration::from_nanos`] of
/// that count is returned by [`Self::load`].
#[derive(Debug)]
pub struct AtomicDuration {
    nanos: AtomicU64,
}

impl AtomicDuration {
    /// Store `duration`, keeping the low 64 bits of its nanosecond count.
    #[must_use]
    pub const fn new(duration: Duration) -> Self {
        Self {
            nanos: AtomicU64::new(nanos_u64(duration)),
        }
    }

    /// Load the stored duration.
    #[must_use]
    pub fn load(&self, order: Ordering) -> Duration {
        Duration::from_nanos(self.nanos.load(order))
    }

    /// Store `duration`.
    pub fn store(&self, duration: Duration, order: Ordering) {
        self.nanos.store(nanos_u64(duration), order);
    }

    /// Add `duration` and return the previous value.
    ///
    /// The nanosecond count wraps on overflow, matching [`AtomicU64::fetch_add`].
    pub fn fetch_add(&self, duration: Duration, order: Ordering) -> Duration {
        Duration::from_nanos(self.nanos.fetch_add(nanos_u64(duration), order))
    }
}

impl Default for AtomicDuration {
    fn default() -> Self {
        Self::new(Duration::ZERO)
    }
}

/// Low 64 bits of `duration`'s nanosecond count.
///
/// Identical to the cast the previous `AtomicU64` call sites performed.
#[inline]
const fn nanos_u64(duration: Duration) -> u64 {
    duration.as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_matches_raw_nanosecond_truncation() {
        let samples = [
            Duration::ZERO,
            Duration::from_nanos(1),
            Duration::from_nanos(1_000),
            Duration::from_micros(10_000),
            Duration::from_millis(1),
            Duration::from_secs(1),
            Duration::from_nanos(u64::MAX),
        ];
        for duration in samples {
            let stored = nanos_u64(duration);
            let cell = AtomicDuration::new(duration);
            assert_eq!(cell.load(Ordering::Relaxed), Duration::from_nanos(stored));
            cell.store(duration, Ordering::Relaxed);
            assert_eq!(nanos_u64(cell.load(Ordering::Relaxed)), stored);
        }
    }

    #[test]
    fn fetch_add_matches_wrapping_u64_nanoseconds() {
        let cell = AtomicDuration::new(Duration::from_nanos(40));
        let previous = cell.fetch_add(Duration::from_nanos(2), Ordering::Relaxed);
        assert_eq!(previous, Duration::from_nanos(40));
        assert_eq!(cell.load(Ordering::Relaxed), Duration::from_nanos(42));

        let cell = AtomicDuration::new(Duration::from_nanos(u64::MAX));
        let previous = cell.fetch_add(Duration::from_nanos(1), Ordering::Relaxed);
        assert_eq!(previous, Duration::from_nanos(u64::MAX));
        assert_eq!(cell.load(Ordering::Relaxed), Duration::from_nanos(0));
    }
}
