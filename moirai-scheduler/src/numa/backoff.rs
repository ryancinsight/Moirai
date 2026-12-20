//! Adaptive backoff strategy for work stealing.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::thread;
use std::time::Duration;

/// Lower bound of an [`AdaptiveBackoff`].
///
/// Distinct from [`MaxDelay`], so the two constructor arguments cannot be swapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseDelay(Duration);

impl BaseDelay {
    /// A base delay of `nanos` nanoseconds.
    #[must_use]
    pub const fn from_nanos(nanos: u64) -> Self {
        Self(Duration::from_nanos(nanos))
    }

    /// The delay this bound carries.
    #[must_use]
    pub const fn duration(self) -> Duration {
        self.0
    }
}

/// Upper bound of an [`AdaptiveBackoff`].
///
/// Distinct from [`BaseDelay`], so the two constructor arguments cannot be swapped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaxDelay(Duration);

impl MaxDelay {
    /// A maximum delay of `nanos` nanoseconds.
    #[must_use]
    pub const fn from_nanos(nanos: u64) -> Self {
        Self(Duration::from_nanos(nanos))
    }

    /// The delay this bound carries.
    #[must_use]
    pub const fn duration(self) -> Duration {
        self.0
    }
}

/// Adaptive backoff strategy for work stealing.
#[derive(Debug)]
pub struct AdaptiveBackoff {
    pub(super) base_delay: Duration,
    pub(super) max_delay: Duration,
    /// Current delay in nanoseconds. `AtomicU64` keeps values above `u32::MAX`
    /// intact on 32-bit targets, where `AtomicUsize` would truncate them.
    pub(super) current_delay_ns: AtomicU64,
    pub(super) consecutive_failures: AtomicUsize,
}

const PAUSE_NS_ESTIMATE: u128 = 40;
const SPIN_THRESHOLD_NS: u128 = 1_000;
const SLEEP_THRESHOLD_NS: u128 = 10_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BackoffAction {
    Spin(u32),
    Yield,
    Sleep(Duration),
}

fn backoff_action(delay: Duration) -> BackoffAction {
    let nanos = delay.as_nanos();
    if nanos == 0 {
        BackoffAction::Spin(0)
    } else if nanos < SPIN_THRESHOLD_NS {
        let spins = u32::try_from((nanos / PAUSE_NS_ESTIMATE).max(1)).unwrap_or(u32::MAX);
        BackoffAction::Spin(spins)
    } else if nanos < SLEEP_THRESHOLD_NS {
        BackoffAction::Yield
    } else {
        BackoffAction::Sleep(delay)
    }
}

impl AdaptiveBackoff {
    /// Create a new adaptive backoff strategy.
    ///
    /// ```compile_fail
    /// use moirai_scheduler::numa::{AdaptiveBackoff, BaseDelay, MaxDelay};
    /// let base = BaseDelay::from_nanos(100);
    /// let max = MaxDelay::from_nanos(1_000);
    /// let _ = AdaptiveBackoff::new(max, base);
    /// ```
    pub fn new(base: BaseDelay, max: MaxDelay) -> Self {
        let base_delay = base.duration();
        Self {
            base_delay,
            max_delay: max.duration(),
            current_delay_ns: AtomicU64::new(delay_nanos(base_delay)),
            consecutive_failures: AtomicUsize::new(0),
        }
    }

    /// Record a successful steal operation.
    pub fn record_success(&self) {
        self.consecutive_failures.store(0, Ordering::Relaxed);
        self.current_delay_ns
            .store(delay_nanos(self.base_delay), Ordering::Relaxed);
    }

    /// Record a failed steal operation and increase backoff.
    pub fn record_failure(&self) {
        let failures = self.consecutive_failures.fetch_add(1, Ordering::Relaxed);
        let base_ns = delay_nanos(self.base_delay);
        let max_ns = delay_nanos(self.max_delay);
        let new_delay = if base_ns == 0 {
            0
        } else {
            u32::try_from(failures)
                .ok()
                .and_then(|shift| 1u64.checked_shl(shift))
                .map_or(max_ns, |factor| base_ns.saturating_mul(factor).min(max_ns))
        };
        self.current_delay_ns.store(new_delay, Ordering::Relaxed);
    }

    /// Get the current backoff delay.
    pub fn current_delay(&self) -> Duration {
        Duration::from_nanos(self.current_delay_ns.load(Ordering::Relaxed))
    }

    /// Perform backoff delay.
    pub fn backoff(&self) {
        match backoff_action(self.current_delay()) {
            BackoffAction::Spin(spins) => {
                for _ in 0..spins {
                    std::hint::spin_loop();
                }
            }
            BackoffAction::Yield => thread::yield_now(),
            BackoffAction::Sleep(delay) => thread::sleep(delay),
        }
    }
}

impl Default for AdaptiveBackoff {
    fn default() -> Self {
        Self::new(BaseDelay::from_nanos(100), MaxDelay::from_nanos(1_000_000))
    }
}

/// Nanoseconds of a duration that was built from a `u64` nanosecond count.
///
/// `Duration::from_nanos` only accepts `u64`, so this cast is the identity for
/// every delay the previous constructor could store.
#[inline]
fn delay_nanos(duration: Duration) -> u64 {
    duration.as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::{AdaptiveBackoff, BackoffAction, BaseDelay, MaxDelay, backoff_action};
    use std::time::Duration;

    #[test]
    fn delay_grows_geometrically_saturates_at_cap_and_resets() {
        // base = 100ns, cap = 1000ns. `record_failure` uses the failure count
        // BEFORE the increment, so after the k-th failure the delay is
        // base * 2^(k-1), clamped to the cap.
        let backoff = AdaptiveBackoff::new(BaseDelay::from_nanos(100), MaxDelay::from_nanos(1000));
        assert_eq!(backoff.current_delay(), Duration::from_nanos(100)); // initial == base

        backoff.record_failure(); // 100 * 2^0
        assert_eq!(backoff.current_delay(), Duration::from_nanos(100));
        backoff.record_failure(); // 100 * 2^1
        assert_eq!(backoff.current_delay(), Duration::from_nanos(200));
        backoff.record_failure(); // 100 * 2^2
        assert_eq!(backoff.current_delay(), Duration::from_nanos(400));
        backoff.record_failure(); // 100 * 2^3
        assert_eq!(backoff.current_delay(), Duration::from_nanos(800));
        backoff.record_failure(); // 100 * 2^4 = 1600 -> clamped to 1000
        assert_eq!(backoff.current_delay(), Duration::from_nanos(1000));

        backoff.record_success(); // resets to base
        assert_eq!(backoff.current_delay(), Duration::from_nanos(100));
    }

    #[test]
    fn pathological_base_saturates_without_overflow() {
        // base near u64::MAX * the 2^failures factor would overflow; the
        // saturating multiply must clamp to the cap rather than panic under
        // overflow-checks.
        let backoff = AdaptiveBackoff::new(
            BaseDelay::from_nanos(u64::MAX),
            MaxDelay::from_nanos(u64::MAX),
        );
        for _ in 0..20 {
            backoff.record_failure();
        }
        assert_eq!(backoff.current_delay(), Duration::from_nanos(u64::MAX));
    }

    #[test]
    fn default_reaches_max_delay_and_sleep_band() {
        let backoff = AdaptiveBackoff::default();
        for _ in 0..15 {
            backoff.record_failure();
        }
        assert_eq!(backoff.current_delay(), Duration::from_millis(1));
        assert_eq!(
            backoff_action(backoff.current_delay()),
            BackoffAction::Sleep(Duration::from_millis(1))
        );
    }

    #[test]
    fn backoff_action_boundaries_cover_spin_yield_and_sleep() {
        assert_eq!(
            backoff_action(Duration::from_nanos(0)),
            BackoffAction::Spin(0)
        );
        assert_eq!(
            backoff_action(Duration::from_nanos(20)),
            BackoffAction::Spin(1)
        );
        assert_eq!(
            backoff_action(Duration::from_nanos(100)),
            BackoffAction::Spin(2)
        );
        assert_eq!(
            backoff_action(Duration::from_nanos(800)),
            BackoffAction::Spin(20)
        );
        assert_eq!(
            backoff_action(Duration::from_nanos(999)),
            BackoffAction::Spin(24)
        );
        assert_eq!(
            backoff_action(Duration::from_nanos(1_000)),
            BackoffAction::Yield
        );
        assert_eq!(
            backoff_action(Duration::from_nanos(9_999)),
            BackoffAction::Yield
        );
        assert_eq!(
            backoff_action(Duration::from_nanos(10_000)),
            BackoffAction::Sleep(Duration::from_nanos(10_000))
        );
        assert_eq!(
            backoff_action(Duration::from_millis(1)),
            BackoffAction::Sleep(Duration::from_millis(1))
        );
    }

    #[test]
    fn extreme_failure_counts_preserve_zero_and_reach_u64_max() {
        let zero = AdaptiveBackoff::new(BaseDelay::from_nanos(0), MaxDelay::from_nanos(1_000_000));
        let growing =
            AdaptiveBackoff::new(BaseDelay::from_nanos(1), MaxDelay::from_nanos(u64::MAX));
        for _ in 0..72 {
            zero.record_failure();
            growing.record_failure();
        }
        assert_eq!(zero.current_delay(), Duration::ZERO);
        assert_eq!(growing.current_delay(), Duration::from_nanos(u64::MAX));
    }

    #[test]
    fn delay_above_u32_max_nanos_round_trips() {
        let nanos = u64::from(u32::MAX) + 10;
        let backoff =
            AdaptiveBackoff::new(BaseDelay::from_nanos(nanos), MaxDelay::from_nanos(u64::MAX));
        assert_eq!(backoff.current_delay(), Duration::from_nanos(nanos));
    }

    #[test]
    fn default_bounds_match_the_historical_nanosecond_pair() {
        let backoff = AdaptiveBackoff::default();
        assert_eq!(backoff.base_delay, Duration::from_nanos(100));
        assert_eq!(backoff.max_delay, Duration::from_nanos(1_000_000));
    }
}
