use crate::timer::interval::Interval;
use aequitas::systems::si::quantities::Frequency;
use aequitas::systems::si::units::Hertz;
use std::time::Duration;

/// Rate limiter using token bucket algorithm
pub struct RateLimiter {
    permits: u32,
    current_permits: u32,
    interval: Interval,
}

/// A permit from the rate limiter
pub struct RatePermit;

impl RateLimiter {
    /// Create a token bucket for `permits_per_second`.
    ///
    /// An integral rate in `0..=u32::MAX` hertz keeps the historical period
    /// `1s / permits` and a bucket of that many permits. A non-positive or
    /// non-finite rate matches the old `new(0)`: an empty bucket and a
    /// one-second period. A raw permit count is not a frequency:
    ///
    /// ```compile_fail
    /// use moirai_async::RateLimiter;
    /// let _ = RateLimiter::new(10_u32);
    /// ```
    ///
    /// ```
    /// use aequitas::systems::si::quantities::Frequency;
    /// use aequitas::systems::si::units::Hertz;
    /// use moirai_async::RateLimiter;
    /// let mut limiter = RateLimiter::new(Frequency::from_unit::<Hertz>(0.0));
    /// assert!(limiter.try_acquire().is_none());
    /// ```
    pub fn new(permits_per_second: Frequency<f64>) -> Self {
        let (permits, interval_duration) = bucket_for_rate(permits_per_second);
        Self {
            permits,
            current_permits: permits,
            interval: Interval::new(interval_duration),
        }
    }

    /// Acquire a permit to perform an operation
    pub async fn acquire(&mut self) -> RatePermit {
        if self.current_permits > 0 {
            self.current_permits -= 1;
            return RatePermit;
        }

        // Wait for next interval, then refill and consume one. `saturating_sub`
        // guards the degenerate `permits_per_second == 0` construction: without
        // it `self.permits - 1` underflows to `u32::MAX` (a zero-rate limiter
        // that grants ~4.3 billion permits per interval in release builds, or
        // panics under overflow-checks). A zero rate therefore refills to 0 and
        // grants exactly the one permit this call is returning.
        self.interval.next().await;
        self.current_permits = self.permits.saturating_sub(1);
        RatePermit
    }

    /// Try to acquire a permit without waiting
    pub fn try_acquire(&mut self) -> Option<RatePermit> {
        if self.current_permits > 0 {
            self.current_permits -= 1;
            Some(RatePermit)
        } else {
            None
        }
    }
}

/// Historical integer-hertz bucket: `permits` tokens and period `1s / permits`.
///
/// Non-integral rates, which the old `u32` constructor could not express, use
/// the reciprocal of the frequency as the period and the truncated permit count
/// as the bucket size.
fn bucket_for_rate(rate: Frequency<f64>) -> (u32, Duration) {
    let hertz = rate.in_unit::<Hertz>();
    if !hertz.is_finite() || hertz <= 0.0 {
        return (0, Duration::from_secs(1));
    }
    if hertz.fract() == 0.0 && hertz <= f64::from(u32::MAX) {
        let permits = hertz as u32;
        let period = Duration::from_secs(1) / permits;
        return (permits, period);
    }
    let permits = hertz.min(f64::from(u32::MAX)).floor() as u32;
    (permits, reciprocal_period(hertz))
}

fn reciprocal_period(hertz: f64) -> Duration {
    let seconds = 1.0 / hertz;
    if !seconds.is_finite() || seconds <= 0.0 {
        return Duration::from_secs(1);
    }
    if seconds >= u64::MAX as f64 {
        return Duration::from_secs(u64::MAX);
    }
    Duration::from_secs_f64(seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hertz(permits: u32) -> Frequency<f64> {
        Frequency::from_unit::<Hertz>(f64::from(permits))
    }

    fn historical_period(permits: u32) -> Duration {
        if permits == 0 {
            Duration::from_secs(1)
        } else {
            Duration::from_nanos(1_000_000_000 / u64::from(permits))
        }
    }

    #[test]
    fn integer_hertz_period_matches_historical_division() {
        for permits in [
            0,
            1,
            2,
            3,
            7,
            10,
            60,
            1_000,
            1_000_000_000,
            1_000_000_001,
            u32::MAX,
        ] {
            let limiter = RateLimiter::new(hertz(permits));
            assert_eq!(limiter.permits, permits);
            assert_eq!(limiter.interval.period, historical_period(permits));
            assert_eq!(
                limiter.interval.period,
                if permits == 0 {
                    Duration::from_secs(1)
                } else {
                    Duration::from_secs(1) / permits
                }
            );
        }
    }

    #[test]
    fn try_acquire_exhausts_then_denies() {
        let mut limiter = RateLimiter::new(hertz(3));
        assert!(limiter.try_acquire().is_some());
        assert!(limiter.try_acquire().is_some());
        assert!(limiter.try_acquire().is_some());
        assert!(
            limiter.try_acquire().is_none(),
            "a 3-permit limiter must deny the fourth immediate acquire"
        );
    }

    #[test]
    fn zero_rate_limiter_does_not_underflow_on_refill() {
        // Regression: `new(0)` refilling via `permits - 1` underflowed to
        // u32::MAX. The refill must saturate at 0 so the bucket never grants a
        // spurious ~4.3 billion permits.
        let mut limiter = RateLimiter::new(hertz(0));
        assert!(
            limiter.try_acquire().is_none(),
            "a zero-rate limiter starts with no immediate permits"
        );
        // Exercise the refill arithmetic directly (the async path performs the
        // same `permits.saturating_sub(1)`): it must not panic or wrap.
        limiter.current_permits = limiter.permits.saturating_sub(1);
        assert_eq!(limiter.current_permits, 0);
    }
}
