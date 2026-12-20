use crate::timer::clamped_deadline;
use crate::timer::delay::Delay;
use aequitas::systems::si::quantities::Frequency;
use aequitas::systems::si::units::Hertz;
use std::time::{Duration, Instant};

/// Rate limiter using a lazy elapsed-time token bucket.
pub struct RateLimiter {
    rate_per_sec: f64,
    capacity: f64,
    tokens: f64,
    last_refill: Instant,
}

/// A permit from the rate limiter
pub struct RatePermit;

impl RateLimiter {
    /// Create a token bucket for `permits_per_second`.
    ///
    /// Tokens refill lazily from elapsed time at `permits_per_second`, capped
    /// at the bucket capacity (one second of rate, clamped to `[1, u32::MAX]`).
    /// A non-positive or non-finite rate starts empty and grants one permit per
    /// second from [`Self::acquire`]. A raw permit count is not a frequency:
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
        let hertz = permits_per_second.in_unit::<Hertz>();
        let (rate_per_sec, capacity, tokens) = if !hertz.is_finite() || hertz <= 0.0 {
            (0.0, 0.0, 0.0)
        } else {
            let cap = hertz.min(f64::from(u32::MAX)).max(1.0);
            (hertz, cap, hertz.floor().min(cap))
        };
        Self {
            rate_per_sec,
            capacity,
            tokens,
            last_refill: Instant::now(),
        }
    }

    fn refill_at(&mut self, now: Instant) {
        let elapsed = now
            .saturating_duration_since(self.last_refill)
            .as_secs_f64();
        if elapsed > 0.0 {
            self.tokens = (self.tokens + elapsed * self.rate_per_sec).min(self.capacity);
            self.last_refill = now;
        }
    }

    fn try_acquire_or_wait_at(&mut self, now: Instant) -> Result<RatePermit, Duration> {
        if self.rate_per_sec <= 0.0 {
            return Err(Duration::from_secs(1));
        }
        self.refill_at(now);
        if self.tokens >= 1.0 {
            self.tokens -= 1.0;
            return Ok(RatePermit);
        }
        let wait_secs = (1.0 - self.tokens) / self.rate_per_sec;
        let wait = Duration::try_from_secs_f64(wait_secs)
            .unwrap_or(Duration::MAX)
            .max(Duration::from_nanos(1));
        Err(wait)
    }

    /// Acquire a permit, waiting only when the bucket has fewer than one token.
    pub async fn acquire(&mut self) -> RatePermit {
        if self.rate_per_sec <= 0.0 {
            Delay::new(Duration::from_secs(1)).await;
            return RatePermit;
        }
        loop {
            let now = Instant::now();
            match self.try_acquire_or_wait_at(now) {
                Ok(permit) => return permit,
                Err(wait) => Delay::until(clamped_deadline(now, wait)).await,
            }
        }
    }

    /// Try to acquire a permit without waiting.
    pub fn try_acquire(&mut self) -> Option<RatePermit> {
        self.try_acquire_or_wait_at(Instant::now()).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hertz(permits: f64) -> Frequency<f64> {
        Frequency::from_unit::<Hertz>(permits)
    }

    #[test]
    fn try_acquire_exhausts_then_denies() {
        let mut limiter = RateLimiter::new(hertz(3.0));
        assert!(limiter.try_acquire().is_some());
        assert!(limiter.try_acquire().is_some());
        assert!(limiter.try_acquire().is_some());
        assert!(
            limiter.try_acquire().is_none(),
            "a 3-permit limiter must deny the fourth immediate acquire"
        );
    }

    #[test]
    fn zero_rate_limiter_starts_empty_and_waits_one_second() {
        let mut limiter = RateLimiter::new(hertz(0.0));
        assert!(limiter.try_acquire().is_none());
        assert_eq!(limiter.tokens, 0.0);
        assert_eq!(
            limiter.try_acquire_or_wait_at(limiter.last_refill).err(),
            Some(Duration::from_secs(1))
        );
    }

    #[test]
    fn virtual_clock_sustained_rate_and_burst_cap() {
        let base = Instant::now();
        for (p, max_expected) in [(1.0, 2u64), (10.0, 20), (100.0, 200), (1_000.0, 2_000)] {
            let mut rl = RateLimiter::new(hertz(p));
            rl.last_refill = base;
            let mut now = base;
            let mut granted = 0u64;
            while now.duration_since(base) < Duration::from_secs(1) {
                match rl.try_acquire_or_wait_at(now) {
                    Ok(_) => granted += 1,
                    Err(wait) => now += wait,
                }
            }
            assert!(granted <= max_expected, "rate {p} granted {granted} in 1s");
        }
        // High rate above 1e9 Hz waits cleanly without zero-period collapse.
        let mut fast = RateLimiter::new(hertz(2_000_000_000.0));
        fast.last_refill = base;
        fast.tokens = 0.0;
        assert_eq!(
            fast.try_acquire_or_wait_at(base).err(),
            Some(Duration::from_nanos(1))
        );
        // Sub-1 Hz grants one permit per 2s.
        let mut slow = RateLimiter::new(hertz(0.5));
        slow.last_refill = base;
        assert!(slow.try_acquire_or_wait_at(base).is_err());
        assert!(
            slow.try_acquire_or_wait_at(base + Duration::from_secs(2))
                .is_ok()
        );
        // 10 s idle at 10 Hz caps immediate burst at 10, never 1010.
        let mut idle = RateLimiter::new(hertz(10.0));
        idle.last_refill = base;
        idle.tokens = 0.0;
        let after = base + Duration::from_secs(10);
        let mut burst = 0u32;
        while idle.try_acquire_or_wait_at(after).is_ok() {
            burst += 1;
        }
        assert_eq!(burst, 10);
        for tiny in [1e-25, f64::MIN_POSITIVE] {
            let mut rl = RateLimiter::new(hertz(tiny));
            assert_eq!(
                rl.try_acquire_or_wait_at(rl.last_refill).err(),
                Some(Duration::MAX)
            );
        }
    }

    #[test]
    fn async_acquire_matches_configured_rate() {
        let exec = crate::executor::AsyncExecutor::new().expect("executor");
        exec.block_on(async {
            let mut rl = RateLimiter::new(hertz(20.0));
            while rl.try_acquire().is_some() {}
            let end = Instant::now() + Duration::from_millis(200);
            let mut count = 0u32;
            while Instant::now() < end {
                let _ = rl.acquire().await;
                count += 1;
            }
            assert!(
                (1..=8).contains(&count),
                "expected 1..=8 permits in 200ms, got {count}"
            );
        });
    }
}
