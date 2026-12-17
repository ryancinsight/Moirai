//! Browser animation-frame time points.
//!
//! `DOMHighResTimeStamp` is milliseconds since the page's time origin, not a
//! frame delta and not a Unix instant. [`AnimationTimestamp`] keeps that point
//! distinct from a [`Duration`].

use std::time::Duration;

/// A `DOMHighResTimeStamp`: milliseconds since the page time origin.
///
/// The value is a time point. [`Self::since`] is the only way to turn two
/// points into a duration, so a frame timestamp cannot be passed where a
/// frame delta was expected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AnimationTimestamp {
    millis_since_origin: f64,
}

impl AnimationTimestamp {
    /// Build a timestamp from a finite `DOMHighResTimeStamp`.
    ///
    /// Returns `None` when `millis_since_origin` is NaN or infinite. The
    /// browser reports those as malformed frame times.
    #[must_use]
    pub fn from_dom_millis(millis_since_origin: f64) -> Option<Self> {
        if millis_since_origin.is_finite() {
            Some(Self {
                millis_since_origin,
            })
        } else {
            None
        }
    }

    /// Milliseconds since the page time origin, the original DOM value.
    #[must_use]
    pub const fn millis_since_origin(self) -> f64 {
        self.millis_since_origin
    }

    /// Elapsed time from `earlier` to `self`.
    ///
    /// A non-finite or negative difference is [`Duration::ZERO`]. The page
    /// clock is monotonic, so a negative difference is a caller swap, not a
    /// backwards frame.
    #[must_use]
    pub fn since(self, earlier: Self) -> Duration {
        duration_from_dom_millis(self.millis_since_origin - earlier.millis_since_origin)
    }
}

/// Convert a DOM millisecond delta into a [`Duration`].
///
/// One second is [`Duration::from_secs`]`(1)`, so the millisecond scale is
/// that duration's millisecond count rather than a handwritten factor.
fn duration_from_dom_millis(delta_ms: f64) -> Duration {
    if !delta_ms.is_finite() || delta_ms <= 0.0 {
        return Duration::ZERO;
    }
    let millis_per_second = Duration::from_secs(1).as_millis() as u32;
    if millis_per_second == 0 {
        return Duration::ZERO;
    }
    let seconds = delta_ms / f64::from(millis_per_second);
    if !seconds.is_finite() || seconds <= 0.0 {
        return Duration::ZERO;
    }
    if seconds >= u64::MAX as f64 {
        return Duration::from_secs(u64::MAX);
    }
    Duration::from_secs_f64(seconds)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timestamp(millis: f64) -> AnimationTimestamp {
        AnimationTimestamp::from_dom_millis(millis).expect("finite DOM timestamp")
    }

    #[test]
    fn rejects_non_finite_dom_values() {
        assert!(AnimationTimestamp::from_dom_millis(f64::NAN).is_none());
        assert!(AnimationTimestamp::from_dom_millis(f64::INFINITY).is_none());
        assert!(AnimationTimestamp::from_dom_millis(f64::NEG_INFINITY).is_none());
    }

    #[test]
    fn since_matches_millisecond_duration() {
        let origin = timestamp(0.0);
        assert_eq!(timestamp(1_000.0).since(origin), Duration::from_secs(1));
        assert_eq!(
            timestamp(1.0).since(origin),
            Duration::from_nanos(1_000_000)
        );
        assert_eq!(
            timestamp(1_500.5).since(timestamp(1_500.0)),
            Duration::from_nanos(500_000)
        );
    }

    #[test]
    fn since_is_zero_when_the_later_point_is_not_after() {
        let earlier = timestamp(20.0);
        let later = timestamp(30.0);
        assert_eq!(earlier.since(later), Duration::ZERO);
        assert_eq!(later.since(later), Duration::ZERO);
    }

    #[test]
    fn millis_round_trip_the_dom_value() {
        let frame = timestamp(16.5);
        assert_eq!(frame.millis_since_origin(), 16.5);
    }
}
