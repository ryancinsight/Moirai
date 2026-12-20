//! Sealed integer range-stepping contract for zero-allocation parallel ranges.

mod sealed {
    pub trait Sealed {}
}

/// An integer type that [`RangeParIter`](super::RangeParIter) can iterate and
/// bisect without materializing elements into a `Vec` or losing precision.
///
/// Floating-point types are intentionally excluded: past `2^24` (`f32`) or
/// `2^53` (`f64`), adding `1.0` rounds back to the same value and loops forever.
pub trait RangeStep: sealed::Sealed + Copy + Ord + Send + Sync + 'static {
    /// Sequential iterator over a half-open subrange `start..end`.
    type RangeIter: Iterator<Item = Self>;

    /// Construct a sequential iterator over `start..end`.
    fn into_range_iter(start: Self, end: Self) -> Self::RangeIter;

    /// Bisect `start..end` when its length exceeds `threshold`, returning the
    /// midpoint and the left half's length (saturated to `usize::MAX`).
    fn split_range(start: Self, end: Self, threshold: usize) -> Option<(Self, usize)>;
}

macro_rules! impl_unsigned_range_step {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl RangeStep for $ty {
                type RangeIter = std::ops::Range<$ty>;

                #[inline]
                fn into_range_iter(start: Self, end: Self) -> Self::RangeIter {
                    start..end
                }

                #[inline]
                fn split_range(start: Self, end: Self, threshold: usize) -> Option<(Self, usize)> {
                    let threshold_t = <$ty>::try_from(threshold).ok()?;
                    if start >= end {
                        return None;
                    }
                    let diff = end - start;
                    if diff <= threshold_t.max(1) {
                        return None;
                    }
                    let half = diff / 2;
                    Some((start + half, usize::try_from(half).unwrap_or(usize::MAX)))
                }
            }
        )+
    };
}

macro_rules! impl_signed_range_step {
    ($(($ty:ty, $unsigned:ty)),+ $(,)?) => {
        $(
            impl sealed::Sealed for $ty {}

            impl RangeStep for $ty {
                type RangeIter = std::ops::Range<$ty>;

                #[inline]
                fn into_range_iter(start: Self, end: Self) -> Self::RangeIter {
                    start..end
                }

                #[inline]
                fn split_range(start: Self, end: Self, threshold: usize) -> Option<(Self, usize)> {
                    let threshold_u = <$unsigned>::try_from(threshold).ok()?;
                    if start >= end {
                        return None;
                    }
                    let diff: $unsigned = end.abs_diff(start);
                    if diff <= threshold_u.max(1) {
                        return None;
                    }
                    let half = diff / 2;
                    Some((
                        start.wrapping_add_unsigned(half),
                        usize::try_from(half).unwrap_or(usize::MAX),
                    ))
                }
            }
        )+
    };
}

impl_unsigned_range_step!(u8, u16, u32, u64, u128, usize);
impl_signed_range_step!(
    (i8, u8),
    (i16, u16),
    (i32, u32),
    (i64, u64),
    (i128, u128),
    (isize, usize),
);

#[cfg(test)]
mod tests {
    use super::super::{ParallelIterator, RangeParIter};
    use super::RangeStep;

    #[test]
    fn usize_range_bisects_and_matches_closed_form_sum() {
        const N: usize = 200_000;
        let expected =
            u64::try_from(N).expect("fits in u64") * u64::try_from(N - 1).expect("fits in u64") / 2;
        let total = RangeParIter::new(0_usize, N)
            .map(|item| u64::try_from(item).expect("fits in u64"))
            .reduce(|a, b| a + b);
        assert_eq!(total, Some(expected));
    }

    #[test]
    fn signed_and_narrow_ranges_split_safely_without_overflow_or_cycles() {
        assert_eq!(
            RangeStep::split_range(i8::MIN, i8::MAX, 16),
            Some((-1_i8, 127))
        );
        let (mid, _) = RangeStep::split_range(i64::MIN, i64::MAX, 1024).expect("i64 must split");
        assert_eq!(mid, -1_i64);
        assert_eq!(RangeStep::split_range(0_u8, 1_u8, 1024), None);
        assert_eq!(RangeStep::split_range(0_u8, 255_u8, 1024), None);
        assert_eq!(RangeStep::split_range(i8::MIN, i8::MAX, 1024), None);
        assert_eq!(RangeStep::split_range(0_u32, 1_u32, 0), None);
        assert_eq!(
            RangeParIter::new(0_u8, 200_u8)
                .map(u32::from)
                .reduce(|a, b| a + b),
            Some(19_900)
        );
        assert_eq!(
            RangeParIter::new(i8::MIN, i8::MAX)
                .map(i32::from)
                .reduce(|a, b| a + b),
            Some(-255)
        );
        assert_eq!(
            RangeParIter::new(-2_000_i32, 2_000_i32)
                .map(i64::from)
                .reduce(|a, b| a + b),
            Some(-2_000)
        );
        assert!(RangeParIter::new(5_u32, 5_u32).seq_items().is_empty());
        assert!(RangeParIter::new(10_i32, 5_i32).seq_items().is_empty());
        assert_eq!(RangeStep::split_range(5_u32, 5_u32, 1), None);
        assert_eq!(RangeStep::split_range(10_i32, 5_i32, 1), None);
    }
}
