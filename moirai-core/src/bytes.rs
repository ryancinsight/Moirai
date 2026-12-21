//! Byte budgets as aequitas [`Information`].
//!
//! Moirai's memory, I/O and protocol limits are byte counts. [`ByteSize`] carries
//! one as `Information` stored exactly in integer bits, so a budget never rounds
//! through `f64` (aequitas#223). The canonical unit is the bit, so a
//! `ByteSize` holds at most `u64::MAX / 8` bytes, about 2 EiB.
//!
//! Build one with [`byte_size`] or [`try_byte_size`], or from any whole number
//! of an aequitas information unit with `ByteSize::try_from_unit`. Read the
//! count back with [`byte_count`], or [`byte_count_u64`] for counts that may
//! exceed the target's `usize`.
//!
//! ```
//! use moirai_core::bytes::{byte_count, byte_size};
//!
//! let budget = byte_size(16 * 1024);
//! assert_eq!(byte_count(budget), Ok(16 * 1024));
//! ```

use core::fmt;

use aequitas::quantity::IntegerUnitError;
pub use aequitas::systems::si::quantities::Information;
pub use aequitas::systems::si::units::Byte;

/// A byte budget: [`Information`] stored as an exact integer count of bits.
pub type ByteSize = Information<u64>;

/// The largest byte count a [`ByteSize`] can hold.
pub const MAX_BYTES: u64 = u64::MAX / 8;

/// A byte count could not be carried as a [`ByteSize`], or read back from one.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ByteSizeError {
    /// The count is above [`MAX_BYTES`], or the bytes do not fit the target's
    /// `usize`.
    TooLarge,
    /// The size is not a whole number of bytes.
    NotWholeBytes,
}

impl fmt::Display for ByteSizeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::TooLarge => "byte size does not fit the byte budget",
            Self::NotWholeBytes => "byte size is not a whole number of bytes",
        })
    }
}

impl core::error::Error for ByteSizeError {}

#[cfg(feature = "std")]
impl From<ByteSizeError> for std::io::Error {
    fn from(error: ByteSizeError) -> Self {
        Self::new(std::io::ErrorKind::InvalidInput, error)
    }
}

/// The error of a conversion at the `Byte` scale.
///
/// Private on purpose: the mapping holds only for `Byte`, whose scale is the
/// integer 8, so `NonIntegerScale` cannot occur and the remaining failure is an
/// overflow of the bit count.
fn from_byte_unit_error(error: IntegerUnitError) -> ByteSizeError {
    match error {
        IntegerUnitError::NotDivisible => ByteSizeError::NotWholeBytes,
        _ => ByteSizeError::TooLarge,
    }
}

/// A [`ByteSize`] of `count` bytes.
///
/// # Errors
///
/// Returns [`ByteSizeError::TooLarge`] when `count` exceeds [`MAX_BYTES`].
#[inline]
pub fn try_byte_size(count: u64) -> Result<ByteSize, ByteSizeError> {
    ByteSize::try_from_unit::<Byte>(count).map_err(from_byte_unit_error)
}

/// A [`ByteSize`] of `count` bytes, from an in-memory count.
///
/// # Errors
///
/// Returns [`ByteSizeError::TooLarge`] when `count` exceeds [`MAX_BYTES`], as
/// a `usize::MAX` "no limit" value does on a 64-bit target.
#[inline]
pub fn try_byte_size_usize(count: usize) -> Result<ByteSize, ByteSizeError> {
    u64::try_from(count)
        .map_err(|_| ByteSizeError::TooLarge)
        .and_then(try_byte_size)
}

/// A [`ByteSize`] of `count` bytes, for counts that fit in memory.
///
/// # Panics
///
/// Panics if `count` exceeds [`MAX_BYTES`], which a `usize` can only do on a
/// 64-bit target above 2 EiB.
#[inline]
#[must_use]
pub fn byte_size(count: usize) -> ByteSize {
    match try_byte_size_usize(count) {
        Ok(size) => size,
        Err(error) => panic!("{count} bytes: {error}"),
    }
}

/// The whole number of bytes in `size`.
///
/// # Errors
///
/// Returns [`ByteSizeError::NotWholeBytes`] when `size` is not a multiple of
/// eight bits.
#[inline]
pub fn byte_count_u64(size: ByteSize) -> Result<u64, ByteSizeError> {
    size.try_in_unit::<Byte>().map_err(from_byte_unit_error)
}

/// The whole number of bytes in `size`, as a `usize`.
///
/// # Errors
///
/// Returns [`ByteSizeError::NotWholeBytes`] when `size` is not a multiple of
/// eight bits, and [`ByteSizeError::TooLarge`] when the count does not fit in
/// `usize`.
#[inline]
pub fn byte_count(size: ByteSize) -> Result<usize, ByteSizeError> {
    usize::try_from(byte_count_u64(size)?).map_err(|_| ByteSizeError::TooLarge)
}

#[cfg(test)]
mod tests {
    use super::*;
    use aequitas::systems::si::units::Bit;

    #[test]
    fn byte_counts_round_trip_exactly_above_f64_precision() {
        let count = (1_u64 << 53) + 1;
        assert_eq!(
            byte_count_u64(try_byte_size(count).expect("2^53 + 1 bytes fit")),
            Ok(count)
        );
        assert_eq!(
            try_byte_size(MAX_BYTES).map(byte_count_u64),
            Ok(Ok(MAX_BYTES))
        );
    }

    #[test]
    fn oversized_and_partial_byte_sizes_are_rejected() {
        assert_eq!(try_byte_size(MAX_BYTES + 1), Err(ByteSizeError::TooLarge));
        let bits = ByteSize::try_from_unit::<Bit>(12).expect("twelve bits fit");
        assert_eq!(byte_count(bits), Err(ByteSizeError::NotWholeBytes));
    }

    #[test]
    fn byte_sizes_order_by_their_count() {
        assert!(byte_size(1024) < byte_size(1025));
        assert_eq!(byte_size(0), ByteSize::default());
    }
}
