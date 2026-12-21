//! Pure validation for browser file-drop metadata.

use std::io;

// A FileList reports a u32 length; 512 entries cover the largest committed
// Atlas DICOM study while keeping provider-owned metadata and browser handles
// bounded before an application applies its own format policy. Byte storage
// remains governed independently by the 256 MiB consumer batch limit.
#[cfg(any(target_arch = "wasm32", test))]
pub(crate) const MAX_FILE_COUNT: u32 = 512;
// Names and media types are copied into owned Rust strings at the trust
// boundary; these limits bound one event's metadata footprint.
const MAX_FILE_NAME_BYTES: usize = 4_096;
const MAX_MEDIA_TYPE_BYTES: usize = 256;

pub(crate) fn file_name(value: String) -> io::Result<String> {
    bounded_text(value, MAX_FILE_NAME_BYTES, false, "file name")
}

pub(crate) fn media_type(value: String) -> io::Result<String> {
    bounded_text(value, MAX_MEDIA_TYPE_BYTES, true, "media type")
}

/// The largest integer a JavaScript `Number` holds exactly (`2^53 - 1`).
const MAX_SAFE_INTEGER: f64 = 9_007_199_254_740_991.0;

/// A browser-reported size as an exact byte count.
///
/// Above `Number.MAX_SAFE_INTEGER` neighbouring integers share one `Number`,
/// so the reported size is no longer the file's size and is rejected. Every
/// accepted size also fits a `moirai_core::bytes::ByteSize`.
pub(crate) fn parse_size(value: f64) -> io::Result<u64> {
    if !value.is_finite() || value.is_sign_negative() || value.fract() != 0.0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Browser file size is not a finite non-negative integer",
        ));
    }
    if value > MAX_SAFE_INTEGER {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Browser file size cannot be represented exactly",
        ));
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a non-negative integer at most 2^53 - 1 is an exact u64"
    )]
    Ok(value as u64)
}

pub(crate) fn validate_file_count(length: u32) -> io::Result<()> {
    if length > MAX_FILE_COUNT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "Browser file drop exceeds the 512-file bound",
        ));
    }
    Ok(())
}

fn bounded_text(
    value: String,
    maximum: usize,
    allow_empty: bool,
    label: &str,
) -> io::Result<String> {
    if (!allow_empty && value.is_empty()) || value.len() > maximum || value.contains('\0') {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Browser {label} metadata is invalid or exceeds its bound"),
        ));
    }
    Ok(value)
}

#[cfg(test)]
mod tests {
    use super::{
        MAX_FILE_COUNT, MAX_SAFE_INTEGER, file_name, media_type, parse_size, validate_file_count,
    };
    use std::io::ErrorKind;

    #[test]
    fn file_name_validation_preserves_bounded_display_metadata() {
        assert_eq!(
            file_name("scan.dcm".to_owned()).expect("valid name"),
            "scan.dcm"
        );
        assert_eq!(
            file_name("".to_owned())
                .expect_err("empty file names must be rejected")
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            file_name("bad\0name".to_owned())
                .expect_err("NUL in file names must be rejected")
                .kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(
            file_name("x".repeat(4_097))
                .expect_err("oversized file names must be rejected")
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn media_type_allows_unknown_type_but_rejects_unbounded_metadata() {
        assert_eq!(
            media_type(String::new()).expect("unknown type is valid"),
            ""
        );
        assert_eq!(
            media_type("application/dicom".to_owned()).expect("valid type"),
            "application/dicom"
        );
        assert_eq!(
            media_type("x".repeat(257))
                .expect_err("oversized media types must be rejected")
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn file_size_requires_a_finite_integer_representable_by_u64() {
        assert_eq!(parse_size(0.0).expect("zero size"), 0);
        assert_eq!(parse_size(1024.0).expect("integer size"), 1024);
        assert_eq!(
            parse_size(MAX_SAFE_INTEGER).expect("largest exact size"),
            (1 << 53) - 1
        );
        for value in [
            f64::NAN,
            f64::INFINITY,
            -1.0,
            1.5,
            f64::MAX,
            9_007_199_254_740_992.0,
        ] {
            assert_eq!(
                parse_size(value)
                    .expect_err(
                        "non-finite, negative, fractional, or overflowing sizes must be rejected"
                    )
                    .kind(),
                ErrorKind::InvalidInput
            );
        }
    }

    #[test]
    fn file_count_accepts_bound_and_rejects_growth() {
        validate_file_count(MAX_FILE_COUNT).expect("the admitted file-count bound is valid");
        let error = validate_file_count(MAX_FILE_COUNT + 1)
            .expect_err("file metadata growth must remain bounded");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.to_string().contains("512-file bound"));
    }
}
