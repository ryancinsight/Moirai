//! Response framing and persistence rules (RFC 9110 §7.6.1, RFC 9112 §6.3, §9.3).

use std::io;

/// Upper bound on interim (`1xx`) responses skipped before a final response.
///
/// Each interim head also counts against the response byte budget; this
/// bound stops a peer from trickling an endless run of tiny `103`s.
pub(super) const MAX_INTERIM_RESPONSES: usize = 32;

/// Whether `status` is an interim response the client must read past.
///
/// `101 Switching Protocols` is final for this connection (the protocol
/// changes), so it is returned to the caller and never pooled.
pub(super) fn is_skippable_interim(status: u16) -> bool {
    (100..200).contains(&status) && status != 101
}

/// Body framing chosen for a final response.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Framing {
    /// No body (HEAD, 1xx, 204, 304).
    None,
    /// Chunked transfer coding is the final coding.
    Chunked,
    /// Exactly this many body bytes.
    Length(usize),
    /// Body runs until the peer closes the connection.
    UntilClose,
}

/// Connection persistence signals from the response head.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Persistence {
    /// A `close` connection option is present.
    pub(super) close: bool,
    /// A `keep-alive` connection option is present.
    pub(super) keep_alive: bool,
}

/// Collect the `Connection` options of every `Connection` field.
pub(super) fn persistence<'h>(values: impl Iterator<Item = &'h str>) -> Persistence {
    let mut persistence = Persistence::default();
    for token in values.flat_map(|value| value.split(',')).map(str::trim) {
        if token.eq_ignore_ascii_case("close") {
            persistence.close = true;
        } else if token.eq_ignore_ascii_case("keep-alive") {
            persistence.keep_alive = true;
        }
    }
    persistence
}

/// Whether the connection may carry another exchange.
///
/// HTTP/1.1 persists unless `close` is sent; HTTP/1.0 persists only with an
/// explicit `keep-alive` and no `close`.
pub(super) fn reusable(minor_version: u8, persistence: Persistence) -> bool {
    !persistence.close && (minor_version >= 1 || persistence.keep_alive)
}

/// Parse `Content-Length` across every field occurrence.
///
/// Each element must be `1*DIGIT`. Repeated or listed values must all be
/// equal (RFC 9110 §8.6); differing values are an unrecoverable framing error.
pub(super) fn content_length<'h>(
    values: impl Iterator<Item = &'h str>,
) -> io::Result<Option<usize>> {
    let mut length = None;
    for element in values.flat_map(|value| value.split(',')).map(str::trim) {
        let parsed = parse_digits(element).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("malformed Content-Length: {element:?}"),
            )
        })?;
        match length {
            Some(previous) if previous != parsed => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "conflicting Content-Length values",
                ));
            }
            _ => length = Some(parsed),
        }
    }
    Ok(length)
}

fn parse_digits(text: &str) -> Option<usize> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// Whether `chunked` is the final transfer coding across all fields.
pub(super) fn chunked_is_final<'h>(values: impl Iterator<Item = &'h str>) -> bool {
    values
        .flat_map(|value| value.split(','))
        .map(str::trim)
        .filter(|coding| !coding.is_empty())
        .last()
        .is_some_and(|coding| {
            coding
                .split(';')
                .next()
                .unwrap_or_default()
                .trim()
                .eq_ignore_ascii_case("chunked")
        })
}

/// Choose the body framing for a final response (RFC 9112 §6.3).
///
/// Returns the framing and whether the framing itself permits reuse. A
/// `Transfer-Encoding` whose final coding is not `chunked`, or one sent
/// together with any `Content-Length` field (valid or not), ends the
/// connection after this response; so does `Transfer-Encoding` on an
/// HTTP/1.0 message (RFC 9112 §6.1).
pub(super) fn framing(
    bodyless: bool,
    transfer_encoding_present: bool,
    chunked_final: bool,
    content_length_present: bool,
    content_length: Option<usize>,
    minor_version: u8,
) -> (Framing, bool) {
    if bodyless {
        (
            Framing::None,
            !(transfer_encoding_present && minor_version == 0),
        )
    } else if transfer_encoding_present {
        let reusable = chunked_final && !content_length_present && minor_version >= 1;
        if chunked_final {
            (Framing::Chunked, reusable)
        } else {
            (Framing::UntilClose, false)
        }
    } else if let Some(len) = content_length {
        (Framing::Length(len), true)
    } else {
        (Framing::UntilClose, false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn connection_options_are_a_token_list() {
        let close = persistence(["Upgrade, close"].into_iter());
        assert!(close.close);
        let both = persistence(["keep-alive", " CLOSE "].into_iter());
        assert_eq!(
            both,
            Persistence {
                close: true,
                keep_alive: true
            }
        );
        assert!(!persistence(["closed, x-close"].into_iter()).close);
    }

    #[test]
    fn http_1_0_persists_only_with_keep_alive() {
        assert!(!reusable(0, Persistence::default()));
        assert!(reusable(
            0,
            Persistence {
                close: false,
                keep_alive: true
            }
        ));
        assert!(reusable(1, Persistence::default()));
        assert!(!reusable(
            1,
            Persistence {
                close: true,
                keep_alive: true
            }
        ));
    }

    #[test]
    fn content_length_is_strict_digits_and_consistent() {
        assert_eq!(content_length(["5"].into_iter()).ok(), Some(Some(5)));
        assert_eq!(
            content_length(["5, 5", "5"].into_iter()).ok(),
            Some(Some(5))
        );
        assert_eq!(content_length(std::iter::empty()).ok(), Some(None));
        for bad in ["+5", "-1", "", "5a", "0x5", "5 5"] {
            assert!(content_length([bad].into_iter()).is_err(), "{bad:?}");
        }
        assert!(content_length(["5", "6"].into_iter()).is_err());
        assert!(content_length(["5, 6"].into_iter()).is_err());
    }

    #[test]
    fn only_a_final_chunked_coding_frames_by_chunks() {
        assert!(chunked_is_final(["gzip, chunked"].into_iter()));
        assert!(chunked_is_final(["gzip", "Chunked"].into_iter()));
        assert!(!chunked_is_final(["chunked, gzip"].into_iter()));
        assert!(!chunked_is_final(["notchunked"].into_iter()));
        assert!(!chunked_is_final(["x-chunkedish"].into_iter()));
    }

    #[test]
    fn framing_follows_rfc_9112_precedence() {
        let cases = [
            ((true, true, true, true, Some(3), 1), (Framing::None, true)),
            ((true, true, true, false, None, 0), (Framing::None, false)),
            (
                (false, true, true, false, None, 1),
                (Framing::Chunked, true),
            ),
            (
                (false, true, true, true, Some(3), 1),
                (Framing::Chunked, false),
            ),
            // A malformed Content-Length beside Transfer-Encoding still blocks reuse.
            (
                (false, true, true, true, None, 1),
                (Framing::Chunked, false),
            ),
            // Transfer-Encoding on HTTP/1.0 is faulty framing (RFC 9112 §6.1).
            (
                (false, true, true, false, None, 0),
                (Framing::Chunked, false),
            ),
            (
                (false, true, false, true, Some(3), 1),
                (Framing::UntilClose, false),
            ),
            (
                (false, false, false, true, Some(3), 1),
                (Framing::Length(3), true),
            ),
            (
                (false, false, false, false, None, 1),
                (Framing::UntilClose, false),
            ),
        ];
        for ((bodyless, te, chunked, cl_present, cl, minor), expected) in cases {
            assert_eq!(
                framing(bodyless, te, chunked, cl_present, cl, minor),
                expected
            );
        }
    }

    #[test]
    fn interim_statuses_exclude_switching_protocols() {
        assert!(is_skippable_interim(100));
        assert!(is_skippable_interim(103));
        assert!(!is_skippable_interim(101));
        assert!(!is_skippable_interim(200));
    }
}
