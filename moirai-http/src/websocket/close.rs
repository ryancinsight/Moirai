//! Validated peer-close observations and WebSocket protocol errors.

use std::fmt;
use std::io;

/// A complete, validated RFC 6455 close frame received from the peer.
///
/// [`super::WebSocketStream::recv_message`] retains `UnexpectedEof` as its I/O
/// category and stores this typed cause in [`io::Error::get_ref`]. Truncated
/// frames never carry this cause. An empty close payload has no status code.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WebSocketPeerClosed {
    code: Option<u16>,
    reason: String,
}

impl WebSocketPeerClosed {
    /// Validated wire status, absent when the close payload is empty.
    pub const fn code(&self) -> Option<u16> {
        self.code
    }

    /// Validated UTF-8 close reason from the peer.
    pub fn reason(&self) -> &str {
        &self.reason
    }
}

impl fmt::Display for WebSocketPeerClosed {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        // Retain the established diagnostic; structured fields carry context.
        formatter.write_str("WebSocket peer closed the connection")
    }
}

impl std::error::Error for WebSocketPeerClosed {}

// A borrowed validated payload avoids allocation for locally sent close frames.
// Only this leaf constructs it, so conversion cannot fabricate validated fields.
pub(super) struct ClosePayload<'a> {
    code: Option<u16>,
    reason: &'a str,
}

impl From<ClosePayload<'_>> for WebSocketPeerClosed {
    fn from(payload: ClosePayload<'_>) -> Self {
        Self {
            code: payload.code,
            // io::Error owns a 'static cause after its frame buffer is released.
            reason: payload.reason.to_owned(),
        }
    }
}

pub(super) fn parse_close_payload(payload: &[u8]) -> io::Result<ClosePayload<'_>> {
    match payload {
        [] => Ok(ClosePayload {
            code: None,
            reason: "",
        }),
        [_] => Err(protocol_error("WebSocket close payload has one byte")),
        [high, low, reason @ ..] => {
            let code = u16::from_be_bytes([*high, *low]);
            if !matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999) {
                return Err(protocol_error("WebSocket close code is reserved"));
            }
            let reason = std::str::from_utf8(reason)
                .map_err(|_| protocol_error("WebSocket close reason is not UTF-8"))?;
            Ok(ClosePayload {
                code: Some(code),
                reason,
            })
        }
    }
}

pub(super) fn protocol_error(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_code_validation_uses_rfc6455_allow_list() {
        for valid in [
            1000u16, 1001, 1002, 1003, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014, 3000, 4999,
        ] {
            let bytes = valid.to_be_bytes();
            let parsed =
                parse_close_payload(&bytes).expect("assigned/private close code must be accepted");
            assert_eq!(parsed.code, Some(valid));
        }
        for invalid in [
            0u16, 999, 1004, 1005, 1006, 1015, 1016, 1100, 2000, 2032, 2999, 5000,
        ] {
            let err = parse_close_payload(&invalid.to_be_bytes())
                .err()
                .expect("reserved/unassigned close code must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "code={invalid}");
        }
        assert!(parse_close_payload(&[]).is_ok());
        assert!(parse_close_payload(&[0x03]).is_err());
        assert!(parse_close_payload(&[0x03, 0xe8, 0xff]).is_err());
    }
}
