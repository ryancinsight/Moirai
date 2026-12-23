//! Validated HTTP response framing for the one-shot server.

use std::io::{self, Write as _};

use crate::wire::{
    CRLF, append_content_length, append_field, content_length_line_len, field_line_len, is_token,
    valid_field_value,
};

const STATUS_PREFIX: &[u8] = b"HTTP/1.1 ";
const CONNECTION_CLOSE: &str = "close";

/// A validated HTTP response owned by the application.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpResponse {
    pub(super) status: u16,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: Vec<u8>,
}

impl HttpResponse {
    /// Construct a response with a status and body.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] when `status` is not a final
    /// three-digit HTTP status code.
    pub fn new<B: Into<Vec<u8>>>(status: u16, body: B) -> io::Result<Self> {
        if !(200..=599).contains(&status) {
            return Err(invalid_input("HTTP response status must be three digits"));
        }
        Ok(Self {
            status,
            headers: Vec::new(),
            body: body.into(),
        })
    }

    /// Add one application response header.
    ///
    /// `Content-Length`, `Connection`, and `Transfer-Encoding` are transport
    /// owned and cannot be overridden.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] for an invalid, reserved, or
    /// duplicate header.
    pub fn set_header<N: Into<String>, V: Into<String>>(
        &mut self,
        name: N,
        value: V,
    ) -> io::Result<()> {
        let name = name.into();
        let value = value.into();
        validate_header_name(&name)?;
        validate_header_value(&value)?;
        if ["content-length", "connection", "transfer-encoding"]
            .iter()
            .any(|reserved| name.eq_ignore_ascii_case(reserved))
        {
            return Err(invalid_input(
                "HTTP response framing header is transport-owned",
            ));
        }
        if self
            .headers
            .iter()
            .any(|(existing, _)| existing.eq_ignore_ascii_case(&name))
        {
            return Err(invalid_input("duplicate HTTP response header"));
        }
        self.headers.push((name, value));
        Ok(())
    }

    /// Return the response status code.
    #[must_use]
    pub const fn status(&self) -> u16 {
        self.status
    }

    /// Return response headers in insertion order.
    #[must_use]
    pub fn headers(&self) -> &[(String, String)] {
        &self.headers
    }

    /// Return the response body.
    #[must_use]
    pub fn body(&self) -> &[u8] {
        &self.body
    }
}

pub(super) fn encode_response_head(
    response: &HttpResponse,
    max_response_bytes: usize,
) -> io::Result<Vec<u8>> {
    let status = response.status;
    let reason = reason_phrase(status);
    // RFC 9110 §8.6 forbids Content-Length on 204 (and 304 must not advertise a
    // zero-length replacement representation). Keep 205 (which carries
    // Content-Length: 0) and HEAD unchanged.
    let send_content_length = !matches!(status, 204 | 304);
    let content_length_len = if send_content_length {
        content_length_line_len(response.body.len())
    } else {
        0
    };
    let fixed_len = STATUS_PREFIX
        .len()
        .saturating_add(4) // Three status digits and the following space.
        .saturating_add(reason.len())
        .saturating_add(CRLF.len())
        .saturating_add(content_length_len)
        .saturating_add(field_line_len("Connection", CONNECTION_CLOSE.len()).expect("fixed header"))
        .saturating_add(CRLF.len());
    let head_len = response
        .headers
        .iter()
        .try_fold(fixed_len, |len, (name, value)| {
            len.checked_add(field_line_len(name, value.len())?)
        })
        .ok_or_else(|| invalid_data("HTTP response header size overflows its bound"))?;
    let wire_len = head_len
        .checked_add(response.body.len())
        .ok_or_else(|| invalid_data("HTTP response size overflows its bound"))?;
    if wire_len > max_response_bytes {
        return Err(invalid_data("HTTP response exceeds configured byte bound"));
    }

    let mut head = Vec::new();
    head.try_reserve_exact(head_len)
        .map_err(|_| invalid_data("HTTP response header allocation exceeds available memory"))?;
    head.extend_from_slice(STATUS_PREFIX);
    write!(&mut head, "{status} {reason}")?;
    head.extend_from_slice(CRLF);
    for (name, value) in &response.headers {
        append_field(&mut head, name, value);
    }
    if send_content_length {
        append_content_length(&mut head, response.body.len())?;
    }
    append_field(&mut head, "Connection", CONNECTION_CLOSE);
    head.extend_from_slice(CRLF);
    debug_assert_eq!(head.len(), head_len);
    Ok(head)
}

fn validate_header_name(name: &str) -> io::Result<()> {
    if !is_token(name) {
        return Err(invalid_input("HTTP response header name is not a token"));
    }
    Ok(())
}

fn validate_header_value(value: &str) -> io::Result<()> {
    if !valid_field_value(value) {
        return Err(invalid_input(
            "HTTP response header value contains a control byte",
        ));
    }
    Ok(())
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        300 => "Multiple Choices",
        301 => "Moved Permanently",
        302 => "Found",
        304 => "Not Modified",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Content",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn invalid_data(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn response_rejects_transport_headers_and_controls() {
        let mut response = HttpResponse::new(200, b"ok".to_vec()).expect("valid response");
        for name in ["Content-Length", "coNNEction", "Transfer-ENCODING"] {
            assert!(response.set_header(name, "2").is_err());
        }
        assert!(
            response
                .set_header("X-Test", "ok\r\nInjected: true")
                .is_err()
        );
        response.set_header("X-Test", "ok").expect("valid header");
        assert!(response.set_header("x-test", "again").is_err());
    }

    #[test]
    fn encodes_exact_wire_size_and_rejects_one_byte_less() {
        for (status, reason, length, expects_cl) in [
            (200, "OK", 0, true),
            (200, "OK", 9, true),
            (204, "No Content", 0, false),
            (205, "Unknown", 0, true),
            (299, "Unknown", 10, true),
            (304, "Not Modified", 0, false),
            (503, "Service Unavailable", 1_000, true),
        ] {
            let mut response = HttpResponse::new(status, vec![b'x'; length]).expect("valid status");
            response.set_header("X-Name", "café").expect("valid UTF-8");
            response.set_header("X-Next", "\t1").expect("valid tab");
            let cl = if expects_cl {
                format!("Content-Length: {length}\r\n")
            } else {
                String::new()
            };
            let expected = format!(
                "HTTP/1.1 {status} {reason}\r\nX-Name: café\r\nX-Next: \t1\r\n{cl}Connection: close\r\n\r\n"
            );
            let wire_len = expected.len().saturating_add(length);
            let head = encode_response_head(&response, wire_len).expect("inclusive byte limit");
            assert_eq!(head, expected.as_bytes());
            let err = encode_response_head(&response, wire_len.saturating_sub(1))
                .expect_err("wire budget includes the response body");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }
}
