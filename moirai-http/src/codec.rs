//! HTTP/1.1 request serialization and response parsing (status line, headers,
//! and body framing: Content-Length, chunked transfer-encoding, or EOF-delimited).

use std::io;

use moirai_async::io::{AsyncReadExt, AsyncWrite};

use crate::wire::{
    CRLF, append_content_length, append_field, content_length_line_len, field_line_len,
    write_head_and_body,
};

mod framing;
mod response_buffer;
#[cfg(test)]
mod response_tests;
use framing::{Framing, MAX_INTERIM_RESPONSES};
use response_buffer::{ResponseBuffer, eof};

/// Default ceiling on the total bytes buffered while parsing one response
/// (status line + headers + body). A response — or a malicious/compromised peer
/// trickling bytes — that exceeds this is rejected rather than allowed to drive
/// unbounded allocation. Matches the transport-layer frame cap (16 MiB) scaled
/// up for whole HTTP responses.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// A parsed HTTP response.
#[derive(Debug, Clone)]
pub struct Response {
    /// HTTP status code.
    pub status: u16,
    /// Response headers in receive order (name lowercased).
    pub headers: Vec<(String, String)>,
    /// Fully-read response body.
    pub body: Vec<u8>,
    /// Whether the connection may be reused (keep-alive, framed body).
    pub keep_alive: bool,
}

impl Response {
    /// First header value matching `name` (case-insensitive).
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

/// Serialize and write an HTTP/1.1 request, then flush.
///
/// `headers` are sent verbatim; `Host` and `Content-Length` are added when absent.
///
/// # Errors
/// Propagates head allocation and write/flush failures.
pub async fn write_request<S: AsyncWrite + Unpin>(
    stream: &mut S,
    method: &str,
    host: &str,
    path: &str,
    headers: &[(&str, &str)],
    body: Option<&[u8]>,
) -> io::Result<()> {
    let req = encode_request_head(method, host, path, headers, body.map(<[u8]>::len))?;
    write_head_and_body(stream, &req, body.unwrap_or_default()).await
}

fn encode_request_head(
    method: &str,
    host: &str,
    path: &str,
    headers: &[(&str, &str)],
    mut body_len: Option<usize>,
) -> io::Result<Vec<u8>> {
    const VERSION_SUFFIX: &[u8] = b" HTTP/1.1\r\n";
    const FIXED_BYTES: usize = 1 + VERSION_SUFFIX.len() + CRLF.len();
    let mut needs_host = true;
    let overflow = || {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "HTTP request head size overflow",
        )
    };
    let mut head_len = method
        .len()
        .checked_add(path.len())
        .and_then(|len| len.checked_add(FIXED_BYTES))
        .ok_or_else(overflow)?;
    for &(name, value) in headers {
        needs_host = needs_host && !name.eq_ignore_ascii_case("host");
        if body_len.is_some() && name.eq_ignore_ascii_case("content-length") {
            body_len = None;
        }
        let field_len = field_line_len(name, value.len()).ok_or_else(overflow)?;
        head_len = head_len.checked_add(field_len).ok_or_else(overflow)?;
    }
    if needs_host {
        let host_len = field_line_len("Host", host.len()).ok_or_else(overflow)?;
        head_len = head_len.checked_add(host_len).ok_or_else(overflow)?;
    }
    head_len = head_len
        .checked_add(body_len.map_or(0, content_length_line_len))
        .ok_or_else(overflow)?;

    let mut req = Vec::new();
    req.try_reserve_exact(head_len)
        .map_err(|_| io::Error::other("HTTP request head allocation failed"))?;
    req.extend_from_slice(method.as_bytes());
    req.push(b' ');
    req.extend_from_slice(path.as_bytes());
    req.extend_from_slice(VERSION_SUFFIX);

    if needs_host {
        append_field(&mut req, "Host", host);
    }
    for &(name, value) in headers {
        append_field(&mut req, name, value);
    }
    if let Some(len) = body_len {
        append_content_length(&mut req, len)?;
    }
    req.extend_from_slice(CRLF);
    debug_assert_eq!(req.len(), head_len);
    Ok(req)
}

/// Parse a full HTTP response of at most `max_response_size` from `stream`.
/// `is_head` suppresses body reading. The limit covers headers and body.
///
/// Interim `1xx` responses other than `101` are read and discarded until the
/// final response arrives (RFC 9110 §15.2). `keep_alive` is set only when
/// the response is framed, its `Connection` options and HTTP version allow
/// persistence, and no bytes past the response were already read, so a
/// pooled connection never carries a later message's bytes.
///
/// # Errors
/// Returns `InvalidInput` when `max_response_size` is not a whole number of
/// bytes or does not fit in `usize`. Propagates I/O errors and returns
/// `InvalidData` on malformed or oversized responses,
/// conflicting or non-digit `Content-Length` values, or more than 32 interim
/// responses.
pub async fn read_response_within<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    is_head: bool,
    max_response_size: moirai_core::bytes::ByteSize,
) -> io::Result<Response> {
    let max_response_bytes = moirai_core::bytes::byte_count(max_response_size)?;
    read_response_bytes(stream, is_head, max_response_bytes).await
}

/// Parse a full HTTP response of at most `max_response_bytes` from `stream`.
///
/// # Errors
/// As [`read_response_within`], without the `InvalidInput` case.
#[deprecated(
    since = "0.16.0",
    note = "use `read_response_within` with `moirai_core::bytes::ByteSize`"
)]
pub async fn read_response<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    is_head: bool,
    max_response_bytes: usize,
) -> io::Result<Response> {
    read_response_bytes(stream, is_head, max_response_bytes).await
}

/// [`read_response_within`] on a raw limit, for the client's hot path.
pub(crate) async fn read_response_bytes<S: AsyncReadExt + Unpin>(
    stream: &mut S,
    is_head: bool,
    max_response_bytes: usize,
) -> io::Result<Response> {
    let mut r = ResponseBuffer::new(stream, max_response_bytes);

    let mut interim = 0usize;
    // Read heads until a final one; interim heads are skipped without
    // materializing their fields.
    let (status, minor_version, headers) = loop {
        let mut header_storage = [httparse::EMPTY_HEADER; 96];
        let mut resp = httparse::Response::new(&mut header_storage);
        match resp.parse(r.pending()) {
            Ok(httparse::Status::Complete(consumed)) => {
                let status = resp
                    .code
                    .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no status code"))?;
                if framing::is_skippable_interim(status) {
                    r.consume(consumed);
                    interim = interim.saturating_add(1);
                    if interim > MAX_INTERIM_RESPONSES {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "too many interim responses",
                        ));
                    }
                    continue;
                }
                let minor_version = resp.version.unwrap_or(1);
                let headers: Vec<(String, String)> = resp
                    .headers
                    .iter()
                    .map(|h| {
                        (
                            h.name.to_ascii_lowercase(),
                            String::from_utf8_lossy(h.value).into_owned(),
                        )
                    })
                    .collect();
                r.consume(consumed);
                break (status, minor_version, headers);
            }
            Ok(httparse::Status::Partial) => {
                if r.fill().await? == 0 {
                    return Err(eof("response headers"));
                }
            }
            Err(e) => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("malformed response: {e}"),
                ));
            }
        }
    };

    let values = |n: &'static str| {
        headers
            .iter()
            .filter(move |(k, _)| k == n)
            .map(|(_, v)| v.as_str())
    };
    let transfer_encoding_present = values("transfer-encoding").next().is_some();
    let chunked_final = framing::chunked_is_final(values("transfer-encoding"));
    // RFC 9112 §6.3: a present-but-unparseable or conflicting Content-Length is
    // a framing error that must fail the message (response-desync hazard). It
    // is ignored when Transfer-Encoding governs the framing.
    let content_length = if transfer_encoding_present {
        framing::content_length(values("content-length"))
            .ok()
            .flatten()
    } else {
        framing::content_length(values("content-length"))?
    };
    let persistence = framing::persistence(values("connection"));
    // Bodyless per RFC 9112: HEAD, 1xx (here only 101), 204, 304.
    let bodyless = is_head || status == 204 || status == 304 || (100..200).contains(&status);
    let content_length_present = values("content-length").next().is_some();
    let (framing, framing_reusable) = framing::framing(
        bodyless,
        transfer_encoding_present,
        chunked_final,
        content_length_present,
        content_length,
        minor_version,
    );

    // `drained` is true when no byte past this response was read ahead.
    let (body, drained) = match framing {
        Framing::None => (Vec::new(), r.pending().is_empty()),
        Framing::Chunked => {
            let body = r.read_chunked().await?;
            (body, r.pending().is_empty())
        }
        Framing::Length(len) => {
            let mut body = Vec::new();
            r.append_body(&mut body, len).await?;
            (body, r.pending().is_empty())
        }
        Framing::UntilClose => (r.read_to_eof().await?, false),
    };

    let keep_alive = framing_reusable
        && drained
        && status != 101
        && framing::reusable(minor_version, persistence);

    Ok(Response {
        status,
        headers,
        body,
        keep_alive,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::IoSlice;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use moirai_async::io::AsyncRead;

    #[test]
    fn request_head_sizes_explicit_fields_and_empty_bodies() {
        let value = "x".repeat(700);
        let headers = [
            ("hOsT", "override.example"),
            ("X-Long", value.as_str()),
            ("cOnTeNt-LeNgTh", "0"),
        ];
        let head = encode_request_head("POST", "ignored.example", "/", &headers, Some(0))
            .expect("encode explicit fields");
        assert_eq!(
            head,
            format!("POST / HTTP/1.1\r\nhOsT: override.example\r\nX-Long: {value}\r\ncOnTeNt-LeNgTh: 0\r\n\r\n")
                .into_bytes()
        );
        assert_eq!(
            encode_request_head("POST", "example.test", "/", &[], Some(0))
                .expect("encode empty body"),
            b"POST / HTTP/1.1\r\nHost: example.test\r\nContent-Length: 0\r\n\r\n"
        );
        assert_eq!(
            encode_request_head("GET", "example.test", "/", &[], None).expect("encode no body"),
            b"GET / HTTP/1.1\r\nHost: example.test\r\n\r\n"
        );
    }

    #[test]
    fn request_borrows_body_across_partial_vectored_writes() {
        const BODY: &[u8] = b"request body";
        const HEAD: &[u8] =
            b"POST /submit HTTP/1.1\r\nHost: example.com\r\nX-Test: value\r\nContent-Length: 12\r\n\r\n";

        #[derive(Default)]
        struct Writer {
            output: Vec<u8>,
            attempts: usize,
            flushes: usize,
        }

        impl AsyncWrite for Writer {
            fn poll_write(
                self: Pin<&mut Self>,
                _: &mut Context<'_>,
                _: &[u8],
            ) -> Poll<io::Result<usize>> {
                panic!("request body must use the vectored path");
            }

            fn poll_write_vectored(
                mut self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                bufs: &[IoSlice<'_>],
            ) -> Poll<io::Result<usize>> {
                self.attempts += 1;
                match self.attempts {
                    1 => {
                        let [head, body] = bufs else {
                            panic!("expected separate header and body slices");
                        };
                        assert_eq!(&**head, HEAD);
                        assert!(std::ptr::eq(&**body, BODY));
                        let (prefix, _) = body.split_at(2);
                        self.output.extend_from_slice(head);
                        self.output.extend_from_slice(prefix);
                        Poll::Ready(Ok(head.len() + prefix.len()))
                    }
                    2 => Poll::Ready(Err(io::ErrorKind::Interrupted.into())),
                    3 => {
                        cx.waker().wake_by_ref();
                        Poll::Pending
                    }
                    4 => {
                        let [rest] = bufs else {
                            panic!("expected only the unwritten body");
                        };
                        self.output.extend_from_slice(rest);
                        Poll::Ready(Ok(rest.len()))
                    }
                    _ => panic!("request was already written"),
                }
            }

            fn poll_flush(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
                self.flushes += 1;
                Poll::Ready(Ok(()))
            }

            fn poll_shutdown(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<io::Result<()>> {
                panic!("writing one request must keep the connection open");
            }
        }

        let mut writer = Writer::default();
        moirai::block_on(write_request(
            &mut writer,
            "POST",
            "example.com",
            "/submit",
            &[("X-Test", "value")],
            Some(BODY),
        ))
        .expect("write request");
        assert_eq!(writer.output, [HEAD, BODY].concat());
        assert_eq!((writer.attempts, writer.flushes), (4, 1));
    }

    /// In-memory reader that yields a fixed byte script, then EOF. Never returns
    /// `Pending`, so the response future resolves on a single poll.
    pub(super) struct MockReader {
        data: Vec<u8>,
        pos: usize,
        max_read: usize,
    }

    impl MockReader {
        pub(super) fn new(data: Vec<u8>) -> Self {
            Self {
                data,
                pos: 0,
                max_read: usize::MAX,
            }
        }
    }

    impl AsyncRead for MockReader {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &mut [u8],
        ) -> Poll<io::Result<usize>> {
            let (_, rest) = self.data.split_at(self.pos);
            let n = rest.len().min(buf.len()).min(self.max_read);
            #[expect(clippy::indexing_slicing, reason = "n <= buf.len() by the min above")]
            let dst = &mut buf[..n];
            #[expect(clippy::indexing_slicing, reason = "n <= rest.len() by the min above")]
            let src = &rest[..n];
            dst.copy_from_slice(src);
            self.pos = self
                .pos
                .checked_add(n)
                .expect("invariant: n <= data.len() - pos");
            Poll::Ready(Ok(n))
        }
    }

    pub(super) fn read(data: Vec<u8>, max: usize) -> io::Result<Response> {
        moirai::block_on(read_response_bytes(&mut MockReader::new(data), false, max))
    }

    #[test]
    fn typed_response_limit_reads_like_the_byte_count() {
        use moirai_core::bytes::byte_size;

        let wire = b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok".to_vec();
        let response = moirai::block_on(read_response_within(
            &mut MockReader::new(wire.clone()),
            false,
            byte_size(wire.len()),
        ))
        .expect("a response within its typed limit");
        assert_eq!(response.body, b"ok");
        let err = moirai::block_on(read_response_within(
            &mut MockReader::new(wire.clone()),
            false,
            byte_size(wire.len() - 1),
        ))
        .expect_err("one byte over the typed limit");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn oversized_content_length_is_rejected_up_front() {
        // A peer advertises a body far larger than the cap; the body is never
        // actually sent. The upfront check must reject without reading it.
        let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 999999999\r\n\r\n".to_vec();
        let err = read(resp, 4096).expect_err("oversized Content-Length must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn eof_delimited_body_over_limit_is_rejected() {
        // No Content-Length and no chunked framing => read-to-EOF. A body larger
        // than the cap must trip the buffer ceiling rather than allocate it all.
        let mut resp = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n".to_vec();
        resp.extend(std::iter::repeat_n(b'x', 64 * 1024));
        let err = read(resp, 8 * 1024).expect_err("EOF body over the cap must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn chunked_body_over_limit_is_rejected() {
        // Cumulative chunked decoding must be bounded: many chunks summing past
        // the cap are rejected, not accumulated without limit.
        let mut resp = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        for _ in 0..64 {
            resp.extend_from_slice(b"1000\r\n"); // 0x1000 = 4096-byte chunk
            resp.extend(std::iter::repeat_n(b'y', 0x1000));
            resp.extend_from_slice(b"\r\n");
        }
        resp.extend_from_slice(b"0\r\n\r\n");
        let err = read(resp, 16 * 1024).expect_err("chunked body over the cap must be rejected");
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn malformed_content_length_is_invalid_data_not_eof_framing() {
        // Adversarial: a present-but-garbage Content-Length must be a typed
        // framing error (RFC 9112 §6.3), never a silent fall-through to
        // read-to-EOF framing (response-desync hazard on reused connections).
        for bad in ["abc", "-5", "18446744073709551616", "12abc", ""] {
            let resp =
                format!("HTTP/1.1 200 OK\r\nContent-Length: {bad}\r\n\r\nhello").into_bytes();
            let err = read(resp, 64 * 1024)
                .expect_err("garbage Content-Length must be rejected, not EOF-framed");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData, "value: {bad:?}");
        }
    }

    #[test]
    fn absent_content_length_still_uses_eof_framing() {
        // Control: with no Content-Length and no chunked framing, the body
        // legitimately runs to EOF and the connection is not reusable.
        let resp = b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\nstream-until-close".to_vec();
        let parsed = read(resp, 64 * 1024).expect("EOF-framed response must parse");
        assert_eq!(parsed.status, 200);
        assert_eq!(parsed.body, b"stream-until-close");
        assert!(!parsed.keep_alive, "EOF-framed body forbids reuse");
    }

    #[test]
    fn well_framed_response_under_limit_parses() {
        // Control: a legitimate small response within the budget parses cleanly,
        // proving the cap does not reject valid traffic.
        let resp = b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello".to_vec();
        let parsed = read(resp, 64 * 1024).expect("valid response must parse");
        assert_eq!(parsed.status, 200);
        assert_eq!(parsed.body, b"hello");
        assert_eq!(parsed.header("content-length"), Some("5"));
    }

    #[test]
    fn exact_wire_budget_accepts_all_three_body_modes() {
        for (wire, keep_alive) in [
            (
                b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello".as_slice(),
                true,
            ),
            (
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: ChUnKeD\r\n\r\n2;x=1\r\nhe\r\n3\r\nllo\r\n0\r\nX-Trailer: done\r\n\r\n",
                true,
            ),
            (b"HTTP/1.1 200 OK\r\n\r\nhello", false),
        ] {
            let mut reader = MockReader {
                max_read: 1,
                ..MockReader::new(wire.to_vec())
            };
            let response = moirai::block_on(read_response_bytes(&mut reader, false, wire.len()))
                .expect("parse response at the inclusive limit");
            assert_eq!(response.body, b"hello");
            assert_eq!(response.keep_alive, keep_alive);
            assert_eq!(reader.pos, wire.len());
            let err = read(wire.to_vec(), wire.len().saturating_sub(1))
                .expect_err("wire limit includes headers and chunk delimiters");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }

    #[test]
    fn chunked_body_reuses_framing_buffer_across_large_chunks() {
        let mut wire = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".to_vec();
        let mut expected = Vec::new();
        for byte in *b"abc" {
            wire.extend_from_slice(b"3000\r\n");
            wire.extend(std::iter::repeat_n(byte, 0x3000));
            wire.extend_from_slice(b"\r\n");
            expected.extend(std::iter::repeat_n(byte, 0x3000));
        }
        wire.extend_from_slice(b"0\r\n\r\n");
        let len = wire.len();
        let mut reader = MockReader {
            max_read: 137,
            ..MockReader::new(wire)
        };
        let response = moirai::block_on(read_response_bytes(&mut reader, false, len))
            .expect("parse data split across framing reads and body windows");
        assert_eq!(response.body, expected);
        assert_eq!(reader.pos, len);
    }

    #[test]
    fn partial_body_and_chunk_delimiter_report_unexpected_eof() {
        for wire in [
            b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhe".as_slice(),
            b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n2\r\nhe\r",
        ] {
            let mut reader = MockReader {
                max_read: 1,
                ..MockReader::new(wire.to_vec())
            };
            let err = moirai::block_on(read_response_bytes(&mut reader, false, 4096))
                .expect_err("partial body framing must fail");
            assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
        }
    }
}
