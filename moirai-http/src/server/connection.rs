//! Typestate connections and bounded request bodies.

use std::io;

use moirai_async::io::AsyncRead;
use moirai_async::net::TcpStream;
use moirai_async::timer::timeout;

use super::config::ServerConfig;
use super::response::{HttpResponse, encode_response_head};
use crate::request::{HttpRequestHead, read_request_head};
use crate::wire::{append_exact, write_head_and_body};

/// A connection that has not read its request yet.
#[derive(Debug)]
pub struct AwaitingRequest;

/// A connection that has read one request and may write one response.
#[derive(Debug)]
pub struct AwaitingResponse {
    suppress_body: bool,
}

/// A one-shot HTTP connection whose typestate controls its lifecycle.
pub struct HttpConnection<State> {
    pub(super) stream: TcpStream,
    pub(super) config: ServerConfig,
    pub(super) state: State,
}

impl HttpConnection<AwaitingRequest> {
    /// Read one bounded request and transition to [`AwaitingResponse`].
    ///
    /// The connection is consumed so a failed or timed-out read cannot be
    /// retried at an ambiguous wire position.
    ///
    /// # Errors
    /// Returns malformed, oversized, transfer-encoded, truncated, timed-out,
    /// or transport failures.
    pub async fn read_request(
        mut self,
    ) -> io::Result<(HttpRequest, HttpConnection<AwaitingResponse>)> {
        let deadline = self.config.request_timeout;
        match timeout(deadline, read_request_inner(&mut self.stream, &self.config)).await {
            Ok(Ok(request)) => {
                let suppress_body = request.method() == "HEAD";
                let connection = HttpConnection {
                    stream: self.stream,
                    config: self.config,
                    state: AwaitingResponse { suppress_body },
                };
                Ok((request, connection))
            }
            Ok(Err(error)) => Err(error),
            Err(_) => Err(timed_out("HTTP request read")),
        }
    }
}

async fn read_request_inner<S: AsyncRead + Unpin>(
    stream: &mut S,
    config: &ServerConfig,
) -> io::Result<HttpRequest> {
    let (head, mut body) =
        read_request_head(stream, config.max_header_bytes, config.max_header_count).await?;
    if head.version() != "HTTP/1.1" {
        return Err(invalid_data("HTTP server requires HTTP/1.1"));
    }
    if !matches!(head.header("host"), Some(h) if !h.is_empty() && !h.bytes().any(|b| b.is_ascii_whitespace()))
    {
        return Err(invalid_data(
            "HTTP/1.1 request requires a non-empty Host header",
        ));
    }
    let body_length = request_body_length(&head, config.max_body_bytes)?;
    let remaining = body_length
        .checked_sub(body.len())
        .ok_or_else(|| invalid_data("HTTP request contains bytes beyond Content-Length"))?;
    append_exact(stream, &mut body, &[], remaining, body_length).await?;
    Ok(HttpRequest { head, body })
}

impl HttpConnection<AwaitingResponse> {
    /// Write one bounded response, flush it, and close the connection.
    ///
    /// The connection is consumed so a partial write or deadline cannot be
    /// retried. A `HEAD` request keeps the declared `Content-Length` but omits
    /// the response body on the wire.
    ///
    /// # Errors
    /// Returns invalid response, oversized response, timed-out, or transport
    /// failures.
    pub async fn write_response(self, response: HttpResponse) -> io::Result<()> {
        let deadline = self.config.request_timeout;
        match timeout(deadline, self.write_response_inner(response)).await {
            Ok(result) => result,
            Err(_) => Err(timed_out("HTTP response write")),
        }
    }

    async fn write_response_inner(self, response: HttpResponse) -> io::Result<()> {
        let HttpConnection {
            mut stream,
            config,
            state,
        } = self;
        if !state.suppress_body
            && matches!(response.status, 204 | 205 | 304)
            && !response.body.is_empty()
        {
            return Err(invalid_data("HTTP status does not permit a response body"));
        }
        if response.headers.len() > config.max_header_count.saturating_sub(2) {
            return Err(invalid_data(
                "HTTP response header count exceeds configured bound",
            ));
        }
        let head = encode_response_head(&response, config.max_response_bytes)?;

        let body = if state.suppress_body {
            &[][..]
        } else {
            response.body.as_slice()
        };
        write_head_and_body(&mut stream, &head, body).await?;
        stream.shutdown().await
    }
}

/// A validated HTTP request with an owned bounded body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpRequest {
    head: HttpRequestHead,
    body: Vec<u8>,
}

impl HttpRequest {
    /// Return the request method.
    #[must_use]
    pub fn method(&self) -> &str {
        self.head.method()
    }

    /// Return the origin-form request target.
    #[must_use]
    pub fn target(&self) -> &str {
        self.head.target()
    }

    /// Return the HTTP version token.
    #[must_use]
    pub fn version(&self) -> &str {
        self.head.version()
    }

    /// Return the first header value matching `name` case-insensitively.
    #[must_use]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.head.header(name)
    }

    /// Return all request headers in receive order.
    #[must_use]
    pub fn headers(&self) -> &[(String, String)] {
        self.head.headers()
    }

    /// Return the complete request body.
    #[must_use]
    pub fn body(&self) -> &[u8] {
        &self.body
    }
}

fn request_body_length(
    head: &HttpRequestHead,
    // TODO(aequitas#223): integer byte count until `Information` can be built in `Byte` exactly.
    max_body_bytes: usize,
) -> io::Result<usize> {
    if head.header("transfer-encoding").is_some() {
        return Err(invalid_data(
            "transfer-encoded HTTP request bodies are not supported",
        ));
    }
    let Some(value) = head.header("content-length") else {
        return Ok(0);
    };
    let length = crate::wire::parse_content_length(value)
        .ok_or_else(|| invalid_data("HTTP Content-Length is not a decimal byte count"))?;
    if length > max_body_bytes {
        return Err(invalid_data(
            "HTTP request body exceeds configured byte bound",
        ));
    }
    Ok(length)
}

fn invalid_data(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn timed_out(operation: &str) -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, operation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    struct Reader<'a>(&'a [u8]);

    impl AsyncRead for Reader<'_> {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _: &mut Context<'_>,
            dst: &mut [u8],
        ) -> Poll<io::Result<usize>> {
            let n = dst.len().min(self.0.len()).min(1024);
            let (read, rest) = self.0.split_at(n);
            dst.split_at_mut(n).0.copy_from_slice(read);
            self.0 = rest;
            Poll::Ready(Ok(n))
        }
    }

    #[test]
    fn prefetched_and_fragmented_request_body_share_one_output() {
        let bytes: Vec<_> = (0..32_768u32).map(|x| x.to_le_bytes()[0]).collect();
        let mut wire = format!(
            "POST /upload HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n",
            bytes.len()
        )
        .into_bytes();
        wire.extend_from_slice(&bytes);
        wire.push(b'x');
        let mut reader = Reader(&wire);
        let config = ServerConfig {
            max_body_bytes: bytes.len(),
            ..ServerConfig::default()
        };
        let request = moirai::block_on(read_request_inner(&mut reader, &config))
            .expect("read a body that spans the header prefetch and multiple read windows");
        assert_eq!(request.body(), bytes);
        assert_eq!(request.header("CONTENT-LENGTH"), Some("32768"));
        assert_eq!(reader.0, b"x");
    }

    #[test]
    fn incomplete_and_excess_prefetched_body_are_rejected() {
        for (wire, expected) in [
            (
                b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1048576\r\n\r\na"
                    .as_slice(),
                io::ErrorKind::UnexpectedEof,
            ),
            (
                b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 1\r\n\r\nab",
                io::ErrorKind::InvalidData,
            ),
        ] {
            let config = ServerConfig {
                max_body_bytes: 1_048_576,
                ..ServerConfig::default()
            };
            let err = moirai::block_on(read_request_inner(&mut Reader(wire), &config))
                .expect_err("body framing must fail");
            assert_eq!(err.kind(), expected);
        }
    }

    #[test]
    fn strict_content_length_and_host_are_enforced() {
        let config = ServerConfig::default();
        let leading_zero = b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 05\r\n\r\nhello";
        let ok = moirai::block_on(read_request_inner(&mut Reader(leading_zero), &config))
            .expect("leading zero digits are valid per RFC 9110 §8.6");
        assert_eq!(ok.body(), b"hello");
        for bad in [
            b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: +5\r\n\r\nhello".as_slice(),
            b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: -0\r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: \r\n\r\n",
            b"POST / HTTP/1.1\r\nHost: localhost\r\nContent-Length: 18446744073709551616\r\n\r\n",
            b"GET / HTTP/1.1\r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: \r\n\r\n",
            b"GET / HTTP/1.1\r\nHost: bad host\r\n\r\n",
        ] {
            let err = moirai::block_on(read_request_inner(&mut Reader(bad), &config))
                .expect_err("invalid Content-Length or Host must be rejected");
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        }
    }
}
