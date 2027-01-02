//! HTTP client orchestration across redirects, retries, framing, and pooling.

use std::io;
use std::time::Duration;

use moirai_async::timer::timeout;
use moirai_core::bytes::{ByteSize, ByteSizeError, byte_count, try_byte_size_usize};
use moirai_tls::TlsConnector;

use crate::codec::{DEFAULT_MAX_RESPONSE_BYTES, read_response_bytes, write_request};
use crate::conn::Conn;
use crate::pool::IdlePool;
use crate::redirect::{RedirectHeaders, RequestUrl, is_redirect, redirects_to_get};
use crate::{Origin, Response};

const DEFAULT_MAX_IDLE_PER_ORIGIN: usize = 8;
const DEFAULT_MAX_IDLE_TOTAL: usize = 64;
const DEFAULT_IDLE_TIMEOUT: Duration = Duration::from_secs(300);
const DEFAULT_MAX_REDIRECTS: usize = 10;
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Async HTTP/1.1 client with bounded redirects and connection reuse.
pub struct HttpClient {
    tls: TlsConnector,
    pool: IdlePool<Origin, Conn>,
    max_idle_per_host: usize,
    max_idle_total: usize,
    idle_timeout: Duration,
    max_redirects: usize,
    request_timeout: Duration,
    max_response_bytes: usize,
}

impl Default for HttpClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HttpClient {
    /// Create a client using Mozilla roots and bounded default policies.
    ///
    /// Defaults are eight idle connections per origin, 64 total idle
    /// connections across all origins, a five-minute idle lifetime, ten
    /// followed redirects, a 30-second logical-request deadline, and the
    /// response limit documented by [`DEFAULT_MAX_RESPONSE_BYTES`].
    #[must_use]
    pub fn new() -> Self {
        Self::with_tls(TlsConnector::with_webpki_roots())
    }

    /// Create a client with a caller-supplied TLS connector.
    #[must_use]
    pub fn with_tls(tls: TlsConnector) -> Self {
        Self {
            tls,
            pool: IdlePool::default(),
            max_idle_per_host: DEFAULT_MAX_IDLE_PER_ORIGIN,
            max_idle_total: DEFAULT_MAX_IDLE_TOTAL,
            idle_timeout: DEFAULT_IDLE_TIMEOUT,
            max_redirects: DEFAULT_MAX_REDIRECTS,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
        }
    }

    /// Set the deadline for the complete logical request.
    ///
    /// The deadline covers connection acquisition, a stale pooled-connection
    /// retry, every redirect hop, request writes, and response reads.
    pub fn set_timeout(&mut self, duration: Duration) {
        self.request_timeout = duration;
    }

    /// Set the maximum bytes buffered while parsing one response.
    ///
    /// The limit includes response headers and body. A peer exceeding it is
    /// rejected with [`io::ErrorKind::InvalidData`].
    #[deprecated(
        since = "0.16.0",
        note = "use `HttpClient::set_max_response_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn set_max_response_bytes(&mut self, bytes: usize) {
        self.max_response_bytes = bytes;
    }

    /// Set the maximum size buffered while parsing one response.
    ///
    /// The limit includes response headers and body. A peer exceeding it is
    /// rejected with [`io::ErrorKind::InvalidData`].
    ///
    /// # Errors
    /// Returns [`ByteSizeError`] when `size` is not a whole number of bytes or
    /// does not fit in `usize`; the limit is unchanged.
    pub fn set_max_response_size(&mut self, size: ByteSize) -> Result<(), ByteSizeError> {
        self.max_response_bytes = byte_count(size)?;
        Ok(())
    }

    /// The maximum size buffered while parsing one response.
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the raw limit is above
    /// [`moirai_core::bytes::MAX_BYTES`], such as a `usize::MAX` "no limit".
    pub fn max_response_size(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size_usize(self.max_response_bytes)
    }

    /// Set the maximum idle connections retained per origin.
    ///
    /// Zero disables retention without creating empty origin buckets.
    pub fn set_max_idle_per_host(&mut self, connections: usize) {
        self.max_idle_per_host = connections;
    }

    /// Set the maximum idle connections retained across all origins.
    ///
    /// Zero disables retention without creating empty origin buckets.
    pub fn set_max_idle_total(&mut self, connections: usize) {
        self.max_idle_total = connections;
    }

    /// Set how long a pooled connection remains eligible for reuse.
    ///
    /// Expiry is checked when the pool is accessed, avoiding a background task.
    /// Zero disables reuse of connections subsequently returned to the pool.
    pub fn set_idle_timeout(&mut self, duration: Duration) {
        self.idle_timeout = duration;
    }

    /// Set the maximum redirect hops followed by one logical request.
    ///
    /// Zero rejects the first redirect that carries a `Location` field.
    pub fn set_max_redirects(&mut self, redirects: usize) {
        self.max_redirects = redirects;
    }

    /// Perform a `GET` request.
    ///
    /// # Errors
    ///
    /// Returns URL, connection, timeout, redirect-policy, or protocol errors.
    pub async fn get(&self, url: &str, headers: &[(&str, &str)]) -> io::Result<Response> {
        self.request("GET", url, headers, None).await
    }

    /// Perform a `HEAD` request.
    ///
    /// # Errors
    ///
    /// Returns URL, connection, timeout, redirect-policy, or protocol errors.
    pub async fn head(&self, url: &str, headers: &[(&str, &str)]) -> io::Result<Response> {
        self.request("HEAD", url, headers, None).await
    }

    /// Perform `method url`, following bounded HTTP redirects.
    ///
    /// `301` and `302` rewrite POST to a bodyless GET for deployed compatibility;
    /// `303` rewrites every method except HEAD to GET; `307` and `308` preserve
    /// method and body. Destination-specific and hop-by-hop fields are removed,
    /// and credentials are not forwarded across origins. A redirect response
    /// without `Location` is returned to the caller unchanged.
    ///
    /// A failed pooled exchange is retried once on a fresh connection only for
    /// idempotent methods. The single configured timeout encloses retries and
    /// redirects rather than restarting at each hop.
    ///
    /// # Errors
    ///
    /// Returns URL, connection, timeout, redirect-limit, redirect-location, or
    /// protocol errors.
    pub async fn request(
        &self,
        method: &str,
        url: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
    ) -> io::Result<Response> {
        match timeout(
            self.request_timeout,
            self.request_following_redirects(method, url, headers, body),
        )
        .await
        {
            Ok(result) => result,
            Err(_) => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "logical HTTP request timed out",
            )),
        }
    }

    async fn request_following_redirects<'a>(
        &self,
        method: &'a str,
        url: &'a str,
        headers: &'a [(&'a str, &'a str)],
        body: Option<&'a [u8]>,
    ) -> io::Result<Response> {
        let mut current_method = method;
        let mut current_url = RequestUrl::parse(url)?;
        let mut current_headers = RedirectHeaders::new(headers);
        let mut current_body = body;
        let mut redirects_followed = 0usize;

        loop {
            let response = self
                .request_once(
                    current_method,
                    &current_url,
                    current_headers.as_slice(),
                    current_body,
                )
                .await?;
            if !is_redirect(response.status) {
                return Ok(response);
            }
            let Some(location) = response.header("location") else {
                return Ok(response);
            };
            if redirects_followed >= self.max_redirects {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("redirect limit of {} exceeded", self.max_redirects),
                ));
            }

            let next_url = resolve_redirect_target(&current_url, location)?;
            let body_dropped = redirects_to_get(response.status, current_method);
            current_headers.follow(!next_url.same_origin(&current_url), body_dropped);
            if body_dropped {
                current_method = "GET";
                current_body = None;
            }
            current_url = next_url;
            redirects_followed = redirects_followed.checked_add(1).ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidData, "redirect counter overflow")
            })?;
        }
    }

    async fn request_once(
        &self,
        method: &str,
        url: &RequestUrl,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
    ) -> io::Result<Response> {
        let origin = url.origin();
        let path = url.path_and_query();
        let (mut connection, reused) = match self.pool.take(&origin, self.idle_timeout) {
            Some(connection) => (connection, true),
            None => (Conn::connect(&origin, &self.tls).await?, false),
        };
        let host = origin.host_header_value();
        let response = match self
            .exchange(&mut connection, method, &host, path, headers, body)
            .await
        {
            Err(pooled_error) if reused && is_idempotent(method) => {
                drop(connection);
                connection = Conn::connect(&origin, &self.tls)
                    .await
                    .map_err(|error| with_retry_context(error, &pooled_error))?;
                self.exchange(&mut connection, method, &host, path, headers, body)
                    .await
                    .map_err(|error| with_retry_context(error, &pooled_error))
            }
            response => response,
        }?;
        drop(host);
        if response.keep_alive {
            self.pool.put(
                origin,
                connection,
                self.max_idle_per_host,
                self.max_idle_total,
                self.idle_timeout,
            );
        }
        Ok(response)
    }

    async fn exchange(
        &self,
        connection: &mut Conn,
        method: &str,
        host: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&[u8]>,
    ) -> io::Result<Response> {
        write_request(connection, method, host, path, headers, body).await?;
        read_response_bytes(
            connection,
            method.eq_ignore_ascii_case("HEAD"),
            self.max_response_bytes,
        )
        .await
    }
}

fn is_idempotent(method: &str) -> bool {
    ["GET", "HEAD", "OPTIONS", "TRACE", "PUT", "DELETE"]
        .iter()
        .any(|candidate| method.eq_ignore_ascii_case(candidate))
}

fn with_retry_context(error: io::Error, pooled_error: &io::Error) -> io::Error {
    io::Error::new(
        error.kind(),
        format!("{error} (retry after stale pooled connection failed with: {pooled_error})"),
    )
}

fn resolve_redirect_target(current_url: &RequestUrl, location: &str) -> io::Result<RequestUrl> {
    let next_url = current_url.resolve(location)?;
    if current_url.is_secure() && !next_url.is_secure() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("refusing HTTPS redirect downgrade to HTTP target: {location:?}"),
        ));
    }
    Ok(next_url)
}

#[cfg(test)]
mod tests;
