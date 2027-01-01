//! Resource and deadline policy for the one-shot HTTP server.

use std::io;
use std::time::Duration;

use moirai_core::bytes::{ByteSize, ByteSizeError, byte_count, try_byte_size_usize};

use crate::request::MAX_HEADER_SLOTS;

/// Default maximum number of accepted connections tracked by the listener.
pub const DEFAULT_MAX_CONNECTIONS: usize = 256;
/// Default maximum size of one request header block.
pub const DEFAULT_MAX_HEADER_BYTES: usize = 16 * 1024;
/// Default maximum number of request or response headers.
pub const DEFAULT_MAX_HEADER_COUNT: usize = 64;
/// Default maximum size of one request body.
pub const DEFAULT_MAX_BODY_BYTES: usize = 1024 * 1024;
/// Default maximum logical size of one response, including its body.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 4 * 1024 * 1024;
/// Default deadline for one request read or response write.
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);

/// Resource and deadline limits for the one-shot HTTP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerConfig {
    /// Maximum number of concurrent accepted connections.
    pub max_connections: usize,
    /// Maximum bytes read while parsing one request head.
    #[deprecated(
        since = "0.16.0",
        note = "use `ServerConfig::max_header_size`/`ServerConfig::with_max_header_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub max_header_bytes: usize,
    /// Maximum request and response header count.
    pub max_header_count: usize,
    /// Maximum request body size.
    #[deprecated(
        since = "0.16.0",
        note = "use `ServerConfig::max_body_size`/`ServerConfig::with_max_body_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub max_body_bytes: usize,
    /// Maximum logical response size, including the response body.
    #[deprecated(
        since = "0.16.0",
        note = "use `ServerConfig::max_response_size`/`ServerConfig::with_max_response_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub max_response_bytes: usize,
    /// Deadline for one complete request read or response write.
    pub request_timeout: Duration,
}

impl Default for ServerConfig {
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    fn default() -> Self {
        Self {
            max_connections: DEFAULT_MAX_CONNECTIONS,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_header_count: DEFAULT_MAX_HEADER_COUNT,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
        }
    }
}

impl ServerConfig {
    /// Construct and validate a server configuration.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] when a resource limit is zero,
    /// the header count cannot carry the transport framing fields or exceeds
    /// the parser's fixed storage, or the deadline is zero.
    #[deprecated(
        since = "0.16.0",
        note = "use `ServerConfig::new_sized` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn new(
        max_connections: usize,
        max_header_bytes: usize,
        max_header_count: usize,
        max_body_bytes: usize,
        max_response_bytes: usize,
        request_timeout: Duration,
    ) -> io::Result<Self> {
        Self::from_bytes(
            max_connections,
            max_header_bytes,
            max_header_count,
            max_body_bytes,
            max_response_bytes,
            request_timeout,
        )
    }

    /// Construct and validate a server configuration with typed size limits.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_http::ServerConfig;
    /// use std::time::Duration;
    ///
    /// let config = ServerConfig::new_sized(
    ///     8,
    ///     byte_size(4096),
    ///     16,
    ///     byte_size(64 * 1024),
    ///     byte_size(256 * 1024),
    ///     Duration::from_secs(2),
    /// )?;
    /// assert_eq!(config.max_connections(), 8);
    /// assert_eq!(config.max_header_size(), Ok(byte_size(4096)));
    /// assert_eq!(config.max_body_size(), Ok(byte_size(64 * 1024)));
    /// assert_eq!(config.max_response_size(), Ok(byte_size(256 * 1024)));
    /// assert!(
    ///     ServerConfig::new_sized(8, byte_size(0), 16, byte_size(1), byte_size(1), Duration::from_secs(2))
    ///         .is_err()
    /// );
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] when a size is not a whole
    /// number of bytes or does not fit in `usize`, a resource limit is zero,
    /// the header count cannot carry the transport framing fields or exceeds
    /// the parser's fixed storage, or the deadline is zero.
    pub fn new_sized(
        max_connections: usize,
        max_header_size: ByteSize,
        max_header_count: usize,
        max_body_size: ByteSize,
        max_response_size: ByteSize,
        request_timeout: Duration,
    ) -> io::Result<Self> {
        Self::from_bytes(
            max_connections,
            byte_count(max_header_size)?,
            max_header_count,
            byte_count(max_body_size)?,
            byte_count(max_response_size)?,
            request_timeout,
        )
    }

    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    fn from_bytes(
        max_connections: usize,
        max_header_bytes: usize,
        max_header_count: usize,
        max_body_bytes: usize,
        max_response_bytes: usize,
        request_timeout: Duration,
    ) -> io::Result<Self> {
        let config = Self {
            max_connections,
            max_header_bytes,
            max_header_count,
            max_body_bytes,
            max_response_bytes,
            request_timeout,
        };
        config.validate()?;
        Ok(config)
    }

    /// Maximum size of one request head.
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the raw limit is above
    /// [`moirai_core::bytes::MAX_BYTES`], such as a `usize::MAX` "no limit".
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    pub fn max_header_size(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size_usize(self.max_header_bytes)
    }

    /// Maximum size of one request body.
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the raw limit is above
    /// [`moirai_core::bytes::MAX_BYTES`], such as a `usize::MAX` "no limit".
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    pub fn max_body_size(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size_usize(self.max_body_bytes)
    }

    /// Maximum logical size of one response, including its body.
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the raw limit is above
    /// [`moirai_core::bytes::MAX_BYTES`], such as a `usize::MAX` "no limit".
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    pub fn max_response_size(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size_usize(self.max_response_bytes)
    }

    /// Set the maximum size of one request head.
    ///
    /// # Errors
    /// Returns [`ByteSizeError`] when `size` is not a whole number of bytes or
    /// does not fit in `usize`.
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    pub fn with_max_header_size(mut self, size: ByteSize) -> Result<Self, ByteSizeError> {
        self.max_header_bytes = byte_count(size)?;
        Ok(self)
    }

    /// Set the maximum size of one request body.
    ///
    /// # Errors
    /// Returns [`ByteSizeError`] when `size` is not a whole number of bytes or
    /// does not fit in `usize`.
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    pub fn with_max_body_size(mut self, size: ByteSize) -> Result<Self, ByteSizeError> {
        self.max_body_bytes = byte_count(size)?;
        Ok(self)
    }

    /// Set the maximum logical size of one response, including its body.
    ///
    /// # Errors
    /// Returns [`ByteSizeError`] when `size` is not a whole number of bytes or
    /// does not fit in `usize`.
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    pub fn with_max_response_size(mut self, size: ByteSize) -> Result<Self, ByteSizeError> {
        self.max_response_bytes = byte_count(size)?;
        Ok(self)
    }

    /// Set the maximum number of concurrent accepted connections.
    ///
    /// Like the other setters this does not validate; [`Self::validate`]
    /// runs before the server binds.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_http::ServerConfig;
    /// use std::time::Duration;
    ///
    /// let config = ServerConfig::default()
    ///     .with_max_connections(32)
    ///     .with_max_header_count(16)
    ///     .with_request_timeout(Duration::from_secs(5))
    ///     .with_max_body_size(byte_size(64 * 1024))?;
    /// config.validate().expect("bounded limits");
    ///
    /// assert_eq!(config.max_connections(), 32);
    /// assert_eq!(config.max_header_count(), 16);
    /// assert_eq!(config.request_timeout(), Duration::from_secs(5));
    /// assert_eq!(config.max_body_size(), Ok(byte_size(64 * 1024)));
    /// # Ok::<(), moirai_core::bytes::ByteSizeError>(())
    /// ```
    #[must_use]
    pub const fn with_max_connections(mut self, max_connections: usize) -> Self {
        self.max_connections = max_connections;
        self
    }

    /// Set the maximum request and response header count.
    #[must_use]
    pub const fn with_max_header_count(mut self, max_header_count: usize) -> Self {
        self.max_header_count = max_header_count;
        self
    }

    /// Set the deadline for one complete request read or response write.
    #[must_use]
    pub const fn with_request_timeout(mut self, request_timeout: Duration) -> Self {
        self.request_timeout = request_timeout;
        self
    }

    /// Maximum number of concurrent accepted connections.
    #[must_use]
    pub const fn max_connections(&self) -> usize {
        self.max_connections
    }

    /// Maximum request and response header count.
    #[must_use]
    pub const fn max_header_count(&self) -> usize {
        self.max_header_count
    }

    /// Deadline for one complete request read or response write.
    #[must_use]
    pub const fn request_timeout(&self) -> Duration {
        self.request_timeout
    }

    /// Maximum request-head bytes, for the parser's hot path.
    #[allow(deprecated)] // Reads the deprecated raw storage without converting.
    pub(crate) const fn header_bytes(&self) -> usize {
        self.max_header_bytes
    }

    /// Maximum request-body bytes, for the parser's hot path.
    #[allow(deprecated)] // Reads the deprecated raw storage without converting.
    pub(crate) const fn body_bytes(&self) -> usize {
        self.max_body_bytes
    }

    /// Maximum logical response bytes, for the encoder's hot path.
    #[allow(deprecated)] // Reads the deprecated raw storage without converting.
    pub(crate) const fn response_bytes(&self) -> usize {
        self.max_response_bytes
    }

    /// Validate this configuration before allocating or binding sockets.
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] for a zero bound, unsupported
    /// header count, or zero deadline.
    // The deprecated raw fields remain this type's storage until 0.17.0.
    #[allow(deprecated)]
    pub fn validate(&self) -> io::Result<()> {
        if self.max_connections == 0
            || self.max_header_bytes == 0
            || self.max_header_count < 2
            || self.max_header_count > MAX_HEADER_SLOTS
            || self.max_body_bytes == 0
            || self.max_response_bytes == 0
            || self.request_timeout.is_zero()
        {
            return Err(invalid_input(
                "HTTP server limits and deadline must be non-zero and bounded",
            ));
        }
        Ok(())
    }
}

fn invalid_input(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typed_sizes_round_trip_and_reject_partial_bytes() {
        use moirai_core::bytes::{Byte, ByteSize, ByteSizeError, byte_size};

        let config = ServerConfig::default()
            .with_max_header_size(byte_size(8 * 1024))
            .and_then(|config| config.with_max_body_size(byte_size(2 * 1024 * 1024)))
            .and_then(|config| config.with_max_response_size(byte_size(3 * 1024 * 1024)))
            .expect("whole byte counts");
        assert_eq!(config.max_header_size(), Ok(byte_size(8 * 1024)));
        assert_eq!(config.max_body_size(), Ok(byte_size(2 * 1024 * 1024)));
        assert_eq!(config.max_response_size(), Ok(byte_size(3 * 1024 * 1024)));
        let unbounded = ServerConfig::from_bytes(
            1,
            usize::MAX,
            4,
            usize::MAX,
            usize::MAX,
            Duration::from_secs(1),
        )
        .expect("usize::MAX is a valid raw limit");
        #[cfg(target_pointer_width = "64")]
        assert_eq!(unbounded.max_body_size(), Err(ByteSizeError::TooLarge));
        #[cfg(not(target_pointer_width = "64"))]
        assert!(unbounded.max_body_size().is_ok());
        config.validate().expect("typed limits stay valid");

        // One and a half bytes.
        let partial = ByteSize::from_base(
            ByteSize::try_from_unit::<Byte>(1)
                .expect("one byte")
                .into_base()
                + 4,
        );
        assert_eq!(
            ServerConfig::default().with_max_body_size(partial),
            Err(ByteSizeError::NotWholeBytes)
        );
    }

    #[test]
    fn configuration_rejects_unbounded_values() {
        use moirai_core::bytes::byte_size;

        let kib = byte_size(1024);
        let second = Duration::from_secs(1);
        assert!(ServerConfig::new_sized(1, kib, 4, kib, kib, second).is_ok());
        assert!(ServerConfig::new_sized(0, kib, 4, kib, kib, second).is_err());
        assert!(ServerConfig::new_sized(1, byte_size(0), 4, kib, kib, second).is_err());
        assert!(ServerConfig::new_sized(1, kib, 1, kib, kib, second).is_err());
        assert!(ServerConfig::new_sized(1, kib, MAX_HEADER_SLOTS + 1, kib, kib, second).is_err());
        assert!(ServerConfig::new_sized(1, kib, 4, kib, kib, Duration::ZERO).is_err());
    }

    #[test]
    fn sized_constructor_rejects_partial_bytes() {
        use moirai_core::bytes::{Byte, ByteSize, byte_size};

        // One and a half bytes.
        let partial = ByteSize::from_base(
            ByteSize::try_from_unit::<Byte>(1)
                .expect("one byte")
                .into_base()
                + 4,
        );
        let kib = byte_size(1024);
        let error = ServerConfig::new_sized(1, kib, 4, partial, kib, Duration::from_secs(1))
            .expect_err("partial byte");
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    }
}
