use moirai_core::bytes::{ByteSize, ByteSizeError, try_byte_size};

/// Statistics for file operations
#[derive(Debug, Default, Clone)]
pub struct FileStats {
    /// Total bytes read through stateful stream operations on this handle.
    #[deprecated(
        since = "0.16.0",
        note = "use `FileStats::data_read` with `moirai_core::bytes::ByteSize`"
    )]
    pub bytes_read: u64,
    /// Total bytes written through this handle.
    #[deprecated(
        since = "0.16.0",
        note = "use `FileStats::data_written` with `moirai_core::bytes::ByteSize`"
    )]
    pub bytes_written: u64,
    /// Count of completed stateful stream read calls.
    pub read_operations: u64,
    /// Count of completed write calls.
    pub write_operations: u64,
    /// Count of completed seek calls.
    pub seek_operations: u64,
}

impl FileStats {
    /// Total bytes read through stateful stream operations on this handle.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `FileStats::data_read` with `moirai_core::bytes::ByteSize`"
    )]
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub const fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Total bytes written through this handle.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `FileStats::data_written` with `moirai_core::bytes::ByteSize`"
    )]
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Total data read through stateful stream operations, as a typed size.
    ///
    /// ```
    /// use moirai_async::FileStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = FileStats::default();
    /// assert_eq!(stats.data_read(), Ok(byte_size(0)));
    /// assert_eq!(stats.read_operations(), 0);
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub fn data_read(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_read)
    }

    /// Total data written through this handle, as a typed size.
    ///
    /// ```
    /// use moirai_async::FileStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = FileStats::default();
    /// assert_eq!(stats.data_written(), Ok(byte_size(0)));
    /// assert_eq!(stats.write_operations(), 0);
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub fn data_written(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_written)
    }

    /// Count one completed read of `bytes`.
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub(crate) const fn record_read(&mut self, bytes: u64) {
        self.bytes_read += bytes;
        self.read_operations += 1;
    }

    /// Count one completed write of `bytes`.
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub(crate) const fn record_write(&mut self, bytes: u64) {
        self.bytes_written += bytes;
        self.write_operations += 1;
    }

    /// Count of completed stateful stream read calls.
    #[must_use]
    pub const fn read_operations(&self) -> u64 {
        self.read_operations
    }

    /// Count of completed write calls.
    #[must_use]
    pub const fn write_operations(&self) -> u64 {
        self.write_operations
    }

    /// Count of completed seek calls.
    #[must_use]
    pub const fn seek_operations(&self) -> u64 {
        self.seek_operations
    }
}
