use moirai_core::bytes::{ByteSize, ByteSizeError, byte_count_u64, try_byte_size};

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
    /// Statistics from typed read and written sizes and the three operation
    /// counts.
    ///
    /// ```
    /// use moirai_async::FileStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = FileStats::from_data(byte_size(100), byte_size(40), 3, 1, 2)?;
    /// assert_eq!(stats.data_read(), Ok(byte_size(100)));
    /// assert_eq!(stats.data_written(), Ok(byte_size(40)));
    /// assert_eq!(stats.read_operations(), 3);
    /// assert_eq!(stats.write_operations(), 1);
    /// assert_eq!(stats.seek_operations(), 2);
    /// # Ok::<(), moirai_core::bytes::ByteSizeError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::NotWholeBytes`] when either size is not a
    /// whole number of bytes.
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub fn from_data(
        read: ByteSize,
        written: ByteSize,
        read_operations: u64,
        write_operations: u64,
        seek_operations: u64,
    ) -> Result<Self, ByteSizeError> {
        Ok(Self {
            bytes_read: byte_count_u64(read)?,
            bytes_written: byte_count_u64(written)?,
            read_operations,
            write_operations,
            seek_operations,
        })
    }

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
