/// Statistics for file operations
#[derive(Debug, Default, Clone)]
pub struct FileStats {
    /// Total bytes read through stateful stream operations on this handle.
    pub bytes_read: u64,
    /// Total bytes written through this handle.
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
    ///
    /// ```
    /// use moirai_async::FileStats;
    ///
    /// let stats = FileStats::default();
    /// assert_eq!(stats.bytes_read(), 0);
    /// assert_eq!(stats.write_operations(), 0);
    /// ```
    #[must_use]
    pub const fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Total bytes written through this handle.
    #[must_use]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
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
