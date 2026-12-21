//! Configuration for unified channels.

/// Capacity used by every channel constructor that does not take one.
///
/// Channels are bounded by default: an unbounded queue lets a producer that
/// outruns its consumer convert backpressure into unbounded memory growth,
/// which is a liveness failure under adversarial or merely bursty load. The
/// default therefore has to be a number, and this is it.
///
/// Derivation: 1024 slots is large enough that a producer burst spanning a
/// scheduler quantum never blocks on an otherwise-keeping-up consumer (the
/// runtime's own queue capacity is 256 jobs per worker), and small enough that
/// the resident bound is one pointer-sized slot array — 8 KiB for a
/// word-sized payload — per channel rather than a function of producer speed.
/// Power of two so the bounded MPMC ring uses it without rounding up.
///
/// Callers whose producer/consumer rates are known should pass an explicit
/// capacity instead of inheriting this one.
pub const DEFAULT_CHANNEL_CAPACITY: usize = 1024;

/// Channel configuration for unified memory management
#[derive(Debug, Clone)]
pub struct ChannelConfig {
    /// Buffer capacity (will be rounded to power of 2)
    pub capacity: usize,
    /// Whether to use memory pooling for overflow
    pub enable_pooling: bool,
    /// Maximum pool size for overflow handling
    pub max_pool_size: usize,
    /// Whether to enable batch operations
    pub enable_batching: bool,
    /// Batch size for bulk operations
    pub batch_size: usize,
}

impl Default for ChannelConfig {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_CHANNEL_CAPACITY,
            enable_pooling: true,
            max_pool_size: DEFAULT_CHANNEL_CAPACITY * 2,
            enable_batching: false,
            batch_size: 64,
        }
    }
}

impl ChannelConfig {
    /// Set the buffer capacity (rounded to a power of two by the channel).
    ///
    /// ```
    /// use moirai_core::channel::ChannelConfig;
    ///
    /// let config = ChannelConfig::default()
    ///     .with_capacity(256)
    ///     .with_pooling(false)
    ///     .with_max_pool_size(512)
    ///     .with_batching(true)
    ///     .with_batch_size(32);
    ///
    /// assert_eq!(config.capacity(), 256);
    /// assert!(!config.pooling_enabled());
    /// assert_eq!(config.max_pool_size(), 512);
    /// assert!(config.batching_enabled());
    /// assert_eq!(config.batch_size(), 32);
    /// ```
    #[must_use]
    pub const fn with_capacity(mut self, capacity: usize) -> Self {
        self.capacity = capacity;
        self
    }

    /// Set whether the channel uses memory pooling for overflow.
    #[must_use]
    pub const fn with_pooling(mut self, enabled: bool) -> Self {
        self.enable_pooling = enabled;
        self
    }

    /// Set the maximum pool size for overflow handling.
    #[must_use]
    pub const fn with_max_pool_size(mut self, size: usize) -> Self {
        self.max_pool_size = size;
        self
    }

    /// Set whether batch operations are enabled.
    #[must_use]
    pub const fn with_batching(mut self, enabled: bool) -> Self {
        self.enable_batching = enabled;
        self
    }

    /// Set the batch size for bulk operations.
    #[must_use]
    pub const fn with_batch_size(mut self, size: usize) -> Self {
        self.batch_size = size;
        self
    }

    /// Buffer capacity requested for the channel.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether the channel uses memory pooling for overflow.
    #[must_use]
    pub const fn pooling_enabled(&self) -> bool {
        self.enable_pooling
    }

    /// Maximum pool size for overflow handling.
    #[must_use]
    pub const fn max_pool_size(&self) -> usize {
        self.max_pool_size
    }

    /// Whether batch operations are enabled.
    #[must_use]
    pub const fn batching_enabled(&self) -> bool {
        self.enable_batching
    }

    /// Batch size for bulk operations.
    #[must_use]
    pub const fn batch_size(&self) -> usize {
        self.batch_size
    }
}
