//! Statistics types for channels.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Performance statistics for adaptive channel behavior
#[derive(Debug)]
pub(crate) struct ChannelStats {
    /// Total messages sent
    pub(crate) messages_sent: AtomicUsize,
    /// Total messages received
    pub(crate) messages_received: AtomicUsize,
    /// Number of times overflow pool was used
    pub(crate) overflow_events: AtomicUsize,
    /// Contention counter for adaptive behavior
    pub(crate) contention_count: AtomicUsize,
}

impl ChannelStats {
    pub(crate) fn new() -> Self {
        Self {
            messages_sent: AtomicUsize::new(0),
            messages_received: AtomicUsize::new(0),
            overflow_events: AtomicUsize::new(0),
            contention_count: AtomicUsize::new(0),
        }
    }

    /// Record a successful send operation
    pub(crate) fn record_send(&self) {
        self.messages_sent.fetch_add(1, Ordering::Relaxed);
    }

    /// Record a successful receive operation
    pub(crate) fn record_receive(&self) {
        self.messages_received.fetch_add(1, Ordering::Relaxed);
    }

    /// Record an overflow event
    pub(crate) fn record_overflow(&self) {
        self.overflow_events.fetch_add(1, Ordering::Relaxed);
    }

    /// Record contention
    pub(crate) fn record_contention(&self) {
        self.contention_count.fetch_add(1, Ordering::Relaxed);
    }

    /// Get send/receive ratio for adaptive behavior
    // justification: message counts converted to f64 for a ratio; precision loss
    // only occurs past 2^52 messages, unreachable for these counters in practice.
    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn get_throughput_ratio(&self) -> f64 {
        let sent = self.messages_sent.load(Ordering::Relaxed);
        let received = self.messages_received.load(Ordering::Relaxed);

        if received == 0 {
            return f64::INFINITY;
        }

        sent as f64 / received as f64
    }
}

/// Statistics snapshot for monitoring channel performance
#[derive(Debug, Clone)]
pub struct ChannelStatistics {
    /// Total number of messages successfully sent through the channel
    pub messages_sent: usize,
    /// Total number of messages successfully received from the channel
    pub messages_received: usize,
    /// Number of times the channel had to use overflow handling
    pub overflow_events: usize,
    /// Number of contention events detected during operations
    pub contention_count: usize,
    /// Current number of messages in the channel
    pub current_length: usize,
    /// Maximum capacity of the channel
    pub capacity: usize,
    /// Messages sent divided by messages received; infinite when nothing has
    /// been received yet
    pub throughput_ratio: f64,
}

impl ChannelStatistics {
    /// Total number of messages successfully sent through the channel.
    ///
    /// ```
    /// use moirai_core::channel::unified::UnifiedChannel;
    ///
    /// let channel = UnifiedChannel::<u32>::with_capacity(8).expect("valid capacity");
    /// channel.send(7).expect("room for one message");
    /// let stats = channel.stats();
    /// assert_eq!(stats.messages_sent(), 1);
    /// assert_eq!(stats.messages_received(), 0);
    /// assert_eq!(stats.current_length(), 1);
    /// assert!(stats.capacity() >= 8);
    /// ```
    #[must_use]
    pub const fn messages_sent(&self) -> usize {
        self.messages_sent
    }

    /// Total number of messages successfully received from the channel.
    #[must_use]
    pub const fn messages_received(&self) -> usize {
        self.messages_received
    }

    /// Number of times the channel had to use overflow handling.
    #[must_use]
    pub const fn overflow_events(&self) -> usize {
        self.overflow_events
    }

    /// Number of contention events detected during operations.
    #[must_use]
    pub const fn contention_count(&self) -> usize {
        self.contention_count
    }

    /// Number of messages in the channel when the snapshot was taken.
    #[must_use]
    pub const fn current_length(&self) -> usize {
        self.current_length
    }

    /// Maximum capacity of the channel.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Ratio of messages sent to messages received.
    #[must_use]
    pub const fn throughput_ratio(&self) -> f64 {
        self.throughput_ratio
    }
}
