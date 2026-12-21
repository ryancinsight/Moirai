use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use moirai_core::time::AtomicDuration;

/// Performance metrics for the reactor
#[derive(Debug, Default)]
pub struct ReactorMetrics {
    /// Total events processed
    pub events_processed: AtomicU64,
    /// Average event processing time.
    pub avg_event_time: AtomicDuration,
    /// Peak number of registered file descriptors
    pub peak_fd_count: AtomicU64,
    /// Reactor uptime
    pub start_time: OnceLock<Instant>,
}

impl ReactorMetrics {
    /// Total events processed.
    ///
    /// The getters read with `Relaxed` ordering.
    ///
    /// ```
    /// use moirai_pal::reactor::ReactorMetrics;
    /// use std::sync::atomic::Ordering;
    ///
    /// let metrics = ReactorMetrics::default();
    /// metrics.events_processed.fetch_add(3, Ordering::Relaxed);
    /// assert_eq!(metrics.events_processed(), 3);
    /// assert_eq!(metrics.peak_fd_count(), 0);
    /// assert_eq!(metrics.start_time(), None);
    /// ```
    #[must_use]
    pub fn events_processed(&self) -> u64 {
        self.events_processed.load(Ordering::Relaxed)
    }

    /// Average event processing time.
    #[must_use]
    pub fn avg_event_time(&self) -> Duration {
        self.avg_event_time.load(Ordering::Relaxed)
    }

    /// Peak number of registered file descriptors.
    #[must_use]
    pub fn peak_fd_count(&self) -> u64 {
        self.peak_fd_count.load(Ordering::Relaxed)
    }

    /// When the reactor started, once it has.
    #[must_use]
    pub fn start_time(&self) -> Option<Instant> {
        self.start_time.get().copied()
    }
}
