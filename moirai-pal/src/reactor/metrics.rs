use std::sync::OnceLock;
use std::sync::atomic::AtomicU64;
use std::time::Instant;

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
