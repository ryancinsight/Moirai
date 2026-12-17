//! Point-in-time metric snapshots.

use std::collections::HashMap;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::HistogramStats;

/// A value snapshot of all metrics at one collection point.
#[derive(Debug, Clone, PartialEq)]
pub struct MetricsSnapshot {
    /// Collection instant.
    ///
    /// The Prometheus exporter prints this as Unix seconds under
    /// `moirai_snapshot_timestamp_seconds`. A time before the Unix epoch
    /// exports as zero. [`Default`] is the Unix epoch, which exports as zero.
    pub timestamp: SystemTime,
    /// Counter values by metric name.
    pub counters: HashMap<String, u64>,
    /// Gauge values by metric name.
    pub gauges: HashMap<String, i64>,
    /// Histogram statistics by metric name.
    pub histograms: HashMap<String, HistogramStats>,
}

impl Default for MetricsSnapshot {
    fn default() -> Self {
        Self {
            timestamp: UNIX_EPOCH,
            counters: HashMap::new(),
            gauges: HashMap::new(),
            histograms: HashMap::new(),
        }
    }
}
