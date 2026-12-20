//! Prometheus text exposition.

use std::collections::HashMap;
use std::fmt::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::{HistogramStats, MetricsSnapshot};

/// Metric family kind tracked in the registry and exporter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    /// Monotonic counter.
    Counter,
    /// Point-in-time gauge.
    Gauge,
    /// Summary histogram exported under synthetic suffix families.
    Histogram,
}

impl fmt::Display for MetricKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Counter => "counter",
            Self::Gauge => "gauge",
            Self::Histogram => "histogram",
        })
    }
}

/// Error returned when a metric name collides or matches a reserved export name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetricNameError {
    /// The sanitized name matches `moirai_snapshot_timestamp_seconds`.
    ReservedName {
        /// Original metric name.
        name: String,
        /// Reserved exported name.
        exported_name: String,
    },
    /// The sanitized name (or a synthetic histogram suffix) is already claimed.
    Collision {
        /// Conflicting metric name.
        name: String,
        /// Kind of the conflicting metric.
        kind: MetricKind,
        /// Colliding exported name.
        exported_name: String,
        /// Existing owner's raw metric name.
        existing_name: String,
        /// Existing owner's kind.
        existing_kind: MetricKind,
    },
}

impl fmt::Display for MetricNameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ReservedName {
                name,
                exported_name,
            } => write!(f, "metric {name:?} uses reserved name {exported_name:?}"),
            Self::Collision {
                name,
                kind,
                exported_name,
                existing_name,
                existing_kind,
            } => write!(
                f,
                "{kind} {name:?} collides on {exported_name:?} with {existing_kind} {existing_name:?}"
            ),
        }
    }
}

impl std::error::Error for MetricNameError {}

/// Exported gauge reserved for the snapshot Unix timestamp.
pub(crate) const RESERVED_TIMESTAMP_NAME: &str = "moirai_snapshot_timestamp_seconds";

/// Synthetic suffixes emitted for each exported histogram.
pub(crate) const HISTOGRAM_SUFFIXES: [&str; 6] =
    ["_count", "_sum", "_min", "_max", "_mean", "_stddev"];

/// A zero-sized Prometheus text exporter.
#[derive(Debug, Default, Clone, Copy)]
pub struct PrometheusExporter;

impl PrometheusExporter {
    /// Create a new Prometheus exporter.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    /// Export metrics in Prometheus text format, validating that every emitted
    /// metric family name is unique and does not collide with
    /// `moirai_snapshot_timestamp_seconds`.
    ///
    /// # Errors
    /// Returns [`MetricNameError`] on name collision or reserved timestamp clash.
    pub fn try_export(&self, snapshot: &MetricsSnapshot) -> Result<String, MetricNameError> {
        let cap = snapshot
            .counters
            .len()
            .saturating_add(snapshot.gauges.len())
            .saturating_add(
                snapshot
                    .histograms
                    .len()
                    .saturating_mul(HISTOGRAM_SUFFIXES.len()),
            );
        let mut emitted: HashMap<String, (&str, MetricKind)> = HashMap::with_capacity(cap);
        let mut out = String::new();
        write_group(
            &mut out,
            RESERVED_TIMESTAMP_NAME,
            "gauge",
            unix_seconds(snapshot.timestamp),
        );
        let mut counters: Vec<_> = snapshot.counters.iter().collect();
        counters.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, value) in counters {
            let exported = metric_name(name);
            let existing = emitted.get(exported.as_str()).copied();
            check_name(name, MetricKind::Counter, &exported, existing)?;
            write_group(&mut out, &exported, "counter", *value);
            emitted.insert(exported, (name, MetricKind::Counter));
        }
        let mut gauges: Vec<_> = snapshot.gauges.iter().collect();
        gauges.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, value) in gauges {
            let exported = metric_name(name);
            let existing = emitted.get(exported.as_str()).copied();
            check_name(name, MetricKind::Gauge, &exported, existing)?;
            write_group(&mut out, &exported, "gauge", *value);
            emitted.insert(exported, (name, MetricKind::Gauge));
        }
        let mut histograms: Vec<_> = snapshot.histograms.iter().collect();
        histograms.sort_unstable_by(|a, b| a.0.cmp(b.0));
        for (name, stats) in histograms {
            let base = metric_name(name);
            let names = HISTOGRAM_SUFFIXES.map(|s| format!("{base}{s}"));
            for exported in &names {
                let existing = emitted.get(exported.as_str()).copied();
                check_name(name, MetricKind::Histogram, exported, existing)?;
            }
            write_histogram(&mut out, &names, stats);
            for exported in names {
                emitted.insert(exported, (name, MetricKind::Histogram));
            }
        }
        Ok(out)
    }

    /// Export metrics in Prometheus text format.
    ///
    /// # Panics
    /// Panics if a manual [`MetricsSnapshot`] has colliding or reserved names;
    /// use [`Self::try_export`] for fallible export.
    #[must_use]
    pub fn export(&self, snapshot: &MetricsSnapshot) -> String {
        match self.try_export(snapshot) {
            Ok(output) => output,
            Err(err) => panic!("invalid metrics snapshot: {err}"),
        }
    }
}

pub(crate) fn check_name(
    raw_name: &str,
    kind: MetricKind,
    exported_name: &str,
    existing: Option<(&str, MetricKind)>,
) -> Result<(), MetricNameError> {
    if exported_name == RESERVED_TIMESTAMP_NAME {
        return Err(MetricNameError::ReservedName {
            name: raw_name.to_owned(),
            exported_name: exported_name.to_owned(),
        });
    }
    if let Some((existing_name, existing_kind)) = existing {
        return Err(MetricNameError::Collision {
            name: raw_name.to_owned(),
            kind,
            exported_name: exported_name.to_owned(),
            existing_name: existing_name.to_owned(),
            existing_kind,
        });
    }
    Ok(())
}

/// Whole Unix seconds, or zero when `timestamp` precedes the epoch.
///
/// This is the previous `duration_since(UNIX_EPOCH).map_or(0, Duration::as_secs)`
/// conversion, so the exported gauge matches the old `u64` field.
fn unix_seconds(timestamp: SystemTime) -> u64 {
    timestamp
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn write_group<T>(output: &mut String, name: &str, metric_type: &str, value: T)
where
    T: std::fmt::Display,
{
    let _ = writeln!(output, "# TYPE {name} {metric_type}");
    let _ = writeln!(output, "{name} {value}");
}

fn write_histogram(output: &mut String, names: &[String; 6], stats: &HistogramStats) {
    write_group(output, &names[0], "gauge", stats.count);
    write_group(output, &names[1], "gauge", stats.sum);
    write_group(output, &names[2], "gauge", stats.min);
    write_group(output, &names[3], "gauge", stats.max);
    write_group(output, &names[4], "gauge", stats.mean);
    write_group(output, &names[5], "gauge", stats.stddev);
}

pub(crate) fn metric_name(name: &str) -> String {
    let mut sanitized = String::with_capacity(name.len().saturating_add(1));
    for (index, character) in name.chars().enumerate() {
        let valid = character.is_ascii_alphanumeric() || character == '_' || character == ':';
        let first_valid = character.is_ascii_alphabetic() || character == '_' || character == ':';
        if index == 0 && !first_valid {
            sanitized.push('_');
        }
        sanitized.push(if valid { character } else { '_' });
    }
    if sanitized.is_empty() {
        "_".to_owned()
    } else {
        sanitized
    }
}
