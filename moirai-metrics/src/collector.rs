//! Metric registry and snapshot collection.

use std::{
    collections::HashMap,
    slice,
    sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard},
    time::SystemTime,
};

use crate::exporter::{HISTOGRAM_SUFFIXES, MetricKind, MetricNameError, check_name, metric_name};
use crate::{Counter, Gauge, Histogram, MetricsSnapshot};

#[derive(Debug, Default)]
struct CollectorInner {
    counters: HashMap<String, Counter>,
    gauges: HashMap<String, Gauge>,
    histograms: HashMap<String, Histogram>,
    exported_names: HashMap<String, (Arc<str>, MetricKind)>,
}

enum Claimed {
    Single(String),
    Histogram([String; 6]),
}

impl Claimed {
    fn as_slice(&self) -> &[String] {
        match self {
            Self::Single(name) => slice::from_ref(name),
            Self::Histogram(names) => names.as_slice(),
        }
    }
}

/// A metrics collection system.
#[derive(Debug, Default)]
pub struct Metrics {
    collector: MetricsCollector,
}

impl Metrics {
    /// Create a new metrics system.
    #[must_use]
    pub fn new() -> Self {
        Self {
            collector: MetricsCollector::new(),
        }
    }

    /// Get or create a counter.
    ///
    /// # Errors
    /// Returns [`MetricNameError`] on exported-name collision or reserved clash.
    pub fn try_counter(&self, name: &str) -> Result<Counter, MetricNameError> {
        self.collector.try_counter(name)
    }

    /// Get or create a gauge.
    ///
    /// # Errors
    /// Returns [`MetricNameError`] on exported-name collision or reserved clash.
    pub fn try_gauge(&self, name: &str) -> Result<Gauge, MetricNameError> {
        self.collector.try_gauge(name)
    }

    /// Get or create a histogram.
    ///
    /// # Errors
    /// Returns [`MetricNameError`] on exported-name collision or reserved clash.
    pub fn try_histogram(&self, name: &str) -> Result<Histogram, MetricNameError> {
        self.collector.try_histogram(name)
    }

    /// Get or create a counter by name.
    ///
    /// # Panics
    /// Panics on name collision; prefer [`Self::try_counter`].
    #[track_caller]
    #[must_use]
    pub fn counter(&self, name: &str) -> Counter {
        self.collector.counter(name)
    }

    /// Get or create a gauge by name.
    ///
    /// # Panics
    /// Panics on name collision; prefer [`Self::try_gauge`].
    #[track_caller]
    #[must_use]
    pub fn gauge(&self, name: &str) -> Gauge {
        self.collector.gauge(name)
    }

    /// Get or create a histogram by name.
    ///
    /// # Panics
    /// Panics on name collision; prefer [`Self::try_histogram`].
    #[track_caller]
    #[must_use]
    pub fn histogram(&self, name: &str) -> Histogram {
        self.collector.histogram(name)
    }

    /// Collect a snapshot of all registered metrics.
    #[must_use]
    pub fn collect(&self) -> MetricsSnapshot {
        self.collector.collect()
    }
}

/// A thread-safe metrics collector.
#[derive(Debug, Default)]
pub struct MetricsCollector {
    inner: RwLock<CollectorInner>,
}

impl MetricsCollector {
    /// Create a new metrics collector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            inner: RwLock::new(CollectorInner::default()),
        }
    }

    /// Get or create a counter.
    ///
    /// # Errors
    /// Returns [`MetricNameError`] on exported-name collision or reserved clash.
    pub fn try_counter(&self, name: &str) -> Result<Counter, MetricNameError> {
        self.get_or_create(
            name,
            MetricKind::Counter,
            |i| &i.counters,
            |i| &mut i.counters,
        )
    }

    /// Get or create a gauge.
    ///
    /// # Errors
    /// Returns [`MetricNameError`] on exported-name collision or reserved clash.
    pub fn try_gauge(&self, name: &str) -> Result<Gauge, MetricNameError> {
        self.get_or_create(name, MetricKind::Gauge, |i| &i.gauges, |i| &mut i.gauges)
    }

    /// Get or create a histogram.
    ///
    /// # Errors
    /// Returns [`MetricNameError`] on exported-name collision or reserved clash.
    pub fn try_histogram(&self, name: &str) -> Result<Histogram, MetricNameError> {
        self.get_or_create(
            name,
            MetricKind::Histogram,
            |i| &i.histograms,
            |i| &mut i.histograms,
        )
    }

    /// Get or create a counter by name.
    ///
    /// # Panics
    /// Panics on name collision; prefer [`Self::try_counter`].
    #[track_caller]
    #[must_use]
    pub fn counter(&self, name: &str) -> Counter {
        unwrap_reg(self.try_counter(name))
    }

    /// Get or create a gauge by name.
    ///
    /// # Panics
    /// Panics on name collision; prefer [`Self::try_gauge`].
    #[track_caller]
    #[must_use]
    pub fn gauge(&self, name: &str) -> Gauge {
        unwrap_reg(self.try_gauge(name))
    }

    /// Get or create a histogram by name.
    ///
    /// # Panics
    /// Panics on name collision; prefer [`Self::try_histogram`].
    #[track_caller]
    #[must_use]
    pub fn histogram(&self, name: &str) -> Histogram {
        unwrap_reg(self.try_histogram(name))
    }

    /// Collect all metrics into a consistent cross-kind value snapshot.
    #[must_use]
    pub fn collect(&self) -> MetricsSnapshot {
        let g = read_map(&self.inner);
        let counters = g
            .counters
            .iter()
            .map(|(k, v)| (k.clone(), v.get()))
            .collect();
        let gauges = g.gauges.iter().map(|(k, v)| (k.clone(), v.get())).collect();
        let histograms = g
            .histograms
            .iter()
            .map(|(k, v)| (k.clone(), v.stats()))
            .collect();
        MetricsSnapshot {
            timestamp: SystemTime::now(),
            counters,
            gauges,
            histograms,
        }
    }

    fn get_or_create<T: Default + Clone>(
        &self,
        name: &str,
        kind: MetricKind,
        map_ref: impl Fn(&CollectorInner) -> &HashMap<String, T>,
        map_mut: impl Fn(&mut CollectorInner) -> &mut HashMap<String, T>,
    ) -> Result<T, MetricNameError> {
        // Hot path: single read lock, zero allocations.
        if let Some(metric) = map_ref(&read_map(&self.inner)).get(name) {
            return Ok(metric.clone());
        }
        let mut g = write_map(&self.inner);
        if let Some(metric) = map_ref(&g).get(name) {
            return Ok(metric.clone());
        }
        let base = metric_name(name);
        let claimed = match kind {
            MetricKind::Counter | MetricKind::Gauge => Claimed::Single(base),
            MetricKind::Histogram => {
                Claimed::Histogram(HISTOGRAM_SUFFIXES.map(|s| format!("{base}{s}")))
            }
        };
        for exported in claimed.as_slice() {
            let existing = g
                .exported_names
                .get(exported)
                .map(|(owner, owner_kind)| (owner.as_ref(), *owner_kind));
            check_name(name, kind, exported, existing)?;
        }
        let owner: Arc<str> = Arc::from(name);
        match claimed {
            Claimed::Single(exported) => {
                g.exported_names.insert(exported, (owner, kind));
            }
            Claimed::Histogram(names) => {
                for exported in names {
                    g.exported_names
                        .insert(exported, (Arc::clone(&owner), kind));
                }
            }
        }
        let metric = T::default();
        map_mut(&mut g).insert(name.to_owned(), metric.clone());
        Ok(metric)
    }
}

#[track_caller]
fn unwrap_reg<T>(res: Result<T, MetricNameError>) -> T {
    match res {
        Ok(metric) => metric,
        Err(err) => panic!("{err}"),
    }
}

fn read_map<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn write_map<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
