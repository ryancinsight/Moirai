//! Metric registry and snapshot collection.

use std::{
    collections::HashMap,
    sync::{RwLock, RwLockReadGuard, RwLockWriteGuard},
    time::SystemTime,
};

use crate::{Counter, Gauge, Histogram, MetricsSnapshot};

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

    /// Get or create a counter by name.
    #[must_use]
    pub fn counter(&self, name: &str) -> Counter {
        self.collector.counter(name)
    }

    /// Get or create a gauge by name.
    #[must_use]
    pub fn gauge(&self, name: &str) -> Gauge {
        self.collector.gauge(name)
    }

    /// Get or create a histogram by name.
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
    counters: RwLock<HashMap<String, Counter>>,
    gauges: RwLock<HashMap<String, Gauge>>,
    histograms: RwLock<HashMap<String, Histogram>>,
}

impl MetricsCollector {
    /// Create a new metrics collector.
    #[must_use]
    pub fn new() -> Self {
        Self {
            counters: RwLock::new(HashMap::new()),
            gauges: RwLock::new(HashMap::new()),
            histograms: RwLock::new(HashMap::new()),
        }
    }

    /// Get or create a counter by name.
    #[must_use]
    pub fn counter(&self, name: &str) -> Counter {
        get_or_create(&self.counters, name)
    }

    /// Get or create a gauge by name.
    #[must_use]
    pub fn gauge(&self, name: &str) -> Gauge {
        get_or_create(&self.gauges, name)
    }

    /// Get or create a histogram by name.
    #[must_use]
    pub fn histogram(&self, name: &str) -> Histogram {
        get_or_create(&self.histograms, name)
    }

    /// Collect all metrics into a value snapshot.
    #[must_use]
    pub fn collect(&self) -> MetricsSnapshot {
        let counters = read_map(&self.counters)
            .iter()
            .map(|(name, counter)| (name.clone(), counter.get()))
            .collect();
        let gauges = read_map(&self.gauges)
            .iter()
            .map(|(name, gauge)| (name.clone(), gauge.get()))
            .collect();
        let histograms = read_map(&self.histograms)
            .iter()
            .map(|(name, histogram)| (name.clone(), histogram.stats()))
            .collect();

        MetricsSnapshot {
            timestamp: SystemTime::now(),
            counters,
            gauges,
            histograms,
        }
    }
}

fn get_or_create<T: Default + Clone>(map: &RwLock<HashMap<String, T>>, name: &str) -> T {
    if let Some(metric) = read_map(map).get(name) {
        return metric.clone();
    }
    let mut guard = write_map(map);
    if let Some(metric) = guard.get(name) {
        return metric.clone();
    }
    let metric = T::default();
    guard.insert(name.to_owned(), metric.clone());
    metric
}

fn read_map<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn write_map<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
