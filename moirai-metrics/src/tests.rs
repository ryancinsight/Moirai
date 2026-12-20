use std::time::{Duration, UNIX_EPOCH};

use super::{Histogram, Metrics, MetricsCollector, MetricsSnapshot, PrometheusExporter};

fn assert_close(actual: f64, expected: f64) {
    let tolerance = f64::EPSILON * 16.0 * expected.abs().max(1.0);
    assert!(
        (actual - expected).abs() <= tolerance,
        "actual {actual} expected {expected} tolerance {tolerance}"
    );
}

#[test]
fn metrics_handles_share_named_storage() {
    let metrics = Metrics::new();

    let first = metrics.counter("tasks_total");
    let second = metrics.counter("tasks_total");
    first.increment();
    second.add(4);

    let gauge = metrics.gauge("active_workers");
    gauge.set(3);
    metrics.gauge("active_workers").decrement();

    let histogram = metrics.histogram("task_seconds");
    histogram.record(1.0);
    metrics
        .histogram("task_seconds")
        .try_record(2.0)
        .expect("finite histogram sample must be accepted");

    let snapshot = metrics.collect();
    assert_eq!(snapshot.counters["tasks_total"], 5);
    assert_eq!(snapshot.gauges["active_workers"], 2);
    assert_eq!(snapshot.histograms["task_seconds"].count, 2);
    assert_eq!(snapshot.histograms["task_seconds"].sum, 3.0);
}

#[test]
fn histogram_stats_are_value_semantic() {
    let histogram = Histogram::new();
    for sample in [1.0, 2.0, 4.0] {
        histogram
            .try_record(sample)
            .expect("finite histogram sample must be accepted");
    }

    let stats = histogram.stats();
    assert_eq!(stats.count, 3);
    assert_eq!(stats.sum, 7.0);
    assert_eq!(stats.min, 1.0);
    assert_eq!(stats.max, 4.0);
    assert_close(stats.mean, 7.0 / 3.0);
    assert_close(stats.stddev, (14.0_f64 / 9.0).sqrt());

    assert!(histogram.try_record(f64::NAN).is_err());
    assert_eq!(histogram.stats(), stats);
}

#[test]
fn histogram_variance_survives_large_offset_small_spread() {
    // Large-mean/small-variance regime where the previous E[x²] − mean²
    // formulation cancels catastrophically: with mean = 1e9, mean² = 1e18 and
    // f64 ε ≈ 2.2e-16, the uncentered form's absolute error floor is
    // mean²·ε ≈ 220 — over 300× the true variance of 2/3 — so it returned 0
    // (after the negative clamp) with zero significant digits. Welford's
    // centered accumulation must recover the variance to near machine
    // precision.
    let offset = 1.0e9;
    let samples = [offset - 1.0, offset, offset + 1.0];
    let histogram = Histogram::new();
    for sample in samples {
        histogram
            .try_record(sample)
            .expect("finite histogram sample must be accepted");
    }

    let true_mean = offset;
    let true_var = 2.0 / 3.0; // population variance of {-1, 0, +1} around 0
    let stats = histogram.stats();
    assert_eq!(stats.count, 3);
    assert_eq!(stats.min, offset - 1.0);
    assert_eq!(stats.max, offset + 1.0);

    // Tolerance derived from Welford's error bound: relative error on m2 is
    // O(n·ε·κ) with condition number κ = √(1 + mean²/σ²) (Chan, Golub &
    // LeVeque 1983). Here n = 3, κ ≈ 1.22e9, so the variance tolerance is
    // n·ε·κ·σ² ≈ 5.4e-7 — nine orders of magnitude below the old formula's
    // ~220 error floor.
    let n = samples.len() as f64;
    let kappa = (1.0 + true_mean * true_mean / true_var).sqrt();
    let var_tol = n * f64::EPSILON * kappa * true_var;
    let variance = stats.stddev * stats.stddev;
    assert!(
        (variance - true_var).abs() <= var_tol,
        "variance {variance} must be within {var_tol} of {true_var}"
    );
    // Mean is conditioned at κ_mean ≈ 1 relative to its own magnitude.
    assert!((stats.mean - true_mean).abs() <= n * f64::EPSILON * true_mean);
}

#[test]
fn collector_snapshot_contains_registered_values() {
    let collector = MetricsCollector::new();
    collector.counter("requests_total").add(7);
    collector.gauge("queue_depth").set(-2);
    collector.histogram("latency_seconds").record(0.25);

    let snapshot = collector.collect();
    let secs = snapshot
        .timestamp
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs());
    assert!(secs > 0);
    assert_eq!(snapshot.counters["requests_total"], 7);
    assert_eq!(snapshot.gauges["queue_depth"], -2);
    assert_eq!(snapshot.histograms["latency_seconds"].count, 1);
    assert_eq!(snapshot.histograms["latency_seconds"].mean, 0.25);
}

#[test]
fn prometheus_exporter_emits_deterministic_values() {
    let collector = MetricsCollector::new();
    collector.counter("requests.total").add(3);
    collector.gauge("workers:active").set(2);
    collector.histogram("latency seconds").record(0.5);

    let output = PrometheusExporter::new().export(&collector.collect());
    assert!(output.contains("# TYPE requests_total counter"));
    assert!(output.contains("requests_total 3"));
    assert!(output.contains("# TYPE workers:active gauge"));
    assert!(output.contains("workers:active 2"));
    assert!(output.contains("# TYPE latency_seconds_count gauge"));
    assert!(output.contains("latency_seconds_count 1"));
    assert!(output.contains("latency_seconds_sum 0.5"));
}

#[test]
fn snapshot_timestamp_exports_whole_unix_seconds() {
    let timestamp = UNIX_EPOCH + Duration::from_secs(1_700_000_000) + Duration::from_millis(250);
    let snapshot = MetricsSnapshot {
        timestamp,
        counters: std::collections::HashMap::new(),
        gauges: std::collections::HashMap::new(),
        histograms: std::collections::HashMap::new(),
    };
    let output = PrometheusExporter::new().export(&snapshot);
    assert!(
        output.contains("moirai_snapshot_timestamp_seconds 1700000000\n")
            || output.contains("moirai_snapshot_timestamp_seconds 1700000000")
    );
    assert!(!output.contains("1700000000.25"));

    let epoch = MetricsSnapshot {
        timestamp: UNIX_EPOCH,
        counters: std::collections::HashMap::new(),
        gauges: std::collections::HashMap::new(),
        histograms: std::collections::HashMap::new(),
    };
    let epoch_output = PrometheusExporter::new().export(&epoch);
    assert!(epoch_output.contains("moirai_snapshot_timestamp_seconds 0"));
}

#[test]
fn concurrent_lookup_and_collect_share_metric_instances() {
    use std::sync::Arc;
    use std::thread;

    const THREADS: usize = 4;
    const ITERS: usize = 16;

    let metrics = Arc::new(Metrics::new());
    let handles: Vec<_> = (0..THREADS)
        .map(|_| {
            let metrics = Arc::clone(&metrics);
            thread::spawn(move || {
                for _ in 0..ITERS {
                    metrics.counter("shared_counter").increment();
                    metrics.gauge("shared_gauge").set(7);
                    metrics.histogram("shared_hist").record(1.0);
                    let _ = metrics.collect();
                }
            })
        })
        .collect();

    for handle in handles {
        handle.join().expect("metrics worker thread panicked");
    }

    let expected = u64::try_from(THREADS * ITERS).expect("small test count fits u64");
    let snapshot = metrics.collect();
    assert_eq!(snapshot.counters["shared_counter"], expected);
    assert_eq!(snapshot.gauges["shared_gauge"], 7);
    assert_eq!(snapshot.histograms["shared_hist"].count, expected);
}

fn assert_valid_prometheus_exposition(text: &str) {
    use std::collections::HashSet;
    let (mut families, mut series, mut active) = (HashSet::new(), HashSet::new(), None);
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let p: Vec<_> = rest.split_whitespace().collect();
            let [name, kind] = p.as_slice() else {
                panic!("bad TYPE: {line}")
            };
            assert!(matches!(*kind, "counter" | "gauge"), "bad type: {kind}");
            let mut ch = name.chars();
            assert!(
                ch.next()
                    .is_some_and(|c| c.is_ascii_alphabetic() || c == '_' || c == ':')
            );
            assert!(ch.all(|c| c.is_ascii_alphanumeric() || c == '_' || c == ':'));
            assert!(families.insert(*name), "duplicate # TYPE: {name}");
            active = Some(*name);
        } else {
            assert!(!line.starts_with('#'), "unexpected metadata: {line}");
            let p: Vec<_> = line.split_whitespace().collect();
            let [name, val] = p.as_slice() else {
                panic!("bad sample: {line}")
            };
            assert_eq!(active, Some(*name), "sample outside TYPE group: {line}");
            assert!(series.insert(*name), "duplicate series: {name}");
            assert!(val.parse::<f64>().expect("numeric value").is_finite());
        }
    }
    assert!(!families.is_empty(), "empty exposition");
}

#[test]
fn try_export_rejects_sanitization_kind_suffix_and_reserved_collisions() {
    use super::{HistogramStats, MetricKind, MetricNameError};
    use std::collections::HashMap;
    let exp = PrometheusExporter::new();
    let stats = HistogramStats {
        count: 1,
        sum: 0.5,
        min: 0.5,
        max: 0.5,
        mean: 0.5,
        stddev: 0.0,
    };
    let snap = |counters, gauges, histograms| MetricsSnapshot {
        timestamp: UNIX_EPOCH,
        counters,
        gauges,
        histograms,
    };
    assert!(matches!(
        exp.try_export(&snap(
            HashMap::from([
                ("http.requests".to_owned(), 1),
                ("http_requests".to_owned(), 2),
            ]),
            HashMap::new(),
            HashMap::new(),
        )),
        Err(MetricNameError::Collision { exported_name, existing_name, .. })
            if exported_name == "http_requests" && existing_name == "http.requests"
    ));
    assert!(matches!(
        exp.try_export(&snap(
            HashMap::from([("queue_depth".to_owned(), 1)]),
            HashMap::from([("queue_depth".to_owned(), 2)]),
            HashMap::new(),
        )),
        Err(MetricNameError::Collision {
            kind: MetricKind::Gauge,
            existing_kind: MetricKind::Counter,
            ..
        })
    ));
    assert!(
        exp.try_export(&snap(
            HashMap::from([("latency_count".to_owned(), 1)]),
            HashMap::new(),
            HashMap::from([("latency".to_owned(), stats.clone())]),
        ))
        .is_err()
    );
    let hist_collision = snap(
        HashMap::new(),
        HashMap::new(),
        HashMap::from([
            ("lat.s".to_owned(), stats.clone()),
            ("lat_s".to_owned(), stats.clone()),
        ]),
    );
    assert!(matches!(
        exp.try_export(&hist_collision),
        Err(MetricNameError::Collision {
            kind: MetricKind::Histogram,
            existing_kind: MetricKind::Histogram,
            ..
        })
    ));
    assert!(std::panic::catch_unwind(|| exp.export(&hist_collision)).is_err());
    assert!(matches!(
        exp.try_export(&snap(
            HashMap::from([("moirai.snapshot.timestamp.seconds".to_owned(), 1)]),
            HashMap::new(),
            HashMap::new(),
        )),
        Err(MetricNameError::ReservedName { .. })
    ));
    let ok = exp
        .try_export(&snap(
            HashMap::from([("http.requests".to_owned(), 3)]),
            HashMap::from([("workers:active".to_owned(), 2)]),
            HashMap::from([("latency".to_owned(), stats)]),
        ))
        .expect("distinct metrics must export");
    assert_valid_prometheus_exposition(&ok);
}

#[test]
fn metric_registration_rejects_collisions_atomically() {
    use super::{MetricKind, MetricNameError};
    let m = Metrics::new();
    m.counter("http.requests").add(3);
    assert!(matches!(
        m.try_counter("http_requests"),
        Err(MetricNameError::Collision { exported_name, existing_name, .. })
            if exported_name == "http_requests" && existing_name == "http.requests"
    ));
    m.counter("a-b").increment();
    assert!(m.try_counter("a b").is_err());
    m.counter("1abc").increment();
    assert!(m.try_counter("_1abc").is_err());
    m.gauge("queue_depth").set(7);
    assert!(matches!(
        m.try_counter("queue_depth"),
        Err(MetricNameError::Collision {
            kind: MetricKind::Counter,
            existing_kind: MetricKind::Gauge,
            ..
        })
    ));
    m.histogram("latency").record(0.25);
    assert!(m.try_counter("latency_count").is_err() && m.try_gauge("latency_stddev").is_err());
    m.gauge("req_stddev").set(1);
    assert!(m.try_histogram("req").is_err() && m.try_counter("req_count").is_ok());
    assert!(matches!(
        m.try_counter("moirai_snapshot_timestamp_seconds"),
        Err(MetricNameError::ReservedName { .. })
    ));
    assert!(matches!(
        m.try_gauge("moirai.snapshot.timestamp.seconds"),
        Err(MetricNameError::ReservedName { .. })
    ));
    assert_valid_prometheus_exposition(&PrometheusExporter::new().export(&m.collect()));
}

#[test]
fn concurrent_colliding_registration_admits_exactly_one() {
    use super::MetricNameError;
    use std::sync::{Arc, Barrier};
    use std::thread;

    let m = Arc::new(Metrics::new());
    let barrier = Arc::new(Barrier::new(2));
    let handles: Vec<_> = ["race.a", "race_a"]
        .into_iter()
        .map(|name| {
            let (m, barrier) = (Arc::clone(&m), Arc::clone(&barrier));
            thread::spawn(move || {
                barrier.wait();
                m.try_counter(name)
            })
        })
        .collect();
    let results: Vec<_> = handles
        .into_iter()
        .map(|h| h.join().expect("thread panicked"))
        .collect();
    let oks = results.iter().filter(|r| r.is_ok()).count();
    let collisions = results
        .iter()
        .filter(|r| matches!(r, Err(MetricNameError::Collision { .. })))
        .count();
    assert_eq!((oks, collisions), (1, 1));
    assert_valid_prometheus_exposition(&PrometheusExporter::new().export(&m.collect()));
}
