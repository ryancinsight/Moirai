//! Allocation contract for repeated lookups on registered metrics.
//!
//! This binary installs the Mnemosyne per-thread counting allocator, so it
//! stays isolated from the ordinary metrics unit-test harness. Each metric is
//! registered before the measured window; repeated hits must allocate nothing.

use mnemosyne::counting::{CountingAllocator, measure};
use moirai_metrics::Metrics;
use std::alloc::System;

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

#[test]
fn repeated_metric_lookups_allocate_nothing() {
    let metrics = Metrics::new();
    let base_counter = metrics.counter("hit_counter");
    let base_gauge = metrics.gauge("hit_gauge");
    let base_histogram = metrics.histogram("hit_histogram");

    base_counter.increment();
    base_gauge.set(42);
    base_histogram.record(2.5);

    let ((), delta) = measure(|| {
        let c = metrics.counter("hit_counter");
        let g = metrics.gauge("hit_gauge");
        let h = metrics.histogram("hit_histogram");
        let tc = metrics.try_counter("hit_counter").expect("hit");
        let tg = metrics.try_gauge("hit_gauge").expect("hit");
        let th = metrics.try_histogram("hit_histogram").expect("hit");
        c.increment();
        tc.increment();
        g.set(99);
        tg.increment();
        h.record(3.5);
        th.record(4.5);
    });
    let allocations = delta.allocations + delta.reallocations;

    assert_eq!(allocations, 0);
    assert_eq!(base_counter.get(), 3);
    assert_eq!(base_gauge.get(), 100);
    assert_eq!(base_histogram.stats().count, 3);
}
