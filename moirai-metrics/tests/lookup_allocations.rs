//! Allocation contract for repeated lookups on registered metrics.
//!
//! This binary installs a counting global allocator, so it stays isolated from
//! the ordinary metrics unit-test harness. Each metric is registered before the
//! measured window; repeated hits must allocate nothing.

use core::sync::atomic::{AtomicUsize, Ordering};
use moirai_metrics::Metrics;
use std::alloc::{GlobalAlloc, Layout, System};

struct CountingAllocator;

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every operation delegates unchanged pointers and layouts to the
// system allocator; the counter observes calls without altering allocation.
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `layout` is forwarded unchanged to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: `layout` is forwarded unchanged to the system allocator.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        // SAFETY: `pointer` and `layout` came from this delegated allocator.
        unsafe { System.dealloc(pointer, layout) };
    }

    unsafe fn realloc(&self, pointer: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: the arguments are forwarded unchanged to the system
        // allocator that created `pointer`.
        unsafe { System.realloc(pointer, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

#[test]
fn repeated_metric_lookups_allocate_nothing() {
    let metrics = Metrics::new();
    let base_counter = metrics.counter("hit_counter");
    let base_gauge = metrics.gauge("hit_gauge");
    let base_histogram = metrics.histogram("hit_histogram");

    base_counter.increment();
    base_gauge.set(42);
    base_histogram.record(2.5);

    ALLOCATIONS.store(0, Ordering::Relaxed);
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
    let allocations = ALLOCATIONS.load(Ordering::Relaxed);

    assert_eq!(allocations, 0);
    assert_eq!(base_counter.get(), 3);
    assert_eq!(base_gauge.get(), 100);
    assert_eq!(base_histogram.stats().count, 3);
}
