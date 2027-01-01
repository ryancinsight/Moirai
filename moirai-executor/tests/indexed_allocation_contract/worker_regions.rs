//! Expected direct allocations for nonempty, non-ZST worker queues.

use super::{
    HARNESS, LOCAL_QUEUE_PLANES, LocalQueueProbe, Priority, SyncTask, ThreadScheduler,
    allocation_ledger::{self, CounterSnapshot, MnemosyneHooks},
};
use std::{
    collections::BTreeMap,
    mem::size_of,
    sync::atomic::{AtomicIsize, AtomicUsize, Ordering},
};

// A generation has N payloads and N ownership stamps in independent regions.
const REGION_WIDTHS: [usize; 2] = [size_of::<LocalQueueProbe>(), size_of::<AtomicIsize>()];
pub(super) const REGIONS_PER_PLANE: usize = REGION_WIDTHS.len();

pub(super) fn assert_live(snapshot: &CounterSnapshot, capacities: impl Iterator<Item = usize>) {
    // Count multiplicities after combining planes and generations. At capacity
    // 256 the stamps have the same byte size as 16 payloads on this layout.
    let mut expected = BTreeMap::new();
    let mut bytes = 0;
    for capacity in capacities {
        for width in REGION_WIDTHS {
            let size = capacity * width;
            *expected.entry(size).or_insert(0_usize) += 1;
            bytes += size;
        }
    }
    let count = expected.values().sum::<usize>();
    assert_eq!(snapshot.allocations(), count);
    assert_eq!(snapshot.total_blocks(), count);
    assert_eq!(
        snapshot.retained(),
        isize::try_from(bytes).expect("bounded probe")
    );
    for (size, multiplicity) in expected {
        assert_eq!(
            snapshot.block_count(size),
            multiplicity,
            "regions of size {size}"
        );
    }
}

#[test]
fn worker_storage_releases_both_regions_on_final_drop() {
    let _serial = HARNESS.lock().expect("harness lock");
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    const WORKERS: usize = 2;
    const JOBS: usize = 257;
    let (_hooks, visits) = tracing::info_span!("arrange").in_scope(|| {
        (
            MnemosyneHooks::install(),
            [const { AtomicUsize::new(0) }; JOBS],
        )
    });
    // A single window must include both ends of every pointer's lifetime.
    // Shutdown joins the workers, but the final external handle still owns
    // queue metadata. Measure through destruction of that handle.
    let ((), snapshot) = tracing::info_span!("act", WORKERS, JOBS).in_scope(|| {
        allocation_ledger::measure(|| {
            let scheduler = ThreadScheduler::<256>::new_with_local_queue_initial_capacity(
                WORKERS,
                "worker-storage",
                256,
            )
            .expect("worker pool must start");
            scheduler
                .for_each_indexed::<SyncTask, _>(Priority::Normal, None, JOBS, |i| {
                    visits[i].fetch_add(1, Ordering::Relaxed);
                })
                .expect("indexed fan-out must complete");
            scheduler.shutdown();
            drop(scheduler);
        })
    });
    tracing::info_span!("assert").in_scope(|| {
        assert!(visits.iter().all(|v| v.load(Ordering::Relaxed) == 1));
        assert_eq!(
            snapshot.direct.allocations(),
            WORKERS * LOCAL_QUEUE_PLANES * REGIONS_PER_PLANE
        );
        assert_eq!(snapshot.direct.retained(), 0);
        assert_eq!(snapshot.direct.total_blocks(), 0);
    });
}
