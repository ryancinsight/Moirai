//! A two-worker reduction has two remote slots and one caller chunk.
use moirai_core::{
    Priority,
    error::{ExecutorError, TaskError},
};
use moirai_executor::{SyncTask, ThreadScheduler};
use std::{
    cell::Cell,
    sync::atomic::{AtomicUsize, Ordering},
};
use tracing::info_span;

#[repr(align(256))]
struct Mask<'a> {
    bits: Cell<usize>,
    live: &'a AtomicUsize,
}

impl<'a> Mask<'a> {
    fn new(bits: usize, live: &'a AtomicUsize) -> Self {
        live.fetch_add(1, Ordering::Relaxed);
        Self {
            bits: Cell::new(bits),
            live,
        }
    }
}

impl Clone for Mask<'_> {
    fn clone(&self) -> Self {
        Self::new(self.bits.get(), self.live)
    }
}

impl Drop for Mask<'_> {
    fn drop(&mut self) {
        self.live.fetch_sub(1, Ordering::Relaxed);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Case {
    Success,
    WorkerPanic,
    CombinePanic,
}

#[test]
fn indexed_reduction_drains_and_drops_every_payload() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let scheduler =
        info_span!("arrange").in_scope(|| ThreadScheduler::new(2, "mask").expect("two workers"));
    for case in [Case::WorkerPanic, Case::CombinePanic, Case::Success] {
        let live = AtomicUsize::new(0);
        let result = info_span!("act", ?case).in_scope(|| {
            scheduler.map_reduce_indexed::<SyncTask, _, _, _>(
                Priority::Normal,
                None,
                9,
                Mask::new(0, &live),
                |i| {
                    assert!(!(case == Case::WorkerPanic && i == 4), "second chunk");
                    Mask::new(1 << i, &live)
                },
                |left, right| {
                    // Only the first final combine sees the complete middle chunk on the right.
                    assert!(
                        !(case == Case::CombinePanic && right.bits.get() == 0b111000),
                        "combine"
                    );
                    left.bits.set(left.bits.get() | right.bits.get());
                    left
                },
            )
        });
        let _assert = info_span!("assert", ?case).entered();
        if case == Case::Success {
            assert_eq!(result.expect("reuse after panic").bits.get(), (1 << 9) - 1);
        } else {
            assert!(matches!(
                result,
                Err(ExecutorError::SpawnFailed(TaskError::Panicked))
            ));
        }
        assert_eq!(live.load(Ordering::Relaxed), 0);
    }
    scheduler.shutdown();
}
