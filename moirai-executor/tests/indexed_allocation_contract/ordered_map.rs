//! Measure disjoint completion storage separately from the transferred result.
use super::{
    HARNESS,
    allocation_ledger::{MnemosyneHooks, measure},
};
use moirai_core::{executor::ExecutorConfig, memory::CACHE_LINE_SIZE};
use moirai_executor::{HybridExecutor, SyncTask};
use std::{
    num::NonZeroUsize,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};
use tracing::info_span;

struct Item<'a>(&'a AtomicUsize);
impl Drop for Item<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Relaxed);
    }
}

#[test]
fn completion_storage_transfers_only_the_result() {
    let _serial = HARNESS.lock().expect("harness lock");
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let mut executor = info_span!("arrange").in_scope(|| {
        HybridExecutor::new(ExecutorConfig {
            worker_threads: 2,
            ..ExecutorConfig::default()
        })
        .expect("two workers")
    });
    let width = NonZeroUsize::new(3).expect("nonzero");
    let _hooks = MnemosyneHooks::install();
    for shutdown in [false, true] {
        if shutdown {
            executor.shutdown().expect("shutdown");
        }
        for count in [CACHE_LINE_SIZE + 1, CACHE_LINE_SIZE, 1, 0] {
            let len = (count * width.get()).saturating_sub(1);
            let (result, ledger) = info_span!("act", count, shutdown).in_scope(|| {
                measure(|| {
                    executor
                        .map_collect_chunks_or_inline::<SyncTask, _, _, _>(
                            len,
                            width,
                            |index, range| range.map(move |i| i * 7 + index),
                        )
                        .expect("ordered result")
                })
            });
            let _assert = info_span!("assert").entered();
            assert_eq!(result.len(), len);
            assert!(result.iter().enumerate().all(|(i, &v)| v == i * 7 + i / 3));
            let heap = count > CACHE_LINE_SIZE;
            assert_eq!(ledger.direct.allocations(), usize::from(heap));
            assert_eq!(
                ledger.direct.peak,
                if heap {
                    isize::try_from(count).expect("small table")
                } else {
                    0
                }
            );
            assert_eq!(ledger.direct.retained(), 0);
            if len != 0 {
                assert_eq!(ledger.global.block_count(len * size_of::<usize>()), 1);
            }
        }
        let count = CACHE_LINE_SIZE + 1;
        let created = AtomicUsize::new(0);
        let dropped = AtomicUsize::new(0);
        let (result, ledger) = info_span!("act", shutdown).in_scope(|| {
            measure(|| {
                executor.map_collect_chunks_or_inline::<SyncTask, _, _, _>(
                    count * 3,
                    width,
                    |index, range| {
                        let take = if index == count / 2 { 2 } else { 3 };
                        range.take(take).map(|_| {
                            created.fetch_add(1, Relaxed);
                            Item(&dropped)
                        })
                    },
                )
            })
        });
        let _assert = info_span!("assert").entered();
        assert!(result.is_err());
        assert!(created.load(Relaxed) >= 2);
        assert_eq!(created.load(Relaxed), dropped.load(Relaxed));
        assert_eq!(ledger.direct.allocations(), 1);
        assert_eq!(ledger.direct.retained(), 0);
    }
}
