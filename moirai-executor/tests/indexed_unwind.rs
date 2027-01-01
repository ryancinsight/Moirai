//! A secondary unwind must not end the lifetime of admitted jobs.
use moirai_core::Priority;
use moirai_executor::{SyncTask, ThreadScheduler};
use std::{
    panic::{AssertUnwindSafe, catch_unwind, panic_any},
    sync::{
        Arc, Barrier,
        atomic::{AtomicUsize, Ordering},
    },
};
use tracing::info_span;

struct Payload(Arc<Barrier>);
impl Drop for Payload {
    fn drop(&mut self) {
        self.0.wait();
        panic!("secondary unwind");
    }
}

#[test]
fn indexed_unwind_joins_borrowed_peers() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .without_time()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let scheduler =
        info_span!("arrange").in_scope(|| ThreadScheduler::new(2, "unwind").expect("two workers"));
    for reduction in [true, false] {
        let barrier = Arc::new(Barrier::new(2));
        let visited = AtomicUsize::new(0);
        let visit = |i: usize| {
            match i {
                0 => panic_any(Payload(barrier.clone())),
                3 => {
                    barrier.wait();
                    std::thread::yield_now();
                }
                _ => {}
            }
            visited.fetch_or(1 << i, Ordering::Relaxed);
        };
        let outcome = info_span!("act", reduction).in_scope(|| {
            catch_unwind(AssertUnwindSafe(|| {
                if reduction {
                    scheduler
                        .map_reduce_indexed::<SyncTask, _, _, _>(
                            Priority::Normal,
                            None,
                            9,
                            0usize,
                            |i| {
                                visit(i);
                                i
                            },
                            usize::wrapping_add,
                        )
                        .map(drop)
                } else {
                    scheduler.for_each_indexed::<SyncTask, _>(Priority::Normal, None, 9, visit)
                }
            }))
        });
        let _assert = info_span!("assert", reduction).entered();
        let payload = outcome.expect_err("caller resumes the secondary unwind");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"secondary unwind"));
        // Three equal ranges. Only the caller's range aborts.
        assert_eq!(visited.load(Ordering::Relaxed), 0b111111000);
    }
    scheduler.shutdown();
}
