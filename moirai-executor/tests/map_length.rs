//! Isolated process because the panic hook observes every executor thread.
use moirai_core::{
    error::{ExecutorError, TaskError},
    executor::ExecutorConfig,
};
use moirai_executor::{HybridExecutor, SyncTask};
use std::{
    num::NonZeroUsize,
    sync::atomic::{AtomicUsize, Ordering::Relaxed},
};

struct Owned<'a>(&'a AtomicUsize);
impl Drop for Owned<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Relaxed);
    }
}

#[test]
fn malformed_iterators_report_without_panicking() {
    static PANICS: AtomicUsize = AtomicUsize::new(0);
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let mut executor = tracing::info_span!("arrange").in_scope(|| {
        HybridExecutor::new(ExecutorConfig {
            worker_threads: 2,
            ..ExecutorConfig::default()
        })
        .expect("two workers")
    });
    let previous = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |event| {
        PANICS.fetch_add(1, Relaxed);
        previous(event);
    }));
    for shutdown in [false, true] {
        if shutdown {
            executor.shutdown().expect("shutdown");
        }
        for len in [0, 1, 3] {
            let made = AtomicUsize::new(0);
            let drops = AtomicUsize::new(0);
            let result = tracing::info_span!("act", shutdown, len).in_scope(|| {
                executor.map_collect_chunks_or_inline::<SyncTask, _, _, _>(
                    259,
                    NonZeroUsize::new(2).expect("two slots"),
                    |i, r| {
                        let size = if i == 67 { len } else { r.len() };
                        (0..size).map(|_| {
                            made.fetch_add(1, Relaxed);
                            Owned(&drops)
                        })
                    },
                )
            });
            let _assert = tracing::info_span!("assert").entered();
            assert!(matches!(
                result,
                Err(ExecutorError::SpawnFailed(TaskError::Panicked))
            ));
            assert_eq!(PANICS.load(Relaxed), 0);
            assert!(made.load(Relaxed) >= len);
            assert_eq!(made.load(Relaxed), drops.load(Relaxed));
        }
    }
}
