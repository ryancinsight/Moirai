//! Unit tests for execution contexts.

use super::async_ctx::AsyncContext;
use super::base::ExecutionContext;
use super::hybrid::owned_chunks;
use super::parallel::ParallelContext;
use moirai_executor::block_on;
use std::sync::Arc;

#[derive(Debug, PartialEq)]
struct NonClone(u64);

#[test]
fn owned_chunks_move_values_without_clone_bound() {
    let chunks = owned_chunks((0..5).map(NonClone).collect(), 2);
    let values = chunks
        .into_iter()
        .flatten()
        .map(|item| item.0)
        .collect::<Vec<_>>();

    assert_eq!(values, vec![0, 1, 2, 3, 4]);
}

#[test]
fn non_clone_parallel_context_execute_iter_consumes_items() {
    let data = (0..6).map(NonClone).collect::<Vec<_>>();

    let mapped = ParallelContext::with_chunk_size(2)
        .execute_iter(data, |item| item.0.wrapping_mul(3))
        .expect("parallel context map should consume non-clone items");

    assert_eq!(mapped, vec![0, 3, 6, 9, 12, 15]);
}

#[test]
fn non_clone_async_context_execute_iter_consumes_items() {
    let data = (0..4).map(NonClone).collect::<Vec<_>>();

    let mapped = AsyncContext::with_batch_size(2)
        .execute_iter(data, |item| item.0.wrapping_add(1))
        .expect("async context map should consume non-clone items");

    assert_eq!(mapped, vec![1, 2, 3, 4]);
}

#[test]
fn async_context_map_runs_bounded_concurrently_and_preserves_order() {
    block_on(async {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let context = ExecutionContext::Async(AsyncContext::new().with_max_concurrent(4));
        let active_count = Arc::new(AtomicUsize::new(0));
        let max_observed = Arc::new(AtomicUsize::new(0));

        let active_count_clone = active_count.clone();
        let max_observed_clone = max_observed.clone();

        let mapped = context
            .execute_async_iter((0..8).collect::<Vec<_>>(), move |value| {
                let active_count = active_count_clone.clone();
                let max_observed = max_observed_clone.clone();
                async move {
                    let active = active_count.fetch_add(1, Ordering::SeqCst) + 1;
                    let mut current = max_observed.load(Ordering::SeqCst);
                    while active > current {
                        match max_observed.compare_exchange_weak(
                            current,
                            active,
                            Ordering::SeqCst,
                            Ordering::SeqCst,
                        ) {
                            Ok(_) => break,
                            Err(actual) => current = actual,
                        }
                    }
                    // Yield after admission so another bounded slot can run. The
                    // overlap assertion observes scheduler progress, not a timer.
                    yield_once().await;
                    active_count.fetch_sub(1, Ordering::SeqCst);
                    value * 2
                }
            })
            .await
            .expect("async map should complete");

        assert_eq!(mapped, vec![0, 2, 4, 6, 8, 10, 12, 14]);
        assert!(
            max_observed.load(Ordering::SeqCst) > 1,
            "bounded concurrent map should execute tasks concurrently"
        );
    });
}

#[test]
fn async_context_filter_runs_bounded_concurrently_and_preserves_order() {
    block_on(async {
        let context = ExecutionContext::Async(AsyncContext::new().with_max_concurrent(4));

        let filtered = context
            .execute_async_filter((0..8).collect::<Vec<_>>(), |value| {
                let value = *value;
                async move {
                    yield_once().await;
                    value % 2 == 0
                }
            })
            .await
            .expect("async filter should complete");

        assert_eq!(filtered, vec![0, 2, 4, 6]);
    });
}

#[test]
fn parallel_context_async_for_each_visits_every_item_once() {
    block_on(async {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let visits = Arc::new((0..64).map(|_| AtomicUsize::new(0)).collect::<Vec<_>>());
        let observed = Arc::clone(&visits);
        ExecutionContext::Parallel(ParallelContext::new())
            .execute_async_for_each((0..64).collect::<Vec<_>>(), move |index| {
                let observed = Arc::clone(&observed);
                async move {
                    observed[index].fetch_add(1, Ordering::Relaxed);
                }
            })
            .await
            .expect("parallel-context async for-each should complete");

        assert!(
            visits
                .iter()
                .all(|count| count.load(Ordering::Relaxed) == 1),
            "parallel-context async for-each must visit every item exactly once"
        );
    });
}

async fn yield_once() {
    let mut yielded = false;
    std::future::poll_fn(|cx| {
        if yielded {
            return std::task::Poll::Ready(());
        }
        yielded = true;
        cx.waker().wake_by_ref();
        std::task::Poll::Pending
    })
    .await;
}

#[test]
fn hybrid_thresholds_and_midpoint_handle_bounds_without_overflow() {
    use super::hybrid::{ExecutionStrategy, HybridConfig, PerformanceHistory};

    let cfg = HybridConfig::default();
    let h = PerformanceHistory::new();
    assert_eq!(h.recommend_strategy(10, &cfg), ExecutionStrategy::Async);
    assert_eq!(
        h.recommend_strategy(50_000, &cfg),
        ExecutionStrategy::Parallel
    );
    assert_eq!(h.recommend_strategy(5_499, &cfg), ExecutionStrategy::Async);
    assert_eq!(
        h.recommend_strategy(5_500, &cfg),
        ExecutionStrategy::Parallel
    );

    let hi_cfg = HybridConfig {
        parallel_threshold: usize::MAX - 10,
        async_threshold: usize::MAX,
        ..HybridConfig::default()
    };
    assert_eq!(
        h.recommend_strategy(usize::MAX - 6, &hi_cfg),
        ExecutionStrategy::Async
    );
    assert_eq!(
        h.recommend_strategy(usize::MAX - 5, &hi_cfg),
        ExecutionStrategy::Parallel
    );
}

#[test]
fn hybrid_explores_unmeasured_strategy_and_picks_faster_ewma() {
    use super::hybrid::{ExecutionStrategy, HybridConfig, PerformanceHistory};
    use std::time::Duration;

    let cfg = HybridConfig::default();
    let mut only_async = PerformanceHistory::new();
    for _ in 0..10 {
        only_async.record_async_time(Duration::from_millis(50));
    }
    assert_eq!(
        only_async.recommend_strategy(5_000, &cfg),
        ExecutionStrategy::Parallel
    );

    let mut slow_parallel = PerformanceHistory::new();
    slow_parallel.record_parallel_time(Duration::from_millis(900));
    slow_parallel.record_async_time(Duration::from_millis(100));
    assert_eq!(
        slow_parallel.recommend_strategy(5_000, &cfg),
        ExecutionStrategy::Async
    );

    let mut slow_async = PerformanceHistory::new();
    slow_async.record_async_time(Duration::from_millis(900));
    slow_async.record_parallel_time(Duration::from_millis(100));
    assert_eq!(
        slow_async.recommend_strategy(5_000, &cfg),
        ExecutionStrategy::Parallel
    );

    let nan_cfg = HybridConfig {
        adaptation_factor: f64::NAN,
        ..HybridConfig::default()
    };
    assert_eq!(
        slow_async.recommend_strategy(5_000, &nan_cfg),
        ExecutionStrategy::Parallel
    );
}

#[test]
fn hybrid_normalizes_per_item_applies_ewma_hysteresis_and_periodic_explore() {
    use super::hybrid::{ExecutionStrategy, HybridConfig, PerformanceHistory};
    use std::time::Duration;

    let mut h = PerformanceHistory::new();
    h.record_parallel_sample(Duration::from_millis(100), 10_000, 10);
    h.record_async_sample(Duration::from_millis(50), 1_000, 10);
    assert_eq!(
        h.recommend_strategy(5_000, &HybridConfig::default()),
        ExecutionStrategy::Parallel
    );

    // 5% hysteresis retains the last strategy on a small 3% advantage.
    let mut hyst = PerformanceHistory::new();
    hyst.record_parallel_sample(Duration::from_millis(97), 1_000, 10);
    hyst.record_async_sample(Duration::from_millis(100), 1_000, 10);
    assert_eq!(
        hyst.recommend_strategy(5_000, &HybridConfig::default()),
        ExecutionStrategy::Async
    );

    // High EWMA alpha reacts to the latest sample immediately.
    let responsive = HybridConfig {
        adaptation_factor: 1.0,
        ..HybridConfig::default()
    };
    let mut ewma_h = PerformanceHistory::new();
    ewma_h.record_parallel_sample(Duration::from_millis(10), 1_000, 4);
    ewma_h.record_parallel_sample(Duration::from_millis(500), 1_000, 4);
    ewma_h.record_async_sample(Duration::from_millis(50), 1_000, 4);
    assert_eq!(
        ewma_h.recommend_strategy(5_000, &responsive),
        ExecutionStrategy::Async
    );

    // Trimming keeps only `history_window` observations, and decision_count == 16 explores.
    let mut capped = PerformanceHistory::new();
    capped.record_parallel_sample(Duration::from_millis(10), 1_000, 2);
    for _ in 0..15 {
        capped.record_async_sample(Duration::from_millis(100), 1_000, 2);
    }
    assert_eq!(capped.parallel_samples.len(), 1);
    assert_eq!(capped.async_samples.len(), 2);
    assert_eq!(capped.decision_count, 16);
    assert_eq!(
        capped.recommend_strategy(5_000, &HybridConfig::default()),
        ExecutionStrategy::Async
    );
}

#[test]
fn parallel_context_execute_reduce_preserves_index_order_and_handles_non_clone() {
    let ctx = ParallelContext::with_chunk_size(4);
    assert_eq!(
        ctx.execute_reduce(Vec::<u64>::new(), |a, b| a + b)
            .expect("empty reduce must succeed"),
        None
    );
    assert_eq!(
        ctx.execute_reduce(vec![42_u64], |a, b| a + b)
            .expect("single-item reduce must succeed"),
        Some(42)
    );

    let labels: Vec<String> = (0..13).map(|i| format!("{i}")).collect();
    let expected = labels.join("-");
    let combined = ctx
        .execute_reduce(labels, |left, right| format!("{left}-{right}"))
        .expect("chunked reduce must succeed");
    assert_eq!(combined, Some(expected));

    let non_clone: Vec<NonClone> = (1..=11).map(NonClone).collect();
    let reduced = ctx
        .execute_reduce(non_clone, |left, right| NonClone(left.0 + right.0))
        .expect("chunked non-clone reduce must succeed");
    assert_eq!(reduced, Some(NonClone(66)));
}

#[test]
fn parallel_context_execute_filter_preserves_order_and_handles_non_clone() {
    let ctx = ParallelContext::with_chunk_size(4);
    assert_eq!(
        ctx.execute_filter(Vec::<u64>::new(), |_| true)
            .expect("empty filter must succeed"),
        Vec::<u64>::new()
    );
    assert_eq!(
        ctx.execute_filter(vec![1_u64, 2, 3], |&v| v % 2 == 1)
            .expect("single-chunk filter must succeed"),
        vec![1, 3]
    );

    let items: Vec<NonClone> = (0..15).map(NonClone).collect();
    let filtered = ctx
        .execute_filter(items, |item| item.0 % 3 == 0)
        .expect("chunked non-clone filter must succeed");
    assert_eq!(
        filtered,
        vec![
            NonClone(0),
            NonClone(3),
            NonClone(6),
            NonClone(9),
            NonClone(12)
        ]
    );
    assert!(
        ctx.execute_filter((0..10).map(NonClone).collect(), |_| false)
            .expect("all-dropped filter must succeed")
            .is_empty()
    );
}

#[test]
fn hybrid_and_async_contexts_dispatch_filter_and_reduce_and_record_samples() {
    use super::hybrid::{HybridConfig, HybridContext};

    block_on(async {
        let mut parallel_hybrid = HybridContext::with_config(HybridConfig {
            parallel_threshold: 0,
            async_threshold: 0,
            ..HybridConfig::default()
        });
        parallel_hybrid.parallel_context = ParallelContext::with_chunk_size(4);

        let filtered = parallel_hybrid
            .execute_filter((0..12_u64).collect(), |&v| v % 2 == 0)
            .expect("hybrid parallel filter must succeed");
        assert_eq!(filtered, vec![0, 2, 4, 6, 8, 10]);

        let reduced = parallel_hybrid
            .execute_reduce((0..10).map(|i| format!("{i}")).collect(), |a, b| {
                format!("{a}{b}")
            })
            .expect("hybrid parallel reduce must succeed");
        assert_eq!(reduced, Some("0123456789".to_string()));
        assert_eq!(
            parallel_hybrid
                .performance_history
                .lock()
                .expect("history lock poisoned")
                .parallel_samples
                .len(),
            2
        );

        let async_ctx = ExecutionContext::Async(AsyncContext::new());
        assert_eq!(
            async_ctx
                .execute_filter((0..6_u64).collect(), |&v| v >= 3)
                .expect("async filter must succeed"),
            vec![3, 4, 5]
        );
        assert_eq!(
            async_ctx
                .execute_reduce((0..5).map(|i| format!("{i}")).collect(), |a, b| {
                    format!("{a}{b}")
                })
                .await
                .expect("async reduce must succeed"),
            Some("01234".to_string())
        );

        let facade_reduced = crate::facade::MoiraiIterator::new(
            (0..12_u64).collect(),
            ExecutionContext::Parallel(ParallelContext::with_chunk_size(4)),
        )
        .filter(|&v| v % 2 == 0)
        .map(|v| format!("{v}"))
        .reduce_parallel(|a, b| format!("{a}-{b}"))
        .await;
        assert_eq!(facade_reduced, Some("0-2-4-6-8-10".to_string()));
    });
}

// I/O-bound batches overlap on the blocking lane, at most `max_concurrent` at a
// time, and the results keep input order.
#[test]
fn async_context_execute_iter_overlaps_blocking_batches_within_its_bound() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let (active_in, peak_in) = (active.clone(), peak.clone());

    let mapped = AsyncContext::with_batch_size(1)
        .with_max_concurrent(2)
        .execute_iter((0..8_u64).collect(), move |value| {
            let now = active_in.fetch_add(1, Ordering::SeqCst) + 1;
            peak_in.fetch_max(now, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(20));
            active_in.fetch_sub(1, Ordering::SeqCst);
            value * 10
        })
        .expect("async context map");

    assert_eq!(mapped, (0..8).map(|value| value * 10).collect::<Vec<_>>());
    assert!(
        peak.load(Ordering::SeqCst) <= 2,
        "never more than max_concurrent at once"
    );
    if std::thread::available_parallelism().map_or(1, usize::from) >= 2 {
        assert_eq!(peak.load(Ordering::SeqCst), 2, "blocking batches overlap");
    }
}

#[test]
fn async_context_execute_iter_runs_a_single_batch_on_the_caller() {
    let caller = std::thread::current().id();
    let mapped = AsyncContext::with_batch_size(16)
        .execute_iter((0..16_u32).collect(), move |value| {
            assert_eq!(std::thread::current().id(), caller);
            value + 1
        })
        .expect("async context map");
    assert_eq!(mapped, (1..=16).collect::<Vec<_>>());
}

#[test]
#[should_panic(expected = "AsyncContext::execute_iter")]
fn async_context_execute_iter_reports_a_panicking_batch() {
    let _ = AsyncContext::with_batch_size(1).execute_iter((0..8_u32).collect(), |value| {
        assert_ne!(value, 5, "batch failed");
        value
    });
}

// A panicking batch fails the call only after every other batch has run, on
// the blocking lanes or on the caller, so no claimed batch is silently lost.
#[test]
fn async_context_execute_iter_runs_every_other_batch_before_reporting_a_panic() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const ITEMS: u32 = 16;
    let mapped = Arc::new(AtomicUsize::new(0));
    let mapped_in = Arc::clone(&mapped);

    let previous_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(|_| {}));
    let outcome = std::panic::catch_unwind(move || {
        AsyncContext::with_batch_size(1)
            .with_max_concurrent(4)
            .execute_iter((0..ITEMS).collect(), move |value| {
                assert_ne!(value, 5, "batch failed");
                mapped_in.fetch_add(1, Ordering::SeqCst);
                value
            })
    });
    std::panic::set_hook(previous_hook);

    let payload = outcome.expect_err("the panicking batch must fail the call");
    let message = crate::test_support::panic_message(&*payload);
    assert!(
        message.contains("AsyncContext::execute_iter"),
        "unexpected panic: {message:?}"
    );
    assert_eq!(
        mapped.load(Ordering::SeqCst),
        ITEMS as usize - 1,
        "every batch but the panicking one must still run"
    );
}
