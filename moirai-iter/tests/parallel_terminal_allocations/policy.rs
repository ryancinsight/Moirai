//! Check caller-local storage independent of scheduler and harness activity.
use super::support::{LEN, caller_allocations_of, serialize_test};
use futures::{StreamExt, executor::block_on, stream};
use moirai_iter::stream::{Inline, Local, Stage};
use std::num::NonZeroUsize;
use tracing::info_span;

#[test]
fn inline_allocates_nothing_and_local_reuses_a_fixed_window() {
    let _serial = serialize_test();
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, || {
        let width = info_span!("arrange").in_scope(|| NonZeroUsize::new(8).expect("credits"));
        let stage = Stage::ordered(width);
        let step = |x: usize| Ok::<_, ()>(2 * x + 1);
        let local = |len| {
            caller_allocations_of(|| {
                block_on(
                    stage
                        .with(Local)
                        .try_map(stream::iter(0..len), |x| std::future::ready(step(x)))
                        .fold(0_u64, |sum, result| {
                            std::future::ready(
                                sum + u64::try_from(result.expect("item")).expect("small"),
                            )
                        }),
                )
            })
        };
        let (inline, first, all) = info_span!("act").in_scope(|| {
            let inline = caller_allocations_of(|| {
                stage
                    .with(Inline)
                    .try_map(0..LEN, step)
                    .map(|value| u64::try_from(value.expect("item")).expect("small"))
                    .sum::<u64>()
            });
            (inline, local(width.get()), local(LEN))
        });
        info_span!("assert").in_scope(|| {
            // Sum of the first n odd integers is n².
            let expected = u64::try_from(LEN).expect("small").pow(2);
            assert_eq!(inline, (expected, 0));
            assert_eq!(first.0, u64::try_from(width.get()).expect("width").pow(2));
            assert_eq!(all, (expected, first.1));
        });
    });
}

/// Compare the public extension and the typed stage at equal credit counts.
/// Scheduler queue growth is workload-dependent. Record process-wide costs,
/// but gate correctness on the closed form, independent of machine speed.
#[test]
fn scheduled_and_extension_have_equal_work_and_report_dispatch_costs() {
    let _serial = serialize_test();
    use super::support::warmed_allocation_ledger;
    use moirai_iter::stream::{ConcurrentStreamExt, Scheduled};
    use std::time::Instant;
    let trace = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(trace, || {
        let (n, credits) = info_span!("arrange")
            .in_scope(|| (32_768_u64, NonZeroUsize::new(16).expect("credits")));
        for suspend in [false, true] {
            for scheduled in [false, true] {
                let step = move |x: u64| async move {
                    let mut pending = suspend;
                    std::future::poll_fn(|cx| {
                        if std::mem::take(&mut pending) {
                            cx.waker().wake_by_ref();
                            std::task::Poll::Pending
                        } else {
                            std::task::Poll::Ready(())
                        }
                    })
                    .await;
                    Ok::<_, ()>(3 * x + 1)
                };
                let run = |length| {
                    let start = Instant::now();
                    let source = stream::iter(0..length);
                    let sum = if scheduled {
                        block_on(
                            Stage::ordered(credits)
                                .with(Scheduled)
                                .try_map(source, step)
                                .fold(0, |sum, x| std::future::ready(sum + x.expect("item"))),
                        )
                    } else {
                        block_on(
                            source
                                .concurrent_map_ordered(credits.get(), step)
                                .fold(0, |sum, x| std::future::ready(sum + x.expect("item"))),
                        )
                    };
                    (sum, start.elapsed())
                };
                let ((sum, elapsed), calls, bytes) = info_span!("act", scheduled, suspend)
                    .in_scope(|| warmed_allocation_ledger(n, n, run));
                info_span!("assert", scheduled, suspend).in_scope(|| {
                    tracing::info!(n, calls, bytes, ?elapsed, "ordered dispatch");
                    assert_eq!(sum, n * (3 * n - 1) / 2);
                    // Every admission constructs one result channel with a
                    // shared Arc. This also detects an inactive counter.
                    assert!(u64::try_from(calls).expect("count fits") >= n);
                });
            }
        }
    });
}
