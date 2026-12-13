//! Public facade equivalence across widths, orders and delivery failures.
#![cfg(feature = "iter")]
use moirai::pipeline::{BlockingTask, CancellationToken, PipelineError, SyncTask, source};
use proptest::prelude::*;
use std::{
    cell::Cell,
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
};
use tracing::info_span;

fn traced(f: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, f);
}

fn check<const ORDERED: bool>(values: &[i16], caps: [NonZeroUsize; 2], workers: [NonZeroUsize; 2]) {
    let mut out = Vec::new();
    let reads = Cell::new(0usize);
    let delivered = Cell::new(0usize);
    let stream = info_span!("arrange", ORDERED, ?caps, ?workers).in_scope(|| {
        source(values.iter().inspect(|_| {
            reads.set(reads.get() + 1);
            assert!(reads.get() - delivered.get() <= caps[0].get() + caps[1].get());
        }))
        .workers(workers[0])
        .stage(BlockingTask, caps[0], |&x| Ok::<_, ()>(i64::from(x) + 2))
        .workers(workers[1])
        .stage(SyncTask, caps[1], |x| Ok(x * x))
    });
    let sink = |pair| {
        delivered.set(delivered.get() + 1);
        out.push(pair);
        Ok(())
    };
    info_span!("act")
        .in_scope(|| {
            if ORDERED {
                stream.ordered().try_for_each(sink)
            } else {
                stream.unordered().try_for_each(sink)
            }
        })
        .expect("valid input");
    info_span!("assert").in_scope(|| {
        if !ORDERED {
            out.sort_unstable_by_key(|p| p.0);
        }
        let expected: Vec<_> = values
            .iter()
            .enumerate()
            .map(|(index, &x)| {
                let x = i64::from(x);
                (index, x * x + 4 * x + 4)
            })
            .collect();
        assert_eq!(out, expected);
    });
}

proptest! {
    #![proptest_config(ProptestConfig{cases:128,rng_seed:proptest::test_runner::RngSeed::Fixed(819),failure_persistence:None,..ProptestConfig::default()})]
    #[test]
    fn indexed_graph_matches_expanded_polynomial(values in prop::collection::vec(any::<i16>(),0..97),sizes in prop::array::uniform4(1_usize..=9)){
        traced(||{
            let [a,b,c,d]=sizes.map(|size|NonZeroUsize::new(size).expect("positive"));
            check::<true>(&values,[a,b],[c,d]);
            check::<false>(&values,[a,b],[c,d]);
        });
    }
}

#[test]
fn caller_panics_cancel_before_join_and_pending_outputs_drop() {
    struct Item<'a>(&'a std::sync::atomic::AtomicUsize);
    use std::sync::atomic::{AtomicUsize, Ordering};
    impl Drop for Item<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
    traced(|| {
        for fail_source in [true, false] {
            let token = info_span!("arrange").in_scope(CancellationToken::new);
            let alive = AtomicUsize::new(0);
            let inputs = (0..).map(|index| {
                assert!(!fail_source || index != 5, "source failed");
                alive.fetch_add(1, Ordering::Relaxed);
                Item(&alive)
            });
            let cap = NonZeroUsize::new(3).expect("positive");
            let panic = info_span!("act").in_scope(|| {
                catch_unwind(AssertUnwindSafe(|| {
                    source(inputs)
                        .with_cancellation(&token)
                        .workers(cap)
                        .stage(SyncTask, cap, Ok::<_, ()>)
                        .try_for_each(|(i, _)| {
                            assert!(fail_source || i != 2, "sink failed");
                            Ok(())
                        })
                }))
            });
            info_span!("assert").in_scope(|| {
                let payload = panic.expect_err("callback panic");
                assert_eq!(
                    payload.downcast_ref::<&str>(),
                    Some(&if fail_source {
                        "source failed"
                    } else {
                        "sink failed"
                    })
                );
                assert!(token.is_cancelled());
                assert_eq!(alive.load(Ordering::Relaxed), 0);
            });
        }
    });
}

#[test]
fn downstream_failure_keeps_source_position() {
    traced(|| {
        let width = info_span!("arrange").in_scope(|| NonZeroUsize::new(3).expect("positive"));
        let mut delivered = Vec::new();
        let result = info_span!("act").in_scope(|| {
            source(11..31)
                .workers(width)
                .stage(BlockingTask, width, |i| Ok(i * 3))
                .stage(SyncTask, width, |x| if x == 54 { Err(x) } else { Ok(x) })
                .try_for_each(|(idx, _)| {
                    delivered.push(idx);
                    Ok(())
                })
        });
        info_span!("assert").in_scope(|| {
            assert!(matches!(
                result,
                Err(PipelineError::Item {
                    index: 7,
                    source: 54
                })
            ));
            assert!(delivered.iter().copied().eq(0..delivered.len()));
            assert!(delivered.len() <= 7);
        });
    });
}

#[test]
fn three_stage_credit_and_resource_accounting_survives_sink_stop() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    struct Lease<'a>(&'a AtomicUsize, usize);
    impl Drop for Lease<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, SeqCst);
        }
    }
    traced(|| {
        for cancel in [false, true] {
            let live = AtomicUsize::new(0);
            let sent = Cell::new(0);
            let retired = Cell::new(0);
            let stop = CancellationToken::new();
            let [a, b, c] = [2, 5, 3].map(|x| NonZeroUsize::new(x).expect("positive"));
            let input = (0..300).map(|i| {
                sent.set(i + 1);
                assert!(sent.get() - retired.get() <= a.get() + b.get() + c.get());
                live.fetch_add(1, SeqCst);
                Lease(&live, i)
            });
            let result = source(input)
                .with_cancellation(&stop)
                .workers(a)
                .stage(BlockingTask, a, Ok::<_, usize>)
                .workers(b)
                .stage(SyncTask, b, |mut lease| {
                    lease.1 *= 7;
                    Ok(lease)
                })
                .workers(c)
                .stage(SyncTask, c, |mut lease| {
                    lease.1 += 1;
                    Ok(lease)
                })
                .ordered()
                .try_for_each(|(index, lease)| {
                    assert_eq!(index, retired.get());
                    assert_eq!(lease.1, index * 7 + 1);
                    retired.set(index + 1);
                    if index == 63 {
                        if !cancel {
                            return Err(index);
                        }
                        stop.cancel();
                    }
                    Ok(())
                });
            if cancel {
                assert!(matches!(result, Err(PipelineError::Cancelled)));
            } else {
                assert!(matches!(
                    result,
                    Err(PipelineError::Item {
                        index: 63,
                        source: 63
                    })
                ));
            }
            assert!(stop.is_cancelled());
            assert_eq!(retired.get(), 64);
            assert!(sent.get() <= 73);
            assert_eq!(live.load(SeqCst), 0);
        }
    });
}
