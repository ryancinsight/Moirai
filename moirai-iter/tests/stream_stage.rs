//! Admission, suspended work, ordering and cancellation through public stages.
use core::{
    cell::Cell,
    future::Future,
    num::NonZeroUsize,
    pin::pin,
    task::{Context, Poll, Waker},
};
use futures::{Stream, StreamExt, channel::oneshot, executor::block_on, stream};
use moirai_executor::{BlockingTask, SyncTask};
use moirai_iter::stream::{Fold, Stage, StageError};
use tracing::info_span;

fn traced(f: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, f);
}

fn pair() -> NonZeroUsize {
    NonZeroUsize::new(2).expect("two slots")
}

#[test]
fn ordered_and_completion_modes_bound_a_stalled_head() {
    traced(|| {
        for ordered in [true, false] {
            let pulls = Cell::new(0);
            let (send, recv) = info_span!("arrange").in_scope(oneshot::channel);
            let mut wait = Some(recv);
            let source = stream::iter((0..6).inspect(|_| pulls.set(pulls.get() + 1)));
            let map = |i| {
                let gate = wait.take();
                async move {
                    if let Some(signal) = gate {
                        signal.await.expect("release head");
                    }
                    i * i
                }
            };
            let mut out = if ordered {
                Stage::ordered(pair()).map(source, map).left_stream()
            } else {
                Stage::completion(pair()).map(source, map).right_stream()
            };
            let mut cx = Context::from_waker(Waker::noop());
            let first =
                info_span!("act").in_scope(|| core::pin::Pin::new(&mut out).poll_next(&mut cx));
            info_span!("assert").in_scope(|| {
                assert_eq!(pulls.get(), 2);
                assert_eq!(
                    first,
                    if ordered {
                        Poll::Pending
                    } else {
                        Poll::Ready(Some(1))
                    }
                );
                send.send(()).expect("head retained");
                let mut rest = block_on(out.collect::<Vec<_>>());
                if !ordered {
                    rest.sort_unstable();
                }
                assert_eq!(
                    rest,
                    if ordered {
                        vec![0, 1, 4, 9, 16, 25]
                    } else {
                        vec![0, 4, 9, 16, 25]
                    }
                );
                assert_eq!(pulls.get(), 6);
            });
        }
    });
}

#[test]
fn error_or_cancellation_drops_every_admitted_borrow() {
    traced(|| {
        struct Held<'a>(&'a Cell<usize>);
        impl Drop for Held<'_> {
            fn drop(&mut self) {
                self.0.set(self.0.get() - 1);
            }
        }
        for fail in [false, true] {
            let live = Cell::new(0);
            let pulled = Cell::new(0);
            let source = info_span!("arrange")
                .in_scope(|| stream::iter((0..).inspect(|_| pulled.set(pulled.get() + 1))));
            let output = Stage::ordered(pair()).map(source, |x| {
                live.set(live.get() + 1);
                let item = Held(&live);
                async move {
                    if !fail || x != 0 {
                        core::future::pending::<()>().await;
                    }
                    drop(item);
                    Err::<usize, _>(x)
                }
            });
            let status = info_span!("act").in_scope(|| {
                let mut driver = pin!(
                    Fold::new(0_usize, |sum: &mut usize, x: Result<usize, i32>| {
                        *sum += x?;
                        Ok::<_, i32>(())
                    })
                    .consume(output, pair())
                );
                driver
                    .as_mut()
                    .poll(&mut Context::from_waker(Waker::noop()))
            });
            info_span!("assert").in_scope(|| {
                assert_eq!(
                    status,
                    if fail {
                        Poll::Ready(Err(0))
                    } else {
                        Poll::Pending
                    }
                );
                assert_eq!((pulled.get(), live.get()), (2, 0));
            });
        }
    });
}

#[test]
fn scoped_jobs_borrow_and_return_in_input_order() {
    traced(|| {
        let data = info_span!("arrange").in_scope(|| [3, 1, 4, 1, 5]);
        let reads = Cell::new(0);
        let source = data.iter().inspect(|_| reads.set(reads.get() + 1));
        let stage = Stage::ordered(pair());
        let iter = stage.scoped(SyncTask, source, |&x| Ok::<_, ()>(x * x));
        assert_eq!(reads.get(), 0);
        let result = info_span!("act").in_scope(|| {
            Fold::new(
                Vec::new(),
                |out: &mut Vec<i32>, item: Result<i32, StageError<()>>| {
                    out.push(item?);
                    Ok::<_, StageError<()>>(())
                },
            )
            .run(iter)
            .expect("scope joins")
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(result, [9, 1, 16, 1, 25]);
            assert_eq!(reads.get(), 5);
        });
    });
}

#[test]
fn partial_window_failure_and_unwind_stop_admission() {
    traced(|| {
        let calls = Cell::new(0);
        let source =
            info_span!("arrange").in_scope(|| (0..).inspect(|_| calls.set(calls.get() + 1)));
        let mut output = Stage::ordered(pair())
            .scoped(SyncTask, source, |i| if i == 1 { Err(i) } else { Ok(i) });
        let items = info_span!("act").in_scope(|| [output.next(), output.next(), output.next()]);
        info_span!("assert").in_scope(|| {
            assert!(matches!(
                items,
                [Some(Ok(0)), Some(Err(StageError::Item(1))), None]
            ));
            assert_eq!(calls.get(), 2);
            let panic = std::panic::catch_unwind(|| {
                Stage::completion(pair())
                    .scoped(SyncTask, 0..3, |i| {
                        assert_ne!(i, 1, "stage unwind");
                        Ok::<_, ()>(i)
                    })
                    .count()
            })
            .expect_err("worker panic must reach caller");
            assert!(
                panic
                    .downcast_ref::<String>()
                    .is_some_and(|s| s.contains("stage unwind"))
            );
        });
    });
}

#[test]
fn two_async_stages_bound_admission_without_materializing_the_source() {
    traced(|| {
        let count = Cell::new(0);
        let data =
            info_span!("arrange").in_scope(|| (1..=17).inspect(|_| count.set(count.get() + 1)));
        let first = Stage::ordered(pair()).map(stream::iter(data), |i| async move { i * 2 });
        let second = Stage::ordered(pair()).map(first, |i| async move { i + 1 });
        let result = info_span!("act").in_scope(|| {
            block_on(
                Fold::new(Vec::new(), |v: &mut Vec<i32>, x| {
                    v.push(x);
                    // Each stage can retain at most two undelivered items.
                    assert!(count.get() <= v.len() + 4);
                    Ok::<_, ()>(())
                })
                .consume(second, pair()),
            )
            .expect("ordered fold")
        });
        info_span!("assert")
            .in_scope(|| assert_eq!(result, (1..=17).map(|i| 2 * i + 1).collect::<Vec<_>>()));
    });
}

#[test]
fn nested_blocking_scope_joins_on_its_own_lane() {
    traced(|| {
        let stage = info_span!("arrange").in_scope(|| Stage::ordered(NonZeroUsize::MIN));
        let results = info_span!("act").in_scope(|| {
            stage
                .scoped(BlockingTask, [7], |value| {
                    let worker = std::thread::current().id();
                    let nested = stage.scoped(BlockingTask, [value], |x| {
                        Ok::<_, ()>((x * 3, std::thread::current().id() == worker))
                    });
                    nested.into_iter().next().expect("nested value")
                })
                .next()
                .expect("outer result")
                .expect("outer scope")
        });
        info_span!("assert").in_scope(|| assert_eq!(results, (21, true)));
    });
}

#[test]
fn blocking_production_overlaps_compute_with_equal_capacities() {
    traced(|| {
        use std::sync::{Mutex, mpsc};
        use std::time::Duration;
        let ((produce, from_producer), (compute, from_compute)) =
            info_span!("arrange").in_scope(|| (mpsc::channel(), mpsc::channel()));
        let from_compute = Mutex::new(from_compute);
        let from_producer = Mutex::new(from_producer);
        let stage = Stage::ordered(pair());
        let results = info_span!("act").in_scope(|| {
            let input = stage.scoped(BlockingTask, 0..4, |i| {
                if i == 1 {
                    produce.send(i).expect("producer sends");
                    assert_eq!(
                        from_compute
                            .lock()
                            .expect("lock")
                            .recv_timeout(Duration::from_secs(3)),
                        Ok(0)
                    );
                }
                Ok::<_, ()>(i)
            });
            stage
                .scoped(SyncTask, input, |value| {
                    let i = value?;
                    if i == 0 {
                        compute.send(i).expect("compute sends");
                        assert_eq!(
                            from_producer
                                .lock()
                                .expect("lock")
                                .recv_timeout(Duration::from_secs(3)),
                            Ok(1)
                        );
                    }
                    Ok::<_, StageError<()>>(i + 1)
                })
                .collect::<Result<Vec<_>, _>>()
                .expect("overlapping stages")
        });
        info_span!("assert").in_scope(|| assert_eq!(results, [1, 2, 3, 4]));
    });
}

#[test]
fn blocking_stage_drains_only_the_failed_window() {
    traced(|| {
        let reads = Cell::new(0);
        let source =
            info_span!("arrange").in_scope(|| (0..).inspect(|_| reads.set(reads.get() + 1)));
        let mut output = Stage::ordered(pair()).scoped(BlockingTask, source, |i| {
            if i == 1 { Err(i) } else { Ok(i) }
        });
        let steps = info_span!("act").in_scope(|| {
            let first = output.next();
            let initial = reads.get();
            (initial, first, output.next(), output.next())
        });
        info_span!("assert").in_scope(|| {
            assert!(matches!(
                steps,
                (1, Some(Ok(0)), Some(Err(StageError::Item(1))), None)
            ));
            assert_eq!(reads.get(), 3);
        });
    });
}

#[test]
fn blocking_compute_blocking_chain_progresses_on_one_worker() {
    use moirai_core::Priority;
    use moirai_executor::ThreadScheduler;
    use std::sync::atomic::{AtomicUsize, Ordering};
    traced(|| {
        let scheduler: ThreadScheduler = info_span!("arrange")
            .in_scope(|| ThreadScheduler::new(1, "stream-nested").expect("one worker"));
        let count = AtomicUsize::new(0);
        info_span!("act").in_scope(|| {
            scheduler
                .scope::<BlockingTask, _>(Priority::Normal, Some(0), |outer| {
                    outer.spawn(|_| {
                        scheduler
                            .scope::<SyncTask, _>(Priority::Normal, None, |middle| {
                                middle.spawn(|_| {
                                    scheduler
                                        .scope::<BlockingTask, _>(
                                            Priority::Normal,
                                            Some(0),
                                            |inner| {
                                                inner.spawn(|_| {
                                                    count.fetch_add(1, Ordering::Relaxed);
                                                })
                                            },
                                        )
                                        .expect("inner");
                                })
                            })
                            .expect("middle");
                    })
                })
                .expect("outer");
        });
        info_span!("assert").in_scope(|| assert_eq!(count.load(Ordering::Relaxed), 1));
    });
}
