//! End-to-end stream policy, cancellation and worker tests.
use moirai_executor::SyncTask;
use moirai_iter::stream::{Inline, Local, Scheduled, Scoped, Stage, StageError};
use std::num::NonZeroUsize;

use futures::{FutureExt, StreamExt, channel::oneshot, executor::block_on, stream};
use moirai_iter::stream::ConcurrentStreamExt;
use std::{sync::mpsc, time::Duration};
use tracing::info_span;

const WAIT: Duration = Duration::from_secs(4);
fn traced(f: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, f);
}

#[test]
fn dropping_distributed_stream_releases_suspended_jobs() {
    traced(|| {
        for ordered in [false, true] {
            let (inputs, gates) = info_span!("arrange", ordered).in_scope(|| {
                let mut gates = Vec::new();
                let mut inputs = Vec::new();
                for _ in 0..3 {
                    let (gate, wait) = oneshot::channel::<usize>();
                    gates.push(gate);
                    inputs.push(wait);
                }
                (inputs, gates)
            });
            let (started, observed) = mpsc::channel();
            let (released, retired) = mpsc::channel::<()>();
            let f = move |gate: oneshot::Receiver<usize>| {
                let signal = started.clone();
                let guard = released.clone();
                async move {
                    signal.send(()).expect("observer");
                    let result = gate.await.expect("live gate");
                    drop(guard);
                    result * result
                }
            };
            info_span!("act", ordered).in_scope(|| {
                let source = stream::iter(inputs);
                let stream = if ordered {
                    futures::future::Either::Left(source.concurrent_map_ordered(2, f))
                } else {
                    futures::future::Either::Right(source.concurrent_map(2, f))
                };
                let mut active = Box::pin(stream);
                assert!(active.next().now_or_never().is_none());
                for _ in 0..2 {
                    observed.recv_timeout(WAIT).expect("two admitted");
                }
                assert!(observed.try_recv().is_err());
                drop(active);
            });
            info_span!("assert", ordered).in_scope(|| {
                assert_eq!(
                    retired.recv_timeout(WAIT),
                    Err(mpsc::RecvTimeoutError::Disconnected)
                );
                for mut gate in gates {
                    block_on(gate.cancellation());
                    assert_eq!(gate.send(7), Err(7));
                }
            });
        }
    });
}

fn two() -> NonZeroUsize {
    NonZeroUsize::new(2).expect("positive")
}

fn polynomial(x: i64) -> Result<i64, i64> {
    if x == 5 {
        Err(x)
    } else {
        Ok((x - 3) * (x + 2))
    }
}
fn verify(results: impl IntoIterator<Item = Result<i64, StageError<i64>>>) {
    let mut it = results.into_iter();
    for x in [-4_i64, 2, 3] {
        assert_eq!(it.next().expect("output").expect("value"), x * x - x - 6);
    }
    assert!(matches!(it.next(), Some(Err(StageError::Item(5)))));
    assert!(it.next().is_none());
    assert!(it.next().is_none());
}

#[test]
fn policies_agree_through_the_first_ordered_error() {
    traced(|| {
        let (stage, values) =
            info_span!("arrange").in_scope(|| (Stage::ordered(two()), [-4, 2, 3, 5, 7]));
        let (inline, scoped, local, scheduled) = info_span!("act").in_scope(|| {
            let inline = stage
                .with(Inline)
                .try_map(values, polynomial)
                .collect::<Vec<_>>();
            let scoped = stage
                .with(Scoped(SyncTask))
                .try_map(values, polynomial)
                .collect::<Vec<_>>();
            let work = |x| async move { polynomial(x) };
            let local = block_on(
                stage
                    .with(Local)
                    .try_map(stream::iter(values), work)
                    .collect::<Vec<_>>(),
            );
            let scheduled = block_on(
                stage
                    .with(Scheduled)
                    .try_map(stream::iter(values), work)
                    .collect::<Vec<_>>(),
            );
            (inline, scoped, local, scheduled)
        });
        info_span!("assert").in_scope(|| {
            for result in [inline, scoped, local, scheduled] {
                verify(result)
            }
        });
    });
}

#[test]
fn delivered_error_cancels_parked_sibling_even_if_stream_is_retained() {
    traced(|| {
        let (mut gate, wait) = info_span!("arrange").in_scope(oneshot::channel::<i64>);
        let (start, ready) = oneshot::channel::<()>();
        let input = stream::iter([
            futures::future::Either::Left((start, wait)),
            futures::future::Either::Right(ready),
        ]);
        let mut outputs =
            Stage::completion(two())
                .with(Scheduled)
                .try_map(input, |item| async move {
                    match item {
                        futures::future::Either::Left((start, wait)) => {
                            start.send(()).expect("sibling");
                            Ok(wait.await.expect("gate"))
                        }
                        futures::future::Either::Right(ready) => {
                            ready.await.expect("admitted");
                            Err(37)
                        }
                    }
                });
        let first = info_span!("act").in_scope(|| block_on(outputs.next()));
        info_span!("assert").in_scope(|| {
            assert!(matches!(first, Some(Err(StageError::Item(37)))));
            block_on(gate.cancellation());
            assert!(block_on(outputs.next()).is_none());
            assert!(block_on(outputs.next()).is_none());
        });
    });
}

#[test]
fn close_during_a_poll_retires_the_job_without_an_external_wake() {
    traced(|| {
        let (began, entered) = mpsc::channel();
        let (resume, paused) = mpsc::channel();
        let (mut gate, wait) = info_span!("arrange").in_scope(oneshot::channel::<usize>);
        let mut outputs = Stage::ordered(NonZeroUsize::MIN).with(Scheduled).try_map(
            stream::iter([(began, paused, wait)]),
            |(signal, hold, mut wait)| {
                std::future::poll_fn(move |cx| {
                    signal.send(()).expect("observer");
                    hold.recv_timeout(WAIT).expect("release first poll");
                    std::pin::Pin::new(&mut wait).poll(cx)
                })
            },
        );
        info_span!("act").in_scope(|| {
            assert!(outputs.next().now_or_never().is_none());
            entered.recv_timeout(WAIT).expect("worker poll started");
            drop(outputs);
            resume.send(()).expect("poll still active");
        });
        info_span!("assert").in_scope(|| {
            block_on(gate.cancellation());
            assert!(entered.try_recv().is_err());
        });
    });
}

#[test]
fn suspended_work_resumes_on_workers_and_respects_credits() {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        thread,
        time::Instant,
    };
    traced(|| {
        let caller = thread::current().id();
        let width = moirai_executor::global().total_workers().min(2);
        let active = Arc::new(AtomicUsize::new(0));
        let stage = info_span!("arrange")
            .in_scope(|| Stage::ordered(NonZeroUsize::new(width).expect("workers")));
        let jobs = stage
            .with(Scheduled)
            .try_map(stream::iter(0..width), move |i| {
                let active = active.clone();
                async move {
                    let mut first = true;
                    std::future::poll_fn(|cx| {
                        if std::mem::take(&mut first) {
                            cx.waker().wake_by_ref();
                            std::task::Poll::Pending
                        } else {
                            std::task::Poll::Ready(())
                        }
                    })
                    .await;
                    // Two simultaneous poll frames require two different workers.
                    let start = Instant::now();
                    active.fetch_add(1, Ordering::SeqCst);
                    while active.load(Ordering::SeqCst) < width {
                        assert!(start.elapsed() < WAIT, "another worker did not enter");
                        thread::yield_now();
                    }
                    Ok::<_, ()>((i * (i + 3), thread::current().id()))
                }
            });
        let result = info_span!("act").in_scope(|| block_on(jobs.collect::<Vec<_>>()));
        info_span!("assert").in_scope(|| {
            assert_eq!(result.len(), width);
            let mut workers = std::collections::HashSet::new();
            for (i, value) in result.into_iter().enumerate() {
                let (v, worker) = value.expect("computed value");
                assert_eq!(v, i * i + 3 * i);
                assert_ne!(caller, worker);
                assert!(workers.insert(worker));
            }
        });
    });
}

#[test]
fn scheduled_panic_keeps_the_original_payload() {
    traced(|| {
        let values = info_span!("arrange").in_scope(|| stream::iter([-3, 7]));
        let panic = info_span!("act").in_scope(|| {
            std::panic::catch_unwind(|| {
                let stream =
                    Stage::ordered(two())
                        .with(Scheduled)
                        .try_map(values, |x| async move {
                            if x < 0 {
                                std::panic::panic_any(x);
                            }
                            Ok::<_, ()>(x * x)
                        });
                block_on(stream.collect::<Vec<_>>())
            })
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(
                panic.expect_err("item panic").downcast_ref::<i32>(),
                Some(&-3)
            )
        });
    });
}

#[test]
fn later_worker_panic_waits_for_head_and_retires_siblings_before_unwind() {
    use futures::Stream;
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        pin::Pin,
        sync::Arc,
        task::{Context, Wake, Waker},
    };
    struct Signal(mpsc::Sender<()>);
    impl Wake for Signal {
        fn wake(self: Arc<Self>) {
            let _ = self.0.send(());
        }
    }
    traced(|| {
        let (head, first) = oneshot::channel();
        let (trigger, second) = oneshot::channel();
        let (mut gate, third) = oneshot::channel();
        let (tx, rx) = mpsc::channel();
        let waker = Waker::from(Arc::new(Signal(tx)));
        let mut cx = Context::from_waker(&waker);
        let mut s = info_span!("arrange").in_scope(|| {
            Stage::ordered(two()).with(Scheduled).try_map(
                stream::iter([first, second, third]),
                |wait| async move {
                    let v: i32 = wait.await.expect("gate open");
                    if v < 0 {
                        std::panic::panic_any(v);
                    }
                    Ok::<_, ()>(v * v)
                },
            )
        });
        info_span!("act").in_scope(|| {
            assert!(Pin::new(&mut s).poll_next(&mut cx).is_pending());
            trigger.send(-41).expect("second worker");
            rx.recv_timeout(WAIT).expect("panic published");
            assert!(Pin::new(&mut s).poll_next(&mut cx).is_pending());
            head.send(13).expect("first worker");
            assert_eq!(block_on(s.next()).expect("head").expect("success"), 169);
        });
        info_span!("assert").in_scope(|| {
            let panic =
                catch_unwind(AssertUnwindSafe(|| block_on(s.next()))).expect_err("second panic");
            assert_eq!(panic.downcast_ref::<i32>(), Some(&-41));
            block_on(gate.cancellation());
            assert!(block_on(s.next()).is_none());
        });
    });
}

#[test]
fn mapper_construction_panic_retires_the_driver() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    traced(|| {
        let (mut gate, wait) = info_span!("arrange").in_scope(oneshot::channel::<usize>);
        let mut stage = Stage::ordered(two())
            .with(Scheduled)
            .try_map(stream::iter([Some(wait), None]), |item| {
                item.expect("mapper construction")
            });
        let panic = info_span!("act")
            .in_scope(|| catch_unwind(AssertUnwindSafe(|| stage.next().now_or_never())));
        info_span!("assert").in_scope(|| {
            let payload = panic.expect_err("mapper construction panic");
            let message = payload
                .downcast_ref::<String>()
                .map(String::as_str)
                .or_else(|| payload.downcast_ref::<&str>().copied());
            assert_eq!(message, Some("mapper construction"));
            assert!(matches!(stage.next().now_or_never(), Some(None)));
            block_on(gate.cancellation());
        });
    });
}
