//! Contracts through the public streaming terminal.
use moirai_iter::pipeline::{BlockingTask, CancellationToken, PipelineError, SyncTask, source};
use std::{
    cell::Cell,
    num::NonZeroUsize as Limit,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};
use tracing::info_span;

fn traced(f: impl FnOnce()) {
    let subscriber = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(subscriber, f);
}
fn pool(workers: usize) -> moirai_executor::HybridExecutor {
    moirai_executor::ExecutorBuilder::new()
        .worker_threads(workers)
        .build()
        .expect("configured pool")
}

fn n(count: usize) -> Limit {
    Limit::new(count).expect("positive bound")
}
const WAIT: Duration = Duration::from_secs(4);

#[test]
fn indexed_overlap_with_one_credit_per_stage() {
    traced(|| {
        let ((tx, rx), (reply, ack)) =
            info_span!("arrange").in_scope(|| (mpsc::channel(), mpsc::channel()));
        let caller = thread::current().id();
        let mut output = Vec::new();
        let mut sum = 0;
        let data = [7, 3, 8, 2];
        let reads = Cell::new(0);
        let plan = source(data.iter().inspect(|_| reads.set(reads.get() + 1)))
            .stage(BlockingTask, n(1), move |&x| {
                if x == 3 {
                    tx.send(thread::current().id()).expect("pipeline contract");
                    ack.recv_timeout(WAIT).expect("pipeline contract");
                }
                Ok::<_, ()>(x * 2)
            })
            .stage(SyncTask, n(1), move |x| {
                if x == 14 {
                    let producer = rx.recv_timeout(WAIT).expect("pipeline contract");
                    reply.send(()).expect("pipeline contract");
                    assert_ne!(producer, thread::current().id());
                }
                Ok(x + 1)
            })
            .stage(SyncTask, n(1), |x| {
                sum += x;
                Ok(sum)
            });
        assert_eq!(reads.get(), 0);
        info_span!("act")
            .in_scope(|| {
                plan.ordered().try_for_each(|pair| {
                    assert_eq!(caller, thread::current().id());
                    output.push(pair);
                    Ok(())
                })
            })
            .expect("pipeline contract");
        info_span!("assert").in_scope(|| {
            assert_eq!(output, [(0, 15), (1, 22), (2, 39), (3, 44)]);
            assert_eq!(sum, 44);
        });
    });
}

#[test]
fn unordered_stream_releases_a_fast_successor_before_a_stalled_head() {
    traced(|| {
        let pool = info_span!("arrange").in_scope(|| pool(2));
        let (tx, rx) = info_span!("arrange").in_scope(mpsc::channel);
        let gate = Mutex::new(rx);
        let mut values = Vec::new();
        info_span!("act")
            .in_scope(|| {
                source(0..4)
                    .on(&pool)
                    .workers(n(2))
                    .stage(BlockingTask, n(2), |i| {
                        if i == 0 {
                            gate.lock()
                                .expect("pipeline contract")
                                .recv_timeout(WAIT)
                                .expect("pipeline contract");
                        }
                        Ok::<_, ()>(10 + i)
                    })
                    .stage(SyncTask, n(1), |x| Ok(x * 2))
                    .unordered()
                    .try_for_each(|(index, x)| {
                        if values.is_empty() {
                            assert_eq!(index, 1);
                            tx.send(()).expect("pipeline contract");
                        }
                        values.push((index, x));
                        Ok(())
                    })
            })
            .expect("pipeline contract");
        info_span!("assert").in_scope(|| {
            values.sort_unstable();
            assert_eq!(values, [(0, 20), (1, 22), (2, 24), (3, 26)]);
        });
    });
}

#[test]
fn failed_successor_stops_an_infinite_source_and_joins_the_head() {
    traced(|| {
        let pool = info_span!("arrange").in_scope(|| pool(2));
        let token = info_span!("arrange").in_scope(CancellationToken::new);
        let pulls = Cell::new(0);
        let (tx, rx) = mpsc::channel();
        let gate = Mutex::new(rx);
        let active = AtomicUsize::new(0);
        let result = info_span!("act").in_scope(|| {
            source((0..).inspect(|_| pulls.set(pulls.get() + 1)))
                .on(&pool)
                .with_cancellation(&token)
                .workers(n(2))
                .stage(BlockingTask, n(2), |i| {
                    if i == 1 {
                        gate.lock()
                            .expect("pipeline contract")
                            .recv_timeout(WAIT)
                            .expect("pipeline contract");
                        return Err("decode");
                    }
                    active.fetch_add(1, Ordering::SeqCst);
                    tx.send(()).expect("pipeline contract");
                    let start = std::time::Instant::now();
                    while !token.is_cancelled() {
                        assert!(start.elapsed() < WAIT);
                        thread::yield_now();
                    }
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok(i)
                })
                .ordered()
                .try_for_each(|_| panic!("unexpected delivery"))
        });
        info_span!("assert").in_scope(|| {
            assert!(matches!(
                result,
                Err(PipelineError::Item {
                    index: 1,
                    source: "decode"
                })
            ));
            assert_eq!(active.load(Ordering::SeqCst), 0);
            assert_eq!(pulls.get(), 2);
        });
    });
}

#[test]
fn external_stop_sink_error_and_panic_are_terminal() {
    traced(|| {
        let token = info_span!("arrange").in_scope(CancellationToken::new);
        let reads = Cell::new(0);
        token.cancel();
        let result = info_span!("act").in_scope(|| {
            source((0..).inspect(|_| reads.set(reads.get() + 1)))
                .with_cancellation(&token)
                .stage(SyncTask, n(1), Ok::<_, ()>)
                .try_for_each(|_| Ok(()))
        });
        info_span!("assert").in_scope(|| {
            assert!(matches!(result, Err(PipelineError::Cancelled)));
            assert_eq!(reads.get(), 0);
        });
        let token = CancellationToken::new();
        let result = source(0..)
            .stage(SyncTask, n(1), Ok::<_, ()>)
            .with_cancellation(&token)
            .try_for_each(|(i, _)| {
                if i == 3 {
                    token.cancel();
                }
                Ok(())
            });
        assert!(matches!(result, Err(PipelineError::Cancelled)));
        let result = source(0..)
            .stage(SyncTask, n(1), Ok)
            .try_for_each(|(i, _)| if i == 7 { Err("sink") } else { Ok(()) });
        assert!(matches!(
            result,
            Err(PipelineError::Item {
                index: 7,
                source: "sink"
            })
        ));
        let panic = catch_unwind(AssertUnwindSafe(|| {
            source(0..)
                .stage(SyncTask, n(2), |i| {
                    assert_ne!(i, 1, "worker failure");
                    Ok::<_, ()>(i)
                })
                .try_for_each(|_| Ok(()))
        }))
        .expect_err("panic expected");
        assert!(
            panic
                .downcast_ref::<String>()
                .expect("pipeline contract")
                .contains("worker failure")
        );
    });
}

#[test]
fn vector_terminals_use_compute_workers_and_preserve_order() {
    traced(|| {
        use futures::executor::block_on;
        use moirai_iter::advanced_patterns::pipeline;
        let caller = info_span!("arrange").in_scope(|| thread::current().id());
        let mapped = info_span!("act").in_scope(|| {
            block_on(
                pipeline((0..37).collect())
                    .with_channel_capacity(3)
                    .map(move |i| {
                        assert_ne!(thread::current().id(), caller);
                        i * 3
                    })
                    .collect_parallel(),
            )
        });
        let filtered = info_span!("act").in_scope(|| {
            block_on(
                pipeline(mapped)
                    .with_channel_capacity(2)
                    .filter(move |i| {
                        assert_ne!(thread::current().id(), caller);
                        i % 2 == 1
                    })
                    .collect_parallel(),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(
                filtered,
                (0..37)
                    .filter(|i| i % 2 == 1)
                    .map(|i| 3 * i)
                    .collect::<Vec<_>>()
            )
        });
    });
}

#[test]
fn nested_pipeline_progresses_on_its_only_compute_worker() {
    traced(|| {
        let pool = info_span!("arrange").in_scope(|| pool(1));
        let answer = AtomicUsize::new(0);
        info_span!("act")
            .in_scope(|| {
                pool.scope::<SyncTask, _>(|parent| {
                    parent.spawn(|_| {
                        source(1..=9)
                            .on(&pool)
                            .workers(n(3))
                            .stage(SyncTask, n(3), |x| Ok::<_, ()>(x * x))
                            .stage(BlockingTask, n(1), |x| Ok(x + 1))
                            .try_for_each(|(_, x)| {
                                answer.fetch_add(x, Ordering::Relaxed);
                                Ok(())
                            })
                            .expect("nested terminal");
                    })
                })
            })
            .expect("parent");
        info_span!("assert").in_scope(|| assert_eq!(answer.load(Ordering::Relaxed), 294));
    });
}

#[test]
fn ordered_window_limits_admission_and_independent_worker_count() {
    traced(|| {
        let pool = info_span!("arrange").in_scope(|| pool(3));
        let (entered, started) = mpsc::channel();
        let started = Mutex::new(started);
        let (release, wait) = mpsc::channel();
        let wait = Mutex::new(wait);
        let active = AtomicUsize::new(0);
        let peak = AtomicUsize::new(0);
        let pulled = AtomicUsize::new(0);
        let mut output = Vec::new();
        info_span!("act")
            .in_scope(|| {
                source((0..31).inspect(|_| {
                    pulled.fetch_add(1, Ordering::SeqCst);
                }))
                .on(&pool)
                .workers(n(2))
                .stage(BlockingTask, n(3), |i| {
                    let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(count, Ordering::SeqCst);
                    if i == 0 {
                        entered.send(()).expect("head entered");
                        wait.lock()
                            .expect("wait")
                            .recv_timeout(WAIT)
                            .expect("third input admitted");
                        assert_eq!(pulled.load(Ordering::SeqCst), 3);
                    }
                    if i == 1 {
                        started
                            .lock()
                            .expect("start lock")
                            .recv_timeout(WAIT)
                            .expect("head running");
                    }
                    if i == 2 {
                        release.send(()).expect("oldest outstanding");
                    }
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok::<_, ()>(i * i)
                })
                .ordered()
                .try_for_each(|pair| {
                    output.push(pair);
                    Ok(())
                })
            })
            .expect("ordered results");
        info_span!("assert").in_scope(|| {
            assert_eq!(peak.load(Ordering::SeqCst), 2);
            assert_eq!(output, (0..31).map(|x| (x, x * x)).collect::<Vec<_>>());
        });
    });
}

#[test]
fn bounded_slice_buffers_match_closed_form_sums() {
    traced(|| {
        const WIDTH: usize = 512;
        const PIXELS: usize = WIDTH * WIDTH;
        let (pool, read, delivered) =
            info_span!("arrange").in_scope(|| (pool(4), Cell::new(0usize), Cell::new(0usize)));
        let mut peak = 0;
        let mut sums = Vec::new();
        let stream = (0..700_u16).inspect(|_| {
            read.set(read.get() + 1);
            peak = peak.max(read.get() - delivered.get());
        });
        info_span!("act")
            .in_scope(|| {
                source(stream)
                    .on(&pool)
                    .workers(n(2))
                    .stage(BlockingTask, n(3), |slice| {
                        let pixels = (0..PIXELS)
                            .map(|i| slice + u16::try_from(i % WIDTH).expect("column"))
                            .collect::<Vec<_>>();
                        Ok::<_, ()>(pixels)
                    })
                    .workers(n(3))
                    .stage(SyncTask, n(4), |pixels| {
                        Ok(pixels.iter().map(|p| usize::from(*p)).sum::<usize>())
                    })
                    .try_for_each(|(index, sum)| {
                        assert_eq!(index, delivered.get());
                        delivered.set(index + 1);
                        sums.push(sum);
                        Ok(())
                    })
            })
            .expect("all slices");
        info_span!("assert").in_scope(|| {
            assert!(peak <= 7);
            assert_eq!(sums.len(), 700);
            for (i, sum) in sums.into_iter().enumerate() {
                assert_eq!(sum, i * PIXELS + WIDTH * WIDTH * (WIDTH - 1) / 2);
            }
        });
    });
}

#[test]
fn nested_wait_services_a_late_cancellation_on_the_same_pool() {
    traced(|| {
        let pool = info_span!("arrange").in_scope(|| pool(1));
        let token = CancellationToken::new();
        info_span!("act")
            .in_scope(|| {
                pool.scope::<SyncTask, _>(|scope| {
                    scope.spawn(|_| {
                        let result = source([1])
                            .on(&pool)
                            .with_cancellation(&token)
                            .stage(BlockingTask, n(1), |i| {
                                // Model a late scheduler submission after the coordinator
                                // has exhausted its initial ready work.
                                thread::sleep(Duration::from_millis(20));
                                let signal = token.clone();
                                let (done, wait) = mpsc::channel();
                                pool.submit_task(move || {
                                    signal.cancel();
                                    done.send(()).expect("active receiver");
                                })
                                .expect("queued");
                                wait.recv_timeout(WAIT)
                                    .expect("coordinator must service the compute queue");
                                Ok::<_, ()>(i)
                            })
                            .try_for_each(|_| panic!("cancelled output"));
                        assert!(matches!(result, Err(PipelineError::Cancelled)));
                    })
                })
            })
            .expect("worker must make progress");
        info_span!("assert").in_scope(|| assert!(token.is_cancelled()));
    });
}

#[test]
fn filtered_batches_return_rejected_items_to_the_original_pool() {
    use moirai_core::memory::MemoryPool;
    use moirai_iter::advanced_patterns::pipeline;
    use std::sync::Arc;
    traced(|| {
        let pool = info_span!("arrange").in_scope(|| Arc::new(MemoryPool::new(8)));
        let kept = info_span!("act").in_scope(|| {
            futures::executor::block_on(
                pipeline(vec![1, 2, 3, 4, 5, 6])
                    .with_memory_pool(Arc::clone(&pool))
                    .filter(|i| *i > 2)
                    .filter(|i| *i < 5)
                    .collect_parallel(),
            )
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(kept, [3, 4]);
            assert_eq!(pool.size(), 4);
            let mut rejected = [(); 4].map(|()| pool.allocate());
            rejected.sort_unstable();
            assert_eq!(rejected, [1, 2, 5, 6]);
        });
    });
}

#[test]
fn closed_executor_refuses_before_first_pull() {
    traced(|| {
        let mut pool = info_span!("arrange").in_scope(|| pool(1));
        pool.shutdown().expect("close");
        let mut next = 0;
        let result = info_span!("act").in_scope(|| {
            source((1..).inspect(|_| next += 1))
                .on(&pool)
                .stage(SyncTask, n(1), Ok::<_, ()>)
                .try_for_each(|_| Ok(()))
        });
        info_span!("assert").in_scope(|| {
            assert!(matches!(
                result,
                Err(PipelineError::Executor(
                    moirai_core::ExecutorError::ShuttingDown
                ))
            ));
            assert_eq!(next, 0);
        });
    });
}
