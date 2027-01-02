use super::*;

#[test]
fn test_native_async_executor_creation() {
    let executor = AsyncExecutor::new().expect("a fresh AsyncExecutor must build");
    let stats = executor.stats();
    assert_eq!(stats.tasks_spawned, 0);
    assert_eq!(stats.tasks_completed, 0);
    assert_eq!(stats.tasks_pending, 0);
}

#[test]
fn test_task_spawning() {
    let executor = AsyncExecutor::new().unwrap();

    let _handle = executor.spawn(async { 42 });

    let stats = executor.stats();
    assert_eq!(stats.tasks_spawned, 1);
    assert_eq!(stats.tasks_pending, 1);
}

#[test]
fn test_task_ids_are_unique() {
    let executor = AsyncExecutor::new().unwrap();

    let first = executor.spawn(async { 1usize });
    let second = executor.spawn(async { 2usize });

    assert_ne!(first.id(), second.id());
}

#[test]
fn test_ready_task_completion_publishes_result() {
    use std::task::Poll;

    let executor = AsyncExecutor::new().unwrap();
    let mut handle = Box::pin(executor.spawn(async { 7usize }));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);

    assert!(matches!(handle.as_mut().poll(&mut context), Poll::Pending));

    executor.process_pending_tasks();

    assert_eq!(executor.stats().tasks_completed, 1);
    assert!(matches!(handle.as_mut().poll(&mut context), Poll::Ready(7)));
}

#[test]
fn test_ready_task_completion_wakes_registered_handle() {
    use futures::task::{ArcWake, waker_ref};
    use std::sync::atomic::AtomicUsize;
    use std::task::Poll;

    struct WakeCounter(AtomicUsize);

    impl ArcWake for WakeCounter {
        fn wake_by_ref(arc_self: &Arc<Self>) {
            arc_self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let executor = AsyncExecutor::new().unwrap();
    let mut handle = Box::pin(executor.spawn(async { 11usize }));
    let wake_counter = Arc::new(WakeCounter(AtomicUsize::new(0)));
    let waker = waker_ref(&wake_counter);
    let mut context = Context::from_waker(&waker);

    assert!(matches!(handle.as_mut().poll(&mut context), Poll::Pending));

    executor.process_pending_tasks();

    assert_eq!(wake_counter.0.load(Ordering::SeqCst), 1);
    assert!(matches!(
        handle.as_mut().poll(&mut context),
        Poll::Ready(11)
    ));
}

#[test]
fn stale_waker_after_completion_does_not_repoll() {
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    // Regression: a completed task whose real executor waker is fired
    // again must not be re-enqueued or re-polled — re-polling a finished
    // future violates the Future contract.
    let executor = AsyncExecutor::new().unwrap();
    let polls = Arc::new(AtomicUsize::new(0));
    let captured_waker = Arc::new(Mutex::new(None::<Waker>));
    let future_polls = Arc::clone(&polls);
    let future_waker = Arc::clone(&captured_waker);
    let mut handle = Box::pin(executor.spawn(futures::future::poll_fn(move |context| {
        future_polls.fetch_add(1, Ordering::SeqCst);
        *future_waker
            .lock()
            .expect("captured-waker mutex must remain available") = Some(context.waker().clone());
        Poll::Ready(5usize)
    })));

    executor.process_pending_tasks();
    assert_eq!(executor.stats().tasks_completed, 1);
    assert_eq!(polls.load(Ordering::SeqCst), 1);
    assert!(executor.shared.run_queue.is_empty());

    captured_waker
        .lock()
        .expect("captured-waker mutex must remain available")
        .take()
        .expect("the completed future must capture its executor waker")
        .wake();
    assert!(
        executor.shared.run_queue.is_empty(),
        "a stale wake must not requeue a completed task"
    );

    executor.process_pending_tasks();
    assert_eq!(polls.load(Ordering::SeqCst), 1);
    assert_eq!(executor.stats().tasks_completed, 1);

    let handle_waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&handle_waker);
    assert!(matches!(handle.as_mut().poll(&mut context), Poll::Ready(5)));
}

#[test]
fn running_claim_blocks_a_concurrent_polling_thread() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};

    // Regression for a re-poll-after-completion race between two threads
    // running `process_pending_tasks` on one executor (`run` takes `&self`,
    // and the executor is shared as an `Arc` in-tree).
    //
    // A duplicate queue entry must not confer poll ownership while another
    // thread holds the running claim. Completion remains terminal after that
    // claim is released.
    let executor = Arc::new(AsyncExecutor::new().unwrap());
    let polls = Arc::new(AtomicUsize::new(0));

    // A future that would panic if polled a second time, standing in for the
    // "resumed after completion" panic of a finished `async` block.
    let poll_counter = Arc::clone(&polls);
    let _handle = executor.spawn(async move {
        assert_eq!(
            poll_counter.fetch_add(1, Ordering::SeqCst),
            0,
            "future must never be polled after completion"
        );
    });

    // Take the queued task, mark it RUNNING (as an active poller does), and
    // re-enqueue a clone so a second polling thread observes the in-flight
    // task while this thread completes it.
    let task = executor
        .shared
        .run_queue
        .try_dequeue()
        .expect("spawned task must be queued");
    task.header().state.store(STATE_RUNNING, Ordering::Release);
    executor.shared.run_queue.enqueue(task.clone());

    let barrier = Arc::new(Barrier::new(2));
    let poller = {
        let executor = Arc::clone(&executor);
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            barrier.wait();
            // Dequeues the task, sees STATE_RUNNING or STATE_COMPLETED, and
            // must not poll the future.
            executor.process_pending_tasks();
        })
    };

    barrier.wait();

    // Completing the task transitions RUNNING -> COMPLETED; the concurrent
    // poller either saw RUNNING and skipped it or sees COMPLETED and skips it.
    task.header()
        .state
        .store(STATE_COMPLETED, Ordering::Release);

    poller.join().expect("polling thread must not panic");

    assert_eq!(
        polls.load(Ordering::SeqCst),
        0,
        "a task running or completed on another thread must not be polled"
    );
}

#[test]
fn test_priority_scheduling() {
    let executor = AsyncExecutor::new().unwrap();

    let _high_priority = executor.spawn_with_priority(async { "high" }, Priority::High);
    let _normal_priority = executor.spawn_with_priority(async { "normal" }, Priority::Normal);
    let _low_priority = executor.spawn_with_priority(async { "low" }, Priority::Low);

    let stats = executor.stats();
    assert_eq!(stats.tasks_spawned, 3);
    assert_eq!(stats.tasks_pending, 3);
}

#[test]
fn panicking_future_is_not_repolled_after_abort() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    let executor = AsyncExecutor::new().unwrap();
    let polls = Arc::new(AtomicUsize::new(0));
    let captured_waker = Arc::new(Mutex::new(None::<Waker>));
    let future_polls = Arc::clone(&polls);
    let future_waker = Arc::clone(&captured_waker);

    let _handle: AsyncHandle<()> = executor.spawn(futures::future::poll_fn(move |context| {
        let n = future_polls.fetch_add(1, Ordering::SeqCst);
        *future_waker
            .lock()
            .expect("captured-waker mutex must remain available") = Some(context.waker().clone());
        assert_eq!(n, 0, "panicked future must never be polled again");
        panic!("boom during poll");
    }));

    let first = catch_unwind(AssertUnwindSafe(|| executor.process_pending_tasks()));
    assert!(first.is_err());
    assert_eq!(polls.load(Ordering::SeqCst), 1);
    assert_eq!(executor.stats().tasks_pending, 0);

    captured_waker
        .lock()
        .expect("captured-waker mutex must remain available")
        .take()
        .expect("future captured its waker before panicking")
        .wake();
    executor.process_pending_tasks();

    assert_eq!(polls.load(Ordering::SeqCst), 1);
    assert_eq!(executor.stats().tasks_pending, 0);
}

#[test]
fn dropping_an_awaiting_handle_releases_its_waker() {
    use std::sync::atomic::AtomicUsize;
    use std::task::{Poll, Wake, Waker};

    struct WakeCounter(AtomicUsize);

    impl Wake for WakeCounter {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let executor = AsyncExecutor::new().unwrap();
    let mut handle = Box::pin(executor.spawn(async { 11usize }));
    let counter = Arc::new(WakeCounter(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&counter));
    let mut context = Context::from_waker(&waker);

    assert!(matches!(handle.as_mut().poll(&mut context), Poll::Pending));
    drop(waker);
    assert_eq!(Arc::strong_count(&counter), 2, "the slot retains the waker");
    drop(handle);
    assert_eq!(Arc::strong_count(&counter), 1, "drop released the waker");

    executor.process_pending_tasks();
    assert_eq!(executor.stats().tasks_completed, 1);
    assert_eq!(counter.0.load(Ordering::SeqCst), 0, "no wake after drop");
}

#[test]
fn awaiting_handle_of_panicking_future_wakes_and_panics_instead_of_hanging() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::AtomicUsize;
    use std::task::{Poll, Wake, Waker};

    struct WakeCounter(AtomicUsize);
    impl Wake for WakeCounter {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let executor = AsyncExecutor::new().unwrap();
    let mut handle = Box::pin(executor.spawn(async move {
        panic!("task failed before producing output");
    }));
    let counter = Arc::new(WakeCounter(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&counter));
    let mut context = Context::from_waker(&waker);

    assert!(matches!(handle.as_mut().poll(&mut context), Poll::Pending));

    let exec_panic = catch_unwind(AssertUnwindSafe(|| executor.process_pending_tasks()));
    assert!(exec_panic.is_err());
    assert_eq!(
        counter.0.load(Ordering::SeqCst),
        1,
        "awaiting handle must be woken immediately when its spawned task panics"
    );

    let poll_panic = catch_unwind(AssertUnwindSafe(|| handle.as_mut().poll(&mut context)));
    assert!(
        poll_panic.is_err(),
        "polling an aborted task handle must panic rather than hang forever"
    );
}

#[test]
fn awaiting_handle_after_executor_drop_wakes_and_panics_instead_of_hanging() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::AtomicUsize;
    use std::task::{Poll, Wake, Waker};

    struct WakeCounter(AtomicUsize);
    impl Wake for WakeCounter {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    let executor = AsyncExecutor::new().unwrap();
    let mut handle = Box::pin(executor.spawn(async { 42usize }));
    let counter = Arc::new(WakeCounter(AtomicUsize::new(0)));
    let waker = Waker::from(Arc::clone(&counter));
    let mut context = Context::from_waker(&waker);

    assert!(matches!(handle.as_mut().poll(&mut context), Poll::Pending));

    drop(executor);
    assert_eq!(
        counter.0.load(Ordering::SeqCst),
        1,
        "dropping the executor must wake any handle awaiting an unpolled task"
    );

    let poll_panic = catch_unwind(AssertUnwindSafe(|| handle.as_mut().poll(&mut context)));
    assert!(
        poll_panic.is_err(),
        "polling a handle whose executor dropped must panic rather than hang forever"
    );
}

#[test]
fn block_on_restores_running_flag_on_panic_and_activates_own_reactor() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let executor = AsyncExecutor::new().unwrap();
    let expected_ptr = executor.reactor() as *const IoReactor as usize;
    let observed_ptr = executor.block_on(async move {
        IoReactor::with_current(|active| {
            active.map_or(0usize, |reactor| reactor as *const IoReactor as usize)
        })
    });
    assert_eq!(
        observed_ptr, expected_ptr,
        "block_on must install the executor's own reactor as the active thread-local reactor"
    );
    assert_eq!(executor.active_drivers.load(Ordering::Acquire), 0);

    let panicked = catch_unwind(AssertUnwindSafe(|| {
        executor.block_on(async {
            panic!("block_on panic");
        });
    }));
    assert!(panicked.is_err());
    assert!(
        executor.active_drivers.load(Ordering::Acquire) == 0,
        "block_on must restore running = false even when the future panics"
    );
}

#[test]
fn dropping_last_external_waker_unblocks_parked_block_on() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::mpsc::sync_channel;
    use std::time::Duration;

    let executor = Arc::new(AsyncExecutor::new().unwrap());
    let driver = Arc::clone(&executor);
    let (tx, rx) = sync_channel(1);
    let (done, observed) = sync_channel(1);
    let worker = std::thread::spawn(move || {
        let err = catch_unwind(AssertUnwindSafe(|| {
            driver.block_on(std::future::poll_fn(move |cx| {
                tx.send(cx.waker().clone()).unwrap();
                Poll::<()>::Pending
            }));
        }))
        .expect_err("a task with no remaining poller must abort");
        assert_eq!(
            err.downcast_ref::<&str>(),
            Some(&"spawned async task terminated before producing a result")
        );
        done.send(()).unwrap();
    });

    let budget = Duration::from_secs(5);
    let last = rx.recv_timeout(budget).unwrap();
    let start = Instant::now();
    while executor.shared.park.parked_waiters.load(Ordering::Acquire) == 0 {
        assert!(start.elapsed() < budget, "executor never parked");
        std::thread::yield_now();
    }
    // No enqueue follows this close. The result waiter alone must wake the driver.
    drop(last);
    let woke = observed.recv_timeout(budget);
    if woke.is_err() {
        executor.reactor().wake().unwrap();
    }
    worker.join().unwrap();
    woke.expect("a terminal result must interrupt the reactor wait without a queued task");
    assert_eq!(executor.stats().tasks_pending, 0);
    assert_eq!(executor.stats().tasks_completed, 0);
}
