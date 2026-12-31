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
fn completion_under_lock_blocks_a_concurrent_polling_thread() {
    use std::sync::atomic::AtomicUsize;
    use std::sync::{Arc, Barrier};

    // Regression for a re-poll-after-completion race between two threads
    // running `process_pending_tasks` on one executor (`run` takes `&self`,
    // and the executor is shared as an `Arc` in-tree).
    //
    // `process_pending_tasks` clears `is_queued` before polling, so a wake
    // during a poll re-enqueues the task and a second thread can dequeue it
    // while the first still holds `future_lock`. If that thread tested
    // `completed` *before* taking the lock, it would pass the test, block on
    // the lock, and then poll a future the first thread had completed
    // meanwhile — which panics with "resumed after completion".
    //
    // The interleaving is forced deterministically (no timing): this thread
    // holds `future_lock` and marks the task completed while a second thread
    // is provably parked inside `process_pending_tasks` on that same lock.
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

    // Take the queued task, hold its future lock, and put it back so the
    // other thread dequeues the same task while the lock is held.
    let task = executor
        .shared
        .run_queue
        .try_dequeue()
        .expect("spawned task must be queued");
    let guard = task.future_lock.lock().unwrap();
    executor.shared.run_queue.enqueue(Arc::clone(&task));

    let barrier = Arc::new(Barrier::new(2));
    let poller = {
        let executor = Arc::clone(&executor);
        let barrier = Arc::clone(&barrier);
        std::thread::spawn(move || {
            barrier.wait();
            // Dequeues the task, then parks on `future_lock`.
            executor.process_pending_tasks();
        })
    };

    barrier.wait();

    // The poller is either about to block or already blocked on the lock we
    // hold; completing the task now is exactly the race being guarded. The
    // lock is released after the flag is set, so the poller observes a
    // completed task the instant it acquires the lock.
    task.completed.store(true, Ordering::Release);
    drop(guard);

    poller.join().expect("polling thread must not panic");

    assert_eq!(
        polls.load(Ordering::SeqCst),
        0,
        "a task completed while another thread waited on its lock must not be polled"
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
fn panicking_future_is_not_repolled_after_lock_poison() {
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
    assert_eq!(executor.stats().tasks_pending, 1);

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
fn block_on_activates_executor_reactor_and_resets_running_on_panic() {
    let executor = AsyncExecutor::new().expect("executor must build");
    let expected = std::ptr::from_ref(executor.reactor()).addr();
    let observed = executor.block_on(async move {
        IoReactor::with_current(|reactor| {
            reactor.is_some_and(|r| std::ptr::from_ref(r).addr() == expected)
        })
    });
    assert!(observed, "block_on must activate its own reactor");
    assert!(!executor.running.load(Ordering::Relaxed));

    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        executor.block_on(async {
            panic!("block_on panic check");
        });
    }));
    // `spawn` contains task panics inside the task future, or unwinds; either
    // way `running` must be cleared once `block_on` exits.
    let _ = panicked;
    assert!(!executor.running.load(Ordering::Relaxed));
}
