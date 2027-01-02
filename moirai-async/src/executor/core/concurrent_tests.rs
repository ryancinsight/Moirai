use super::*;
use std::sync::mpsc::sync_channel;
use std::time::Duration;

#[test]
fn concurrent_block_on_exit_does_not_drop_sibling_wakeup() {
    let executor = Arc::new(AsyncExecutor::new().unwrap());
    let budget = Duration::from_secs(5);
    let (tx_ready, rx_ready) = sync_channel(1);
    let (tx_a_done, rx_a_done) = sync_channel(1);
    let (tx_b_done, rx_b_done) = sync_channel(1);

    let exec_a = Arc::clone(&executor);
    let thread_a = std::thread::spawn(move || {
        let mut sent_waker = false;
        let value = exec_a.block_on(futures::future::poll_fn(move |cx| {
            if sent_waker {
                Poll::Ready(77usize)
            } else {
                sent_waker = true;
                tx_ready.send(cx.waker().clone()).unwrap();
                Poll::Pending
            }
        }));
        assert_eq!(value, 77);
        tx_a_done.send(()).unwrap();
    });

    let waker_a = rx_ready.recv_timeout(budget).unwrap();
    let start = Instant::now();
    while executor.shared.park.parked_waiters.load(Ordering::Acquire) == 0 {
        assert!(start.elapsed() < budget, "thread A never parked");
        std::thread::yield_now();
    }

    // Sibling block_on enters and exits while thread A remains parked.
    let exec_b = Arc::clone(&executor);
    let thread_b = std::thread::spawn(move || {
        let value = exec_b.block_on(async { 9usize });
        assert_eq!(value, 9);
        tx_b_done.send(()).unwrap();
    });
    rx_b_done.recv_timeout(budget).unwrap();
    thread_b.join().unwrap();
    assert_eq!(executor.active_drivers.load(Ordering::Acquire), 1);

    waker_a.wake();
    rx_a_done
        .recv_timeout(budget)
        .expect("thread A must wake even after sibling block_on exited");
    thread_a.join().unwrap();
    assert_eq!(executor.active_drivers.load(Ordering::Acquire), 0);
}

#[test]
fn concurrent_block_on_exit_does_not_stop_run() {
    let executor = Arc::new(AsyncExecutor::new().unwrap());
    let budget = Duration::from_secs(5);
    let (tx_run_done, rx_run_done) = sync_channel(1);

    let exec_run = Arc::clone(&executor);
    let runner = std::thread::spawn(move || {
        let result = exec_run.run();
        tx_run_done.send(result).unwrap();
    });

    let start = Instant::now();
    while executor.shared.park.parked_waiters.load(Ordering::Acquire) == 0 {
        assert!(start.elapsed() < budget, "run() never parked");
        std::thread::yield_now();
    }

    assert_eq!(executor.block_on(async { 123usize }), 123);
    assert!(
        rx_run_done.recv_timeout(Duration::from_millis(50)).is_err(),
        "run() must not exit when a concurrent block_on() returns"
    );

    let (tx_task, rx_task) = sync_channel(1);
    let _handle = executor.spawn(async move {
        tx_task.send(456usize).unwrap();
    });
    assert_eq!(rx_task.recv_timeout(budget).unwrap(), 456);

    executor.stop().unwrap();
    rx_run_done
        .recv_timeout(budget)
        .expect("run() must exit once stop() is called")
        .unwrap();
    runner.join().unwrap();
    assert_eq!(executor.active_drivers.load(Ordering::Acquire), 0);
}

#[test]
fn follower_block_on_wakes_when_last_external_waker_drops() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let executor = Arc::new(AsyncExecutor::new().unwrap());
    let budget = Duration::from_secs(5);
    let (tx_a_waker, rx_a_waker) = sync_channel(1);
    let (tx_b_waker, rx_b_waker) = sync_channel(1);
    let (tx_a_done, rx_a_done) = sync_channel(1);
    let (tx_b_done, rx_b_done) = sync_channel(1);

    // Thread A parks first and becomes the reactor leader.
    let exec_a = Arc::clone(&executor);
    let thread_a = std::thread::spawn(move || {
        let mut parked = false;
        exec_a.block_on(futures::future::poll_fn(move |cx| {
            if parked {
                Poll::Ready(())
            } else {
                parked = true;
                tx_a_waker.send(cx.waker().clone()).unwrap();
                Poll::Pending
            }
        }));
        tx_a_done.send(()).unwrap();
    });
    let waker_a = rx_a_waker.recv_timeout(budget).unwrap();
    let start = Instant::now();
    while executor.shared.park.parked_waiters.load(Ordering::Acquire) < 1 {
        assert!(start.elapsed() < budget, "leader never parked");
        std::thread::yield_now();
    }

    // Thread B parks second as a follower waiting on a terminal result slot.
    let exec_b = Arc::clone(&executor);
    let thread_b = std::thread::spawn(move || {
        let err = catch_unwind(AssertUnwindSafe(|| {
            exec_b.block_on(futures::future::poll_fn(move |cx| {
                tx_b_waker.send(cx.waker().clone()).unwrap();
                Poll::<()>::Pending
            }));
        }))
        .expect_err("dropped external waker must abort follower block_on");
        assert_eq!(
            err.downcast_ref::<&str>(),
            Some(&"spawned async task terminated before producing a result")
        );
        tx_b_done.send(()).unwrap();
    });
    let last_waker_b = rx_b_waker.recv_timeout(budget).unwrap();
    let start = Instant::now();
    while executor.shared.park.parked_waiters.load(Ordering::Acquire) < 2 {
        assert!(start.elapsed() < budget, "follower never parked");
        std::thread::yield_now();
    }

    // Drop follower's last external waker while leader remains blocked.
    drop(last_waker_b);
    rx_b_done
        .recv_timeout(budget)
        .expect("follower must wake without waiting for leader exit");
    thread_b.join().unwrap();

    // Leader must also remain wakeable and finish cleanly.
    waker_a.wake();
    rx_a_done.recv_timeout(budget).unwrap();
    thread_a.join().unwrap();
    assert_eq!(executor.active_drivers.load(Ordering::Acquire), 0);
}

#[test]
fn stop_before_run_prevents_run_from_entering_loop() {
    let executor = AsyncExecutor::new().unwrap();
    executor.stop().unwrap();
    executor.run().unwrap();
    assert_eq!(executor.active_drivers.load(Ordering::Acquire), 0);
}
