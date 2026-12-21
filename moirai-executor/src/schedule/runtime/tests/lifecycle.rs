//! Scheduler lifecycle: routing every work class through one facade.

use super::*;

#[test]
fn scheduler_runs_all_work_classes_through_one_facade() {
    let scheduler = ThreadScheduler::new(2, "test-scheduler").unwrap();
    let completed = Arc::new(AtomicUsize::new(0));
    let (sender, receiver) = mpsc::channel();

    {
        let completed = Arc::clone(&completed);
        let sender = sender.clone();
        scheduler
            .schedule::<SyncTask, _>(Priority::Normal, None, move |_| {
                completed.fetch_add(1, Ordering::AcqRel);
                sender.send(()).unwrap();
            })
            .unwrap();
    }

    {
        let completed = Arc::clone(&completed);
        let sender = sender.clone();
        scheduler
            .schedule::<AsyncTask, _>(Priority::Normal, None, move |_| {
                completed.fetch_add(1, Ordering::AcqRel);
                sender.send(()).unwrap();
            })
            .unwrap();
    }

    {
        let completed = Arc::clone(&completed);
        scheduler
            .schedule::<BlockingTask, _>(Priority::Normal, None, move |_| {
                completed.fetch_add(1, Ordering::AcqRel);
                sender.send(()).unwrap();
            })
            .unwrap();
    }

    for _ in 0..3 {
        receiver.recv().unwrap();
    }

    scheduler.shutdown();
    let metrics = scheduler.metrics();

    assert_eq!(completed.load(Ordering::Acquire), 3);
    assert_eq!(metrics.worker_count, 2);
    assert_eq!(metrics.pending_tasks, 0);
    assert_eq!(metrics.completed_tasks, 3);
    assert_eq!(metrics.failed_tasks, 0);
}

/// An admission rolled back to `pending == 0` must wake a joiner that parked on
/// the transient 1; otherwise an idle scheduler leaves `join()` waiting forever.
#[test]
fn join_wakes_when_a_rolled_back_admission_returns_pending_to_zero() {
    let scheduler = Arc::new(ThreadScheduler::new(1, "rollback-join").unwrap());
    // An admission in flight: published, not yet queued.
    scheduler.inner.pending_tasks.fetch_add(1, Ordering::SeqCst);

    let (joined_tx, joined_rx) = mpsc::channel();
    let joiner = {
        let scheduler = Arc::clone(&scheduler);
        std::thread::spawn(move || {
            scheduler.join().unwrap();
            joined_tx.send(()).unwrap();
        })
    };
    // Wait until the joiner has registered and is past its fast spin.
    while scheduler.inner.join_waiters.load(Ordering::SeqCst) == 0 {
        std::thread::yield_now();
    }
    assert!(
        joined_rx.try_recv().is_err(),
        "join returned with pending work"
    );

    scheduler.rollback_pending();
    joined_rx
        .recv_timeout(TEST_EVENT_DEADLINE)
        .expect("join() never woke after the admission rolled back");
    joiner.join().unwrap();
    scheduler.shutdown();
}
