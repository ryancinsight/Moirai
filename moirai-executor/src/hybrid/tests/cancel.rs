use moirai_core::executor::{
    ExecutorConfig, ExecutorControl, TaskManager, TaskSpawner, TaskStatus,
};

use super::{super::HybridExecutor, fixtures::gate_single_worker};
use crate::{AsyncTask, BlockingTask};

#[test]
fn cancel_queued_task_skips_body_and_completes_cancelled() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let executor = HybridExecutor::new(ExecutorConfig {
        worker_threads: 1,
        ..ExecutorConfig::default()
    })
    .unwrap();

    let (release, gate_handle) = gate_single_worker::<BlockingTask>(&executor);

    let counter = Arc::new(AtomicUsize::new(0));
    let counter_in_task = Arc::clone(&counter);
    let handle = executor
        .spawn_blocking(move || {
            counter_in_task.fetch_add(1, Ordering::Relaxed);
            7usize
        })
        .unwrap();
    let id = handle.id();

    assert_eq!(executor.task_status(id), Some(TaskStatus::Queued));
    executor.cancel_task(id).unwrap();
    release.send(()).unwrap();

    // The handle resolves to the cancelled outcome and the body never ran.
    assert_eq!(handle.join(), Some(Err(moirai_core::TaskError::Cancelled)));
    assert_eq!(counter.load(Ordering::Relaxed), 0);
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));
    assert_eq!(
        executor
            .metrics()
            .tasks_cancelled
            .load(std::sync::atomic::Ordering::Relaxed),
        1
    );

    gate_handle.join().unwrap().unwrap();
    executor.shutdown();
}

#[test]
fn cancel_queued_async_task_skips_future_and_completes_cancelled() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let executor = HybridExecutor::new(ExecutorConfig {
        worker_threads: 1,
        ..ExecutorConfig::default()
    })
    .unwrap();

    let (release, gate_handle) = gate_single_worker::<AsyncTask>(&executor);

    let polls = Arc::new(AtomicUsize::new(0));
    let polls_in_future = Arc::clone(&polls);
    let handle = executor
        .spawn_async(async move {
            polls_in_future.fetch_add(1, Ordering::Relaxed);
            3usize
        })
        .unwrap();
    let id = handle.id();

    assert_eq!(executor.task_status(id), Some(TaskStatus::Queued));
    executor.cancel_task(id).unwrap();
    release.send(()).unwrap();

    assert_eq!(handle.join(), Some(Err(moirai_core::TaskError::Cancelled)));
    assert_eq!(polls.load(Ordering::Relaxed), 0);
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));

    gate_handle.join().unwrap().unwrap();
    executor.shutdown();
}

#[test]
fn cancel_completed_task_is_noop_ok_and_unknown_id_errors() {
    let executor = HybridExecutor::new(ExecutorConfig {
        worker_threads: 1,
        ..ExecutorConfig::default()
    })
    .unwrap();

    let handle = executor.spawn_blocking(|| 5usize).unwrap();
    let id = handle.id();
    assert_eq!(handle.join().unwrap().unwrap(), 5);

    // Already completed: no-op Ok, status remains Completed.
    executor.cancel_task(id).unwrap();
    assert_eq!(executor.task_status(id), Some(TaskStatus::Completed));

    assert_eq!(
        executor.cancel_task(moirai_core::TaskId::new(u64::MAX / 2)),
        Err(moirai_core::error::ExecutorError::SpawnFailed(
            moirai_core::TaskError::InvalidOperation
        ))
    );
    executor.shutdown();
}

#[test]
fn cancel_running_task_is_not_preempted() {
    // Contract: cancelling a task that already started has no effect — the
    // body runs to completion and the result is the real value.
    let executor = HybridExecutor::new(ExecutorConfig {
        worker_threads: 1,
        ..ExecutorConfig::default()
    })
    .unwrap();

    let (release_sender, release_receiver) = std::sync::mpsc::channel::<()>();
    let (started_sender, started_receiver) = std::sync::mpsc::channel::<()>();
    let handle = executor
        .spawn_blocking(move || {
            started_sender.send(()).unwrap();
            release_receiver
                .recv_timeout(std::time::Duration::from_secs(10))
                .unwrap();
            11usize
        })
        .unwrap();
    started_receiver
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();

    let id = handle.id();
    executor.cancel_task(id).unwrap();
    release_sender.send(()).unwrap();

    assert_eq!(handle.join(), Some(Ok(11)));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Completed));
    executor.shutdown();
}

#[test]
fn cancel_started_pending_async_task_wakes_drops_future_and_resolves_cancelled() {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll, Waker};

    struct ParkedFuture {
        entered: Option<std::sync::mpsc::SyncSender<()>>,
        polls: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
        parked_waker: Arc<std::sync::Mutex<Option<Waker>>>,
    }

    impl Future for ParkedFuture {
        type Output = ();
        fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
            self.polls.fetch_add(1, Ordering::Relaxed);
            *self.parked_waker.lock().unwrap() = Some(cx.waker().clone());
            if let Some(tx) = self.entered.take() {
                tx.send(()).unwrap();
            }
            Poll::Pending
        }
    }

    impl Drop for ParkedFuture {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    let executor = HybridExecutor::new(ExecutorConfig {
        worker_threads: 2,
        ..ExecutorConfig::default()
    })
    .unwrap();
    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(0);
    let polls = Arc::new(AtomicUsize::new(0));
    let drops = Arc::new(AtomicUsize::new(0));
    let parked_waker = Arc::new(std::sync::Mutex::new(None));

    let handle = executor
        .spawn_async(ParkedFuture {
            entered: Some(entered_tx),
            polls: Arc::clone(&polls),
            drops: Arc::clone(&drops),
            parked_waker: Arc::clone(&parked_waker),
        })
        .unwrap();
    let id = handle.id();
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();

    executor.cancel_task(id).unwrap();
    assert_eq!(handle.join(), Some(Err(moirai_core::TaskError::Cancelled)));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));
    assert_eq!(polls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    drop(parked_waker);
    executor.shutdown();
}

#[test]
fn cancel_running_async_task_during_poll_cancels_on_pending_without_repoll() {
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Poll};

    struct CancelMidPoll {
        entered: Option<std::sync::mpsc::SyncSender<()>>,
        proceed: Option<std::sync::mpsc::Receiver<()>>,
        polls: Arc<AtomicUsize>,
        drops: Arc<AtomicUsize>,
    }

    impl Future for CancelMidPoll {
        type Output = ();
        fn poll(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<()> {
            self.polls.fetch_add(1, Ordering::Relaxed);
            if let Some(tx) = self.entered.take() {
                tx.send(()).unwrap();
            }
            if let Some(rx) = self.proceed.take() {
                rx.recv_timeout(std::time::Duration::from_secs(5)).unwrap();
            }
            Poll::Pending
        }
    }

    impl Drop for CancelMidPoll {
        fn drop(&mut self) {
            self.drops.fetch_add(1, Ordering::Relaxed);
        }
    }

    let executor = HybridExecutor::new(ExecutorConfig {
        worker_threads: 2,
        ..ExecutorConfig::default()
    })
    .unwrap();
    let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(0);
    let (proceed_tx, proceed_rx) = std::sync::mpsc::channel();
    let polls = Arc::new(AtomicUsize::new(0));
    let drops = Arc::new(AtomicUsize::new(0));

    let handle = executor
        .spawn_async(CancelMidPoll {
            entered: Some(entered_tx),
            proceed: Some(proceed_rx),
            polls: Arc::clone(&polls),
            drops: Arc::clone(&drops),
        })
        .unwrap();
    let id = handle.id();
    entered_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    executor.cancel_task(id).unwrap();
    proceed_tx.send(()).unwrap();

    assert_eq!(handle.join(), Some(Err(moirai_core::TaskError::Cancelled)));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));
    assert_eq!(polls.load(Ordering::Relaxed), 1);
    assert_eq!(drops.load(Ordering::Relaxed), 1);
    executor.shutdown();
}
