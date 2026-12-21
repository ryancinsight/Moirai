//! `TaskManager::task_status` terminal states.
//!
//! A task is `Failed` exactly when its handle resolves to an error other than
//! `TaskError::Cancelled`, `Cancelled` when it resolves to cancellation, and
//! `Completed` when it resolves to the task's own output. The handle is
//! published after the lifecycle settles, so a joined task already reports
//! its terminal status.

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use moirai_core::{
    Priority,
    error::TaskError,
    executor::{ExecutorControl, TaskManager, TaskSpawner, TaskStatus},
};

use super::{
    async_ownership::{Parked, executor, join_within},
    fixtures::gate_single_worker,
    settlement::ReadyThenPanicOnDrop,
};
use crate::{BlockingTask, SyncTask};

#[test]
fn sync_task_panic_reports_failed() {
    let executor = executor(1);
    let handle = executor
        .spawn_result::<SyncTask, _>(Priority::Normal, None, || -> usize {
            panic!("sync task panic")
        })
        .unwrap();
    let id = handle.id();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Panicked))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Failed));
    let stats = executor.task_stats(id).unwrap();
    assert_eq!(stats.status(), TaskStatus::Failed);
    assert!(stats.start_time().is_some());
    assert!(stats.completion_time().is_some());
    ExecutorControl::shutdown(&executor);
}

#[test]
fn blocking_task_panic_reports_failed() {
    let executor = executor(1);
    let handle = executor
        .spawn_blocking(|| -> usize { panic!("blocking task panic") })
        .unwrap();
    let id = handle.id();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Panicked))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Failed));
    assert_eq!(
        executor.task_stats(id).map(|stats| stats.status()),
        Some(TaskStatus::Failed)
    );
    ExecutorControl::shutdown(&executor);
}

#[test]
fn async_poll_panic_reports_failed() {
    let executor = executor(1);
    let handle = executor
        .spawn_async(async {
            if std::hint::black_box(true) {
                panic!("async poll panic");
            }
            0usize
        })
        .unwrap();
    let id = handle.id();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Panicked))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Failed));
    assert_eq!(
        executor.task_stats(id).map(|stats| stats.status()),
        Some(TaskStatus::Failed)
    );
    ExecutorControl::shutdown(&executor);
}

#[test]
fn async_future_destructor_panic_reports_failed() {
    let executor = executor(1);
    let drops = Arc::new(AtomicUsize::new(0));
    let handle = executor
        .spawn_async(ReadyThenPanicOnDrop(Arc::clone(&drops)))
        .unwrap();
    let id = handle.id();

    // The future returned its value, but its destructor panicked: the handle
    // resolves to `Panicked`, so the task failed.
    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Panicked))));
    assert_eq!(drops.load(Ordering::Acquire), 1);
    assert_eq!(executor.task_status(id), Some(TaskStatus::Failed));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn cancelled_queued_task_stays_cancelled() {
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<BlockingTask>(&executor);
    let handle = executor.spawn_blocking(|| 7usize).unwrap();
    let id = handle.id();

    executor.cancel_task(id).unwrap();
    release.send(()).unwrap();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));
    assert_eq!(
        executor.task_stats(id).map(|stats| stats.status()),
        Some(TaskStatus::Cancelled)
    );
    assert_eq!(gate.join(), Some(Ok(())));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn cancelled_async_task_stays_cancelled() {
    let executor = executor(1);
    let (future, probe) = Parked::new(true);
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();
    probe.wait_parked();

    executor.cancel_task(id).unwrap();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn normal_tasks_report_completed() {
    let executor = executor(1);
    let sync = executor
        .spawn_result::<SyncTask, _>(Priority::Normal, None, || 1usize)
        .unwrap();
    let blocking = executor.spawn_blocking(|| 2usize).unwrap();
    let ready = executor.spawn_async(async { 3usize }).unwrap();
    let ids = [sync.id(), blocking.id(), ready.id()];

    assert_eq!(join_within(sync), Some(Some(Ok(1))));
    assert_eq!(join_within(blocking), Some(Some(Ok(2))));
    assert_eq!(join_within(ready), Some(Some(Ok(3))));
    for id in ids {
        assert_eq!(executor.task_status(id), Some(TaskStatus::Completed));
        assert_eq!(
            executor.task_stats(id).map(|stats| stats.status()),
            Some(TaskStatus::Completed)
        );
    }
    ExecutorControl::shutdown(&executor);
}

#[test]
fn closure_returning_err_reports_completed() {
    // An `Err` the closure returns is its output: the handle resolves to
    // `Ok(Err(_))`, the executor counts the task completed, and its status is
    // `Completed` rather than `Failed`.
    let executor = executor(1);
    let handle = executor
        .spawn_blocking(|| -> Result<usize, &'static str> { Err("user error") })
        .unwrap();
    let id = handle.id();

    assert_eq!(join_within(handle), Some(Some(Ok(Err("user error")))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Completed));
    assert_eq!(executor.metrics().tasks_failed.load(Ordering::Acquire), 0);
    ExecutorControl::shutdown(&executor);
}
