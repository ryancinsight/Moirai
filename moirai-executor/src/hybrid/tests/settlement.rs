//! Task settlement order and containment (ADR 0084).
//!
//! The result handle is published before lifecycle waiters run, a waiter or
//! destructor panic cannot displace the published outcome, and unrun closure
//! captures are destroyed before cancellation is observable.

use std::{
    future::Future,
    sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    task::{Context, Poll, Wake, Waker},
    thread,
    time::Duration,
};

use moirai_core::{
    Priority,
    error::{ExecutorError, TaskError},
    executor::{ExecutorConfig, ExecutorControl, TaskManager, TaskSpawner, TaskStatus},
    task::{TaskHandle, TaskId},
};

use super::{
    super::HybridExecutor,
    async_ownership::{EVENT_DEADLINE, Parked, executor, join_within},
    fixtures::gate_single_worker,
};
use crate::{AsyncTask, BlockingTask, SyncTask};

type SharedHandle<T> = Arc<Mutex<Option<TaskHandle<T>>>>;

/// Completion waiter that reports whether the handle was published when the
/// lifecycle notification reached it.
struct ObservePublication<T> {
    handle: SharedHandle<T>,
    observed: mpsc::SyncSender<bool>,
}

impl<T: Send + 'static> Wake for ObservePublication<T> {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let published = self
            .handle
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(TaskHandle::is_finished);
        let _ = self.observed.send(published);
    }
}

struct PanicOnWake;

impl Wake for PanicOnWake {
    fn wake(self: Arc<Self>) {
        panic!("completion waiter panic");
    }
}

/// Register a lifecycle waiter on a task that cannot finish before this
/// returns.
fn register_waiter(executor: &HybridExecutor, id: TaskId, waker: &Waker) {
    let mut context = Context::from_waker(waker);
    let mut wait = std::pin::pin!(executor.wait_for_task(id, None));
    assert!(wait.as_mut().poll(&mut context).is_pending());
}

fn observe_publication<T: Send + 'static>(
    executor: &HybridExecutor,
    handle: TaskHandle<T>,
) -> (SharedHandle<T>, mpsc::Receiver<bool>) {
    let id = handle.id();
    let shared = Arc::new(Mutex::new(Some(handle)));
    let (observed, receiver) = mpsc::sync_channel(4);
    let waker = Waker::from(Arc::new(ObservePublication {
        handle: Arc::clone(&shared),
        observed,
    }));
    register_waiter(executor, id, &waker);
    (shared, receiver)
}

fn take<T>(shared: &SharedHandle<T>) -> TaskHandle<T> {
    shared.lock().unwrap().take().unwrap()
}

#[test]
fn async_waiter_observes_the_published_result() {
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<AsyncTask>(&executor);
    let handle = executor.spawn_async(async { 7usize }).unwrap();
    let (shared, observed) = observe_publication(&executor, handle);
    release.send(()).unwrap();

    assert!(observed.recv_timeout(EVENT_DEADLINE).unwrap());
    assert_eq!(join_within(take(&shared)), Some(Some(Ok(7))));
    assert_eq!(gate.join(), Some(Ok(())));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn cancelled_async_waiter_observes_the_published_result() {
    let executor = executor(1);
    let (future, probe) = Parked::new(true);
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();
    probe.wait_parked();
    let (shared, observed) = observe_publication(&executor, handle);

    executor.cancel_task(id).unwrap();

    assert!(observed.recv_timeout(EVENT_DEADLINE).unwrap());
    assert_eq!(
        join_within(take(&shared)),
        Some(Some(Err(TaskError::Cancelled)))
    );
    ExecutorControl::shutdown(&executor);
}

#[test]
fn blocking_waiter_observes_the_published_result() {
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<BlockingTask>(&executor);
    let handle = executor.spawn_blocking(|| 11usize).unwrap();
    let (shared, observed) = observe_publication(&executor, handle);
    release.send(()).unwrap();

    assert!(observed.recv_timeout(EVENT_DEADLINE).unwrap());
    assert_eq!(join_within(take(&shared)), Some(Some(Ok(11))));
    assert_eq!(gate.join(), Some(Ok(())));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn cancelled_queued_waiter_observes_the_published_result() {
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<SyncTask>(&executor);
    let handle = executor
        .spawn_result::<SyncTask, _>(Priority::Normal, None, || 3usize)
        .unwrap();
    let id = handle.id();
    let (shared, observed) = observe_publication(&executor, handle);
    executor.cancel_task(id).unwrap();
    release.send(()).unwrap();

    assert!(observed.recv_timeout(EVENT_DEADLINE).unwrap());
    assert_eq!(
        join_within(take(&shared)),
        Some(Some(Err(TaskError::Cancelled)))
    );
    assert_eq!(gate.join(), Some(Ok(())));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn panicking_async_waiter_cannot_displace_the_result() {
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<AsyncTask>(&executor);
    let handle = executor.spawn_async(async { 5usize }).unwrap();
    register_waiter(&executor, handle.id(), &Waker::from(Arc::new(PanicOnWake)));
    release.send(()).unwrap();

    assert_eq!(join_within(handle), Some(Some(Ok(5))));
    assert_eq!(
        executor.metrics().tasks_completed.load(Ordering::Acquire),
        2,
        "the gate and the task both completed"
    );
    // The worker survives the contained waiter panic.
    let next = executor.spawn_async(async { 6usize }).unwrap();
    assert_eq!(join_within(next), Some(Some(Ok(6))));
    assert_eq!(gate.join(), Some(Ok(())));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn panicking_blocking_waiter_cannot_displace_the_result() {
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<BlockingTask>(&executor);
    let handle = executor.spawn_blocking(|| 13usize).unwrap();
    register_waiter(&executor, handle.id(), &Waker::from(Arc::new(PanicOnWake)));
    release.send(()).unwrap();

    assert_eq!(join_within(handle), Some(Some(Ok(13))));
    let next = executor.spawn_blocking(|| 14usize).unwrap();
    assert_eq!(join_within(next), Some(Some(Ok(14))));
    assert_eq!(gate.join(), Some(Ok(())));
    ExecutorControl::shutdown(&executor);
}

pub(super) struct ReadyThenPanicOnDrop(pub(super) Arc<AtomicUsize>);

impl Future for ReadyThenPanicOnDrop {
    type Output = usize;

    fn poll(self: std::pin::Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<usize> {
        Poll::Ready(17)
    }
}

impl Drop for ReadyThenPanicOnDrop {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
        panic!("ready future destructor panic");
    }
}

#[test]
fn panicking_future_destructor_after_ready_reports_panicked() {
    let executor = executor(1);
    let drops = Arc::new(AtomicUsize::new(0));
    let handle = executor
        .spawn_async(ReadyThenPanicOnDrop(Arc::clone(&drops)))
        .unwrap();
    let id = handle.id();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Panicked))));
    executor.join().unwrap();
    assert_eq!(drops.load(Ordering::Acquire), 1);
    assert_eq!(executor.task_status(id), Some(TaskStatus::Failed));
    assert_eq!(executor.metrics().tasks_failed.load(Ordering::Acquire), 1);
    assert_eq!(
        executor.metrics().tasks_completed.load(Ordering::Acquire),
        0
    );
    ExecutorControl::shutdown(&executor);
}

#[test]
fn panicking_future_destructor_on_cancellation_reports_panicked() {
    let executor = executor(1);
    let (mut future, probe) = Parked::new(true);
    future.panic_on_drop = true;
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();
    probe.wait_parked();

    executor.cancel_task(id).unwrap();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Panicked))));
    executor.join().unwrap();
    assert_eq!(probe.drops(), 1);
    // The handle resolves to the destructor panic, not to cancellation.
    assert_eq!(executor.task_status(id), Some(TaskStatus::Failed));
    assert_eq!(executor.metrics().tasks_failed.load(Ordering::Acquire), 1);
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        0
    );
    ExecutorControl::shutdown(&executor);
}

#[test]
fn panicking_future_destructor_during_shutdown_settles_every_task() {
    let executor = executor(1);
    let (mut first, first_probe) = Parked::new(true);
    first.panic_on_drop = true;
    let first = executor.spawn_async(first).unwrap();
    first_probe.wait_parked();
    let (second, second_probe) = Parked::new(false);
    let second = executor.spawn_async(second).unwrap();
    second_probe.wait_parked();

    ExecutorControl::shutdown(&executor);

    assert_eq!(join_within(first), Some(Some(Err(TaskError::Panicked))));
    assert_eq!(join_within(second), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(first_probe.drops(), 1);
    assert_eq!(second_probe.drops(), 1);
}

/// A capture that reports, when destroyed, whether the handle was already
/// published.
struct Capture {
    handle: SharedHandle<usize>,
    observed: mpsc::SyncSender<bool>,
    panic: bool,
}

impl Drop for Capture {
    fn drop(&mut self) {
        let published = self
            .handle
            .lock()
            .unwrap()
            .as_ref()
            .is_some_and(TaskHandle::is_finished);
        let _ = self.observed.send(published);
        if self.panic {
            panic!("unrun capture destructor panic");
        }
    }
}

fn cancel_unrun_capture(panic: bool) -> (Option<Result<usize, TaskError>>, bool, HybridExecutor) {
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<SyncTask>(&executor);
    let shared: SharedHandle<usize> = Arc::new(Mutex::new(None));
    let (observed, observed_receiver) = mpsc::sync_channel(1);
    let capture = Capture {
        handle: Arc::clone(&shared),
        observed,
        panic,
    };
    let handle = executor
        .spawn_result::<SyncTask, _>(Priority::Normal, None, move || {
            let _capture = &capture;
            1usize
        })
        .unwrap();
    let id = handle.id();
    *shared.lock().unwrap() = Some(handle);
    executor.cancel_task(id).unwrap();
    release.send(()).unwrap();

    let published_at_drop = observed_receiver.recv_timeout(EVENT_DEADLINE).unwrap();
    let result = join_within(take(&shared)).expect("cancelled task settles");
    assert_eq!(gate.join(), Some(Ok(())));
    // A capture destructor panic resolves the handle to `Panicked`, so the
    // task is `Failed`; either way its body never ran.
    let expected = if panic {
        TaskStatus::Failed
    } else {
        TaskStatus::Cancelled
    };
    assert_eq!(executor.task_status(id), Some(expected));
    let metadata = executor.task_registry.get_metadata(id.0).unwrap();
    assert!(metadata.started_at.is_none());
    assert_eq!(metadata.cancelled, !panic);
    (result, published_at_drop, executor)
}

#[test]
fn unrun_closure_captures_drop_before_cancellation_is_published() {
    let (result, published_at_drop, executor) = cancel_unrun_capture(false);
    assert_eq!(result, Some(Err(TaskError::Cancelled)));
    assert!(!published_at_drop, "captures must drop before publication");
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        1
    );
    ExecutorControl::shutdown(&executor);
}

#[test]
fn panicking_unrun_capture_reports_panicked() {
    let (result, published_at_drop, executor) = cancel_unrun_capture(true);
    assert_eq!(result, Some(Err(TaskError::Panicked)));
    assert!(!published_at_drop);
    assert_eq!(executor.metrics().tasks_failed.load(Ordering::Acquire), 1);
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        0
    );
    ExecutorControl::shutdown(&executor);
}

struct BlockingCompletion {
    entered: mpsc::SyncSender<()>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl Wake for BlockingCompletion {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        let _ = self.entered.send(());
        let _ = self.release.lock().unwrap().recv_timeout(EVENT_DEADLINE);
    }
}

/// Saturate the bounded injector so a cancellation wake must poll inline on
/// the shutdown helper rather than on a worker.
fn saturate(executor: &HybridExecutor) {
    for _ in 0..4096 {
        let admitted = executor
            .scheduler
            .schedule::<SyncTask, _>(Priority::Normal, None, |_| {});
        if let Err(error) = admitted {
            assert!(matches!(error, ExecutorError::ResourceExhausted(_)));
            return;
        }
    }
    panic!("the bounded injector must reject before 4096 admissions");
}

#[test]
fn shutdown_timeout_bounds_inline_cancellation_callbacks() {
    const RETURN_DEADLINE: Duration = Duration::from_secs(2);
    let executor = Arc::new(
        HybridExecutor::new(ExecutorConfig {
            worker_threads: 1,
            max_global_queue_size: 2,
            ..ExecutorConfig::default()
        })
        .unwrap(),
    );
    let (future, probe) = Parked::new(false);
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();
    probe.wait_parked();

    let (entered_sender, entered) = mpsc::sync_channel(1);
    let (release_callback, release_receiver) = mpsc::sync_channel(1);
    let callback = Waker::from(Arc::new(BlockingCompletion {
        entered: entered_sender,
        release: Mutex::new(release_receiver),
    }));
    register_waiter(&executor, id, &callback);
    let (release_gate, gate) = gate_single_worker::<SyncTask>(&executor);
    saturate(&executor);

    let (returned_sender, returned) = mpsc::sync_channel(1);
    let shutdown_executor = Arc::clone(&executor);
    let shutdown = thread::spawn(move || {
        shutdown_executor.shutdown_timeout(Duration::from_millis(20));
        returned_sender.send(()).unwrap();
    });
    returned
        .recv_timeout(RETURN_DEADLINE)
        .expect("shutdown_timeout returns while a cancellation callback blocks");
    entered
        .recv_timeout(EVENT_DEADLINE)
        .expect("shutdown cancels the parked task in its helper");

    release_callback.send(()).unwrap();
    release_gate.send(()).unwrap();
    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(gate.join(), Some(Ok(())));
    assert_eq!(probe.drops(), 1);
    shutdown.join().unwrap();
}

/// Poll panic payload whose destructor panics, counting each destruction.
struct PanicOnDropPayload(Arc<AtomicUsize>);

impl Drop for PanicOnDropPayload {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::AcqRel);
        panic!("poll panic payload destructor panic");
    }
}

#[test]
fn poll_panic_payload_is_destroyed_before_a_waiter_panic_resumes() {
    // The payload is destroyed inside the scheduler's guard, before retention
    // is released and before the waiter's panic resumes. Destroying it during
    // that unwind instead would make its destructor panic abort the process.
    let executor = executor(1);
    let (release, gate) = gate_single_worker::<AsyncTask>(&executor);
    let drops = Arc::new(AtomicUsize::new(0));
    let payload_drops = Arc::clone(&drops);
    let handle = executor
        .spawn_async(async move {
            std::panic::panic_any(PanicOnDropPayload(payload_drops));
            #[allow(unreachable_code)]
            0usize
        })
        .unwrap();
    register_waiter(&executor, handle.id(), &Waker::from(Arc::new(PanicOnWake)));
    release.send(()).unwrap();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Panicked))));
    executor.join().unwrap();
    assert_eq!(drops.load(Ordering::Acquire), 1);
    // The worker survives both contained panics.
    let next = executor.spawn_async(async { 7usize }).unwrap();
    assert_eq!(join_within(next), Some(Some(Ok(7))));
    assert_eq!(gate.join(), Some(Ok(())));
    ExecutorControl::shutdown(&executor);
}
