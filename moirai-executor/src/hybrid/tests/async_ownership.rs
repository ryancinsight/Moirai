//! Executor ownership of live async futures (ADR 0084).
//!
//! The executor retains every handle-bearing future between polls, so
//! cancellation and shutdown settle parked work without help from the event
//! source, and a future that saves no waker is not reported cancelled before
//! anyone asked for it.

use std::{
    future::Future,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering},
        mpsc,
    },
    task::{Context, Poll, Waker},
    thread,
    time::Duration,
};

use moirai_core::{
    error::TaskError,
    executor::{ExecutorConfig, ExecutorControl, TaskManager, TaskSpawner, TaskStatus},
    task::TaskHandle,
};

use super::super::HybridExecutor;

pub(super) const EVENT_DEADLINE: Duration = Duration::from_secs(5);

/// A future that parks on its first poll and may keep its waker.
pub(super) struct Parked {
    pub(super) entered: Option<mpsc::SyncSender<()>>,
    pub(super) waker: Option<Arc<Mutex<Option<Waker>>>>,
    pub(super) polls: Arc<AtomicUsize>,
    pub(super) drops: Arc<AtomicUsize>,
    pub(super) panic_on_drop: bool,
}

impl Parked {
    pub(super) fn new(keep_waker: bool) -> (Self, ParkedProbe) {
        let (entered, entered_receiver) = mpsc::sync_channel(1);
        let waker = keep_waker.then(|| Arc::new(Mutex::new(None)));
        let polls = Arc::new(AtomicUsize::new(0));
        let drops = Arc::new(AtomicUsize::new(0));
        (
            Self {
                entered: Some(entered),
                waker: waker.clone(),
                polls: Arc::clone(&polls),
                drops: Arc::clone(&drops),
                panic_on_drop: false,
            },
            ParkedProbe {
                entered: entered_receiver,
                waker,
                polls,
                drops,
            },
        )
    }
}

impl Future for Parked {
    type Output = usize;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<usize> {
        self.polls.fetch_add(1, Ordering::AcqRel);
        if let Some(slot) = self.waker.as_ref() {
            *slot.lock().unwrap() = Some(context.waker().clone());
        }
        if let Some(entered) = self.entered.take() {
            entered.send(()).expect("park observer remains connected");
        }
        Poll::Pending
    }
}

impl Drop for Parked {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::AcqRel);
        if self.panic_on_drop {
            panic!("parked future destructor panic");
        }
    }
}

pub(super) struct ParkedProbe {
    pub(super) entered: mpsc::Receiver<()>,
    pub(super) waker: Option<Arc<Mutex<Option<Waker>>>>,
    pub(super) polls: Arc<AtomicUsize>,
    pub(super) drops: Arc<AtomicUsize>,
}

impl ParkedProbe {
    pub(super) fn wait_parked(&self) {
        self.entered
            .recv_timeout(EVENT_DEADLINE)
            .expect("future parks before the event deadline");
    }

    pub(super) fn polls(&self) -> usize {
        self.polls.load(Ordering::Acquire)
    }

    pub(super) fn drops(&self) -> usize {
        self.drops.load(Ordering::Acquire)
    }
}

/// Join on a helper thread so a handle that never resolves fails the test
/// instead of hanging it.
pub(super) fn join_within<T: Send + 'static>(
    handle: TaskHandle<T>,
) -> Option<Option<Result<T, TaskError>>> {
    let (sender, receiver) = mpsc::sync_channel(1);
    thread::spawn(move || {
        let _ = sender.send(handle.join());
    });
    receiver.recv_timeout(EVENT_DEADLINE).ok()
}

pub(super) fn executor(workers: usize) -> HybridExecutor {
    HybridExecutor::new(ExecutorConfig {
        worker_threads: workers,
        ..ExecutorConfig::default()
    })
    .unwrap()
}

#[test]
fn shutdown_cancels_parked_future_whose_waker_the_event_source_keeps() {
    let executor = executor(1);
    let (future, probe) = Parked::new(true);
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();
    probe.wait_parked();
    let event_source = probe.waker.as_ref().unwrap().lock().unwrap().take();

    ExecutorControl::shutdown(&executor);

    // The event source still holds a waker and never fires it: only the
    // executor can settle the task.
    assert!(handle.is_finished(), "shutdown must settle parked work");
    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));
    assert_eq!(probe.polls(), 1);
    assert_eq!(probe.drops(), 1);
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        1
    );
    drop(event_source);
}

#[test]
fn executor_drop_cancels_parked_future() {
    let executor = executor(1);
    let (future, probe) = Parked::new(true);
    let handle = executor.spawn_async(future).unwrap();
    probe.wait_parked();
    let event_source = probe.waker.as_ref().unwrap().lock().unwrap().take();

    drop(executor);

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(probe.drops(), 1);
    drop(event_source);
}

#[test]
fn future_that_saves_no_waker_stays_owned_until_cancelled() {
    let executor = executor(1);
    let (future, probe) = Parked::new(false);
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();
    probe.wait_parked();
    // The poll job has returned: nothing but the executor references the task.
    executor.join().unwrap();

    assert_eq!(executor.task_status(id), Some(TaskStatus::Running));
    assert!(!handle.is_finished(), "no one requested cancellation");
    assert_eq!(probe.drops(), 0);
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        0
    );

    executor.cancel_task(id).unwrap();
    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(executor.task_status(id), Some(TaskStatus::Cancelled));
    assert_eq!(probe.polls(), 1);
    assert_eq!(probe.drops(), 1);
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        1
    );
    ExecutorControl::shutdown(&executor);
}

#[test]
fn shutdown_settles_future_that_saves_no_waker() {
    let executor = executor(1);
    let (future, probe) = Parked::new(false);
    let handle = executor.spawn_async(future).unwrap();
    probe.wait_parked();
    executor.join().unwrap();
    assert!(!handle.is_finished());

    ExecutorControl::shutdown(&executor);
    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(probe.drops(), 1);
}

#[test]
fn concurrent_shutdowns_settle_the_same_parked_tasks_once() {
    const TASKS: usize = 8;
    let executor = Arc::new(executor(2));
    let mut handles = Vec::new();
    let mut probes = Vec::new();
    for index in 0..TASKS {
        let (future, probe) = Parked::new(index % 2 == 0);
        handles.push(executor.spawn_async(future).unwrap());
        probe.wait_parked();
        probes.push(probe);
    }
    let retained: Vec<_> = probes
        .iter()
        .filter_map(|probe| probe.waker.as_ref())
        .map(|slot| slot.lock().unwrap().take())
        .collect();

    let start = Arc::new(std::sync::Barrier::new(3));
    let shutdowns: Vec<_> = (0..2)
        .map(|_| {
            let executor = Arc::clone(&executor);
            let start = Arc::clone(&start);
            thread::spawn(move || {
                start.wait();
                ExecutorControl::shutdown(&*executor);
            })
        })
        .collect();
    start.wait();
    for shutdown in shutdowns {
        shutdown.join().unwrap();
    }

    for handle in handles {
        assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    }
    for probe in &probes {
        assert_eq!(probe.polls(), 1);
        assert_eq!(probe.drops(), 1);
    }
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        TASKS as u64
    );
    drop(retained);
}

#[test]
fn spawn_after_shutdown_is_rejected_without_polling() {
    let executor = executor(1);
    ExecutorControl::shutdown(&executor);
    let (future, probe) = Parked::new(true);
    assert!(executor.spawn_async(future).is_err());
    assert_eq!(probe.polls(), 0);
    assert_eq!(probe.drops(), 1);
}

#[test]
fn completed_future_is_released_by_the_executor() {
    let executor = executor(1);
    let dropped = Arc::new(AtomicBool::new(false));
    struct Flag(Arc<AtomicBool>);
    impl Drop for Flag {
        fn drop(&mut self) {
            self.0.store(true, Ordering::Release);
        }
    }
    let flag = Flag(Arc::clone(&dropped));
    let handle = executor
        .spawn_async(async move {
            let _flag = flag;
            9usize
        })
        .unwrap();
    assert_eq!(join_within(handle), Some(Some(Ok(9))));
    executor.join().unwrap();
    assert!(dropped.load(Ordering::Acquire));
    ExecutorControl::shutdown(&executor);
}

struct BlockingWaiter {
    entered: mpsc::SyncSender<bool>,
    handle: Arc<Mutex<Option<TaskHandle<usize>>>>,
    release: Mutex<mpsc::Receiver<()>>,
}

impl std::task::Wake for BlockingWaiter {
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
        let _ = self.entered.send(published);
        let _ = self.release.lock().unwrap().recv_timeout(EVENT_DEADLINE);
    }
}

#[test]
fn executor_retains_task_until_settlement_callbacks_return() {
    let executor = executor(1);
    let (future, probe) = Parked::new(true);
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();
    probe.wait_parked();
    assert!(executor.task_registry.retains(id.0));

    let shared = Arc::new(Mutex::new(Some(handle)));
    let (entered_sender, entered) = mpsc::sync_channel(1);
    let (release, release_receiver) = mpsc::sync_channel(1);
    let waiter = Waker::from(Arc::new(BlockingWaiter {
        entered: entered_sender,
        handle: Arc::clone(&shared),
        release: Mutex::new(release_receiver),
    }));
    let mut context = Context::from_waker(&waiter);
    let mut wait = std::pin::pin!(executor.wait_for_task(id, None));
    assert!(wait.as_mut().poll(&mut context).is_pending());

    executor.cancel_task(id).unwrap();
    assert!(
        entered.recv_timeout(EVENT_DEADLINE).unwrap(),
        "the result is published before the waiter runs"
    );
    assert!(
        executor.task_registry.retains(id.0),
        "settlement owns the task until its callbacks return"
    );
    release.send(()).unwrap();
    executor.join().unwrap();
    assert!(!executor.task_registry.retains(id.0));
    assert_eq!(probe.drops(), 1);
    let handle = shared.lock().unwrap().take().unwrap();
    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    ExecutorControl::shutdown(&executor);
}

#[test]
fn detached_future_is_not_retained_by_the_executor() {
    let executor = executor(1);
    let (entered, entered_receiver) = mpsc::sync_channel(1);
    let dropped = Arc::new(AtomicBool::new(false));
    struct Detached(Option<mpsc::SyncSender<()>>, Arc<AtomicBool>);
    impl Future for Detached {
        type Output = ();
        fn poll(mut self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<()> {
            if let Some(entered) = self.0.take() {
                entered.send(()).unwrap();
            }
            Poll::Pending
        }
    }
    impl Drop for Detached {
        fn drop(&mut self) {
            self.1.store(true, Ordering::Release);
        }
    }
    executor
        .spawn_async_detached(Detached(Some(entered), Arc::clone(&dropped)))
        .unwrap();
    entered_receiver.recv_timeout(EVENT_DEADLINE).unwrap();
    executor.join().unwrap();
    // No handle or id can cancel it, so only its wakers keep it alive.
    assert!(dropped.load(Ordering::Acquire));
    ExecutorControl::shutdown(&executor);
}

/// A future that never completes, counting its polls and drops.
struct NeverReady {
    polls: Arc<AtomicUsize>,
    drops: Arc<AtomicUsize>,
    waker: Option<Arc<Mutex<Option<Waker>>>>,
}

impl Future for NeverReady {
    type Output = usize;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<usize> {
        self.polls.fetch_add(1, Ordering::AcqRel);
        if let Some(slot) = self.waker.as_ref() {
            *slot.lock().unwrap() = Some(context.waker().clone());
        }
        Poll::Pending
    }
}

impl Drop for NeverReady {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::AcqRel);
    }
}

#[test]
fn concurrent_spawn_cancel_and_shutdown_settle_every_task_once() {
    const SPAWNERS: usize = 4;
    let spawns = if cfg!(miri) { 8 } else { 128 };
    let executor = Arc::new(executor(2));
    let start = Arc::new(std::sync::Barrier::new(SPAWNERS + 3));
    let (cancel_ids, cancel_receiver) = mpsc::channel::<moirai_core::task::TaskId>();

    let spawners: Vec<_> = (0..SPAWNERS)
        .map(|spawner| {
            let executor = Arc::clone(&executor);
            let start = Arc::clone(&start);
            let cancel_ids = cancel_ids.clone();
            thread::spawn(move || {
                start.wait();
                let mut accepted = Vec::new();
                let mut rejected = Vec::new();
                for index in 0..spawns {
                    let polls = Arc::new(AtomicUsize::new(0));
                    let drops = Arc::new(AtomicUsize::new(0));
                    let waker = (index % 2 == 0).then(|| Arc::new(Mutex::new(None)));
                    let future = NeverReady {
                        polls: Arc::clone(&polls),
                        drops: Arc::clone(&drops),
                        waker: waker.clone(),
                    };
                    match executor.spawn_async(future) {
                        Ok(handle) => {
                            if (index + spawner) % 3 == 0 {
                                let _ = cancel_ids.send(handle.id());
                            }
                            accepted.push((handle, polls, drops, waker));
                        }
                        Err(_) => rejected.push((polls, drops)),
                    }
                }
                (accepted, rejected)
            })
        })
        .collect();
    drop(cancel_ids);

    let canceller = {
        let executor = Arc::clone(&executor);
        let start = Arc::clone(&start);
        thread::spawn(move || {
            start.wait();
            for id in cancel_receiver {
                // An issued id is always known; it may already be settled.
                executor.cancel_task(id).unwrap();
            }
        })
    };
    let shutdowns: Vec<_> = (0..2)
        .map(|_| {
            let executor = Arc::clone(&executor);
            let start = Arc::clone(&start);
            thread::spawn(move || {
                start.wait();
                thread::yield_now();
                ExecutorControl::shutdown(&*executor);
            })
        })
        .collect();

    let outcomes: Vec<_> = spawners
        .into_iter()
        .map(|spawner| spawner.join().unwrap())
        .collect();
    for shutdown in shutdowns {
        shutdown.join().unwrap();
    }
    canceller.join().unwrap();

    assert!(
        executor.task_registry.retained_wakers().is_empty(),
        "shutdown settles every retained task"
    );
    let mut accepted_count = 0_u64;
    for (accepted, rejected) in outcomes {
        for (polls, drops) in rejected {
            assert_eq!(
                polls.load(Ordering::Acquire),
                0,
                "a refused spawn never polls"
            );
            assert_eq!(drops.load(Ordering::Acquire), 1);
        }
        for (handle, _polls, drops, waker) in accepted {
            accepted_count += 1;
            assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
            assert_eq!(drops.load(Ordering::Acquire), 1, "settled exactly once");
            drop(waker);
        }
    }
    assert_eq!(
        executor.metrics().tasks_cancelled.load(Ordering::Acquire),
        accepted_count
    );
}

#[test]
fn spawn_that_sees_a_concurrent_close_cancels_its_own_task_unpolled() {
    let executor = executor(1);
    let (future, probe) = Parked::new(true);
    crate::hybrid::async_state::CLOSE_AFTER_PUBLISH.with(|hook| hook.set(true));

    // Shutdown closes admission after this spawn published its retention, so
    // the spawn succeeds and must cancel the task itself, as the sweep would.
    let handle = executor.spawn_async(future).unwrap();
    let id = handle.id();

    assert_eq!(join_within(handle), Some(Some(Err(TaskError::Cancelled))));
    assert_eq!(probe.polls(), 0, "the cancelled task is never polled");
    assert_eq!(probe.drops(), 1);
    // Settlement releases retention last, after the handle resolves, so
    // wait for the worker to finish it.
    executor.join().unwrap();
    assert!(!executor.task_registry.retains(id.0));
    assert!(
        !crate::hybrid::async_state::CLOSE_AFTER_PUBLISH.with(std::cell::Cell::get),
        "the hook fired"
    );
    ExecutorControl::shutdown(&executor);
}
