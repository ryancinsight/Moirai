//! Ordering of the shutdown sweep over retained tasks.

use std::{
    mem::offset_of,
    ptr::NonNull,
    sync::{
        Arc, Mutex, Weak,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Wake, Waker},
};

use super::super::AsyncTasks;
use crate::registry::{RetainHeader, RetainVTable, RetainedCell, RetainedTask, TaskRegistry};

/// A retained task double that, on every wake, checks whether the sweep has
/// already requested cancellation of every task it found.
struct Observer {
    header: RetainHeader,
    registry: Weak<TaskRegistry>,
    swept: Mutex<Vec<u64>>,
    wakes: AtomicUsize,
    wakes_seeing_all_cancelled: AtomicUsize,
}

impl Wake for Observer {
    fn wake(self: Arc<Self>) {
        self.wakes.fetch_add(1, Ordering::AcqRel);
        let registry = self
            .registry
            .upgrade()
            .expect("registry outlives the sweep");
        let swept = self.swept.lock().unwrap();
        if swept.iter().all(|&id| registry.cancel_requested(id)) {
            self.wakes_seeing_all_cancelled
                .fetch_add(1, Ordering::AcqRel);
        }
    }
}

/// # Safety
/// `task` came from `retained` on a live `Observer`.
unsafe fn observer_of(task: RetainedTask) -> *const Observer {
    // SAFETY: the header lies `offset_of!` bytes into the same allocation.
    unsafe {
        task.header()
            .as_ptr()
            .byte_sub(offset_of!(Observer, header))
            .cast()
    }
}

unsafe fn acquire_observer(task: RetainedTask) {
    // SAFETY: the caller keeps the task live, per `RetainVTable`.
    unsafe { Arc::increment_strong_count(observer_of(task)) }
}

unsafe fn release_observer(task: RetainedTask) {
    // SAFETY: the caller owns the reference released here.
    unsafe { Arc::decrement_strong_count(observer_of(task)) }
}

unsafe fn observer_waker(task: RetainedTask) -> Waker {
    // SAFETY: the caller keeps the task live; the new reference moves into
    // the waker.
    unsafe {
        let observer = observer_of(task);
        Arc::increment_strong_count(observer);
        Waker::from(Arc::from_raw(observer))
    }
}

/// Retention tests never poll a task.
unsafe fn never_polled(_: RetainedTask, _: usize) {
    unreachable!("retention tests never poll a task")
}

/// Retention tests never settle a task through its table.
unsafe fn never_completed(_: RetainedTask, _: moirai_core::error::TaskError) {
    unreachable!("retention tests never settle a task")
}

static OBSERVER: RetainVTable = RetainVTable {
    acquire: acquire_observer,
    release: release_observer,
    waker: observer_waker,
    poll: never_polled,
    complete: never_completed,
};

fn publish(cell: &RetainedCell, observer: &Arc<Observer>) {
    // SAFETY: a raw projection of the live allocation keeps its provenance.
    let header = unsafe { &raw const (*Arc::as_ptr(observer)).header };
    // SAFETY: the header field of a live `Observer`, read back by `observer_of`.
    let task = unsafe { RetainedTask::from_header(NonNull::new_unchecked(header.cast_mut())) };
    // SAFETY: `observer` is live, and the cell owns the reference taken here.
    unsafe {
        task.acquire();
        cell.publish(task);
    }
}

/// Shutdown publishes every cancel request before running any wake, so the
/// first task to settle already sees every other task of the sweep
/// cancelled.
#[test]
fn shutdown_cancels_every_retained_task_before_waking_any() {
    const TASKS: usize = 4;
    let registry = Arc::new(TaskRegistry::new());
    let tasks = AsyncTasks::new();
    let mut ids = Vec::with_capacity(TASKS);
    let mut cells = Vec::with_capacity(TASKS);
    let mut lifecycles = Vec::with_capacity(TASKS);
    let mut observers = Vec::with_capacity(TASKS);
    for _ in 0..TASKS {
        // SAFETY: `registry` outlives every token and cell in this test.
        let (id, lifecycle, cell) = unsafe { registry.register_next_retained_task() };
        let observer = Arc::new(Observer {
            header: &OBSERVER,
            registry: Arc::downgrade(&registry),
            swept: Mutex::new(Vec::new()),
            wakes: AtomicUsize::new(0),
            wakes_seeing_all_cancelled: AtomicUsize::new(0),
        });
        // SAFETY: the registry is alive for the rest of this test.
        publish(unsafe { cell.as_ref() }, &observer);
        ids.push(id);
        cells.push(cell);
        lifecycles.push(lifecycle);
        observers.push(observer);
    }
    for observer in &observers {
        observer.swept.lock().unwrap().clone_from(&ids);
    }

    tasks.shutdown(&registry);

    for observer in &observers {
        assert_eq!(observer.wakes.load(Ordering::Acquire), 1);
        assert_eq!(
            observer.wakes_seeing_all_cancelled.load(Ordering::Acquire),
            1,
            "a wake ran before every task of the sweep was cancelled"
        );
    }

    for cell in cells {
        // SAFETY: the registry is alive for the rest of this test.
        let task = unsafe { cell.as_ref() }
            .take()
            .expect("the cell retains a task");
        // SAFETY: `take` returned the cell's reference.
        unsafe { task.release() };
    }
    for lifecycle in lifecycles {
        lifecycle.start(0).complete().notify();
    }
    for observer in observers {
        assert_eq!(Arc::strong_count(&observer), 1);
    }
}
