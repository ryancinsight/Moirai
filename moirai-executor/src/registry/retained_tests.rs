#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

//! Executor retention cells: minting wakers, release, block pinning, and the
//! cancel and shutdown lookups that reach them.

use std::{
    mem::offset_of,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Wake, Waker},
    thread,
    time::Duration,
};

use super::registry::{CancelOutcome, TaskRegistry};
use super::retained::{RetainHeader, RetainVTable, RetainedCell, RetainedTask};
use super::state::TASK_STATE_BLOCK_SIZE;

/// A retained task double that counts its wakes.
struct Counted {
    header: RetainHeader,
    wakes: AtomicUsize,
}

impl Wake for Counted {
    fn wake(self: Arc<Self>) {
        self.wakes.fetch_add(1, Ordering::AcqRel);
    }
}

/// # Safety
/// `task` came from `retained` on a live `Counted`.
unsafe fn counted_of(task: RetainedTask) -> *const Counted {
    // SAFETY: the header lies `offset_of!` bytes into the same allocation.
    unsafe {
        task.header()
            .as_ptr()
            .byte_sub(offset_of!(Counted, header))
            .cast()
    }
}

unsafe fn acquire_counted(task: RetainedTask) {
    // SAFETY: the caller keeps the task live, per `RetainVTable`.
    unsafe { Arc::increment_strong_count(counted_of(task)) }
}

unsafe fn release_counted(task: RetainedTask) {
    // SAFETY: the caller owns the reference released here.
    unsafe { Arc::decrement_strong_count(counted_of(task)) }
}

unsafe fn counted_waker(task: RetainedTask) -> Waker {
    // SAFETY: the caller keeps the task live; the new reference moves into
    // the waker.
    unsafe {
        let counted = counted_of(task);
        Arc::increment_strong_count(counted);
        Waker::from(Arc::from_raw(counted))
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

static COUNTED: RetainVTable = RetainVTable {
    acquire: acquire_counted,
    release: release_counted,
    waker: counted_waker,
    poll: never_polled,
    complete: never_completed,
};

fn counted() -> Arc<Counted> {
    Arc::new(Counted {
        header: &COUNTED,
        wakes: AtomicUsize::new(0),
    })
}

fn retained(counted: &Arc<Counted>) -> RetainedTask {
    // SAFETY: a raw projection of the live allocation keeps its provenance.
    let header = unsafe { &raw const (*Arc::as_ptr(counted)).header };
    // SAFETY: the header field of a live `Counted`, read back by `counted_of`.
    unsafe { RetainedTask::from_header(NonNull::new_unchecked(header.cast_mut())) }
}

/// Publish `counted` into `cell`, transferring one new reference to it.
fn publish(cell: &RetainedCell, counted: &Arc<Counted>) {
    let task = retained(counted);
    // SAFETY: `counted` is live, and the cell owns the reference taken here.
    unsafe {
        task.acquire();
        cell.publish(task);
    }
}

/// Take the cell's reference back and release it.
fn release(cell: &RetainedCell) {
    let task = cell.take().expect("the cell retains a task");
    // SAFETY: `take` returned the cell's reference.
    unsafe { task.release() };
}

#[test]
fn retained_cell_mints_wakers_until_taken() {
    let cell = RetainedCell::new();
    let task = counted();
    assert!(cell.waker().is_none());
    publish(&cell, &task);
    assert_eq!(Arc::strong_count(&task), 2);

    let waker = cell.waker().unwrap();
    assert_eq!(Arc::strong_count(&task), 3);
    waker.wake();
    assert_eq!(task.wakes.load(Ordering::Acquire), 1);
    assert_eq!(Arc::strong_count(&task), 2);

    release(&cell);
    assert_eq!(Arc::strong_count(&task), 1);
    assert!(cell.is_empty());
    assert!(cell.waker().is_none());
    assert!(cell.take().is_none());
}

#[test]
fn retained_task_pins_its_block_until_released() {
    let registry = TaskRegistry::new();
    // SAFETY: `registry` outlives every token and cell in this test.
    let (id, lifecycle, cell) = unsafe { registry.register_next_retained_task() };
    let task = counted();
    // SAFETY: the registry is alive for the rest of this test.
    let cell = unsafe { cell.as_ref() };
    publish(cell, &task);
    lifecycle.start(0).complete().notify();
    for _ in 1..TASK_STATE_BLOCK_SIZE - 1 {
        let (_, lifecycle) = registry.register_next_task();
        lifecycle.start(0).complete().notify();
    }
    assert!(registry.is_completed(id));
    assert!(registry.retains(id));

    assert_eq!(
        registry.cleanup_completed(Duration::ZERO),
        0,
        "a retained task keeps its block resident"
    );
    release(cell);
    assert!(!registry.retains(id));
    assert_eq!(registry.cleanup_completed(Duration::ZERO), 1);
    assert!(registry.is_completed(id));
    assert_eq!(Arc::strong_count(&task), 1);
}

#[test]
fn cancel_and_sweep_reach_retained_tasks() {
    let registry = TaskRegistry::new();
    // SAFETY: `registry` outlives every token and cell in this test.
    let (retained_id, retained_lifecycle, cell) = unsafe { registry.register_next_retained_task() };
    let (plain_id, plain_lifecycle) = registry.register_next_task();
    let task = counted();
    // SAFETY: the registry is alive for the rest of this test.
    let cell = unsafe { cell.as_ref() };
    publish(cell, &task);

    let swept = registry.retained_wakers();
    assert_eq!(swept.len(), 1);
    assert_eq!(swept[0].0, retained_id);
    drop(swept);

    let (outcome, waker) = registry.request_cancel_retained(retained_id).unwrap();
    assert_eq!(outcome, CancelOutcome::Requested);
    waker.expect("a retained task is woken").wake();
    assert_eq!(task.wakes.load(Ordering::Acquire), 1);
    assert_eq!(
        registry
            .request_cancel_retained(plain_id)
            .map(|(o, w)| (o, w.is_some())),
        Some((CancelOutcome::Requested, false)),
        "an unretained task is cancelled without a wake"
    );
    assert!(registry.request_cancel_retained(u64::MAX >> 20).is_none());

    release(cell);
    assert!(registry.retained_wakers().is_empty());
    retained_lifecycle.start(0).complete().notify();
    plain_lifecycle.start(0).complete().notify();
    assert_eq!(
        registry
            .request_cancel_retained(retained_id)
            .map(|(o, w)| (o, w.is_some())),
        Some((CancelOutcome::AlreadyCompleted, false))
    );
}

#[test]
fn minting_racing_release_never_outlives_the_retention() {
    let iterations = if cfg!(miri) { 4 } else { 256 };
    for _ in 0..iterations {
        let cell = Arc::new(RetainedCell::new());
        let task = counted();
        publish(&cell, &task);
        let reader = {
            let cell = Arc::clone(&cell);
            thread::spawn(move || {
                let mut minted = 0;
                while let Some(waker) = cell.waker() {
                    waker.wake();
                    minted += 1;
                    if minted == 8 {
                        break;
                    }
                }
                minted
            })
        };
        release(&cell);
        let minted = reader.join().unwrap();
        assert_eq!(task.wakes.load(Ordering::Acquire), minted);
        assert_eq!(Arc::strong_count(&task), 1);
        assert!(cell.waker().is_none());
    }
}
