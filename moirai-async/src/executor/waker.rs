//! Wake protocol of [`TaskRef`]: zero-allocation intrusive `RawWaker` and
//! 3-bit lock-free re-enqueue deduplication.

use crate::executor::task::{STATE_COMPLETED, STATE_QUEUED, STATE_RUNNING, TaskHeader, TaskRef};
use std::mem::ManuallyDrop;
use std::ptr::NonNull;
use std::sync::atomic::Ordering;
use std::task::{RawWaker, RawWakerVTable, Waker};

static TASK_WAKER_VTABLE: RawWakerVTable =
    RawWakerVTable::new(waker_clone, waker_wake, waker_wake_by_ref, waker_drop);

/// Create a borrowed `Waker` pointing to `ptr` without incrementing the
/// intrusive reference count.
///
/// # Safety
/// The caller must guarantee `ptr` remains valid for the entire lifetime of
/// the returned `ManuallyDrop<Waker>`.
#[inline]
pub(super) unsafe fn waker_ref_from_raw(ptr: NonNull<TaskHeader>) -> ManuallyDrop<Waker> {
    let raw = RawWaker::new(ptr.as_ptr().cast::<()>(), &TASK_WAKER_VTABLE);
    // SAFETY: `TASK_WAKER_VTABLE` obeys every `RawWakerVTable` contract, and
    // `ManuallyDrop` ensures the borrowed reference is never dropped.
    ManuallyDrop::new(unsafe { Waker::from_raw(raw) })
}

/// Transition a task's atomic state on wake, re-enqueuing at most once.
///
/// - If `COMPLETED` or `QUEUED` is already set, the wake is a no-op.
/// - If `RUNNING` is set, only `QUEUED` is set so the active poller re-enqueues
///   the task itself on `Poll::Pending` without a duplicate run-queue entry.
/// - If idle (`0`), transitions `0 -> QUEUED` and enqueues a cloned `TaskRef`.
///
/// # Safety
/// `ptr` must point to a live `TaskStorage` allocation.
pub(super) unsafe fn wake_by_raw(ptr: NonNull<TaskHeader>) {
    // SAFETY: caller guarantees `ptr` is live.
    let header = unsafe { &*ptr.as_ptr() };
    // Unconditional `AcqRel` `fetch_or(STATE_QUEUED)` puts every wake into
    // `state`'s atomic modification order, preventing a store-buffer lost
    // wakeup between external readiness writes (`Release`) and a plain
    // `Acquire` load observing `STATE_QUEUED`.
    let prev = header.state.fetch_or(STATE_QUEUED, Ordering::AcqRel);
    if (prev & (STATE_COMPLETED | STATE_QUEUED | STATE_RUNNING)) == 0
        && let Some(run_queue) = header.run_queue.upgrade()
    {
        // SAFETY: `ptr` is live while this wake executes.
        let task_ref = unsafe { TaskRef::clone_from_raw(ptr) };
        run_queue.enqueue(task_ref);
        if let Some(reactor) = header.reactor.upgrade() {
            let _ = reactor.wake();
        }
    }
}

/// Transition a task's atomic state on an owned `Waker::wake`, transferring
/// the caller's live reference directly into `run_queue` with zero atomic
/// refcount RMWs when transitioning `0 -> STATE_QUEUED`.
///
/// # Safety
/// Caller must transfer ownership of exactly one live `task_refs` + `total_refs` pair.
unsafe fn wake_owned_raw(ptr: NonNull<TaskHeader>) {
    // Scope `&TaskHeader` so no reference survives across `enqueue` (which can
    // immediately free `TaskStorage` on another worker) or `decrement_ref`.
    let enqueue_target = {
        // SAFETY: caller owns one live reference to `TaskStorage`.
        let header = unsafe { &*ptr.as_ptr() };
        let prev = header.state.fetch_or(STATE_QUEUED, Ordering::AcqRel);
        if (prev & (STATE_COMPLETED | STATE_QUEUED | STATE_RUNNING)) == 0 {
            header
                .run_queue
                .upgrade()
                .map(|run_queue| (run_queue, header.reactor.upgrade()))
        } else {
            None
        }
    };

    if let Some((run_queue, reactor)) = enqueue_target {
        // SAFETY: transferring caller's live `(task_refs, total_refs)` pair
        // directly into `run_queue` with zero refcount updates.
        run_queue.enqueue(unsafe { TaskRef::from_raw(ptr) });
        if let Some(reactor) = reactor {
            let _ = reactor.wake();
        }
    } else {
        // SAFETY: task was already queued/running/completed or executor dropped;
        // release the caller's reference.
        unsafe { TaskRef::decrement_ref(ptr) };
    }
}

unsafe fn waker_clone(data: *const ()) -> RawWaker {
    let ptr = NonNull::new(data.cast_mut().cast::<TaskHeader>())
        .expect("invariant: task waker pointer is non-null");
    // SAFETY: `data` came from a live `Waker` or `waker_ref_from_raw`.
    unsafe { TaskRef::increment_ref(ptr) };
    RawWaker::new(data, &TASK_WAKER_VTABLE)
}

unsafe fn waker_wake(data: *const ()) {
    let ptr = NonNull::new(data.cast_mut().cast::<TaskHeader>())
        .expect("invariant: task waker pointer is non-null");
    // SAFETY: `data` owns one live reference count unit, consumed by `wake_owned_raw`.
    unsafe { wake_owned_raw(ptr) };
}

unsafe fn waker_wake_by_ref(data: *const ()) {
    let ptr = NonNull::new(data.cast_mut().cast::<TaskHeader>())
        .expect("invariant: task waker pointer is non-null");
    // SAFETY: `data` is live for the duration of `wake_by_ref`.
    unsafe { wake_by_raw(ptr) };
}

unsafe fn waker_drop(data: *const ()) {
    let ptr = NonNull::new(data.cast_mut().cast::<TaskHeader>())
        .expect("invariant: task waker pointer is non-null");
    // SAFETY: `data` owns one live reference count unit.
    unsafe { TaskRef::decrement_ref(ptr) };
}

#[cfg(test)]
mod tests {
    use crate::executor::AsyncExecutor;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::task::{Poll, Waker};

    #[test]
    fn every_poll_of_a_task_presents_a_will_wake_equal_waker() {
        use std::sync::Mutex;

        const POLLS: usize = 1_000;

        // A task that re-wakes itself each poll and keeps every waker it was
        // handed. The executor drives all polls from one `process_pending_tasks`
        // call because each self-wake re-enqueues the task.
        let executor = AsyncExecutor::new().expect("a fresh AsyncExecutor must build");
        let seen = Arc::new(Mutex::new(Vec::<Waker>::with_capacity(POLLS)));
        let future_seen = Arc::clone(&seen);
        let _handle = executor.spawn(futures::future::poll_fn(move |context| {
            let mut seen = future_seen.lock().expect("waker log must stay available");
            seen.push(context.waker().clone());
            if seen.len() == POLLS {
                Poll::Ready(())
            } else {
                context.waker().wake_by_ref();
                Poll::Pending
            }
        }));

        executor.process_pending_tasks();

        let seen = seen.lock().expect("waker log must stay available");
        assert_eq!(seen.len(), POLLS);
        assert_eq!(executor.stats().tasks_completed, 1);
        assert!(
            seen.iter().all(|waker| waker.will_wake(&seen[0])),
            "a task must present one stable waker identity across polls"
        );
    }

    /// Flags its drop so a test can observe when the task owning it is freed.
    struct DropProbe(Arc<AtomicBool>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            self.0.store(true, Ordering::SeqCst);
        }
    }

    #[test]
    fn dropping_the_executor_frees_a_task_still_in_the_run_queue() {
        // The task sits in the run queue, which holds the task strongly. The
        // task must hold the queue weakly, else queue -> task -> queue keeps
        // both alive after the executor drops.
        let dropped = Arc::new(AtomicBool::new(false));
        let probe = DropProbe(Arc::clone(&dropped));
        let executor = AsyncExecutor::new().expect("a fresh AsyncExecutor must build");
        let _handle = executor.spawn(async move {
            let _probe = probe;
            futures::future::pending::<()>().await;
        });
        assert!(!dropped.load(Ordering::SeqCst));

        drop(executor);

        assert!(
            dropped.load(Ordering::SeqCst),
            "the queued task's future must drop with its executor"
        );
    }

    #[test]
    fn a_pending_task_lives_and_dies_with_its_last_waker() {
        use std::sync::Mutex;

        // After its first poll the task is not queued; only the waker the
        // future stashed keeps it alive. Dropping that waker must free it,
        // which fails if the task owned a waker of itself (task -> waker ->
        // task).
        let dropped = Arc::new(AtomicBool::new(false));
        let probe = DropProbe(Arc::clone(&dropped));
        let stash = Arc::new(Mutex::new(None::<Waker>));
        let future_stash = Arc::clone(&stash);
        let executor = AsyncExecutor::new().expect("a fresh AsyncExecutor must build");
        let _handle = executor.spawn(futures::future::poll_fn(move |context| {
            let _probe = &probe;
            *future_stash
                .lock()
                .expect("waker stash must stay available") = Some(context.waker().clone());
            Poll::<()>::Pending
        }));

        executor.process_pending_tasks();
        assert!(
            !dropped.load(Ordering::SeqCst),
            "a stashed waker keeps the task alive"
        );

        let waker = stash
            .lock()
            .expect("waker stash must stay available")
            .take()
            .expect("the first poll must stash its waker");
        drop(executor);
        waker.wake_by_ref();
        assert!(
            !dropped.load(Ordering::SeqCst),
            "a wake after the executor dropped must neither panic nor free the task"
        );

        drop(waker);

        assert!(
            dropped.load(Ordering::SeqCst),
            "dropping the last waker must free the pending task"
        );
    }
}
