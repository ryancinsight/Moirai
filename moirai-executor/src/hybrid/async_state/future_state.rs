//! The shared future cells and the atomic phase that serializes access to them.
//!
//! A task's state splits in two. [`AsyncHeader`] holds everything that does
//! not depend on the future's type: the phase word, the lifecycle token,
//! metrics, retention, and the scheduler handle. The phase transitions, wake
//! and enqueue bookkeeping, and the settlement steps that touch neither the
//! future nor its output are methods on the header, so they compile once per
//! scheduler and lease type. [`AsyncFutureState`] adds the future, its result
//! sender, and the type-erased table through which header code reaches them.

use std::{
    cell::UnsafeCell,
    future::Future,
    mem::{MaybeUninit, offset_of},
    ptr::{self, NonNull},
    sync::{Arc, atomic::AtomicU8},
    task::Waker,
};

use moirai_core::{error::TaskError, task::TaskResultSender};

use super::{
    lifecycle::AsyncLifecycle,
    phase::ASYNC_IDLE,
    tasks::{Admit, Retention},
};
use crate::{
    metrics::ExecutorMetrics,
    registry::{
        OwnedStateLease, RetainHeader, RetainVTable, RetainedCell, RetainedTask, StateLease,
        TaskLifecycleToken,
    },
    schedule::WorkSubmit,
};

pub(crate) struct AsyncFutureState<S, F, L = OwnedStateLease>
where
    F: Future,
    L: StateLease,
{
    pub(super) future: UnsafeCell<MaybeUninit<F>>,
    pub(super) result_sender: UnsafeCell<Option<TaskResultSender<F::Output>>>,
    /// Type-erased table through which the executor's retention cell, poll
    /// jobs, and header code reach this task; the cell stores this field's
    /// address.
    retain_header: RetainHeader,
    // Must remain last: it owns the scheduler handle, and production lifecycle
    // leases borrow storage retained by the scheduler, so every lease must
    // retire before scheduler destruction.
    pub(super) header: AsyncHeader<S, L>,
}

/// The part of a task's state that does not depend on its future's type.
pub(crate) struct AsyncHeader<S, L: StateLease> {
    pub(super) lifecycle: UnsafeCell<AsyncLifecycle<L>>,
    pub(super) metrics: Arc<ExecutorMetrics>,
    pub(super) state: AtomicU8,
    /// Whether the future cell still holds the future; beside `state` so the
    /// two bytes share padding.
    pub(super) future_present: UnsafeCell<bool>,
    /// Link to the retention cell that keeps this task alive between polls;
    /// `None` for detached futures, which only their wakers keep alive.
    pub(super) retention: Option<Retention>,
    // Must remain last: production lifecycle leases borrow storage retained by
    // the scheduler, so every lease must retire before scheduler destruction.
    pub(super) scheduler: S,
}

// SAFETY: `state` serializes all future polling. Wakers may schedule work
// concurrently, but they only mutate atomics and never touch the future cell.
// The future cell is dropped either by the unique polling thread after Ready or
// panic, or by `Drop` after the last `Arc` reference is gone. The scheduler `S`
// is itself `Send + Sync`, so sharing it across wakers is sound.
unsafe impl<S, F, L> Send for AsyncFutureState<S, F, L>
where
    S: Send + Sync,
    F: Future + Send,
    F::Output: Send,
    L: StateLease,
{
}

// SAFETY: see the `Send` impl. Shared references are used only for atomic
// scheduling, metrics, and fields guarded by the single poll owner selected by
// the async state machine.
unsafe impl<S, F, L> Sync for AsyncFutureState<S, F, L>
where
    S: Send + Sync,
    F: Future + Send,
    F::Output: Send,
    L: StateLease,
{
}

impl<S, F, L> AsyncFutureState<S, F, L>
where
    S: WorkSubmit,
    F: Future + Send + 'static,
    F::Output: Send + 'static,
    L: StateLease,
{
    #[cfg(test)]
    pub(crate) fn new(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
    ) -> Arc<Self> {
        Self::new_inner(scheduler, future, lifecycle, result_sender, metrics, None)
    }

    /// Create a task that the executor retains, once admitted, until its
    /// settlement completes; `cell` is `None` for a detached task, which only
    /// its wakers keep alive.
    ///
    /// Admission ([`AsyncTasks::admit`](super::tasks::AsyncTasks::admit))
    /// publishes the retention and schedules the first poll through
    /// [`Self::admission`].
    ///
    /// # Safety
    ///
    /// `cell` is the retention cell returned with `lifecycle` by
    /// `TaskRegistry::register_next_retained_task`, and that registry outlives
    /// the task: `scheduler` keeps it alive, as for the lifecycle lease.
    pub(crate) unsafe fn with_retention(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
        cell: Option<NonNull<RetainedCell>>,
    ) -> Arc<Self> {
        // SAFETY: forwarded from this method's caller contract.
        let retention = cell.map(|cell| unsafe { Retention::new(cell) });
        Self::new_inner(
            scheduler,
            future,
            lifecycle,
            result_sender,
            metrics,
            retention,
        )
    }

    /// The handles through which
    /// [`AsyncTasks::admit`](super::tasks::AsyncTasks::admit) admits this
    /// task; valid while `state` is borrowed.
    pub(crate) fn admission(state: &Arc<Self>) -> Admit<'_, S, L> {
        Admit {
            task: Self::retained_task(state),
            header: &state.header,
        }
    }

    /// The type-erased table of this future state type.
    const RETAIN_VTABLE: &'static RetainVTable = &RetainVTable {
        acquire: Self::acquire_retained,
        release: Self::release_retained,
        waker: Self::retained_waker,
        poll: Self::poll_retained,
        complete: Self::complete_retained,
    };

    /// The type-erased handle of `state`: the address of its table field.
    pub(super) fn retained_task(state: &Arc<Self>) -> RetainedTask {
        // `&raw const` projects the field from the `Arc`'s raw pointer without
        // creating a reference, so the address keeps the provenance of the
        // whole allocation and `task_of` can recover the state from it.
        // SAFETY: `Arc::as_ptr` points at the live state; the projection reads
        // nothing.
        let header = unsafe { &raw const (*Arc::as_ptr(state)).retain_header };
        // SAFETY: a field of a live allocation is non-null.
        let header = unsafe { NonNull::new_unchecked(header.cast_mut()) };
        // SAFETY: `header` is this state's table field, with whole-allocation
        // provenance, and `RETAIN_VTABLE` recovers exactly this type from it.
        unsafe { RetainedTask::from_header(header) }
    }

    /// Recover the `Arc` data pointer from a retention handle of this type.
    ///
    /// # Safety
    ///
    /// `task` came from [`Self::retained_task`] on a live state.
    unsafe fn task_of(task: RetainedTask) -> *const Self {
        // SAFETY: the header lies `offset_of!` bytes into the same allocation.
        unsafe {
            task.header()
                .as_ptr()
                .byte_sub(offset_of!(Self, retain_header))
                .cast::<Self>()
        }
    }

    unsafe fn acquire_retained(task: RetainedTask) {
        // SAFETY: the caller keeps the state live; its pointer is the `Arc`
        // data pointer.
        unsafe { Arc::increment_strong_count(Self::task_of(task)) };
    }

    unsafe fn release_retained(task: RetainedTask) {
        // SAFETY: the caller owns the strong reference released here.
        unsafe { Arc::decrement_strong_count(Self::task_of(task)) };
    }

    unsafe fn retained_waker(task: RetainedTask) -> Waker {
        // SAFETY: the caller keeps the state live; the new strong reference is
        // moved into the returned waker. Neither step runs user code.
        unsafe {
            let state = Self::task_of(task);
            Arc::increment_strong_count(state);
            Waker::from(Arc::from_raw(state))
        }
    }

    unsafe fn poll_retained(task: RetainedTask, worker_id: usize) {
        // SAFETY: the caller transfers the strong reference its poll job
        // owned; it drops here once the poll returns, as the job's `Arc` did.
        let state = unsafe { Arc::from_raw(Self::task_of(task)) };
        state.poll(worker_id);
    }

    unsafe fn complete_retained(task: RetainedTask, error: TaskError) {
        // SAFETY: the caller keeps the state live and owns its rejected
        // `QUEUED` epoch, per `RetainVTable::complete`.
        let state = unsafe { &*Self::task_of(task) };
        match error {
            TaskError::Cancelled => state.complete_cancelled(),
            error => state.complete_failed(error),
        }
    }

    fn new_inner(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
        retention: Option<Retention>,
    ) -> Arc<Self> {
        Arc::new(Self {
            future: UnsafeCell::new(MaybeUninit::new(future)),
            result_sender: UnsafeCell::new(result_sender),
            retain_header: Self::RETAIN_VTABLE,
            header: AsyncHeader {
                lifecycle: UnsafeCell::new(AsyncLifecycle::Registered(lifecycle)),
                metrics,
                state: AtomicU8::new(ASYNC_IDLE),
                future_present: UnsafeCell::new(true),
                retention,
                scheduler,
            },
        })
    }
}

impl<S, F, L> Drop for AsyncFutureState<S, F, L>
where
    F: Future,
    L: StateLease,
{
    fn drop(&mut self) {
        // A held retention owns a strong reference, so the last one cannot be
        // dropped before settlement or a failed admission releases it.
        debug_assert!(
            self.header
                .retention
                .as_mut()
                .is_none_or(|retention| !retention.is_held()),
            "a retained task is released before its last reference drops"
        );
        // An unsettled lifecycle token retires right after the future and
        // before the result sender, as when it was the state's first field,
        // even if the future's destructor unwinds.
        let header = &mut self.header;
        let _lifecycle = RetireLifecycle(header.lifecycle.get_mut());
        if *header.future_present.get_mut() {
            // SAFETY: `Drop` has exclusive access to the state because the last
            // `Arc` reference is being destroyed.
            unsafe {
                ptr::drop_in_place((*self.future.get()).as_mut_ptr());
            }
        }
    }
}

/// Retires a lifecycle token still held when it goes out of scope.
struct RetireLifecycle<'a, L: StateLease>(&'a mut AsyncLifecycle<L>);

impl<L: StateLease> Drop for RetireLifecycle<'_, L> {
    fn drop(&mut self) {
        drop(std::mem::replace(self.0, AsyncLifecycle::Completed));
    }
}
