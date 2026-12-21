//! The shared future cells and the atomic phase that serializes access to them.

use std::{
    cell::UnsafeCell,
    future::Future,
    mem::MaybeUninit,
    ptr,
    sync::{Arc, atomic::AtomicU8},
    task::Waker,
};

use moirai_core::{error::ExecutorResult, task::TaskResultSender};

use super::{
    lifecycle::AsyncLifecycle,
    phase::{ASYNC_COMPLETED, ASYNC_IDLE},
    tasks::{AsyncTasks, Registration},
};
use crate::{
    metrics::ExecutorMetrics,
    registry::{OwnedStateLease, StateLease, TaskLifecycleToken},
    schedule::WorkSubmit,
};

pub(crate) struct AsyncFutureState<S, F, L = OwnedStateLease>
where
    F: Future,
    L: StateLease,
{
    pub(super) lifecycle: UnsafeCell<AsyncLifecycle<L>>,
    pub(super) future: UnsafeCell<MaybeUninit<F>>,
    pub(super) result_sender: UnsafeCell<Option<TaskResultSender<F::Output>>>,
    pub(super) metrics: Arc<ExecutorMetrics>,
    pub(super) state: AtomicU8,
    pub(super) future_present: UnsafeCell<bool>,
    /// Link to the executor table that retains this task between polls;
    /// `None` for detached futures, which only their wakers keep alive.
    pub(super) registration: Option<Registration>,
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
    pub(crate) fn new(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
    ) -> Arc<Self> {
        Self::new_inner(scheduler, future, lifecycle, result_sender, metrics, None)
    }

    /// Create a task retained by `tasks` until its settlement completes.
    ///
    /// # Errors
    /// Returns `ShuttingDown` when shutdown already closed the table; the
    /// unpolled future is dropped and its lifecycle records cancellation.
    pub(crate) fn new_tracked(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
        tasks: &Arc<AsyncTasks>,
        id: u64,
    ) -> ExecutorResult<Arc<Self>> {
        let state = Self::new_inner(
            scheduler,
            future,
            lifecycle,
            result_sender,
            metrics,
            Some(Registration::new(tasks, id)),
        );
        tasks.register(id, Waker::from(Arc::clone(&state)))?;
        Ok(state)
    }

    /// Release executor retention of a task whose first admission failed.
    pub(crate) fn untrack(&self) {
        if let Some(registration) = self.registration.as_ref() {
            registration.remove();
        }
    }

    fn new_inner(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
        registration: Option<Registration>,
    ) -> Arc<Self> {
        Arc::new(Self {
            lifecycle: UnsafeCell::new(AsyncLifecycle::Registered(lifecycle)),
            future: UnsafeCell::new(MaybeUninit::new(future)),
            result_sender: UnsafeCell::new(result_sender),
            metrics,
            state: AtomicU8::new(ASYNC_IDLE),
            future_present: UnsafeCell::new(true),
            registration,
            scheduler,
        })
    }
}

impl<S, F, L> Drop for AsyncFutureState<S, F, L>
where
    F: Future,
    L: StateLease,
{
    fn drop(&mut self) {
        // Settlement removes a completed task's entry. An unsettled task
        // reaches here only when its admission was refused or the executor
        // table is gone; removal is then a no-op or releases a stale entry.
        if *self.state.get_mut() != ASYNC_COMPLETED
            && let Some(registration) = self.registration.as_ref()
        {
            registration.remove();
        }
        if *self.future_present.get_mut() {
            // SAFETY: `Drop` has exclusive access to the state because the last
            // `Arc` reference is being destroyed.
            unsafe {
                ptr::drop_in_place((*self.future.get()).as_mut_ptr());
            }
        }
    }
}
