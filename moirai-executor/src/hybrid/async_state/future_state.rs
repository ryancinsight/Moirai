//! The shared future cells and the atomic phase that serializes access to them.

use std::{
    cell::UnsafeCell,
    future::Future,
    mem::MaybeUninit,
    ptr,
    sync::{Arc, atomic::AtomicU8},
};

use moirai_core::task::TaskResultSender;

use super::{
    cancel::AsyncCancelWakers,
    lifecycle::AsyncLifecycle,
    phase::{ASYNC_COMPLETED, ASYNC_IDLE},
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
    pub(super) cancel_registration: Option<(u64, Arc<AsyncCancelWakers>)>,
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

    pub(crate) fn new_cancellable(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
        cancel_registration: (u64, Arc<AsyncCancelWakers>),
    ) -> Arc<Self> {
        Self::new_inner(
            scheduler,
            future,
            lifecycle,
            result_sender,
            metrics,
            Some(cancel_registration),
        )
    }

    fn new_inner(
        scheduler: S,
        future: F,
        lifecycle: TaskLifecycleToken<L>,
        result_sender: Option<TaskResultSender<F::Output>>,
        metrics: Arc<ExecutorMetrics>,
        cancel_registration: Option<(u64, Arc<AsyncCancelWakers>)>,
    ) -> Arc<Self> {
        Arc::new(Self {
            lifecycle: UnsafeCell::new(AsyncLifecycle::Registered(lifecycle)),
            future: UnsafeCell::new(MaybeUninit::new(future)),
            result_sender: UnsafeCell::new(result_sender),
            metrics,
            state: AtomicU8::new(ASYNC_IDLE),
            future_present: UnsafeCell::new(true),
            cancel_registration,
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
        if *self.state.get_mut() != ASYNC_COMPLETED
            && let Some((task_id, registry)) = self.cancel_registration.as_ref()
        {
            registry.remove(*task_id);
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
