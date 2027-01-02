use crate::executor::task::TypedTaskRef;
use moirai_core::TaskId;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

/// A handle to an async task that can be awaited.
pub struct AsyncHandle<T> {
    pub(super) task_id: TaskId,
    pub(super) task: TypedTaskRef<T>,
}

impl<T> AsyncHandle<T> {
    /// Return the executor-assigned task identifier.
    #[must_use]
    pub fn id(&self) -> TaskId {
        self.task_id
    }
}

impl<T> Future for AsyncHandle<T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let result_slot = self.task.result_slot();
        if let Some(value) = result_slot.try_take_ready() {
            return Poll::Ready(value);
        }
        if result_slot.is_aborted() {
            panic!("spawned async task terminated before producing a result");
        }

        // SAFETY: `poll` holds `Pin<&mut Self>`, and the handle is the slot's only
        // consumer (the executor side only completes), so no other registration
        // can run.
        unsafe { result_slot.register_waker(cx.waker()) };

        // Re-check is mandatory, not defensive: a `complete` or `abort` that
        // raced in on the slot's PENDING->WRITING path does not wake (no waker
        // was registered when it ran), so this second check closes the
        // lost-wakeup window. See the `result_slot` module docs.
        if let Some(value) = result_slot.try_take_ready() {
            return Poll::Ready(value);
        }
        if result_slot.is_aborted() {
            panic!("spawned async task terminated before producing a result");
        }
        Poll::Pending
    }
}

impl<T> Drop for AsyncHandle<T> {
    /// Release a parked waker, so an abandoned handle no longer keeps its
    /// task's waker alive until the executor completes the work, and the
    /// completion does not wake it. Dropping does not cancel the task.
    fn drop(&mut self) {
        // SAFETY: `drop` has `&mut self`, and the handle is the slot's only
        // consumer, so no registration can run concurrently.
        let waker = unsafe { self.task.result_slot().take_waker() };
        // Removal published the emptied slot before returning, so the waker's
        // destructor may run arbitrary code, including completing this slot.
        drop(waker);
    }
}
