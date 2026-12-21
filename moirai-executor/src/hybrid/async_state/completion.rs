//! Completion paths: consuming the lifecycle token, dropping the future once,
//! and publishing the task result.
//!
//! Every path settles in the same order: drop the future under an unwind
//! guard, mark the phase completed, consume the lifecycle token into a
//! notification receipt, record metrics, publish the result handle, run the
//! receipt's waiter notification, destroy any caught panic payload, and only
//! then release executor retention. A destructor panic reports
//! `TaskError::Panicked`; a waiter panic resumes after settlement, where the
//! scheduler boundary contains it. A handle that resolves to any error other
//! than `TaskError::Cancelled` consumes the token as failed, so the registry
//! publishes `TaskStatus::Failed` with the completion.

use std::{
    future::Future,
    panic::{AssertUnwindSafe, catch_unwind},
    ptr,
    sync::atomic::Ordering,
};

use moirai_core::{error::TaskError, task::TaskResultSender};

use super::{
    future_state::AsyncFutureState,
    lifecycle::AsyncLifecycle,
    phase::{ASYNC_COMPLETED, ASYNC_QUEUED},
};
use crate::{
    hybrid::result::{
        PanicPayload, drop_after_settlement, drop_payload, publish_result, resume_callback,
    },
    registry::{StateLease, TaskCompletion},
    schedule::WorkSubmit,
};

impl<S, F, L> AsyncFutureState<S, F, L>
where
    S: WorkSubmit,
    F: Future + Send + 'static,
    F::Output: Send + 'static,
    L: StateLease,
{
    /// Consume the lifecycle token, registered or running, as cancelled.
    fn cancel_lifecycle(&self) -> Option<TaskCompletion> {
        // SAFETY: only the poll owner or the rejected-queue completion owner
        // calls this method. Their POLLING/QUEUED states exclude every other
        // accessor, so lifecycle mutation is single-threaded.
        let lifecycle = unsafe { &mut *self.lifecycle.get() };
        match std::mem::replace(lifecycle, AsyncLifecycle::Completed) {
            AsyncLifecycle::Registered(token) => Some(token.cancel()),
            AsyncLifecycle::Running(token) => Some(token.cancel()),
            AsyncLifecycle::Completed => None,
        }
    }

    /// Consume the lifecycle token as settled with a result.
    ///
    /// `failed` is true when the handle resolves to an error other than
    /// `TaskError::Cancelled` (a poll or destructor panic, or typed resource
    /// exhaustion); the registry publishes that outcome with the completion.
    /// A token still registered (settled before its first poll) records that
    /// its body never started: cancelled, or failed when `failed` is set.
    fn complete_lifecycle(&self, failed: bool) -> Option<TaskCompletion> {
        // SAFETY: only the poll owner or the rejected-queue completion owner
        // calls this method. Their POLLING/QUEUED states exclude every other
        // accessor, so lifecycle mutation is single-threaded.
        let lifecycle = unsafe { &mut *self.lifecycle.get() };
        match std::mem::replace(lifecycle, AsyncLifecycle::Completed) {
            AsyncLifecycle::Registered(token) => Some(token.settle_unstarted(failed)),
            AsyncLifecycle::Running(token) => Some(token.finish(failed)),
            AsyncLifecycle::Completed => None,
        }
    }

    fn drop_future(&self) -> Option<PanicPayload> {
        // SAFETY: only the poll owner or the rejected-queue completion owner
        // calls this method while shared references exist. Their
        // POLLING/QUEUED states exclude every other accessor. `Drop` reaches the
        // same flag only after the final `Arc` is gone and has exclusive access.
        // The poll hot path does not read this flag; `state` is the authoritative
        // polling permission and guarantees initialized future storage.
        let future_present = unsafe { &mut *self.future_present.get() };
        if !*future_present {
            return None;
        }
        *future_present = false;
        catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the caller owns poll or rejected-queue completion
            // permission. The flag was cleared first, so the initialized
            // future is dropped once even if its destructor unwinds.
            unsafe { ptr::drop_in_place((*self.future.get()).as_mut_ptr()) };
        }))
        .err()
    }

    fn take_result_sender(&self) -> Option<TaskResultSender<F::Output>> {
        // SAFETY: result publication is reached only by the poll owner or the
        // rejected-queue completion owner. Their POLLING/QUEUED states exclude
        // every other accessor. `Drop` does not read this cell.
        unsafe { (&mut *self.result_sender.get()).take() }
    }

    /// Drop the future and close the phase; return a destructor panic.
    #[inline]
    fn store_completed(&self) -> Option<PanicPayload> {
        let future_drop_panic = self.drop_future();
        self.state.store(ASYNC_COMPLETED, Ordering::Release);
        future_drop_panic
    }

    #[inline]
    fn finish_result(
        &self,
        result: Result<F::Output, TaskError>,
        completion: Option<TaskCompletion>,
    ) -> Option<PanicPayload> {
        publish_result(self.take_result_sender(), result, completion)
    }

    /// Release executor retention after publication, callbacks, and cleanup,
    /// then resume a contained callback panic.
    fn finish_settlement(&self, callback_panic: Option<PanicPayload>) {
        if let Some(retention) = self.retention.as_ref() {
            retention.release();
        }
        resume_callback(callback_panic);
    }

    /// Publish `Panicked` for a task whose future panicked while being
    /// destroyed, and destroy that payload.
    ///
    /// Returns the contained callback panic instead of resuming it: the
    /// caller destroys whatever else it still holds (a displaced output or a
    /// poll payload), then calls [`Self::finish_settlement`]. Every payload is
    /// therefore destroyed inside the scheduler's guard and before retention
    /// is released, never during a resumed callback unwind.
    #[must_use = "pass the callback panic to finish_settlement after disposal"]
    fn publish_destruction_panic(&self, destruction_panic: PanicPayload) -> Option<PanicPayload> {
        let completion = self.complete_lifecycle(true);
        self.metrics.record_task_failed();
        let callback_panic = self.finish_result(Err(TaskError::Panicked), completion);
        drop_payload(destruction_panic);
        callback_panic
    }

    pub(super) fn complete_with_result(&self, result: Result<F::Output, TaskError>) {
        if let Some(destruction_panic) = self.store_completed() {
            // The displaced output is destroyed after the error is published
            // and before retention is released.
            let callback_panic = self.publish_destruction_panic(destruction_panic);
            drop_after_settlement(result);
            self.finish_settlement(callback_panic);
            return;
        }
        let completion = self.complete_lifecycle(result.is_err());
        if result.is_ok() {
            let execution_time = completion
                .as_ref()
                .map_or(core::time::Duration::ZERO, TaskCompletion::duration);
            self.metrics.record_task_completed(execution_time);
        } else {
            self.metrics.record_task_failed();
        }
        let callback_panic = self.finish_result(result, completion);
        self.finish_settlement(callback_panic);
    }

    #[inline]
    pub(super) fn complete_failed(&self, error: TaskError) {
        self.complete_with_result(Err(error));
    }

    /// Settle a poll panic; its payload is destroyed only after settlement.
    pub(super) fn complete_panicked(&self, poll_panic: PanicPayload) {
        let callback_panic = match self.store_completed() {
            Some(destruction_panic) => self.publish_destruction_panic(destruction_panic),
            None => {
                let completion = self.complete_lifecycle(true);
                self.metrics.record_task_failed();
                self.finish_result(Err(TaskError::Panicked), completion)
            }
        };
        // Destroy the poll payload before retention is released and before a
        // callback panic resumes, so its destructor never runs mid-unwind.
        drop_payload(poll_panic);
        self.finish_settlement(callback_panic);
    }

    /// Complete the task as cancelled: its future is dropped unfinished, the
    /// lifecycle records `cancelled`, and the handle resolves to
    /// `TaskError::Cancelled`, unless the future's destructor panics, which
    /// reports `TaskError::Panicked` and records the task failed.
    ///
    /// The caller is the poll owner, which observed a cancel request at a poll
    /// boundary, or the rejected-queue completion owner of a `QUEUED` epoch
    /// that scheduler shutdown refused.
    pub(super) fn complete_cancelled(&self) {
        if let Some(destruction_panic) = self.store_completed() {
            let callback_panic = self.publish_destruction_panic(destruction_panic);
            self.finish_settlement(callback_panic);
            return;
        }
        let completion = self.cancel_lifecycle();
        // Record before publishing the result so a joiner observes the
        // cancelled counter as soon as the handle resolves.
        self.metrics.record_task_cancelled();
        let callback_panic = self.finish_result(Err(TaskError::Cancelled), completion);
        self.finish_settlement(callback_panic);
    }

    /// Complete a rejected `QUEUED` epoch without polling its future.
    ///
    /// The caller exclusively owns this epoch: it either won `IDLE → QUEUED`
    /// or transferred `NOTIFIED → QUEUED`, and `enqueue` returned the job rather
    /// than admitting it. Concurrent wakers cannot leave `QUEUED`, and no poll
    /// job exists, so this owner may drop and publish completion exactly once.
    pub(super) fn complete_resource_exhausted(&self) {
        debug_assert_eq!(self.state.load(Ordering::Acquire), ASYNC_QUEUED);
        self.complete_failed(TaskError::ResourceExhausted);
    }
}
