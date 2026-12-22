//! Admission of poll jobs: the enqueue obligation and its discharge.
//!
//! Everything here is header code: it reaches the task's future only through
//! the task's type-erased table, to poll it inline or settle it, so it
//! compiles once per scheduler and lease type rather than once per future.

use std::{
    future::Future,
    sync::{Arc, atomic::Ordering},
};

use moirai_core::{
    Priority,
    error::{ExecutorError, ExecutorResult, TaskError},
};

use super::{
    future_state::{AsyncFutureState, AsyncHeader},
    inline_poll::InlinePollDepthGuard,
    phase::{ASYNC_IDLE, ASYNC_NOTIFIED, ASYNC_POLLING, ASYNC_QUEUED},
};
use crate::{
    registry::{OwnedTask, RetainedTask, StateLease},
    schedule::{AsyncTask, WorkSubmit},
};

impl<S, F, L> AsyncFutureState<S, F, L>
where
    S: WorkSubmit,
    F: Future + Send + 'static,
    F::Output: Send + 'static,
    L: StateLease,
{
    /// Spawn-time admission of the first poll; see [`AsyncHeader::schedule`].
    ///
    /// # Errors
    /// Propagates scheduler admission failure.
    #[cfg(test)]
    pub(crate) fn schedule(self: Arc<Self>) -> ExecutorResult<()> {
        // SAFETY: the handle names this live state.
        unsafe { self.header.schedule(Self::retained_task(&self)) }
    }

    /// Wake-path admission; see [`AsyncHeader::schedule_wake`].
    #[inline]
    pub(super) fn schedule_wake(self: &Arc<Self>) {
        // SAFETY: the handle names this live state.
        unsafe { self.header.schedule_wake(Self::retained_task(self)) }
    }
}

impl<S: WorkSubmit, L: StateLease> AsyncHeader<S, L> {
    /// Absorb a wake into the state machine, claiming the enqueue obligation.
    ///
    /// Returns `true` when this caller transitioned `IDLE → QUEUED` and now
    /// owns admitting exactly one poll job (module docs: enqueue obligation).
    /// Every other outcome hands the wake to a transition another party owns:
    /// `POLLING → NOTIFIED` hands it to the current poll owner, and
    /// `QUEUED`/`NOTIFIED` mean a poll is already pending while `COMPLETED`
    /// means no poll can ever run again.
    #[inline]
    fn claim_enqueue(&self) -> bool {
        loop {
            match self.state.load(Ordering::Acquire) {
                ASYNC_IDLE => {
                    if self
                        .state
                        .compare_exchange(
                            ASYNC_IDLE,
                            ASYNC_QUEUED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return true;
                    }
                }
                ASYNC_POLLING => {
                    if self
                        .state
                        .compare_exchange(
                            ASYNC_POLLING,
                            ASYNC_NOTIFIED,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }

    /// Spawn-time admission of the first poll.
    ///
    /// # Errors
    /// Propagates scheduler admission failure (queue saturation or shutdown)
    /// to the spawner. The failed `IDLE → QUEUED` claim is reverted first, so
    /// the returned state is clean: droppable, and retryable by a new spawn
    /// attempt. Besides the wakers minted inside `poll`, the executor's live
    /// task table holds one before first admission; a concurrent shutdown or
    /// cancellation wake through it may observe `QUEUED` (no-op) or the
    /// reverted `IDLE`, which it only claims after publishing cancellation, so
    /// the resulting poll completes the task cancelled without polling it.
    /// Woken-path rescheduling instead goes through [`Self::schedule_wake`],
    /// which never drops the wake on a full queue.
    ///
    /// # Safety
    ///
    /// `task` is the live task this header belongs to.
    pub(super) unsafe fn schedule(&self, task: RetainedTask) -> ExecutorResult<()> {
        if !self.claim_enqueue() {
            return Ok(());
        }
        // SAFETY: forwarded from the caller.
        let admitted = unsafe { self.enqueue(task) };
        if admitted.is_err() {
            // The rejected job never entered a queue, so this caller still
            // owns the QUEUED epoch and no poll can be racing the revert.
            self.revert_queued_to_idle();
        }
        admitted
    }

    /// Wake-path admission: never loses the wake (module docs: enqueue
    /// obligation).
    ///
    /// The claimed `QUEUED` epoch is discharged by exactly one of:
    /// - a successful enqueue (a worker will poll),
    /// - the inline poll below (this thread polls; no queue slot needed), or
    /// - the shutdown completion (no job can ever be admitted or run again, so
    ///   the wake is unfulfillable rather than lost to backpressure, and the
    ///   task ends cancelled).
    ///
    /// On admission rejection the waking thread polls the future itself —
    /// mirroring how `SchedulerScope::flush` runs admission-refused jobs on the
    /// calling lane. This cannot lose the transition because `poll` consumes
    /// the `QUEUED` state directly, and it keeps saturated pools independent of
    /// OS yield latency or a queue that only a gated worker can drain.
    ///
    /// # Safety
    ///
    /// `task` is the live task this header belongs to.
    pub(super) unsafe fn schedule_wake(&self, task: RetainedTask) {
        if !self.claim_enqueue() {
            return;
        }
        // SAFETY: forwarded from the caller.
        match unsafe { self.enqueue(task) } {
            Ok(()) => {}
            Err(ExecutorError::ResourceExhausted(_)) => {
                match InlinePollDepthGuard::try_enter() {
                    Some(_depth_guard) => {
                        // SAFETY: the caller keeps `task` live; the new
                        // reference is consumed by the poll.
                        let task = unsafe {
                            task.acquire();
                            OwnedTask::from_acquired(task)
                        };
                        // Registry diagnostics report the task as running off the
                        // worker pool; `NO_WORKER` is display-only there.
                        task.poll(crate::registry::state::NO_WORKER as usize);
                    }
                    _ => {
                        // SAFETY: this caller owns the rejected QUEUED epoch.
                        unsafe { self.complete_rejected(task, TaskError::ResourceExhausted) };
                    }
                }
            }
            Err(_) => {
                // ShuttingDown: the scheduler admits and runs nothing from
                // here on, so no poll of this task can ever be admitted.
                // Completing it now resolves its waiters and handle; leaving
                // it idle would hold them until the last waker clone drops.
                // SAFETY: this caller owns the rejected QUEUED epoch.
                unsafe { self.complete_rejected(task, TaskError::Cancelled) };
            }
        }
    }

    /// Queue one poll job that owns a new reference to `task`.
    ///
    /// # Safety
    ///
    /// `task` is the live task this header belongs to.
    #[inline]
    unsafe fn enqueue(&self, task: RetainedTask) -> ExecutorResult<()> {
        // SAFETY: the caller keeps `task` live; the new reference moves into
        // the job, which releases it if it is refused or dropped unrun.
        let task = unsafe {
            task.acquire();
            OwnedTask::from_acquired(task)
        };
        enqueue_poll(&self.scheduler, task)
    }

    /// Discharge a wake absorbed after the inline-repoll budget was consumed.
    ///
    /// The current poll owner transfers `NOTIFIED` directly to `QUEUED`, so no
    /// recursive call can grow the waking thread's stack. Persistent admission
    /// saturation becomes an explicit task failure; the wake is never silently
    /// dropped and the caller can distinguish resource exhaustion from output.
    ///
    /// # Safety
    ///
    /// `task` is the live task this header belongs to.
    pub(super) unsafe fn reschedule_notified(&self, task: RetainedTask) {
        if self
            .state
            .compare_exchange(
                ASYNC_NOTIFIED,
                ASYNC_QUEUED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            return;
        }

        // SAFETY: forwarded from the caller.
        match unsafe { self.enqueue(task) } {
            Ok(()) => {}
            Err(ExecutorError::ResourceExhausted(_)) => {
                // SAFETY: this caller owns the rejected QUEUED epoch.
                unsafe { self.complete_rejected(task, TaskError::ResourceExhausted) };
            }
            Err(_) => {
                // SAFETY: this caller owns the rejected QUEUED epoch.
                unsafe { self.complete_rejected(task, TaskError::Cancelled) };
            }
        }
    }

    /// Settle a rejected `QUEUED` epoch without polling its future:
    /// `Cancelled` completes it cancelled, `ResourceExhausted` failed.
    ///
    /// The caller exclusively owns this epoch: it either won `IDLE → QUEUED`
    /// or transferred `NOTIFIED → QUEUED`, and `enqueue` returned the job rather
    /// than admitting it. Concurrent wakers cannot leave `QUEUED`, and no poll
    /// job exists, so this owner may drop and publish completion exactly once.
    ///
    /// # Safety
    ///
    /// `task` is the live task this header belongs to, and the caller owns
    /// its rejected `QUEUED` epoch.
    unsafe fn complete_rejected(&self, task: RetainedTask, error: TaskError) {
        debug_assert_eq!(self.state.load(Ordering::Acquire), ASYNC_QUEUED);
        // SAFETY: forwarded from the caller.
        unsafe { task.complete(error) };
    }

    #[inline]
    fn revert_queued_to_idle(&self) {
        self.state.store(ASYNC_IDLE, Ordering::Release);
    }
}

/// Queue one poll of `task`; a refused job releases its reference.
///
/// Every future type queues this one job type, which reaches the task's poll
/// through its type-erased table, so the scheduler's job code compiles once
/// per scheduler rather than once per future.
fn enqueue_poll<S: WorkSubmit>(scheduler: &S, task: OwnedTask) -> ExecutorResult<()> {
    scheduler.schedule::<AsyncTask, _>(Priority::Normal, None, move |worker_id| {
        task.poll(worker_id);
    })
}
