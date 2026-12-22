//! Executor ownership of live async futures.
//!
//! Every handle-bearing future spawned through the hybrid executor is retained,
//! as one strong reference to its own state, from admission until its
//! settlement has published the result, run lifecycle callbacks, and destroyed
//! any caught panic payload. Retention means a future that stores no waker is
//! not destroyed, and reported cancelled, before anyone cancelled it, and that
//! cancellation and shutdown can settle parked work without help from the
//! future's event source.
//!
//! The reference lives in the task's own retention cell beside its registry
//! slot (`registry::retained`), not in a process-wide table: admission
//! publishes it with one store, settlement removes it with one exchange, and
//! neither takes a lock. `cancel_task` mints a waker from the cell through the
//! registry lookup it already makes; shutdown walks every resident cell.
//!
//! [`AsyncTasks`] holds only the admission flag that shutdown closes. A
//! retention published concurrently with closing is ordered against the sweep
//! by a pair of sequentially consistent fences: the registering spawn either
//! sees the flag closed and cancels its own task, or the sweep sees the
//! retention and cancels it; both may, and cancellation is idempotent. Every
//! function here compiles once for every future type: admission is generic
//! only over the scheduler and lease of the task header, and the future state
//! supplies its type-erased table.

use std::{
    ptr::NonNull,
    sync::atomic::{AtomicBool, Ordering, fence},
    task::Waker,
};

use moirai_core::error::{ExecutorError, ExecutorResult};

use super::future_state::AsyncHeader;
use crate::{
    metrics::ExecutorMetrics,
    registry::{CancelOutcome, RetainedCell, RetainedTask, StateLease, TaskRegistry},
    schedule::{WorkSubmit, job::run_caught},
};

#[cfg(test)]
thread_local! {
    /// Close admission on this thread's next publication, between the cell
    /// publish and the fence, to make the spawn-versus-shutdown race
    /// deterministic in tests.
    pub(crate) static CLOSE_AFTER_PUBLISH: core::cell::Cell<bool> =
        const { core::cell::Cell::new(false) };
}

/// Admission state of the executor's live async tasks.
#[derive(Debug, Default)]
pub(crate) struct AsyncTasks {
    closed: AtomicBool,
}

impl AsyncTasks {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Publish a cancel request and wake the task if the executor retains it.
    ///
    /// The poll owner observes the flag at its next poll boundary, so an idle
    /// task is settled without its event source. The wake runs with no lock
    /// held. Returns `None` for an id the registry never issued.
    pub(crate) fn cancel(registry: &TaskRegistry, id: u64) -> Option<CancelOutcome> {
        let (outcome, waker) = registry.request_cancel_retained(id)?;
        if let Some(waker) = waker {
            waker.wake();
        }
        Some(outcome)
    }

    /// Admit a spawned task: publish its retention, if it has one, then
    /// schedule its first poll and count the spawn.
    ///
    /// When shutdown closed admission concurrently with the publication, the
    /// task's cancellation is published before its first admission, exactly
    /// as the sweep would have, so it settles cancelled without being polled.
    /// Admission compiles once for every future type: the task is reached
    /// only through its header and its type-erased table.
    ///
    /// # Errors
    /// Returns `ShuttingDown`, retaining nothing, when admission was already
    /// closed, or the scheduler's error when the first poll is refused; the
    /// retention is then released. Either way the caller drops its unpolled
    /// task; a concurrent shutdown snapshot may briefly hold a waker to it
    /// and settles it cancelled.
    ///
    /// # Safety
    ///
    /// The task is live, has never been admitted, and is the registry task
    /// `id`; `admit` came from its state's `admission`.
    pub(crate) unsafe fn admit<S: WorkSubmit, L: StateLease>(
        &self,
        registry: &TaskRegistry,
        metrics: &ExecutorMetrics,
        id: u64,
        admit: Admit<'_, S, L>,
    ) -> ExecutorResult<()> {
        let Admit { task, header } = admit;
        let retention = header.retention.as_ref();
        if let Some(retention) = retention {
            // SAFETY: `task` embeds this retention, which is published once,
            // here, per this method's contract.
            if unsafe { retention.publish(self, task)? } == Admission::Closing {
                let _ = registry.request_cancel(id);
            }
        }
        // SAFETY: the caller keeps `task` live; `header` is its header.
        if let Err(error) = unsafe { header.schedule(task) } {
            if let Some(retention) = retention {
                retention.release();
            }
            return Err(error);
        }
        metrics.record_task_spawned();
        Ok(())
    }

    /// Close admission and mint a waker for every live task.
    ///
    /// Retentions stay in their cells: only settlement removes them, so
    /// concurrent shutdown callers can each settle the same tasks.
    pub(crate) fn close_and_snapshot(&self, registry: &TaskRegistry) -> Vec<(u64, Waker)> {
        self.closed.store(true, Ordering::Relaxed);
        // Pairs with the fence in `Retention::publish`: either that spawn
        // observes the flag, or this sweep observes its published cell.
        fence(Ordering::SeqCst);
        registry.retained_wakers()
    }

    /// Cancel every live task, then wake each outside every lock.
    ///
    /// Every cancel request is published before the first wake, so a woken
    /// task that settles, and whatever its completion runs, already sees
    /// every other task of the sweep cancelled rather than some still live.
    /// Each wake is contained, so a panicking completion callback cannot skip
    /// the remaining wakes.
    pub(crate) fn shutdown(&self, registry: &TaskRegistry) {
        let mut tasks = self.close_and_snapshot(registry);
        tasks.retain(|&(id, _)| {
            matches!(registry.request_cancel(id), Some(CancelOutcome::Requested))
        });
        for (_, task) in tasks {
            let _ = run_caught(move || task.wake());
        }
    }
}

/// A spawned task's handles for [`AsyncTasks::admit`]: its type-erased table
/// and its header, which holds its retention link.
pub(crate) struct Admit<'a, S, L: StateLease> {
    pub(super) task: RetainedTask,
    pub(super) header: &'a AsyncHeader<S, L>,
}

/// How a retained task's publication ordered against shutdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Admission {
    /// Admission was open after publication: a later sweep sees the task.
    Open,
    /// Shutdown closed admission concurrently; the spawner must publish the
    /// task's cancellation itself before its first admission.
    Closing,
}

/// A task's link to the retention cell beside its registry slot.
pub(super) struct Retention {
    cell: NonNull<RetainedCell>,
    /// Set while the cell owns a reference to this task; cleared by its one
    /// remover, which alone may then touch the cell.
    held: AtomicBool,
}

// SAFETY: the cell is an atomic word in registry storage that outlives every
// held retention; it is reached only under the protocol in `registry::retained`.
unsafe impl Send for Retention {}
// SAFETY: see above; `held` elects the single remover.
unsafe impl Sync for Retention {}

impl Retention {
    /// # Safety
    ///
    /// `cell` is the retention cell of the task's registry slot, as returned
    /// by `TaskRegistry::register_next_retained_task`, and the registry
    /// outlives the task.
    pub(super) const unsafe fn new(cell: NonNull<RetainedCell>) -> Self {
        Self {
            cell,
            held: AtomicBool::new(false),
        }
    }

    /// Retain `task` until its settlement releases it.
    ///
    /// Returns [`Admission::Closing`] when shutdown closed admission
    /// concurrently with this publication: the sweep may not have seen the
    /// task, so the caller publishes its cancellation before the first
    /// admission, exactly as the sweep would have. The spawn then linearizes
    /// before the close, and the task settles cancelled without being polled.
    ///
    /// # Errors
    /// Returns `ShuttingDown`, retaining nothing, when admission was already
    /// closed; the caller still owns its unpolled future.
    ///
    /// # Safety
    ///
    /// `task` is the live task that embeds this retention, and this is the
    /// retention's one publication.
    pub(super) unsafe fn publish(
        &self,
        tasks: &AsyncTasks,
        task: RetainedTask,
    ) -> ExecutorResult<Admission> {
        if tasks.closed.load(Ordering::Acquire) {
            return Err(ExecutorError::ShuttingDown);
        }
        // SAFETY: the caller keeps `task` live. The cell owns this new
        // reference from the publication below.
        unsafe { task.acquire() };
        self.held.store(true, Ordering::Relaxed);
        // SAFETY: the registry slot is fresh, so its cell is empty, and the
        // reference taken above is the cell's to release.
        unsafe { self.cell.as_ref().publish(task) };
        #[cfg(test)]
        if CLOSE_AFTER_PUBLISH.with(core::cell::Cell::take) {
            // Test hook: a shutdown that closes admission in this window, after
            // the publication and before the fence, is the race the
            // `Admission::Closing` branch exists for.
            tasks.closed.store(true, Ordering::Relaxed);
        }
        // Pairs with the fence in `AsyncTasks::close_and_snapshot`: if this
        // load misses the close, the sweep's scan observes the cell.
        fence(Ordering::SeqCst);
        if tasks.closed.load(Ordering::Relaxed) {
            Ok(Admission::Closing)
        } else {
            Ok(Admission::Open)
        }
    }

    /// Release the cell's reference, once, whichever path settles first.
    ///
    /// The reference is released after the cell is cleared, so no lock is
    /// held; every caller holds its own reference, so no destructor runs here.
    pub(super) fn release(&self) {
        if !self.held.swap(false, Ordering::AcqRel) {
            return;
        }
        // SAFETY: `held` was set, so the cell still retains this task and its
        // block cannot retire; only this caller may clear it.
        let taken = unsafe { self.cell.as_ref() }.take();
        if let Some(task) = taken {
            // SAFETY: `take` returned the reference the cell owned.
            unsafe { task.release() };
        }
    }

    /// Whether the cell still owns a reference to this task.
    pub(super) fn is_held(&mut self) -> bool {
        *self.held.get_mut()
    }
}
