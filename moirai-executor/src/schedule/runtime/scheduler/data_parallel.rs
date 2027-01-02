//! Indexed data-parallel fan-out for `ThreadScheduler`.
//!
//! Implements the [`DataParallel`](crate::schedule::DataParallel) seam role:
//! `for_each_indexed` and `map_reduce_indexed` schedule at most one erased job
//! per worker (not one per item), keeping the item closure statically typed and
//! shared by reference across chunks. Separated from core scheduling
//! (submission, scope, lifecycle) per the single-responsibility principle — this
//! module owns the indexed data-parallel concern.
//!
//! ## Queue-full resilience
//!
//! When the per-worker admission queue is full (`ResourceExhausted`), a rejected
//! job is dropped by the scheduler before returning the error. Dropping the job
//! fires its borrowing `ScopedTaskCompletion` token, correctly decrementing
//! the stack-owned scope's pending-task counter. The *work* inside the job was
//! never executed, however. Both `for_each_indexed` and `map_reduce_indexed`
//! detect this case and execute the rejected chunk inline on the caller thread
//! before continuing the scheduling loop. Inline execution uses the same panic
//! boundary as worker execution, and [`ThreadScheduler::admission_caller_runs`]
//! exposes each backpressure event. The result is identical to parallel
//! execution (every item is visited exactly once) without per-call completion
//! state allocation.

use std::{
    ops::Range,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::atomic::Ordering,
};

use moirai_core::{
    Priority,
    error::{ExecutorError, ExecutorResult},
};

use super::super::super::{class::WorkClass, job::ScheduledJob, reduce::ReduceSlots};
use super::super::scope_state::{SchedulerScopeState, ScopedTaskCompletion};
use super::super::types::{
    IndexedRegionGuard, ThreadScheduler, get_current_worker_id, is_in_indexed_region,
};
use super::super::worker::{indexed_chunk_bounds, indexed_chunk_count, map_reduce_range};

/// What an indexed fan-out does when the scheduler is shutting down before any
/// item ran.
#[derive(Clone, Copy, PartialEq, Eq)]
enum OnShutdown {
    /// Report [`ExecutorError::ShuttingDown`], so the caller can decide; nothing
    /// ran, so the caller may re-run the work itself.
    Report,
    /// Run the whole index domain on the calling lane and report its outcome.
    RunInline,
}

/// Whether a refused chunk admission is recovered by running the chunk on the
/// submitting lane.
///
/// A full queue is always recoverable. A shutdown refusal is recoverable only
/// after an earlier chunk was admitted: that chunk may already have run, so
/// reporting `ShuttingDown` would tell the caller nothing ran and invite a full
/// re-run that applies the item closure twice. Refusal of the first chunk
/// leaves nothing admitted, and `ShuttingDown` is then accurate, unless the
/// caller asked for the work to run inline instead.
fn refusal_runs_inline(error: &ExecutorError, chunk_index: usize, on_shutdown: OnShutdown) -> bool {
    match error {
        ExecutorError::ResourceExhausted(_) => true,
        ExecutorError::ShuttingDown => chunk_index > 1 || on_shutdown == OnShutdown::RunInline,
        _ => false,
    }
}

/// Returns `true` when an indexed fan-out has no second runnable CPU lane
/// (a single-worker pool on a single-core process), so submitting a second
/// chunk would only contend on the calling thread's core with wake/join
/// overhead instead of running in parallel.
#[inline]
fn run_indexed_inline(worker_count: usize) -> bool {
    worker_count <= 1 && moirai_core::executor::logical_parallelism() <= 1
}

fn execute_catching_panic<T>(operation: impl FnOnce() -> T) -> ExecutorResult<T> {
    catch_unwind(AssertUnwindSafe(operation))
        .map_err(|_| ExecutorError::SpawnFailed(moirai_core::error::TaskError::Panicked))
}

impl<const BLOCKING_QUEUE_CAPACITY: usize, const SPIN_LIMIT: usize>
    ThreadScheduler<BLOCKING_QUEUE_CAPACITY, SPIN_LIMIT>
{
    /// Run an indexed scoped fan-out with worker-sized scheduler chunks.
    ///
    /// This path is for data-parallel work where the caller needs completion,
    /// not one task handle per logical item. It schedules at most one erased
    /// scheduler job per worker, while the item closure remains statically
    /// typed and shared by reference across chunks. A scheduler worker calling
    /// this method participates in queued work while waiting, so nested indexed
    /// fan-out remains work-conserving under pool saturation.
    pub fn for_each_indexed<C, F>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        task: F,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: Fn(usize) + Send + Sync,
    {
        self.for_each_indexed_with::<C, F>(priority, locality_hint, count, task, OnShutdown::Report)
    }

    /// [`for_each_indexed`](Self::for_each_indexed), except that a scheduler
    /// that is shutting down runs the work on the calling lane instead of
    /// reporting [`ExecutorError::ShuttingDown`].
    ///
    /// This is the form for synchronous callers that need the work done either
    /// way: refusal is only possible before any item ran, so running the whole
    /// domain here visits every index exactly once.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::SpawnFailed`] when `task` panicked on any lane.
    pub fn for_each_indexed_or_inline<C, F>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        task: F,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: Fn(usize) + Send + Sync,
    {
        self.for_each_indexed_with::<C, F>(
            priority,
            locality_hint,
            count,
            task,
            OnShutdown::RunInline,
        )
    }

    fn for_each_indexed_with<C, F>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        task: F,
        on_shutdown: OnShutdown,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: Fn(usize) + Send + Sync,
    {
        // The per-index loop stays generic, so `task` inlines into it; the
        // chunk orchestration below takes it as one `dyn` call per chunk and is
        // generated once per work class instead of once per closure.
        let run = |range: Range<usize>| {
            for index in range {
                task(index);
            }
        };
        self.for_each_indexed_ranges::<C>(priority, locality_hint, count, &run, on_shutdown)
    }

    /// Chunk orchestration for [`Self::for_each_indexed_with`], over a range
    /// callback erased to `dyn`.
    fn for_each_indexed_ranges<C>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        run: &(dyn Fn(Range<usize>) + Sync),
        on_shutdown: OnShutdown,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
    {
        let shutting_down = self.inner.shutdown.load(Ordering::Acquire);
        if shutting_down && on_shutdown == OnShutdown::Report {
            return Err(ExecutorError::ShuttingDown);
        }

        if count == 0 {
            return Ok(());
        }

        // A worker already contributes one lane of outer parallelism. Flatten
        // nested indexed regions on that lane: recursively stealing unrelated
        // outer jobs grows the worker stack with every nested tensor reduction.
        // A shutting-down scheduler that was asked to run inline does the same.
        if shutting_down
            || self.worker_count() <= 1
            || get_current_worker_id().is_some()
            || is_in_indexed_region()
        {
            return execute_catching_panic(|| run(0..count));
        }

        let worker_count = self.worker_count();
        if run_indexed_inline(worker_count) {
            return execute_catching_panic(|| {
                let _region = IndexedRegionGuard::enter();
                run(0..count);
            });
        }
        let chunk_count = indexed_chunk_count(count, worker_count);
        let (_, caller_end) = indexed_chunk_bounds(count, chunk_count, 0);
        if chunk_count == 1 {
            return execute_catching_panic(|| {
                let _region = IndexedRegionGuard::enter();
                run(0..caller_end);
            });
        }

        let state = SchedulerScopeState::new(&self.inner.wait_lock, &self.inner.wait_signal);
        let mut schedule_result = Ok(());
        let mut inline_result = Ok(());

        for chunk_index in 1..chunk_count {
            let (start, end) = indexed_chunk_bounds(count, chunk_count, chunk_index);

            state.register_task();
            let completion = ScopedTaskCompletion::new(&state);
            let chunk_task = move |_| run(start..end);
            let complete = move |succeeded: bool| completion.finish(succeeded);

            if let Err(error) = self.schedule_indexed_job::<C, _, _>(
                &state,
                priority,
                locality_hint,
                chunk_task,
                complete,
            ) {
                // Admission dropped the refused job unrun; the branches below
                // answer that refusal, so it is not a lost job.
                state.forgive_refused_job();
                if refusal_runs_inline(&error, chunk_index, on_shutdown) {
                    // The scheduler dropped the refused job, which fired the
                    // completion token (scope counter correct). Run the work
                    // inline so every item is visited exactly once.
                    if matches!(error, ExecutorError::ResourceExhausted(_)) {
                        self.record_admission_caller_run();
                    }
                    inline_result = execute_catching_panic(|| run(start..end));
                    if inline_result.is_err() {
                        break;
                    }
                } else {
                    schedule_result = Err(error);
                    break;
                }
            }
        }

        let caller_result = if schedule_result.is_ok() && inline_result.is_ok() {
            execute_catching_panic(|| {
                let _region = IndexedRegionGuard::enter();
                run(0..caller_end);
            })
        } else {
            Ok(())
        };

        self.drain_scope(&state);

        if state.has_panicked() || inline_result.is_err() || caller_result.is_err() {
            Err(ExecutorError::SpawnFailed(
                moirai_core::error::TaskError::Panicked,
            ))
        } else {
            schedule_result?;
            state.unrun_job_result()
        }
    }

    /// Run an indexed map/reduce with one result slot per physical chunk.
    ///
    /// `identity` must be the neutral element for `reduce`. The scheduler
    /// computes local chunk reductions before combining them on the caller's
    /// thread, avoiding per-item atomic aggregation. A scheduler worker calling
    /// this method participates in queued work while waiting, so nested indexed
    /// reductions remain work-conserving under pool saturation.
    pub fn map_reduce_indexed<C, T, Map, Reduce>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        identity: T,
        map: Map,
        reduce: Reduce,
    ) -> ExecutorResult<T>
    where
        C: WorkClass,
        T: Send + Clone,
        Map: Fn(usize) -> T + Send + Sync,
        Reduce: Fn(T, T) -> T + Send + Sync,
    {
        self.map_reduce_indexed_with::<C, T, Map, Reduce>(
            priority,
            locality_hint,
            count,
            identity,
            map,
            reduce,
            OnShutdown::Report,
        )
    }

    /// [`map_reduce_indexed`](Self::map_reduce_indexed), except that a
    /// scheduler that is shutting down runs the reduction on the calling lane
    /// instead of reporting [`ExecutorError::ShuttingDown`].
    ///
    /// The caller keeps no copy of `identity`, `map` or `reduce` for a
    /// fallback of its own, since the scheduler finishes the work either way.
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::SpawnFailed`] when `map` or `reduce` panicked
    /// on any lane.
    pub fn map_reduce_indexed_or_inline<C, T, Map, Reduce>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        identity: T,
        map: Map,
        reduce: Reduce,
    ) -> ExecutorResult<T>
    where
        C: WorkClass,
        T: Send + Clone,
        Map: Fn(usize) -> T + Send + Sync,
        Reduce: Fn(T, T) -> T + Send + Sync,
    {
        self.map_reduce_indexed_with::<C, T, Map, Reduce>(
            priority,
            locality_hint,
            count,
            identity,
            map,
            reduce,
            OnShutdown::RunInline,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn map_reduce_indexed_with<C, T, Map, Reduce>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        identity: T,
        map: Map,
        reduce: Reduce,
        on_shutdown: OnShutdown,
    ) -> ExecutorResult<T>
    where
        C: WorkClass,
        T: Send + Clone,
        Map: Fn(usize) -> T + Send + Sync,
        Reduce: Fn(T, T) -> T + Send + Sync,
    {
        // As in `for_each_indexed_with`: the per-index fold stays generic and
        // inlines `map` and `reduce`; the orchestration takes it, and the
        // cross-chunk combine, as `dyn` calls once per chunk and is generated
        // once per work class and result type.
        let run = |range: Range<usize>, accumulator: T| {
            map_reduce_range(range.start, range.end, accumulator, &map, &reduce)
        };
        self.map_reduce_indexed_ranges::<C, T>(
            priority,
            locality_hint,
            count,
            identity,
            &run,
            &reduce,
            on_shutdown,
        )
    }

    /// Chunk orchestration for [`Self::map_reduce_indexed_with`], over a
    /// range fold and a combine erased to `dyn`.
    #[allow(clippy::too_many_arguments)]
    fn map_reduce_indexed_ranges<C, T>(
        &self,
        priority: Priority,
        locality_hint: Option<usize>,
        count: usize,
        identity: T,
        run: &(dyn Fn(Range<usize>, T) -> T + Sync),
        reduce: &(dyn Fn(T, T) -> T + Sync),
        on_shutdown: OnShutdown,
    ) -> ExecutorResult<T>
    where
        C: WorkClass,
        T: Send + Clone,
    {
        let shutting_down = self.inner.shutdown.load(Ordering::Acquire);
        if shutting_down && on_shutdown == OnShutdown::Report {
            return Err(ExecutorError::ShuttingDown);
        }

        if count == 0 {
            return Ok(identity);
        }

        if shutting_down
            || self.worker_count() <= 1
            || get_current_worker_id().is_some()
            || is_in_indexed_region()
        {
            return execute_catching_panic(|| run(0..count, identity));
        }

        let worker_count = self.worker_count();
        if run_indexed_inline(worker_count) {
            let _region = IndexedRegionGuard::enter();
            return execute_catching_panic(|| run(0..count, identity));
        }
        let chunk_count = indexed_chunk_count(count, worker_count);
        let (_, caller_end) = indexed_chunk_bounds(count, chunk_count, 0);
        if chunk_count == 1 {
            let _region = IndexedRegionGuard::enter();
            return execute_catching_panic(|| run(0..count, identity));
        }

        let state = SchedulerScopeState::new(&self.inner.wait_lock, &self.inner.wait_signal);
        let slots = ReduceSlots::new(chunk_count - 1);
        let mut schedule_result = Ok(());
        let mut inline_result = Ok(());

        for chunk_index in 1..chunk_count {
            let (start, end) = indexed_chunk_bounds(count, chunk_count, chunk_index);

            let identity_chunk = match execute_catching_panic(|| identity.clone()) {
                Ok(identity) => identity,
                Err(error) => {
                    inline_result = Err(error);
                    break;
                }
            };
            state.register_task();
            let completion = ScopedTaskCompletion::new(&state);
            // Use distinct names so the outer `slots`/`identity` remain accessible
            // in the ResourceExhausted inline fallback below.
            let slots_chunk = &slots;
            let chunk_task = move |_| {
                let accumulator = run(start..end, identity_chunk);
                slots_chunk.write(chunk_index - 1, accumulator);
            };
            let complete = move |succeeded: bool| completion.finish(succeeded);

            if let Err(error) = self.schedule_indexed_job::<C, _, _>(
                &state,
                priority,
                locality_hint,
                chunk_task,
                complete,
            ) {
                // Admission dropped the refused job unrun; the branches below
                // answer that refusal, so it is not a lost job.
                state.forgive_refused_job();
                if refusal_runs_inline(&error, chunk_index, on_shutdown) {
                    // The scheduler dropped the refused job, which fired the
                    // completion token (scope counter correct). Run the
                    // reduction inline and write the result slot so the final
                    // combine step sees every chunk's contribution.
                    if matches!(error, ExecutorError::ResourceExhausted(_)) {
                        self.record_admission_caller_run();
                    }
                    inline_result = execute_catching_panic(|| {
                        let accumulator = run(start..end, identity.clone());
                        slots.write(chunk_index - 1, accumulator);
                    });
                    if inline_result.is_err() {
                        break;
                    }
                } else {
                    schedule_result = Err(error);
                    break;
                }
            }
        }

        let caller_result = (schedule_result.is_ok() && inline_result.is_ok()).then(|| {
            execute_catching_panic(|| {
                let _region = IndexedRegionGuard::enter();
                run(0..caller_end, identity.clone())
            })
        });

        self.drain_scope(&state);

        if state.has_panicked() || inline_result.is_err() {
            Err(ExecutorError::SpawnFailed(
                moirai_core::error::TaskError::Panicked,
            ))
        } else {
            schedule_result?;
            state.unrun_job_result()?;
            let caller_result = caller_result
                .expect("invariant: caller reduction runs after successful scheduling")?;
            execute_catching_panic(|| slots.reduce(caller_result, reduce))
        }
    }

    fn schedule_indexed_job<'scope, C, F, Complete>(
        &self,
        state: &'scope SchedulerScopeState<'scope>,
        priority: Priority,
        locality_hint: Option<usize>,
        scoped_job: F,
        complete: Complete,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: FnOnce(usize) + Send + 'scope,
        Complete: FnOnce(bool) + Send + 'scope,
    {
        // Scoped job storage erases `'scope`; a scheduling unwind after an
        // earlier admission must not release the borrowed stack state first.
        match catch_unwind(AssertUnwindSafe(|| {
            // SAFETY: the job borrows `'scope` state; `drain_scope` runs before
            // the region returns, on success and on unwind alike, so no job
            // outlives what it borrows.
            let job = unsafe { ScheduledJob::new_scoped_with_completion(scoped_job, complete) };
            self.schedule_job::<C>(priority, locality_hint, job)
        })) {
            Ok(result) => result,
            Err(payload) => {
                self.drain_scope(state);
                resume_unwind(payload);
            }
        }
    }
}
