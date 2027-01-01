//! Scoped reductions with statically dispatched range folds and final combines.
use super::{
    ExecutorError, ExecutorResult, IndexedRegionGuard, Join, OnShutdown, Ordering, Priority, Range,
    SchedulerScopeState, ScopedTaskCompletion, ThreadScheduler, WorkClass, execute_catching_panic,
    get_current_worker_id, indexed_chunk_bounds, indexed_chunk_count, is_in_indexed_region,
    refusal_runs_inline,
};
use crate::schedule::{reduce::ReduceSlot, runtime::worker::map_reduce_range, storage::Scratch};

impl<const BLOCKING_QUEUE_CAPACITY: usize, const SPIN_LIMIT: usize>
    ThreadScheduler<BLOCKING_QUEUE_CAPACITY, SPIN_LIMIT>
{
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
        let run = &|range: Range<usize>, accumulator: T| {
            map_reduce_range(range.start, range.end, accumulator, &map, &reduce)
        };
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

        let chunk_count = indexed_chunk_count(count, self.worker_count());
        let (_, caller_end) = indexed_chunk_bounds(count, chunk_count, 0);
        if chunk_count == 1 {
            let _region = IndexedRegionGuard::enter();
            return execute_catching_panic(|| run(0..count, identity));
        }

        let state = SchedulerScopeState::new(&self.inner.wait_lock, &self.inner.wait_signal);
        let mut storage = Scratch::<ReduceSlot<T>>::new(chunk_count - 1);
        let slots = storage.as_mut_slice();
        let join = Join(|| self.drain_or_abort(&state));
        let mut schedule_result = Ok(());
        let mut inline_result = Ok(());

        for (offset, slot) in slots.iter_mut().enumerate() {
            let chunk_index = offset + 1;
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
            let slot = slot.seed(identity_chunk);
            let run_chunk = move || {
                // SAFETY: each iteration borrows a distinct slot. An admitted
                // job runs once. Refusal drops the job before returning, so
                // only then may the caller execute the same operation inline.
                unsafe {
                    slot.run(|seed| run(start..end, seed));
                }
            };
            let chunk_task = move |_| run_chunk();
            let complete = move |succeeded: bool| completion.finish(succeeded);

            if let Err(error) = self.schedule_indexed_job::<C, _, _>(
                &join,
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
                    inline_result = execute_catching_panic(run_chunk);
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

        drop(join);

        if state.has_panicked() || inline_result.is_err() {
            Err(ExecutorError::SpawnFailed(
                moirai_core::error::TaskError::Panicked,
            ))
        } else {
            schedule_result?;
            state.unrun_job_result()?;
            let caller_result = caller_result
                .expect("invariant: caller reduction runs after successful scheduling")?;
            execute_catching_panic(|| {
                slots
                    .iter_mut()
                    .fold(caller_result, |acc, slot| reduce(acc, slot.result()))
            })
        }
    }
}
