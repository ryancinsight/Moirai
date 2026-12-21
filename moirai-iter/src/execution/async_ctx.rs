//! Async execution context.

use super::base::ExecutionBase;
use super::error::ExecutionError;
use super::hybrid::owned_chunks;
use super::map_owned;
use crate::base::SendPtr;
use moirai_core::error::{ExecutorError, TaskError};
use moirai_executor::schedule::BlockingTask;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Async execution context for I/O-bound work
#[derive(Clone)]
pub struct AsyncContext {
    pub(super) batch_size: usize,
    pub(super) max_concurrent: usize,
}

impl Default for AsyncContext {
    fn default() -> Self {
        Self::new()
    }
}

impl AsyncContext {
    /// Create a new async context
    pub fn new() -> Self {
        Self {
            batch_size: 100,
            max_concurrent: 1000,
        }
    }

    /// Create with specific batch size
    pub fn with_batch_size(batch_size: usize) -> Self {
        Self {
            batch_size,
            max_concurrent: 1000,
        }
    }

    /// Set maximum concurrent operations
    pub fn with_max_concurrent(mut self, max_concurrent: usize) -> Self {
        self.max_concurrent = max_concurrent;
        self
    }
}

impl AsyncContext {
    /// Map `items` through `func` for I/O-bound work, preserving order.
    ///
    /// The items are split into batches of `batch_size`. When there is more
    /// than one batch and `max_concurrent` allows more than one, the batches
    /// run on the global executor's blocking lane, at most `max_concurrent`
    /// at a time and no more than the lane's one thread per worker, so a
    /// closure that blocks on I/O never occupies a compute worker and several
    /// can wait at once. The caller drains whatever batches are left when the
    /// lanes finish, which is all of them when the executor is shutting down.
    /// A single batch, or `max_concurrent == 1`, runs on the caller.
    ///
    /// # Panics
    ///
    /// Panics if `func` panicked; every other batch still runs first.
    pub fn execute_iter<T, F, R>(&self, items: Vec<T>, func: F) -> Result<Vec<R>, ExecutionError>
    where
        T: Send + 'static,
        F: Fn(T) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        let batch_size = self.batch_size.max(1);
        let lanes = self
            .max_concurrent
            .max(1)
            .min(items.len().div_ceil(batch_size));
        let map_batch = |batch: Vec<T>| map_owned(batch, &func);
        if lanes <= 1 {
            return Ok(map_batch(items));
        }
        Ok(map_batches_on_blocking_lane(
            items, batch_size, lanes, &map_batch,
        ))
    }

    /// Execute a closure with the context.
    ///
    /// The closure runs on the calling thread: the caller waits for its
    /// result either way, so moving one synchronous closure to another lane
    /// would only add a thread hop. Use [`execute_iter`](Self::execute_iter)
    /// to wait on many I/O-bound calls at once.
    pub fn execute<F, R>(&self, func: F) -> Result<R, ExecutionError>
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        Ok(func())
    }
}

/// Run `map_batch` over `items` in `batch_size` batches on up to `lanes`
/// blocking lanes, returning results in input order.
///
/// Each lane pulls the next unclaimed batch until none are left, so a slow
/// batch delays only its own lane. Results land in one slot per batch and are
/// joined in batch order afterwards. Generic only over the item and result
/// types: the caller's per-item loop arrives as one `dyn` call per batch.
fn map_batches_on_blocking_lane<T, R>(
    items: Vec<T>,
    batch_size: usize,
    lanes: usize,
    map_batch: &(dyn Fn(Vec<T>) -> Vec<R> + Sync),
) -> Vec<R>
where
    T: Send,
    R: Send,
{
    let item_count = items.len();
    let mut batches = owned_chunks(items, batch_size);
    let batch_count = batches.len();
    // `Mutex`, not `OnceLock`: a shared `OnceLock<R>` would need `R: Sync`.
    let results: Vec<Mutex<Option<Vec<R>>>> = (0..batch_count).map(|_| Mutex::new(None)).collect();
    let batches_ptr = SendPtr(batches.as_mut_ptr());

    let run_batch = |index: usize| {
        // SAFETY: `run_lanes` hands each index in `0..batch_count` to exactly
        // one call, so no two lanes touch the same batch, and `batches`
        // outlives every lane. Taking a batch leaves an empty `Vec` behind.
        let batch = unsafe { std::mem::take(&mut *batches_ptr.as_ptr().add(index)) };
        let mapped = map_batch(batch);
        *results[index]
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(mapped);
    };
    run_lanes(batch_count, lanes, &run_batch);

    let mut output = Vec::with_capacity(item_count);
    for slot in results {
        output.extend(
            slot.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("invariant: every batch was mapped by a lane or the caller"),
        );
    }
    output
}

/// Run `run_batch` once for every index in `0..batch_count`, on up to `lanes`
/// blocking-lane jobs and then on the caller.
///
/// Non-generic, so the claiming loop and the scheduling code exist once
/// whatever the item types. Each lane claims the next unclaimed index until
/// none are left. The caller's final run drains whatever the executor did
/// not: everything when it refused the scope before the body ran, or the rest
/// when it stopped scheduling partway (for example, failing to start the
/// blocking lane). It returns at once when the lanes already took every batch.
///
/// # Panics
///
/// Panics if a lane panicked, after every other batch has run.
fn run_lanes(batch_count: usize, lanes: usize, run_batch: &(dyn Fn(usize) + Sync)) {
    // Relaxed suffices: the counter only hands out distinct indices, and each
    // batch's own lock orders its data.
    let next = AtomicUsize::new(0);
    let lane = || {
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            if index >= batch_count {
                return;
            }
            run_batch(index);
        }
    };
    let lane = &lane;
    // The blocking lane has one thread per worker; jobs past that would only
    // find the batches gone.
    let executor = moirai_executor::global();
    let lanes = lanes.min(executor.config().worker_threads.max(1));
    let scheduled = executor.scope::<BlockingTask, _>(|scope| {
        for _ in 0..lanes {
            scope.spawn(move |_| lane())?;
        }
        Ok(())
    });
    lane();
    // Lanes are interchangeable, so a job that never ran (shutdown, a lane
    // that failed to start) left nothing undone once the caller drained the
    // rest. Only a panicking batch leaves a hole.
    if let Err(error @ ExecutorError::SpawnFailed(TaskError::Panicked)) = scheduled {
        panic!("AsyncContext::execute_iter: a mapped batch panicked ({error})");
    }
}

impl ExecutionBase for AsyncContext {
    fn context_type(&self) -> &'static str {
        "Async"
    }
}
