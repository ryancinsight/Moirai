//! Async execution context.

use super::base::ExecutionBase;
use super::error::ExecutionError;
use super::hybrid::owned_chunks;
use moirai_core::error::ExecutorError;
use moirai_executor::schedule::BlockingTask;
use std::sync::Mutex;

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
    /// at a time (and no more than the lane has threads), so a closure that
    /// blocks on I/O never occupies a compute worker and several can wait at
    /// once. A single batch, or `max_concurrent == 1`, runs on the caller.
    /// A shutting-down executor runs the batches on the caller in order.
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
        if lanes <= 1 {
            return Ok(items.into_iter().map(func).collect());
        }
        Ok(map_batches_on_blocking_lane(
            items, batch_size, lanes, &func,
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

/// Run `func` over `items` in `batch_size` batches on up to `lanes` blocking
/// lanes, returning results in input order.
///
/// Each lane pulls the next unclaimed batch until none are left, so a slow
/// batch delays only its own lane. Results land in one slot per
/// batch and are joined in batch order afterwards.
fn map_batches_on_blocking_lane<T, R, F>(
    items: Vec<T>,
    batch_size: usize,
    lanes: usize,
    func: &F,
) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(T) -> R + Sync,
{
    let item_count = items.len();
    let batches = owned_chunks(items, batch_size);
    let batch_count = batches.len();
    let pending = Mutex::new(batches.into_iter().enumerate());
    // `Mutex`, not `OnceLock`: a shared `OnceLock<R>` would need `R: Sync`.
    let results: Vec<Mutex<Option<Vec<R>>>> = (0..batch_count).map(|_| Mutex::new(None)).collect();

    let lane = || {
        loop {
            // Hold the lock only to claim a batch, never while mapping it.
            let next = pending
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .next();
            let Some((index, batch)) = next else {
                return;
            };
            let mapped: Vec<R> = batch.into_iter().map(func).collect();
            *results[index]
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(mapped);
        }
    };

    let scheduled = moirai_executor::global().scope::<BlockingTask, _>(|scope| {
        for _ in 0..lanes {
            scope.spawn(|_| lane())?;
        }
        Ok(())
    });
    match scheduled {
        Ok(()) => {}
        // The executor refuses a shutting-down scope before its body runs, so
        // no batch was claimed and the caller can drain them all.
        Err(ExecutorError::ShuttingDown) => lane(),
        Err(error) => panic!("AsyncContext::execute_iter: a mapped batch failed ({error})"),
    }

    let mut output = Vec::with_capacity(item_count);
    for slot in results {
        output.extend(
            slot.into_inner()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .expect("invariant: a completed scope mapped every batch"),
        );
    }
    output
}

impl ExecutionBase for AsyncContext {
    fn context_type(&self) -> &'static str {
        "Async"
    }
}
