//! The one bridge from the data-parallel operators to the global executor.
//!
//! Every operator that fans out indexed work reaches the scheduler through
//! [`indexed`] or [`map_reduce`]. Both answer a refusal the same way
//! [`join_with`](super::join_with) does: when the executor is shutting down the
//! work runs on the calling thread instead, so a late call degrades to
//! sequential rather than failing.
//!
//! That fallback is sound because the indexed fan-out only reports
//! [`ExecutorError::ShuttingDown`] before any item ran. It checks shutdown on
//! entry, and a refusal of a later chunk runs that chunk inline instead of
//! reporting it, so the only refusal it surfaces is the first scheduled chunk's,
//! which also stops the caller's own chunk from starting. Every other error
//! arrives after some items may have run, so retrying would repeat caller side
//! effects; those errors are returned unchanged.

use std::panic::{AssertUnwindSafe, catch_unwind};

use moirai_core::error::{ExecutorError, ExecutorResult, TaskError};
use moirai_executor::{HybridExecutor, SyncTask, global};

/// Run `task` for every index in `0..count` on the global executor.
///
/// A shutting-down executor runs the indices on the caller in order.
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] with [`TaskError::Panicked`] when
/// `task` panicked on any lane, including the caller's fallback, and any other
/// error the scheduler reports after work may have started.
#[inline]
pub(crate) fn indexed<F>(count: usize, task: F) -> ExecutorResult<()>
where
    F: Fn(usize) + Send + Sync,
{
    indexed_on(global(), count, task)
}

/// [`indexed`] against a named executor, so tests can drive a shut-down one.
pub(crate) fn indexed_on<F>(executor: &HybridExecutor, count: usize, task: F) -> ExecutorResult<()>
where
    F: Fn(usize) + Send + Sync,
{
    match executor.for_each_indexed::<SyncTask, _>(count, &task) {
        Err(ExecutorError::ShuttingDown) => on_caller(|| (0..count).for_each(task)),
        result => result,
    }
}

/// Reduce `map(i)` for every index in `0..count` with `reduce`, seeded by
/// `identity`, on the global executor.
///
/// A shutting-down executor folds the indices on the caller in order.
///
/// `map` and `reduce` are `Copy` (in practice, closures over references) so
/// the executor can take its own copies by value and the fallback keeps one.
/// Handing the executor references to them instead measured about 45% slower
/// on a 1M-element sum: the extra indirection costs the per-index loop its
/// vectorization.
///
/// # Errors
///
/// As [`indexed`].
#[inline]
pub(crate) fn map_reduce<R, Map, Red>(
    count: usize,
    identity: R,
    map: Map,
    reduce: Red,
) -> ExecutorResult<R>
where
    R: Send + Clone,
    Map: Fn(usize) -> R + Send + Sync + Copy,
    Red: Fn(R, R) -> R + Send + Sync + Copy,
{
    map_reduce_on(global(), count, identity, map, reduce)
}

/// [`map_reduce`] against a named executor, so tests can drive a shut-down one.
pub(crate) fn map_reduce_on<R, Map, Red>(
    executor: &HybridExecutor,
    count: usize,
    identity: R,
    map: Map,
    reduce: Red,
) -> ExecutorResult<R>
where
    R: Send + Clone,
    Map: Fn(usize) -> R + Send + Sync + Copy,
    Red: Fn(R, R) -> R + Send + Sync + Copy,
{
    // The executor takes `identity` by value and does not hand it back with a
    // refusal, so the fallback keeps its own seed. The scheduler already clones
    // the identity once per chunk; this is one more.
    let seed = identity.clone();
    match executor.map_reduce_indexed::<SyncTask, _, _, _>(count, identity, map, reduce) {
        Err(ExecutorError::ShuttingDown) => {
            on_caller(|| (0..count).fold(seed, |acc, index| reduce(acc, map(index))))
        }
        result => result,
    }
}

/// Run refused work on the caller, reporting a panic as the scheduler would.
///
/// The scheduler turns a panicking chunk into
/// `SpawnFailed(TaskError::Panicked)`; the fallback does the same so a caller
/// sees one error shape whichever lane ran the work.
fn on_caller<T>(work: impl FnOnce() -> T) -> ExecutorResult<T> {
    catch_unwind(AssertUnwindSafe(work))
        .map_err(|_| ExecutorError::SpawnFailed(TaskError::Panicked))
}

/// Unwrap an operator's executor result, panicking with `context` (the
/// operator's `"moirai global executor: <name>"` label).
///
/// The panicking operators wrap their `try_` forms with this. Keeping the panic
/// in one non-generic cold function leaves a single copy of the formatting code
/// in the binary instead of one per instantiation.
#[inline]
#[track_caller]
pub(crate) fn completed<T>(result: ExecutorResult<T>, context: &'static str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => executor_failed(context, &error),
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn executor_failed(context: &'static str, error: &ExecutorError) -> ! {
    // `Debug`, as `Result::expect` printed it before, so existing log matchers
    // and tests that look for the variant name keep working.
    panic!("{context}: {error:?}")
}

#[cfg(test)]
mod tests;
