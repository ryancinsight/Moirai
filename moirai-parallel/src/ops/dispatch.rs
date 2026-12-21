//! The one bridge from the data-parallel operators to the global executor.
//!
//! Every operator that fans out indexed work reaches the scheduler through
//! [`indexed`] or [`map_reduce`]. Both use the executor's `_or_inline` forms,
//! so a shutting-down executor runs the work on the calling thread, as
//! [`join_with`](super::join_with) does, and a late call degrades to sequential
//! rather than failing. The executor only refuses before any item ran, so the
//! inline run visits each index exactly once; every error left is one raised
//! after work may have started, chiefly a panicking closure.

use moirai_core::error::{ExecutorError, ExecutorResult};
use moirai_executor::{HybridExecutor, SyncTask, global};

/// Run `task` for every index in `0..count` on the global executor, or on the
/// caller when it is shutting down.
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] with
/// [`TaskError::Panicked`](moirai_core::error::TaskError::Panicked) when `task`
/// panicked on any lane, and any other error the scheduler reports after work
/// may have started.
#[inline]
pub(crate) fn indexed<F>(count: usize, task: F) -> ExecutorResult<()>
where
    F: Fn(usize) + Send + Sync,
{
    indexed_on(global(), count, task)
}

/// [`indexed`] against a named executor, so tests can drive a shut-down one.
#[inline]
pub(crate) fn indexed_on<F>(executor: &HybridExecutor, count: usize, task: F) -> ExecutorResult<()>
where
    F: Fn(usize) + Send + Sync,
{
    executor.for_each_indexed_or_inline::<SyncTask, _>(count, task)
}

/// Reduce `map(i)` for every index in `0..count` with `reduce`, seeded by
/// `identity`, on the global executor, or on the caller when it is shutting
/// down.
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
    Map: Fn(usize) -> R + Send + Sync,
    Red: Fn(R, R) -> R + Send + Sync,
{
    map_reduce_on(global(), count, identity, map, reduce)
}

/// [`map_reduce`] against a named executor, so tests can drive a shut-down one.
#[inline]
pub(crate) fn map_reduce_on<R, Map, Red>(
    executor: &HybridExecutor,
    count: usize,
    identity: R,
    map: Map,
    reduce: Red,
) -> ExecutorResult<R>
where
    R: Send + Clone,
    Map: Fn(usize) -> R + Send + Sync,
    Red: Fn(R, R) -> R + Send + Sync,
{
    executor.map_reduce_indexed_or_inline::<SyncTask, _, _, _>(count, identity, map, reduce)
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
