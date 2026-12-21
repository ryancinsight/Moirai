//! Execution contexts for different iterator strategies.

pub mod async_ctx;
pub mod base;
mod error;
pub mod hybrid;
pub mod parallel;

#[cfg(test)]
mod tests;

pub use async_ctx::AsyncContext;
pub use base::{ExecutionBase, ExecutionContext};
pub use error::ExecutionError;
pub(crate) use error::infallible;
pub use hybrid::{ExecutionStrategy, HybridConfig, HybridContext, PerformanceHistory};
pub use parallel::ParallelContext;

// Owned per-item loops shared by every context and by both the inline and the
// chunked path, so one closure instantiates each loop once instead of once per
// context and once per path. They stay generic over the closure so the
// per-item call inlines; only chunk orchestration is erased.

/// Map owned items through `func`, preserving input order.
#[inline]
pub(crate) fn map_owned<T, R, F>(items: Vec<T>, func: &F) -> Vec<R>
where
    F: Fn(T) -> R,
{
    items.into_iter().map(func).collect()
}

/// Keep the owned items `predicate` accepts, preserving input order.
#[inline]
pub(crate) fn filter_owned<T, F>(items: Vec<T>, predicate: &F) -> Vec<T>
where
    F: Fn(&T) -> bool,
{
    items.into_iter().filter(predicate).collect()
}

/// Fold owned items left to right with `func`.
#[inline]
pub(crate) fn reduce_owned<T, F>(items: Vec<T>, func: &F) -> Option<T>
where
    F: Fn(T, T) -> T,
{
    items.into_iter().reduce(func)
}

/// Concatenate chunk results in chunk order into one vector of `total` items.
pub(crate) fn concat_chunks<R>(chunks: Vec<Vec<R>>, total: usize) -> Vec<R> {
    let mut results = Vec::with_capacity(total);
    for chunk in chunks {
        results.extend(chunk);
    }
    results
}
