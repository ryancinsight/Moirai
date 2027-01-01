//! Base traits and utilities for Moirai iterators.
//!
//! This module provides the foundational abstractions that reduce code duplication
//! across different iterator implementations, following DRY and SOLID principles.

use std::marker::PhantomData;
use std::sync::Arc;
use std::time::Duration;

/// Finishes a global-executor indexed fan-out made with
/// `for_each_indexed_or_inline`.
///
/// That form runs the whole domain on the caller when the executor is shutting
/// down, so the only errors left arrive after some chunks may have executed (a
/// chunk panic, a mid-loop spawn failure). Re-running the domain would apply
/// the caller's closure twice to those items, so the failure propagates as a
/// panic (matching rayon's panic-propagation semantics).
///
/// Admission backpressure never reaches this decision: the scheduler runs a
/// chunk its queue rejects on the submitting lane (ADR-022, ISSUE-221).
#[track_caller]
pub(crate) fn fan_out_completed<T>(fan_out: Result<T, moirai_core::error::ExecutorError>) -> T {
    match fan_out {
        Ok(value) => value,
        Err(error) => panic!(
            "invariant: indexed fan-out failed after partial execution ({error}); \
             retrying would duplicate caller side effects"
        ),
    }
}

/// Runs `run_chunk` for every index in `0..count` on the global executor's
/// compute lane and finishes the fan-out with [`fan_out_completed`].
///
/// Generic over `F` so the per-chunk closure dispatches statically into the
/// executor's generic indexed fan-out with zero trait-object indirection.
///
/// # Panics
///
/// Panics as [`fan_out_completed`] does when a chunk panicked or the fan-out
/// stopped after some chunks ran.
#[inline]
pub(crate) fn fan_out_chunks<F>(count: usize, run_chunk: F)
where
    F: Fn(usize) + Send + Sync,
{
    fan_out_completed(
        moirai_executor::global()
            .for_each_indexed_or_inline::<moirai_executor::schedule::SyncTask, _>(count, run_chunk),
    );
}

/// Returns the process-available parallelism count derived once via
/// `moirai_core::logical_parallelism()`.
#[inline]
pub(crate) fn process_parallelism() -> usize {
    moirai_core::executor::logical_parallelism()
}

/// A pointer wrapper shared across worker threads for zero-copy fan-out.
///
/// # Safety
/// The pointer must remain valid for the lifetime of the SendPtr.
/// `Send`/`Sync` only assert the *pointer value* may move or be shared across
/// threads; every dereference site is `unsafe` and owns the proof that the
/// accessed region is disjoint per worker (chunked indices) or read-only.
#[derive(Debug)]
pub(crate) struct SendPtr<T>(pub(crate) *mut T);

impl<T> Clone for SendPtr<T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for SendPtr<T> {}

// SAFETY: `SendPtr` exists to hand raw element pointers into parallel
// iteration; every dereference goes through `as_ptr`, whose `# Safety`
// section puts validity and synchronization on the split-scheme caller.
unsafe impl<T> Send for SendPtr<T> {}
// SAFETY: shared use never forms references through the pointer except via
// `as_ptr` under the same caller obligations.
unsafe impl<T> Sync for SendPtr<T> {}

impl<T> SendPtr<T> {
    /// Get the raw pointer.
    ///
    /// # Safety
    /// The caller must ensure the pointer is valid and properly synchronized.
    pub(crate) unsafe fn as_ptr(&self) -> *mut T {
        self.0
    }
}

/// Reduce owned items by combining adjacent pairs from left to right at each level.
///
/// An unpaired item advances unchanged. The reduction runs on the caller's
/// thread and reuses the input allocation plus one scratch buffer. Empty input
/// returns `None`.
pub fn tree_reduce<T, F>(mut items: Vec<T>, mut func: F) -> Option<T>
where
    F: FnMut(T, T) -> T,
{
    if items.len() <= 1 {
        return items.pop();
    }

    let mut next = Vec::with_capacity(items.len().div_ceil(2));
    while items.len() > 1 {
        let mut level = items.drain(..);
        while let Some(left) = level.next() {
            let combined = match level.next() {
                Some(right) => func(left, right),
                None => left,
            };
            next.push(combined);
        }
        drop(level);
        std::mem::swap(&mut items, &mut next);
    }
    items.pop()
}

/// Batch processing for improved cache locality.
/// This is used across different execution contexts for better performance.
///
/// A `batch_size` of `0` is normalized to `1`, matching [`BatchAdapter::new`].
pub fn process_in_batches<T, R, F>(items: Vec<T>, batch_size: usize, func: F) -> Vec<R>
where
    T: Send + Clone,
    R: Send,
    F: Fn(&[T]) -> Vec<R> + Send + Sync,
{
    items.chunks(batch_size.max(1)).flat_map(func).collect()
}

/// Base iterator wrapper that provides common functionality.
/// This follows the Decorator pattern to add behavior without modifying the original iterator.
pub struct BaseIterator<I, C> {
    pub(crate) inner: I,
    pub(crate) context: Arc<C>,
}

impl<I, C> BaseIterator<I, C> {
    /// Create a base iterator wrapping `inner` with an owned `context`.
    pub fn new(inner: I, context: C) -> Self {
        Self {
            inner,
            context: Arc::new(context),
        }
    }

    /// Create a base iterator wrapping `inner` with a shared `context`.
    pub fn with_context(inner: I, context: Arc<C>) -> Self {
        Self { inner, context }
    }

    /// Borrow the wrapped iterator.
    #[must_use]
    pub const fn inner(&self) -> &I {
        &self.inner
    }

    /// Borrow the shared execution context.
    #[must_use]
    pub fn context(&self) -> &Arc<C> {
        &self.context
    }

    /// Consume the wrapper and return its components without cloning.
    #[must_use]
    pub fn into_parts(self) -> (I, Arc<C>) {
        (self.inner, self.context)
    }
}

/// Trait for types that can be collected from Moirai iterators.
/// This allows for optimized collection strategies based on the target type.
pub trait FromMoiraiIterator<T>: Send {
    /// Create a collection from an iterator's items.
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self;

    /// Create a collection with a size hint for pre-allocation.
    fn from_iter_with_hint<I: IntoIterator<Item = T>>(iter: I, size_hint: usize) -> Self
    where
        Self: Sized,
    {
        let _ = size_hint; // Default ignores hint
        Self::from_iter(iter)
    }
}

impl<T: Send> FromMoiraiIterator<T> for Vec<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        iter.into_iter().collect()
    }

    fn from_iter_with_hint<I: IntoIterator<Item = T>>(iter: I, size_hint: usize) -> Self {
        let mut vec = Vec::with_capacity(size_hint);
        vec.extend(iter);
        vec
    }
}

/// Common adapter for mapping operations.
/// This reduces duplication across different iterator types.
pub struct MapAdapter<I, F, T, R> {
    pub(crate) inner: I,
    pub(crate) func: F,
    pub(crate) _phantom: PhantomData<(T, R)>,
}

impl<I, F, T, R> MapAdapter<I, F, T, R> {
    /// Create a map adapter wrapping `inner` with the map `func`.
    pub fn new(inner: I, func: F) -> Self {
        Self {
            inner,
            func,
            _phantom: PhantomData,
        }
    }

    /// Borrow the wrapped iterator.
    #[must_use]
    pub const fn inner(&self) -> &I {
        &self.inner
    }

    /// Borrow the map function.
    #[must_use]
    pub const fn function(&self) -> &F {
        &self.func
    }

    /// Consume the adapter and return its components without cloning.
    #[must_use]
    pub fn into_parts(self) -> (I, F) {
        (self.inner, self.func)
    }
}

/// Common adapter for filter operations.
pub struct FilterAdapter<I, F, T> {
    pub(crate) inner: I,
    pub(crate) predicate: F,
    pub(crate) _phantom: PhantomData<T>,
}

impl<I, F, T> FilterAdapter<I, F, T> {
    /// Create a filter adapter wrapping `inner` with the `predicate`.
    pub fn new(inner: I, predicate: F) -> Self {
        Self {
            inner,
            predicate,
            _phantom: PhantomData,
        }
    }

    /// Borrow the wrapped iterator.
    #[must_use]
    pub const fn inner(&self) -> &I {
        &self.inner
    }

    /// Borrow the predicate.
    #[must_use]
    pub const fn predicate(&self) -> &F {
        &self.predicate
    }

    /// Consume the adapter and return its components without cloning.
    #[must_use]
    pub fn into_parts(self) -> (I, F) {
        (self.inner, self.predicate)
    }
}

/// Common adapter for batching operations.
pub struct BatchAdapter<I> {
    pub(crate) inner: I,
    pub(crate) size: usize,
}

impl<I> BatchAdapter<I> {
    /// Create a batch adapter wrapping `inner` with the given batch `size`.
    pub fn new(inner: I, size: usize) -> Self {
        Self {
            inner,
            size: size.max(1),
        }
    }

    /// Borrow the wrapped iterator.
    #[must_use]
    pub const fn inner(&self) -> &I {
        &self.inner
    }

    /// Return the normalized batch size.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Consume the adapter and return its components without cloning.
    #[must_use]
    pub fn into_parts(self) -> (I, usize) {
        (self.inner, self.size)
    }
}

/// Performance metrics for adaptive execution.
#[derive(Debug, Clone)]
pub struct PerformanceMetrics {
    /// Total number of items processed.
    pub total_items: usize,
    /// Total execution time.
    pub execution_time: Duration,
    /// Approximate memory used, in bytes; [`Self::memory_used`] is the typed form.
    #[deprecated(
        since = "0.16.0",
        note = "use `PerformanceMetrics::new`/`PerformanceMetrics::memory_used` with `moirai_core::bytes::ByteSize`"
    )]
    pub memory_used_bytes: usize,
    /// Name of the execution strategy that produced the metrics.
    pub strategy_used: String,
}

impl PerformanceMetrics {
    /// Metrics from the item count, execution time, typed memory used and
    /// strategy name.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_iter::base::PerformanceMetrics;
    /// use std::time::Duration;
    ///
    /// let metrics = PerformanceMetrics::new(
    ///     1_000,
    ///     Duration::from_millis(2),
    ///     byte_size(4096),
    ///     String::from("parallel"),
    /// )?;
    /// assert_eq!(metrics.total_items, 1_000);
    /// assert_eq!(metrics.memory_used(), Ok(byte_size(4096)));
    /// assert_eq!(metrics.strategy_used, "parallel");
    /// # Ok::<(), moirai_core::bytes::ByteSizeError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`moirai_core::bytes::ByteSizeError`] when `memory_used` is
    /// not a whole number of bytes or does not fit in `usize`.
    #[allow(deprecated)] // The deprecated raw field remains this type's storage until 0.17.0.
    pub fn new(
        total_items: usize,
        execution_time: Duration,
        memory_used: moirai_core::bytes::ByteSize,
        strategy_used: String,
    ) -> Result<Self, moirai_core::bytes::ByteSizeError> {
        Ok(Self {
            total_items,
            execution_time,
            memory_used_bytes: moirai_core::bytes::byte_count(memory_used)?,
            strategy_used,
        })
    }

    /// Approximate memory used.
    ///
    /// # Errors
    /// Returns [`moirai_core::bytes::ByteSizeError::TooLarge`] when
    /// `memory_used_bytes` is above [`moirai_core::bytes::MAX_BYTES`].
    #[allow(deprecated)] // The deprecated raw field remains this type's storage until 0.17.0.
    pub fn memory_used(
        &self,
    ) -> Result<moirai_core::bytes::ByteSize, moirai_core::bytes::ByteSizeError> {
        moirai_core::bytes::try_byte_size_usize(self.memory_used_bytes)
    }

    /// Return the throughput in items per second, or 0.0 when no time was recorded.
    ///
    /// The scale is one second expressed in nanoseconds, so the historical
    /// `items * 1e9 / nanos` quotient is unchanged for every duration the
    /// previous `u64` nanosecond field could store.
    pub fn throughput_per_sec(&self) -> f64 {
        let nanos = self.execution_time.as_nanos();
        if nanos == 0 {
            0.0
        } else {
            let nanos_per_second = Duration::from_secs(1).as_nanos() as f64;
            (self.total_items as f64 * nanos_per_second) / (nanos as f64)
        }
    }
}

// Window and chunk iterators have been consolidated in `windows.rs` to enforce SSOT.
// Refer to `moirai_iter::windows` for `Windows`, `Chunks`, `ChunksMut`, `ChunksExact`, and `ChunksExactMut`.

#[cfg(test)]
#[path = "base/tests.rs"]
mod tests;
