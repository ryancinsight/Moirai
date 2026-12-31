//! Fallible forms of the Melinoe partition operators.
//!
//! Each `try_` operator is the body of the plain operator of the same name;
//! that one unwraps this result.

use super::*;
use crate::policy::Decide;
#[cfg(doc)]
use moirai_core::error::ExecutorError;
use moirai_core::error::ExecutorResult;

/// The fallible form of [`par_partition_for_each`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_par_partition_for_each<'brand, T, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<()>
where
    T: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) + Send + Sync,
{
    try_par_partition_for_each_with_policy::<Parallel, T, F>(cells, chunk_size, f)
}

/// The fallible form of [`par_partition_for_each_with_policy`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
#[inline]
pub fn try_par_partition_for_each_with_policy<'brand, P, T, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) + Send + Sync,
{
    assert!(
        chunk_size > 0,
        "moirai global executor: par_partition_for_each: chunk_size must be greater than zero"
    );
    try_par_partition_for_each_with_plan::<P, T, F>(cells, PartitionPlan::chunk_size(chunk_size), f)
}

/// The fallible form of [`par_partition_for_each_with_plan`].
///
/// Unlike [`try_par_partition_for_each_with_policy`] (which panics when
/// `chunk_size == 0`), zero-valued [`PartitionPolicy`] implementations such as
/// `FixedChunk::<0>` or `FixedParts::<0>` clamp to `1`.
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started.
pub fn try_par_partition_for_each_with_plan<'brand, P, T, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    plan: impl PartitionPolicy,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) + Send + Sync,
{
    let n = cells.len();
    if n == 0 {
        return Ok(());
    }
    let chunk_size = plan.chunk_len_for(n).max(1);
    let num_chunks = n.div_ceil(chunk_size);
    if num_chunks == 1 {
        f(0, WriterShard::new(cells));
        return Ok(());
    }

    // The policy decides on the *work size*, not the shard count: a caller
    // weighing "is this worth a pool dispatch" is really asking about total
    // elements, which is what the policy sees. Running the shards inline
    // preserves the parallel path's shard boundaries.
    if !Decide::<P>::elements(n) {
        // `chunks_mut` yields the same disjoint `chunk_size` windows, safely.
        for (c, chunk) in cells.chunks_mut(chunk_size).enumerate() {
            f(c * chunk_size, WriterShard::new(chunk));
        }
        return Ok(());
    }

    // Refresh the bridge before entering Melinoe. This keeps the wrapper safe
    // after a test or integration has cleared Melinoe's process-global slot.
    initialize();
    let partitions = WriterShard::new(cells).par_chunks(chunk_size);
    let f = &f;
    indexed(num_chunks, move |c| {
        // SAFETY: `for_each_indexed(num_chunks, _)` visits each chunk index
        // exactly once — the contract `get_unchecked_chunk_with_start`
        // documents — and distinct indices name disjoint element ranges, so no
        // two tasks alias.
        let (start, shard) = unsafe { partitions.get_unchecked_chunk_with_start(c) };
        f(start, shard);
    })
}

/// The fallible form of [`par_partition_map`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_par_partition_map<'brand, T, R, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<Vec<R>>
where
    T: Send,
    R: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) -> R + Send + Sync,
{
    try_par_partition_map_with_policy::<Parallel, T, R, F>(cells, chunk_size, f)
}

/// The fallible form of [`par_partition_map_with_policy`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
#[inline]
pub fn try_par_partition_map_with_policy<'brand, P, T, R, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<Vec<R>>
where
    P: ExecutionPolicy,
    T: Send,
    R: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) -> R + Send + Sync,
{
    assert!(
        chunk_size > 0,
        "moirai global executor: par_partition_map: chunk_size must be greater than zero"
    );
    try_par_partition_map_with_plan::<P, T, R, F>(cells, PartitionPlan::chunk_size(chunk_size), f)
}

/// The fallible form of [`par_partition_map_with_plan`].
///
/// Unlike [`try_par_partition_map_with_policy`] (which panics when
/// `chunk_size == 0`), zero-valued [`PartitionPolicy`] implementations such as
/// `FixedChunk::<0>` or `FixedParts::<0>` clamp to `1`.
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started.
pub fn try_par_partition_map_with_plan<'brand, P, T, R, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    plan: impl PartitionPolicy,
    f: F,
) -> ExecutorResult<Vec<R>>
where
    P: ExecutionPolicy,
    T: Send,
    R: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) -> R + Send + Sync,
{
    let n = cells.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let chunk_size = plan.chunk_len_for(n).max(1);
    let num_chunks = n.div_ceil(chunk_size);
    if num_chunks == 1 {
        return Ok(vec![f(0, WriterShard::new(cells))]);
    }

    // Sequential path: build results in the same shard-slot order as the pool.
    if !Decide::<P>::elements(n) {
        let mut results = Vec::with_capacity(num_chunks);
        for (c, chunk) in cells.chunks_mut(chunk_size).enumerate() {
            results.push(f(c * chunk_size, WriterShard::new(chunk)));
        }
        return Ok(results);
    }

    // Refresh the bridge before entering Melinoe. This keeps the wrapper safe
    // after a test or integration has cleared Melinoe's process-global slot.
    initialize();
    let cells_partitions = WriterShard::new(cells).par_chunks(chunk_size);
    let f = &f;
    // One output slot per input shard: output chunk `index` is shard `index`.
    map_collect(num_chunks, NonZeroUsize::MIN, |index, _| {
        // SAFETY: `map_collect` runs each chunk index exactly once, so each
        // indexed job owns a disjoint input shard.
        let (start, shard) = unsafe { cells_partitions.get_unchecked_chunk_with_start(index) };
        iter::once(f(start, shard))
    })
}

/// The fallible form of [`par_partition_read_for_each_with_plan`].
///
/// Zero-valued [`PartitionPolicy`] implementations such as `FixedChunk::<0>` or
/// `FixedParts::<0>` clamp to `1`.
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started.
pub fn try_par_partition_read_for_each_with_plan<P, T, F>(
    slice: &[T],
    plan: impl PartitionPolicy,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Sync,
    F: Fn(usize, &[T]) + Send + Sync,
{
    let n = slice.len();
    if n == 0 {
        return Ok(());
    }
    let chunk_size = plan.chunk_len_for(n).max(1);
    let num_chunks = n.div_ceil(chunk_size);
    if num_chunks == 1 {
        f(0, slice);
        return Ok(());
    }
    if !Decide::<P>::elements(n) {
        for (c, chunk) in slice.chunks(chunk_size).enumerate() {
            f(c * chunk_size, chunk);
        }
        return Ok(());
    }

    initialize();
    let f = &f;
    indexed(num_chunks, move |index| {
        let start = index * chunk_size;
        let len = chunk_size.min(n - start);
        f(start, &slice[start..start + len]);
    })
}

/// The fallible form of [`par_partition_read_map_with_plan`].
///
/// Zero-valued [`PartitionPolicy`] implementations such as `FixedChunk::<0>` or
/// `FixedParts::<0>` clamp to `1`.
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started.
pub fn try_par_partition_read_map_with_plan<P, T, R, F>(
    slice: &[T],
    plan: impl PartitionPolicy,
    f: F,
) -> ExecutorResult<Vec<R>>
where
    P: ExecutionPolicy,
    T: Sync,
    R: Send,
    F: Fn(usize, &[T]) -> R + Send + Sync,
{
    let n = slice.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let chunk_size = plan.chunk_len_for(n).max(1);
    let num_chunks = n.div_ceil(chunk_size);
    if num_chunks == 1 {
        return Ok(vec![f(0, slice)]);
    }
    if !Decide::<P>::elements(n) {
        let mut results = Vec::with_capacity(num_chunks);
        for (c, chunk) in slice.chunks(chunk_size).enumerate() {
            results.push(f(c * chunk_size, chunk));
        }
        return Ok(results);
    }

    initialize();
    let f = &f;
    map_collect(num_chunks, NonZeroUsize::MIN, |index, _| {
        let start = index * chunk_size;
        let len = chunk_size.min(n - start);
        iter::once(f(start, &slice[start..start + len]))
    })
}
