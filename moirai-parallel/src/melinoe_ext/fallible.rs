//! Fallible forms of the Melinoe partition operators.
//!
//! Each `try_` operator is the body of the plain operator of the same name;
//! that one unwraps this result.

use super::*;
#[cfg(doc)]
use moirai_core::error::ExecutorError;
use moirai_core::error::ExecutorResult;

/// The fallible form of [`par_partition_for_each`](super::par_partition_for_each).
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

/// The fallible form of [`par_partition_for_each_with_policy`](super::par_partition_for_each_with_policy).
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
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
    let n = cells.len();
    if n == 0 {
        return Ok(());
    }
    let num_chunks = n.div_ceil(chunk_size);

    // The policy decides on the *work size*, not the shard count: a caller
    // weighing "is this worth a pool dispatch" is really asking about total
    // elements, which is what the policy sees. Running the shards inline
    // preserves the parallel path's shard boundaries.
    if !P::parallelize(n) {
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
        // exactly once — the contract `get_unchecked_chunk` documents — and
        // distinct indices name disjoint element ranges, so no two tasks
        // alias.
        let shard = unsafe { partitions.get_unchecked_chunk(c) };
        f(c * chunk_size, shard);
    })
}

/// The fallible form of [`par_partition_map`](super::par_partition_map).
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

/// The fallible form of [`par_partition_map_with_policy`](super::par_partition_map_with_policy).
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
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
    let n = cells.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    let num_chunks = n.div_ceil(chunk_size);

    // Sequential path: build results in the same shard-slot order as the pool.
    if !P::parallelize(n) {
        let mut results = Vec::with_capacity(num_chunks);
        for (c, chunk) in cells.chunks_mut(chunk_size).enumerate() {
            results.push(f(c * chunk_size, WriterShard::new(chunk)));
        }
        return Ok(results);
    }

    // Refresh the bridge before entering Melinoe. This keeps the wrapper safe
    // after a test or integration has cleared Melinoe's process-global slot.
    initialize();
    let mut output = MapOutput::new(num_chunks, NonZeroUsize::MIN);
    let chunks = output.chunks();
    let cells_partitions = WriterShard::new(cells).par_chunks(chunk_size);
    indexed(num_chunks, |index| {
        // SAFETY: each indexed job owns a disjoint input shard.
        let shard = unsafe { cells_partitions.get_unchecked_chunk(index) };
        let value = iter::once_with(|| f(index * chunk_size, shard));
        // SAFETY: each input shard owns one distinct output slot, and
        // every indexed job joins before the parent takes the output.
        unsafe { chunks.write_chunk(index, value) };
    })?;
    Ok(output.into_vec())
}
