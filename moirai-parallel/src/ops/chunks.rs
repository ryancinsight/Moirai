//! Mutable chunk operators over one or more disjoint buffers.
//!
//! Each operator plans the pass, consults the policy, runs a sequential
//! fallback, and otherwise dispatches the disjoint partitions through the global
//! executor. That skeleton — and its single `SAFETY` argument — lives once in
//! [`crate::ops::shards::drive_chunks`]; the operators below are thin wrappers
//! that name their buffer set and adapt their closure.

use crate::ops::dispatch::{completed, indexed};
use moirai_core::error::ExecutorError;

mod fallible;
use crate::ops::shards::{BufferArray, chunk_shards, drive_chunks};
use crate::policy::ExecutionPolicy;
pub use fallible::*;
use melinoe::MelinoeCell;
use melinoe::region::WriterShard;

#[cfg(test)]
mod tests;

chunk_shards! {
    /// The single-buffer chunk operator's buffer set.
    struct SingleShards { data: T }
}

chunk_shards! {
    /// The paired chunk operator's buffer set.
    struct PairShards { a: A, b: B }
}

chunk_shards! {
    /// The triple chunk operator's buffer set.
    struct TripleShards { a: A, b: B, c: C }
}

chunk_shards! {
    /// The quad chunk operator's buffer set.
    struct QuadShards { a: A, b: B, c: C, d: D }
}

/// Failure to partition a fixed set of mutable buffers into matching chunks.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ChunkBuffersError {
    /// A buffer does not have the same element count as the first buffer.
    LengthMismatch {
        /// Zero-based position of the mismatched buffer.
        buffer_index: usize,
        /// Required element count, taken from the first buffer.
        expected: usize,
        /// Actual element count of the mismatched buffer.
        actual: usize,
    },
    /// The requested chunk size was zero.
    ZeroChunkSize,
}

impl core::fmt::Display for ChunkBuffersError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::LengthMismatch {
                buffer_index,
                expected,
                actual,
            } => write!(
                formatter,
                "chunk buffer {buffer_index} has length {actual}, expected {expected}"
            ),
            Self::ZeroChunkSize => write!(formatter, "chunk size must be greater than zero"),
        }
    }
}

impl std::error::Error for ChunkBuffersError {}

/// Failure of [`try_for_each_chunk_buffers_mut_enumerated_with`]: either the
/// buffers could not be partitioned, or the executor failed after work may
/// have started.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum TryChunkBuffersError {
    /// The buffers or chunk size were invalid; nothing ran.
    Buffers(ChunkBuffersError),
    /// The executor reported a failure, chiefly a panicking closure.
    Executor(ExecutorError),
}

impl From<ChunkBuffersError> for TryChunkBuffersError {
    fn from(error: ChunkBuffersError) -> Self {
        Self::Buffers(error)
    }
}

impl From<ExecutorError> for TryChunkBuffersError {
    fn from(error: ExecutorError) -> Self {
        Self::Executor(error)
    }
}

impl core::fmt::Display for TryChunkBuffersError {
    fn fmt(&self, formatter: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Buffers(error) => error.fmt(formatter),
            Self::Executor(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for TryChunkBuffersError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Buffers(error) => Some(error),
            Self::Executor(error) => Some(error),
        }
    }
}

/// Apply `f` to each consecutive `chunk_size`-element mutable chunk of `data` in
/// parallel, scheduled by policy `P`. The final chunk may be shorter.
///
/// Synchronous equivalent of rayon's `data.par_chunks_mut(chunk_size).for_each(f)`
/// — the natural shape for batched/lane-wise transforms.
///
/// # Panics
///
/// Panics if `chunk_size == 0`.
pub fn for_each_chunk_mut_with<P, T, F>(data: &mut [T], chunk_size: usize, f: F)
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(&mut [T]) + Send + Sync,
{
    completed(
        try_for_each_chunk_mut_with::<P, T, F>(data, chunk_size, f),
        "moirai global executor: for_each_chunk_mut_with",
    );
}

/// Apply `f(state, chunk)` to each consecutive mutable chunk, creating one
/// reusable state value per scheduled worker shard.
///
/// This is the scratch-buffer form of [`for_each_chunk_mut_with`]. It matches
/// the allocation discipline of Rayon-style `for_each_init`/`for_each_with`
/// loops: each worker shard initializes `S` once, then reuses it across a
/// static contiguous range of logical chunks assigned to that shard.
///
/// # Panics
///
/// Panics if `chunk_size == 0`.
pub fn for_each_chunk_mut_with_state<P, T, S, Init, F>(
    data: &mut [T],
    chunk_size: usize,
    init: Init,
    f: F,
) where
    P: ExecutionPolicy,
    T: Send,
    S: Send,
    Init: Fn() -> S + Send + Sync,
    F: Fn(&mut S, &mut [T]) + Send + Sync,
{
    completed(
        try_for_each_chunk_mut_with_state::<P, T, S, Init, F>(data, chunk_size, init, f),
        "moirai global executor: for_each_chunk_mut_with_state",
    );
}

/// Apply `f(state, chunk_index, chunk)` to each consecutive mutable chunk,
/// creating one reusable state value per scheduled worker shard.
///
/// Combines [`for_each_chunk_mut_enumerated_with`] and
/// [`for_each_chunk_mut_with_state`]: each worker shard initializes `S` once
/// and reuses it across its contiguous range of `(chunk_index, chunk)` pairs.
///
/// # Panics
///
/// Panics if `chunk_size == 0`.
pub fn for_each_chunk_mut_enumerated_with_state<P, T, S, Init, F>(
    data: &mut [T],
    chunk_size: usize,
    init: Init,
    f: F,
) where
    P: ExecutionPolicy,
    T: Send,
    S: Send,
    Init: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize, &mut [T]) + Send + Sync,
{
    completed(
        try_for_each_chunk_mut_enumerated_with_state::<P, T, S, Init, F>(data, chunk_size, init, f),
        "moirai global executor: for_each_chunk_mut_enumerated_with_state",
    );
}

/// Apply `f(index, chunks)` to matching chunks from a fixed set of distinct
/// mutable buffers, scheduled by policy `P`.
///
/// All buffers must have the same length and `chunk_size` must be non-zero.
/// Validation completes before any buffer is mutated. The final chunk may be
/// shorter than `chunk_size`; zero buffers or empty buffers (with
/// `chunk_size > 0`) are no-ops.
///
/// The fixed-size array and chunk derivation add no heap allocation after the
/// global executor is initialized. A first parallel call can allocate while
/// constructing that process-wide executor and its worker pool. The operation
/// lets callers fuse any homogeneous number of output-buffer passes without
/// adding another arity-specific operator.
///
/// # Examples
///
/// ```
/// use moirai_parallel::{
///     for_each_chunk_buffers_mut_enumerated_with, ChunkBuffersError, Sequential,
/// };
///
/// let mut left = [0_u32; 5];
/// let mut right = [0_u32; 5];
/// for_each_chunk_buffers_mut_enumerated_with::<Sequential, _, _, 2>(
///     [&mut left, &mut right],
///     2,
///     |chunk_index, [left, right]| {
///         left.fill(chunk_index as u32);
///         right.fill((chunk_index as u32) + 10);
///     },
/// )?;
///
/// assert_eq!(left, [0, 0, 1, 1, 2]);
/// assert_eq!(right, [10, 10, 11, 11, 12]);
/// # Ok::<(), ChunkBuffersError>(())
/// ```
///
/// # Errors
///
/// Returns [`ChunkBuffersError::LengthMismatch`] when a buffer length differs
/// from the first buffer's length, or [`ChunkBuffersError::ZeroChunkSize`] when
/// `chunk_size == 0`.
pub fn for_each_chunk_buffers_mut_enumerated_with<P, T, F, const N: usize>(
    buffers: [&mut [T]; N],
    chunk_size: usize,
    f: F,
) -> Result<(), ChunkBuffersError>
where
    P: ExecutionPolicy,
    T: Send,
    F: for<'chunk> Fn(usize, [&'chunk mut [T]; N]) + Send + Sync,
{
    match try_for_each_chunk_buffers_mut_enumerated_with::<P, T, F, N>(buffers, chunk_size, f) {
        Ok(()) => Ok(()),
        Err(TryChunkBuffersError::Buffers(error)) => Err(error),
        Err(TryChunkBuffersError::Executor(error)) => {
            completed::<()>(
                Err(error),
                "moirai global executor: for_each_chunk_buffers_mut_enumerated_with",
            );
            Ok(())
        }
    }
}

/// Check that `buffers` share one length and `chunk_size` is non-zero.
fn validate_buffers<T, const N: usize>(
    buffers: &[&mut [T]; N],
    chunk_size: usize,
) -> Result<(), ChunkBuffersError> {
    let length = buffers.first().map_or(0, |first| first.len());
    if let Some((buffer_index, actual)) =
        buffers
            .iter()
            .enumerate()
            .skip(1)
            .find_map(|(buffer_index, buffer)| {
                (buffer.len() != length).then_some((buffer_index, buffer.len()))
            })
    {
        return Err(ChunkBuffersError::LengthMismatch {
            buffer_index,
            expected: length,
            actual,
        });
    }
    if chunk_size == 0 {
        return Err(ChunkBuffersError::ZeroChunkSize);
    }
    Ok(())
}

/// Apply `f(index, a_chunk, b_chunk)` to paired `chunk_size`-element mutable
/// chunks of two **distinct**, equal-length buffers in parallel, scheduled by
/// policy `P`.
///
/// The two buffers must not alias.
///
/// # Panics
///
/// Panics if `a.len() != b.len()` or `chunk_size == 0`.
pub fn for_each_chunk_pair_mut_enumerated_with<P, A, B, F>(
    a: &mut [A],
    b: &mut [B],
    chunk_size: usize,
    f: F,
) where
    P: ExecutionPolicy,
    A: Send,
    B: Send,
    F: Fn(usize, &mut [A], &mut [B]) + Send + Sync,
{
    completed(
        try_for_each_chunk_pair_mut_enumerated_with::<P, A, B, F>(a, b, chunk_size, f),
        "moirai global executor: for_each_chunk_pair_mut_enumerated_with",
    );
}

/// Apply `f(index, a_chunk, b_chunk, c_chunk, d_chunk)` to four **distinct**
/// mutable buffers chunked identically, scheduled by policy `P`.
///
/// This is the four-buffer counterpart to
/// [`for_each_chunk_pair_mut_enumerated_with`]. It is intended for fused
/// statistics and stencil bookkeeping kernels where one authoritative pass
/// updates several output arrays without allocating intermediate tuples.
pub fn for_each_chunk_quad_mut_enumerated_with<P, A, B, C, D, F>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    d: &mut [D],
    chunk_size: usize,
    f: F,
) where
    P: ExecutionPolicy,
    A: Send,
    B: Send,
    C: Send,
    D: Send,
    F: Fn(usize, &mut [A], &mut [B], &mut [C], &mut [D]) + Send + Sync,
{
    completed(
        try_for_each_chunk_quad_mut_enumerated_with::<P, A, B, C, D, F>(a, b, c, d, chunk_size, f),
        "moirai global executor: for_each_chunk_quad_mut_enumerated_with",
    );
}

/// Apply `f(index, a_chunk, b_chunk, c_chunk)` to three **distinct** mutable
/// buffers chunked identically, scheduled by policy `P`.
///
/// This is the three-buffer counterpart to
/// [`for_each_chunk_pair_mut_enumerated_with`].
pub fn for_each_chunk_triple_mut_enumerated_with<P, A, B, C, F>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    chunk_size: usize,
    f: F,
) where
    P: ExecutionPolicy,
    A: Send,
    B: Send,
    C: Send,
    F: Fn(usize, &mut [A], &mut [B], &mut [C]) + Send + Sync,
{
    completed(
        try_for_each_chunk_triple_mut_enumerated_with::<P, A, B, C, F>(a, b, c, chunk_size, f),
        "moirai global executor: for_each_chunk_triple_mut_enumerated_with",
    );
}

/// Like [`for_each_chunk_mut_with`] but also passes the zero-based chunk index to
/// `f` (synchronous equivalent of
/// `data.par_chunks_mut(chunk_size).enumerate().for_each(f)`).
pub fn for_each_chunk_mut_enumerated_with<P, T, F>(data: &mut [T], chunk_size: usize, f: F)
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(usize, &mut [T]) + Send + Sync,
{
    completed(
        try_for_each_chunk_mut_enumerated_with::<P, T, F>(data, chunk_size, f),
        "moirai global executor: for_each_chunk_mut_enumerated_with",
    );
}
