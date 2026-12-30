//! Fallible forms of the chunk operators.
//!
//! Each `try_` operator is the body of the plain operator of the same name;
//! that one unwraps this result.

use super::*;
use crate::policy::Decide;
#[cfg(doc)]
use moirai_core::error::ExecutorError;
use moirai_core::error::ExecutorResult;

/// The fallible form of [`for_each_chunk_mut_with`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_for_each_chunk_mut_with<P, T, F>(
    data: &mut [T],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(&mut [T]) + Send + Sync,
{
    drive_chunks::<P, _, _>(
        SingleShards { data },
        chunk_size,
        "moirai global executor: for_each_chunk_mut_with",
        |_chunk_index, (chunk,)| f(chunk),
    )
}

/// The fallible form of [`for_each_chunk_mut_with_state`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_for_each_chunk_mut_with_state<P, T, S, Init, F>(
    data: &mut [T],
    chunk_size: usize,
    init: Init,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    S: Send,
    Init: Fn() -> S + Send + Sync,
    F: Fn(&mut S, &mut [T]) + Send + Sync,
{
    try_for_each_chunk_mut_enumerated_with_state::<P, T, S, Init, _>(
        data,
        chunk_size,
        init,
        |state, _chunk_index, chunk| f(state, chunk),
    )
}

/// The fallible form of [`for_each_chunk_mut_enumerated_with_state`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_for_each_chunk_mut_enumerated_with_state<P, T, S, Init, F>(
    data: &mut [T],
    chunk_size: usize,
    init: Init,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    S: Send,
    Init: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize, &mut [T]) + Send + Sync,
{
    assert!(
        chunk_size > 0,
        "moirai global executor: for_each_chunk_mut_enumerated_with_state: chunk_size must be greater than zero"
    );
    let n = data.len();
    if n == 0 {
        return Ok(());
    }
    let num_chunks = n.div_ceil(chunk_size);
    if !Decide::<P>::chunks(n, num_chunks) || num_chunks <= 1 {
        let mut state = init();
        for (chunk_index, chunk) in data.chunks_mut(chunk_size).enumerate() {
            f(&mut state, chunk_index, chunk);
        }
        return Ok(());
    }

    let workers = moirai_core::executor::logical_parallelism()
        .min(num_chunks)
        .max(1);
    let chunks_per_worker = num_chunks.div_ceil(workers);
    let partitions = WriterShard::new(MelinoeCell::from_mut_slice(data)).par_chunks(chunk_size);
    let init = &init;
    let f = &f;
    indexed(workers, move |worker| {
        let first_chunk = worker.saturating_mul(chunks_per_worker);
        let last_chunk = first_chunk
            .saturating_add(chunks_per_worker)
            .min(num_chunks);
        if first_chunk >= last_chunk {
            return;
        }
        let mut state = init();
        for chunk_index in first_chunk..last_chunk {
            // SAFETY: the worker ranges `first_chunk..last_chunk` partition
            // `0..num_chunks`, so each chunk index is visited by exactly one
            // worker and distinct indices name disjoint element ranges.
            let chunk = unsafe { partitions.get_unchecked_chunk(chunk_index) }.into_mut_slice();
            f(&mut state, chunk_index, chunk);
        }
    })
}

/// The fallible form of [`for_each_chunk_pair_mut_enumerated_with`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_for_each_chunk_pair_mut_enumerated_with<P, A, B, F>(
    a: &mut [A],
    b: &mut [B],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    A: Send,
    B: Send,
    F: Fn(usize, &mut [A], &mut [B]) + Send + Sync,
{
    drive_chunks::<P, _, _>(
        PairShards { a, b },
        chunk_size,
        "moirai global executor: for_each_chunk_pair_mut_enumerated_with",
        |chunk_index, (run_a, run_b)| f(chunk_index, run_a, run_b),
    )
}

/// The fallible form of [`for_each_chunk_quad_mut_enumerated_with`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_for_each_chunk_quad_mut_enumerated_with<P, A, B, C, D, F>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    d: &mut [D],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    A: Send,
    B: Send,
    C: Send,
    D: Send,
    F: Fn(usize, &mut [A], &mut [B], &mut [C], &mut [D]) + Send + Sync,
{
    drive_chunks::<P, _, _>(
        QuadShards { a, b, c, d },
        chunk_size,
        "moirai global executor: for_each_chunk_quad_mut_enumerated_with",
        |chunk_index, (run_a, run_b, run_c, run_d)| f(chunk_index, run_a, run_b, run_c, run_d),
    )
}

/// The fallible form of [`for_each_chunk_triple_mut_enumerated_with`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_for_each_chunk_triple_mut_enumerated_with<P, A, B, C, F>(
    a: &mut [A],
    b: &mut [B],
    c: &mut [C],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    A: Send,
    B: Send,
    C: Send,
    F: Fn(usize, &mut [A], &mut [B], &mut [C]) + Send + Sync,
{
    drive_chunks::<P, _, _>(
        TripleShards { a, b, c },
        chunk_size,
        "moirai global executor: for_each_chunk_triple_mut_enumerated_with",
        |chunk_index, (run_a, run_b, run_c)| f(chunk_index, run_a, run_b, run_c),
    )
}

/// The fallible form of [`for_each_chunk_mut_enumerated_with`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a closure panicked while the
/// policy ran it in parallel, or another executor error raised after work
/// may have started. Argument checks still panic, as in the plain form.
pub fn try_for_each_chunk_mut_enumerated_with<P, T, F>(
    data: &mut [T],
    chunk_size: usize,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(usize, &mut [T]) + Send + Sync,
{
    drive_chunks::<P, _, _>(
        SingleShards { data },
        chunk_size,
        "moirai global executor: for_each_chunk_mut_enumerated_with",
        |chunk_index, (chunk,)| f(chunk_index, chunk),
    )
}

/// The fallible form of
/// [`for_each_chunk_buffers_mut_enumerated_with`].
///
/// # Errors
///
/// Returns [`TryChunkBuffersError::Buffers`] when a buffer length differs from
/// the first buffer's or `chunk_size == 0`, before anything runs, and
/// [`TryChunkBuffersError::Executor`] when a closure panicked while the policy
/// ran it in parallel.
pub fn try_for_each_chunk_buffers_mut_enumerated_with<P, T, F, const N: usize>(
    buffers: [&mut [T]; N],
    chunk_size: usize,
    f: F,
) -> Result<(), TryChunkBuffersError>
where
    P: ExecutionPolicy,
    T: Send,
    F: for<'chunk> Fn(usize, [&'chunk mut [T]; N]) + Send + Sync,
{
    validate_buffers(&buffers, chunk_size)?;
    drive_chunks::<P, _, _>(
        BufferArray { buffers },
        chunk_size,
        "moirai global executor: for_each_chunk_buffers_mut_enumerated_with",
        f,
    )?;
    Ok(())
}
