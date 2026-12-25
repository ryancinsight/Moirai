use std::num::NonZeroUsize;

use melinoe::{MelinoeCell, region::WriterShard};
use moirai_core::error::ExecutorResult;

use super::dispatch::{completed, map_collect};
use super::worker_chunk_size;
use crate::policy::{Decide, ExecutionPolicy};

/// Map each element of `data` with `f`, collecting into a `Vec<R>` in order,
/// scheduled by policy `P`.
///
/// # Panics
///
/// Panics if `f` panicked; [`try_map_collect_with`] reports that as an
/// error. It also panics on an executor failure after work started, which the
/// `try_` form returns too.
pub fn map_collect_with<P, T, R, F>(data: &[T], f: F) -> Vec<R>
where
    P: ExecutionPolicy,
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Send + Sync,
{
    completed(
        try_map_collect_with::<P, _, _, _>(data, f),
        "moirai global executor: map_collect_with",
    )
}

/// The fallible form of [`map_collect_with`].
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`](moirai_core::error::ExecutorError::SpawnFailed)
/// when `f` panicked on a scheduled lane, or another executor error raised
/// after work may have started. Values already produced are dropped.
pub fn try_map_collect_with<P, T, R, F>(data: &[T], f: F) -> ExecutorResult<Vec<R>>
where
    P: ExecutionPolicy,
    T: Sync,
    R: Send,
    F: Fn(&T) -> R + Send + Sync,
{
    try_map_collect_index_with::<P, _, _>(data.len(), |index| f(&data[index]))
}

/// Map over `0..len`, collecting results in index order under policy `P`.
///
/// Use indexed mapping to access the same logical position in multiple inputs.
///
/// # Panics
///
/// Panics if `map` panicked; [`try_map_collect_index_with`] reports that as an
/// error. It also panics on an executor failure after work started, which the
/// `try_` form returns too.
pub fn map_collect_index_with<P, R, Map>(len: usize, map: Map) -> Vec<R>
where
    P: ExecutionPolicy,
    R: Send,
    Map: Fn(usize) -> R + Send + Sync,
{
    completed(
        try_map_collect_index_with::<P, _, _>(len, map),
        "moirai global executor: map_collect_index_with",
    )
}

/// The fallible form of [`map_collect_index_with`].
///
/// # Errors
///
/// As [`try_map_collect_with`].
pub fn try_map_collect_index_with<P, R, Map>(len: usize, map: Map) -> ExecutorResult<Vec<R>>
where
    P: ExecutionPolicy,
    R: Send,
    Map: Fn(usize) -> R + Send + Sync,
{
    if !Decide::<P>::elements(len) || len == 0 {
        return Ok((0..len).map(map).collect());
    }
    let chunk_size = NonZeroUsize::new(worker_chunk_size(len))
        .expect("invariant: each worker chunk holds at least one element");
    map_collect(len, chunk_size, |_, range| range.map(&map))
}

/// Map over `0..len` with one reusable state value per worker chunk, collecting
/// results in index order under policy `P`.
///
/// # Panics
///
/// Panics if `init` or `map` panicked; [`try_map_collect_index_with_state`]
/// reports that as an error.
pub fn map_collect_index_with_state<P, S, R, Init, Map>(len: usize, init: Init, map: Map) -> Vec<R>
where
    P: ExecutionPolicy,
    S: Send,
    R: Send,
    Init: Fn() -> S + Send + Sync,
    Map: Fn(&mut S, usize) -> R + Send + Sync,
{
    completed(
        try_map_collect_index_with_state::<P, _, _, _, _>(len, init, map),
        "moirai global executor: map_collect_index_with_state",
    )
}

/// The fallible form of [`map_collect_index_with_state`].
///
/// # Errors
///
/// As [`try_map_collect_with`].
pub fn try_map_collect_index_with_state<P, S, R, Init, Map>(
    len: usize,
    init: Init,
    map: Map,
) -> ExecutorResult<Vec<R>>
where
    P: ExecutionPolicy,
    S: Send,
    R: Send,
    Init: Fn() -> S + Send + Sync,
    Map: Fn(&mut S, usize) -> R + Send + Sync,
{
    if len == 0 {
        return Ok(Vec::new());
    }
    if !Decide::<P>::elements(len) {
        let mut state = init();
        return Ok((0..len).map(|i| map(&mut state, i)).collect());
    }
    let chunk_size = NonZeroUsize::new(worker_chunk_size(len))
        .expect("invariant: each worker chunk holds at least one element");
    let init = &init;
    let map = &map;
    map_collect(len, chunk_size, |_, range| {
        let mut state = init();
        range.map(move |i| map(&mut state, i))
    })
}

/// Map each element in place with `f(index, &mut element)`, collecting the
/// returned values in order under policy `P`.
///
/// # Panics
///
/// Panics if `f` panicked; [`try_map_collect_mut_with`] reports that as an
/// error. It also panics on an executor failure after work started, which the
/// `try_` form returns too.
pub fn map_collect_mut_with<P, T, R, F>(data: &mut [T], f: F) -> Vec<R>
where
    P: ExecutionPolicy,
    T: Send,
    R: Send,
    F: Fn(usize, &mut T) -> R + Send + Sync,
{
    completed(
        try_map_collect_mut_with::<P, _, _, _>(data, f),
        "moirai global executor: map_collect_mut_with",
    )
}

/// The fallible form of [`map_collect_mut_with`].
///
/// # Errors
///
/// As [`try_map_collect_with`].
pub fn try_map_collect_mut_with<P, T, R, F>(data: &mut [T], f: F) -> ExecutorResult<Vec<R>>
where
    P: ExecutionPolicy,
    T: Send,
    R: Send,
    F: Fn(usize, &mut T) -> R + Send + Sync,
{
    let len = data.len();
    if !Decide::<P>::elements(len) || len == 0 {
        return Ok(data.iter_mut().enumerate().map(|(i, x)| f(i, x)).collect());
    }
    let chunk_size = NonZeroUsize::new(worker_chunk_size(len))
        .expect("invariant: each worker chunk holds at least one element");
    let partitions =
        WriterShard::new(MelinoeCell::from_mut_slice(data)).par_chunks(chunk_size.get());
    let f = &f;
    // Input partitions and output chunks share `len` and `chunk_size`, so
    // output chunk `index` is input partition `index`.
    map_collect(len, chunk_size, |index, range| {
        // SAFETY: `map_collect` runs each chunk index exactly once, the
        // contract `get_unchecked_chunk` documents, and distinct partitions
        // are disjoint element ranges.
        let shard = unsafe { partitions.get_unchecked_chunk(index) }.into_mut_slice();
        shard
            .iter_mut()
            .zip(range)
            .map(move |(item, position)| f(position, item))
    })
}

#[cfg(test)]
mod tests;
