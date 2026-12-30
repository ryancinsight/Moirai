//! Fallible forms of the element-wise and reduction operators.
//!
//! Each `try_` operator here is the body of the panicking operator of the same
//! name without the prefix; that one unwraps this result. They share the
//! [`dispatch`](super::dispatch) bridge, so a shutting-down executor runs the
//! work on the caller and the only errors left are failures after work may have
//! started — chiefly a panicking closure, reported as
//! [`ExecutorError::SpawnFailed`] with
//! [`TaskError::Panicked`](moirai_core::error::TaskError::Panicked).
//!
//! The policy's sequential path runs the closure directly on the caller, so a
//! panic there unwinds as it would in a plain loop.

use super::dispatch::{indexed, map_reduce};
use super::worker_chunk_size;
use crate::policy::{Decide, ExecutionPolicy};
use melinoe::MelinoeCell;
use melinoe::region::WriterShard;
use moirai_core::error::ExecutorError;
use moirai_core::error::ExecutorResult;

/// Apply `f` to every element of `data`, scheduled by policy `P`.
///
/// The fallible form of [`for_each_with`](super::for_each_with).
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when `f` panicked while the policy
/// ran it in parallel (on a worker, or on the caller after the executor refused
/// the work), or another executor error raised after work may have started.
pub fn try_for_each_with<P, T, F>(data: &[T], f: F) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Sync,
    F: Fn(&T) + Send + Sync,
{
    let n = data.len();
    if n == 0 {
        return Ok(());
    }
    if !Decide::<P>::elements(n) {
        data.iter().for_each(f);
        return Ok(());
    }
    let f = &f;
    indexed(n, move |i| f(&data[i]))
}

/// Apply `f` to every element of `data` in place, scheduled by policy `P`.
///
/// The fallible form of [`for_each_mut_with`](super::for_each_mut_with).
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_for_each_mut_with<P, T, F>(data: &mut [T], f: F) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(&mut T) + Send + Sync,
{
    let n = data.len();
    if n == 0 {
        return Ok(());
    }
    if !Decide::<P>::elements(n) {
        data.iter_mut().for_each(f);
        return Ok(());
    }
    let partitions =
        WriterShard::new(MelinoeCell::from_mut_slice(data)).par_chunks(worker_chunk_size(n));
    let tasks = partitions.len();
    let f = &f;
    indexed(tasks, move |c| {
        // SAFETY: the dispatch visits each index in `0..tasks` exactly once,
        // which is the contract `get_unchecked_chunk` documents; distinct
        // partitions name disjoint element ranges, so no two tasks form a
        // `&mut` to the same element. `data` is branded for the whole joined
        // call, so the view cannot outlive it.
        let mut shard = unsafe { partitions.get_unchecked_chunk(c) };
        for element in shard.iter_mut() {
            f(element);
        }
    })
}

/// Apply `f(index, &element)` to every element of `data`, scheduled by policy `P`.
///
/// The fallible form of [`enumerate_with`](super::enumerate_with).
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_enumerate_with<P, T, F>(data: &[T], f: F) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Sync,
    F: Fn(usize, &T) + Send + Sync,
{
    let n = data.len();
    if n == 0 {
        return Ok(());
    }
    if !Decide::<P>::elements(n) {
        data.iter().enumerate().for_each(|(i, x)| f(i, x));
        return Ok(());
    }
    let f = &f;
    indexed(n, move |i| f(i, &data[i]))
}

/// Apply `f(index, &mut element)` to every element of `data` in place,
/// scheduled by policy `P`.
///
/// The fallible form of [`enumerate_mut_with`](super::enumerate_mut_with).
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_enumerate_mut_with<P, T, F>(data: &mut [T], f: F) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(usize, &mut T) + Send + Sync,
{
    let n = data.len();
    if n == 0 {
        return Ok(());
    }
    if !Decide::<P>::elements(n) {
        data.iter_mut().enumerate().for_each(|(i, x)| f(i, x));
        return Ok(());
    }
    let chunk_size = worker_chunk_size(n);
    let partitions = WriterShard::new(MelinoeCell::from_mut_slice(data)).par_chunks(chunk_size);
    let tasks = partitions.len();
    let f = &f;
    indexed(tasks, move |c| {
        // Partition `c` covers the elements `[c * chunk_size, …)`.
        let start = c * chunk_size;
        // SAFETY: each index in `0..tasks` is visited exactly once; distinct
        // partitions are disjoint element ranges, so the element at absolute
        // index `start + offset` is touched by exactly one task. See
        // `try_for_each_mut_with`.
        let mut shard = unsafe { partitions.get_unchecked_chunk(c) };
        for (offset, element) in shard.iter_mut().enumerate() {
            f(start + offset, element);
        }
    })
}

/// Apply `f` to every index in `0..len` in parallel, scheduled by policy `P`.
///
/// The fallible form of [`for_each_index_with`](super::for_each_index_with).
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_for_each_index_with<P, F>(len: usize, f: F) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    F: Fn(usize) + Send + Sync,
{
    if len == 0 {
        return Ok(());
    }
    if !Decide::<P>::elements(len) {
        (0..len).for_each(f);
        return Ok(());
    }
    indexed(len, f)
}

/// Apply `f(state, index)` to every index in `0..len`, creating one reusable
/// state value per worker shard, scheduled by policy `P`.
///
/// The fallible form of [`for_each_index_with_state`](super::for_each_index_with_state).
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_for_each_index_with_state<P, S, Init, F>(
    len: usize,
    init: Init,
    f: F,
) -> ExecutorResult<()>
where
    P: ExecutionPolicy,
    S: Send,
    Init: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize) + Send + Sync,
{
    if len == 0 {
        return Ok(());
    }
    if !Decide::<P>::elements(len) {
        let mut state = init();
        for i in 0..len {
            f(&mut state, i);
        }
        return Ok(());
    }
    let workers = moirai_core::executor::logical_parallelism().min(len).max(1);
    let chunk = len.div_ceil(workers);
    let init_ref = &init;
    let f_ref = &f;
    indexed(workers, move |worker| {
        let start = worker.saturating_mul(chunk);
        if start >= len {
            return;
        }
        let end = start.saturating_add(chunk).min(len);
        let mut state = init_ref();
        for i in start..end {
            f_ref(&mut state, i);
        }
    })
}

/// Map-reduce over `data`, scheduled by policy `P`.
///
/// The fallible form of [`map_reduce_with`](super::map_reduce_with). `reduce`
/// must be associative and `identity` its neutral element, since chunk
/// boundaries and combination order are unspecified.
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_map_reduce_with<P, T, R, M, Rd>(
    data: &[T],
    identity: R,
    map: M,
    reduce: Rd,
) -> ExecutorResult<R>
where
    P: ExecutionPolicy,
    T: Sync,
    R: Send + Sync + Clone,
    M: Fn(&T) -> R + Send + Sync,
    Rd: Fn(R, R) -> R + Send + Sync,
{
    let n = data.len();
    if n == 0 || !Decide::<P>::elements(n) {
        let mut acc = identity;
        for item in data {
            acc = reduce(acc, map(item));
        }
        return Ok(acc);
    }
    let map = &map;
    // The executor folds each worker chunk locally (seeded by `identity`) then
    // combines chunk results, so `map` is per-element and `reduce` per-pair.
    map_reduce(n, identity, move |i| map(&data[i]), reduce)
}

/// Parallel fold-reduce over the index domain `0..len`, scheduled by policy `P`.
///
/// The fallible form of [`fold_reduce_with`](super::fold_reduce_with). Each
/// worker chunk creates one accumulator with `init()`, folds its indices into it
/// with `fold`, and the per-chunk accumulators are combined with `reduce`.
/// `reduce` must be associative; `init()` must yield its neutral element.
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_fold_reduce_with<P, A, Init, Fold, Red>(
    len: usize,
    init: Init,
    fold: Fold,
    reduce: Red,
) -> ExecutorResult<A>
where
    P: ExecutionPolicy,
    A: Send,
    Init: Fn() -> A + Send + Sync,
    Fold: Fn(A, usize) -> A + Send + Sync,
    Red: Fn(A, A) -> A,
{
    if len == 0 {
        return Ok(init());
    }
    if !Decide::<P>::elements(len) {
        let mut acc = init();
        for i in 0..len {
            acc = fold(acc, i);
        }
        return Ok(acc);
    }
    let workers = moirai_core::executor::logical_parallelism().max(1);
    let chunks = workers.min(len).max(1);
    let chunk = len.div_ceil(chunks);
    let mut slots: Vec<Option<A>> = (0..chunks).map(|_| None).collect();
    let partitions =
        WriterShard::new(MelinoeCell::from_mut_slice(slots.as_mut_slice())).par_chunks(1);
    let init_ref = &init;
    let fold_ref = &fold;
    indexed(chunks, move |ci| {
        let start = ci.saturating_mul(chunk);
        if start >= len {
            return;
        }
        let end = start.saturating_add(chunk).min(len);
        let mut acc = init_ref();
        for i in start..end {
            acc = fold_ref(acc, i);
        }
        // SAFETY: each `ci` in `0..chunks` is visited exactly once, and
        // partition `ci` is exactly slot `ci` (one cell per partition), so
        // every slot is written exactly once and no two tasks alias.
        let mut shard = unsafe { partitions.get_unchecked_chunk(ci) };
        if let Some(slot) = shard.get_mut(0) {
            *slot = Some(acc);
        }
    })?;
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        slots
            .into_iter()
            .flatten()
            .reduce(reduce)
            .unwrap_or_else(init)
    }))
    .map_err(|_| ExecutorError::SpawnFailed(moirai_core::error::TaskError::Panicked))
}

/// Parallel reduction over the index domain `0..len`, scheduled by policy `P`.
///
/// The fallible form of [`reduce_index_with`](super::reduce_index_with).
/// `map(i)` produces a value for index `i`; results are folded within and across
/// chunks with `reduce`, seeded by `identity` (which must be `reduce`'s neutral
/// element).
///
/// # Errors
///
/// As [`try_for_each_with`].
pub fn try_reduce_index_with<P, R, Map, Red>(
    len: usize,
    identity: R,
    map: Map,
    reduce: Red,
) -> ExecutorResult<R>
where
    P: ExecutionPolicy,
    R: Send + Sync + Clone,
    Map: Fn(usize) -> R + Send + Sync,
    Red: Fn(R, R) -> R + Send + Sync,
{
    if len == 0 || !Decide::<P>::elements(len) {
        let mut acc = identity;
        for i in 0..len {
            acc = reduce(acc, map(i));
        }
        return Ok(acc);
    }
    map_reduce(len, identity, map, reduce)
}

#[cfg(test)]
mod tests;
