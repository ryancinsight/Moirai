//! Parallel partitioning drivers for branded Melinoe cell slices.
//!
//! Each driver dispatches through an [`ExecutionPolicy`] rather than assuming
//! parallel is always right. The policy is a zero-sized type parameter, so the
//! decision is made once at compile time for [`crate::Sequential`]/[`Parallel`],
//! and costs one inlined comparison for [`crate::Adaptive`].
//!
//! The unprefixed `par_partition_*` functions keep the historical
//! always-parallel behaviour ([`Parallel`]) so existing callers are unaffected;
//! the `*_with_policy` variants let a caller state its body weight, and
//! [`crate::Adaptive`] is the right choice for a caller that knows neither.
//!
//! A pool-backed call refreshes Moirai's Melinoe registration before dispatch.
//! Applications that call Melinoe's `partition_*` functions directly should
//! call [`moirai_executor::initialize`] during startup first.

use std::{iter, num::NonZeroUsize};

use super::policy::{ExecutionPolicy, Parallel};
use crate::ops::dispatch::{completed, indexed, map_collect};
use melinoe::cell::MelinoeCell;
use melinoe::region::WriterShard;
use melinoe::sync::{PartitionPlan, PartitionPolicy};
use moirai_executor::initialize;

mod fallible;
pub use fallible::{
    try_par_partition_for_each, try_par_partition_for_each_with_plan,
    try_par_partition_for_each_with_policy, try_par_partition_map, try_par_partition_map_with_plan,
    try_par_partition_map_with_policy, try_par_partition_read_for_each_with_plan,
    try_par_partition_read_map_with_plan,
};

/// Split `cells` into disjoint shards of `chunk_size` and run `f` on each in parallel.
///
/// Disjoint partitions are processed concurrently on the Moirai thread pool using
/// its work-stealing scheduler, completely bypassing OS-thread spawning overhead.
///
/// This is [`par_partition_for_each_with_policy`] under [`Parallel`]: the pool is
/// entered for any non-empty region. Prefer the policy form when the per-element
/// body is cheap, since small regions lose to the dispatch cost — see
/// [`ADAPTIVE_PARALLEL_THRESHOLD`](super::policy::ADAPTIVE_PARALLEL_THRESHOLD).
#[inline]
pub fn par_partition_for_each<'brand, T, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) where
    T: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) + Send + Sync,
{
    completed(
        try_par_partition_for_each::<T, F>(cells, chunk_size, f),
        "moirai global executor: par_partition_for_each",
    );
}

/// Split `cells` into disjoint shards of `chunk_size` and run `f` on each,
/// parallelizing only when `P` permits it for this region size.
///
/// `P` is a zero-sized [`ExecutionPolicy`] marker. Select [`Parallel`] to always
/// use the pool, [`crate::Sequential`] to never use it, or [`crate::Adaptive`] to let the
/// element count decide. The shard boundaries are identical in every case;
/// callback execution order differs when work is distributed across workers.
#[inline]
pub fn par_partition_for_each_with_policy<'brand, P, T, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) + Send + Sync,
{
    completed(
        try_par_partition_for_each_with_policy::<P, T, F>(cells, chunk_size, f),
        "moirai global executor: par_partition_for_each",
    );
}

/// Split `cells` into disjoint shards according to `plan` and run `f` on each,
/// parallelizing only when `P` permits it for this region size.
///
/// Accepting `impl PartitionPolicy` monomorphizes `plan.chunk_len_for(n)` at the
/// call site (`FixedChunk`, `FixedParts`, `AvailableParallelism`). Unlike
/// [`par_partition_for_each_with_policy`] (which panics on `chunk_size == 0`),
/// zero-valued policies such as `FixedChunk::<0>` or `FixedParts::<0>` clamp to
/// `1` per [`PartitionPolicy`]'s contract.
#[inline]
pub fn par_partition_for_each_with_plan<'brand, P, T, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    plan: impl PartitionPolicy,
    f: F,
) where
    P: ExecutionPolicy,
    T: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) + Send + Sync,
{
    completed(
        try_par_partition_for_each_with_plan::<P, T, F>(cells, plan, f),
        "moirai global executor: par_partition_for_each",
    );
}

/// Split `cells` into disjoint shards of `chunk_size`, run `f` on each in parallel,
/// and collect the per-shard results into a `Vec<R>` in partition order.
///
/// This is [`par_partition_map_with_policy`] under [`Parallel`]; see
/// [`par_partition_for_each`] for why a caller with a cheap body should prefer
/// the policy form.
#[inline]
pub fn par_partition_map<'brand, T, R, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) -> Vec<R>
where
    T: Send,
    R: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) -> R + Send + Sync,
{
    completed(
        try_par_partition_map::<T, R, F>(cells, chunk_size, f),
        "moirai global executor: par_partition_map",
    )
}

/// Split `cells` into disjoint shards of `chunk_size`, run `f` on each, and
/// collect the per-shard results in partition order — parallelizing only when
/// `P` permits it for this region size.
///
/// Result slots are always in shard order regardless of whether the pool ran
/// them. Callback execution order may differ between policies.
#[inline]
pub fn par_partition_map_with_policy<'brand, P, T, R, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    chunk_size: usize,
    f: F,
) -> Vec<R>
where
    P: ExecutionPolicy,
    T: Send,
    R: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) -> R + Send + Sync,
{
    completed(
        try_par_partition_map_with_policy::<P, T, R, F>(cells, chunk_size, f),
        "moirai global executor: par_partition_map",
    )
}

/// Split `cells` into disjoint shards according to `plan`, run `f` on each, and
/// collect the per-shard results in partition order — parallelizing only when
/// `P` permits it for this region size.
///
/// Unlike [`par_partition_map_with_policy`] (which panics on `chunk_size == 0`),
/// zero-valued policies such as `FixedChunk::<0>` or `FixedParts::<0>` clamp to
/// `1` per [`PartitionPolicy`]'s contract.
#[inline]
pub fn par_partition_map_with_plan<'brand, P, T, R, F>(
    cells: &mut [MelinoeCell<'brand, T>],
    plan: impl PartitionPolicy,
    f: F,
) -> Vec<R>
where
    P: ExecutionPolicy,
    T: Send,
    R: Send,
    F: Fn(usize, WriterShard<'_, 'brand, T>) -> R + Send + Sync,
{
    completed(
        try_par_partition_map_with_plan::<P, T, R, F>(cells, plan, f),
        "moirai global executor: par_partition_map",
    )
}

/// Split `slice` into disjoint shared shards according to `plan` and run `f` on
/// each, parallelizing only when `P` permits it for this slice length.
///
/// Zero-valued policies such as `FixedChunk::<0>` or `FixedParts::<0>` clamp to
/// `1` per [`PartitionPolicy`]'s contract.
#[inline]
pub fn par_partition_read_for_each_with_plan<P, T, F>(slice: &[T], plan: impl PartitionPolicy, f: F)
where
    P: ExecutionPolicy,
    T: Sync,
    F: Fn(usize, &[T]) + Send + Sync,
{
    completed(
        try_par_partition_read_for_each_with_plan::<P, T, F>(slice, plan, f),
        "moirai global executor: par_partition_read_for_each",
    );
}

/// Split `slice` into disjoint shared shards according to `plan`, run `f` on
/// each, and collect the per-shard results in partition order — parallelizing
/// only when `P` permits it for this slice length.
///
/// Zero-valued policies such as `FixedChunk::<0>` or `FixedParts::<0>` clamp to
/// `1` per [`PartitionPolicy`]'s contract.
#[inline]
pub fn par_partition_read_map_with_plan<P, T, R, F>(
    slice: &[T],
    plan: impl PartitionPolicy,
    f: F,
) -> Vec<R>
where
    P: ExecutionPolicy,
    T: Sync,
    R: Send,
    F: Fn(usize, &[T]) -> R + Send + Sync,
{
    completed(
        try_par_partition_read_map_with_plan::<P, T, R, F>(slice, plan, f),
        "moirai global executor: par_partition_read_map",
    )
}
