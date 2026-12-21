//! Allocation ceilings for the type-erased chunk and split orchestration.
//!
//! The orchestration behind the split drive, the execution contexts and
//! `ParallelIter::reduce` runs through `dyn` calls and shared slot helpers.
//! These ceilings are the counts the generic versions made (fewer for
//! `ParallelIter::reduce`, which no longer builds an identity vector or a
//! chunk list), so moving work behind the erased calls cannot add an
//! allocation unnoticed.

use super::support::allocations_of;
use moirai_iter::parallel::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};
use moirai_iter::{AsyncContext, ParallelContext, iter_ops::ParallelIter};

/// Above the split-drive threshold, so every owned and borrowed source splits.
const LEN: usize = 100_000;
/// Context chunk and batch size: 100 chunks of `LEN`.
const CHUNK: usize = 1_000;
const CHUNKS: usize = LEN / CHUNK;

fn input() -> Vec<u64> {
    (0..LEN as u64).collect()
}

fn lane_count() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

#[test]
fn split_drive_allocates_only_the_split_half_and_scope_job() {
    // The input, the moved right half, and the scope's one job.
    let (sum, owned) = allocations_of(|| {
        input()
            .into_par_iter()
            .map(|value| value * 2)
            .reduce(|left, right| left.wrapping_add(right))
    });
    assert_eq!(
        sum,
        Some((0..LEN as u64).map(|value| value * 2).sum::<u64>())
    );
    assert!(owned <= 3, "owned split drive allocated {owned} times");

    // The same plus the shared stop flag.
    let (found, short_circuit) =
        allocations_of(|| input().into_par_iter().any(|value| *value == 7));
    assert!(found);
    assert!(
        short_circuit <= 4,
        "short-circuiting split drive allocated {short_circuit} times"
    );

    // A borrowed split copies nothing, so only the scope's job is left.
    let data = input();
    let (sum, borrowed) = allocations_of(|| {
        data.par_iter()
            .map(|value| value * 2)
            .reduce(|left, right| left.wrapping_add(right))
    });
    assert_eq!(
        sum,
        Some((0..LEN as u64).map(|value| value * 2).sum::<u64>())
    );
    assert!(
        borrowed <= 1,
        "borrowed split drive allocated {borrowed} times"
    );
}

#[test]
fn parallel_context_allocates_chunks_one_slot_vector_and_the_output() {
    let context = ParallelContext::with_chunk_size(CHUNK);
    // The input, the chunk list, one vector per chunk and the slot vector.
    let fixed = 1 + 1 + CHUNKS + 1;

    let (mapped, map) = allocations_of(|| context.execute_iter(input(), |value| value + 1));
    assert_eq!(mapped.expect("map").len(), LEN);
    assert!(map <= fixed + 1, "chunked map allocated {map} times");

    let (kept, filter) = allocations_of(|| context.execute_filter(input(), |value| value % 3 == 0));
    assert_eq!(kept.expect("filter").len(), LEN.div_ceil(3));
    assert!(
        filter <= fixed + 1,
        "chunked filter allocated {filter} times"
    );

    let (sum, reduce) =
        allocations_of(|| context.execute_reduce(input(), |left, right| left.wrapping_add(right)));
    assert_eq!(sum.expect("reduce"), Some((0..LEN as u64).sum::<u64>()));
    assert!(reduce <= fixed, "chunked reduce allocated {reduce} times");
}

#[test]
fn async_context_allocates_batches_one_slot_vector_the_output_and_lane_jobs() {
    let context = AsyncContext::with_batch_size(CHUNK);
    // As the parallel context, plus at most one job per lane and the scope.
    let ceiling = 1 + 1 + CHUNKS + 1 + 1 + lane_count() + 1;
    // The blocking lane starts its worker threads on first use, and a
    // thread start allocates. Warm it up so the ceiling counts only the
    // orchestration, not process-wide start-up.
    for _ in 0..4 {
        assert_eq!(
            context
                .execute_iter(input(), |value| value + 1)
                .expect("warm-up map")
                .len(),
            LEN
        );
    }

    let (mapped, allocations) = allocations_of(|| context.execute_iter(input(), |value| value + 1));
    assert_eq!(mapped.expect("map").len(), LEN);
    assert!(
        allocations <= ceiling,
        "blocking-lane map allocated {allocations} times"
    );
}

#[test]
fn parallel_iter_reduce_allocates_only_the_result_slots() {
    // The input and, on the chunked path, one slot vector. Identities are
    // cloned on the lanes and chunks found by index, so neither a per-call
    // identity vector nor a chunk list is allocated.
    let (sum, allocations) = allocations_of(|| {
        ParallelIter::new((0..1_000_000_u64).collect())
            .reduce(0, |accumulator, value| accumulator.wrapping_add(*value))
    });
    assert_eq!(sum, (0..1_000_000_u64).sum::<u64>());
    assert!(
        allocations <= 2,
        "ParallelIter::reduce allocated {allocations} times"
    );
}
