//! Warm allocation contract for the entry points that derive a worker count.
//!
//! `for_each_chunk_mut_with_state` and `fold_reduce_with` used to call
//! `themis::CpuTopology::detect()` on every invocation to read one number.
//! That materializes the whole NUMA and cache-level description: 77
//! allocations totalling 16,480 bytes per call on a 24-processor host. The
//! count is a process constant, so it is now derived once by
//! `moirai_core::executor::logical_parallelism`.
//!
//! Uses `mnemosyne::counting::CountingAllocator` so each test's `measure`
//! window counts only the calling thread's allocations without a mutex or
//! separate integration-test binaries.

use mnemosyne::counting::{CountingAllocator, measure};
use moirai_parallel::{Parallel, fold_reduce_with, for_each_chunk_mut_with_state};
use std::alloc::System;

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

fn traverse_chunks(data: &mut [u64]) {
    for_each_chunk_mut_with_state::<Parallel, _, _, _, _>(
        data,
        256,
        || 0u64,
        |state, chunk| {
            for value in chunk.iter_mut() {
                *value += 1;
            }
            *state += chunk.len() as u64;
        },
    );
}

fn reduce_indices(len: usize) -> u64 {
    fold_reduce_with::<Parallel, u64, _, _, _>(
        len,
        || 0u64,
        |accumulator, index| accumulator + index as u64,
        |left, right| left + right,
    )
}

#[test]
fn warmed_chunk_state_traversal_allocates_nothing() {
    let mut data = vec![0u64; 65_536];
    traverse_chunks(&mut data);

    let ((), delta) = measure(|| traverse_chunks(&mut data));
    let allocations = delta.allocations + delta.reallocations;

    assert_eq!(
        allocations, 0,
        "warmed traversal must allocate nothing; a per-call CpuTopology::detect cost 77 allocations here"
    );
    assert!(
        data.iter().all(|&value| value == 2),
        "both traversals must visit every element exactly once"
    );
}

#[test]
fn warmed_fold_reduce_allocates_only_its_result_slots() {
    // `fold_reduce_with` owns one `Vec<Option<A>>` of per-worker slots, which
    // is its result storage, not worker-count derivation. Pinning a small
    // bound distinguishes the two: deriving the count from a topology probe
    // added 77 allocations on top of this.
    const LEN: usize = 65_536;
    let warm = reduce_indices(LEN);

    let (repeated, delta) = measure(|| reduce_indices(LEN));
    let allocations = delta.allocations + delta.reallocations;

    assert_eq!(repeated, warm, "the reduction is unchanged by warming");
    assert_eq!(
        repeated,
        (0..LEN as u64).sum::<u64>(),
        "the reduction sums every index exactly once"
    );
    assert!(
        allocations <= 4,
        "warmed fold-reduce allocated {allocations} times; only its result slots may allocate, so anything larger is worker-count derivation creeping back"
    );
}
