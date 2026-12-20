use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

// Recursion depth well past any worker count. Under a runtime whose waiters
// park instead of helping, the forked halves have nobody left to run them
// and the sort never returns, so a regression trips nextest's terminate
// bound rather than failing an assertion. The deterministic single-worker
// proof lives at the scheduler layer, where the scope contract is owned
// (ADR-019); this input is what the sort itself can constrain, since it
// runs on the process-wide executor.
#[test]
fn deep_recursion_completes() {
    let mut data: Vec<u64> = (0..1_048_576u64).rev().collect();
    let grain = fork_grain(global(), data.len(), STABLE_SEQUENTIAL_THRESHOLD);
    par_merge_sort_impl(global(), &mut data, &u64::cmp, grain);

    assert!(
        data.windows(2).all(|pair| pair[0] <= pair[1]),
        "the sort must both finish and order the slice"
    );
}

#[test]
fn deep_unstable_recursion_completes() {
    let mut data: Vec<u64> = (0..1_048_576u64).rev().collect();
    let grain = fork_grain(global(), data.len(), UNSTABLE_SEQUENTIAL_THRESHOLD);
    par_sort_unstable_by_impl(global(), &mut data, &u64::cmp, grain);

    assert!(
        data.windows(2).all(|pair| pair[0] <= pair[1]),
        "the sort must both finish and order the slice"
    );
}

// A scheduler that refuses the forked half must not lose it. Sorting
// against a shut-down executor makes every fork take the refusal arm, so
// the whole recursion falls back to the caller's lane: slower, still
// correct. A refusal arm that dropped the half instead would leave the
// slice unsorted at every level.
#[test]
fn refused_forks_run_on_the_caller() {
    let mut executor =
        moirai_executor::HybridExecutor::new(moirai_core::executor::ExecutorConfig {
            worker_threads: 2,
            ..moirai_core::executor::ExecutorConfig::default()
        })
        .expect("build a local executor");
    executor.shutdown().expect("shut the local executor down");
    assert!(
        executor.scope::<SyncTask, _>(|_| Ok(())).is_err(),
        "precondition: the executor must refuse scopes, or the sorts below \
         never reach the refusal arm"
    );

    let mut data: Vec<u64> = (0..16_384u64).rev().collect();
    par_merge_sort_impl(&executor, &mut data, &u64::cmp, STABLE_SEQUENTIAL_THRESHOLD);
    assert!(
        data.windows(2).all(|pair| pair[0] <= pair[1]),
        "a refused fork must still sort its half on the caller"
    );

    let mut data: Vec<u64> = (0..65_536u64).rev().collect();
    par_sort_unstable_by_impl(
        &executor,
        &mut data,
        &u64::cmp,
        UNSTABLE_SEQUENTIAL_THRESHOLD,
    );
    assert!(
        data.windows(2).all(|pair| pair[0] <= pair[1]),
        "a refused fork must still sort its half on the caller"
    );
}

// Sorts entered from *inside* a scheduler worker: the nested case, where a
// waiter that parks removes the last runner from the pool. Several of them
// run at once so the workers are saturated before any of them forks.
#[test]
fn nested_sorts_complete_from_scheduler_workers() {
    const SORTS: usize = 8;

    let mut inputs: Vec<Vec<u64>> = (0..SORTS).map(|_| (0..65_536u64).rev().collect()).collect();

    let slots: Vec<crate::base::SendPtr<Vec<u64>>> = inputs
        .iter_mut()
        .map(|input| crate::base::SendPtr(input as *mut Vec<u64>))
        .collect();

    moirai_executor::global()
        .for_each_indexed::<SyncTask, _>(SORTS, |index| {
            // Safety: each index owns exactly one element of `inputs`, and
            // `for_each_indexed` joins every invocation before returning,
            // so the borrows are disjoint and end before `inputs` is read.
            let data = unsafe { &mut *slots[index].as_ptr() };
            par_merge_sort_impl(
                global(),
                data.as_mut_slice(),
                &u64::cmp,
                STABLE_SEQUENTIAL_THRESHOLD,
            );
        })
        .expect("nested sort fan-out must complete");

    for input in &inputs {
        assert!(
            input.windows(2).all(|pair| pair[0] <= pair[1]),
            "every nested sort must both finish and order its slice"
        );
    }
}

// The merge step in isolation: one thread, no scheduler, so a pointer
// derived from the slice and then invalidated by a later reborrow of it
// fails here deterministically under Miri. Equal keys pin stability: on a
// tie the left run's element must come first.
#[test]
fn merge_interleaves_two_sorted_runs_stably() {
    let mut v = vec![
        KeyVal { key: 1, val: 0 },
        KeyVal { key: 3, val: 1 },
        KeyVal { key: 5, val: 2 },
        KeyVal { key: 1, val: 3 },
        KeyVal { key: 3, val: 4 },
        KeyVal { key: 4, val: 5 },
    ];

    merge(&mut v, 3, &|a, b| a.key.cmp(&b.key));

    let order: Vec<(i32, usize)> = v.iter().map(|item| (item.key, item.val)).collect();
    assert_eq!(order, [(1, 0), (1, 3), (3, 1), (3, 4), (4, 5), (5, 2)]);
}

#[test]
fn test_sorting_empty_and_single() {
    let mut v: Vec<i32> = vec![];
    v.par_sort();
    assert!(v.is_empty());

    let mut v = vec![42];
    v.par_sort();
    assert_eq!(v, vec![42]);

    let mut v: Vec<i32> = vec![];
    v.par_sort_unstable();
    assert!(v.is_empty());

    let mut v = vec![42];
    v.par_sort_unstable();
    assert_eq!(v, vec![42]);
}

#[test]
fn test_sorting_already_sorted_and_reverse() {
    let mut v = vec![1, 2, 3, 4, 5, 6];
    v.par_sort();
    assert_eq!(v, vec![1, 2, 3, 4, 5, 6]);

    let mut v = vec![6, 5, 4, 3, 2, 1];
    v.par_sort();
    assert_eq!(v, vec![1, 2, 3, 4, 5, 6]);

    let mut v = vec![1, 2, 3, 4, 5, 6];
    v.par_sort_unstable();
    assert_eq!(v, vec![1, 2, 3, 4, 5, 6]);

    let mut v = vec![6, 5, 4, 3, 2, 1];
    v.par_sort_unstable();
    assert_eq!(v, vec![1, 2, 3, 4, 5, 6]);
}

#[test]
fn test_sorting_duplicates() {
    let mut v = vec![2, 2, 1, 1, 3, 3, 2, 2];
    v.par_sort();
    assert_eq!(v, vec![1, 1, 2, 2, 2, 2, 3, 3]);

    let mut v = vec![2, 2, 1, 1, 3, 3, 2, 2];
    v.par_sort_unstable();
    assert_eq!(v, vec![1, 1, 2, 2, 2, 2, 3, 3]);
}

#[test]
fn test_sorting_large_random() {
    // Simple deterministic LCG random generator for testing

    let mut seed: u64 = 12345;
    let mut random_u32 = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as u32
    };

    let mut original = Vec::new();
    for _ in 0..5000 {
        original.push(random_u32() % 10000);
    }

    let mut v1 = original.clone();
    v1.par_sort();
    let mut expected = original.clone();
    expected.sort();
    assert_eq!(v1, expected);

    let mut v2 = original.clone();
    v2.par_sort_unstable();
    assert_eq!(v2, expected);
}

#[derive(Debug, Eq, PartialEq)]
struct KeyVal {
    key: i32,
    val: usize,
}

#[test]
fn test_sorting_stability() {
    let mut v = vec![
        KeyVal { key: 2, val: 0 },
        KeyVal { key: 1, val: 1 },
        KeyVal { key: 2, val: 2 },
        KeyVal { key: 1, val: 3 },
        KeyVal { key: 3, val: 4 },
        KeyVal { key: 2, val: 5 },
    ];

    // Stable sort by key
    v.par_sort_by(|a, b| a.key.cmp(&b.key));

    assert_eq!(
        v,
        vec![
            KeyVal { key: 1, val: 1 },
            KeyVal { key: 1, val: 3 },
            KeyVal { key: 2, val: 0 },
            KeyVal { key: 2, val: 2 },
            KeyVal { key: 2, val: 5 },
            KeyVal { key: 3, val: 4 },
        ]
    );
}

#[test]
fn test_sorting_by_key() {
    let mut v = [KeyVal { key: 2, val: 0 }, KeyVal { key: 1, val: 1 }];
    v.par_sort_by_key(|item| item.key);
    assert_eq!(v[0].key, 1);
    assert_eq!(v[1].key, 2);

    let mut v = [KeyVal { key: 2, val: 0 }, KeyVal { key: 1, val: 1 }];
    v.par_sort_unstable_by_key(|item| item.key);
    assert_eq!(v[0].key, 1);
    assert_eq!(v[1].key, 2);
}

static DROP_COUNT: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone, Eq, PartialEq)]
struct TrackedItem(i32);

impl Drop for TrackedItem {
    fn drop(&mut self) {
        DROP_COUNT.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn test_panic_safety_no_double_drop() {
    DROP_COUNT.store(0, Ordering::SeqCst);

    let mut v = vec![
        TrackedItem(3),
        TrackedItem(1),
        TrackedItem(2),
        TrackedItem(4),
    ];

    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        v.par_sort_by(|a, b| {
            if a.0 == 2 || b.0 == 2 {
                panic!("simulated comparator panic");
            }
            a.0.cmp(&b.0)
        });
    }));

    let payload = result.expect_err("a panicking comparator must unwind to the caller");
    assert_eq!(
        payload.downcast_ref::<&str>(),
        Some(&"simulated comparator panic")
    );
    // Verify drop count matches number of elements exactly once when vector is dropped
    drop(v);
    assert_eq!(DROP_COUNT.load(Ordering::SeqCst), 4);
}

#[test]
fn unstable_sort_handles_middle_pivot_killer_within_n_log_n() {
    const N: usize = 65_536;
    let mut killer: Vec<u64> = (0..N)
        .map(|i| u64::try_from(i).expect("index fits in u64"))
        .collect();
    // Reverse the middle-pivot partition swaps so `v[len / 2]` would yield a
    // 0/len-1 split at every level without ninther selection and depth limit.
    for start in (0..(N - 1)).rev() {
        killer.swap(start, start + (N - start) / 2);
    }

    let comparisons = AtomicUsize::new(0);
    par_sort_unstable_by_impl(
        global(),
        &mut killer,
        &|a, b| {
            comparisons.fetch_add(1, Ordering::Relaxed);
            a.cmp(b)
        },
        1024,
    );

    assert!(killer.windows(2).all(|pair| pair[0] <= pair[1]));
    let budget = 40 * N * 16;
    let actual = comparisons.load(Ordering::Relaxed);
    assert!(
        actual <= budget,
        "expected O(n log n) comparisons <= {budget}, got {actual}"
    );
}

#[test]
fn unstable_sort_handles_duplicates_and_zero_depth_limit() {
    const N: usize = 65_536;
    let mut equal = vec![7_u64; N];
    par_sort_unstable_by_impl(global(), &mut equal, &u64::cmp, 1024);
    assert!(equal.iter().all(|&value| value == 7));

    let mut alternating: Vec<u64> = (0..N)
        .map(|i| u64::try_from(i % 2).expect("remainder fits in u64"))
        .collect();
    par_sort_unstable_by_impl(global(), &mut alternating, &u64::cmp, 1024);
    assert!(alternating.windows(2).all(|pair| pair[0] <= pair[1]));

    let mut fallback: Vec<u64> = (0..512_u64).rev().collect();
    par_sort_unstable_bounded(global(), &mut fallback, &u64::cmp, 64, 0);
    assert!(fallback.windows(2).all(|pair| pair[0] <= pair[1]));
}
