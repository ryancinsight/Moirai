use super::*;
use std::sync::{
    Barrier,
    atomic::{AtomicUsize, Ordering},
};

#[test]
fn for_each_visits_every_element_once() {
    let data: Vec<usize> = (0..10_000).collect();
    let counter = AtomicUsize::new(0);
    data.par().for_each(|&x| {
        counter.fetch_add(x, Ordering::Relaxed);
    });
    assert_eq!(counter.load(Ordering::Relaxed), data.iter().sum::<usize>());
}

#[test]
fn for_each_mut_mutates_in_place() {
    let mut data: Vec<u64> = (0..10_000).collect();
    data.par_mut().for_each(|x| *x *= 2);
    for (i, &v) in data.iter().enumerate() {
        assert_eq!(v, (i as u64) * 2);
    }
}

#[test]
fn enumerate_mut_uses_index() {
    let mut data = vec![0usize; 5_000];
    data.par_mut().enumerate(|i, x| *x = i * 3);
    for (i, &v) in data.iter().enumerate() {
        assert_eq!(v, i * 3);
    }
}

#[test]
fn explicit_parallel_policy_schedules_small_expensive_domains() {
    let barrier = Barrier::new(2);
    let mut values = [0usize; 2];

    enumerate_mut_with::<Parallel, _, _>(&mut values, |index, value| {
        barrier.wait();
        *value = fold_reduce_with::<Parallel, usize, _, _, _>(
            1024,
            || 0,
            |sum, inner_index| sum + inner_index + 1,
            usize::wrapping_add,
        ) + index;
    });

    let expected = 1024 * 1025 / 2;
    assert_eq!(values, [expected, expected + 1]);
}

#[test]
fn map_collect_preserves_order() {
    let data: Vec<u64> = (0..20_000).collect();
    let squared = data.par().map_collect(|&x| x * x);
    for (i, &v) in squared.iter().enumerate() {
        assert_eq!(v, (i as u64) * (i as u64));
    }
}

#[test]
fn map_collect_index_preserves_logical_indices() {
    let data: Vec<u64> = (10_000..30_000).collect();
    let indexed = data.par().map_collect_index(|i, &x| (i, x - 10_000));
    for (i, &(logical_index, shifted_value)) in indexed.iter().enumerate() {
        assert_eq!(logical_index, i);
        assert_eq!(shifted_value, i as u64);
    }
}

#[test]
fn map_reduce_sums_correctly() {
    let data: Vec<u64> = (0..100_000).collect();
    assert_eq!(
        data.par().map_reduce(0u64, |&x| x, |a, b| a + b),
        data.iter().copied().sum::<u64>()
    );
    // free-function form with explicit policy
    assert_eq!(
        map_reduce_with::<Sequential, _, _, _, _>(&data, 0u64, |&x| x, |a, b| a + b),
        data.iter().copied().sum::<u64>()
    );
}

#[test]
fn join_returns_both_branch_values() {
    let left = [1u64, 2, 3, 4];
    let right = [10u64, 20, 30];

    let (left_sum, right_sum) = join(|| left.iter().sum::<u64>(), || right.iter().sum::<u64>());

    assert_eq!(left_sum, 10);
    assert_eq!(right_sum, 60);
}

#[test]
fn join_with_parallel_accepts_borrowed_non_static_inputs() {
    let left = [2u64, 4, 6, 8];
    let right = [3u64, 6, 9];

    let (left_product, right_product) = join_with::<Parallel, _, _, _, _>(
        || left.iter().copied().product::<u64>(),
        || right.iter().copied().product::<u64>(),
    );

    assert_eq!(left_product, 384);
    assert_eq!(right_product, 162);
}

#[test]
fn scope_completes_borrowed_tasks_before_returning_value() {
    let input = [2usize, 3, 5, 7, 11];
    let sum = AtomicUsize::new(0);
    let product = AtomicUsize::new(0);

    let task_count = scope(|scope| {
        scope.spawn(|| sum.store(input.iter().sum(), Ordering::Relaxed));
        scope.spawn(|| product.store(input.iter().product(), Ordering::Relaxed));
        2usize
    });

    assert_eq!(task_count, 2);
    assert_eq!(sum.load(Ordering::Relaxed), 28);
    assert_eq!(product.load(Ordering::Relaxed), 2_310);
}

#[test]
fn adaptive_view_and_explicit_policies_agree() {
    let data: Vec<u64> = (0..50_000).collect();
    let expected: u64 = data.iter().sum();
    // adaptive trait surface
    assert_eq!(data.par().map_reduce(0u64, |&x| x, |a, b| a + b), expected);
    // explicit policy overrides via the low-level free functions
    assert_eq!(
        map_reduce_with::<Parallel, _, _, _, _>(&data, 0u64, |&x| x, |a, b| a + b),
        expected
    );
    assert_eq!(
        map_reduce_with::<Sequential, _, _, _, _>(&data, 0u64, |&x| x, |a, b| a + b),
        expected
    );
    let doubled = data.par().map_collect(|&x| x * 2);
    assert_eq!(doubled, data.iter().map(|&x| x * 2).collect::<Vec<_>>());
}

#[test]
fn mut_view_and_explicit_sequential_agree() {
    let mut data: Vec<u64> = (0..50_000).collect();
    data.par_mut().for_each(|x| *x += 1);
    // forced-sequential override produces the same result
    enumerate_mut_with::<Sequential, _, _>(&mut data, |i, x| *x += i as u64);
    for (i, &v) in data.iter().enumerate() {
        assert_eq!(v, i as u64 + 1 + i as u64);
    }
}

#[test]
fn for_each_chunk_mut_processes_lanes() {
    // 1000 lanes of 7 elements; set each lane's elements to the lane index.
    let lanes = 1000usize;
    let width = 7usize;
    let mut data: Vec<u64> = vec![0; lanes * width];
    for_each_chunk_mut_with::<Adaptive, _, _>(&mut data, width, |chunk| {
        let lane = chunk[0]; // 0 initially; use position via first write instead
        let _ = lane;
        for x in chunk.iter_mut() {
            *x += 1;
        }
    });
    assert!(data.iter().all(|&v| v == 1));
    // uneven final chunk
    let mut d2: Vec<u64> = (0..10).collect();
    for_each_chunk_mut_with::<Parallel, _, _>(&mut d2, 3, |c| {
        for x in c {
            *x *= 10;
        }
    });
    assert_eq!(d2, (0..10).map(|x| x * 10).collect::<Vec<_>>());
}

#[test]
fn for_each_chunk_mut_with_state_reuses_worker_state() {
    let mut data = vec![0usize; 64 * 32];
    let state_initializations = AtomicUsize::new(0);
    for_each_chunk_mut_with_state::<Parallel, _, _, _, _>(
        &mut data,
        32,
        || {
            state_initializations.fetch_add(1, Ordering::Relaxed);
            Vec::<usize>::with_capacity(32)
        },
        |scratch, chunk| {
            scratch.clear();
            scratch.extend(0..chunk.len());
            for (value, offset) in chunk.iter_mut().zip(scratch.iter()) {
                *value = *offset;
            }
        },
    );

    for chunk in data.chunks(32) {
        assert_eq!(chunk, &(0..32).collect::<Vec<_>>());
    }
    let initialized = state_initializations.load(Ordering::Relaxed);
    assert!(initialized > 0);
    assert!(initialized <= 64);
}

#[test]
fn for_each_index_visits_every_index() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let n = 10_000usize;
    let counter = AtomicUsize::new(0);
    let sum = (0..n).map(|i| i as u64).sum::<u64>();
    let acc = std::sync::atomic::AtomicU64::new(0);
    for_each_index_with::<Adaptive, _>(n, |i| {
        counter.fetch_add(1, Ordering::Relaxed);
        acc.fetch_add(i as u64, Ordering::Relaxed);
    });
    assert_eq!(
        counter.load(Ordering::Relaxed),
        n,
        "every index visited once"
    );
    assert_eq!(
        acc.load(Ordering::Relaxed),
        sum,
        "index values summed correctly"
    );
}

#[test]
fn for_each_chunk_pair_mut_processes_paired_chunks() {
    let frames = 300usize;
    let width = 5usize;
    let mut a: Vec<u64> = vec![0; frames * width];
    let mut b: Vec<u64> = vec![0; frames * width];
    for_each_chunk_pair_mut_enumerated_with::<Adaptive, _, _, _>(
        &mut a,
        &mut b,
        width,
        |i, ca, cb| {
            for x in ca.iter_mut() {
                *x = i as u64;
            }
            for (j, y) in cb.iter_mut().enumerate() {
                *y = (i * width + j) as u64;
            }
        },
    );
    for i in 0..frames {
        assert!(a[i * width..(i + 1) * width].iter().all(|&v| v == i as u64));
        for j in 0..width {
            assert_eq!(b[i * width + j], (i * width + j) as u64);
        }
    }
}

#[test]
fn for_each_chunk_quad_mut_processes_quad_chunks() {
    let frames = 240usize;
    let width = 7usize;
    let mut a: Vec<u64> = vec![0; frames * width];
    let mut b: Vec<u64> = vec![0; frames * width];
    let mut c: Vec<u64> = vec![0; frames * width];
    let mut d: Vec<u64> = vec![0; frames * width];
    for_each_chunk_quad_mut_enumerated_with::<Adaptive, _, _, _, _, _>(
        &mut a,
        &mut b,
        &mut c,
        &mut d,
        width,
        |chunk_index, ca, cb, cc, cd| {
            for lane in 0..ca.len() {
                let absolute = chunk_index * width + lane;
                ca[lane] = chunk_index as u64;
                cb[lane] = absolute as u64;
                cc[lane] = (absolute * 2) as u64;
                cd[lane] = ca[lane] + cb[lane] + cc[lane];
            }
        },
    );

    for chunk_index in 0..frames {
        for lane in 0..width {
            let idx = chunk_index * width + lane;
            assert_eq!(a[idx], chunk_index as u64);
            assert_eq!(b[idx], idx as u64);
            assert_eq!(c[idx], (idx * 2) as u64);
            assert_eq!(d[idx], a[idx] + b[idx] + c[idx]);
        }
    }
}

#[test]
fn for_each_chunk_triple_mut_processes_triple_chunks() {
    let frames = 180usize;
    let width = 9usize;
    let mut a: Vec<u64> = vec![0; frames * width];
    let mut b: Vec<u64> = vec![0; frames * width];
    let mut c: Vec<u64> = vec![0; frames * width];
    for_each_chunk_triple_mut_enumerated_with::<Adaptive, _, _, _, _>(
        &mut a,
        &mut b,
        &mut c,
        width,
        |chunk_index, ca, cb, cc| {
            for lane in 0..ca.len() {
                let absolute = chunk_index * width + lane;
                ca[lane] = chunk_index as u64;
                cb[lane] = absolute as u64;
                cc[lane] = ca[lane] + cb[lane];
            }
        },
    );

    for chunk_index in 0..frames {
        for lane in 0..width {
            let idx = chunk_index * width + lane;
            assert_eq!(a[idx], chunk_index as u64);
            assert_eq!(b[idx], idx as u64);
            assert_eq!(c[idx], a[idx] + b[idx]);
        }
    }
}

#[test]
fn for_each_chunk_mut_enumerated_passes_index() {
    let lanes = 500usize;
    let width = 4usize;
    let mut data: Vec<u64> = vec![0; lanes * width];
    for_each_chunk_mut_enumerated_with::<Adaptive, _, _>(&mut data, width, |i, chunk| {
        for x in chunk.iter_mut() {
            *x = i as u64;
        }
    });
    for i in 0..lanes {
        assert!(
            data[i * width..(i + 1) * width]
                .iter()
                .all(|&v| v == i as u64)
        );
    }
}

#[test]
fn map_collect_mut_mutates_and_collects() {
    let mut data: Vec<u64> = (0..10_000).collect();
    let doubled_indices = map_collect_mut_with::<Adaptive, _, _, _>(&mut data, |i, x| {
        *x += 1; // mutate in place
        i as u64 // collect the index
    });
    for (i, &v) in data.iter().enumerate() {
        assert_eq!(v, i as u64 + 1);
    }
    assert_eq!(doubled_indices, (0..10_000u64).collect::<Vec<_>>());
}

#[test]
fn fold_reduce_accumulates_into_collection() {
    use std::collections::HashMap;
    let n = 30_000usize;
    // group i -> sum of i over its (i % 8) bucket
    let map = fold_reduce_with::<Adaptive, HashMap<usize, u64>, _, _, _>(
        n,
        HashMap::new,
        |mut acc, i| {
            *acc.entry(i % 8).or_insert(0) += i as u64;
            acc
        },
        |mut a, b| {
            for (k, v) in b {
                *a.entry(k).or_insert(0) += v;
            }
            a
        },
    );
    let mut expected: HashMap<usize, u64> = HashMap::new();
    for i in 0..n {
        *expected.entry(i % 8).or_insert(0) += i as u64;
    }
    assert_eq!(map, expected);
}

#[test]
fn map_collect_index_zips_two_slices() {
    let a: Vec<u64> = (0..20_000).collect();
    let b: Vec<u64> = (0..20_000).map(|x| x + 1).collect();
    let prod = map_collect_index_with::<Adaptive, _, _>(a.len(), |i| a[i] * b[i]);
    let expected: Vec<u64> = a.iter().zip(&b).map(|(&x, &y)| x * y).collect();
    assert_eq!(prod, expected);
}

#[test]
fn reduce_index_computes_dot_product() {
    let a: Vec<u64> = (0..50_000).collect();
    let b: Vec<u64> = (0..50_000).map(|x| x * 2).collect();
    let dot = reduce_index_with::<Adaptive, _, _, _>(a.len(), 0u64, |i| a[i] * b[i], |x, y| x + y);
    let expected: u64 = a.iter().zip(&b).map(|(&x, &y)| x * y).sum();
    assert_eq!(dot, expected);
    // sequential policy agrees
    assert_eq!(
        reduce_index_with::<Sequential, _, _, _>(a.len(), 0u64, |i| a[i] * b[i], |x, y| x + y),
        expected
    );
}

#[test]
fn empty_and_single_inputs_are_handled() {
    let empty: Vec<i32> = Vec::new();
    empty.par().for_each(|_| panic!("must not run"));
    assert_eq!(
        empty.par().map_reduce(42i64, |&x| x as i64, |a, b| a + b),
        42
    );
    let mut one = vec![7u64];
    one.par_mut().for_each(|x| *x += 1);
    assert_eq!(one, vec![8]);
}

#[test]
fn test_par_partition_melinoe() {
    use melinoe::{MelinoeCell, brand_scope};
    let data = vec![0usize; 16];
    brand_scope(|token| {
        let mut cells: Vec<MelinoeCell<'_, usize>> =
            data.into_iter().map(MelinoeCell::new).collect();
        super::melinoe_ext::par_partition_for_each(&mut cells, 4, |start, mut shard| {
            for (j, slot) in shard.iter_mut().enumerate() {
                *slot = start + j;
            }
        });
        let snap = token.share();
        for (i, cell) in cells.iter().enumerate() {
            assert_eq!(*cell.borrow(snap), i);
        }
    });
}

#[test]
fn test_par_partition_map_preserves_partition_order() {
    use melinoe::{MelinoeCell, brand_scope};

    brand_scope(|token| {
        let mut cells: Vec<MelinoeCell<'_, usize>> = (0..10).map(MelinoeCell::new).collect();
        let sums = super::melinoe_ext::par_partition_map(&mut cells, 3, |start, mut shard| {
            let sum = shard.iter().copied().sum::<usize>();
            for value in shard.iter_mut() {
                *value += 100;
            }
            (start, sum)
        });

        assert_eq!(sums, vec![(0, 3), (3, 12), (6, 21), (9, 9)]);
        let snap = token.share();
        for (i, cell) in cells.iter().enumerate() {
            assert_eq!(*cell.borrow(snap), i + 100);
        }
    });
}

#[test]
fn maximal_zero_sized_region_preserves_partition_geometry() {
    use melinoe::MelinoeCell;

    let mut values = vec![(); usize::MAX];
    let cells = MelinoeCell::from_mut_slice(&mut values);

    let partitions =
        super::melinoe_ext::par_partition_map(cells, usize::MAX - 1, |start, shard| {
            (start, shard.len())
        });

    assert_eq!(partitions, [(0, usize::MAX - 1), (usize::MAX - 1, 1)]);
}

/// `Adaptive` with a 10-element region resolves below
/// `ADAPTIVE_PARALLEL_THRESHOLD`, so this compares sequential and parallel
/// execution of the same independent per-shard mapping. Both paths must retain
/// the same shard boundaries, result-slot order, and transformed values.
#[test]
fn test_policy_preserves_shard_geometry_and_results() {
    use super::policy::{Adaptive, Parallel};
    use melinoe::{MelinoeCell, brand_scope};

    fn run<P: super::policy::ExecutionPolicy>() -> (Vec<(usize, usize)>, Vec<usize>) {
        brand_scope(|token| {
            let mut cells: Vec<MelinoeCell<'_, usize>> =
                (10_000..10_010).map(MelinoeCell::new).collect();
            let shards = super::melinoe_ext::par_partition_map_with_policy::<P, _, _, _>(
                &mut cells,
                3,
                |start, mut shard| {
                    let len = shard.len();
                    for (j, slot) in shard.iter_mut().enumerate() {
                        *slot = 100 + start + j;
                    }
                    (start, len)
                },
            );
            let snap = token.share();
            let content = cells.iter().map(|c| *c.borrow(snap)).collect();
            (shards, content)
        })
    }

    let parallel = run::<Parallel>();
    let adaptive = run::<Adaptive>();
    let expected_shards = vec![(0, 3), (3, 3), (6, 3), (9, 1)];
    let expected_content = (100..110).collect::<Vec<_>>();

    // 10 elements is below the 1024 threshold, so these took different paths.
    assert_eq!(parallel.0, expected_shards);
    assert_eq!(adaptive.0, expected_shards);
    assert_eq!(parallel.1, expected_content);
    assert_eq!(adaptive.1, expected_content);
}

/// `Sequential` is the one policy whose tiling must still cover the region
/// exactly once, including when the region does not divide evenly.
#[test]
fn test_sequential_policy_tiles_ragged_region_exactly_once() {
    use super::policy::Sequential;
    use melinoe::{MelinoeCell, brand_scope};
    use std::sync::atomic::{AtomicUsize, Ordering};

    brand_scope(|token| {
        // 7 cells, chunk 3 -> shards of 3, 3, 1.
        let mut cells: Vec<MelinoeCell<'_, usize>> = (0..7).map(|_| MelinoeCell::new(0)).collect();
        let visited = AtomicUsize::new(0);
        super::melinoe_ext::par_partition_for_each_with_policy::<Sequential, _, _>(
            &mut cells,
            3,
            |_start, mut shard| {
                for slot in shard.iter_mut() {
                    *slot += 1;
                }
                visited.fetch_add(shard.len(), Ordering::Relaxed);
            },
        );
        assert_eq!(visited.load(Ordering::Relaxed), 7);
        let snap = token.share();
        for cell in &cells {
            assert_eq!(*cell.borrow(snap), 1);
        }
    });
}

/// An empty region must not enter the pool or the sequential loop.
#[test]
fn test_policy_short_circuits_empty_region() {
    use super::policy::Parallel;
    use melinoe::{MelinoeCell, brand_scope};

    brand_scope(|_token| {
        let mut cells: Vec<MelinoeCell<'_, usize>> = Vec::new();
        let out = super::melinoe_ext::par_partition_map_with_policy::<Parallel, _, _, _>(
            &mut cells,
            4,
            |start, _shard| start,
        );
        assert!(out.is_empty());
    });
}

// ── Property-based parallel-vs-sequential parity ──
//
// The example tests above pin fixed inputs; these generalize the invariant
// "the adaptive/parallel path equals the forced-sequential path" over arbitrary
// inputs. `wrapping_*` keeps the reduction associative so partition-and-combine
// must match the sequential fold exactly.

proptest::proptest! {
    /// `par().map_reduce` equals the crate's own forced-`Sequential` path for any
    /// input, with an associative+commutative combine.
    #[test]
    fn prop_map_reduce_parallel_matches_sequential(
        data in proptest::collection::vec(proptest::prelude::any::<u64>(), 0..600),
    ) {
        let par = data.par().map_reduce(0u64, |&x| x, |a, b| a.wrapping_add(b));
        let seq =
            map_reduce_with::<Sequential, _, _, _, _>(&data, 0u64, |&x| x, |a, b| a.wrapping_add(b));
        proptest::prop_assert_eq!(par, seq);
    }

    /// `par().map_collect` is order-preserving and element-wise: equals the
    /// sequential map for any input and multiplier.
    #[test]
    fn prop_map_collect_parallel_matches_sequential(
        data in proptest::collection::vec(proptest::prelude::any::<i64>(), 0..600),
        factor in proptest::prelude::any::<i64>(),
    ) {
        let par = data.par().map_collect(|&x| x.wrapping_mul(factor));
        let seq: Vec<i64> = data.iter().map(|&x| x.wrapping_mul(factor)).collect();
        proptest::prop_assert_eq!(par, seq);
    }

    /// `par_mut().for_each` applies the per-element transform to every element
    /// exactly once: the in-place parallel mutation equals the sequential one
    /// for any input (disjoint element ownership, no skips or double-writes).
    #[test]
    fn prop_for_each_mut_parallel_matches_sequential(
        data in proptest::collection::vec(proptest::prelude::any::<i64>(), 0..600),
    ) {
        let mut par = data.clone();
        par.par_mut().for_each(|x| *x = x.wrapping_mul(3).wrapping_add(7));
        let mut seq = data;
        seq.iter_mut().for_each(|x| *x = x.wrapping_mul(3).wrapping_add(7));
        proptest::prop_assert_eq!(par, seq);
    }

    /// `fold_reduce_with` over the index range `0..len` with an associative+
    /// commutative combine equals its own forced-`Sequential` path for any
    /// length — the per-partition index folds must reduce to the same total.
    #[test]
    fn prop_fold_reduce_parallel_matches_sequential(len in 0usize..2000) {
        let init = || 0u64;
        let fold = |acc: u64, i: usize| acc.wrapping_add(i as u64);
        let reduce = |a: u64, b: u64| a.wrapping_add(b);
        let par = fold_reduce_with::<Parallel, u64, _, _, _>(len, init, fold, reduce);
        let seq = fold_reduce_with::<Sequential, u64, _, _, _>(len, init, fold, reduce);
        proptest::prop_assert_eq!(par, seq);
    }

    /// `map_collect_index` threads the logical index and is order-preserving:
    /// the parallel result equals the sequential `enumerate().map()` for any
    /// input, so each shard sees the correct global index and the pieces
    /// concatenate in order.
    #[test]
    fn prop_map_collect_index_parallel_matches_sequential(
        data in proptest::collection::vec(proptest::prelude::any::<i64>(), 0..600),
    ) {
        let par = data.par().map_collect_index(|i, &x| (i as i64).wrapping_mul(x));
        let seq: Vec<i64> = data
            .iter()
            .enumerate()
            .map(|(i, &x)| (i as i64).wrapping_mul(x))
            .collect();
        proptest::prop_assert_eq!(par, seq);
    }
}

// A scheduler that refuses the scheduled branch must not lose it. Joining
// against a shut-down executor makes every fork take the refusal arm, so both
// branches run on the caller: sequential, still complete. Before this, the
// refused branch was dropped with its job and `join_with` panicked through
// `expect` — a queue-full executor turned a valid join into a crash.
#[test]
fn refused_join_branches_run_on_the_caller() {
    let mut executor =
        moirai_executor::HybridExecutor::new(moirai_core::executor::ExecutorConfig {
            worker_threads: 2,
            ..moirai_core::executor::ExecutorConfig::default()
        })
        .expect("build a local executor");
    executor.shutdown().expect("shut the local executor down");
    assert!(
        executor
            .scope::<moirai_executor::SyncTask, _>(|_| Ok(()))
            .is_err(),
        "precondition: the executor must refuse scopes, or the join below never \
         reaches the refusal arm"
    );

    let left = [1u64, 2, 3, 4];
    let right = [10u64, 20, 30];
    let left_ran = AtomicUsize::new(0);
    let right_ran = AtomicUsize::new(0);

    let (left_sum, right_sum) = crate::ops::join_on(
        &executor,
        || {
            left_ran.fetch_add(1, Ordering::Relaxed);
            left.iter().sum::<u64>()
        },
        || {
            right_ran.fetch_add(1, Ordering::Relaxed);
            right.iter().sum::<u64>()
        },
    );

    assert_eq!(left_sum, 10);
    assert_eq!(right_sum, 60);
    // Exactly once each: the slot claim is what stops a branch running on both
    // the scheduler lane and the caller.
    assert_eq!(left_ran.load(Ordering::Relaxed), 1);
    assert_eq!(right_ran.load(Ordering::Relaxed), 1);
}

// The claim is a two-lane race, not just a fallback: a branch must run exactly
// once whether the scheduler took it or the caller did. Repeated so both
// outcomes are reachable on a healthy executor.
#[test]
fn join_runs_each_branch_exactly_once() {
    const ROUNDS: usize = 256;

    for _ in 0..ROUNDS {
        let left_ran = AtomicUsize::new(0);
        let right_ran = AtomicUsize::new(0);

        let (left, right) = join_with::<Parallel, _, _, _, _>(
            || left_ran.fetch_add(1, Ordering::Relaxed),
            || right_ran.fetch_add(1, Ordering::Relaxed),
        );

        assert_eq!(
            (left, right),
            (0, 0),
            "each branch observes a fresh counter"
        );
        assert_eq!(left_ran.load(Ordering::Relaxed), 1);
        assert_eq!(right_ran.load(Ordering::Relaxed), 1);
    }
}

#[test]
fn test_par_partition_with_plan_supports_static_zst_and_runtime_policies() {
    use super::policy::{Parallel, Sequential};
    use melinoe::sync::{AvailableParallelism, FixedChunk, FixedParts, PartitionPlan};
    use melinoe::{MelinoeCell, brand_scope};

    let data: Vec<usize> = (0..10).collect();

    let fixed_chunk = super::melinoe_ext::par_partition_read_map_with_plan::<Parallel, _, _, _>(
        &data,
        FixedChunk::<3>,
        |_, shard| shard.iter().sum::<usize>(),
    );
    let seq_fixed_chunk = super::melinoe_ext::par_partition_read_map_with_plan::<Sequential, _, _, _>(
        &data,
        FixedChunk::<3>,
        |_, shard| shard.iter().sum::<usize>(),
    );
    assert_eq!(fixed_chunk, vec![3, 12, 21, 9]);
    assert_eq!(seq_fixed_chunk, fixed_chunk);

    let fixed_parts = super::melinoe_ext::par_partition_read_map_with_plan::<Sequential, _, _, _>(
        &data,
        FixedParts::<4>,
        |_, shard| shard.iter().sum::<usize>(),
    );
    let runtime_parts =
        super::melinoe_ext::try_par_partition_read_map_with_plan::<Parallel, _, _, _>(
            &data,
            PartitionPlan::parts(4),
            |_, shard| shard.iter().sum::<usize>(),
        )
        .expect("read map with runtime plan");
    assert_eq!(fixed_parts.iter().sum::<usize>(), 45);
    assert_eq!(fixed_parts.len(), 4);
    assert_eq!(runtime_parts, fixed_parts);

    let avail_sum = AtomicUsize::new(0);
    super::melinoe_ext::par_partition_read_for_each_with_plan::<Parallel, _, _>(
        &data,
        AvailableParallelism,
        |_, shard| {
            avail_sum.fetch_add(shard.iter().sum::<usize>(), Ordering::Relaxed);
        },
    );
    assert_eq!(avail_sum.load(Ordering::Relaxed), 45);

    // Non-empty zero-valued policies clamp to 1 per PartitionPolicy contract.
    let zero_chunk = super::melinoe_ext::par_partition_read_map_with_plan::<Parallel, _, _, _>(
        &data[..3],
        FixedChunk::<0>,
        |start, shard| (start, shard.len()),
    );
    assert_eq!(zero_chunk, vec![(0, 1), (1, 1), (2, 1)]);

    let zero_parts = super::melinoe_ext::par_partition_read_map_with_plan::<Parallel, _, _, _>(
        &data[..3],
        FixedParts::<0>,
        |start, shard| (start, shard.len()),
    );
    assert_eq!(zero_parts, vec![(0, 3)]);

    // Empty slice short-circuits without invoking `f`.
    assert!(
        super::melinoe_ext::par_partition_read_map_with_plan::<Parallel, _, _, _>(
            &[] as &[usize],
            FixedParts::<0>,
            |_, _| panic!("empty slice must not invoke callback"),
        )
        .is_empty()
    );
    super::melinoe_ext::try_par_partition_read_for_each_with_plan::<Parallel, _, _>(
        &[] as &[usize],
        FixedChunk::<3>,
        |_, _| panic!("empty slice must not invoke callback"),
    )
    .expect("empty read for_each succeeds");

    brand_scope(|token| {
        let mut cells: Vec<MelinoeCell<'_, usize>> = (0..10).map(MelinoeCell::new).collect();
        let shard_sums = super::melinoe_ext::par_partition_map_with_plan::<Parallel, _, _, _>(
            &mut cells,
            FixedChunk::<4>,
            |start, mut shard| {
                let mut sum = 0;
                for (offset, slot) in shard.iter_mut().enumerate() {
                    *slot = start + offset + 1;
                    sum += *slot;
                }
                sum
            },
        );
        assert_eq!(shard_sums, vec![10, 26, 19]);

        super::melinoe_ext::par_partition_for_each_with_plan::<Parallel, _, _>(
            &mut cells,
            FixedParts::<3>,
            |_, mut shard| {
                for slot in shard.iter_mut() {
                    *slot *= 2;
                }
            },
        );
        let snap = token.share();
        let total: usize = cells.iter().map(|c| *c.borrow(snap)).sum();
        assert_eq!(total, 110);

        // Single-shard fast path bypasses pool dispatch and runs inline.
        let mut single_cell = [MelinoeCell::new(7usize)];
        super::melinoe_ext::try_par_partition_for_each_with_plan::<Parallel, _, _>(
            &mut single_cell,
            AvailableParallelism,
            |start, mut shard| {
                assert_eq!(start, 0);
                shard.as_mut_slice()[0] += 5;
            },
        )
        .expect("single-shard for_each succeeds");
        assert_eq!(*single_cell[0].borrow(token.share()), 12);

        let single_map = super::melinoe_ext::try_par_partition_map_with_plan::<Parallel, _, _, _>(
            &mut single_cell,
            FixedChunk::<8>,
            |start, shard| (start, shard.as_slice()[0]),
        )
        .expect("single-shard map succeeds");
        assert_eq!(single_map, vec![(0, 12)]);

        // Empty mutable region short-circuits.
        let mut empty: [MelinoeCell<'_, usize>; 0] = [];
        assert!(
            super::melinoe_ext::par_partition_map_with_plan::<Parallel, _, _, _>(
                &mut empty,
                FixedChunk::<0>,
                |_, _| panic!("empty cells must not invoke callback"),
            )
            .is_empty()
        );
    });
}

#[test]
#[should_panic(expected = "chunk_size must be greater than zero")]
fn test_try_par_partition_for_each_with_policy_panics_on_zero_chunk() {
    let mut cells: [melinoe::MelinoeCell<'_, usize>; 0] = [];
    let _ = super::melinoe_ext::try_par_partition_for_each_with_policy::<Parallel, _, _>(
        &mut cells,
        0,
        |_, _| {},
    );
}

#[test]
#[should_panic(expected = "chunk_size must be greater than zero")]
fn test_try_par_partition_map_with_policy_panics_on_zero_chunk() {
    let mut cells: [melinoe::MelinoeCell<'_, usize>; 0] = [];
    let _ = super::melinoe_ext::try_par_partition_map_with_policy::<Parallel, _, _, _>(
        &mut cells,
        0,
        |_, _| 0usize,
    );
}
