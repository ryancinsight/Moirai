use super::support::{
    ALLOCATION_BUDGET, LEN, allocations_of, caller_allocations_of, serialize_test, source,
};
use moirai_iter::parallel::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};

#[test]
fn borrowed_map_reassociated_sum_allocates_sublinearly() {
    let _serial = serialize_test();
    let data = source();
    let expected: u64 = data.iter().map(|value| value % 7).sum();
    let (total, allocations) = allocations_of(|| {
        data.par_iter()
            .map(|value| value % 7)
            .sum_reassociated::<u64>()
    });
    assert_eq!(total, expected);
    assert!(
        allocations <= ALLOCATION_BUDGET,
        "borrowed map/sum made {allocations} allocations"
    );
}

#[test]
fn borrowed_copied_map_filter_standard_sum_allocates_nothing() {
    let _serial = serialize_test();
    let data = source();
    let expected: u64 = data
        .iter()
        .copied()
        .map(|value| value.wrapping_mul(19).wrapping_add(23))
        .filter(|value| value & 7 != 0)
        .sum();
    let (total, allocations) = allocations_of(|| {
        data.par_iter()
            .copied()
            .map(|value| value.wrapping_mul(19).wrapping_add(23))
            .filter(|value| value & 7 != 0)
            .sum::<u64>()
    });
    assert_eq!(total, expected);
    assert_eq!(allocations, 0);
}

#[test]
fn owned_map_reassociated_sum_allocates_sublinearly() {
    let _serial = serialize_test();
    let data = source();
    let expected: u64 = data.iter().map(|value| value % 7).sum();
    let (total, allocations) = allocations_of(|| {
        data.clone()
            .into_par_iter()
            .map(|value| value % 7)
            .sum_reassociated::<u64>()
    });
    assert_eq!(total, expected);
    assert!(allocations <= ALLOCATION_BUDGET);
}

#[test]
fn count_and_extrema_allocate_sublinearly() {
    let _serial = serialize_test();
    let data = source();
    let (count, count_allocations) = allocations_of(|| data.par_iter().count());
    assert_eq!(count, LEN);
    assert!(count_allocations <= ALLOCATION_BUDGET);

    let (maximum, maximum_allocations) = allocations_of(|| data.par_iter().max());
    assert_eq!(maximum, data.iter().max());
    assert!(maximum_allocations <= ALLOCATION_BUDGET);
}

#[test]
fn find_any_allocates_sublinearly_and_short_circuits() {
    let _serial = serialize_test();
    let mut data = source();
    let target = u64::MAX;
    data[LEN / 8] = target;
    let (found, allocations) =
        allocations_of(|| data.par_iter().find_any(|value| **value == target));
    assert_eq!(found, Some(&target));
    assert!(allocations <= ALLOCATION_BUDGET);
}

#[test]
fn ordered_stream_drivers_preserve_state_without_item_allocations() {
    let _serial = serialize_test();
    use core::num::NonZeroUsize;
    use moirai_iter::stream::Fold;
    use tracing::info_span;
    let trace = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(trace, || {
        let input = info_span!("arrange").in_scope(source);
        let build = || {
            Fold::new(0_u64, |sum: &mut u64, x: &u64| {
                *sum += x;
                Ok::<_, ()>(())
            })
        };
        let (direct, streamed) = info_span!("act").in_scope(|| {
            let direct = caller_allocations_of(|| build().run(&input));
            let streamed = caller_allocations_of(|| {
                futures::executor::block_on(build().consume(
                    futures::stream::iter(&input),
                    NonZeroUsize::new(128).expect("positive batch size"),
                ))
            });
            (direct, streamed)
        });
        info_span!("assert").in_scope(|| {
            let n = LEN as u64;
            assert_eq!(direct, (Ok(n * (n - 1) / 2), 0));
            assert_eq!(streamed, direct);
        });
    });
}

#[test]
fn caller_counter_distinguishes_concurrent_allocations() {
    let _serial = serialize_test();
    use std::{hint::black_box, sync::Barrier, thread};
    use tracing::info_span;
    let trace = tracing_subscriber::fmt()
        .with_test_writer()
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
        .finish();
    tracing::subscriber::with_default(trace, || {
        let barrier = info_span!("arrange").in_scope(|| Barrier::new(2));
        let ((value, calls), process_delta) = info_span!("act").in_scope(|| {
            mnemosyne::counting::measure_process(|| {
                thread::scope(|scope| {
                    scope.spawn(|| {
                        for round in 1..=2 {
                            barrier.wait();
                            black_box(Box::new(black_box(round)));
                            barrier.wait();
                        }
                    });
                    caller_allocations_of(|| {
                        barrier.wait();
                        let local = black_box(Box::new(black_box(7)));
                        barrier.wait();
                        local
                    })
                })
            })
        });
        info_span!("assert").in_scope(|| {
            assert_eq!(*value, 7);
            assert!(process_delta.allocations + process_delta.reallocations >= 4);
            assert_eq!(calls, 1);
        });
    });
}
