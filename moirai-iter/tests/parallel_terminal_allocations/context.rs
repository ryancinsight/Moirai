use super::support::{
    CONTEXT_MAP_LEN, context_for_each_allocation_budget, context_for_each_byte_budget,
    context_large_limit_map_values, context_map_allocation_budget, context_map_byte_budget,
    context_map_values, context_pending_for_each, context_pending_map_values,
    context_pending_map_values_with_limit, measure_process_settled_with_input, serialize_test,
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

fn source() -> Vec<u64> {
    (0..CONTEXT_MAP_LEN as u64)
        .map(|value| value.wrapping_mul(19).wrapping_add(7))
        .collect()
}

fn values_are_exact(mapped: &[u64]) -> bool {
    mapped.iter().enumerate().all(|(index, value)| {
        let input = (index as u64).wrapping_mul(19).wrapping_add(7);
        *value == input.wrapping_mul(5).wrapping_add(3)
    })
}

fn settled_warmed_ledger<I, R>(
    mut prepare: impl FnMut() -> I,
    mut operation: impl FnMut(I) -> R,
) -> (R, usize, usize) {
    let warm = prepare();
    let _ = operation(warm);
    let (result, delta) = measure_process_settled_with_input(prepare, operation);
    (
        result,
        delta.allocations + delta.reallocations,
        delta.bytes_allocated,
    )
}

#[test]
fn parallel_context_async_map_excludes_topology_allocations() {
    let _serial = serialize_test();
    let (mapped, allocations, bytes) = settled_warmed_ledger(source, context_map_values);
    assert!(values_are_exact(&mapped));
    assert!(allocations <= context_map_allocation_budget());
    assert!(bytes <= context_map_byte_budget());
}

#[test]
fn large_context_limit_does_not_reserve_for_short_inputs() {
    let _serial = serialize_test();
    const FIXED_ALLOCATION_BUDGET: usize = 20;
    const FIXED_BYTE_BUDGET: usize = 8_192;

    let (empty, empty_allocations, empty_bytes) =
        settled_warmed_ledger(Vec::new, context_large_limit_map_values);
    let (single, single_allocations, single_bytes) =
        settled_warmed_ledger(|| vec![5], context_large_limit_map_values);

    assert!(empty.is_empty());
    assert_eq!(single, [28]);
    assert!(empty_allocations <= FIXED_ALLOCATION_BUDGET);
    assert!(single_allocations <= FIXED_ALLOCATION_BUDGET);
    assert!(empty_bytes <= FIXED_BYTE_BUDGET);
    assert!(single_bytes <= FIXED_BYTE_BUDGET);
}

#[test]
fn parallel_context_pending_map_records_entry_allocation_ledger() {
    let _serial = serialize_test();
    let (mapped, allocations, bytes) = settled_warmed_ledger(source, context_pending_map_values);
    assert!(values_are_exact(&mapped));
    assert!(allocations <= context_map_allocation_budget());
    assert!(bytes <= context_map_byte_budget());
}

#[test]
#[ignore = "allocation attribution instrument; run explicitly with --nocapture"]
fn retained_wake_allocation_attribution() {
    let _serial = serialize_test();
    for max_concurrent in [1, 8, 24] {
        let (mapped, allocations, bytes) = settled_warmed_ledger(
            || (source(), max_concurrent),
            |(data, limit)| context_pending_map_values_with_limit(data, limit),
        );
        assert!(values_are_exact(&mapped));
        eprintln!(
            "retained wake limit {max_concurrent:>2}: {allocations:>3} allocations, +             {bytes:>6} gross bytes"
        );
    }
}

#[test]
fn parallel_context_pending_for_each_records_entry_allocation_ledger() {
    let _serial = serialize_test();
    let visits = || {
        Arc::new(
            (0..CONTEXT_MAP_LEN)
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        )
    };
    let input = || (0..CONTEXT_MAP_LEN).collect::<Vec<_>>();
    let (measured_visits, allocations, bytes) = settled_warmed_ledger(
        || (input(), visits()),
        |(data, counts)| {
            context_pending_for_each(data, Arc::clone(&counts));
            counts
        },
    );

    assert!(
        measured_visits
            .iter()
            .all(|count| count.load(Ordering::SeqCst) == 1)
    );
    assert!(allocations <= context_for_each_allocation_budget());
    assert!(bytes <= context_for_each_byte_budget());
}
