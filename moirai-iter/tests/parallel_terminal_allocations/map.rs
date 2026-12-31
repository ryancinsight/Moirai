use super::support::{
    MAP_LEN, MAP_OUTPUT_BYTES, ZERO_COPY_MAP_LEN, ZERO_COPY_MAP_OUTPUT_BYTES,
    ZERO_COPY_PARALLEL_MAP_LEN, ZERO_COPY_PARALLEL_MAP_OUTPUT_BYTES, map_source, map_values,
    measure_process_settled, measure_process_settled_with_input, serialize_test,
    zero_copy_parallel_map_values,
};
use mnemosyne::counting::measure;
use moirai_iter::cache::{CACHE_CHUNK_SIZE, CacheIterExt};
use std::{hint::black_box, mem::size_of};

fn process_lanes() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

fn parallel_iter_completion_bytes() -> usize {
    let chunk_size = MAP_LEN.div_ceil(process_lanes()).max(1);
    MAP_LEN.div_ceil(chunk_size) * size_of::<usize>()
}

fn cache_map_completion_bytes() -> usize {
    let cache_floor = (CACHE_CHUNK_SIZE / size_of::<u64>()).max(1);
    let chunk_size = (ZERO_COPY_PARALLEL_MAP_LEN / process_lanes()).max(cache_floor);
    ZERO_COPY_PARALLEL_MAP_LEN.div_ceil(chunk_size) * size_of::<usize>()
}

#[test]
fn parallel_iter_map_records_output_allocation_ledger() {
    let _serial = serialize_test();
    let warm = map_values(map_source());
    assert_eq!(warm.len(), MAP_LEN);

    let (mapped, delta) = measure_process_settled_with_input(map_source, map_values);
    let allocations = delta.allocations + delta.reallocations;
    let allocated_bytes = delta.bytes_allocated;

    assert!(mapped.iter().enumerate().all(|(index, value)| {
        let input = (index as u64).wrapping_mul(31).wrapping_add(7);
        *value == input.wrapping_mul(3).wrapping_add(1)
    }));
    assert_eq!(allocations, 2);
    assert_eq!(
        allocated_bytes,
        MAP_OUTPUT_BYTES + parallel_iter_completion_bytes(),
        "the warmed map allocates only output and completion metadata"
    );
}

#[test]
fn zero_copy_map_separates_constructor_and_output_allocations() {
    let _serial = serialize_test();
    let data: Vec<u64> = (0..ZERO_COPY_MAP_LEN as u64)
        .map(|value| value.wrapping_mul(17).wrapping_add(11))
        .collect();
    black_box(data.zero_copy_par_iter());

    // `ZERO_COPY_MAP_LEN` stays on the caller-only sequential path (below the
    // parallel cache-chunk threshold), so per-thread `measure` verifies the
    // exact `(0, 0, 1, 8192)` contract without picking up `libtest`'s own
    // harness thread spawning sibling test threads.
    let (iter, constructor_delta) = measure(|| data.zero_copy_par_iter());
    let (mapped, map_delta) = measure(|| iter.map(|value| value.wrapping_mul(3).wrapping_add(1)));

    assert!(mapped.iter().enumerate().all(|(index, value)| {
        let input = (index as u64).wrapping_mul(17).wrapping_add(11);
        *value == input.wrapping_mul(3).wrapping_add(1)
    }));
    assert_eq!(
        (
            constructor_delta.allocations + constructor_delta.reallocations,
            constructor_delta.bytes_allocated,
            map_delta.allocations + map_delta.reallocations,
            map_delta.bytes_allocated,
        ),
        (0, 0, 1, ZERO_COPY_MAP_OUTPUT_BYTES)
    );
}

#[test]
#[ignore = "allocation attribution instrument; run explicitly with --nocapture"]
fn zero_copy_parallel_map_allocation_attribution() {
    let _serial = serialize_test();
    assert!(process_lanes() > 1);
    let data = (0..ZERO_COPY_PARALLEL_MAP_LEN as u64)
        .map(|value| value.wrapping_mul(17).wrapping_add(11))
        .collect::<Vec<_>>();
    assert_eq!(
        zero_copy_parallel_map_values(&data).len(),
        ZERO_COPY_PARALLEL_MAP_LEN
    );

    let (mapped, delta) = measure_process_settled(|| zero_copy_parallel_map_values(&data));
    let allocations = delta.allocations + delta.reallocations;
    let allocated_bytes = delta.bytes_allocated;

    assert!(mapped.iter().enumerate().all(|(index, value)| {
        let input = (index as u64).wrapping_mul(17).wrapping_add(11);
        *value == input.wrapping_mul(3).wrapping_add(1)
    }));
    assert_eq!(allocations, 2);
    assert_eq!(
        allocated_bytes,
        ZERO_COPY_PARALLEL_MAP_OUTPUT_BYTES + cache_map_completion_bytes()
    );
    eprintln!(
        "zero-copy parallel map: {allocations} allocations, {allocated_bytes} gross bytes, +         {ZERO_COPY_PARALLEL_MAP_OUTPUT_BYTES} output bytes"
    );
}
