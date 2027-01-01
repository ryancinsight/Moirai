use mnemosyne::counting::{
    AllocationDelta, CountingAllocator, ProcessCountingAllocator, measure, measure_process,
};
use moirai_iter::{
    AsyncContext, ExecutionContext, MoiraiIterator,
    cache::{CACHE_CHUNK_SIZE, CacheIterExt},
    iter_ops::ParallelIter,
};
use std::{
    alloc::System,
    future::Future,
    mem::size_of,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError,
        atomic::{AtomicUsize, Ordering},
    },
    task::Poll,
};

#[global_allocator]
static ALLOCATOR: ProcessCountingAllocator<CountingAllocator<System>> =
    ProcessCountingAllocator::new(CountingAllocator::new(System));

/// Serializes every test in this binary: `ProcessCountingAllocator` counts
/// allocations process-wide, so plain multi-threaded `cargo test` would
/// otherwise attribute sibling test allocations into an open measurement window.
static HARNESS: Mutex<()> = Mutex::new(());

pub(crate) fn serialize_test() -> MutexGuard<'static, ()> {
    HARNESS.lock().unwrap_or_else(PoisonError::into_inner)
}

pub(crate) const LEN: usize = 65_536;
pub(crate) const ALLOCATION_BUDGET: usize = LEN / 8;
pub(crate) const MAP_LEN: usize = 131_072;
pub(crate) const MAP_OUTPUT_BYTES: usize = MAP_LEN * size_of::<u64>();
pub(crate) const ZERO_COPY_MAP_LEN: usize = 1_024;
pub(crate) const ZERO_COPY_MAP_OUTPUT_BYTES: usize = ZERO_COPY_MAP_LEN * size_of::<u64>();
pub(crate) const ZERO_COPY_PARALLEL_MAP_LEN: usize =
    (CACHE_CHUNK_SIZE / size_of::<u64>()) * 1_024 + 1;
pub(crate) const ZERO_COPY_PARALLEL_MAP_OUTPUT_BYTES: usize =
    ZERO_COPY_PARALLEL_MAP_LEN * size_of::<u64>();
pub(crate) const CONTEXT_MAP_LEN: usize = 1_024;

const CONTEXT_MAP_OUTPUT_BYTES: usize = CONTEXT_MAP_LEN * size_of::<u64>();
const CONTEXT_FIXED_ALLOCATION_BUDGET: usize = 16;
const CONTEXT_FOR_EACH_FIXED_ALLOCATION_BUDGET: usize = 8;
const CONTEXT_SLOT_BYTE_BUDGET: usize = 64;
const CONTEXT_MAP_FIXED_BYTE_BUDGET: usize = 12_288;
const CONTEXT_FOR_EACH_FIXED_BYTE_BUDGET: usize = 2_048;

pub(crate) fn source() -> Vec<u64> {
    (0..LEN as u64).collect()
}

pub(crate) fn map_source() -> Vec<u64> {
    (0..MAP_LEN as u64)
        .map(|value| value.wrapping_mul(31).wrapping_add(7))
        .collect()
}

pub(crate) fn map_values(data: Vec<u64>) -> Vec<u64> {
    ParallelIter::new(data).map(|value| value.wrapping_mul(3).wrapping_add(1))
}

pub(crate) fn zero_copy_parallel_map_values(data: &[u64]) -> Vec<u64> {
    data.zero_copy_par_iter()
        .map(|value| value.wrapping_mul(3).wrapping_add(1))
}

/// Wait briefly for any just-finished sibling test's `libtest` epilogue or
/// coordinator thread-spawn/logging traffic to park before opening a
/// process-wide allocation window.
pub(crate) fn quiesce_process_allocations() {
    for attempt in 0..8 {
        let ((), idle) = measure_process(std::thread::yield_now);
        if idle.allocations == 0 && idle.reallocations == 0 {
            break;
        }
        if attempt >= 2 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

/// Measure a warmed operation under [`ProcessCountingAllocator`], filtering out
/// transient `libtest` coordinator allocations that can land inside a single
/// process-wide window under multi-threaded `cargo test`.
///
/// Any genuine allocation made by `operation` occurs on every warmed run, so
/// taking the minimum `(calls, bytes)` across up to `MAX_ATTEMPTS` runs (and
/// stopping early once two consecutive runs agree on that minimum) preserves
/// exact regression detection while eliminating single-window harness noise.
pub(crate) fn measure_process_settled_with_input<I, R>(
    mut prepare: impl FnMut() -> I,
    mut operation: impl FnMut(I) -> R,
) -> (R, AllocationDelta) {
    const MAX_ATTEMPTS: usize = 8;
    quiesce_process_allocations();

    let first_input = prepare();
    let (mut best_value, mut best_delta) = measure_process(|| operation(first_input));
    let mut prev_key = (
        best_delta.allocations + best_delta.reallocations,
        best_delta.bytes_allocated,
    );
    let mut best_key = prev_key;

    for _ in 1..MAX_ATTEMPTS {
        let input = prepare();
        let (value, delta) = measure_process(|| operation(input));
        let key = (
            delta.allocations + delta.reallocations,
            delta.bytes_allocated,
        );
        if key < best_key {
            best_value = value;
            best_delta = delta;
            best_key = key;
        }
        if key == prev_key && key == best_key {
            break;
        }
        prev_key = key;
        std::thread::yield_now();
    }

    (best_value, best_delta)
}

pub(crate) fn measure_process_settled<R>(mut operation: impl FnMut() -> R) -> (R, AllocationDelta) {
    measure_process_settled_with_input(|| (), |()| operation())
}

pub(crate) fn allocations_of<T>(operation: impl Fn() -> T) -> (T, usize) {
    let _warm = operation();
    let (value, delta) = measure_process_settled(operation);
    (value, delta.allocations + delta.reallocations)
}

/// Only for drivers polled entirely on the terminal caller. Worker-backed
/// paths must continue to use the process-wide ledger.
pub(crate) fn caller_allocations_of<T>(operation: impl Fn() -> T) -> (T, usize) {
    let _warm = operation();
    let (value, delta) = measure(operation);
    (value, delta.allocations + delta.reallocations)
}

pub(crate) fn warmed_allocation_ledger<T, R>(
    warm_input: T,
    measured_input: T,
    mut operation: impl FnMut(T) -> R,
) -> (R, usize, usize) {
    let _warm = operation(warm_input);
    quiesce_process_allocations();
    let (result, delta) = measure_process(|| operation(measured_input));
    (
        result,
        delta.allocations + delta.reallocations,
        delta.bytes_allocated,
    )
}

fn context_slot_count() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

pub(crate) fn context_map_allocation_budget() -> usize {
    context_slot_count() + CONTEXT_FIXED_ALLOCATION_BUDGET
}

pub(crate) fn context_map_byte_budget() -> usize {
    CONTEXT_MAP_OUTPUT_BYTES
        + context_slot_count() * CONTEXT_SLOT_BYTE_BUDGET
        + CONTEXT_MAP_FIXED_BYTE_BUDGET
}

pub(crate) fn context_for_each_allocation_budget() -> usize {
    context_slot_count() + CONTEXT_FOR_EACH_FIXED_ALLOCATION_BUDGET
}

pub(crate) fn context_for_each_byte_budget() -> usize {
    context_slot_count() * CONTEXT_SLOT_BYTE_BUDGET + CONTEXT_FOR_EACH_FIXED_BYTE_BUDGET
}

pub(crate) fn context_map_values(data: Vec<u64>) -> Vec<u64> {
    futures::executor::block_on(async {
        MoiraiIterator::parallel(data)
            .map_async(|value| async move { value.wrapping_mul(5).wrapping_add(3) })
            .await
            .collect()
            .await
    })
}

fn pending_once<T>(value: T) -> impl Future<Output = T> {
    let mut value = Some(value);
    let mut first_poll = true;
    futures::future::poll_fn(move |context| {
        if first_poll {
            first_poll = false;
            context.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(
                value
                    .take()
                    .expect("invariant: pending-once future polled after completion"),
            )
        }
    })
}

pub(crate) fn context_pending_map_values(data: Vec<u64>) -> Vec<u64> {
    futures::executor::block_on(async {
        MoiraiIterator::parallel(data)
            .map_async(|value| pending_once(value.wrapping_mul(5).wrapping_add(3)))
            .await
            .collect()
            .await
    })
}

pub(crate) fn context_pending_map_values_with_limit(
    data: Vec<u64>,
    max_concurrent: usize,
) -> Vec<u64> {
    let context = ExecutionContext::Async(AsyncContext::new().with_max_concurrent(max_concurrent));
    futures::executor::block_on(async {
        MoiraiIterator::new(data, context)
            .map_async(|value| pending_once(value.wrapping_mul(5).wrapping_add(3)))
            .await
            .collect()
            .await
    })
}

pub(crate) fn context_large_limit_map_values(data: Vec<u64>) -> Vec<u64> {
    context_pending_map_values_with_limit(data, usize::MAX)
}

pub(crate) fn context_pending_for_each(data: Vec<usize>, visits: Arc<Vec<AtomicUsize>>) {
    futures::executor::block_on(MoiraiIterator::parallel(data).for_each_async(move |index| {
        let visits = Arc::clone(&visits);
        async move {
            pending_once(()).await;
            visits[index].fetch_add(1, Ordering::SeqCst);
        }
    }));
}
