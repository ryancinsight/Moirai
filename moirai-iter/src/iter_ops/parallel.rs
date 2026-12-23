//! Scoped chunked iterator execution.
//!
//! `ParallelIter` owns the input vector once and lends immutable chunks to
//! scheduler lanes. The invariant is `owner(Vec<T>) XOR borrowed chunks`:
//! no worker owns or refcounts the vector, and all borrows end before the
//! vector is dropped.
//!
//! # Fan-out safety
//!
//! Mapping borrows the source and closure until the scheduler joins every
//! job. Each job owns one output range. The chunk guard drops a partial
//! prefix on panic, and the result owner drops completed peers.
//!
//! Reduction gives each job one distinct result slot through a slot writer. All
//! pointers remain valid until the joined fan-out returns. A sequential
//! replay is possible only after the scheduler reports that no job ran.
//!
//! # Dispatch threshold
//!
//! Work is only chunked out when `len > chunk_size` and the chunk itself clears
//! `DEFAULT_RING_BUFFER_CAPACITY`; anything smaller runs sequentially, where
//! none of the above applies. `chunk_size` is derived from the parallelism of
//! the host, so whether a given input takes the parallel path is machine
//! dependent — tests that need to cover it construct the iterator with an
//! explicit chunk size rather than relying on the core count.

use std::num::NonZeroUsize;

use crate::execution::ChunkSlots;

/// Default ring buffer capacity (power of 2)
const DEFAULT_RING_BUFFER_CAPACITY: usize = 1024;

/// Parallel iterator with automatic scoped chunking.
pub struct ParallelIter<T> {
    data: Vec<T>,
    chunk_size: usize,
}

impl<T: Send + Sync> ParallelIter<T> {
    /// Create a new parallel iterator.
    #[inline]
    pub fn new(data: Vec<T>) -> Self {
        Self {
            chunk_size: chunk_size(data.len()),
            data,
        }
    }

    /// Map borrowed input items in chunk order.
    ///
    /// The closure is borrowed by scoped workers, so callers can capture
    /// non-`'static` state without allocating an `Arc` for either the data or
    /// the operation.
    ///
    /// # Panics
    ///
    /// Panics when the mapping closure panics or indexed fan-out reports a
    /// failure after any chunk has executed.
    #[inline]
    pub fn map<F, U>(self, f: F) -> Vec<U>
    where
        F: Fn(&T) -> U + Send + Sync,
        U: Send,
    {
        let data = self.data;
        let chunk_size = self.chunk_size;

        if !should_execute_scoped(data.len(), chunk_size) {
            return data.iter().map(&f).collect();
        }

        let chunk_size = NonZeroUsize::new(chunk_size)
            .expect("invariant: selected iterator chunks are nonempty");
        let f = &f;
        crate::base::fan_out_completed(
            moirai_executor::global()
                .map_collect_chunks_or_inline::<moirai_executor::schedule::SyncTask, _, _, _>(
                    data.len(),
                    chunk_size,
                    |_, range| data[range].iter().map(f),
                ),
        )
    }

    /// Reduce borrowed input items through per-chunk partial reductions.
    ///
    /// Each chunk folds from its own clone of `identity`, made on the lane
    /// that runs the chunk, and the partial values are then folded in
    /// source-chunk order. Correctness requires `identity` to be a neutral
    /// element for `f`, matching the standard parallel-reduction contract.
    ///
    /// # Panics
    ///
    /// Panics when `f` or `T::clone` panics. On the chunked path a panic
    /// inside a chunk surfaces as the indexed fan-out's partial-execution
    /// panic, as a panicking map or fold closure does, rather than with the
    /// original payload. The final fold of the partial values runs on the
    /// caller, so a panic in `f` there keeps its original payload.
    #[inline]
    pub fn reduce<F>(self, identity: T, f: F) -> T
    where
        F: Fn(T, &T) -> T + Send + Sync,
        T: Clone,
    {
        let data = self.data;
        let chunk_size = self.chunk_size;

        if !should_execute_scoped(data.len(), chunk_size) {
            return data.iter().fold(identity, &f);
        }

        let fold_chunk = |accumulator: T, chunk: &[T]| chunk.iter().fold(accumulator, &f);
        reduce_chunks(&data, chunk_size, &identity, &fold_chunk)
            .into_iter()
            .flatten()
            .fold(identity, |accumulator, value| f(accumulator, &value))
    }
}

/// Fold each `chunk_size` chunk of `data` from its own clone of `identity` on
/// the global executor, returning one filled slot per chunk in chunk order.
///
/// Generic only over the item type: the caller's fold arrives as one `dyn`
/// call per chunk, so a new reducer costs its own per-item loop and not
/// another copy of this fan-out. Each lane clones `identity` itself and finds
/// its chunk by index, so the only allocation is the result slots.
///
/// # Panics
///
/// Panics when `fold_chunk` or `T::clone` panics, or the fan-out reports a
/// failure after any chunk has executed.
fn reduce_chunks<T>(
    data: &[T],
    chunk_size: usize,
    identity: &T,
    fold_chunk: &(dyn Fn(T, &[T]) -> T + Sync),
) -> Vec<Option<T>>
where
    T: Clone + Send + Sync,
{
    let num_chunks = data.len().div_ceil(chunk_size);
    let mut results = ChunkSlots::new(num_chunks);
    let writer = results.writer();

    let reduce_chunk = |idx: usize| {
        let chunk = data
            .chunks(chunk_size)
            .nth(idx)
            .expect("invariant: the fan-out visits only chunk indices");
        let chunk_result = fold_chunk(identity.clone(), chunk);
        // SAFETY: the fan-out visits each index in `0..num_chunks` exactly
        // once, so lane `idx` is the only writer of slot `idx`, and `results`
        // outlives the joined call.
        unsafe { writer.write(idx, chunk_result) };
    };

    crate::base::fan_out_chunks(num_chunks, &reduce_chunk);

    results.into_slots()
}

#[inline]
fn chunk_size(len: usize) -> usize {
    let worker_count = crate::base::process_parallelism();

    chunk_size_for_lanes(len, worker_count)
}

const fn chunk_size_for_lanes(len: usize, lane_count: usize) -> usize {
    let lanes = if lane_count == 0 { 1 } else { lane_count };
    let size = len.div_ceil(lanes);
    if size == 0 { 1 } else { size }
}

#[inline]
fn should_execute_scoped(len: usize, chunk_size: usize) -> bool {
    len > chunk_size && chunk_size > DEFAULT_RING_BUFFER_CAPACITY
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        panic::{AssertUnwindSafe, catch_unwind},
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };

    /// Build an iterator that is guaranteed to take the chunked path.
    ///
    /// `new` derives the chunk size from the host's parallelism, so on any
    /// machine an input has to be large enough that `len / cores` still clears
    /// `DEFAULT_RING_BUFFER_CAPACITY` before the fan-out runs at all. Setting the
    /// size directly makes the coverage independent of the core count.
    fn chunked<T: Send + Sync>(data: Vec<T>, chunk_size: usize) -> ParallelIter<T> {
        assert!(
            should_execute_scoped(data.len(), chunk_size),
            "the fixture must reach the parallel path, not the sequential fallback"
        );
        ParallelIter { data, chunk_size }
    }

    const CHUNK: usize = DEFAULT_RING_BUFFER_CAPACITY + 1;
    const LEN: usize = CHUNK * 4 + 7; // several chunks plus a short remainder

    #[test]
    fn chunk_size_normalizes_lanes_and_covers_the_domain() {
        assert_eq!(chunk_size_for_lanes(0, 0), 1);
        assert_eq!(chunk_size_for_lanes(1, 0), 1);
        assert_eq!(chunk_size_for_lanes(10, 3), 4);
        assert_eq!(chunk_size_for_lanes(10, 32), 1);
    }

    #[test]
    fn parallel_map_preserves_boundary_shapes_and_order() {
        for len in [0, 1, CHUNK, CHUNK * 4, LEN] {
            let data: Vec<u64> = (0..len as u64).collect();
            let expected: Vec<u64> = data.iter().map(|value| value * 3).collect();
            let iter = ParallelIter {
                data,
                chunk_size: CHUNK,
            };

            let mapped = iter.map(|value| value * 3);

            assert_eq!(
                mapped, expected,
                "map must preserve every value for logical length {len}"
            );
        }
    }

    #[test]
    fn parallel_reduce_matches_the_sequential_fold() {
        let data: Vec<u64> = (0..LEN as u64).collect();
        let expected: u64 = data.iter().sum();

        let reduced = chunked(data, CHUNK).reduce(0, |sum, value| sum + value);

        assert_eq!(
            reduced, expected,
            "every chunk's partial fold must reach the final result"
        );
    }

    #[test]
    fn parallel_map_moves_non_clone_outputs_and_drops_them_once() {
        struct TrackedOutput {
            value: u64,
            drops: Arc<AtomicUsize>,
        }

        impl Drop for TrackedOutput {
            fn drop(&mut self) {
                self.drops.fetch_add(1, Ordering::Relaxed);
            }
        }

        let drops = Arc::new(AtomicUsize::new(0));
        let output_drops = Arc::clone(&drops);
        let mapped = chunked((0..LEN as u64).collect(), CHUNK).map(move |value| TrackedOutput {
            value: *value * 3,
            drops: Arc::clone(&output_drops),
        });

        assert_eq!(mapped.len(), LEN);
        assert!(
            mapped
                .iter()
                .enumerate()
                .all(|(index, output)| output.value == index as u64 * 3),
            "every non-Clone output must move into its ordered final slot"
        );
        assert_eq!(drops.load(Ordering::Relaxed), 0);
        drop(mapped);
        assert_eq!(drops.load(Ordering::Relaxed), LEN);
    }

    #[test]
    fn parallel_map_drops_every_initialized_output_when_mapper_panics() {
        struct TrackedOutput(Arc<AtomicUsize>);

        impl Drop for TrackedOutput {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }

        let created = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let output_created = Arc::clone(&created);
        let output_dropped = Arc::clone(&dropped);

        let result = catch_unwind(AssertUnwindSafe(|| {
            chunked((0..LEN as u64).collect(), CHUNK).map(move |value| {
                assert_ne!(*value, CHUNK as u64 + 3, "mapper panic sentinel");
                output_created.fetch_add(1, Ordering::Relaxed);
                TrackedOutput(Arc::clone(&output_dropped))
            })
        }));

        let payload = match result {
            Err(payload) => payload,
            Ok(mapped) => panic!(
                "invariant: mapper sentinel must panic, but returned {} outputs",
                mapped.len()
            ),
        };
        let message = crate::test_support::panic_message(payload.as_ref());
        assert!(
            message.contains("indexed fan-out failed after partial execution"),
            "unexpected propagated panic: {message}"
        );
        assert_eq!(
            dropped.load(Ordering::Relaxed),
            created.load(Ordering::Relaxed),
            "every output initialized before the panic must be dropped exactly once"
        );
    }

    #[test]
    fn parallel_reduce_propagates_a_reducer_panic() {
        let result = catch_unwind(|| {
            chunked((0..LEN as u64).collect(), CHUNK).reduce(0, |sum, value| {
                assert_ne!(*value, CHUNK as u64 + 3, "reducer panic sentinel");
                sum + value
            })
        });

        let payload = match result {
            Err(payload) => payload,
            Ok(sum) => panic!("invariant: reducer sentinel must panic, but returned {sum}"),
        };
        let message = crate::test_support::panic_message(payload.as_ref());
        assert!(
            message.contains("indexed fan-out failed after partial execution"),
            "unexpected propagated panic: {message}"
        );
    }

    /// An accumulator that counts its clones and can panic in `clone`.
    #[derive(Debug)]
    struct CountedSum {
        sum: u64,
        clones: Arc<AtomicUsize>,
        panic_on_clone: bool,
    }

    impl Clone for CountedSum {
        fn clone(&self) -> Self {
            assert!(!self.panic_on_clone, "identity clone panic sentinel");
            self.clones.fetch_add(1, Ordering::Relaxed);
            Self {
                sum: self.sum,
                clones: Arc::clone(&self.clones),
                panic_on_clone: self.panic_on_clone,
            }
        }
    }

    fn counted_data(clones: &Arc<AtomicUsize>, panic_on_clone: bool) -> Vec<CountedSum> {
        (0..LEN as u64)
            .map(|sum| CountedSum {
                sum,
                clones: Arc::clone(clones),
                panic_on_clone,
            })
            .collect()
    }

    #[test]
    fn parallel_reduce_clones_the_identity_once_per_chunk() {
        // Each lane clones the identity for its own chunk; nothing is cloned
        // ahead of the fan-out, and the final fold moves the original.
        let clones = Arc::new(AtomicUsize::new(0));
        let identity = CountedSum {
            sum: 0,
            clones: Arc::clone(&clones),
            panic_on_clone: false,
        };
        let data = counted_data(&clones, false);

        let reduced = chunked(data, CHUNK).reduce(identity, |mut accumulator, item| {
            accumulator.sum += item.sum;
            accumulator
        });

        assert_eq!(reduced.sum, (0..LEN as u64).sum::<u64>());
        assert_eq!(clones.load(Ordering::Relaxed), LEN.div_ceil(CHUNK));
    }

    #[test]
    fn parallel_reduce_reports_an_identity_clone_panic_as_a_partial_fan_out() {
        // The clone runs on the lane, so a panicking `Clone` surfaces as the
        // fan-out's partial-execution panic, as a panicking reducer does.
        let clones = Arc::new(AtomicUsize::new(0));
        let identity = CountedSum {
            sum: 0,
            clones: Arc::clone(&clones),
            panic_on_clone: true,
        };
        let data = counted_data(&clones, true);

        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let result = catch_unwind(AssertUnwindSafe(|| {
            chunked(data, CHUNK).reduce(identity, |mut accumulator, item| {
                accumulator.sum += item.sum;
                accumulator
            })
        }));
        std::panic::set_hook(previous_hook);

        let payload = match result {
            Err(payload) => payload,
            Ok(reduced) => panic!(
                "invariant: identity clone sentinel must panic, but returned {}",
                reduced.sum
            ),
        };
        let message = crate::test_support::panic_message(payload.as_ref());
        assert!(
            message.contains("indexed fan-out failed after partial execution"),
            "unexpected propagated panic: {message}"
        );
    }

    #[test]
    fn parallel_reduce_folds_partials_in_chunk_order() {
        // String concatenation is not commutative, so a misordered partial shows.
        let data: Vec<String> = (0..LEN).map(|value| (value % 10).to_string()).collect();
        let expected: String = data.concat();

        let reduced = chunked(data, CHUNK).reduce(String::new(), |joined, part| joined + part);

        assert_eq!(reduced, expected);
    }

    #[test]
    fn parallel_map_preserves_zero_sized_outputs() {
        let mapped = chunked(vec![1_u8; LEN], CHUNK).map(|_| ());

        assert_eq!(mapped, vec![(); LEN]);
    }
}
