//! Ordered parallel collection into one output allocation.

use std::{num::NonZeroUsize, ops::Range};

use moirai_core::error::{ExecutorError, ExecutorResult, TaskError};

use super::HybridExecutor;
use super::map_output::MapOutput;
use crate::schedule::{WorkClass, WorkScheduler};

impl<S: WorkScheduler> HybridExecutor<S> {
    /// Collect `len` values in order by running `chunk` once per output chunk.
    ///
    /// The output is split into `len.div_ceil(chunk_size)` chunks of
    /// `chunk_size` slots (the last may be shorter). `chunk(index, range)` runs
    /// at most once for each chunk index, on some lane (exactly once when the
    /// call returns `Ok`), and must yield exactly `range.len()` values, which
    /// land in `range` of the result. Values go
    /// straight into the final allocation, with no per-chunk buffers and no
    /// copy at the end. A shutting-down executor runs the chunks on the
    /// calling thread, as [`for_each_indexed_or_inline`](Self::for_each_indexed_or_inline)
    /// does.
    ///
    /// Because no index is visited twice, `chunk` may hand out
    /// disjoint per-index state (for example a mutable input partition keyed
    /// by `index`) under that guarantee.
    ///
    /// ```
    /// use std::num::NonZeroUsize;
    /// use moirai_executor::{SyncTask, global};
    ///
    /// let squares = global()
    ///     .map_collect_chunks_or_inline::<SyncTask, _, _, _>(
    ///         10,
    ///         NonZeroUsize::new(3).unwrap(),
    ///         |_, range| range.map(|index| index * index),
    ///     )
    ///     .unwrap();
    /// assert_eq!(squares, (0..10).map(|index| index * index).collect::<Vec<_>>());
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ExecutorError::SpawnFailed`](moirai_core::error::ExecutorError::SpawnFailed)
    /// when `chunk` panicked, or yielded a different number of values than its
    /// range holds, on any lane, and `SpawnFailed(Cancelled)` or another
    /// scheduling error when a chunk was dropped unrun. Values already produced
    /// are dropped. Length errors are reported even with panic=abort.
    /// Panics from user code require unwinding for recovery.
    pub fn map_collect_chunks_or_inline<'scope, C, R, F, I>(
        &'scope self,
        len: usize,
        chunk_size: NonZeroUsize,
        chunk: F,
    ) -> ExecutorResult<Vec<R>>
    where
        C: WorkClass,
        R: Send + 'scope,
        F: Fn(usize, Range<usize>) -> I + Send + Sync + 'scope,
        I: IntoIterator<Item = R>,
    {
        let mut output = MapOutput::new(len, chunk_size);
        let count = output.chunk_count();
        let chunks = output.chunks();
        self.for_each_indexed_or_inline::<C, _>(count, |index| {
            let range = chunks
                .range(index)
                .expect("invariant: the indexed fan-out visits only configured chunks");
            let values = chunk(index, range);
            // SAFETY: the indexed fan-out, inline or scheduled, invokes this
            // closure exactly once per index in `0..count` and joins before
            // returning, so each output chunk has one writer.
            unsafe { chunks.write_chunk(index, values) };
        })?;
        output
            .try_into_vec()
            .ok_or(ExecutorError::SpawnFailed(TaskError::Panicked))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use moirai_core::error::{ExecutorError, TaskError};

    use crate::{SyncTask, global};

    #[test]
    fn collects_every_chunk_in_order() {
        let values = global()
            .map_collect_chunks_or_inline::<SyncTask, _, _, _>(
                10_007,
                NonZeroUsize::new(64).expect("nonzero"),
                |_, range| range.map(|index| index as u64 * 3),
            )
            .expect("healthy executor");
        assert_eq!(
            values,
            (0..10_007_u64).map(|index| index * 3).collect::<Vec<_>>()
        );
        assert!(
            global()
                .map_collect_chunks_or_inline::<SyncTask, u8, _, _>(
                    0,
                    NonZeroUsize::MIN,
                    |_, range| range.map(|_| 0),
                )
                .expect("healthy executor")
                .is_empty()
        );
    }

    #[test]
    fn a_short_chunk_is_reported_and_drops_what_it_wrote() {
        let result = global().map_collect_chunks_or_inline::<SyncTask, _, _, _>(
            1_000,
            NonZeroUsize::new(10).expect("nonzero"),
            |index, range| {
                let take = if index == 7 {
                    range.len() - 1
                } else {
                    range.len()
                };
                range.take(take).map(|value| vec![value])
            },
        );
        assert_eq!(result, Err(ExecutorError::SpawnFailed(TaskError::Panicked)));
    }
}
