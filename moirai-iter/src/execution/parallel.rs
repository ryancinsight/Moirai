//! Parallel execution context.

use super::base::ExecutionBase;
use super::error::ExecutionError;
use super::{
    ChunkLanes, concat_chunks, filled, filter_owned, map_owned, map_owned_chunks, reduce_owned,
};
use std::fmt::Debug;

/// Parallel execution context for CPU-bound work
///
/// Work runs on the process-wide scheduler rather than a context-owned pool,
/// so several contexts share one worker set instead of over-subscribing the
/// machine with a thread pool each.
#[derive(Clone)]
pub struct ParallelContext {
    chunk_size: usize,
}

impl Default for ParallelContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Debug for ParallelContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParallelContext")
            .field("chunk_size", &self.chunk_size)
            .finish()
    }
}

impl ParallelContext {
    /// Create a new parallel context with the default chunk size
    pub fn new() -> Self {
        Self { chunk_size: 1000 }
    }

    /// Create with specific chunk size
    pub fn with_chunk_size(chunk_size: usize) -> Self {
        Self { chunk_size }
    }
}

impl ParallelContext {
    /// Split `items` into owned chunks, run `op` once per chunk on the global
    /// executor's compute lanes, and return one filled slot per chunk in chunk
    /// order.
    ///
    /// Each chunk is taken out of one input slot and its result written to the
    /// matching output slot, so ordering falls out of the index domain rather
    /// than a post-hoc sort of whatever arrived, and a panicking chunk reaches
    /// the caller instead of shortening the result.
    fn map_owned_chunks<T, U>(
        &self,
        items: Vec<T>,
        op: &(dyn Fn(Vec<T>) -> U + Sync),
    ) -> Vec<Option<U>>
    where
        T: Send,
        U: Send,
    {
        map_owned_chunks(items, self.chunk_size, ChunkLanes::Compute, op)
    }

    /// Execute an iterator operation with parallel processing
    pub fn execute_iter<T, F, R>(&self, items: Vec<T>, func: F) -> Result<Vec<R>, ExecutionError>
    where
        T: Send + 'static,
        F: Fn(T) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let chunk_size = self.chunk_size.max(1);
        let map_chunk = |chunk: Vec<T>| map_owned(chunk, &func);

        if items.len() <= chunk_size {
            return Ok(map_chunk(items));
        }

        let item_count = items.len();
        Ok(concat_chunks(
            self.map_owned_chunks(items, &map_chunk),
            item_count,
        ))
    }

    /// Execute a filter operation in parallel while preserving input order.
    pub fn execute_filter<T, F>(
        &self,
        items: Vec<T>,
        predicate: F,
    ) -> Result<Vec<T>, ExecutionError>
    where
        T: Send + 'static,
        F: Fn(&T) -> bool + Send + Sync + 'static,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let chunk_size = self.chunk_size.max(1);
        let filter_chunk = |chunk: Vec<T>| filter_owned(chunk, &predicate);

        if items.len() <= chunk_size {
            return Ok(filter_chunk(items));
        }

        let chunk_results = self.map_owned_chunks(items, &filter_chunk);
        let total_len = chunk_results
            .iter()
            .map(|chunk| chunk.as_ref().map_or(0, Vec::len))
            .sum();
        Ok(concat_chunks(chunk_results, total_len))
    }

    /// Execute a chunked parallel reduction while combining partials in index order.
    pub fn execute_reduce<T, F>(&self, items: Vec<T>, func: F) -> Result<Option<T>, ExecutionError>
    where
        T: Send + 'static,
        F: Fn(T, T) -> T + Send + Sync + 'static,
    {
        if items.is_empty() {
            return Ok(None);
        }

        let chunk_size = self.chunk_size.max(1);
        let reduce_chunk = |chunk: Vec<T>| reduce_owned(chunk, &func);

        if items.len() <= chunk_size {
            return Ok(reduce_chunk(items));
        }

        let partials = self.map_owned_chunks(items, &reduce_chunk);
        Ok(partials.into_iter().filter_map(filled).reduce(&func))
    }

    /// Execute a closure with the context
    pub fn execute<F, R>(&self, func: F) -> Result<R, ExecutionError>
    where
        F: FnOnce() -> R + Send,
        R: Send,
    {
        // Execute immediately in parallel context
        Ok(func())
    }
}

impl ExecutionBase for ParallelContext {
    fn context_type(&self) -> &'static str {
        "Parallel"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::panic_message;

    const CHUNK: usize = 8;
    const ITEMS: usize = CHUNK * 5;

    #[test]
    fn execute_iter_returns_every_item_in_input_order() {
        let context = ParallelContext::with_chunk_size(CHUNK);
        let items: Vec<usize> = (0..ITEMS).collect();

        let doubled = context
            .execute_iter(items.clone(), |item| item * 2)
            .expect("chunked execution must succeed");

        assert_eq!(
            doubled,
            items.iter().map(|item| item * 2).collect::<Vec<_>>(),
            "results must follow input order, not completion order"
        );
    }

    #[test]
    fn execute_iter_propagates_a_chunk_panic_instead_of_truncating() {
        // The previous channel-collect ended when the senders dropped, so a
        // panicking chunk returned a short `Vec` and the caller could not tell.
        // A missing chunk must surface, not shrink the result.
        let context = ParallelContext::with_chunk_size(CHUNK);
        let items: Vec<usize> = (0..ITEMS).collect();

        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome = std::panic::catch_unwind(move || {
            context.execute_iter(items, |item| {
                assert_ne!(item, ITEMS - 1, "chunk panic");
                item
            })
        });
        std::panic::set_hook(previous_hook);

        let payload = outcome
            .expect_err("a panicking chunk must reach the caller rather than shorten the result");
        // The chunk's own payload does not travel: the fan-out converts it to a
        // spawn error and panics with its own invariant, which is what names
        // the partial execution the caller must not retry.
        let message = panic_message(&*payload);
        assert!(
            message.contains("indexed fan-out failed after partial execution"),
            "the fan-out must report partial execution, got {message:?}"
        );
    }

    /// Run `op` with the panic hook silenced and return its panic message.
    fn quiet_panic_message<R>(op: impl FnOnce() -> R + std::panic::UnwindSafe) -> String {
        let previous_hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let outcome = std::panic::catch_unwind(op);
        std::panic::set_hook(previous_hook);
        let payload = outcome
            .err()
            .expect("a panicking chunk must reach the caller");
        panic_message(&*payload).to_owned()
    }

    #[test]
    fn execute_filter_propagates_a_chunk_panic_instead_of_dropping_it() {
        let context = ParallelContext::with_chunk_size(CHUNK);
        let items: Vec<usize> = (0..ITEMS).collect();

        let message = quiet_panic_message(move || {
            context.execute_filter(items, |item| {
                assert_ne!(*item, ITEMS - 1, "chunk panic");
                item % 2 == 0
            })
        });

        assert!(
            message.contains("indexed fan-out failed after partial execution"),
            "a panicking filter chunk must surface as a partial fan-out, got {message:?}"
        );
    }

    #[test]
    fn execute_reduce_propagates_a_chunk_panic_instead_of_skipping_it() {
        let context = ParallelContext::with_chunk_size(CHUNK);
        let items: Vec<usize> = (0..ITEMS).collect();

        let message = quiet_panic_message(move || {
            context.execute_reduce(items, |left, right| {
                assert_ne!(right, ITEMS - 1, "chunk panic");
                left + right
            })
        });

        assert!(
            message.contains("indexed fan-out failed after partial execution"),
            "a panicking reduce chunk must surface as a partial fan-out, got {message:?}"
        );
    }

    #[test]
    fn execute_filter_and_reduce_keep_input_order_across_chunks() {
        let context = ParallelContext::with_chunk_size(CHUNK);
        let items: Vec<usize> = (0..ITEMS).collect();

        let kept = context
            .execute_filter(items.clone(), |item| item % 3 == 0)
            .expect("chunked filter must succeed");
        assert_eq!(
            kept,
            items
                .iter()
                .copied()
                .filter(|item| item % 3 == 0)
                .collect::<Vec<_>>()
        );

        // Concatenation is not commutative, so a misordered partial shows.
        let joined = context
            .execute_reduce(
                items.iter().map(|item| item.to_string()).collect(),
                |left, right| left + "," + &right,
            )
            .expect("chunked reduce must succeed");
        let expected = items
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        assert_eq!(joined.as_deref(), Some(expected.as_str()));
    }
}
