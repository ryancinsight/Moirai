//! Parallel execution context.

use super::base::ExecutionBase;
use super::hybrid::owned_chunks;
use crate::base::SendPtr;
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
    fn map_owned_chunks<T, U, F>(&self, items: Vec<T>, op: F) -> Vec<U>
    where
        T: Send,
        U: Send,
        F: Fn(Vec<T>) -> U + Sync,
    {
        let chunk_size = self.chunk_size.max(1);
        let chunks = owned_chunks(items, chunk_size);
        let num_chunks = chunks.len();

        // One owned input slot and one owned output slot per chunk. The chunk
        // is taken out and the result written back through the same index, so
        // ordering falls out of the index domain rather than a post-hoc sort of
        // whatever arrived — the previous channel collect ended as soon as the
        // senders dropped, so a panicking chunk silently returned a short `Vec`.
        let mut chunks: Vec<Option<Vec<T>>> = chunks.into_iter().map(Some).collect();
        let mut chunk_results: Vec<Option<U>> = (0..num_chunks).map(|_| None).collect();
        let chunks_ptr = SendPtr(chunks.as_mut_ptr());
        let results_ptr = SendPtr(chunk_results.as_mut_ptr());

        // SAFETY: the fan-out visits each index in `0..num_chunks` exactly once,
        // so no two lanes touch the same input or output slot, and both vectors
        // outlive the joined call.
        let run_chunk = |idx: usize| unsafe {
            let chunk = (*chunks_ptr.as_ptr().add(idx))
                .take()
                .expect("invariant: each chunk is claimed by exactly one index");
            *results_ptr.as_ptr().add(idx) = Some(op(chunk));
        };

        let run_on_global = moirai_executor::global()
            .for_each_indexed::<moirai_executor::schedule::SyncTask, _>(num_chunks, &run_chunk);

        if crate::base::sequential_fallback_permitted(&run_on_global) {
            (0..num_chunks).for_each(run_chunk);
        }

        chunk_results
            .into_iter()
            .map(|slot| slot.expect("invariant: every chunk index produced a result"))
            .collect()
    }

    /// Execute an iterator operation with parallel processing
    pub fn execute_iter<T, F, R>(
        &self,
        items: Vec<T>,
        func: F,
    ) -> Result<Vec<R>, Box<dyn std::error::Error + Send + Sync>>
    where
        T: Send + 'static,
        F: Fn(T) -> R + Send + Sync + 'static,
        R: Send + 'static,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let chunk_size = self.chunk_size.max(1);

        if items.len() <= chunk_size {
            return Ok(items.into_iter().map(func).collect());
        }

        let item_count = items.len();
        let chunk_results: Vec<Vec<R>> =
            self.map_owned_chunks(items, |chunk| chunk.into_iter().map(&func).collect());

        let mut results = Vec::with_capacity(item_count);
        for chunk in chunk_results {
            results.extend(chunk);
        }

        Ok(results)
    }

    /// Execute a filter operation in parallel while preserving input order.
    pub fn execute_filter<T, F>(
        &self,
        items: Vec<T>,
        predicate: F,
    ) -> Result<Vec<T>, Box<dyn std::error::Error + Send + Sync>>
    where
        T: Send + 'static,
        F: Fn(&T) -> bool + Send + Sync + 'static,
    {
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let chunk_size = self.chunk_size.max(1);

        if items.len() <= chunk_size {
            return Ok(items.into_iter().filter(|item| predicate(item)).collect());
        }

        let chunk_results: Vec<Vec<T>> = self.map_owned_chunks(items, |chunk| {
            chunk.into_iter().filter(|item| predicate(item)).collect()
        });
        let total_len = chunk_results.iter().map(Vec::len).sum();
        let mut results = Vec::with_capacity(total_len);
        for chunk in chunk_results {
            results.extend(chunk);
        }

        Ok(results)
    }

    /// Execute a chunked parallel reduction while combining partials in index order.
    pub fn execute_reduce<T, F>(
        &self,
        items: Vec<T>,
        func: F,
    ) -> Result<Option<T>, Box<dyn std::error::Error + Send + Sync>>
    where
        T: Send + 'static,
        F: Fn(T, T) -> T + Send + Sync + 'static,
    {
        if items.is_empty() {
            return Ok(None);
        }

        let chunk_size = self.chunk_size.max(1);

        if items.len() <= chunk_size {
            return Ok(items.into_iter().reduce(func));
        }

        let partials = self.map_owned_chunks(items, |chunk| chunk.into_iter().reduce(&func));
        Ok(partials.into_iter().flatten().reduce(func))
    }

    /// Execute a closure with the context
    pub fn execute<F, R>(&self, func: F) -> Result<R, Box<dyn std::error::Error + Send + Sync>>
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
}
