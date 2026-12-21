//! Execution contexts for different iterator strategies.

pub mod async_ctx;
pub mod base;
mod error;
pub mod hybrid;
pub mod parallel;

#[cfg(test)]
mod tests;

pub use async_ctx::AsyncContext;
pub use base::{ExecutionBase, ExecutionContext};
pub use error::ExecutionError;
pub(crate) use error::infallible;
pub use hybrid::{ExecutionStrategy, HybridConfig, HybridContext, PerformanceHistory};
pub use parallel::ParallelContext;

use crate::base::SendPtr;
use std::marker::PhantomData;

// Owned per-item loops shared by every context and by both the inline and the
// chunked path, so one closure instantiates each loop once instead of once per
// context and once per path. They stay generic over the closure so the
// per-item call inlines; only chunk orchestration is erased.

/// Map owned items through `func`, preserving input order.
#[inline]
pub(crate) fn map_owned<T, R, F>(items: Vec<T>, func: &F) -> Vec<R>
where
    F: Fn(T) -> R,
{
    items.into_iter().map(func).collect()
}

/// Keep the owned items `predicate` accepts, preserving input order.
#[inline]
pub(crate) fn filter_owned<T, F>(items: Vec<T>, predicate: &F) -> Vec<T>
where
    F: Fn(&T) -> bool,
{
    items.into_iter().filter(predicate).collect()
}

/// Fold owned items left to right with `func`.
#[inline]
pub(crate) fn reduce_owned<T, F>(items: Vec<T>, func: &F) -> Option<T>
where
    F: Fn(T, T) -> T,
{
    items.into_iter().reduce(func)
}

/// Concatenate filled chunk slots in chunk order into one vector of `total`
/// items.
///
/// # Panics
///
/// Panics if a slot was never written.
pub(crate) fn concat_chunks<R>(chunks: Vec<Option<Vec<R>>>, total: usize) -> Vec<R> {
    let mut results = Vec::with_capacity(total);
    for chunk in chunks {
        results.extend(filled(chunk));
    }
    results
}

/// Unwrap a chunk slot that the fan-out must have written.
#[inline]
pub(crate) fn filled<U>(slot: Option<U>) -> U {
    match slot {
        Some(value) => value,
        None => missing_chunk_result(),
    }
}

#[cold]
#[inline(never)]
fn missing_chunk_result() -> ! {
    panic!("invariant: every chunk index produced a result")
}

/// Which lanes run the chunks of [`map_owned_chunks`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum ChunkLanes {
    /// The global executor's compute lanes, through the indexed fan-out.
    Compute,
    /// Up to this many jobs on the global executor's blocking lane, then the
    /// caller.
    Blocking(usize),
}

/// Split `items` into owned chunks of `chunk_size`, run `op` once per chunk on
/// `lanes`, and return one slot per chunk, in chunk order, each holding that
/// chunk's result.
///
/// Generic only over the item and result types, and only as far as writing
/// each result into its slot: the chunk split and hand-off are keyed by the
/// item type alone, and the slots by the result type alone. The caller's
/// closure arrives as one `dyn` call per chunk, so a new closure costs its own
/// per-item loop and not another copy of the orchestration.
///
/// # Panics
///
/// Panics if `op` panicked, as the chosen lanes report it: the compute
/// fan-out with its partial-execution invariant, the blocking lanes after
/// every other chunk has run.
pub(crate) fn map_owned_chunks<T, U>(
    items: Vec<T>,
    chunk_size: usize,
    lanes: ChunkLanes,
    op: &(dyn Fn(Vec<T>) -> U + Sync),
) -> Vec<Option<U>>
where
    T: Send,
    U: Send,
{
    let chunk_size = chunk_size.max(1);
    let mut slots = ChunkSlots::new(items.len().div_ceil(chunk_size));
    let writer = slots.writer();
    let run_chunk = |index: usize, chunk: Vec<T>| {
        // SAFETY: `run_owned_chunks` hands each chunk index to exactly one
        // call, and `slots` has one slot per chunk and outlives the call.
        unsafe { writer.write(index, op(chunk)) };
    };
    run_owned_chunks(items, chunk_size, lanes, &run_chunk);
    slots.into_slots()
}

/// Split `items` into owned chunks of `chunk_size` and hand each chunk, with
/// its index, to `op` exactly once on `lanes`.
///
/// Generic over the item type only. Taking a chunk leaves an empty `Vec`
/// behind, so dropping the chunk list afterwards frees only the list.
fn run_owned_chunks<T: Send>(
    items: Vec<T>,
    chunk_size: usize,
    lanes: ChunkLanes,
    op: &(dyn Fn(usize, Vec<T>) + Sync),
) {
    let mut chunks = hybrid::owned_chunks(items, chunk_size);
    let chunk_count = chunks.len();
    let chunks_ptr = SendPtr(chunks.as_mut_ptr());

    let run_chunk = |index: usize| {
        assert!(index < chunk_count, "invariant: chunk index in range");
        // SAFETY: both lane kinds visit each index in `0..chunk_count` exactly
        // once, so no two calls touch the same chunk, and `chunks` outlives
        // the joined call.
        let chunk = unsafe { std::mem::take(&mut *chunks_ptr.as_ptr().add(index)) };
        op(index, chunk);
    };

    match lanes {
        ChunkLanes::Compute => crate::base::fan_out_chunks(chunk_count, &run_chunk),
        ChunkLanes::Blocking(lanes) => async_ctx::run_lanes(chunk_count, lanes, &run_chunk),
    }
}

/// One result slot per chunk, each written once by whichever lane ran it.
///
/// Generic over the result type only, so every closure that produces the same
/// result type shares the slot bookkeeping. Dropping it, for example while a
/// chunk panic unwinds, drops the results already written.
pub(crate) struct ChunkSlots<U> {
    slots: Vec<Option<U>>,
}

impl<U: Send> ChunkSlots<U> {
    /// Allocate `count` empty slots.
    pub(crate) fn new(count: usize) -> Self {
        let mut slots = Vec::with_capacity(count);
        for _ in 0..count {
            slots.push(None);
        }
        Self { slots }
    }

    /// A handle that lanes share to fill the slots.
    ///
    /// It borrows the slots mutably, so they cannot be read until every lane
    /// is done with it.
    pub(crate) fn writer(&mut self) -> SlotWriter<'_, U> {
        SlotWriter {
            slots: SendPtr(self.slots.as_mut_ptr()),
            len: self.slots.len(),
            _slots: PhantomData,
        }
    }

    /// The slots in index order, filled or not.
    pub(crate) fn into_slots(self) -> Vec<Option<U>> {
        self.slots
    }
}

/// Shared write access to a [`ChunkSlots`], one write per index.
pub(crate) struct SlotWriter<'slots, U> {
    slots: SendPtr<Option<U>>,
    len: usize,
    _slots: PhantomData<&'slots mut ()>,
}

// SAFETY: a `SlotWriter` hands each slot to exactly one writer (see
// `write`), and the slots are read only after every lane has joined, so
// sharing or sending the handle moves only `U` values between threads.
// Stating the bound here keeps it local instead of relying on `SendPtr`
// being unconditionally `Send` and `Sync`.
unsafe impl<U: Send> Send for SlotWriter<'_, U> {}
// SAFETY: as above.
unsafe impl<U: Send> Sync for SlotWriter<'_, U> {}

impl<U> SlotWriter<'_, U> {
    /// Store `value` in slot `index`.
    ///
    /// # Safety
    ///
    /// No other call may write slot `index`, so each index has at most one
    /// writer across every lane sharing this handle.
    ///
    /// # Panics
    ///
    /// Panics if `index` is out of range.
    #[inline]
    pub(crate) unsafe fn write(&self, index: usize, value: U) {
        assert!(index < self.len, "invariant: slot index in range");
        // SAFETY: `index` is in bounds, the slots outlive this handle's borrow,
        // and the caller guarantees this is the only write to `index`, so no
        // other lane reads or writes the slot concurrently.
        // The slot held `None`, so overwriting it without a drop loses nothing.
        unsafe { self.slots.as_ptr().add(index).write(Some(value)) };
    }
}
