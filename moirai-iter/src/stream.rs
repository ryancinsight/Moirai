//! [Stage::with] selects [Inline], [Scoped], [Local] or [Scheduled] for
//! fallible mapping. The first delivered error retires all remaining slots.
//! [Fold] reduces incrementally. [Stage::map] polls borrowed futures
//! locally and [Stage::scoped] joins bounded scheduler jobs. The worker
//! dispatch rules below apply to [ConcurrentStreamExt].
//!
//! Concurrent stream combinators dispatched to the unified hybrid scheduler.
//!
//! The caller expresses **how much concurrency the work warrants** via `limit`,
//! and the combinator does no more than that:
//!
//! - `limit == 1` — the work does not warrant concurrency: each item future runs
//!   **inline and sequentially** on the consuming thread, with no spawn, no
//!   cross-thread hop, no channel, and no retained concurrent buffer.
//! - `limit > 1` — items are **distributed across the scheduler's worker
//!   threads**, up to `limit` in flight, so the hybrid `ThreadScheduler` runs
//!   them in parallel.
//!
//! The API says `concurrent`, not `parallel`, because at `limit > 1` an item
//! future may still be I/O-bound and never saturate a core; concurrency is the
//! contract, the execution mechanism is the scheduler's to optimize.
//!
//! Two ordering disciplines, same dispatch:
//!
//! - [`concurrent_map`](ConcurrentStreamExt::concurrent_map) yields in
//!   **completion order** through retained bounded future slots, avoiding
//!   head-of-line blocking.
//! - [`concurrent_map_ordered`](ConcurrentStreamExt::concurrent_map_ordered)
//!   yields in **input order** through retained bounded future slots — a slow
//!   early item delays later-completed items, but order is preserved without a
//!   separate reorder task per input.
//!
//! Only operations whose per-item work is heavy enough to outweigh a thread hop
//! belong here. **Cheap, sequential operations — filtering on a simple
//! predicate, light maps — should use the standard [`StreamExt`] combinators**
//! (`map`, `filter`, `filter_map`), which run inline; they compose directly with
//! `concurrent_map`, e.g. `stream.concurrent_map(n, heavy).filter_map(cheap)`.
//!
//! Design, building on the lessons of the [`parallel-stream`](https://docs.rs/parallel-stream)
//! crate but routed through moirai's own infrastructure:
//!
//! - **Unified scheduler.** At `limit > 1` each item future is spawned on
//!   [`moirai_executor::global()`] — the same work-stealing scheduler that backs
//!   `spawn_async` and the parallel iterators. The result is handed back through
//!   a one-shot channel ([`ScheduledItem`]). Dropping the receiver stops
//!   subsequent work and wakes a suspended worker to release its future.
//!   The consuming stream awaits that channel cooperatively.
//! - **Bounded by construction.** `limit` caps in-flight item futures — the
//!   central lesson from `parallel-stream`: stream fan-out must be bounded,
//!   never unbounded.
//! - **Static dispatch.** Generic over the stream, the closure, and the
//!   item future; the spawned result is a named [`ScheduledItem`] future and the
//!   sequential/distributed split is a [`Either`] chosen once per stream.
//!   The sequential path pins the source and single item future together.
//!
//! # Performance — sizing `limit`
//!
//! The distributed path (`limit > 1`) pays a per-item dispatch cost: the spawn,
//! the one-shot hand-back, and a cross-thread wake. The `limit == 1` path
//! polls the active future directly with the consumer's waker.
//!
//! For cheap item work the dispatch overhead can dominate. Run
//! `tests/stream_overhead.rs` to measure it on the target host and choose
//! the combinator based on the workload:
//!
//! - **Lazy, item-at-a-time, latency-bound (I/O):** prefer `limit == 1` or the
//!   inline [`StreamExt`] combinators — the work, when it is real, amortizes the
//!   hop itself.
//! - **Eager bulk of many cheap CPU items:** use the parallel iterators
//!   ([`crate::moirai_iter_parallel`]), which **chunk** the data and spawn once
//!   per chunk — amortizing the same dispatch cost over hundreds of items. This
//!   stream deliberately trades that batching away for per-item laziness; it is
//!   not the tool for bulk cheap compute, and does not duplicate it.
//!
//! ```no_run
//! use futures::StreamExt;
//! use moirai_iter::stream::ConcurrentStreamExt;
//!
//! # async fn demo() {
//! let source = futures::stream::iter(0..1_000u64);
//! // Up to 16 item futures in flight; the scheduler distributes them.
//! let doubled: Vec<u64> = source.concurrent_map(16, |x| async move { x * 2 }).collect().await;
//! # let _ = doubled;
//! # }
//! ```

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;
use futures_util::StreamExt;
use futures_util::future::Either;
use moirai_utils::oneshot;

mod slots;
mod stage;
mod worker;
pub use moirai_stream::{Fold, try_fold_async};
pub use stage::{Inline, Local, Plan, Scheduled, Scoped, Stage, StageError};

pub(crate) use slots::{RetainedBuffered, retained_buffered, retained_unordered};

/// A future resolving to the output of an item spawned on the unified scheduler.
///
/// Awaiting it is *cooperative*: it registers the task waker on a one-shot
/// channel and yields the worker. The future stores only the channel receiver.
#[must_use = "dropping a ScheduledItem requests cancellation"]
pub struct ScheduledItem<R> {
    rx: oneshot::Receiver<R>,
}

impl<R> Future for ScheduledItem<R> {
    type Output = R;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<R> {
        match self.get_mut().rx.poll_recv(cx) {
            Poll::Ready(Ok(value)) => Poll::Ready(value),
            // Cancellation means the spawned task's sender was dropped without
            // sending: the runtime shut down before running it, or the item
            // future panicked (the spawn layer caught it). Surface it.
            Poll::Ready(Err(())) => panic!(
                "concurrent-stream item dropped before completing (runtime shut down or item panicked)"
            ),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// The receiver is the cancellation handle. Admission and completion are
/// separate so fallible stages can retain the original executor error.
fn spawn_on_scheduler<Fut, R>(
    fut: Fut,
) -> (ScheduledItem<R>, Result<(), moirai_core::ExecutorError>)
where
    Fut: Future<Output = R> + Send + 'static,
    R: Send + 'static,
{
    let (tx, rx) = oneshot::channel();
    let admission = moirai_executor::global().spawn_async_detached(worker::Publish::new(fut, tx));
    (ScheduledItem { rx }, admission)
}

/// Pin the source and one in-flight future together, keeping the returned
/// stream movable even when either needs pinning. Fuse the source so callers
/// can continue polling after exhaustion as with the retained streams.
fn inline_items<S, F, Fut>(stream: S, f: F) -> impl Stream<Item = Fut::Output> + Send + Unpin
where
    S: Stream + Send + 'static,
    F: FnMut(S::Item) -> Fut + Send + 'static,
    Fut: Future + Send + 'static,
{
    Box::pin(stream.then(f).fuse())
}

/// The infallible API observes rejected admissions through a closed
/// receiver in delivery order. Both modes reuse Stage's retained slots.
#[inline]
fn concurrent<const ORDERED: bool, S, F, Fut, R>(
    stream: S,
    limit: usize,
    mut f: F,
) -> impl Stream<Item = R> + Send
where
    S: Stream + Send + 'static,
    S::Item: Send + 'static,
    F: FnMut(S::Item) -> Fut + Send + 'static,
    Fut: Future<Output = R> + Send + 'static,
    R: Send + 'static,
{
    if limit <= 1 {
        Either::Left(inline_items(stream, f))
    } else {
        let stage = Stage::<ORDERED>::bounded(
            std::num::NonZeroUsize::new(limit).expect("limit exceeds one"),
        );
        Either::Right(stage.map(stream, move |item| spawn_on_scheduler(f(item)).0))
    }
}

/// Concurrent [`Stream`] combinators dispatched through the unified hybrid
/// scheduler.
///
/// Implemented for every [`Stream`]; bring it into scope to call the
/// `concurrent_*` methods on any stream. See the [module docs](self) for when to
/// reach for these versus the inline [`StreamExt`] combinators, and for the
/// ordered/unordered distinction.
pub trait ConcurrentStreamExt: Stream + Sized {
    /// Map each item through the async `f`, keeping up to `limit` item futures
    /// in flight and yielding results in **completion order** (unordered — no
    /// head-of-line blocking).
    ///
    /// `limit == 1` runs each item inline and sequentially with no spawn or
    /// cross-thread hop; `limit > 1` distributes items across the scheduler's
    /// worker threads. `limit` is clamped to at least 1.
    fn concurrent_map<F, Fut, R>(self, limit: usize, f: F) -> impl Stream<Item = R> + Send
    where
        Self: Send + 'static,
        Self::Item: Send + 'static,
        F: FnMut(Self::Item) -> Fut + Send + 'static,
        Fut: Future<Output = R> + Send + 'static,
        R: Send + 'static,
    {
        concurrent::<false, _, _, _, _>(self, limit, f)
    }

    /// Map each item through the async `f`, keeping up to `limit` item futures
    /// in flight and yielding results in **input order**.
    ///
    /// Order-preserving: a slow early item delays yielding later-completed items
    /// (head-of-line blocking). Prefer [`concurrent_map`](Self::concurrent_map)
    /// when order does not matter. Same `limit` semantics — `1` is sequential
    /// and inline, `> 1` distributes across workers; clamped to at least 1.
    fn concurrent_map_ordered<F, Fut, R>(self, limit: usize, f: F) -> impl Stream<Item = R> + Send
    where
        Self: Send + 'static,
        Self::Item: Send + 'static,
        F: FnMut(Self::Item) -> Fut + Send + 'static,
        Fut: Future<Output = R> + Send + 'static,
        R: Send + 'static,
    {
        concurrent::<true, _, _, _, _>(self, limit, f)
    }

    /// Run the async `f` for every item with up to `limit` futures in flight,
    /// completing once every item is done. Order-independent, so dispatched
    /// through the unordered path.
    ///
    /// Same `limit` semantics as [`concurrent_map`](Self::concurrent_map): `1`
    /// is sequential and inline, `> 1` distributes across workers; clamped to at
    /// least 1.
    fn concurrent_for_each<F, Fut>(self, limit: usize, f: F) -> impl Future<Output = ()> + Send
    where
        Self: Send + 'static,
        Self::Item: Send + 'static,
        F: FnMut(Self::Item) -> Fut + Send + 'static,
        Fut: Future<Output = ()> + Send + 'static,
    {
        self.concurrent_map(limit, f).for_each(|()| async {})
    }
}

impl<S: Stream + Sized> ConcurrentStreamExt for S {}

#[cfg(test)]
mod tests;
