//! Core async iterator traits.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use super::adapters::{
    AsyncEnumerate, AsyncFilter, AsyncMap, AsyncParallelAdapter, AsyncSkip, AsyncTake, AsyncZip,
};
use super::consumers::{AsyncCollect, AsyncFold, AsyncForEach, AsyncNext, AsyncReduce};
use super::drain::{DrainSink, Drained};
use super::in_place::{InPlaceBuffer, InPlaceOp, InPlaceProof};
use super::parallel::{self, ParAsyncFilter, ParAsyncMap};

/// A lazily evaluated, poll-driven sequence of values (ADR 0018).
///
/// Every adapter and terminal advances only when polled. A user future
/// returned by a closure is polled in place by the adapter that created it, so
/// `Pending` propagates to the caller's waker and no thread is parked: a
/// pipeline can be driven from inside `join!` alongside the futures that
/// complete its items. Prefix adapters such as [`take`](Self::take) stop
/// polling their upstream once satisfied, so unneeded items are never
/// produced.
pub trait AsyncIterator: Send {
    /// The type of items yielded by this async iterator
    type Item: Send;

    /// Attempt to pull the next item.
    ///
    /// Returns `Poll::Ready(Some(item))` for the next item, `Poll::Ready(None)`
    /// when the sequence is exhausted, and `Poll::Pending` after registering
    /// `cx`'s waker when the next item is not ready yet. Behaviour after
    /// `Ready(None)` is implementation-defined; the provided sources and
    /// adapters keep returning `Ready(None)`.
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>>;

    /// Bounds on the number of items left, as for [`Iterator::size_hint`].
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, None)
    }

    /// Crate-internal fast path: push every item that is ready now into `sink`.
    ///
    /// Returns `Pending` exactly where [`poll_next`](Self::poll_next) would,
    /// `Ready(Exhausted)` once the sequence ends and `Ready(Stopped)` when the
    /// sink breaks. The default loops over `poll_next`; this crate's sources
    /// and adapters override it with a local loop (see the `drain` module).
    #[doc(hidden)]
    #[inline]
    fn poll_drain<S>(mut self: Pin<&mut Self>, cx: &mut Context<'_>, sink: &mut S) -> Poll<Drained>
    where
        Self: Sized,
        S: DrainSink<Self::Item>,
    {
        loop {
            let Some(item) = ready!(self.as_mut().poll_next(cx)) else {
                return Poll::Ready(Drained::Exhausted);
            };
            if sink.push(item, cx).is_break() {
                return Poll::Ready(Drained::Stopped);
            }
        }
    }

    /// Crate-internal hook for collecting into the source vector in place.
    ///
    /// Only this crate's vector source and its one-in, at-most-one-out
    /// adapters return `Some`; the proof type cannot be constructed elsewhere,
    /// so other implementations keep this default.
    #[doc(hidden)]
    fn in_place_source(
        self: Pin<&mut Self>,
        op: InPlaceOp,
    ) -> Option<(InPlaceProof<Self>, InPlaceBuffer)>
    where
        Self: Sized,
    {
        let _ = op;
        None
    }

    /// Future resolving to the next item, for `while let Some(x) = it.next().await`.
    fn next(&mut self) -> AsyncNext<'_, Self>
    where
        Self: Sized + Unpin,
    {
        AsyncNext::new(self)
    }

    /// Async map operation that transforms each element
    fn map<F, Fut>(self, map_fn: F) -> AsyncMap<Self, F, Fut>
    where
        Self: Sized,
        F: FnMut(Self::Item) -> Fut + Send,
        Fut: Future + Send,
        Fut::Output: Send,
    {
        AsyncMap::new(self, map_fn)
    }

    /// Async filter operation
    fn filter<F, Fut>(self, filter_fn: F) -> AsyncFilter<Self, F, Fut>
    where
        Self: Sized,
        F: FnMut(&Self::Item) -> Fut + Send,
        Fut: Future<Output = bool> + Send,
    {
        AsyncFilter::new(self, filter_fn)
    }

    /// Yield at most `count` items; the upstream is not polled after that.
    fn take(self, count: usize) -> AsyncTake<Self>
    where
        Self: Sized,
    {
        AsyncTake::new(self, count)
    }

    /// Discard `count` items from the logical async stream prefix.
    fn skip(self, count: usize) -> AsyncSkip<Self>
    where
        Self: Sized,
    {
        AsyncSkip::new(self, count)
    }

    /// Pair each item with its zero-based logical stream position.
    fn enumerate(self) -> AsyncEnumerate<Self>
    where
        Self: Sized,
    {
        AsyncEnumerate::new(self)
    }

    /// Pair items with another async iterator, stopping at the shorter input.
    fn zip<J>(self, other: J) -> AsyncZip<Self, J>
    where
        Self: Sized,
        J: AsyncIterator,
    {
        AsyncZip::new(self, other)
    }

    /// Async for_each operation with side effects
    fn for_each<F, Fut>(self, func: F) -> AsyncForEach<Self, F, Fut>
    where
        Self: Sized,
        F: FnMut(Self::Item) -> Fut + Send,
        Fut: Future<Output = ()> + Send,
    {
        AsyncForEach::new(self, func)
    }

    /// Collect into a vector asynchronously
    fn collect<C>(self) -> AsyncCollect<Self, C>
    where
        Self: Sized,
        C: FromIterator<Self::Item>,
    {
        AsyncCollect::new(self)
    }

    /// Fold operation with async function
    fn fold<T, F, Fut>(self, init: T, fold_fn: F) -> AsyncFold<Self, T, F, Fut>
    where
        Self: Sized,
        F: FnMut(T, Self::Item) -> Fut + Send,
        Fut: Future<Output = T> + Send,
        T: Send,
    {
        AsyncFold::new(self, init, fold_fn)
    }

    /// Reduce operation for async iterators
    fn reduce<F, Fut>(self, reduce_fn: F) -> AsyncReduce<Self, F, Fut>
    where
        Self: Sized,
        F: FnMut(Self::Item, Self::Item) -> Fut + Send,
        Fut: Future<Output = Self::Item> + Send,
    {
        AsyncReduce::new(self, reduce_fn)
    }

    /// Convert to parallel iterator for hybrid processing
    fn into_parallel(self) -> AsyncParallelAdapter<Self>
    where
        Self: Sized,
    {
        AsyncParallelAdapter::new(self)
    }
}

impl<I> AsyncIterator for &mut I
where
    I: AsyncIterator + Unpin + ?Sized,
{
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut **self.get_mut()).poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (**self).size_hint()
    }
}

/// Parallel async iterator for CPU+async hybrid workloads
pub trait AsyncParallelIterator: AsyncIterator {
    /// Map with at most `concurrency` item futures in flight, yielding in input order.
    fn par_map<F, Fut>(self, concurrency: usize, map_fn: F) -> ParAsyncMap<Self, F>
    where
        Self: Sized,
        F: FnMut(Self::Item) -> Fut + Send,
        Fut: Future + Send,
        Fut::Output: Send,
    {
        ParAsyncMap::new(self, concurrency, map_fn)
    }

    /// Filter with at most `concurrency` predicate futures in flight, in input order.
    fn par_filter<F, Fut>(self, concurrency: usize, filter_fn: F) -> ParAsyncFilter<Self, F>
    where
        Self: Sized,
        F: FnMut(&Self::Item) -> Fut + Send,
        Fut: Future<Output = bool> + Send,
    {
        ParAsyncFilter::new(self, concurrency, filter_fn)
    }

    /// Execute side effects in parallel with async operations.
    ///
    /// Returns a real `Future` driven by the caller's runtime; unlike a blocking
    /// consumer it never blocks the async executor.
    fn par_for_each<F, Fut>(self, concurrency: usize, func: F) -> impl Future<Output = ()> + Send
    where
        Self: Sized,
        F: FnMut(Self::Item) -> Fut + Send,
        Fut: Future<Output = ()> + Send,
    {
        parallel::for_each(self, concurrency, func)
    }
}

/// Trait for converting types into async iterators
pub trait IntoAsyncIterator {
    /// The type of items yielded by this async iterator
    type Item: Send;
    /// The resulting async iterator type
    type IntoAsyncIter: AsyncIterator<Item = Self::Item>;

    /// Convert the type into an async iterator
    fn into_async_iter(self) -> Self::IntoAsyncIter;
}
