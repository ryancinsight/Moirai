//! Parallel async operations with controlled concurrency.
//!
//! The parallel adapters pull from their upstream lazily and keep at most
//! `concurrency` item futures in flight in the crate's retained slots, so the
//! storage they hold is proportional to the limit, not to the input.

use futures_core::Stream;
use futures_util::stream::{Map, StreamExt};
use pin_project_lite::pin_project;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use super::traits::AsyncIterator;
use crate::stream::{RetainedBuffered, retained_buffered, retained_unordered};

pin_project! {
    /// [`Stream`] view of an [`AsyncIterator`], for the retained slot executors.
    struct AsStream<I> {
        #[pin]
        iter: I,
    }
}

impl<I: AsyncIterator> Stream for AsStream<I> {
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.project().iter.poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

/// Parallel async map; see [`AsyncParallelIterator::par_map`](super::AsyncParallelIterator::par_map).
#[must_use = "async iterators do nothing unless polled"]
pub struct ParAsyncMap<I, F>
where
    I: AsyncIterator,
    F: ParMapFn<I::Item>,
{
    inner: RetainedBuffered<Map<AsStream<I>, F>>,
}

/// Item closure accepted by [`ParAsyncMap`]: `FnMut(T) -> impl Future`.
///
/// Implemented for every matching closure; it only names the closure's future
/// type so the adapter can store its in-flight work inline.
pub trait ParMapFn<T>: FnMut(T) -> Self::Fut {
    /// Future returned for each item.
    type Fut: Future;
}

impl<T, F, Fut> ParMapFn<T> for F
where
    F: FnMut(T) -> Fut,
    Fut: Future,
{
    type Fut = Fut;
}

impl<I, F> ParAsyncMap<I, F>
where
    I: AsyncIterator,
    F: ParMapFn<I::Item>,
{
    pub(super) fn new(iter: I, concurrency: usize, map_fn: F) -> Self {
        let source = AsStream { iter }.map(map_fn);
        Self {
            inner: retained_buffered(source, concurrency.max(1)),
        }
    }
}

impl<I, F> AsyncIterator for ParAsyncMap<I, F>
where
    I: AsyncIterator,
    F: ParMapFn<I::Item> + Send,
    F::Fut: Send,
    <F::Fut as Future>::Output: Send,
{
    type Item = <F::Fut as Future>::Output;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.get_mut().inner).poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

pin_project! {
    /// Predicate future paired with the item it judges.
    pub(crate) struct KeepIf<T, Fut> {
        item: Option<T>,
        #[pin]
        fut: Fut,
    }
}

impl<T, Fut> Future for KeepIf<T, Fut>
where
    Fut: Future<Output = bool>,
{
    type Output = Option<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.project();
        let keep = ready!(this.fut.poll(cx));
        let item = this.item.take();
        Poll::Ready(if keep { item } else { None })
    }
}

pin_project! {
    /// Stream turning each upstream item into a [`KeepIf`] future.
    pub(crate) struct Probe<I, F> {
        #[pin]
        iter: I,
        filter_fn: F,
    }
}

/// Predicate closure accepted by [`ParAsyncFilter`]: `FnMut(&T) -> impl Future<Output = bool>`.
pub trait ParFilterFn<T>: FnMut(&T) -> Self::Fut {
    /// Future returned for each item.
    type Fut: Future<Output = bool>;
}

impl<T, F, Fut> ParFilterFn<T> for F
where
    F: FnMut(&T) -> Fut,
    Fut: Future<Output = bool>,
{
    type Fut = Fut;
}

impl<I, F> Stream for Probe<I, F>
where
    I: AsyncIterator,
    F: ParFilterFn<I::Item>,
{
    type Item = KeepIf<I::Item, F::Fut>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();
        let next = ready!(this.iter.poll_next(cx)).map(|item| {
            let fut = (this.filter_fn)(&item);
            KeepIf {
                item: Some(item),
                fut,
            }
        });
        Poll::Ready(next)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

/// Parallel async filter; see [`AsyncParallelIterator::par_filter`](super::AsyncParallelIterator::par_filter).
#[must_use = "async iterators do nothing unless polled"]
pub struct ParAsyncFilter<I, F>
where
    I: AsyncIterator,
    F: ParFilterFn<I::Item>,
{
    inner: RetainedBuffered<Probe<I, F>>,
}

impl<I, F> ParAsyncFilter<I, F>
where
    I: AsyncIterator,
    F: ParFilterFn<I::Item>,
{
    pub(super) fn new(iter: I, concurrency: usize, filter_fn: F) -> Self {
        Self {
            inner: retained_buffered(Probe { iter, filter_fn }, concurrency.max(1)),
        }
    }
}

impl<I, F> AsyncIterator for ParAsyncFilter<I, F>
where
    I: AsyncIterator,
    F: ParFilterFn<I::Item> + Send,
    F::Fut: Send,
{
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let inner = &mut self.get_mut().inner;
        loop {
            match ready!(Pin::new(&mut *inner).poll_next(cx)) {
                Some(Some(item)) => return Poll::Ready(Some(item)),
                Some(None) => {}
                None => return Poll::Ready(None),
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // Each admitted item may be rejected, so only the upper bound holds.
        (0, self.inner.size_hint().1)
    }
}

/// Parallel async for_each with concurrency control.
///
/// Returns a real `Future` driven by the caller's runtime — it never blocks the
/// executor. `for_each` is order-independent, so it reuses completion-order
/// retained slots without head-of-line blocking while keeping at most
/// `concurrency` item futures in flight. Items are pulled lazily.
pub(super) async fn for_each<I, F, Fut>(iter: I, concurrency: usize, func: F)
where
    I: AsyncIterator,
    F: FnMut(I::Item) -> Fut + Send,
    Fut: Future<Output = ()> + Send,
{
    retained_unordered(AsStream { iter }.map(func), concurrency)
        .for_each(|()| async {})
        .await;
}
