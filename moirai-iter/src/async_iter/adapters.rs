//! Lazy adapters transforming async iterators.
//!
//! Each adapter pulls from its upstream only when polled and polls any user
//! future it created in place, so it never blocks the polling thread.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use pin_project_lite::pin_project;

use super::traits::{AsyncIterator, AsyncParallelIterator};

pin_project! {
    /// Async map operation; see [`AsyncIterator::map`].
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncMap<I, F, Fut> {
        #[pin]
        iter: I,
        map_fn: F,
        #[pin]
        in_flight: Option<Fut>,
    }
}

impl<I, F, Fut> AsyncMap<I, F, Fut> {
    pub(super) fn new(iter: I, map_fn: F) -> Self {
        Self {
            iter,
            map_fn,
            in_flight: None,
        }
    }
}

impl<I, F, Fut> AsyncIterator for AsyncMap<I, F, Fut>
where
    I: AsyncIterator,
    F: FnMut(I::Item) -> Fut + Send,
    Fut: Future + Send,
    Fut::Output: Send,
{
    type Item = Fut::Output;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();
        if this.in_flight.is_none() {
            match ready!(this.iter.as_mut().poll_next(cx)) {
                Some(item) => this.in_flight.set(Some((this.map_fn)(item))),
                None => return Poll::Ready(None),
            }
        }
        let Some(fut) = this.in_flight.as_mut().as_pin_mut() else {
            return Poll::Ready(None);
        };
        let output = ready!(fut.poll(cx));
        this.in_flight.set(None);
        Poll::Ready(Some(output))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let pending = usize::from(self.in_flight.is_some());
        let (low, high) = self.iter.size_hint();
        (
            low.saturating_add(pending),
            high.and_then(|h| h.checked_add(pending)),
        )
    }
}

pin_project! {
    /// Async filter operation; see [`AsyncIterator::filter`].
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncFilter<I, F, Fut>
    where
        I: AsyncIterator,
    {
        #[pin]
        iter: I,
        filter_fn: F,
        #[pin]
        in_flight: Option<Fut>,
        candidate: Option<I::Item>,
    }
}

impl<I, F, Fut> AsyncFilter<I, F, Fut>
where
    I: AsyncIterator,
{
    pub(super) fn new(iter: I, filter_fn: F) -> Self {
        Self {
            iter,
            filter_fn,
            in_flight: None,
            candidate: None,
        }
    }
}

impl<I, F, Fut> AsyncIterator for AsyncFilter<I, F, Fut>
where
    I: AsyncIterator,
    F: FnMut(&I::Item) -> Fut + Send,
    Fut: Future<Output = bool> + Send,
{
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();
        // Resume a predicate that was pending on an earlier poll.
        if let Some(fut) = this.in_flight.as_mut().as_pin_mut() {
            let keep = ready!(fut.poll(cx));
            this.in_flight.set(None);
            let candidate = this.candidate.take();
            if keep && candidate.is_some() {
                return Poll::Ready(candidate);
            }
        }
        loop {
            let Some(item) = ready!(this.iter.as_mut().poll_next(cx)) else {
                return Poll::Ready(None);
            };
            this.in_flight.set(Some((this.filter_fn)(&item)));
            let Some(fut) = this.in_flight.as_mut().as_pin_mut() else {
                return Poll::Ready(None);
            };
            match fut.poll(cx) {
                // Ready predicates never park the item in `candidate`.
                Poll::Ready(keep) => {
                    this.in_flight.set(None);
                    if keep {
                        return Poll::Ready(Some(item));
                    }
                }
                Poll::Pending => {
                    *this.candidate = Some(item);
                    return Poll::Pending;
                }
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let pending = usize::from(self.candidate.is_some());
        let (_, high) = self.iter.size_hint();
        (0, high.and_then(|h| h.checked_add(pending)))
    }
}

pin_project! {
    /// Yields at most `count` items and then stops polling its upstream.
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncTake<I> {
        #[pin]
        iter: I,
        remaining: usize,
    }
}

impl<I> AsyncTake<I> {
    pub(super) fn new(iter: I, count: usize) -> Self {
        Self {
            iter,
            remaining: count,
        }
    }
}

impl<I> AsyncIterator for AsyncTake<I>
where
    I: AsyncIterator,
{
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();
        if *this.remaining == 0 {
            return Poll::Ready(None);
        }
        let next = ready!(this.iter.poll_next(cx));
        *this.remaining = if next.is_some() {
            *this.remaining - 1
        } else {
            0
        };
        Poll::Ready(next)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.remaining == 0 {
            return (0, Some(0));
        }
        let (low, high) = self.iter.size_hint();
        let high = high.map_or(self.remaining, |h| h.min(self.remaining));
        (low.min(self.remaining), Some(high))
    }
}

pin_project! {
    /// Discards the first `count` items as they are pulled.
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncSkip<I> {
        #[pin]
        iter: I,
        remaining: usize,
    }
}

impl<I> AsyncSkip<I> {
    pub(super) fn new(iter: I, count: usize) -> Self {
        Self {
            iter,
            remaining: count,
        }
    }
}

impl<I> AsyncIterator for AsyncSkip<I>
where
    I: AsyncIterator,
{
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let mut this = self.project();
        while *this.remaining > 0 {
            if ready!(this.iter.as_mut().poll_next(cx)).is_none() {
                *this.remaining = 0;
                return Poll::Ready(None);
            }
            *this.remaining -= 1;
        }
        this.iter.poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let (low, high) = self.iter.size_hint();
        (
            low.saturating_sub(self.remaining),
            high.map(|h| h.saturating_sub(self.remaining)),
        )
    }
}

pin_project! {
    /// Pairs each item with its zero-based logical position.
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncEnumerate<I> {
        #[pin]
        iter: I,
        position: usize,
    }
}

impl<I> AsyncEnumerate<I> {
    pub(super) fn new(iter: I) -> Self {
        Self { iter, position: 0 }
    }
}

impl<I> AsyncIterator for AsyncEnumerate<I>
where
    I: AsyncIterator,
{
    type Item = (usize, I::Item);

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();
        let next = ready!(this.iter.poll_next(cx)).map(|item| {
            let position = *this.position;
            *this.position += 1;
            (position, item)
        });
        Poll::Ready(next)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

pin_project! {
    /// Pairs items from two async iterators, stopping at the shorter input.
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncZip<I, J>
    where
        I: AsyncIterator,
    {
        #[pin]
        left: I,
        #[pin]
        right: J,
        left_item: Option<I::Item>,
    }
}

impl<I, J> AsyncZip<I, J>
where
    I: AsyncIterator,
{
    pub(super) fn new(left: I, right: J) -> Self {
        Self {
            left,
            right,
            left_item: None,
        }
    }
}

impl<I, J> AsyncIterator for AsyncZip<I, J>
where
    I: AsyncIterator,
    J: AsyncIterator,
{
    type Item = (I::Item, J::Item);

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.project();
        let left = match this.left_item.take() {
            Some(left) => left,
            None => match ready!(this.left.poll_next(cx)) {
                Some(left) => left,
                None => return Poll::Ready(None),
            },
        };
        match this.right.poll_next(cx) {
            Poll::Ready(Some(right)) => Poll::Ready(Some((left, right))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => {
                *this.left_item = Some(left);
                Poll::Pending
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let held = usize::from(self.left_item.is_some());
        let (left_low, left_high) = self.left.size_hint();
        let (right_low, right_high) = self.right.size_hint();
        let left_low = left_low.saturating_add(held);
        let left_high = left_high.and_then(|h| h.checked_add(held));
        let high = match (left_high, right_high) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        (left_low.min(right_low), high)
    }
}

pin_project! {
    /// Marks an async iterator for the [`AsyncParallelIterator`] combinators.
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncParallelAdapter<I> {
        #[pin]
        iter: I,
    }
}

impl<I> AsyncParallelAdapter<I> {
    pub(super) fn new(iter: I) -> Self {
        Self { iter }
    }
}

impl<I: AsyncIterator> AsyncIterator for AsyncParallelAdapter<I> {
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.project().iter.poll_next(cx)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<I: AsyncIterator> AsyncParallelIterator for AsyncParallelAdapter<I> {}
