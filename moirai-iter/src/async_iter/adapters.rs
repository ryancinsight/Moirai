//! Lazy adapters transforming async iterators.
//!
//! Each adapter pulls from its upstream only when polled and polls any user
//! future it created in place, so it never blocks the polling thread.

use std::future::Future;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use pin_project_lite::pin_project;

use super::drain::{Count, DrainSink, Drained};
use super::in_place::{self, InPlaceBuffer, InPlaceOp, InPlaceProof};
use super::slot::{FutSlot, Vacant};
use super::traits::{AsyncIterator, AsyncParallelIterator};

pin_project! {
    /// Async map operation; see [`AsyncIterator::map`].
    #[must_use = "async iterators do nothing unless polled"]
    pub struct AsyncMap<I, F, Fut> {
        #[pin]
        iter: I,
        map_fn: F,
        #[pin]
        in_flight: FutSlot<Fut>,
    }
}

impl<I, F, Fut> AsyncMap<I, F, Fut> {
    pub(super) fn new(iter: I, map_fn: F) -> Self {
        Self {
            iter,
            map_fn,
            in_flight: FutSlot::new(),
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
        let this = self.project();
        if this.in_flight.is_live() {
            return this.in_flight.poll_live(cx).map(Some);
        }
        match ready!(this.iter.poll_next(cx)) {
            // A future ready on its first poll is never marked in flight.
            Some(item) => this.in_flight.start((this.map_fn)(item), cx).map(Some),
            None => Poll::Ready(None),
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let pending = usize::from(self.in_flight.is_live());
        let (low, high) = self.iter.size_hint();
        (
            low.saturating_add(pending),
            high.and_then(|h| h.checked_add(pending)),
        )
    }

    #[inline]
    fn poll_drain<S: DrainSink<Self::Item>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let mut this = self.project();
        if this.in_flight.is_live() {
            let output = ready!(this.in_flight.as_mut().poll_live(cx));
            if sink.push(output, cx).is_break() {
                return Poll::Ready(Drained::Stopped);
            }
        }
        let mut stage = MapStage {
            slot: this
                .in_flight
                .vacant()
                .expect("invariant: the resumed future was cleared"),
            map_fn: this.map_fn,
            sink,
        };
        let drained = ready!(this.iter.poll_drain(cx, &mut stage));
        if stage.slot.is_pending() {
            Poll::Pending
        } else {
            Poll::Ready(drained)
        }
    }

    fn in_place_source(
        self: Pin<&mut Self>,
        op: InPlaceOp,
    ) -> Option<(InPlaceProof<Self>, InPlaceBuffer)> {
        // At most one output per upstream item, in order.
        in_place::forward(self.project().iter, op)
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
        in_flight: FutSlot<Fut>,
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
            in_flight: FutSlot::new(),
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
        if this.in_flight.is_live() {
            let keep = ready!(this.in_flight.as_mut().poll_live(cx));
            let candidate = this.candidate.take();
            if keep && candidate.is_some() {
                return Poll::Ready(candidate);
            }
        }
        loop {
            let Some(item) = ready!(this.iter.as_mut().poll_next(cx)) else {
                return Poll::Ready(None);
            };
            match this.in_flight.as_mut().start((this.filter_fn)(&item), cx) {
                // Ready predicates never park the item in `candidate`.
                Poll::Ready(true) => return Poll::Ready(Some(item)),
                Poll::Ready(false) => {}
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

    #[inline]
    fn poll_drain<S: DrainSink<Self::Item>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let mut this = self.project();
        if this.in_flight.is_live() {
            let keep = ready!(this.in_flight.as_mut().poll_live(cx));
            if let (true, Some(item)) = (keep, this.candidate.take())
                && sink.push(item, cx).is_break()
            {
                return Poll::Ready(Drained::Stopped);
            }
        }
        let mut stage = FilterStage {
            slot: this
                .in_flight
                .vacant()
                .expect("invariant: the resumed future was cleared"),
            filter_fn: this.filter_fn,
            candidate: this.candidate,
            sink,
        };
        let drained = ready!(this.iter.poll_drain(cx, &mut stage));
        if stage.slot.is_pending() {
            Poll::Pending
        } else {
            Poll::Ready(drained)
        }
    }

    fn in_place_source(
        self: Pin<&mut Self>,
        op: InPlaceOp,
    ) -> Option<(InPlaceProof<Self>, InPlaceBuffer)> {
        // At most one output per upstream item, in order.
        in_place::forward(self.project().iter, op)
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

    #[inline]
    fn poll_drain<S: DrainSink<Self::Item>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let this = self.project();
        if *this.remaining == 0 {
            return Poll::Ready(Drained::Exhausted);
        }
        let mut stage = TakeStage {
            remaining: Count::new(this.remaining),
            sink,
        };
        let drained = ready!(this.iter.poll_drain(cx, &mut stage));
        // The stage stops the upstream once the last wanted item is pushed.
        if drained == Drained::Exhausted || stage.remaining.value == 0 {
            stage.remaining.value = 0;
            return Poll::Ready(Drained::Exhausted);
        }
        Poll::Ready(drained)
    }

    fn in_place_source(
        self: Pin<&mut Self>,
        op: InPlaceOp,
    ) -> Option<(InPlaceProof<Self>, InPlaceBuffer)> {
        // At most one output per upstream item, in order.
        in_place::forward(self.project().iter, op)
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

    #[inline]
    fn poll_drain<S: DrainSink<Self::Item>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let mut this = self.project();
        if *this.remaining > 0 {
            let mut stage = SkipStage {
                remaining: Count::new(this.remaining),
            };
            if ready!(this.iter.as_mut().poll_drain(cx, &mut stage)) == Drained::Exhausted {
                stage.remaining.value = 0;
                return Poll::Ready(Drained::Exhausted);
            }
        }
        this.iter.poll_drain(cx, sink)
    }

    fn in_place_source(
        self: Pin<&mut Self>,
        op: InPlaceOp,
    ) -> Option<(InPlaceProof<Self>, InPlaceBuffer)> {
        // At most one output per upstream item, in order.
        in_place::forward(self.project().iter, op)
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

    #[inline]
    fn poll_drain<S: DrainSink<Self::Item>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let this = self.project();
        let mut stage = EnumerateStage {
            position: Count::new(this.position),
            sink,
        };
        this.iter.poll_drain(cx, &mut stage)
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

    #[inline]
    fn poll_drain<S: DrainSink<Self::Item>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let mut this = self.project();
        if let Some(left) = this.left_item.take() {
            match this.right.as_mut().poll_next(cx) {
                Poll::Ready(Some(right)) => {
                    if sink.push((left, right), cx).is_break() {
                        return Poll::Ready(Drained::Stopped);
                    }
                }
                Poll::Ready(None) => return Poll::Ready(Drained::Exhausted),
                Poll::Pending => {
                    *this.left_item = Some(left);
                    return Poll::Pending;
                }
            }
        }
        let mut stage = ZipStage {
            right: this.right,
            left_item: this.left_item,
            sink,
            right_poll: Poll::Ready(Some(())),
        };
        let drained = ready!(this.left.poll_drain(cx, &mut stage));
        match stage.right_poll {
            Poll::Ready(Some(())) => Poll::Ready(drained),
            Poll::Ready(None) => Poll::Ready(Drained::Exhausted),
            Poll::Pending => Poll::Pending,
        }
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

    #[inline]
    fn poll_drain<S: DrainSink<Self::Item>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        self.project().iter.poll_drain(cx, sink)
    }

    fn in_place_source(
        self: Pin<&mut Self>,
        op: InPlaceOp,
    ) -> Option<(InPlaceProof<Self>, InPlaceBuffer)> {
        // At most one output per upstream item, in order.
        in_place::forward(self.project().iter, op)
    }
}

impl<I: AsyncIterator> AsyncParallelIterator for AsyncParallelAdapter<I> {}

/// [`AsyncMap`]'s drain stage: starts each item's future where it is stored.
struct MapStage<'a, Fut, F, S> {
    slot: Vacant<'a, Fut>,
    map_fn: &'a mut F,
    sink: &'a mut S,
}

impl<T, Fut, F, S> DrainSink<T> for MapStage<'_, Fut, F, S>
where
    Fut: Future,
    F: FnMut(T) -> Fut,
    S: DrainSink<Fut::Output>,
{
    #[inline]
    fn push(&mut self, item: T, cx: &mut Context<'_>) -> ControlFlow<()> {
        match self.slot.start((self.map_fn)(item), cx) {
            Poll::Ready(output) => self.sink.push(output, cx),
            Poll::Pending => ControlFlow::Break(()),
        }
    }
}

/// [`AsyncFilter`]'s drain stage: parks the item only if its predicate pends.
struct FilterStage<'a, T, Fut, F, S> {
    slot: Vacant<'a, Fut>,
    filter_fn: &'a mut F,
    candidate: &'a mut Option<T>,
    sink: &'a mut S,
}

impl<T, Fut, F, S> DrainSink<T> for FilterStage<'_, T, Fut, F, S>
where
    Fut: Future<Output = bool>,
    F: FnMut(&T) -> Fut,
    S: DrainSink<T>,
{
    #[inline]
    fn push(&mut self, item: T, cx: &mut Context<'_>) -> ControlFlow<()> {
        match self.slot.start((self.filter_fn)(&item), cx) {
            Poll::Ready(true) => self.sink.push(item, cx),
            Poll::Ready(false) => ControlFlow::Continue(()),
            Poll::Pending => {
                *self.candidate = Some(item);
                ControlFlow::Break(())
            }
        }
    }
}

/// [`AsyncTake`]'s drain stage: stops the upstream after the last item.
struct TakeStage<'a, S> {
    remaining: Count<'a>,
    sink: &'a mut S,
}

impl<T, S: DrainSink<T>> DrainSink<T> for TakeStage<'_, S> {
    #[inline]
    fn push(&mut self, item: T, cx: &mut Context<'_>) -> ControlFlow<()> {
        self.remaining.value -= 1;
        let flow = self.sink.push(item, cx);
        if self.remaining.value == 0 {
            ControlFlow::Break(())
        } else {
            flow
        }
    }
}

/// [`AsyncSkip`]'s drain stage: drops items until the count is reached.
struct SkipStage<'a> {
    remaining: Count<'a>,
}

impl<T> DrainSink<T> for SkipStage<'_> {
    #[inline]
    fn push(&mut self, item: T, _cx: &mut Context<'_>) -> ControlFlow<()> {
        drop(item);
        self.remaining.value -= 1;
        if self.remaining.value == 0 {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

/// [`AsyncEnumerate`]'s drain stage.
struct EnumerateStage<'a, S> {
    position: Count<'a>,
    sink: &'a mut S,
}

impl<T, S: DrainSink<(usize, T)>> DrainSink<T> for EnumerateStage<'_, S> {
    #[inline]
    fn push(&mut self, item: T, cx: &mut Context<'_>) -> ControlFlow<()> {
        let position = self.position.value;
        self.position.value += 1;
        self.sink.push((position, item), cx)
    }
}

/// [`AsyncZip`]'s drain stage: pairs each drained left item with the next
/// right item, holding the left one if the right side is pending.
struct ZipStage<'a, J, L, S> {
    right: Pin<&'a mut J>,
    left_item: &'a mut Option<L>,
    sink: &'a mut S,
    /// `Ready(Some(()))` while both sides yield; otherwise why it stopped.
    right_poll: Poll<Option<()>>,
}

impl<L, J, S> DrainSink<L> for ZipStage<'_, J, L, S>
where
    J: AsyncIterator,
    S: DrainSink<(L, J::Item)>,
{
    #[inline]
    fn push(&mut self, left: L, cx: &mut Context<'_>) -> ControlFlow<()> {
        match self.right.as_mut().poll_next(cx) {
            Poll::Ready(Some(right)) => self.sink.push((left, right), cx),
            Poll::Ready(None) => {
                self.right_poll = Poll::Ready(None);
                ControlFlow::Break(())
            }
            Poll::Pending => {
                *self.left_item = Some(left);
                self.right_poll = Poll::Pending;
                ControlFlow::Break(())
            }
        }
    }
}
