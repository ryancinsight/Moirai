//! Consumer futures driving async iterators to completion.
//!
//! Each terminal pulls items through [`AsyncIterator::poll_next`] and polls the
//! in-flight user future in place. On `Pending` it returns `Pending`, so the
//! outer waker propagates and no terminal blocks the executor. Nothing runs
//! until the terminal is first polled, and a terminal dropped unpolled runs no
//! user code. The in-flight future is stored inline, so a terminal allocates
//! nothing per item. Like `futures-util`, a terminal keeps pulling while its
//! upstream stays ready; it has no cooperative budget of its own.

use std::future::Future;
use std::marker::PhantomData;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use pin_project_lite::pin_project;

use super::traits::AsyncIterator;

/// Future returned by [`AsyncIterator::next`].
#[must_use = "futures do nothing unless polled"]
pub struct AsyncNext<'a, I: ?Sized> {
    iter: &'a mut I,
}

impl<'a, I: ?Sized> AsyncNext<'a, I> {
    pub(super) fn new(iter: &'a mut I) -> Self {
        Self { iter }
    }
}

impl<I> Future for AsyncNext<'_, I>
where
    I: AsyncIterator + Unpin + ?Sized,
{
    type Output = Option<I::Item>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut *self.get_mut().iter).poll_next(cx)
    }
}

pin_project! {
    /// Future returned by [`AsyncIterator::for_each`].
    #[must_use = "futures do nothing unless polled"]
    pub struct AsyncForEach<I, F, Fut> {
        #[pin]
        iter: I,
        func: F,
        #[pin]
        in_flight: Option<Fut>,
    }
}

impl<I, F, Fut> AsyncForEach<I, F, Fut> {
    pub(super) fn new(iter: I, func: F) -> Self {
        Self {
            iter,
            func,
            in_flight: None,
        }
    }
}

impl<I, F, Fut> Future for AsyncForEach<I, F, Fut>
where
    I: AsyncIterator,
    F: FnMut(I::Item) -> Fut,
    Fut: Future<Output = ()>,
{
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();
        loop {
            if let Some(fut) = this.in_flight.as_mut().as_pin_mut() {
                ready!(fut.poll(cx));
                this.in_flight.set(None);
            }
            match ready!(this.iter.as_mut().poll_next(cx)) {
                Some(item) => this.in_flight.set(Some((this.func)(item))),
                None => return Poll::Ready(()),
            }
        }
    }
}

pin_project! {
    /// Future returned by [`AsyncIterator::collect`].
    ///
    /// Items are buffered in a `Vec` sized from the upstream size hint (the
    /// lower bound, as `Vec::from_iter` uses, or a known upper bound of at most
    /// 16 MiB) and turned into the target with `FromIterator` at the end, so a
    /// `Vec` target takes the buffer without a copy. Other targets see every
    /// item only once the upstream ends: a `HashSet` or `String` briefly holds
    /// both, and a `Result<Vec<_>, E>` target does not stop the upstream at
    /// the first `Err`. Use `fold` or `for_each` to stop early.
    #[must_use = "futures do nothing unless polled"]
    pub struct AsyncCollect<I, C>
    where
        I: AsyncIterator,
    {
        #[pin]
        iter: I,
        buffer: Option<Vec<I::Item>>,
        _target: PhantomData<fn() -> C>,
    }
}

impl<I, C> AsyncCollect<I, C>
where
    I: AsyncIterator,
{
    pub(super) fn new(iter: I) -> Self {
        Self {
            iter,
            buffer: None,
            _target: PhantomData,
        }
    }
}

impl<I, C> Future for AsyncCollect<I, C>
where
    I: AsyncIterator,
    C: FromIterator<I::Item>,
{
    type Output = C;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();
        let mut buffer = match this.buffer.take() {
            Some(buffer) => buffer,
            None => Vec::with_capacity(presize::<I::Item>(this.iter.size_hint())),
        };
        loop {
            match fill_spare(&mut buffer, this.iter.as_mut(), cx) {
                Fill::Full => {}
                Fill::Done => {
                    // An upper-bound presize can leave much of the buffer
                    // unused after a filter; give that memory back in place.
                    if buffer.capacity() / 2 > buffer.len() {
                        buffer.shrink_to_fit();
                    }
                    return Poll::Ready(buffer.into_iter().collect());
                }
                Fill::Pending => {
                    *this.buffer = Some(buffer);
                    return Poll::Pending;
                }
            }
        }
    }
}

/// Items pulled per batch when the size hint gives no spare capacity.
const COLLECT_BATCH: usize = 64;

/// Largest buffer `collect` reserves up front from an upper size bound.
const PRESIZE_MAX_BYTES: usize = 16 << 20;

/// Initial buffer length for a collect with this size hint.
///
/// A known upper bound up to [`PRESIZE_MAX_BYTES`] is reserved at once, so a
/// filtered pipeline fills one allocation instead of growing through a chain
/// of reallocations. Pages of the reservation that are never written are not
/// touched, and excess capacity is returned when the collect finishes.
fn presize<T>(hint: (usize, Option<usize>)) -> usize {
    match hint {
        (low, Some(high)) if high.saturating_mul(size_of::<T>().max(1)) <= PRESIZE_MAX_BYTES => {
            high.max(low)
        }
        (low, _) => low,
    }
}

enum Fill {
    Full,
    Done,
    Pending,
}

/// Pull ready items straight into `buffer`'s spare capacity.
///
/// The loop makes no call that could reallocate, so the upstream cursor and
/// the fill count stay in registers; growth happens once per batch.
#[inline]
fn fill_spare<I: AsyncIterator>(
    buffer: &mut Vec<I::Item>,
    mut iter: Pin<&mut I>,
    cx: &mut Context<'_>,
) -> Fill {
    if buffer.len() == buffer.capacity() {
        buffer.reserve(COLLECT_BATCH);
    }
    let len = buffer.len();
    let mut filled = 0;
    let mut outcome = Fill::Full;
    for slot in buffer.spare_capacity_mut() {
        match iter.as_mut().poll_next(cx) {
            Poll::Ready(Some(item)) => {
                slot.write(item);
                filled += 1;
            }
            Poll::Ready(None) => {
                outcome = Fill::Done;
                break;
            }
            Poll::Pending => {
                outcome = Fill::Pending;
                break;
            }
        }
    }
    // SAFETY: the loop wrote the first `filled` spare slots, in order, and
    // `len + filled <= capacity` because `filled` counts slots of the spare
    // capacity slice. If `poll_next` panics, `set_len` is never reached and
    // the written items leak instead of being dropped twice.
    unsafe { buffer.set_len(len + filled) };
    outcome
}

pin_project! {
    /// Future returned by [`AsyncIterator::fold`].
    #[must_use = "futures do nothing unless polled"]
    pub struct AsyncFold<I, T, F, Fut> {
        #[pin]
        iter: I,
        accumulator: Option<T>,
        fold_fn: F,
        #[pin]
        in_flight: Option<Fut>,
    }
}

impl<I, T, F, Fut> AsyncFold<I, T, F, Fut> {
    pub(super) fn new(iter: I, init: T, fold_fn: F) -> Self {
        Self {
            iter,
            accumulator: Some(init),
            fold_fn,
            in_flight: None,
        }
    }
}

impl<I, T, F, Fut> Future for AsyncFold<I, T, F, Fut>
where
    I: AsyncIterator,
    F: FnMut(T, I::Item) -> Fut,
    Fut: Future<Output = T>,
{
    type Output = T;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();
        loop {
            if let Some(fut) = this.in_flight.as_mut().as_pin_mut() {
                let accumulator = ready!(fut.poll(cx));
                this.in_flight.set(None);
                *this.accumulator = Some(accumulator);
            }
            assert!(
                this.accumulator.is_some(),
                "async fold polled after completion"
            );
            let next = ready!(this.iter.as_mut().poll_next(cx));
            let accumulator = this
                .accumulator
                .take()
                .expect("async fold accumulator checked above");
            match next {
                Some(item) => this.in_flight.set(Some((this.fold_fn)(accumulator, item))),
                None => return Poll::Ready(accumulator),
            }
        }
    }
}

pin_project! {
    /// Future returned by [`AsyncIterator::reduce`].
    #[must_use = "futures do nothing unless polled"]
    pub struct AsyncReduce<I, F, Fut>
    where
        I: AsyncIterator,
    {
        #[pin]
        iter: I,
        accumulator: Option<I::Item>,
        reduce_fn: F,
        #[pin]
        in_flight: Option<Fut>,
    }
}

impl<I, F, Fut> AsyncReduce<I, F, Fut>
where
    I: AsyncIterator,
{
    pub(super) fn new(iter: I, reduce_fn: F) -> Self {
        Self {
            iter,
            accumulator: None,
            reduce_fn,
            in_flight: None,
        }
    }
}

impl<I, F, Fut> Future for AsyncReduce<I, F, Fut>
where
    I: AsyncIterator,
    F: FnMut(I::Item, I::Item) -> Fut,
    Fut: Future<Output = I::Item>,
{
    type Output = Option<I::Item>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();
        loop {
            if let Some(fut) = this.in_flight.as_mut().as_pin_mut() {
                let accumulator = ready!(fut.poll(cx));
                this.in_flight.set(None);
                *this.accumulator = Some(accumulator);
            }
            match ready!(this.iter.as_mut().poll_next(cx)) {
                // The first item seeds the accumulator without a reduce step.
                Some(item) => match this.accumulator.take() {
                    Some(accumulator) => {
                        this.in_flight
                            .set(Some((this.reduce_fn)(accumulator, item)));
                    }
                    None => *this.accumulator = Some(item),
                },
                // Empty input yields `None`; otherwise the folded accumulator.
                None => return Poll::Ready(this.accumulator.take()),
            }
        }
    }
}
