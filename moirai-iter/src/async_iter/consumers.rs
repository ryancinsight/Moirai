//! Consumer futures driving async iterators to completion.
//!
//! Each terminal pulls items through [`AsyncIterator::poll_next`] and polls the
//! in-flight user future in place. On `Pending` it returns `Pending`, so the
//! outer waker propagates and no terminal blocks the executor. Nothing runs
//! until the terminal is first polled, and a terminal dropped unpolled runs no
//! user code. The in-flight future is stored inline, so a terminal allocates
//! nothing per item.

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
    #[must_use = "futures do nothing unless polled"]
    pub struct AsyncCollect<I, C> {
        #[pin]
        iter: I,
        collection: Option<C>,
        _target: PhantomData<fn() -> C>,
    }
}

impl<I, C> AsyncCollect<I, C> {
    pub(super) fn new(iter: I) -> Self {
        Self {
            iter,
            collection: None,
            _target: PhantomData,
        }
    }
}

impl<I, C> Future for AsyncCollect<I, C>
where
    I: AsyncIterator,
    C: Default + Extend<I::Item>,
{
    type Output = C;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut this = self.project();
        let collection = this.collection.get_or_insert_with(C::default);
        loop {
            match ready!(this.iter.as_mut().poll_next(cx)) {
                Some(item) => collection.extend(Some(item)),
                None => return Poll::Ready(core::mem::take(collection)),
            }
        }
    }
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
            let next = ready!(this.iter.as_mut().poll_next(cx));
            let accumulator = this
                .accumulator
                .take()
                .expect("async fold polled after completion");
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
