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
use std::mem;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::task::{Context, Poll, ready};

use pin_project_lite::pin_project;

use super::drain::{DrainSink, Drained};
use super::in_place::InPlaceOut;
use super::slot::{FutSlot, Vacant};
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
        in_flight: FutSlot<Fut>,
    }
}

impl<I, F, Fut> AsyncForEach<I, F, Fut> {
    pub(super) fn new(iter: I, func: F) -> Self {
        Self {
            iter,
            func,
            in_flight: FutSlot::new(),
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
        if this.in_flight.is_live() {
            ready!(this.in_flight.as_mut().poll_live(cx));
        }
        let mut sink = ForEachSink {
            slot: this
                .in_flight
                .vacant()
                .expect("invariant: the resumed future was cleared"),
            func: this.func,
        };
        loop {
            match ready!(this.iter.as_mut().poll_drain(cx, &mut sink)) {
                Drained::Exhausted => return Poll::Ready(()),
                // The sink stops only when an item's future is pending.
                Drained::Stopped if sink.slot.is_pending() => return Poll::Pending,
                Drained::Stopped => {}
            }
        }
    }
}

/// [`AsyncForEach`]'s drain sink: runs each item's future where it is stored.
struct ForEachSink<'a, Fut, F> {
    slot: Vacant<'a, Fut>,
    func: &'a mut F,
}

impl<T, Fut, F> DrainSink<T> for ForEachSink<'_, Fut, F>
where
    Fut: Future<Output = ()>,
    F: FnMut(T) -> Fut,
{
    #[inline]
    fn push(&mut self, item: T, cx: &mut Context<'_>) -> ControlFlow<()> {
        if self.slot.start((self.func)(item), cx).is_ready() {
            ControlFlow::Continue(())
        } else {
            ControlFlow::Break(())
        }
    }
}

pin_project! {
    /// Future returned by [`AsyncIterator::collect`].
    ///
    /// Items are buffered in a `Vec` and turned into the target with
    /// `FromIterator` at the end, so a `Vec` target takes the buffer without a
    /// copy. When the upstream is a vector source behind this crate's `map`,
    /// `filter`, `take` and `skip` adapters and the output has the source
    /// item's layout, each output is written over a source slot already read,
    /// so the source allocation becomes the buffer, as with `std`'s in-place
    /// `collect`. Unlike `std`, the result is shrunk when over half of the
    /// source capacity is unused, so a short `take` window or a selective
    /// `filter` does not hold the whole source allocation.
    /// Otherwise the buffer is sized from the upstream size hint (the lower
    /// bound, as `Vec::from_iter` uses, or a known upper bound of at most
    /// 16 MiB). Other targets see every item only once the upstream ends: a
    /// `HashSet` or `String` briefly holds both, and a `Result<Vec<_>, E>`
    /// target does not stop the upstream at the first `Err`. Use `fold` or
    /// `for_each` to stop early.
    #[must_use = "futures do nothing unless polled"]
    pub struct AsyncCollect<I, C>
    where
        I: AsyncIterator,
    {
        // Declared before `iter`: in-place outputs live in the source's
        // allocation, so they are dropped before the source frees it.
        buffer: Buffer<I::Item>,
        #[pin]
        iter: I,
        _target: PhantomData<fn() -> C>,
    }
}

/// Where a collect keeps the items it has pulled so far.
enum Buffer<T> {
    Unstarted,
    Owned(Vec<T>),
    InPlace(InPlaceOut<T>),
}

impl<I, C> AsyncCollect<I, C>
where
    I: AsyncIterator,
{
    pub(super) fn new(iter: I) -> Self {
        Self {
            buffer: Buffer::Unstarted,
            iter,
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
        let started = match mem::replace(this.buffer, Buffer::Unstarted) {
            Buffer::Unstarted => match InPlaceOut::start(this.iter.as_mut()) {
                Some(out) => Buffer::InPlace(out),
                None => Buffer::Owned(Vec::with_capacity(presize::<I::Item>(
                    this.iter.size_hint(),
                ))),
            },
            started => started,
        };
        let buffer = match started {
            // As with `std`'s in-place `collect`, the result keeps the source
            // allocation; the caller already owned it, so nothing is shrunk.
            Buffer::InPlace(mut out) => match out.fill(this.iter.as_mut(), cx) {
                Poll::Ready(()) => out.finish(this.iter.as_mut()),
                Poll::Pending => {
                    *this.buffer = Buffer::InPlace(out);
                    return Poll::Pending;
                }
            },
            Buffer::Owned(mut buffer) => loop {
                match fill_spare(&mut buffer, this.iter.as_mut(), cx) {
                    Fill::Full => {}
                    Fill::Done => {
                        // An upper-bound presize can leave much of the buffer
                        // unused after a filter; give that memory back in place.
                        if buffer.capacity() / 2 > buffer.len() {
                            buffer.shrink_to_fit();
                        }
                        break buffer;
                    }
                    Fill::Pending => {
                        *this.buffer = Buffer::Owned(buffer);
                        return Poll::Pending;
                    }
                }
            },
            Buffer::Unstarted => unreachable!("collect buffer was just started"),
        };
        Poll::Ready(buffer.into_iter().collect())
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

/// Drain ready items straight into `buffer`'s spare capacity.
///
/// The sink makes no call that could reallocate, so the upstream cursor and
/// the fill count stay in registers; growth happens once per batch.
#[inline]
fn fill_spare<I: AsyncIterator>(
    buffer: &mut Vec<I::Item>,
    iter: Pin<&mut I>,
    cx: &mut Context<'_>,
) -> Fill {
    if buffer.len() == buffer.capacity() {
        buffer.reserve(COLLECT_BATCH);
    }
    let mut sink = SpareSink {
        base: buffer.as_mut_ptr(),
        room: buffer.capacity(),
        len: buffer.len(),
        buffer,
    };
    match iter.poll_drain(cx, &mut sink) {
        Poll::Ready(Drained::Exhausted) => Fill::Done,
        Poll::Ready(Drained::Stopped) => Fill::Full,
        Poll::Pending => Fill::Pending,
    }
}

/// Writes drained items into a vector's spare capacity.
///
/// The length is set when the sink drops, also by unwinding, so every item
/// written is kept and none is dropped twice.
struct SpareSink<'a, T> {
    base: *mut T,
    buffer: &'a mut Vec<T>,
    len: usize,
    room: usize,
}

impl<T> DrainSink<T> for SpareSink<'_, T> {
    #[inline]
    fn push(&mut self, item: T, _cx: &mut Context<'_>) -> ControlFlow<()> {
        assert!(self.len < self.room, "invariant: drain stops when full");
        // SAFETY: `len < room == capacity`, so the slot lies in the spare
        // capacity, past every initialized item.
        unsafe { self.base.add(self.len).write(item) };
        self.len += 1;
        if self.len == self.room {
            ControlFlow::Break(())
        } else {
            ControlFlow::Continue(())
        }
    }
}

impl<T> Drop for SpareSink<'_, T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the sink initialized every slot below `len`, and
        // `len <= capacity`.
        unsafe { self.buffer.set_len(self.len) };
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
        in_flight: FutSlot<Fut>,
    }
}

impl<I, T, F, Fut> AsyncFold<I, T, F, Fut> {
    pub(super) fn new(iter: I, init: T, fold_fn: F) -> Self {
        Self {
            iter,
            accumulator: Some(init),
            fold_fn,
            in_flight: FutSlot::new(),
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
        if this.in_flight.is_live() {
            let accumulator = ready!(this.in_flight.as_mut().poll_live(cx));
            *this.accumulator = Some(accumulator);
        }
        assert!(
            this.accumulator.is_some(),
            "async fold polled after completion"
        );
        let mut sink = FoldSink {
            slot: this
                .in_flight
                .vacant()
                .expect("invariant: the resumed future was cleared"),
            fold_fn: this.fold_fn,
            accumulator: this.accumulator,
        };
        loop {
            match ready!(this.iter.as_mut().poll_drain(cx, &mut sink)) {
                Drained::Exhausted => {
                    return Poll::Ready(
                        sink.accumulator
                            .take()
                            .expect("async fold accumulator checked above"),
                    );
                }
                // The sink stops only when a fold step is pending.
                Drained::Stopped if sink.slot.is_pending() => return Poll::Pending,
                Drained::Stopped => {}
            }
        }
    }
}

/// [`AsyncFold`]'s drain sink: threads the accumulator through ready steps.
struct FoldSink<'a, T, Fut, F> {
    slot: Vacant<'a, Fut>,
    fold_fn: &'a mut F,
    accumulator: &'a mut Option<T>,
}

impl<T, Item, Fut, F> DrainSink<Item> for FoldSink<'_, T, Fut, F>
where
    Fut: Future<Output = T>,
    F: FnMut(T, Item) -> Fut,
{
    #[inline]
    fn push(&mut self, item: Item, cx: &mut Context<'_>) -> ControlFlow<()> {
        let accumulator = self
            .accumulator
            .take()
            .expect("async fold accumulator checked above");
        match self.slot.start((self.fold_fn)(accumulator, item), cx) {
            Poll::Ready(accumulator) => {
                *self.accumulator = Some(accumulator);
                ControlFlow::Continue(())
            }
            Poll::Pending => ControlFlow::Break(()),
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
        in_flight: FutSlot<Fut>,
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
            in_flight: FutSlot::new(),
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
        if this.in_flight.is_live() {
            let accumulator = ready!(this.in_flight.as_mut().poll_live(cx));
            *this.accumulator = Some(accumulator);
        }
        loop {
            match ready!(this.iter.as_mut().poll_next(cx)) {
                // The first item seeds the accumulator without a reduce step.
                Some(item) => {
                    let accumulator = match this.accumulator.take() {
                        Some(accumulator) => {
                            let step = (this.reduce_fn)(accumulator, item);
                            ready!(this.in_flight.as_mut().start(step, cx))
                        }
                        None => item,
                    };
                    *this.accumulator = Some(accumulator);
                }
                // Empty input yields `None`; otherwise the folded accumulator.
                None => return Poll::Ready(this.accumulator.take()),
            }
        }
    }
}
