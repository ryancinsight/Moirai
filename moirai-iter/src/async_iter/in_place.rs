//! In-place collection into the source vector's allocation.
//!
//! `vec.into_async_iter().map(..).filter(..).collect::<Vec<_>>()` writes each
//! output over a source slot that was already read, as `std`'s in-place
//! `collect` does, so the pipeline allocates no second buffer. The chain
//! qualifies only when every stage is a crate adapter that yields at most one
//! item per upstream item, in order: then the `k`-th output is written only
//! after at least `k + 1` source items were moved out, and never over an
//! unread one. That property is what makes the writes sound, so it is not
//! left to trust: [`AsyncIterator::in_place_source`] returns an
//! [`InPlaceProof`] for the implementing type itself, and only this crate can
//! construct one. A foreign adapter cannot forward its inner chain's proof as
//! its own, so it never takes part.

use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::task::{Context, Poll};

use super::drain::{Count, DrainSink, Drained};
use super::traits::AsyncIterator;

/// Proof that `S` is a crate-owned chain ending at a vector source.
///
/// It has no public constructor, so a type outside this crate cannot claim
/// one for itself.
pub struct InPlaceProof<S>(PhantomData<*mut S>);

impl<S> InPlaceProof<S> {
    pub(super) fn new() -> Self {
        Self(PhantomData)
    }
}

/// What [`AsyncIterator::in_place_source`] does to the source.
#[derive(Clone, Copy)]
pub enum InPlaceOp {
    /// Describe the source buffer without changing it.
    Peek,
    /// Drop the unread items and hand the allocation to the caller.
    Release,
}

/// The source vector's allocation, as seen by an in-place collect.
pub struct InPlaceBuffer {
    pub(super) ptr: NonNull<u8>,
    pub(super) cap: usize,
    pub(super) size: usize,
    pub(super) align: usize,
    /// Items already moved out of the buffer.
    pub(super) read: usize,
}

/// Outputs written over the consumed prefix of the source buffer.
///
/// Dropping it drops the written outputs; the allocation stays with the
/// source until [`finish`](Self::finish) releases it.
pub(super) struct InPlaceOut<T> {
    buf: NonNull<T>,
    len: usize,
    cap: usize,
}

// SAFETY: the outputs are owned `T` values, as in a `Vec<T>`.
unsafe impl<T: Send> Send for InPlaceOut<T> {}
// SAFETY: `&InPlaceOut` exposes no output, so sharing it shares no `T`.
unsafe impl<T: Sync> Sync for InPlaceOut<T> {}

impl<T> InPlaceOut<T> {
    /// Adopt `iter`'s source buffer if the chain proves it can write there.
    pub(super) fn start<I>(iter: Pin<&mut I>) -> Option<Self>
    where
        I: AsyncIterator<Item = T>,
    {
        if size_of::<T>() == 0 {
            return None;
        }
        let (_proof, buffer) = iter.in_place_source(InPlaceOp::Peek)?;
        (buffer.size == size_of::<T>() && buffer.align == align_of::<T>() && buffer.cap != 0).then(
            || Self {
                buf: buffer.ptr.cast(),
                len: 0,
                cap: buffer.cap,
            },
        )
    }

    /// Drain ready items into the consumed prefix of the source buffer.
    #[inline]
    pub(super) fn fill<I>(&mut self, mut iter: Pin<&mut I>, cx: &mut Context<'_>) -> Poll<()>
    where
        I: AsyncIterator<Item = T>,
    {
        let mut sink = InPlaceSink {
            base: self.buf.as_ptr(),
            // Written back even if the upstream unwinds, so every output
            // written so far is dropped exactly once.
            len: Count::new(&mut self.len),
            cap: self.cap,
        };
        let drained = loop {
            // The sink never breaks, so `Stopped` does not occur; draining
            // again would be correct if it did.
            match iter.as_mut().poll_drain(cx, &mut sink) {
                Poll::Ready(Drained::Stopped) => {}
                Poll::Ready(Drained::Exhausted) => break Poll::Ready(()),
                Poll::Pending => break Poll::Pending,
            }
        };
        drop(sink);
        debug_assert!(
            iter.in_place_source(InPlaceOp::Peek)
                .is_some_and(|(_, source)| self.len <= source.read),
            "an in-place output may only overwrite a consumed source item"
        );
        drained
    }

    /// Take the allocation from the exhausted source as a `Vec` of outputs.
    pub(super) fn finish<I>(self, iter: Pin<&mut I>) -> Vec<T>
    where
        I: AsyncIterator<Item = T>,
    {
        let (_proof, buffer) = iter
            .in_place_source(InPlaceOp::Release)
            .expect("invariant: an in-place source releases its buffer");
        debug_assert_eq!(buffer.ptr, self.buf.cast::<u8>());
        let this = ManuallyDrop::new(self);
        // SAFETY: the source released this allocation, which it got from a
        // `Vec` whose element layout equals `T`'s (checked in `start`) with
        // capacity `cap`; the first `len` slots hold initialized outputs.
        let mut out = unsafe { Vec::from_raw_parts(this.buf.as_ptr(), this.len, this.cap) };
        // A short result (`take`, `filter`) must not pin the whole source
        // allocation; shrink as the copying `collect` did when over half of
        // the capacity is unused.
        if out.capacity() / 2 > out.len() {
            out.shrink_to_fit();
        }
        out
    }
}

impl<T> Drop for InPlaceOut<T> {
    fn drop(&mut self) {
        let written = ptr::slice_from_raw_parts_mut(self.buf.as_ptr(), self.len);
        self.len = 0;
        // SAFETY: the first `len` slots hold outputs this value owns. The
        // source still owns the allocation and frees it after this drop.
        unsafe { ptr::drop_in_place(written) };
    }
}

/// Writes drained outputs over consumed source slots.
struct InPlaceSink<'a, T> {
    base: *mut T,
    len: Count<'a>,
    cap: usize,
}

impl<T> DrainSink<T> for InPlaceSink<'_, T> {
    #[inline]
    fn push(&mut self, item: T, _cx: &mut Context<'_>) -> ControlFlow<()> {
        let len = self.len.value;
        assert!(len < self.cap, "invariant: in-place output fits the source");
        // SAFETY: the proof's contract gives `len < read <= cap`: the slot lies
        // in the allocation and its source item was moved out, so writing does
        // not overwrite a live value.
        unsafe { self.base.add(len).write(item) };
        self.len.value = len + 1;
        ControlFlow::Continue(())
    }
}

/// Hand the vector allocation behind `buf` to an in-place collect.
///
/// Drops `buf[read..len]` and returns the buffer description; the caller
/// must have already reset the source so it no longer owns the allocation.
///
/// # Safety
///
/// `buf` must come from a `Vec<T>` with capacity `cap`, whose slots
/// `read..len` hold initialized items and whose earlier slots were moved out.
pub(super) unsafe fn release_vec<T>(
    buf: NonNull<T>,
    cap: usize,
    read: usize,
    len: usize,
) -> InPlaceBuffer {
    let unread = ptr::slice_from_raw_parts_mut(
        // SAFETY: `read <= len <= cap`, so the offset stays in the allocation.
        unsafe { buf.as_ptr().add(read) },
        len - read,
    );
    // SAFETY: the caller guarantees these items are initialized and owned; a
    // panicking destructor still drops the rest and leaks the allocation.
    unsafe { ptr::drop_in_place(unread) };
    InPlaceBuffer {
        ptr: buf.cast(),
        cap,
        size: size_of::<T>(),
        align: align_of::<T>(),
        read,
    }
}

/// Re-issue `inner`'s proof for an adapter that yields at most one item per
/// item it pulls from `inner`, in order.
#[inline]
pub(super) fn forward<S, I: AsyncIterator>(
    inner: Pin<&mut I>,
    op: InPlaceOp,
) -> Option<(InPlaceProof<S>, InPlaceBuffer)> {
    let (_, buffer) = inner.in_place_source(op)?;
    Some((InPlaceProof::new(), buffer))
}
