//! Async range and vector iterators.

use std::marker::PhantomData;
use std::mem::ManuallyDrop;
use std::pin::Pin;
use std::ptr::{self, NonNull};
use std::task::{Context, Poll};

use super::drain::{Count, DrainSink, Drained};
use super::in_place::{self, InPlaceBuffer, InPlaceOp, InPlaceProof};
use super::traits::{AsyncIterator, IntoAsyncIterator};

/// Async iterator over a vector, yielding items in order without copying.
///
/// It owns the vector's allocation and a read cursor, so an in-place
/// `collect` can write its outputs over the slots already read.
pub struct AsyncVecIter<T> {
    buf: NonNull<T>,
    cap: usize,
    read: usize,
    len: usize,
    _owns: PhantomData<T>,
}

// The items are never pinned: `poll_next` moves each one out by value.
impl<T> Unpin for AsyncVecIter<T> {}

// SAFETY: the iterator owns its `T` values and their allocation, as `Vec<T>`.
unsafe impl<T: Send> Send for AsyncVecIter<T> {}
// SAFETY: `&AsyncVecIter` exposes no item, so sharing it shares no `T`.
unsafe impl<T: Sync> Sync for AsyncVecIter<T> {}

impl<T: Send> AsyncVecIter<T> {
    /// Create a new async vector iterator
    pub fn new(items: Vec<T>) -> Self {
        let mut items = ManuallyDrop::new(items);
        Self {
            buf: NonNull::new(items.as_mut_ptr()).expect("invariant: a Vec pointer is non-null"),
            cap: items.capacity(),
            read: 0,
            len: items.len(),
            _owns: PhantomData,
        }
    }
}

impl<T: Send> AsyncIterator for AsyncVecIter<T> {
    type Item = T;

    #[inline]
    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.read == this.len {
            return Poll::Ready(None);
        }
        // SAFETY: `read < len`, so the slot is initialized and not yet moved
        // out; advancing `read` makes this its only read.
        let item = unsafe { this.buf.as_ptr().add(this.read).read() };
        this.read += 1;
        Poll::Ready(Some(item))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.len - self.read;
        (left, Some(left))
    }

    #[inline]
    fn poll_drain<S: DrainSink<T>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let this = self.get_mut();
        let (buf, len) = (this.buf.as_ptr(), this.len);
        // Written back even if the sink unwinds, so a moved-out item is never
        // counted as unread.
        let mut read = Count::new(&mut this.read);
        while read.value != len {
            // SAFETY: as in `poll_next`: `read < len` names an unread slot.
            let item = unsafe { buf.add(read.value).read() };
            read.value += 1;
            if sink.push(item, cx).is_break() {
                return Poll::Ready(Drained::Stopped);
            }
        }
        Poll::Ready(Drained::Exhausted)
    }

    fn in_place_source(
        self: Pin<&mut Self>,
        op: InPlaceOp,
    ) -> Option<(InPlaceProof<Self>, InPlaceBuffer)> {
        let this = self.get_mut();
        let buffer = match op {
            InPlaceOp::Peek => InPlaceBuffer {
                ptr: this.buf.cast(),
                cap: this.cap,
                size: size_of::<T>(),
                align: align_of::<T>(),
                read: this.read,
            },
            InPlaceOp::Release => {
                let (buf, cap, read, len) = (this.buf, this.cap, this.read, this.len);
                // Disown the allocation first: if an unread item's destructor
                // panics, the buffer leaks instead of being freed twice.
                this.buf = NonNull::dangling();
                this.cap = 0;
                this.read = 0;
                this.len = 0;
                // SAFETY: `buf` and `cap` describe the `Vec` allocation this
                // iterator owned; `read..len` are its unread items.
                unsafe { in_place::release_vec(buf, cap, read, len) }
            }
        };
        Some((InPlaceProof::new(), buffer))
    }
}

impl<T> Drop for AsyncVecIter<T> {
    fn drop(&mut self) {
        // SAFETY: `buf` and `cap` came from a `Vec<T>` this iterator owns.
        // With length 0 it frees only the allocation, and as a local it does
        // so even if an unread item's destructor below unwinds.
        let _allocation = unsafe { Vec::from_raw_parts(self.buf.as_ptr(), 0, self.cap) };
        let unread = ptr::slice_from_raw_parts_mut(
            // SAFETY: `read <= len <= cap` keeps the offset in the allocation.
            unsafe { self.buf.as_ptr().add(self.read) },
            self.len - self.read,
        );
        // SAFETY: slots `read..len` are initialized and still owned.
        unsafe { ptr::drop_in_place(unread) };
    }
}

impl<T: Send> IntoAsyncIterator for Vec<T> {
    type Item = T;
    type IntoAsyncIter = AsyncVecIter<T>;

    fn into_async_iter(self) -> Self::IntoAsyncIter {
        AsyncVecIter::new(self)
    }
}

/// Async range iterator; produces each value on demand without allocating.
pub struct AsyncRangeIter {
    start: usize,
    end: usize,
}

impl AsyncRangeIter {
    /// Create a new async range iterator
    pub fn new(start: usize, end: usize) -> Self {
        Self { start, end }
    }
}

impl AsyncIterator for AsyncRangeIter {
    type Item = usize;

    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.start < this.end {
            let value = this.start;
            this.start += 1;
            Poll::Ready(Some(value))
        } else {
            Poll::Ready(None)
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let len = self.end.saturating_sub(self.start);
        (len, Some(len))
    }

    #[inline]
    fn poll_drain<S: DrainSink<usize>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let this = self.get_mut();
        while this.start < this.end {
            let value = this.start;
            this.start += 1;
            if sink.push(value, cx).is_break() {
                return Poll::Ready(Drained::Stopped);
            }
        }
        Poll::Ready(Drained::Exhausted)
    }
}
