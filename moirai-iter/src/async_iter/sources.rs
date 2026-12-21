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
///
/// Like `std::vec::IntoIter`, it may be dropped after data its items borrow,
/// as long as the item type's own destructor does not use the borrow:
///
/// ```
/// use moirai_iter::async_iter::{AsyncVecIter, IntoAsyncIterator};
///
/// let it: AsyncVecIter<&String>;
/// let s = String::from("x");
/// it = vec![&s].into_async_iter();
/// # drop(it);
/// ```
///
/// An item whose destructor reads the borrow still has to outlive it:
///
/// ```compile_fail,E0597
/// use moirai_iter::async_iter::{AsyncVecIter, IntoAsyncIterator};
///
/// struct Shows<'a>(&'a String);
/// impl Drop for Shows<'_> {
///     fn drop(&mut self) {
///         println!("{}", self.0);
///     }
/// }
///
/// let it: AsyncVecIter<Shows<'_>>;
/// let s = String::from("x");
/// it = vec![Shows(&s)].into_async_iter();
/// ```
pub struct AsyncVecIter<T> {
    raw: RawVecBuf,
    _owns: PhantomData<T>,
}

/// The allocation and cursor of an [`AsyncVecIter`], with the item type
/// erased.
///
/// Its destructor lives here, on a type with no type parameter, so dropping
/// an `AsyncVecIter<T>` does not require borrows inside `T` to be live; the
/// `PhantomData<T>` beside it still makes the compiler check `T`'s own drop
/// glue. Together they give the `#[may_dangle] T` semantics of
/// `std::vec::IntoIter` on stable Rust, at the cost of one function pointer.
struct RawVecBuf {
    buf: NonNull<u8>,
    cap: usize,
    read: usize,
    len: usize,
    /// `drop_raw::<T>` for the erased item type.
    drop_fn: unsafe fn(&mut RawVecBuf),
}

/// Drop the unread items and free the allocation of a `RawVecBuf` of `T`.
///
/// # Safety
///
/// `raw` must describe a `Vec<T>` allocation whose slots `read..len` hold
/// initialized, owned items, and must not be used afterwards.
unsafe fn drop_raw<T>(raw: &mut RawVecBuf) {
    let buf = raw.buf.cast::<T>().as_ptr();
    // SAFETY: `buf` and `cap` came from a `Vec<T>` this value owns. With
    // length 0 it frees only the allocation, and as a local it does so even
    // if an unread item's destructor below unwinds.
    let _allocation = unsafe { Vec::from_raw_parts(buf, 0, raw.cap) };
    let unread = ptr::slice_from_raw_parts_mut(
        // SAFETY: `read <= len <= cap` keeps the offset in the allocation.
        unsafe { buf.add(raw.read) },
        raw.len - raw.read,
    );
    // SAFETY: slots `read..len` are initialized and still owned.
    unsafe { ptr::drop_in_place(unread) };
}

impl Drop for RawVecBuf {
    fn drop(&mut self) {
        // SAFETY: `drop_fn` was set with the item type `buf` was built from,
        // and this is the buffer's last use.
        unsafe { (self.drop_fn)(self) }
    }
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
        let buf = NonNull::new(items.as_mut_ptr()).expect("invariant: a Vec pointer is non-null");
        Self {
            raw: RawVecBuf {
                buf: buf.cast(),
                cap: items.capacity(),
                read: 0,
                len: items.len(),
                drop_fn: drop_raw::<T>,
            },
            _owns: PhantomData,
        }
    }
}

impl<T: Send> AsyncIterator for AsyncVecIter<T> {
    type Item = T;

    #[inline]
    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let raw = &mut self.get_mut().raw;
        if raw.read == raw.len {
            return Poll::Ready(None);
        }
        // SAFETY: `read < len`, so the slot is initialized and not yet moved
        // out; advancing `read` makes this its only read.
        let item = unsafe { raw.buf.cast::<T>().as_ptr().add(raw.read).read() };
        raw.read += 1;
        Poll::Ready(Some(item))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = self.raw.len - self.raw.read;
        (left, Some(left))
    }

    #[inline]
    fn poll_drain<S: DrainSink<T>>(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        sink: &mut S,
    ) -> Poll<Drained> {
        let raw = &mut self.get_mut().raw;
        let (buf, len) = (raw.buf.cast::<T>().as_ptr(), raw.len);
        // Written back even if the sink unwinds, so a moved-out item is never
        // counted as unread.
        let mut read = Count::new(&mut raw.read);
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
        let raw = &mut self.get_mut().raw;
        let buffer = match op {
            InPlaceOp::Peek => InPlaceBuffer {
                ptr: raw.buf,
                cap: raw.cap,
                size: size_of::<T>(),
                align: align_of::<T>(),
                read: raw.read,
            },
            InPlaceOp::Release => {
                let (buf, cap, read, len) = (raw.buf.cast::<T>(), raw.cap, raw.read, raw.len);
                // Disown the allocation first: if an unread item's destructor
                // panics, the buffer leaks instead of being freed twice.
                raw.buf = NonNull::<T>::dangling().cast();
                raw.cap = 0;
                raw.read = 0;
                raw.len = 0;
                // SAFETY: `buf` and `cap` describe the `Vec` allocation this
                // iterator owned; `read..len` are its unread items.
                unsafe { in_place::release_vec(buf, cap, read, len) }
            }
        };
        Some((InPlaceProof::new(), buffer))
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
