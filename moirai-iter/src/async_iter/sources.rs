//! Async range and vector iterators.

use std::pin::Pin;
use std::task::{Context, Poll};

use super::traits::{AsyncIterator, IntoAsyncIterator};

/// Async iterator over a vector, yielding items in order without copying.
pub struct AsyncVecIter<T> {
    items: std::vec::IntoIter<T>,
}

// The items are never pinned: `poll_next` moves each one out by value.
impl<T> Unpin for AsyncVecIter<T> {}

impl<T: Send> AsyncVecIter<T> {
    /// Create a new async vector iterator
    pub fn new(items: Vec<T>) -> Self {
        Self {
            items: items.into_iter(),
        }
    }
}

impl<T: Send> AsyncIterator for AsyncVecIter<T> {
    type Item = T;

    fn poll_next(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(self.get_mut().items.next())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.items.size_hint()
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
}
