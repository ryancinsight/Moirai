//! Non-overlapping chunk iterators delegating to `core::slice`.

use core::iter::FusedIterator;

macro_rules! impl_chunk_iter {
    ($name:ident, $item:ty) => {
        impl<'a, T> Iterator for $name<'a, T> {
            type Item = $item;
            #[inline]
            fn next(&mut self) -> Option<Self::Item> {
                self.0.next()
            }
            #[inline]
            fn size_hint(&self) -> (usize, Option<usize>) {
                self.0.size_hint()
            }
            #[inline]
            fn count(self) -> usize {
                self.0.count()
            }
            #[inline]
            fn nth(&mut self, n: usize) -> Option<Self::Item> {
                self.0.nth(n)
            }
            #[inline]
            fn last(self) -> Option<Self::Item> {
                self.0.last()
            }
            #[inline]
            fn fold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
                self.0.fold(init, f)
            }
        }
        impl<'a, T> DoubleEndedIterator for $name<'a, T> {
            #[inline]
            fn next_back(&mut self) -> Option<Self::Item> {
                self.0.next_back()
            }
            #[inline]
            fn nth_back(&mut self, n: usize) -> Option<Self::Item> {
                self.0.nth_back(n)
            }
            #[inline]
            fn rfold<B, F: FnMut(B, Self::Item) -> B>(self, init: B, f: F) -> B {
                self.0.rfold(init, f)
            }
        }
        impl<T> ExactSizeIterator for $name<'_, T> {
            #[inline]
            fn len(&self) -> usize {
                self.0.len()
            }
        }
        impl<T> FusedIterator for $name<'_, T> {}
    };
}

/// Iterator over non-overlapping chunks of a slice.
#[derive(Debug)]
#[repr(transparent)]
pub struct Chunks<'a, T>(core::slice::Chunks<'a, T>);
impl<'a, T> Chunks<'a, T> {
    /// Creates a new `Chunks` iterator.
    ///
    /// # Panics
    /// Panics if `chunk_size` is 0.
    #[inline]
    pub fn new(slice: &'a [T], chunk_size: usize) -> Self {
        Self(slice.chunks(chunk_size))
    }
}
impl<T> Clone for Chunks<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl_chunk_iter!(Chunks, &'a [T]);

/// Mutable iterator over non-overlapping chunks.
#[derive(Debug)]
#[repr(transparent)]
pub struct ChunksMut<'a, T>(core::slice::ChunksMut<'a, T>);
impl<'a, T> ChunksMut<'a, T> {
    /// Creates a new `ChunksMut` iterator.
    ///
    /// # Panics
    /// Panics if `chunk_size` is 0.
    #[inline]
    pub fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        Self(slice.chunks_mut(chunk_size))
    }
}
impl_chunk_iter!(ChunksMut, &'a mut [T]);

/// Iterator over chunks of exact size (remainder excluded).
#[derive(Debug)]
#[repr(transparent)]
pub struct ChunksExact<'a, T>(core::slice::ChunksExact<'a, T>);
impl<'a, T> ChunksExact<'a, T> {
    /// Creates a new `ChunksExact` iterator.
    ///
    /// # Panics
    /// Panics if `chunk_size` is 0.
    #[inline]
    pub fn new(slice: &'a [T], chunk_size: usize) -> Self {
        Self(slice.chunks_exact(chunk_size))
    }
    /// Returns the remainder of the slice that doesn't fit into chunks.
    #[inline]
    pub fn remainder(&self) -> &'a [T] {
        self.0.remainder()
    }
}
impl<T> Clone for ChunksExact<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl_chunk_iter!(ChunksExact, &'a [T]);

/// Mutable iterator over chunks of exact size (remainder excluded).
#[derive(Debug)]
#[repr(transparent)]
pub struct ChunksExactMut<'a, T>(core::slice::ChunksExactMut<'a, T>);
impl<'a, T> ChunksExactMut<'a, T> {
    /// Creates a new `ChunksExactMut` iterator.
    ///
    /// # Panics
    /// Panics if `chunk_size` is 0.
    #[inline]
    pub fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        Self(slice.chunks_exact_mut(chunk_size))
    }
    /// Returns the remainder of the slice that doesn't fit into chunks.
    #[inline]
    pub fn into_remainder(self) -> &'a mut [T] {
        self.0.into_remainder()
    }
}
impl_chunk_iter!(ChunksExactMut, &'a mut [T]);

#[cfg(test)]
mod tests {
    use super::{ChunksExact, ChunksExactMut};

    #[test]
    fn chunks_exact_matches_core_on_back_remainder_and_nth_max() {
        let data = [1, 2, 3, 4, 5];
        let mut iter = ChunksExact::new(&data, 2);
        assert_eq!(iter.next_back(), Some(&[3, 4][..]));
        assert_eq!(iter.remainder(), &[5]);
        assert_eq!(iter.nth(usize::MAX), None);
        assert_eq!(iter.remainder(), &[5]);

        let mut owned = [1, 2, 3, 4, 5];
        let mut m = ChunksExactMut::new(&mut owned, 2);
        assert_eq!(m.next_back(), Some(&mut [3, 4][..]));
        assert_eq!(m.into_remainder(), &mut [5][..]);
    }
}
