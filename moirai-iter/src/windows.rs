//! Zero-cost window iterators for efficient data processing
//!
//! This module provides window-based iterators that enable zero-copy processing
//! of data sequences. All iterators are designed to have zero runtime overhead
//! through careful use of Rust's ownership system and compile-time optimizations.
//!
//! # Design Principles
//! - **Zero-copy**: All iterators work with references, avoiding data duplication
//! - **Cache-friendly**: Sequential access patterns for optimal cache utilization
//! - **Composable**: Can be chained with other iterator combinators
//! - **Safe**: Memory safety guaranteed at compile time
//!
//! # Literature References
//! - "Cache-Oblivious Algorithms" by Frigo et al. (1999)
//! - "The Art of Computer Programming, Vol 3: Sorting and Searching" by Knuth
//! - "Elements of Programming" by Stepanov & McJones (2009)

use core::iter::FusedIterator;

mod chunks;
pub use chunks::{Chunks, ChunksExact, ChunksExactMut, ChunksMut};

/// Iterator over overlapping windows of a slice, delegating to `core::slice::Windows`.
#[derive(Debug)]
#[repr(transparent)]
pub struct Windows<'a, T>(core::slice::Windows<'a, T>);

impl<'a, T> Windows<'a, T> {
    /// Creates a new `Windows` iterator.
    ///
    /// # Panics
    /// Panics if `size` is 0.
    #[inline]
    pub fn new(slice: &'a [T], size: usize) -> Self {
        Self(slice.windows(size))
    }
}

impl<T> Clone for Windows<'_, T> {
    #[inline]
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<'a, T> Iterator for Windows<'a, T> {
    type Item = &'a [T];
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

impl<'a, T> DoubleEndedIterator for Windows<'a, T> {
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

impl<T> ExactSizeIterator for Windows<'_, T> {
    #[inline]
    fn len(&self) -> usize {
        self.0.len()
    }
}

impl<T> FusedIterator for Windows<'_, T> {}

/// Extension trait for slice types to provide window iterators
pub trait WindowExt<T> {
    /// Returns an iterator over overlapping windows of `size` elements.
    fn windows(&self, size: usize) -> Windows<'_, T>;

    /// Returns an iterator over non-overlapping chunks of `size` elements.
    fn chunks(&self, size: usize) -> Chunks<'_, T>;

    /// Returns an iterator over chunks of exactly `size` elements.
    fn chunks_exact(&self, size: usize) -> ChunksExact<'_, T>;
}

impl<T> WindowExt<T> for [T] {
    #[inline]
    fn windows(&self, size: usize) -> Windows<'_, T> {
        Windows::new(self, size)
    }

    #[inline]
    fn chunks(&self, size: usize) -> Chunks<'_, T> {
        Chunks::new(self, size)
    }

    #[inline]
    fn chunks_exact(&self, size: usize) -> ChunksExact<'_, T> {
        ChunksExact::new(self, size)
    }
}

/// Extension trait for mutable slice types
pub trait WindowExtMut<T> {
    /// Returns a mutable iterator over non-overlapping chunks.
    fn chunks_mut(&mut self, size: usize) -> ChunksMut<'_, T>;

    /// Returns a mutable iterator over chunks of exactly `size` elements.
    fn chunks_exact_mut(&mut self, size: usize) -> ChunksExactMut<'_, T>;
}

impl<T> WindowExtMut<T> for [T] {
    #[inline]
    fn chunks_mut(&mut self, size: usize) -> ChunksMut<'_, T> {
        ChunksMut::new(self, size)
    }

    #[inline]
    fn chunks_exact_mut(&mut self, size: usize) -> ChunksExactMut<'_, T> {
        ChunksExactMut::new(self, size)
    }
}

#[cfg(test)]
mod tests {
    use super::{Chunks, ChunksExact, ChunksExactMut, ChunksMut, WindowExt, WindowExtMut, Windows};

    fn assert_slice_parity<I, S>(mut ours: I, mut std_it: S)
    where
        I: DoubleEndedIterator + ExactSizeIterator + Clone,
        S: DoubleEndedIterator<Item = I::Item> + ExactSizeIterator + Clone,
        I::Item: PartialEq + core::fmt::Debug,
    {
        assert_eq!(ours.len(), std_it.len());
        assert_eq!(ours.size_hint(), std_it.size_hint());
        assert_eq!(ours.clone().count(), std_it.clone().count());
        assert_eq!(
            ours.clone().collect::<Vec<_>>(),
            std_it.clone().collect::<Vec<_>>()
        );
        assert_eq!(
            ours.clone().rev().collect::<Vec<_>>(),
            std_it.clone().rev().collect::<Vec<_>>()
        );
        assert_eq!(ours.clone().last(), std_it.clone().last());
        let mut front = true;
        while let Some(expected) = if front {
            std_it.next()
        } else {
            std_it.next_back()
        } {
            let actual = if front { ours.next() } else { ours.next_back() };
            assert_eq!(actual, Some(expected));
            assert_eq!(ours.len(), std_it.len());
            front = !front;
        }
        assert_eq!(ours.next(), None);
        assert_eq!(ours.next_back(), None);
        assert_eq!(ours.last(), None);
    }

    #[test]
    fn exhaustive_std_parity_grid() {
        for len in 0..=9 {
            let mut data: Vec<usize> = (0..len).collect();
            for size in 1..=5 {
                assert_slice_parity(Windows::new(&data, size), data.windows(size));
                assert_slice_parity(
                    WindowExt::windows(data.as_slice(), size),
                    data.windows(size),
                );
                assert_slice_parity(Chunks::new(&data, size), data.chunks(size));
                assert_slice_parity(WindowExt::chunks(data.as_slice(), size), data.chunks(size));
                let (mut ce, mut sce) = (ChunksExact::new(&data, size), data.chunks_exact(size));
                assert_slice_parity(ce.clone(), sce.clone());
                assert_eq!(ce.next_back(), sce.next_back());
                assert_eq!(ce.remainder(), sce.remainder());
                for step in [0, 1, 3, usize::MAX] {
                    assert_eq!(
                        Windows::new(&data, size).nth(step),
                        data.windows(size).nth(step)
                    );
                    assert_eq!(
                        Windows::new(&data, size).nth_back(step),
                        data.windows(size).nth_back(step)
                    );
                    assert_eq!(
                        Chunks::new(&data, size).nth(step),
                        data.chunks(size).nth(step)
                    );
                    assert_eq!(
                        Chunks::new(&data, size).nth_back(step),
                        data.chunks(size).nth_back(step)
                    );
                    assert_eq!(
                        ChunksExact::new(&data, size).nth(step),
                        data.chunks_exact(size).nth(step)
                    );
                    assert_eq!(
                        ChunksExact::new(&data, size).nth_back(step),
                        data.chunks_exact(size).nth_back(step)
                    );
                }
                let (mut a, mut b) = (data.clone(), data.clone());
                let (mut cm, mut scm) = (ChunksMut::new(&mut a, size), b.chunks_mut(size));
                assert_eq!(cm.next(), scm.next());
                assert_eq!(cm.next_back(), scm.next_back());
                let (mut c, mut d) = (data.clone(), data.clone());
                let (mut cem, mut scem) =
                    (ChunksExactMut::new(&mut c, size), d.chunks_exact_mut(size));
                assert_eq!(cem.next_back(), scem.next_back());
                assert_eq!(cem.into_remainder(), scem.into_remainder());
                let mut e = data.clone();
                assert_eq!(
                    WindowExtMut::chunks_mut(e.as_mut_slice(), size).count(),
                    data.chunks_mut(size).count()
                );
                assert_eq!(
                    WindowExtMut::chunks_exact_mut(e.as_mut_slice(), size).count(),
                    data.chunks_exact_mut(size).count()
                );
            }
        }
    }

    #[test]
    fn clone_works_without_t_clone_bound() {
        struct NonClone;
        let items = [NonClone, NonClone, NonClone];
        assert_eq!(Windows::new(&items, 2).clone().count(), 2);
        assert_eq!(Chunks::new(&items, 2).clone().count(), 2);
        assert_eq!(ChunksExact::new(&items, 2).clone().remainder().len(), 1);
    }

    #[test]
    #[should_panic(expected = "window size must be non-zero")]
    fn test_windows_zero_size() {
        let _ = Windows::new(&[1, 2, 3], 0);
    }
}
