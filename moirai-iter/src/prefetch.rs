//! Prefetch optimizations for iterator hot paths.
//!
//! This module provides utilities and wrappers to add strategic prefetch
//! hints to improve cache performance during iteration.

use crate::cache::{prefetch_read_data, prefetch_write_data};
use std::mem;

/// Prefetch distance in cache lines ahead of current position
pub const PREFETCH_DISTANCE: usize = 4;

/// Iterator adapter that adds prefetching to any iterator
pub struct PrefetchIterator<I: Iterator> {
    iter: I,
    prefetch_distance: usize,
}

impl<I: Iterator> PrefetchIterator<I> {
    /// Create a new prefetching iterator with default distance
    pub fn new(iter: I) -> Self {
        Self {
            iter,
            prefetch_distance: PREFETCH_DISTANCE,
        }
    }

    /// Create with custom prefetch distance
    pub fn with_distance(iter: I, distance: usize) -> Self {
        Self {
            iter,
            prefetch_distance: distance,
        }
    }
}

impl<I> Iterator for PrefetchIterator<I>
where
    I: Iterator,
    I::Item: Sized,
{
    type Item = I::Item;

    fn next(&mut self) -> Option<Self::Item> {
        // Get next item
        let item = self.iter.next()?;

        // Try to prefetch future items
        if let Some(size_hint) = self.iter.size_hint().1
            && size_hint > self.prefetch_distance
        {
            // This is a best-effort prefetch - we can't actually
            // access future items without consuming them
            // In practice, this works best with slice iterators
        }

        Some(item)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

/// Extension trait for adding prefetch to iterators
pub trait PrefetchExt: Iterator + Sized {
    /// Add prefetching to this iterator
    fn prefetch(self) -> PrefetchIterator<Self> {
        PrefetchIterator::new(self)
    }

    /// Add prefetching with custom distance
    fn prefetch_distance(self, distance: usize) -> PrefetchIterator<Self> {
        PrefetchIterator::with_distance(self, distance)
    }
}

impl<I: Iterator> PrefetchExt for I {}

/// Optimized slice iterator with prefetching
pub struct PrefetchSliceIter<'a, T> {
    slice: &'a [T],
    prefetch_distance: usize,
}

impl<'a, T> PrefetchSliceIter<'a, T> {
    /// Create a prefetching iterator over the given slice.
    pub fn new(slice: &'a [T]) -> Self {
        let prefetch_distance = PREFETCH_DISTANCE;

        // Prefetch initial data
        if !slice.is_empty() && prefetch_distance < slice.len() {
            // SAFETY: address arithmetic stays inside `slice` because
            // prefetch_distance < len; hints are non-faulting.
            unsafe {
                let future_ptr = slice.as_ptr().add(prefetch_distance);
                prefetch_read_data(future_ptr as *const u8, 0);
            }
        }

        Self {
            slice,
            prefetch_distance,
        }
    }
}

impl<'a, T> Iterator for PrefetchSliceIter<'a, T> {
    type Item = &'a T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            return None;
        }

        // Prefetch future data
        if self.prefetch_distance < self.slice.len() {
            // SAFETY: index below len keeps the hinted address in-bounds;
            // prefetch never dereferences.
            unsafe {
                let future_ptr = self.slice.as_ptr().add(self.prefetch_distance);
                prefetch_read_data(future_ptr as *const u8, 0);
            }
        }

        let (first, rest) = self.slice.split_at(1);
        self.slice = rest;
        Some(&first[0])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.slice.len(), Some(self.slice.len()))
    }
}

/// Prefetching iterator for mutable slices
pub struct PrefetchSliceIterMut<'a, T> {
    slice: &'a mut [T],
    prefetch_distance: usize,
}

impl<'a, T> PrefetchSliceIterMut<'a, T> {
    /// Create a prefetching iterator over the given mutable slice.
    pub fn new(slice: &'a mut [T]) -> Self {
        let prefetch_distance = PREFETCH_DISTANCE;

        // Prefetch initial data for writing
        if !slice.is_empty() && prefetch_distance < slice.len() {
            // SAFETY: bounded by the distance check; write hints do not
            // mutate memory.
            unsafe {
                let future_ptr = slice.as_mut_ptr().add(prefetch_distance);
                prefetch_write_data(future_ptr as *mut u8, 0);
            }
        }

        Self {
            slice,
            prefetch_distance,
        }
    }
}

impl<'a, T> Iterator for PrefetchSliceIterMut<'a, T> {
    type Item = &'a mut T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            return None;
        }

        // Prefetch future data for writing
        if self.prefetch_distance < self.slice.len() {
            // SAFETY: index below len keeps the hinted address in-bounds;
            // write hints are advisory only.
            unsafe {
                let future_ptr = self.slice.as_mut_ptr().add(self.prefetch_distance);
                prefetch_write_data(future_ptr as *mut u8, 0);
            }
        }

        let slice = std::mem::take(&mut self.slice);
        let (first, rest) = slice.split_at_mut(1);
        self.slice = rest;
        Some(&mut first[0])
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.slice.len(), Some(self.slice.len()))
    }
}

/// Extension trait for slices to provide prefetching iterators
pub trait SlicePrefetchExt<T> {
    /// Create a prefetching iterator over this slice
    fn prefetch_iter(&self) -> PrefetchSliceIter<'_, T>;

    /// Create a prefetching mutable iterator
    fn prefetch_iter_mut(&mut self) -> PrefetchSliceIterMut<'_, T>;
}

impl<T> SlicePrefetchExt<T> for [T] {
    fn prefetch_iter(&self) -> PrefetchSliceIter<'_, T> {
        PrefetchSliceIter::new(self)
    }

    fn prefetch_iter_mut(&mut self) -> PrefetchSliceIterMut<'_, T> {
        PrefetchSliceIterMut::new(self)
    }
}

/// Prefetch-optimized chunk iterator
pub struct PrefetchChunks<'a, T> {
    slice: &'a [T],
    chunk_size: usize,
    position: usize,
}

impl<'a, T> PrefetchChunks<'a, T> {
    const PREFETCH_STRIDE: usize = {
        let size = mem::size_of::<T>();
        let elem_size = if size == 0 { 1 } else { size };
        let stride = 64 / elem_size;
        if stride == 0 { 1 } else { stride }
    };

    /// Create a prefetch-optimized chunk iterator over `slice` with the given `chunk_size`.
    pub fn new(slice: &'a [T], chunk_size: usize) -> Self {
        assert!(chunk_size > 0, "Chunk size must be positive");

        let iter = Self {
            slice,
            chunk_size,
            position: 0,
        };

        // Prefetch first chunk
        if !slice.is_empty() {
            // SAFETY: every hinted offset is strictly below `slice.len()`, and
            // `PREFETCH_STRIDE` is clamped to at least 1 so `step_by` never panics;
            // prefetch hints are non-faulting and never dereference.
            unsafe {
                let chunk_end = chunk_size.min(slice.len());
                for i in (0..chunk_end).step_by(Self::PREFETCH_STRIDE) {
                    prefetch_read_data(slice.as_ptr().add(i).cast::<u8>(), 0);
                }
            }
        }

        iter
    }
}

impl<'a, T> Iterator for PrefetchChunks<'a, T> {
    type Item = &'a [T];

    fn next(&mut self) -> Option<Self::Item> {
        if self.position >= self.slice.len() {
            return None;
        }

        let chunk_end = self
            .position
            .saturating_add(self.chunk_size)
            .min(self.slice.len());
        let chunk = &self.slice[self.position..chunk_end];

        // Prefetch next chunk
        let next_position = self.position.saturating_add(self.chunk_size);
        if next_position < self.slice.len() {
            // SAFETY: `next_chunk_end` is clamped to `slice.len()`, so all hinted
            // offsets stay in bounds, and `PREFETCH_STRIDE >= 1`; hints never dereference.
            unsafe {
                let next_chunk_end = next_position
                    .saturating_add(self.chunk_size)
                    .min(self.slice.len());
                // Prefetch every cache line in the next chunk (one hint per element when > 64 B)
                for i in (next_position..next_chunk_end).step_by(Self::PREFETCH_STRIDE) {
                    prefetch_read_data(self.slice.as_ptr().add(i).cast::<u8>(), 1);
                    // L2 cache
                }
            }
        }

        self.position = chunk_end;
        Some(chunk)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prefetch_slice_iter() {
        let data: Vec<i32> = (0..1000).collect();
        let sum: i32 = data.prefetch_iter().sum();
        assert_eq!(sum, (0..1000).sum::<i32>());
    }

    #[test]
    fn test_prefetch_chunks() {
        let data: Vec<i32> = (0..1000).collect();
        let chunks = PrefetchChunks::new(&data, 100);
        let count = chunks.count();
        assert_eq!(count, 10);
    }

    #[test]
    fn test_prefetch_chunks_wide_zst_and_max_chunk() {
        let wide65 = [[0_u8; 65]; 5];
        let lens65: Vec<usize> = PrefetchChunks::new(&wide65, 2).map(<[_]>::len).collect();
        assert_eq!(lens65, vec![2, 2, 1]);

        let wide128 = [[0_u8; 128]; 4];
        let lens128: Vec<usize> = PrefetchChunks::new(&wide128, 2).map(<[_]>::len).collect();
        assert_eq!(lens128, vec![2, 2]);

        let units = [(); 130];
        let unit_lens: Vec<usize> = PrefetchChunks::new(&units, 64).map(<[_]>::len).collect();
        assert_eq!(unit_lens, vec![64, 64, 2]);

        let single: Vec<usize> = PrefetchChunks::new(&wide65, usize::MAX)
            .map(<[_]>::len)
            .collect();
        assert_eq!(single, vec![5]);
    }

    #[test]
    fn test_prefetch_mut_iter() {
        let mut data: Vec<i32> = vec![0; 1000];
        for (i, val) in data.prefetch_iter_mut().enumerate() {
            *val = i as i32;
        }

        for (i, &val) in data.iter().enumerate() {
            assert_eq!(val, i as i32);
        }
    }
}
