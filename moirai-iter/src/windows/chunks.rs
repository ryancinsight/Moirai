//! Non-overlapping chunk iterators over slices.

/// Iterator over non-overlapping chunks of a slice
///
/// # Examples
/// ```
/// let slice = &[1, 2, 3, 4, 5, 6, 7];
/// let chunks: Vec<_> = slice.chunks(3).collect();
/// assert_eq!(chunks, vec![&[1, 2, 3][..], &[4, 5, 6][..], &[7][..]]);
/// ```
#[derive(Debug, Clone)]
pub struct Chunks<'a, T> {
    slice: &'a [T],
    chunk_size: usize,
}

impl<'a, T> Chunks<'a, T> {
    /// Creates a new `Chunks` iterator.
    ///
    /// # Panics
    /// Panics if `chunk_size` is 0.
    #[inline]
    pub fn new(slice: &'a [T], chunk_size: usize) -> Self {
        assert!(chunk_size != 0, "chunk size must be non-zero");
        Chunks { slice, chunk_size }
    }
}

impl<'a, T> Iterator for Chunks<'a, T> {
    type Item = &'a [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            None
        } else {
            let chunk_size = self.chunk_size.min(self.slice.len());
            let (chunk, rest) = self.slice.split_at(chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.slice.is_empty() {
            (0, Some(0))
        } else {
            let n = self.slice.len() / self.chunk_size;
            let rem = self.slice.len() % self.chunk_size;
            let count = n + (rem > 0) as usize;
            (count, Some(count))
        }
    }

    #[inline]
    fn count(self) -> usize {
        self.size_hint().0
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let skip = n.saturating_mul(self.chunk_size);
        if skip >= self.slice.len() {
            self.slice = &[];
            None
        } else {
            self.slice = &self.slice[skip..];
            self.next()
        }
    }

    #[inline]
    fn last(self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            None
        } else {
            let start = (self.slice.len() - 1) / self.chunk_size * self.chunk_size;
            Some(&self.slice[start..])
        }
    }
}

impl<'a, T> DoubleEndedIterator for Chunks<'a, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            None
        } else {
            let remainder = self.slice.len() % self.chunk_size;
            let chunk_size = if remainder != 0 {
                remainder
            } else {
                self.chunk_size
            };
            let (rest, chunk) = self.slice.split_at(self.slice.len() - chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }
}

impl<'a, T> ExactSizeIterator for Chunks<'a, T> {}

/// Mutable iterator over non-overlapping chunks
#[derive(Debug)]
pub struct ChunksMut<'a, T> {
    slice: &'a mut [T],
    chunk_size: usize,
}

impl<'a, T> ChunksMut<'a, T> {
    /// Creates a new `ChunksMut` iterator.
    #[inline]
    pub fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        assert!(chunk_size != 0, "chunk size must be non-zero");
        ChunksMut { slice, chunk_size }
    }
}

impl<'a, T> Iterator for ChunksMut<'a, T> {
    type Item = &'a mut [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            None
        } else {
            let chunk_size = self.chunk_size.min(self.slice.len());
            let slice = std::mem::take(&mut self.slice);
            let (chunk, rest) = slice.split_at_mut(chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.slice.is_empty() {
            (0, Some(0))
        } else {
            let n = self.slice.len() / self.chunk_size;
            let rem = self.slice.len() % self.chunk_size;
            let count = n + (rem > 0) as usize;
            (count, Some(count))
        }
    }
}

impl<'a, T> DoubleEndedIterator for ChunksMut<'a, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.slice.is_empty() {
            None
        } else {
            let remainder = self.slice.len() % self.chunk_size;
            let chunk_size = if remainder != 0 {
                remainder
            } else {
                self.chunk_size
            };
            let slice = std::mem::take(&mut self.slice);
            let (rest, chunk) = slice.split_at_mut(slice.len() - chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }
}

impl<'a, T> ExactSizeIterator for ChunksMut<'a, T> {}

/// Iterator over chunks of exact size (last chunk excluded if not exact)
#[derive(Debug, Clone)]
pub struct ChunksExact<'a, T> {
    slice: &'a [T],
    chunk_size: usize,
}

impl<'a, T> ChunksExact<'a, T> {
    /// Creates a new `ChunksExact` iterator.
    #[inline]
    pub fn new(slice: &'a [T], chunk_size: usize) -> Self {
        assert!(chunk_size != 0, "chunk size must be non-zero");
        ChunksExact { slice, chunk_size }
    }

    /// Returns the remainder of the slice that doesn't fit into chunks.
    #[inline]
    pub fn remainder(&self) -> &'a [T] {
        let chunks = self.slice.len() / self.chunk_size;
        &self.slice[chunks * self.chunk_size..]
    }
}

impl<'a, T> Iterator for ChunksExact<'a, T> {
    type Item = &'a [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.len() < self.chunk_size {
            None
        } else {
            let (chunk, rest) = self.slice.split_at(self.chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.slice.len() / self.chunk_size;
        (n, Some(n))
    }

    #[inline]
    fn count(self) -> usize {
        self.size_hint().0
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<Self::Item> {
        let skip = n.saturating_mul(self.chunk_size);
        if skip + self.chunk_size > self.slice.len() {
            self.slice = &[];
            None
        } else {
            self.slice = &self.slice[skip..];
            self.next()
        }
    }
}

impl<'a, T> DoubleEndedIterator for ChunksExact<'a, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.slice.len() < self.chunk_size {
            None
        } else {
            let (rest, chunk) = self.slice.split_at(self.slice.len() - self.chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }
}

impl<'a, T> ExactSizeIterator for ChunksExact<'a, T> {}

/// Mutable iterator over chunks of exact size
#[derive(Debug)]
pub struct ChunksExactMut<'a, T> {
    slice: &'a mut [T],
    chunk_size: usize,
}

impl<'a, T> ChunksExactMut<'a, T> {
    /// Creates a new `ChunksExactMut` iterator.
    #[inline]
    pub fn new(slice: &'a mut [T], chunk_size: usize) -> Self {
        assert!(chunk_size != 0, "chunk size must be non-zero");
        ChunksExactMut { slice, chunk_size }
    }

    /// Returns the remainder of the slice that doesn't fit into chunks.
    #[inline]
    pub fn into_remainder(self) -> &'a mut [T] {
        let chunks = self.slice.len() / self.chunk_size;
        let slice = self.slice;
        &mut slice[chunks * self.chunk_size..]
    }
}

impl<'a, T> Iterator for ChunksExactMut<'a, T> {
    type Item = &'a mut [T];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.slice.len() < self.chunk_size {
            None
        } else {
            let slice = std::mem::take(&mut self.slice);
            let (chunk, rest) = slice.split_at_mut(self.chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.slice.len() / self.chunk_size;
        (n, Some(n))
    }
}

impl<'a, T> DoubleEndedIterator for ChunksExactMut<'a, T> {
    #[inline]
    fn next_back(&mut self) -> Option<Self::Item> {
        if self.slice.len() < self.chunk_size {
            None
        } else {
            let slice = std::mem::take(&mut self.slice);
            let (rest, chunk) = slice.split_at_mut(slice.len() - self.chunk_size);
            self.slice = rest;
            Some(chunk)
        }
    }
}

impl<'a, T> ExactSizeIterator for ChunksExactMut<'a, T> {}
