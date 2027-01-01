use std::collections::{HashMap, hash_map::Entry, hash_map::RandomState};
use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::sync::RwLock;

use moirai_utils::CacheAligned;

/// Default concurrent map segment count for optimal performance
const DEFAULT_CONCURRENT_MAP_SEGMENTS: usize = 16;

/// Error returned when a segment's `RwLock` was poisoned by a panicked writer.
///
/// Carries the index of the poisoned segment so diagnostics can name the
/// offending shard. This is a genuine contract failure (a writer panicked
/// while holding the segment lock), so it is surfaced as a typed error
/// rather than recovered silently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SegmentPoisoned {
    /// Index of the poisoned segment.
    pub segment: usize,
}

impl fmt::Display for SegmentPoisoned {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "concurrent map segment {} poisoned by a panicked writer",
            self.segment
        )
    }
}

impl std::error::Error for SegmentPoisoned {}

type MapSegment<K, V, S> = CacheAligned<RwLock<HashMap<K, V, S>>>;

/// Concurrent hash map with segment-based locking for scalability.
/// This provides better scalability than a single mutex-protected HashMap.
pub struct ConcurrentHashMap<K, V, S = RandomState> {
    pub(crate) segments: Box<[MapSegment<K, V, S>]>,
    pub(crate) hasher: S,
}

impl<K, V, S> fmt::Debug for ConcurrentHashMap<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ConcurrentHashMap")
            .field("segments_count", &self.segments.len())
            .finish_non_exhaustive()
    }
}

impl<K: Hash + Eq, V> ConcurrentHashMap<K, V> {
    /// Create a new concurrent hash map with default hasher.
    pub fn new() -> Self {
        Self::with_segments(DEFAULT_CONCURRENT_MAP_SEGMENTS)
    }

    /// Create with a specific number of segments (must be power of 2).
    pub fn with_segments(num_segments: usize) -> Self {
        let num_segments = num_segments.next_power_of_two();

        let segments = (0..num_segments)
            .map(|_| CacheAligned::new(RwLock::new(HashMap::new())))
            .collect::<Vec<_>>()
            .into_boxed_slice();

        Self {
            segments,
            hasher: RandomState::new(),
        }
    }
}

impl<K: Hash + Eq, V> Default for ConcurrentHashMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Hash + Eq, V, S: BuildHasher> ConcurrentHashMap<K, V, S> {
    /// Get the segment index for a key.
    pub(crate) fn segment_index(&self, key: &K) -> usize {
        let hash = self.hasher.hash_one(key);
        // Use bitmask for even distribution across power-of-2 segments
        (hash as usize) & (self.segments.len() - 1)
    }

    /// Insert a key-value pair.
    ///
    /// Returns the previous value if the key existed, or None if it was a new key.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the segment lock was poisoned by a
    /// panicked writer.
    pub fn insert(&self, key: K, value: V) -> Result<Option<V>, SegmentPoisoned> {
        let idx = self.segment_index(&key);
        Ok(self.segments[idx]
            .write()
            .map_err(|_| SegmentPoisoned { segment: idx })?
            .insert(key, value))
    }

    /// Get a value by key, or insert it if it is not present.
    ///
    /// Executes atomically under the segment's write lock, ensuring that the
    /// `default` closure runs exactly once on a cache miss and no concurrent insert
    /// can overwrite it.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the segment lock was poisoned by a
    /// panicked writer.
    pub fn get_or_insert_with<F>(&self, key: K, default: F) -> Result<V, SegmentPoisoned>
    where
        F: FnOnce() -> V,
        V: Clone,
    {
        let idx = self.segment_index(&key);
        // Phase 1: Fast-path with read lock
        {
            let shard = self.segments[idx]
                .read()
                .map_err(|_| SegmentPoisoned { segment: idx })?;
            if let Some(value) = shard.get(&key) {
                return Ok(value.clone());
            }
        }

        // Phase 2: Slow-path with write lock (single bucket probe via Entry)
        let mut shard = self.segments[idx]
            .write()
            .map_err(|_| SegmentPoisoned { segment: idx })?;
        match shard.entry(key) {
            Entry::Occupied(entry) => Ok(entry.get().clone()),
            Entry::Vacant(entry) => {
                let value = default();
                entry.insert(value.clone());
                Ok(value)
            }
        }
    }

    /// Get a value by key.
    ///
    /// Returns the cloned value if found, or None if not found.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the segment lock was poisoned by a
    /// panicked writer.
    pub fn get(&self, key: &K) -> Result<Option<V>, SegmentPoisoned>
    where
        V: Clone,
    {
        let idx = self.segment_index(key);
        Ok(self.segments[idx]
            .read()
            .map_err(|_| SegmentPoisoned { segment: idx })?
            .get(key)
            .cloned())
    }

    /// Remove a key-value pair.
    ///
    /// Returns the removed value if the key existed, or None if it didn't exist.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the segment lock was poisoned by a
    /// panicked writer.
    pub fn remove(&self, key: &K) -> Result<Option<V>, SegmentPoisoned> {
        let idx = self.segment_index(key);
        Ok(self.segments[idx]
            .write()
            .map_err(|_| SegmentPoisoned { segment: idx })?
            .remove(key))
    }

    /// Check if a key exists.
    ///
    /// Returns true if the key exists, false otherwise.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the segment lock was poisoned by a
    /// panicked writer.
    pub fn contains_key(&self, key: &K) -> Result<bool, SegmentPoisoned> {
        let idx = self.segment_index(key);
        Ok(self.segments[idx]
            .read()
            .map_err(|_| SegmentPoisoned { segment: idx })?
            .contains_key(key))
    }

    /// Removes all entries across every segment.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if any segment lock was poisoned.
    pub fn clear(&self) -> Result<(), SegmentPoisoned> {
        for (idx, seg) in self.segments.iter().enumerate() {
            seg.write()
                .map_err(|_| SegmentPoisoned { segment: idx })?
                .clear();
        }
        Ok(())
    }

    /// Returns the total entry count summed across all segments.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if any segment lock was poisoned.
    pub fn len(&self) -> Result<usize, SegmentPoisoned> {
        let mut total = 0usize;
        for (idx, seg) in self.segments.iter().enumerate() {
            total += seg
                .read()
                .map_err(|_| SegmentPoisoned { segment: idx })?
                .len();
        }
        Ok(total)
    }

    /// Returns `true` when every segment is empty.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if any segment lock was poisoned.
    pub fn is_empty(&self) -> Result<bool, SegmentPoisoned> {
        Ok(self.len()? == 0)
    }

    /// Retains only entries matching `f` across every segment.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if any segment lock was poisoned.
    pub fn retain(&self, mut f: impl FnMut(&K, &mut V) -> bool) -> Result<(), SegmentPoisoned> {
        for (idx, seg) in self.segments.iter().enumerate() {
            seg.write()
                .map_err(|_| SegmentPoisoned { segment: idx })?
                .retain(&mut f);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::ConcurrentHashMap;

    #[test]
    fn len_is_empty_retain_and_clear() {
        let map = ConcurrentHashMap::new();
        assert!(map.is_empty().expect("empty"));
        assert_eq!(map.len().expect("len 0"), 0);
        for i in 0..32usize {
            map.insert(i, i * 10).expect("insert");
        }
        assert_eq!(map.len().expect("len 32"), 32);
        assert!(!map.is_empty().expect("not empty"));
        map.retain(|k, v| {
            *v += 1;
            k % 2 == 0
        })
        .expect("retain");
        assert_eq!(map.len().expect("len 16"), 16);
        assert_eq!(map.get(&2).expect("get 2"), Some(21));
        assert_eq!(map.get(&3).expect("get 3"), None);
        map.clear().expect("clear");
        assert!(map.is_empty().expect("empty after clear"));
    }
}
