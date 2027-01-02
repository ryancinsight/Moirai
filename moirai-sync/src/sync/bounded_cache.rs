//! Lock-sharded bounded concurrent FIFO cache with atomic hit/miss/eviction counters.

use std::collections::hash_map::RandomState;
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::hash::{BuildHasher, Hash};
use std::sync::RwLock;
use std::sync::atomic::{AtomicU64, Ordering};

use moirai_utils::CacheAligned;

use super::concurrent_hash_map::SegmentPoisoned;

const DEFAULT_CACHE_SEGMENTS: usize = 16;

/// Snapshot of cache hit, miss, and eviction counts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BoundedCacheStats {
    /// Total lookups served from the cache.
    pub hits: u64,
    /// Total lookups that missed the cache.
    pub misses: u64,
    /// Total entries evicted to honor the capacity bound.
    pub evictions: u64,
}

struct SegmentInner<K, V, S> {
    map: HashMap<K, V, S>,
    order: VecDeque<K>,
    capacity: usize,
}

impl<K: Hash + Eq + Clone, V, S: BuildHasher> SegmentInner<K, V, S> {
    fn new(capacity: usize, hasher: S) -> Self {
        Self {
            map: HashMap::with_hasher(hasher),
            order: VecDeque::new(),
            capacity,
        }
    }

    fn insert_fifo(&mut self, key: K, value: V) -> (Option<V>, u64) {
        if self.capacity == 0 {
            return (None, 0);
        }
        if let Some(prev) = self.map.insert(key.clone(), value) {
            return (Some(prev), 0);
        }
        let mut evicted = 0u64;
        while self.map.len() > self.capacity {
            let Some(oldest) = self.order.pop_front() else {
                break;
            };
            if self.map.remove(&oldest).is_some() {
                evicted += 1;
            }
        }
        self.order.push_back(key);
        (None, evicted)
    }
}

type CacheSegment<K, V, S> = CacheAligned<RwLock<SegmentInner<K, V, S>>>;

/// Lock-sharded bounded FIFO cache with per-segment eviction and zero global lock.
///
/// Each segment owns both its hash map and FIFO eviction queue behind a
/// cache-line-aligned `RwLock`, eliminating the single global eviction mutex
/// when many threads miss or insert concurrently.
pub struct BoundedConcurrentCache<K, V, S = RandomState> {
    segments: Box<[CacheSegment<K, V, S>]>,
    hasher: S,
    capacity: usize,
    hits: CacheAligned<AtomicU64>,
    misses: CacheAligned<AtomicU64>,
    evictions: CacheAligned<AtomicU64>,
}

impl<K, V, S> fmt::Debug for BoundedConcurrentCache<K, V, S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BoundedConcurrentCache")
            .field("segments_count", &self.segments.len())
            .field("capacity", &self.capacity)
            .finish_non_exhaustive()
    }
}

impl<K: Hash + Eq + Clone, V> BoundedConcurrentCache<K, V> {
    /// Creates a cache bounded to `capacity` entries across the default segment count.
    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self::with_capacity_and_segments(capacity, DEFAULT_CACHE_SEGMENTS)
    }

    /// Creates a cache bounded to `capacity` entries across `num_segments`
    /// (rounded up to a power of two, at least 1, and capped so every segment
    /// holds at least one entry when `capacity > 0`).
    #[must_use]
    pub fn with_capacity_and_segments(capacity: usize, num_segments: usize) -> Self {
        let max_pow2_segments = if capacity == 0 {
            1
        } else {
            1usize << capacity.ilog2()
        };
        let requested_pow2 = num_segments
            .max(1)
            .checked_next_power_of_two()
            .unwrap_or(1usize << (usize::BITS - 1));
        let num_segments = requested_pow2.min(max_pow2_segments);
        let hasher = RandomState::new();
        let base = capacity / num_segments;
        let rem = capacity % num_segments;
        let effective_capacity = capacity;
        let segments = (0..num_segments)
            .map(|idx| {
                let seg_cap = base + usize::from(idx < rem);
                CacheAligned::new(RwLock::new(SegmentInner::new(seg_cap, hasher.clone())))
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            segments,
            hasher,
            capacity: effective_capacity,
            hits: CacheAligned::new(AtomicU64::new(0)),
            misses: CacheAligned::new(AtomicU64::new(0)),
            evictions: CacheAligned::new(AtomicU64::new(0)),
        }
    }
}

impl<K: Hash + Eq + Clone, V, S: BuildHasher> BoundedConcurrentCache<K, V, S> {
    #[inline]
    fn segment_index(&self, key: &K) -> usize {
        let hash = self.hasher.hash_one(key);
        (hash as usize) & (self.segments.len() - 1)
    }

    /// Returns the total configured entry capacity across all segments.
    #[inline]
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Returns a snapshot of atomic hit, miss, and eviction counters.
    #[inline]
    #[must_use]
    pub fn stats(&self) -> BoundedCacheStats {
        BoundedCacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
        }
    }

    /// Looks up `key`, returning a cloned value if cached.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the target segment lock is poisoned.
    pub fn get(&self, key: &K) -> Result<Option<V>, SegmentPoisoned>
    where
        V: Clone,
    {
        let idx = self.segment_index(key);
        let value = self.segments[idx]
            .read()
            .map_err(|_| SegmentPoisoned { segment: idx })?
            .map
            .get(key)
            .cloned();
        if value.is_some() {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
        Ok(value)
    }

    /// Inserts `key` -> `value`, evicting the oldest entry in that segment if full.
    ///
    /// Returns the previous value if `key` was already present.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the target segment lock is poisoned.
    pub fn insert(&self, key: K, value: V) -> Result<Option<V>, SegmentPoisoned> {
        let idx = self.segment_index(&key);
        let (prev, evicted) = self.segments[idx]
            .write()
            .map_err(|_| SegmentPoisoned { segment: idx })?
            .insert_fifo(key, value);
        if evicted > 0 {
            self.evictions.fetch_add(evicted, Ordering::Relaxed);
        }
        Ok(prev)
    }

    /// Returns the cached value for `key`, or computes and inserts it using `build`.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the target segment lock is poisoned.
    pub fn get_or_insert_with<F>(&self, key: K, build: F) -> Result<V, SegmentPoisoned>
    where
        F: FnOnce() -> V,
        V: Clone,
    {
        let idx = self.segment_index(&key);
        {
            let guard = self.segments[idx]
                .read()
                .map_err(|_| SegmentPoisoned { segment: idx })?;
            if let Some(value) = guard.map.get(&key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(value.clone());
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.segments[idx]
            .write()
            .map_err(|_| SegmentPoisoned { segment: idx })?;
        if let Some(value) = guard.map.get(&key) {
            return Ok(value.clone());
        }
        let value = build();
        let (_, evicted) = guard.insert_fifo(key, value.clone());
        if evicted > 0 {
            self.evictions.fetch_add(evicted, Ordering::Relaxed);
        }
        Ok(value)
    }

    /// Fallible counterpart to [`get_or_insert_with`](Self::get_or_insert_with).
    ///
    /// Does not cache errors returned by `build`.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if the target segment lock is poisoned, or
    /// the error `E` returned by `build`.
    pub fn try_get_or_insert_with<E, F>(
        &self,
        key: K,
        build: F,
    ) -> Result<Result<V, E>, SegmentPoisoned>
    where
        F: FnOnce() -> Result<V, E>,
        V: Clone,
    {
        let idx = self.segment_index(&key);
        {
            let guard = self.segments[idx]
                .read()
                .map_err(|_| SegmentPoisoned { segment: idx })?;
            if let Some(value) = guard.map.get(&key) {
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Ok(Ok(value.clone()));
            }
        }
        self.misses.fetch_add(1, Ordering::Relaxed);
        let mut guard = self.segments[idx]
            .write()
            .map_err(|_| SegmentPoisoned { segment: idx })?;
        if let Some(value) = guard.map.get(&key) {
            return Ok(Ok(value.clone()));
        }
        let value = match build() {
            Ok(v) => v,
            Err(err) => return Ok(Err(err)),
        };
        let (_, evicted) = guard.insert_fifo(key, value.clone());
        if evicted > 0 {
            self.evictions.fetch_add(evicted, Ordering::Relaxed);
        }
        Ok(Ok(value))
    }

    /// Removes all cached entries across every segment.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if any segment lock is poisoned.
    pub fn clear(&self) -> Result<(), SegmentPoisoned> {
        for (idx, seg) in self.segments.iter().enumerate() {
            let mut guard = seg.write().map_err(|_| SegmentPoisoned { segment: idx })?;
            guard.map.clear();
            guard.order.clear();
        }
        Ok(())
    }

    /// Returns the total number of cached entries across all segments.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if any segment lock is poisoned.
    pub fn len(&self) -> Result<usize, SegmentPoisoned> {
        let mut total = 0usize;
        for (idx, seg) in self.segments.iter().enumerate() {
            let guard = seg.read().map_err(|_| SegmentPoisoned { segment: idx })?;
            total += guard.map.len();
        }
        Ok(total)
    }

    /// Returns `true` when no segment holds any cached entry.
    ///
    /// # Errors
    ///
    /// Returns [`SegmentPoisoned`] if any segment lock is poisoned.
    pub fn is_empty(&self) -> Result<bool, SegmentPoisoned> {
        Ok(self.len()? == 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn bounded_cache_evicts_fifo_and_tracks_stats() {
        let cache = BoundedConcurrentCache::with_capacity_and_segments(2, 1);
        assert_eq!(cache.capacity(), 2);
        assert!(cache.is_empty().expect("empty"));

        assert_eq!(cache.get(&1).expect("miss"), None);
        assert_eq!(cache.insert(1, "a").expect("insert 1"), None);
        assert_eq!(cache.insert(2, "b").expect("insert 2"), None);
        assert_eq!(cache.len().expect("len 2"), 2);
        assert_eq!(cache.get(&1).expect("hit 1"), Some("a"));

        // Inserting 3 evicts oldest key 1.
        assert_eq!(cache.insert(3, "c").expect("insert 3"), None);
        assert_eq!(cache.len().expect("len 2"), 2);
        assert_eq!(cache.get(&1).expect("evicted 1"), None);
        assert_eq!(cache.get(&2).expect("hit 2"), Some("b"));
        assert_eq!(cache.get(&3).expect("hit 3"), Some("c"));

        // Fallible miss error must not populate the cache.
        let err: Result<i32, &str> = cache
            .try_get_or_insert_with(4, || Err("boom"))
            .expect("unlocked")
            .map(|_| 0);
        assert_eq!(err, Err("boom"));
        assert_eq!(cache.len().expect("still 2"), 2);

        let stats = cache.stats();
        assert_eq!(stats.hits, 3);
        assert_eq!(stats.misses, 3);
        assert_eq!(stats.evictions, 1);

        cache.clear().expect("clear");
        assert!(cache.is_empty().expect("empty after clear"));
    }

    #[test]
    fn bounded_cache_handles_concurrent_insert_and_lookup() {
        let cache = Arc::new(BoundedConcurrentCache::with_capacity_and_segments(64, 8));
        let mut handles = Vec::new();
        for t in 0..4usize {
            let cache = Arc::clone(&cache);
            handles.push(thread::spawn(move || {
                for i in 0..200usize {
                    let key = t * 1000 + i;
                    let val = cache.get_or_insert_with(key, || key * 2).expect("insert");
                    assert_eq!(val, key * 2);
                }
            }));
        }
        for h in handles {
            h.join().expect("thread finished");
        }
        assert!(cache.len().expect("len") <= 64);
        assert!(cache.stats().evictions > 0);
    }

    #[test]
    fn small_capacity_caches_never_create_zero_capacity_segments() {
        for cap in 1..=DEFAULT_CACHE_SEGMENTS {
            let cache = BoundedConcurrentCache::with_capacity(cap);
            assert_eq!(cache.capacity(), cap);
            assert!(cache.segments.len().is_power_of_two());
            assert!(cache.segments.len() <= cap);
            for key in 0..64usize {
                cache.clear().expect("clear");
                assert_eq!(cache.insert(key, key + 1).expect("insert"), None);
                assert_eq!(
                    cache.get(&key).expect("get"),
                    Some(key + 1),
                    "key {key} must be retained in empty cache of capacity {cap}"
                );
            }
            cache.clear().expect("clear before get_or_insert_with");
            for key in 0..32usize {
                cache.clear().expect("clear");
                let built = cache
                    .get_or_insert_with(key, || key * 3)
                    .expect("get_or_insert_with");
                assert_eq!(built, key * 3);
                assert_eq!(
                    cache.get(&key).expect("cached after get_or_insert_with"),
                    Some(key * 3)
                );
            }
        }
    }

    #[test]
    fn zero_capacity_and_extreme_segment_counts_do_not_panic() {
        let zero = BoundedConcurrentCache::<usize, usize>::with_capacity(0);
        assert_eq!(zero.capacity(), 0);
        assert_eq!(zero.insert(1, 10).expect("insert into zero-cap"), None);
        assert_eq!(zero.get(&1).expect("get from zero-cap"), None);
        assert!(zero.is_empty().expect("zero-cap stays empty"));

        let zero_extreme =
            BoundedConcurrentCache::<usize, usize>::with_capacity_and_segments(0, usize::MAX);
        assert_eq!(zero_extreme.capacity(), 0);
        assert!(zero_extreme.is_empty().expect("zero extreme empty"));

        let small_extreme =
            BoundedConcurrentCache::<usize, usize>::with_capacity_and_segments(4, usize::MAX);
        assert_eq!(small_extreme.capacity(), 4);
        assert!(small_extreme.segments.len().is_power_of_two());
        assert!(small_extreme.segments.len() <= 4);
        for key in 0..32usize {
            small_extreme.clear().expect("clear");
            small_extreme.insert(key, key).expect("insert");
            assert_eq!(small_extreme.get(&key).expect("get"), Some(key));
        }
    }
}
