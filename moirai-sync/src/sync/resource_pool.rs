use moirai_utils::CacheAligned;
use std::collections::{VecDeque, hash_map::DefaultHasher};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use moirai_core::bytes::{ByteSize, ByteSizeError, byte_count_u64, try_byte_size};

use crate::sync::spin_lock::SpinLock;

const SHARD_COUNT: usize = 4;
const BIN_COUNT: usize = 64;

/// A resource with a queryable byte size or capacity.
pub trait SizeBounded {
    /// The size or capacity of the resource in bytes.
    ///
    /// [`ShardedResourcePool::recycle`] snapshots this value once during
    /// admission and uses that snapshot until the resource is returned.
    fn size(&self) -> u64;

    /// [`Self::size`] as a typed size.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_sync::SizeBounded;
    ///
    /// struct Buffer(Vec<u8>);
    ///
    /// impl SizeBounded for Buffer {
    ///     fn size(&self) -> u64 {
    ///         u64::try_from(self.0.len()).unwrap_or(u64::MAX)
    ///     }
    /// }
    ///
    /// assert_eq!(Buffer(vec![0; 256]).byte_size(), Ok(byte_size(256)));
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ByteSizeError::TooLarge`] when [`Self::size`] is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    fn byte_size(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.size())
    }
}

/// Helper to map an arbitrary size to its power-of-two bin index.
#[inline]
fn bin_index(size: u64) -> usize {
    if size <= 1 {
        0
    } else {
        // Subtract 1 so that exact powers of two fall into the exact bin,
        // e.g. 1024 -> 10, 1025 -> 11. The final bin also contains sizes
        // above 2^63; exact-size filtering preserves retrieval semantics.
        usize::try_from(64 - (size - 1).leading_zeros())
            .expect("invariant: bin index fits in usize")
            .min(BIN_COUNT - 1)
    }
}

#[inline]
fn active_shard_count(max_buffers: usize, max_bytes: u64) -> usize {
    let byte_limited_shards = usize::try_from(max_bytes)
        .unwrap_or(SHARD_COUNT)
        .clamp(1, SHARD_COUNT);
    max_buffers.clamp(1, SHARD_COUNT).min(byte_limited_shards)
}

#[inline]
fn pop_fitting<T>(bin: &mut VecDeque<Retained<T>>, min_size: u64) -> Option<Retained<T>> {
    if bin.back().is_some_and(|retained| retained.size >= min_size) {
        return bin.pop_back();
    }
    let pos = bin.iter().rposition(|retained| retained.size >= min_size)?;
    bin.remove(pos)
}

struct Retained<T> {
    item: T,
    size: u64,
}

struct ShardAccounting {
    retained_bytes: AtomicU64,
    retained_count: AtomicUsize,
}

struct Shard<T> {
    // 64 bins representing power-of-two size classes. The final bin widens to
    // every size above 2^62 so the fixed layout covers the full u64 range.
    // SpinLock is cache-line aligned, preventing false sharing.
    bins: [SpinLock<VecDeque<Retained<T>>>; BIN_COUNT],
    /// Precomputed per-shard capacity limits (immutable after construction).
    max_buffers: usize,
    max_bytes: u64,
    /// Bit `b` is set while `bins[b]` holds at least one item, allowing
    /// `take_at_least` to skip empty bins in O(1) via `trailing_zeros()`.
    occupied_bins: CacheAligned<AtomicU64>,
    /// Count and byte totals are always mutated together in `try_reserve` and
    /// `release`, so co-locating them on one cache line halves cross-thread
    /// RFO cache-line transfers without adding contention.
    accounting: CacheAligned<ShardAccounting>,
}

impl<T> Shard<T> {
    fn new(max_buffers: usize, max_bytes: u64) -> Self {
        Self {
            bins: std::array::from_fn(|_| SpinLock::new(VecDeque::new())),
            max_buffers,
            max_bytes,
            occupied_bins: CacheAligned::new(AtomicU64::new(0)),
            accounting: CacheAligned::new(ShardAccounting {
                retained_bytes: AtomicU64::new(0),
                retained_count: AtomicUsize::new(0),
            }),
        }
    }

    #[inline]
    fn mark_bin_non_empty(&self, bin_idx: usize) {
        self.occupied_bins
            .fetch_or(1u64 << bin_idx, Ordering::Release);
    }

    #[inline]
    fn mark_bin_empty(&self, bin_idx: usize) {
        self.occupied_bins
            .fetch_and(!(1u64 << bin_idx), Ordering::Release);
    }

    fn try_reserve(&self, size: u64, max_buffers: usize, max_bytes: u64) -> bool {
        // Each update rejects before crossing its cap. If the byte reservation
        // fails, the count rollback removes the only partial reservation.
        if self
            .accounting
            .retained_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                count.checked_add(1).filter(|next| *next <= max_buffers)
            })
            .is_err()
        {
            return false;
        }

        if self
            .accounting
            .retained_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |bytes| {
                bytes.checked_add(size).filter(|next| *next <= max_bytes)
            })
            .is_err()
        {
            self.accounting
                .retained_count
                .fetch_sub(1, Ordering::Release);
            return false;
        }

        true
    }

    fn release(&self, size: u64) {
        self.accounting
            .retained_bytes
            .fetch_sub(size, Ordering::Release);
        self.accounting
            .retained_count
            .fetch_sub(1, Ordering::Release);
    }
}

/// A sharded, binned resource pool designed for high-concurrency reuse of transient allocations.
///
/// Resources are partitioned by thread affinity across up to four active shards to minimize lock
/// contention, and internally binned into 64 power-of-two size classes. The configured limits are
/// divided exactly across the active shards. Pop operations use a non-blocking stealing fallback
/// across shards. The final size class covers the full range through [`u64::MAX`].
pub struct ShardedResourcePool<T> {
    shards: [Shard<T>; SHARD_COUNT],
    active_shards: usize,
    max_buffers: usize,
    max_bytes: u64,
    #[cfg(test)]
    test_hook: test_support::Hook,
}

impl<T> std::fmt::Debug for ShardedResourcePool<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShardedResourcePool")
            .field("max_buffers", &self.max_buffers)
            .field("max_bytes", &self.max_bytes)
            .field("active_shards", &self.active_shards)
            .finish_non_exhaustive()
    }
}

impl<T: SizeBounded> ShardedResourcePool<T> {
    /// Construct a new pool with the given capacity limits.
    ///
    /// `max_bytes` is a `u64` byte count; [`Self::with_byte_budget`] takes it
    /// as a typed [`ByteSize`].
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `ShardedResourcePool::with_byte_budget` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn new(max_buffers: usize, max_bytes: u64) -> Self {
        Self::from_bytes(max_buffers, max_bytes)
    }

    /// A pool with a raw `u64` byte budget. The checked atomic reservation
    /// keeps the exact `u64`, so a test can still reach `u64::MAX`.
    pub(crate) fn from_bytes(max_buffers: usize, max_bytes: u64) -> Self {
        let active_shards = active_shard_count(max_buffers, max_bytes);
        let active_shards_u64 =
            u64::try_from(active_shards).expect("invariant: active shard count fits in u64");
        let base_buffers = max_buffers / active_shards;
        let rem_buffers = max_buffers % active_shards;
        let base_bytes = max_bytes / active_shards_u64;
        let rem_bytes = max_bytes % active_shards_u64;
        let shards = std::array::from_fn(|idx| {
            if idx < active_shards {
                let idx_u64 = u64::try_from(idx).expect("invariant: shard index fits in u64");
                Shard::new(
                    base_buffers + usize::from(idx < rem_buffers),
                    base_bytes + u64::from(idx_u64 < rem_bytes),
                )
            } else {
                Shard::new(0, 0)
            }
        });
        Self {
            shards,
            active_shards,
            max_buffers,
            max_bytes,
            #[cfg(test)]
            test_hook: test_support::Hook::new(),
        }
    }

    /// Construct a new pool whose retained resources total at most `max_size`.
    ///
    /// A typed size holds at most [`moirai_core::bytes::MAX_BYTES`], about
    /// 2 EiB, which is the budget to pass for an effectively unbounded pool.
    ///
    /// # Errors
    ///
    /// Returns [`ByteSizeError::NotWholeBytes`] when `max_size` is not a whole
    /// number of bytes.
    pub fn with_byte_budget(max_buffers: usize, max_size: ByteSize) -> Result<Self, ByteSizeError> {
        Ok(Self::from_bytes(max_buffers, byte_count_u64(max_size)?))
    }

    /// The byte budget shared by every shard.
    ///
    /// # Errors
    ///
    /// Returns [`ByteSizeError::TooLarge`] when the pool was built with the
    /// deprecated raw `new` and a `max_bytes` above
    /// [`moirai_core::bytes::MAX_BYTES`], such as `u64::MAX`.
    pub fn byte_budget(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.max_bytes)
    }

    /// Retrieve the thread-local shard index.
    #[inline]
    fn get_shard_index(&self) -> usize {
        if self.active_shards == 1 {
            return 0;
        }
        thread_local! {
            // clippy 1.97.0 false positive: initialiser is already
            // `const { Cell::new(0) }`. Retire when toolchain advances
            // past the regression (ATLAS-MNEMOSYNE-CI-1).
            #[allow(clippy::missing_const_for_thread_local)]
            static THREAD_HASH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
        }
        let hash = THREAD_HASH.with(|cell| {
            let cached = cell.get();
            if cached != 0 {
                cached
            } else {
                let thread_id = std::thread::current().id();
                let mut hasher = DefaultHasher::new();
                thread_id.hash(&mut hasher);
                let computed = hasher.finish();
                let non_zero = if computed == 0 { 1 } else { computed };
                cell.set(non_zero);
                non_zero
            }
        });
        if self.active_shards.is_power_of_two() {
            #[allow(clippy::cast_possible_truncation)]
            {
                (hash as usize) & (self.active_shards - 1)
            }
        } else {
            let active_shards = u64::try_from(self.active_shards)
                .expect("invariant: active shard count fits in u64");
            usize::try_from(hash % active_shards)
                .expect("invariant: reduced shard index fits in usize")
        }
    }

    /// Retrieve a resource of at least `size` from the pool, or `None`.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_sync::{ShardedResourcePool, SizeBounded};
    ///
    /// struct Buffer(Vec<u8>);
    ///
    /// impl SizeBounded for Buffer {
    ///     fn size(&self) -> u64 {
    ///         u64::try_from(self.0.capacity()).unwrap_or(u64::MAX)
    ///     }
    /// }
    ///
    /// let pool = ShardedResourcePool::with_byte_budget(4, byte_size(4096))?;
    /// pool.recycle(Buffer(Vec::with_capacity(1024)));
    /// let buffer = pool.take_at_least_size(byte_size(512))?.expect("a retained buffer");
    /// assert!(buffer.0.capacity() >= 512);
    /// # Ok::<(), moirai_core::bytes::ByteSizeError>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Returns [`ByteSizeError::NotWholeBytes`] when `size` is not a whole
    /// number of bytes; the pool is unchanged.
    pub fn take_at_least_size(&self, size: ByteSize) -> Result<Option<T>, ByteSizeError> {
        Ok(self.take_at_least_bytes(byte_count_u64(size)?))
    }

    /// Retrieve a resource of size >= `size` bytes from the pool, or `None`.
    #[deprecated(
        since = "0.16.0",
        note = "use `ShardedResourcePool::take_at_least_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub fn take_at_least(&self, size: u64) -> Option<T> {
        self.take_at_least_bytes(size)
    }

    /// [`Self::take_at_least_size`] on a raw `u64` byte count.
    pub(crate) fn take_at_least_bytes(&self, size: u64) -> Option<T> {
        let local_idx = self.get_shard_index();
        let start_bin = bin_index(size);
        let candidate_filter = !0u64 << start_bin;
        let larger_filter = if start_bin + 1 < BIN_COUNT {
            !0u64 << (start_bin + 1)
        } else {
            0
        };

        // Try local shard first. Reading `occupied_bins` directly avoids two
        // extra cache-line Acquire loads (`retained_count` and `retained_bytes`)
        // on every hit and every empty-shard miss.
        let local_shard = &self.shards[local_idx];
        let local_occupied = local_shard.occupied_bins.load(Ordering::Acquire);
        if (local_occupied & candidate_filter) != 0 {
            if (local_occupied & (1u64 << start_bin)) != 0 {
                let mut guard = local_shard.bins[start_bin].lock();
                if let Some(retained) = pop_fitting(&mut guard, size) {
                    if guard.is_empty() {
                        local_shard.mark_bin_empty(start_bin);
                    }
                    #[cfg(test)]
                    self.test_hook.pause_before_release(local_idx, start_bin);
                    // Release accounting before dropping `guard` so a concurrent
                    // `clear()` (which acquires every bin lock before resetting
                    // counters to zero) cannot interleave and cause `fetch_sub`
                    // to underflow `retained_bytes` / `retained_count`.
                    local_shard.release(retained.size);
                    drop(guard);
                    return Some(retained.item);
                }
            }

            // 2. Search only occupied larger bins (all elements are >= size)
            let mut larger_mask = local_occupied & larger_filter;
            while larger_mask != 0 {
                let b = larger_mask.trailing_zeros() as usize;
                larger_mask &= larger_mask - 1;
                let mut guard = local_shard.bins[b].lock();
                if let Some(retained) = guard.pop_back() {
                    if guard.is_empty() {
                        local_shard.mark_bin_empty(b);
                    }
                    #[cfg(test)]
                    self.test_hook.pause_before_release(local_idx, b);
                    local_shard.release(retained.size);
                    drop(guard);
                    return Some(retained.item);
                }
            }
        }

        // Steal from other shards using non-blocking try_lock
        let active_shards = self.active_shards;
        for i in 1..active_shards {
            let other_idx = (local_idx + i) % active_shards;
            let other_shard = &self.shards[other_idx];

            let occupied = other_shard.occupied_bins.load(Ordering::Acquire);
            if (occupied & candidate_filter) == 0 {
                continue;
            }

            // 1. Search start_bin of other shard
            if (occupied & (1u64 << start_bin)) != 0
                && let Some(mut guard) = other_shard.bins[start_bin].try_lock()
                && let Some(retained) = pop_fitting(&mut guard, size)
            {
                if guard.is_empty() {
                    other_shard.mark_bin_empty(start_bin);
                }
                #[cfg(test)]
                self.test_hook.pause_before_release(other_idx, start_bin);
                other_shard.release(retained.size);
                drop(guard);
                return Some(retained.item);
            }

            // 2. Search only occupied larger bins of other shard
            let mut larger_mask = occupied & larger_filter;
            while larger_mask != 0 {
                let b = larger_mask.trailing_zeros() as usize;
                larger_mask &= larger_mask - 1;
                if let Some(mut guard) = other_shard.bins[b].try_lock()
                    && let Some(retained) = guard.pop_back()
                {
                    if guard.is_empty() {
                        other_shard.mark_bin_empty(b);
                    }
                    #[cfg(test)]
                    self.test_hook.pause_before_release(other_idx, b);
                    other_shard.release(retained.size);
                    drop(guard);
                    return Some(retained.item);
                }
            }
        }

        None
    }

    /// Recycle a resource back into the pool.
    pub fn recycle(&self, item: T) {
        self.recycle_in_shard(item, self.get_shard_index());
    }

    fn recycle_in_shard(&self, item: T, local_idx: usize) {
        let local_shard = &self.shards[local_idx];
        let shard_max_buffers = local_shard.max_buffers;
        let shard_max_bytes = local_shard.max_bytes;
        let size = item.size();
        if size > shard_max_bytes || shard_max_buffers == 0 {
            return;
        }

        let bin_idx = bin_index(size);

        // The target-bin guard covers reservation through publication. `clear`
        // acquires every bin guard before draining or resetting counters, so it
        // cannot publish a zero-counter state between these two mutations.
        let mut target_guard = local_shard.bins[bin_idx].lock();
        if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
            #[cfg(test)]
            self.test_hook.pause_after_reservation(local_idx, bin_idx);

            let was_empty = target_guard.is_empty();
            target_guard.push_back(Retained { item, size });
            if was_empty {
                local_shard.mark_bin_non_empty(bin_idx);
            }
            drop(target_guard);
            return;
        }

        // Cold eviction path: only load the eviction bound when reservation fails.
        #[cfg(test)]
        self.test_hook
            .pause_after_failed_reservation(local_idx, bin_idx);
        let mut remaining_evictions = local_shard
            .accounting
            .retained_count
            .load(Ordering::Acquire);
        loop {
            if remaining_evictions == 0 {
                // Concurrent takers may have drained the shard between our
                // failed reservation and the `retained_count` load; retry once
                // before discarding `item` into an empty pool.
                if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
                    #[cfg(test)]
                    self.test_hook.pause_after_reservation(local_idx, bin_idx);

                    let was_empty = target_guard.is_empty();
                    target_guard.push_back(Retained { item, size });
                    if was_empty {
                        local_shard.mark_bin_non_empty(bin_idx);
                    }
                    drop(target_guard);
                    return;
                }
                drop(target_guard);
                drop(item);
                return;
            }

            let mut removed = None;
            // Locked bins may contain in-flight reservations. Skipping them
            // avoids a lock cycle; failure to find an evictable item rejects the
            // new item rather than exceeding either retention limit.
            let mut candidate_bins =
                local_shard.occupied_bins.load(Ordering::Acquire) | (1u64 << bin_idx);
            while candidate_bins != 0 {
                let b = candidate_bins.trailing_zeros() as usize;
                candidate_bins &= candidate_bins - 1;
                if b == bin_idx {
                    removed = target_guard.pop_front();
                    if removed.is_some() && target_guard.is_empty() {
                        local_shard.mark_bin_empty(b);
                    }
                } else if let Some(mut guard) = local_shard.bins[b].try_lock() {
                    removed = guard.pop_front();
                    if removed.is_some() && guard.is_empty() {
                        local_shard.mark_bin_empty(b);
                    }
                }
                if removed.is_some() {
                    break;
                }
            }

            let Some(removed) = removed else {
                // All candidate bins may have been drained concurrently; retry
                // reservation once before discarding `item`.
                if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
                    #[cfg(test)]
                    self.test_hook.pause_after_reservation(local_idx, bin_idx);

                    let was_empty = target_guard.is_empty();
                    target_guard.push_back(Retained { item, size });
                    if was_empty {
                        local_shard.mark_bin_non_empty(bin_idx);
                    }
                    drop(target_guard);
                    return;
                }
                drop(target_guard);
                drop(item);
                return;
            };
            remaining_evictions -= 1;
            local_shard.release(removed.size);
            drop(target_guard);
            drop(removed);
            target_guard = local_shard.bins[bin_idx].lock();
            if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
                #[cfg(test)]
                self.test_hook.pause_after_reservation(local_idx, bin_idx);

                let was_empty = target_guard.is_empty();
                target_guard.push_back(Retained { item, size });
                if was_empty {
                    local_shard.mark_bin_non_empty(bin_idx);
                }
                drop(target_guard);
                return;
            }
        }
    }

    /// Clear all pooled resources.
    ///
    /// All bin guards remain held until the bins are drained and the counters
    /// are reset. This makes the reset a linearization point: a concurrent
    /// `recycle` or `take_at_least` either completes before the reset or starts
    /// after it, and cannot publish a resource behind zero counters.
    pub fn clear(&self) {
        for (shard_idx, shard) in self.shards.iter().take(self.active_shards).enumerate() {
            #[cfg(not(test))]
            let _ = shard_idx;
            let mut drained: [Option<VecDeque<Retained<T>>>; BIN_COUNT] =
                std::array::from_fn(|_| None);
            let mut guards: [Option<_>; BIN_COUNT] = std::array::from_fn(|_| None);
            for (bin_idx, bin) in shard.bins.iter().enumerate() {
                #[cfg(test)]
                self.test_hook.announce_clear(shard_idx, bin_idx);
                guards[bin_idx] = Some(bin.lock());
            }

            for (bin_idx, guard) in guards.iter_mut().flatten().enumerate() {
                drained[bin_idx] = Some(std::mem::take(&mut **guard));
            }
            shard.occupied_bins.store(0, Ordering::Release);
            shard.accounting.retained_bytes.store(0, Ordering::Release);
            shard.accounting.retained_count.store(0, Ordering::Release);

            drop(guards);
            drop(drained);
        }
    }

    /// Returns the approximate total retained bytes across all active shards.
    #[inline]
    #[must_use]
    pub fn retained_bytes(&self) -> u64 {
        self.shards
            .iter()
            .take(self.active_shards)
            .map(|s| s.accounting.retained_bytes.load(Ordering::Acquire))
            .fold(0u64, u64::saturating_add)
    }

    /// Returns the approximate total retained item count across all active shards.
    #[inline]
    #[must_use]
    pub fn retained_count(&self) -> usize {
        self.shards
            .iter()
            .take(self.active_shards)
            .map(|s| s.accounting.retained_count.load(Ordering::Acquire))
            .fold(0usize, usize::saturating_add)
    }

    /// Returns `true` when no active shard currently retains any item.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.retained_count() == 0
    }

    /// Retrieves a pooled item whose size lies in `min_size..=max_size`,
    /// capping the bitmask scan at `max_size`'s bin to bound over-allocation.
    pub fn take_in_range(&self, min_size: u64, max_size: u64) -> Option<T> {
        if min_size > max_size {
            return None;
        }
        let local_idx = self.get_shard_index();
        let start_bin = bin_index(min_size);
        let end_bin = bin_index(max_size);
        let low_mask = !0u64 << start_bin;
        let high_mask = if end_bin + 1 < BIN_COUNT {
            (1u64 << (end_bin + 1)) - 1
        } else {
            !0u64
        };
        let range_mask = low_mask & high_mask;

        let try_shard = |shard_idx: usize, non_blocking: bool| -> Option<T> {
            let shard = &self.shards[shard_idx];
            let mut mask = shard.occupied_bins.load(Ordering::Acquire) & range_mask;
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let mut guard = if non_blocking {
                    let Some(guard) = shard.bins[b].try_lock() else {
                        continue;
                    };
                    guard
                } else {
                    shard.bins[b].lock()
                };
                if let Some(pos) = guard
                    .iter()
                    .rposition(|r| r.size >= min_size && r.size <= max_size)
                    && let Some(retained) = guard.remove(pos)
                {
                    if guard.is_empty() {
                        shard.mark_bin_empty(b);
                    }
                    #[cfg(test)]
                    self.test_hook.pause_before_release(shard_idx, b);
                    // Release accounting while holding the bin guard so a concurrent
                    // `clear()` cannot reset counters before `fetch_sub`.
                    shard.release(retained.size);
                    drop(guard);
                    return Some(retained.item);
                }
            }
            None
        };

        if let Some(item) = try_shard(local_idx, false) {
            return Some(item);
        }
        let active_shards = self.active_shards;
        for i in 1..active_shards {
            let other_idx = (local_idx + i) % active_shards;
            if let Some(item) = try_shard(other_idx, true) {
                return Some(item);
            }
        }
        None
    }

    /// Typed [`ByteSize`] counterpart to [`take_in_range`](Self::take_in_range).
    ///
    /// # Errors
    ///
    /// Returns [`ByteSizeError::NotWholeBytes`] if either bound is not a whole
    /// number of bytes.
    pub fn take_in_size_range(
        &self,
        min_size: ByteSize,
        max_size: ByteSize,
    ) -> Result<Option<T>, ByteSizeError> {
        Ok(self.take_in_range(byte_count_u64(min_size)?, byte_count_u64(max_size)?))
    }

    /// Recycles `item` and passes any evicted or rejected items to `on_evict`
    /// outside all bin locks, enabling callers (e.g., GPU pools) to invalidate
    /// secondary caches before dropping evicted handles.
    pub fn recycle_with_evictions(&self, item: T, mut on_evict: impl FnMut(T)) {
        let local_idx = self.get_shard_index();
        let local_shard = &self.shards[local_idx];
        let shard_max_buffers = local_shard.max_buffers;
        let shard_max_bytes = local_shard.max_bytes;
        let size = item.size();
        if size > shard_max_bytes || shard_max_buffers == 0 {
            on_evict(item);
            return;
        }
        let bin_idx = bin_index(size);
        let mut target_guard = local_shard.bins[bin_idx].lock();
        if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
            let was_empty = target_guard.is_empty();
            target_guard.push_back(Retained { item, size });
            if was_empty {
                local_shard.mark_bin_non_empty(bin_idx);
            }
            return;
        }
        let mut remaining_evictions = local_shard
            .accounting
            .retained_count
            .load(Ordering::Acquire);
        loop {
            if remaining_evictions == 0 {
                if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
                    let was_empty = target_guard.is_empty();
                    target_guard.push_back(Retained { item, size });
                    if was_empty {
                        local_shard.mark_bin_non_empty(bin_idx);
                    }
                    return;
                }
                drop(target_guard);
                on_evict(item);
                return;
            }
            let mut removed = None;
            let mut candidate_bins =
                local_shard.occupied_bins.load(Ordering::Acquire) | (1u64 << bin_idx);
            while candidate_bins != 0 {
                let b = candidate_bins.trailing_zeros() as usize;
                candidate_bins &= candidate_bins - 1;
                if b == bin_idx {
                    removed = target_guard.pop_front();
                    if removed.is_some() && target_guard.is_empty() {
                        local_shard.mark_bin_empty(b);
                    }
                } else if let Some(mut guard) = local_shard.bins[b].try_lock() {
                    removed = guard.pop_front();
                    if removed.is_some() && guard.is_empty() {
                        local_shard.mark_bin_empty(b);
                    }
                }
                if removed.is_some() {
                    break;
                }
            }
            let Some(removed) = removed else {
                if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
                    let was_empty = target_guard.is_empty();
                    target_guard.push_back(Retained { item, size });
                    if was_empty {
                        local_shard.mark_bin_non_empty(bin_idx);
                    }
                    return;
                }
                drop(target_guard);
                on_evict(item);
                return;
            };
            remaining_evictions -= 1;
            local_shard.release(removed.size);
            drop(target_guard);
            on_evict(removed.item);
            target_guard = local_shard.bins[bin_idx].lock();
            if local_shard.try_reserve(size, shard_max_buffers, shard_max_bytes) {
                let was_empty = target_guard.is_empty();
                target_guard.push_back(Retained { item, size });
                if was_empty {
                    local_shard.mark_bin_non_empty(bin_idx);
                }
                return;
            }
        }
    }

    /// Drains and returns all retained items across every active shard,
    /// releasing all bin locks before returning the collected vector.
    pub fn drain(&self) -> Vec<T> {
        let mut out = Vec::new();
        for shard in self.shards.iter().take(self.active_shards) {
            let mut drained: [Option<VecDeque<Retained<T>>>; BIN_COUNT] =
                std::array::from_fn(|_| None);
            let mut guards: [Option<_>; BIN_COUNT] = std::array::from_fn(|_| None);
            for (bin_idx, bin) in shard.bins.iter().enumerate() {
                guards[bin_idx] = Some(bin.lock());
            }
            for (bin_idx, guard) in guards.iter_mut().flatten().enumerate() {
                drained[bin_idx] = Some(std::mem::take(&mut **guard));
            }
            shard.occupied_bins.store(0, Ordering::Release);
            shard.accounting.retained_bytes.store(0, Ordering::Release);
            shard.accounting.retained_count.store(0, Ordering::Release);
            drop(guards);
            for queue in drained.into_iter().flatten() {
                out.extend(queue.into_iter().map(|r| r.item));
            }
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn install_test_hook(
        &self,
        recycle_entered: std::sync::mpsc::SyncSender<()>,
        clear_started: std::sync::mpsc::SyncSender<()>,
        release: std::sync::Arc<std::sync::Barrier>,
    ) -> test_support::HookGuard {
        self.test_hook.install(
            test_support::HookPoint::AfterReservation,
            recycle_entered,
            clear_started,
            release,
        )
    }

    #[cfg(test)]
    pub(crate) fn install_take_test_hook(
        &self,
        take_entered: std::sync::mpsc::SyncSender<()>,
        clear_started: std::sync::mpsc::SyncSender<()>,
        release: std::sync::Arc<std::sync::Barrier>,
    ) -> test_support::HookGuard {
        self.test_hook.install(
            test_support::HookPoint::BeforeRelease,
            take_entered,
            clear_started,
            release,
        )
    }

    #[cfg(test)]
    pub(crate) fn install_failed_reservation_hook(
        &self,
        failed_entered: std::sync::mpsc::SyncSender<()>,
        release: std::sync::Arc<std::sync::Barrier>,
    ) -> test_support::FailedReservationGuard {
        self.test_hook
            .install_failed_reservation(failed_entered, release)
    }

    #[cfg(test)]
    pub(crate) fn recycle_on_shard(&self, item: T, shard_idx: usize) {
        assert!(
            shard_idx < active_shard_count(self.max_buffers, self.max_bytes),
            "invariant: test shard is active"
        );
        self.recycle_in_shard(item, shard_idx);
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::sync::{Arc, Barrier, Mutex, mpsc::SyncSender};

    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) enum HookPoint {
        AfterReservation,
        BeforeRelease,
    }

    struct InterleavingHook {
        point: HookPoint,
        entered: SyncSender<()>,
        clear_started: SyncSender<()>,
        release: Arc<Barrier>,
        target: Option<(usize, usize)>,
        clear_announced: bool,
    }

    struct FailedReservationHook {
        failed_entered: SyncSender<()>,
        release: Arc<Barrier>,
        fired: bool,
    }

    pub(crate) struct Hook {
        state: Arc<Mutex<Option<InterleavingHook>>>,
        failed_reservation: Arc<Mutex<Option<FailedReservationHook>>>,
    }

    impl Hook {
        pub(crate) fn new() -> Self {
            Self {
                state: Arc::new(Mutex::new(None)),
                failed_reservation: Arc::new(Mutex::new(None)),
            }
        }

        pub(crate) fn install_failed_reservation(
            &self,
            failed_entered: SyncSender<()>,
            release: Arc<Barrier>,
        ) -> FailedReservationGuard {
            let mut hook = self
                .failed_reservation
                .lock()
                .expect("invariant: test hook mutex poisoned");
            assert!(
                hook.is_none(),
                "invariant: only one failed-reservation hook is active"
            );
            *hook = Some(FailedReservationHook {
                failed_entered,
                release,
                fired: false,
            });
            FailedReservationGuard {
                state: Arc::clone(&self.failed_reservation),
            }
        }

        pub(crate) fn pause_after_failed_reservation(&self, _shard_idx: usize, _bin_idx: usize) {
            let (entered, release) = {
                let mut hook = self
                    .failed_reservation
                    .lock()
                    .expect("invariant: test hook mutex poisoned");
                let Some(hook) = hook.as_mut() else {
                    return;
                };
                if hook.fired {
                    return;
                }
                hook.fired = true;
                (hook.failed_entered.clone(), Arc::clone(&hook.release))
            };

            entered
                .send(())
                .expect("invariant: failed-reservation test receiver remains active");
            release.wait();
        }

        pub(crate) fn install(
            &self,
            point: HookPoint,
            entered: SyncSender<()>,
            clear_started: SyncSender<()>,
            release: Arc<Barrier>,
        ) -> HookGuard {
            let mut hook = self
                .state
                .lock()
                .expect("invariant: test hook mutex poisoned");
            assert!(
                hook.is_none(),
                "invariant: only one interleaving hook is active"
            );
            *hook = Some(InterleavingHook {
                point,
                entered,
                clear_started,
                release,
                target: None,
                clear_announced: false,
            });
            HookGuard {
                state: Arc::clone(&self.state),
            }
        }

        pub(crate) fn pause_after_reservation(&self, shard_idx: usize, bin_idx: usize) {
            self.pause_at(HookPoint::AfterReservation, shard_idx, bin_idx);
        }

        pub(crate) fn pause_before_release(&self, shard_idx: usize, bin_idx: usize) {
            self.pause_at(HookPoint::BeforeRelease, shard_idx, bin_idx);
        }

        fn pause_at(&self, point: HookPoint, shard_idx: usize, bin_idx: usize) {
            let (entered, release) = {
                let mut hook = self
                    .state
                    .lock()
                    .expect("invariant: test hook mutex poisoned");
                let Some(hook) = hook.as_mut() else {
                    return;
                };
                if hook.point != point || hook.target.is_some() {
                    return;
                }
                hook.target = Some((shard_idx, bin_idx));
                (hook.entered.clone(), Arc::clone(&hook.release))
            };

            entered
                .send(())
                .expect("invariant: interleaving test receiver remains active");
            release.wait();
        }

        pub(crate) fn announce_clear(&self, shard_idx: usize, bin_idx: usize) {
            let started = {
                let mut hook = self
                    .state
                    .lock()
                    .expect("invariant: test hook mutex poisoned");
                let Some(hook) = hook.as_mut() else {
                    return;
                };
                if hook.target == Some((shard_idx, bin_idx)) && !hook.clear_announced {
                    hook.clear_announced = true;
                    Some(hook.clear_started.clone())
                } else {
                    None
                }
            };

            if let Some(started) = started {
                started
                    .send(())
                    .expect("invariant: interleaving test receiver remains active");
            }
        }
    }

    pub(crate) struct HookGuard {
        state: Arc<Mutex<Option<InterleavingHook>>>,
    }

    impl Drop for HookGuard {
        fn drop(&mut self) {
            self.state
                .lock()
                .expect("invariant: test hook mutex poisoned")
                .take();
        }
    }

    pub(crate) struct FailedReservationGuard {
        state: Arc<Mutex<Option<FailedReservationHook>>>,
    }

    impl Drop for FailedReservationGuard {
        fn drop(&mut self) {
            self.state
                .lock()
                .expect("invariant: test hook mutex poisoned")
                .take();
        }
    }
}

#[cfg(test)]
mod bidi_tests {
    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    struct Item {
        id: usize,
        size: u64,
    }

    impl SizeBounded for Item {
        fn size(&self) -> u64 {
            self.size
        }
    }

    #[test]
    fn telemetry_range_evictions_and_drain() {
        let pool = ShardedResourcePool::from_bytes(2, 4096);
        assert!(pool.is_empty());
        assert_eq!(pool.retained_count(), 0);
        assert_eq!(pool.retained_bytes(), 0);

        pool.recycle_on_shard(Item { id: 1, size: 128 }, 0);
        pool.recycle_on_shard(Item { id: 2, size: 2048 }, 1);
        assert_eq!(pool.retained_count(), 2);
        assert_eq!(pool.retained_bytes(), 2176);

        // Oversized item must not satisfy narrow range request.
        assert_eq!(pool.take_in_range(256, 1024), None);
        assert_eq!(pool.take_in_range(1024, 256), None);
        assert_eq!(pool.take_in_range(64, 256), Some(Item { id: 1, size: 128 }));
        assert_eq!(pool.retained_count(), 1);
        assert_eq!(pool.retained_bytes(), 2048);

        // Fill shard and observe eviction callback.
        let single_shard = ShardedResourcePool::from_bytes(1, 1024);
        let mut evicted = Vec::new();
        single_shard.recycle_with_evictions(Item { id: 10, size: 256 }, |x| evicted.push(x.id));
        assert!(evicted.is_empty());
        single_shard.recycle_with_evictions(Item { id: 11, size: 256 }, |x| evicted.push(x.id));
        assert_eq!(evicted, vec![10]);

        let drained = single_shard.drain();
        assert_eq!(drained, vec![Item { id: 11, size: 256 }]);
        assert!(single_shard.is_empty());
        assert_eq!(single_shard.retained_bytes(), 0);
    }

    #[test]
    fn take_in_range_skips_contended_remote_bin_and_scans_remaining_bins() {
        let pool = ShardedResourcePool::from_bytes(8, 8192);
        assert!(pool.active_shards >= 2);
        let local_idx = pool.get_shard_index();
        let remote_idx = (local_idx + 1) % pool.active_shards;

        // Populate two distinct bins on a remote shard within the requested range.
        pool.recycle_on_shard(Item { id: 1, size: 128 }, remote_idx);
        pool.recycle_on_shard(Item { id: 2, size: 256 }, remote_idx);
        assert_eq!(pool.retained_count(), 2);
        assert_eq!(pool.retained_bytes(), 384);

        // Hold the lower occupied bin's lock so `try_lock` fails on that bin.
        let contended_bin = bin_index(128);
        let contended_guard = pool.shards[remote_idx].bins[contended_bin].lock();

        // `take_in_range` must skip the contended bin and steal the uncontended
        // 256-byte item from the next occupied bin on the same remote shard.
        let stolen = pool.take_in_range(64, 512);
        assert_eq!(stolen, Some(Item { id: 2, size: 256 }));
        assert_eq!(pool.retained_count(), 1);
        assert_eq!(pool.retained_bytes(), 128);

        drop(contended_guard);
        assert_eq!(pool.take_in_range(64, 512), Some(Item { id: 1, size: 128 }));
        assert_eq!(pool.retained_count(), 0);
        assert_eq!(pool.retained_bytes(), 0);
    }
}
