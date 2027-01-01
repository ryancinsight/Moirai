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

struct Retained<T> {
    item: T,
    size: u64,
}

struct Shard<T> {
    // 64 bins representing power-of-two size classes. The final bin widens to
    // every size above 2^62 so the fixed layout covers the full u64 range.
    // SpinLock is cache-line aligned, preventing false sharing.
    bins: [SpinLock<VecDeque<Retained<T>>>; BIN_COUNT],
    /// Bit `b` is set while `bins[b]` holds at least one item, allowing
    /// `take_at_least` to skip empty bins in O(1) via `trailing_zeros()`.
    occupied_bins: CacheAligned<AtomicU64>,
    retained_bytes: CacheAligned<AtomicU64>,
    retained_count: CacheAligned<AtomicUsize>,
}

impl<T> Shard<T> {
    fn new() -> Self {
        Self {
            bins: std::array::from_fn(|_| SpinLock::new(VecDeque::new())),
            occupied_bins: CacheAligned::new(AtomicU64::new(0)),
            retained_bytes: CacheAligned::new(AtomicU64::new(0)),
            retained_count: CacheAligned::new(AtomicUsize::new(0)),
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
            .retained_count
            .try_update(Ordering::AcqRel, Ordering::Acquire, |count| {
                count.checked_add(1).filter(|next| *next <= max_buffers)
            })
            .is_err()
        {
            return false;
        }

        if self
            .retained_bytes
            .try_update(Ordering::AcqRel, Ordering::Acquire, |bytes| {
                bytes.checked_add(size).filter(|next| *next <= max_bytes)
            })
            .is_err()
        {
            self.retained_count.fetch_sub(1, Ordering::Release);
            return false;
        }

        true
    }

    fn release(&self, size: u64) {
        self.retained_bytes.fetch_sub(size, Ordering::Release);
        self.retained_count.fetch_sub(1, Ordering::Release);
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
            .field(
                "active_shards",
                &active_shard_count(self.max_buffers, self.max_bytes),
            )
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
        Self {
            shards: std::array::from_fn(|_| Shard::new()),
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
        thread_local! {
            // clippy 1.97.0 false positive: initialiser is already
            // `const { Cell::new(None) }`. Retire when toolchain advances
            // past the regression (ATLAS-MNEMOSYNE-CI-1).
            #[allow(clippy::missing_const_for_thread_local)]
            static THREAD_HASH: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
        }
        THREAD_HASH.with(|cell| {
            let hash = if let Some(hash) = cell.get() {
                hash
            } else {
                let thread_id = std::thread::current().id();
                let mut hasher = DefaultHasher::new();
                thread_id.hash(&mut hasher);
                let hash = hasher.finish();
                cell.set(Some(hash));
                hash
            };
            let active_shards = u64::try_from(active_shard_count(self.max_buffers, self.max_bytes))
                .expect("invariant: active shard count fits in u64");
            usize::try_from(hash % active_shards)
                .expect("invariant: reduced shard index fits in usize")
        })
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

        // Try local shard first
        let local_shard = &self.shards[local_idx];

        if local_shard.retained_count.load(Ordering::Acquire) > 0
            && local_shard.retained_bytes.load(Ordering::Acquire) >= size
        {
            let occupied = local_shard.occupied_bins.load(Ordering::Acquire);
            if (occupied & (1u64 << start_bin)) != 0 {
                let mut guard = local_shard.bins[start_bin].lock();
                if let Some(pos) = guard.iter().rposition(|retained| retained.size >= size) {
                    let retained = guard
                        .remove(pos)
                        .expect("invariant: position came from the same guarded bin");
                    if guard.is_empty() {
                        local_shard.mark_bin_empty(start_bin);
                    }
                    drop(guard);
                    local_shard.release(retained.size);
                    return Some(retained.item);
                }
            }

            // 2. Search only occupied larger bins (all elements are >= size)
            let mut larger_mask = if start_bin + 1 < BIN_COUNT {
                occupied & !((1u64 << (start_bin + 1)) - 1)
            } else {
                0
            };
            while larger_mask != 0 {
                let b = larger_mask.trailing_zeros() as usize;
                larger_mask &= larger_mask - 1;
                let mut guard = local_shard.bins[b].lock();
                if let Some(retained) = guard.pop_back() {
                    if guard.is_empty() {
                        local_shard.mark_bin_empty(b);
                    }
                    drop(guard);
                    local_shard.release(retained.size);
                    return Some(retained.item);
                }
            }
        }

        // Steal from other shards using non-blocking try_lock
        let active_shards = active_shard_count(self.max_buffers, self.max_bytes);
        for i in 1..active_shards {
            let other_idx = (local_idx + i) % active_shards;
            let other_shard = &self.shards[other_idx];

            // Fast path check: if the other shard does not have any items or does not have enough bytes, skip it.
            if other_shard.retained_count.load(Ordering::Acquire) == 0
                || other_shard.retained_bytes.load(Ordering::Acquire) < size
            {
                continue;
            }

            let occupied = other_shard.occupied_bins.load(Ordering::Acquire);
            // 1. Search start_bin of other shard
            if (occupied & (1u64 << start_bin)) != 0
                && let Some(mut guard) = other_shard.bins[start_bin].try_lock()
                && let Some(pos) = guard.iter().rposition(|retained| retained.size >= size)
            {
                let retained = guard
                    .remove(pos)
                    .expect("invariant: position came from the same guarded bin");
                if guard.is_empty() {
                    other_shard.mark_bin_empty(start_bin);
                }
                drop(guard);
                other_shard.release(retained.size);
                return Some(retained.item);
            }

            // 2. Search only occupied larger bins of other shard
            let mut larger_mask = if start_bin + 1 < BIN_COUNT {
                occupied & !((1u64 << (start_bin + 1)) - 1)
            } else {
                0
            };
            while larger_mask != 0 {
                let b = larger_mask.trailing_zeros() as usize;
                larger_mask &= larger_mask - 1;
                if let Some(mut guard) = other_shard.bins[b].try_lock()
                    && let Some(retained) = guard.pop_back()
                {
                    if guard.is_empty() {
                        other_shard.mark_bin_empty(b);
                    }
                    drop(guard);
                    other_shard.release(retained.size);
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
        let active_shards = active_shard_count(self.max_buffers, self.max_bytes);
        let active_shards_u64 =
            u64::try_from(active_shards).expect("invariant: active shard count fits in u64");
        let local_idx_u64 = u64::try_from(local_idx).expect("invariant: shard index fits in u64");
        let shard_max_buffers = self.max_buffers / active_shards
            + usize::from(local_idx < self.max_buffers % active_shards);
        let shard_max_bytes = self.max_bytes / active_shards_u64
            + u64::from(local_idx_u64 < self.max_bytes % active_shards_u64);
        let size = item.size();
        if size > shard_max_bytes || shard_max_buffers == 0 {
            return;
        }

        let local_shard = &self.shards[local_idx];
        let bin_idx = bin_index(size);

        // The target-bin guard covers reservation through publication. `clear`
        // acquires every bin guard before draining or resetting counters, so it
        // cannot publish a zero-counter state between these two mutations.
        let mut target_guard = local_shard.bins[bin_idx].lock();
        let mut remaining_evictions = local_shard.retained_count.load(Ordering::Acquire);
        loop {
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

            if remaining_evictions == 0 {
                drop(target_guard);
                drop(item);
                return;
            }

            let mut removed = None;
            // Locked bins may contain in-flight reservations. Skipping them
            // avoids a lock cycle; failure to find an evictable item rejects the
            // new item rather than exceeding either retention limit.
            for b in 0..BIN_COUNT {
                if b == bin_idx {
                    removed = target_guard.pop_front();
                    if removed.is_some() && target_guard.is_empty() {
                        local_shard.mark_bin_empty(b);
                    }
                } else if (local_shard.occupied_bins.load(Ordering::Acquire) & (1u64 << b)) != 0
                    && let Some(mut guard) = local_shard.bins[b].try_lock()
                {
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
                drop(target_guard);
                drop(item);
                return;
            };
            remaining_evictions -= 1;
            local_shard.release(removed.size);
            drop(target_guard);
            drop(removed);
            target_guard = local_shard.bins[bin_idx].lock();
        }
    }

    /// Clear all pooled resources.
    ///
    /// All bin guards remain held until the bins are drained and the counters
    /// are reset. This makes the reset a linearization point: a concurrent
    /// `recycle` or `take_at_least` either completes before the reset or starts
    /// after it, and cannot publish a resource behind zero counters.
    pub fn clear(&self) {
        let active_shards = active_shard_count(self.max_buffers, self.max_bytes);
        for (shard_idx, shard) in self.shards.iter().take(active_shards).enumerate() {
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
            shard.retained_bytes.store(0, Ordering::Release);
            shard.retained_count.store(0, Ordering::Release);

            drop(guards);
            drop(drained);
        }
    }

    #[cfg(test)]
    pub(crate) fn install_test_hook(
        &self,
        recycle_entered: std::sync::mpsc::SyncSender<()>,
        clear_started: std::sync::mpsc::SyncSender<()>,
        release: std::sync::Arc<std::sync::Barrier>,
    ) -> test_support::HookGuard {
        self.test_hook
            .install(recycle_entered, clear_started, release)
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

    struct InterleavingHook {
        recycle_entered: SyncSender<()>,
        clear_started: SyncSender<()>,
        release: Arc<Barrier>,
        target: Option<(usize, usize)>,
        clear_announced: bool,
    }

    pub(crate) struct Hook {
        state: Arc<Mutex<Option<InterleavingHook>>>,
    }

    impl Hook {
        pub(crate) fn new() -> Self {
            Self {
                state: Arc::new(Mutex::new(None)),
            }
        }

        pub(crate) fn install(
            &self,
            recycle_entered: SyncSender<()>,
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
                recycle_entered,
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
            let (entered, release) = {
                let mut hook = self
                    .state
                    .lock()
                    .expect("invariant: test hook mutex poisoned");
                let Some(hook) = hook.as_mut() else {
                    return;
                };
                if hook.target.is_some() {
                    return;
                }
                hook.target = Some((shard_idx, bin_idx));
                (hook.recycle_entered.clone(), Arc::clone(&hook.release))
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
}
