//! Bounded idle-resource storage for HTTP connection reuse.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Mutex, MutexGuard};
use std::time::{Duration, Instant};

struct Pooled<T> {
    value: T,
    idle_since: Instant,
}

// Recycle at most one small backing allocation across origins.
const MAX_RECYCLED_BUCKET_CAPACITY: usize = 4;

struct PoolState<K, T> {
    entries: HashMap<K, Vec<Pooled<T>>>,
    spare: Vec<Pooled<T>>,
    total: usize,
}

/// Per-origin LIFO pool with per-origin and global caps plus expiry sweeping.
pub(super) struct IdlePool<K, T> {
    state: Mutex<PoolState<K, T>>,
}

impl<K, T> Default for IdlePool<K, T> {
    fn default() -> Self {
        Self {
            state: Mutex::new(PoolState {
                entries: HashMap::new(),
                spare: Vec::new(),
                total: 0,
            }),
        }
    }
}

impl<K, T> IdlePool<K, T>
where
    K: Eq + Hash,
{
    /// Return the newest resource whose idle age remains below `max_idle`.
    pub(super) fn take(&self, key: &K, max_idle: Duration) -> Option<T> {
        let now = Instant::now();
        let mut expired = Vec::new();
        let selected = {
            let mut state = self.lock_state();
            let bucket = state.entries.get_mut(key)?;
            let mut removed = 0usize;
            let selected = loop {
                let Some(pooled) = bucket.pop() else {
                    break None;
                };
                removed = removed.saturating_add(1);
                if now.saturating_duration_since(pooled.idle_since) < max_idle {
                    break Some(pooled.value);
                }
                expired.push(pooled.value);
            };
            let is_empty = bucket.is_empty();
            state.total = state.total.saturating_sub(removed);
            if is_empty
                && let Some(empty) = state.entries.remove(key)
                && state.spare.capacity() == 0
                && empty.capacity() <= MAX_RECYCLED_BUCKET_CAPACITY
            {
                state.spare = empty;
            }
            selected
        };
        drop(expired);
        selected
    }

    /// Retain `value` within both `max_per_key` and `max_total`.
    ///
    /// When the pool is approaching or at `max_total`, expired entries across
    /// all origins are swept and empty buckets are removed. If the pool is
    /// still at `max_total`, the oldest idle entry is evicted. Any evicted or
    /// expired values are dropped outside the pool lock.
    pub(super) fn put(
        &self,
        key: K,
        value: T,
        max_per_key: usize,
        max_total: usize,
        max_idle: Duration,
    ) {
        if max_per_key == 0 || max_total == 0 {
            return;
        }
        let now = Instant::now();
        let mut evicted = Vec::new();
        {
            let mut state = self.lock_state();
            let sweep_threshold = max_total.saturating_sub(max_total / 4);
            if state.total >= sweep_threshold {
                sweep_expired(&mut state, now, max_idle, &mut evicted);
            }
            if state
                .entries
                .get(&key)
                .is_some_and(|bucket| bucket.len() >= max_per_key)
            {
                drop(state);
                drop(evicted);
                return;
            }
            if state.total >= max_total {
                evict_oldest(&mut state, &mut evicted);
            }
            let PoolState {
                entries,
                spare,
                total,
            } = &mut *state;
            let bucket = entries.entry(key).or_insert_with(|| std::mem::take(spare));
            bucket.push(Pooled {
                value,
                idle_since: now,
            });
            *total = total.saturating_add(1);
        }
        drop(evicted);
    }

    fn lock_state(&self) -> MutexGuard<'_, PoolState<K, T>> {
        self.state
            .lock()
            // A panic cannot invalidate HashMap or Vec structural invariants;
            // retain the bounded pool instead of making every later request panic.
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

fn sweep_expired<K, T>(
    state: &mut PoolState<K, T>,
    now: Instant,
    max_idle: Duration,
    evicted: &mut Vec<T>,
) {
    let mut total = state.total;
    state.entries.retain(|_, bucket| {
        let mut removed = 0usize;
        for pooled in bucket.extract_if(.., |entry| {
            now.saturating_duration_since(entry.idle_since) >= max_idle
        }) {
            evicted.push(pooled.value);
            removed = removed.saturating_add(1);
        }
        total = total.saturating_sub(removed);
        !bucket.is_empty()
    });
    state.total = total;
}

fn evict_oldest<K, T>(state: &mut PoolState<K, T>, evicted: &mut Vec<T>) {
    let Some(oldest_since) = state
        .entries
        .values()
        .filter_map(|bucket| bucket.first().map(|entry| entry.idle_since))
        .min()
    else {
        return;
    };
    let mut removed = false;
    for bucket in state.entries.values_mut() {
        if bucket
            .first()
            .is_some_and(|entry| entry.idle_since == oldest_since)
        {
            evicted.push(bucket.remove(0).value);
            state.total = state.total.saturating_sub(1);
            removed = true;
            break;
        }
    }
    if removed {
        state.entries.retain(|_, bucket| !bucket.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    #[test]
    fn capacity_is_per_key_and_zero_capacity_stores_nothing() {
        let pool = IdlePool::default();
        pool.put("a", 1, 2, 8, Duration::MAX);
        pool.put("a", 2, 2, 8, Duration::MAX);
        pool.put("a", 3, 2, 8, Duration::MAX);
        pool.put("b", 4, 0, 8, Duration::MAX);
        pool.put("c", 5, 2, 0, Duration::MAX);

        assert_eq!(pool.take(&"a", Duration::MAX), Some(2));
        assert_eq!(pool.take(&"a", Duration::MAX), Some(1));
        assert_eq!(pool.take(&"a", Duration::MAX), None);
        assert_eq!(pool.take(&"b", Duration::MAX), None);
        assert_eq!(pool.take(&"c", Duration::MAX), None);
        assert!(pool.lock_state().entries.is_empty());
    }

    #[test]
    fn zero_idle_duration_expires_without_waiting() {
        let pool = IdlePool::default();
        pool.put("origin", 7, 1, 4, Duration::MAX);
        assert_eq!(pool.take(&"origin", Duration::ZERO), None);
        assert_eq!(pool.lock_state().total, 0);
    }

    #[test]
    fn distinct_origins_past_global_cap_evict_oldest_and_drop_empty_buckets() {
        let pool = IdlePool::default();
        pool.put("origin-1", 1, 4, 2, Duration::MAX);
        std::thread::sleep(Duration::from_millis(2));
        pool.put("origin-2", 2, 4, 2, Duration::MAX);
        std::thread::sleep(Duration::from_millis(2));
        pool.put("origin-3", 3, 4, 2, Duration::MAX);

        {
            let state = pool.lock_state();
            assert_eq!(state.total, 2);
            assert_eq!(state.entries.len(), 2);
            assert!(!state.entries.contains_key(&"origin-1"));
        }
        assert_eq!(pool.take(&"origin-1", Duration::MAX), None);
        assert_eq!(pool.take(&"origin-2", Duration::MAX), Some(2));
        assert_eq!(pool.take(&"origin-3", Duration::MAX), Some(3));
        assert_eq!(pool.lock_state().total, 0);
    }

    #[test]
    fn approaching_cap_sweeps_expired_untouched_origins_and_removes_empty_buckets() {
        let pool = IdlePool::default();
        let idle_timeout = Duration::from_millis(15);
        pool.put("stale-a", 1, 4, 4, idle_timeout);
        pool.put("stale-b", 2, 4, 4, idle_timeout);
        std::thread::sleep(Duration::from_millis(30));

        // Insert a fresh origin while total < max_total but >= 75% threshold after
        // seeding a third origin.
        pool.put("fresh-c", 3, 4, 4, idle_timeout);
        pool.put("fresh-d", 4, 4, 4, idle_timeout);

        let state = pool.lock_state();
        assert!(!state.entries.contains_key(&"stale-a"));
        assert!(!state.entries.contains_key(&"stale-b"));
        assert!(state.entries.contains_key(&"fresh-c"));
        assert!(state.entries.contains_key(&"fresh-d"));
        assert_eq!(state.total, 2);
    }

    #[test]
    fn evicted_and_expired_values_drop_outside_pool_lock() {
        struct LockProbe {
            pool: Arc<IdlePool<&'static str, LockProbe>>,
            dropped: Arc<AtomicUsize>,
            lock_was_free: Arc<AtomicBool>,
        }

        impl Drop for LockProbe {
            fn drop(&mut self) {
                self.dropped.fetch_add(1, Ordering::Relaxed);
                if self.pool.state.try_lock().is_err() {
                    self.lock_was_free.store(false, Ordering::Relaxed);
                }
            }
        }

        let pool = Arc::new(IdlePool::default());
        let dropped = Arc::new(AtomicUsize::new(0));
        let lock_was_free = Arc::new(AtomicBool::new(true));
        let probe = || LockProbe {
            pool: Arc::clone(&pool),
            dropped: Arc::clone(&dropped),
            lock_was_free: Arc::clone(&lock_was_free),
        };

        pool.put("a", probe(), 1, 1, Duration::MAX);
        pool.put("b", probe(), 1, 1, Duration::MAX);
        assert_eq!(dropped.load(Ordering::Relaxed), 1);
        assert!(lock_was_free.load(Ordering::Relaxed));

        assert!(pool.take(&"b", Duration::ZERO).is_none());
        assert_eq!(dropped.load(Ordering::Relaxed), 2);
        assert!(lock_was_free.load(Ordering::Relaxed));
    }

    #[test]
    fn empty_bucket_storage_is_reused_across_nonclone_keys() {
        #[derive(PartialEq, Eq, Hash)]
        struct Key(&'static str);

        let pool = IdlePool::default();
        pool.put(Key("first"), 7, 8, 8, Duration::MAX);
        let pointer = pool
            .lock_state()
            .entries
            .get(&Key("first"))
            .expect("one idle resource")
            .as_ptr();
        assert_eq!(pool.take(&Key("first"), Duration::MAX), Some(7));
        {
            let state = pool.lock_state();
            assert!(state.entries.is_empty());
            assert!(state.spare.is_empty());
            assert_eq!(state.spare.as_ptr(), pointer);
        }
        pool.put(Key("second"), 8, 8, 8, Duration::MAX);
        let state = pool.lock_state();
        assert_eq!(state.spare.capacity(), 0);
        assert_eq!(
            state
                .entries
                .get(&Key("second"))
                .expect("recycled bucket")
                .as_ptr(),
            pointer
        );
    }

    #[test]
    fn poisoned_lock_recovers_structurally_valid_state() {
        let pool = IdlePool::<&str, usize>::default();
        let panic = catch_unwind(AssertUnwindSafe(|| {
            let _guard = pool.state.lock().expect("initial lock");
            panic!("poison pool for regression coverage");
        }));
        let payload = panic.expect_err("the closure must have panicked");
        assert_eq!(
            payload.downcast_ref::<&str>(),
            Some(&"poison pool for regression coverage")
        );

        pool.put("origin", 11, 1, 4, Duration::MAX);
        assert_eq!(pool.take(&"origin", Duration::MAX), Some(11));
    }
}
