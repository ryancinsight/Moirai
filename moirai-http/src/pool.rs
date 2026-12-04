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
}

/// Per-origin LIFO pool with bounded cardinality and access-triggered expiry.
pub(super) struct IdlePool<K, T> {
    state: Mutex<PoolState<K, T>>,
}

impl<K, T> Default for IdlePool<K, T> {
    fn default() -> Self {
        Self {
            state: Mutex::new(PoolState {
                entries: HashMap::new(),
                spare: Vec::new(),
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
        let mut state = self.lock_state();
        let bucket = state.entries.get_mut(key)?;
        let selected = loop {
            let Some(pooled) = bucket.pop() else {
                break None;
            };
            if now.saturating_duration_since(pooled.idle_since) < max_idle {
                break Some(pooled.value);
            }
        };
        if bucket.is_empty()
            && let Some(empty) = state.entries.remove(key)
            && state.spare.capacity() == 0
            && empty.capacity() <= MAX_RECYCLED_BUCKET_CAPACITY
        {
            state.spare = empty;
        }
        selected
    }

    /// Retain `value` only when the origin bucket is below `max_per_key`.
    pub(super) fn put(&self, key: K, value: T, max_per_key: usize) {
        if max_per_key == 0 {
            return;
        }
        let mut state = self.lock_state();
        let PoolState { entries, spare } = &mut *state;
        let bucket = entries.entry(key).or_insert_with(|| std::mem::take(spare));
        if bucket.len() < max_per_key {
            bucket.push(Pooled {
                value,
                idle_since: Instant::now(),
            });
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, PoolState<K, T>> {
        self.state
            .lock()
            // A panic cannot invalidate HashMap or Vec structural invariants;
            // retain the bounded pool instead of making every later request panic.
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    fn capacity_is_per_key_and_zero_capacity_stores_nothing() {
        let pool = IdlePool::default();
        pool.put("a", 1, 2);
        pool.put("a", 2, 2);
        pool.put("a", 3, 2);
        pool.put("b", 4, 0);

        assert_eq!(pool.take(&"a", Duration::MAX), Some(2));
        assert_eq!(pool.take(&"a", Duration::MAX), Some(1));
        assert_eq!(pool.take(&"a", Duration::MAX), None);
        assert_eq!(pool.take(&"b", Duration::MAX), None);
    }

    #[test]
    fn zero_idle_duration_expires_without_waiting() {
        let pool = IdlePool::default();
        pool.put("origin", 7, 1);
        assert_eq!(pool.take(&"origin", Duration::ZERO), None);
    }

    #[test]
    fn empty_bucket_storage_is_reused_across_nonclone_keys() {
        #[derive(PartialEq, Eq, Hash)]
        struct Key(&'static str);

        let pool = IdlePool::default();
        pool.put(Key("first"), 7, 8);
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
        pool.put(Key("second"), 8, 8);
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

        pool.put("origin", 11, 1);
        assert_eq!(pool.take(&"origin", Duration::MAX), Some(11));
    }
}
