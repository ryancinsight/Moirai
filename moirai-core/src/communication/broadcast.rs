use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

#[cfg(target_has_atomic = "64")]
type VersionAtomic = std::sync::atomic::AtomicU64;
#[cfg(target_has_atomic = "64")]
type Version = u64;
#[cfg(not(target_has_atomic = "64"))]
type VersionAtomic = AtomicUsize;
#[cfg(not(target_has_atomic = "64"))]
type Version = usize;

struct BroadcastInner<T> {
    /// Current value (protected by `RwLock` for concurrent access)
    value: RwLock<Option<T>>,
    /// Version number for detecting updates; mutated only under `value.write()`.
    version: VersionAtomic,
    /// Number of active subscribers
    subscribers: AtomicUsize,
}

/// Latest-value watch cell for one-to-many communication.
///
/// Stores only the most recent broadcast value: every receiver observes the
/// latest value it has not yet seen (via [`BroadcastReceiver::try_recv`]),
/// but values broadcast while a receiver is not polling are overwritten, not
/// queued — this is watch-channel semantics, not a per-message broadcast
/// queue. A receiver that misses intermediate broadcasts sees only the newest
/// value.
pub struct BroadcastChannel<T: Clone> {
    inner: Arc<BroadcastInner<T>>,
}

impl<T: Clone> BroadcastChannel<T> {
    /// Create a new broadcast channel
    pub fn new() -> Self {
        Self {
            inner: Arc::new(BroadcastInner {
                value: RwLock::new(None),
                version: VersionAtomic::new(0),
                subscribers: AtomicUsize::new(0),
            }),
        }
    }

    /// Publish a value, replacing the previously stored one.
    pub fn broadcast(&self, value: T) {
        let old = {
            let mut guard = self
                .inner
                .value
                .write()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let old = guard.replace(value);
            // `value.write()` serializes all writers, so a plain load + Release
            // store avoids an unnecessary locked RMW while publishing `value`.
            let next = self.inner.version.load(Ordering::Relaxed).wrapping_add(1);
            self.inner.version.store(next, Ordering::Release);
            old
        };
        drop(old);
    }

    /// Subscribe to broadcasts
    pub fn subscribe(&self) -> BroadcastReceiver<T> {
        let inner = Arc::clone(&self.inner);
        inner.subscribers.fetch_add(1, Ordering::Relaxed);
        BroadcastReceiver {
            inner,
            last_version: 0,
        }
    }

    /// Get the current number of subscribers
    pub fn subscriber_count(&self) -> usize {
        self.inner.subscribers.load(Ordering::Relaxed)
    }
}

impl<T: Clone> Default for BroadcastChannel<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> Clone for BroadcastChannel<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

/// Receiver for broadcast channel
pub struct BroadcastReceiver<T: Clone> {
    inner: Arc<BroadcastInner<T>>,
    last_version: Version,
}

impl<T: Clone> BroadcastReceiver<T> {
    /// Return a clone of the latest value if it is newer than the last one
    /// this receiver observed; `None` when nothing new has been broadcast.
    pub fn try_recv(&mut self) -> Option<T> {
        if self.inner.version.load(Ordering::Acquire) == self.last_version {
            return None;
        }
        let guard = self
            .inner
            .value
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        // Re-read the version while holding the read lock: `broadcast()`
        // advances `version` strictly under the write lock, so the lock
        // already synchronizes this Relaxed load with the writer and avoids a
        // spurious duplicate read if another broadcast landed between the
        // fast-path check and lock acquisition.
        let observed = self.inner.version.load(Ordering::Relaxed);
        let value = guard.clone();
        drop(guard);
        self.last_version = observed;
        value
    }
}

impl<T: Clone> Drop for BroadcastReceiver<T> {
    fn drop(&mut self) {
        self.inner.subscribers.fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::{BroadcastChannel, BroadcastReceiver, Version};
    use std::mem::{align_of, size_of};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::Arc;

    struct PanicOnDrop {
        id: u32,
        panic_on_drop: bool,
    }

    impl Clone for PanicOnDrop {
        fn clone(&self) -> Self {
            Self {
                id: self.id,
                panic_on_drop: false,
            }
        }
    }

    impl Drop for PanicOnDrop {
        fn drop(&mut self) {
            if self.panic_on_drop {
                panic!("drop failure");
            }
        }
    }

    #[test]
    fn broadcast_layout_uses_single_arc() {
        let expected_rx_align = align_of::<Arc<()>>().max(align_of::<Version>());
        assert_eq!(align_of::<BroadcastChannel<u64>>(), align_of::<Arc<()>>());
        assert_eq!(size_of::<BroadcastChannel<u64>>(), size_of::<Arc<()>>());
        assert_eq!(align_of::<BroadcastReceiver<u64>>(), expected_rx_align);
        assert_eq!(
            size_of::<BroadcastReceiver<u64>>(),
            (size_of::<Arc<()>>() + size_of::<Version>()).next_multiple_of(expected_rx_align)
        );
    }

    #[test]
    fn broadcast_subscribers_and_latest_value_without_duplicates() {
        let ch = BroadcastChannel::new();
        let ch_clone = ch.clone();
        assert_eq!(ch.subscriber_count(), 0);

        let mut rx1 = ch.subscribe();
        let mut rx2 = ch_clone.subscribe();
        assert_eq!(ch.subscriber_count(), 2);
        assert_eq!(rx1.try_recv(), None);
        assert_eq!(rx2.try_recv(), None);

        ch.broadcast(10_u32);
        assert_eq!(rx1.try_recv(), Some(10));
        assert_eq!(rx1.try_recv(), None);
        assert_eq!(rx2.try_recv(), Some(10));
        assert_eq!(rx2.try_recv(), None);

        // Overwrite before either receiver polls: only newest value is observed once.
        ch.broadcast(20);
        ch_clone.broadcast(30);
        assert_eq!(rx1.try_recv(), Some(30));
        assert_eq!(rx1.try_recv(), None);

        // Late subscriber observes the previously broadcast latest value once.
        let mut rx_late = ch.subscribe();
        assert_eq!(ch.subscriber_count(), 3);
        assert_eq!(rx_late.try_recv(), Some(30));
        assert_eq!(rx_late.try_recv(), None);

        drop(rx_late);
        drop(rx1);
        assert_eq!(ch.subscriber_count(), 1);
        assert_eq!(rx2.try_recv(), Some(30));
        assert_eq!(rx2.try_recv(), None);

        drop(rx2);
        assert_eq!(ch.subscriber_count(), 0);
    }

    #[test]
    fn broadcast_concurrent_readers_see_monotonic_values() {
        let ch = BroadcastChannel::new();
        let mut rx1 = ch.subscribe();
        let mut rx2 = ch.subscribe();
        let writer_ch = ch.clone();

        let (seen1, seen2) = std::thread::scope(|s| {
            let r1 = s.spawn(move || {
                let mut prev = 0_u32;
                let mut count = 0_u32;
                while prev < 16 {
                    if let Some(v) = rx1.try_recv() {
                        assert!(
                            v > prev,
                            "expected strictly increasing value: {v} <= {prev}"
                        );
                        prev = v;
                        count += 1;
                    } else {
                        std::thread::yield_now();
                    }
                }
                assert_eq!(rx1.try_recv(), None);
                (prev, count)
            });
            let r2 = s.spawn(move || {
                let mut prev = 0_u32;
                let mut count = 0_u32;
                while prev < 16 {
                    if let Some(v) = rx2.try_recv() {
                        assert!(
                            v > prev,
                            "expected strictly increasing value: {v} <= {prev}"
                        );
                        prev = v;
                        count += 1;
                    } else {
                        std::thread::yield_now();
                    }
                }
                assert_eq!(rx2.try_recv(), None);
                (prev, count)
            });
            for v in 1_u32..=16 {
                writer_ch.broadcast(v);
            }
            (
                r1.join().expect("reader 1 panicked"),
                r2.join().expect("reader 2 panicked"),
            )
        });
        assert_eq!(seen1.0, 16);
        assert_eq!(seen2.0, 16);
        assert!(seen1.1 >= 1 && seen2.1 >= 1);
        assert_eq!(ch.subscriber_count(), 0);
    }

    #[test]
    fn broadcast_drop_panic_does_not_tear_value_and_version() {
        let ch = BroadcastChannel::new();
        let mut rx = ch.subscribe();

        ch.broadcast(PanicOnDrop {
            id: 1,
            panic_on_drop: true,
        });
        assert_eq!(rx.try_recv().map(|v| v.id), Some(1));

        let res = catch_unwind(AssertUnwindSafe(|| {
            ch.broadcast(PanicOnDrop {
                id: 2,
                panic_on_drop: false,
            });
        }));
        assert!(res.is_err());
        assert_eq!(rx.try_recv().map(|v| v.id), Some(2));
        assert!(rx.try_recv().is_none());
    }
}
