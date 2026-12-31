//! Loom model of `ShardedResourcePool`'s `occupied_mask` and counter protocol.
//!
//! Models a single shard with `MODEL_BINS` bins guarded by `ModelSpinLock`
//! (matching production `moirai_sync::SpinLock`'s `Acquire`/`Release` protocol
//! and non-blocking `try_lock` without triggering `loom::sync::Mutex::try_lock`'s
//! scheduler blocking quirk) plus `occupied_mask`, `retained_bytes`, and
//! `retained_count`.
//!
//! Verifies under all thread interleavings that:
//! 1. `recycle` (including cross-bin eviction), `take_at_least`, and `clear`
//!    never leave `occupied_mask` inconsistent with bin occupancy once quiescent.
//! 2. `retained_bytes` and `retained_count` never underflow (catching the
//!    `take_at_least` release-after-unlock vs `clear` race) and settle to the
//!    exact sum/count of remaining items.
//! 3. `take_at_least` never observes a data race on bin contents and never
//!    returns an undersized entry.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-sync --test loom_resource_pool --release`

#![cfg(loom)]

use std::collections::VecDeque;

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use loom::thread;

const MODEL_BINS: usize = 3;

struct ModelSpinLock<T> {
    locked: AtomicBool,
    data: UnsafeCell<T>,
}

struct ModelSpinGuard<'a, T> {
    lock: &'a ModelSpinLock<T>,
}

impl<T> ModelSpinLock<T> {
    fn new(value: T) -> Self {
        Self {
            locked: AtomicBool::new(false),
            data: UnsafeCell::new(value),
        }
    }

    fn try_lock(&self) -> Option<ModelSpinGuard<'_, T>> {
        if self
            .locked
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(ModelSpinGuard { lock: self })
        } else {
            None
        }
    }

    fn lock(&self) -> ModelSpinGuard<'_, T> {
        loop {
            if let Some(guard) = self.try_lock() {
                return guard;
            }
            thread::yield_now();
        }
    }
}

impl<T> ModelSpinGuard<'_, T> {
    fn with_mut<R>(&mut self, f: impl FnOnce(&mut T) -> R) -> R {
        self.lock.data.with_mut(|ptr| {
            // SAFETY: exclusive ownership while `ModelSpinGuard` is held.
            f(unsafe { &mut *ptr })
        })
    }
}

impl<T> Drop for ModelSpinGuard<'_, T> {
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}

#[derive(Clone, Copy, Debug)]
struct Retained {
    size: u64,
}

fn bin_index(size: u64) -> usize {
    if size <= 1 {
        0
    } else {
        let idx = (64 - (size - 1).leading_zeros()) as usize;
        idx.min(MODEL_BINS - 1)
    }
}

struct ModelShard {
    bins: [ModelSpinLock<VecDeque<Retained>>; MODEL_BINS],
    occupied_mask: AtomicU64,
    retained_bytes: AtomicU64,
    retained_count: AtomicUsize,
    max_buffers: usize,
    max_bytes: u64,
}

impl ModelShard {
    fn new(max_buffers: usize, max_bytes: u64) -> Self {
        Self {
            bins: std::array::from_fn(|_| ModelSpinLock::new(VecDeque::new())),
            occupied_mask: AtomicU64::new(0),
            retained_bytes: AtomicU64::new(0),
            retained_count: AtomicUsize::new(0),
            max_buffers,
            max_bytes,
        }
    }

    fn mark_bin_non_empty(&self, bin_idx: usize) {
        self.occupied_mask
            .fetch_or(1u64 << bin_idx, Ordering::Release);
    }

    fn mark_bin_empty(&self, bin_idx: usize) {
        self.occupied_mask
            .fetch_and(!(1u64 << bin_idx), Ordering::Release);
    }

    fn try_reserve(&self, size: u64) -> bool {
        let mut count = self.retained_count.load(Ordering::Acquire);
        loop {
            let Some(next) = count.checked_add(1).filter(|n| *n <= self.max_buffers) else {
                return false;
            };
            match self.retained_count.compare_exchange_weak(
                count,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(actual) => count = actual,
            }
        }

        let mut bytes = self.retained_bytes.load(Ordering::Acquire);
        loop {
            let Some(next) = bytes.checked_add(size).filter(|n| *n <= self.max_bytes) else {
                self.retained_count.fetch_sub(1, Ordering::Release);
                return false;
            };
            match self.retained_bytes.compare_exchange_weak(
                bytes,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => bytes = actual,
            }
        }
    }

    fn release(&self, size: u64) {
        let prev_bytes = self.retained_bytes.fetch_sub(size, Ordering::Release);
        assert!(
            prev_bytes >= size,
            "retained_bytes underflow: prev={prev_bytes}, size={size}"
        );
        let prev_count = self.retained_count.fetch_sub(1, Ordering::Release);
        assert!(
            prev_count >= 1,
            "retained_count underflow: prev={prev_count}"
        );
    }

    fn take_at_least(&self, size: u64) -> Option<u64> {
        let start_bin = bin_index(size);
        let eligible_mask = (!0u64 << start_bin) & ((1u64 << MODEL_BINS) - 1);

        let mut mask = self.occupied_mask.load(Ordering::Acquire) & eligible_mask;
        if mask != 0 && self.retained_bytes.load(Ordering::Acquire) >= size {
            if (mask & (1u64 << start_bin)) != 0 {
                let mut guard = self.bins[start_bin].lock();
                let popped = guard.with_mut(|q| {
                    let pos = q.iter().rposition(|r| r.size >= size)?;
                    let retained = q.remove(pos).unwrap();
                    Some((retained, q.is_empty()))
                });
                if let Some((retained, now_empty)) = popped {
                    if now_empty {
                        self.mark_bin_empty(start_bin);
                    }
                    self.release(retained.size);
                    drop(guard);
                    return Some(retained.size);
                }
            }

            mask &= !(1u64 << start_bin);
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                let mut guard = self.bins[b].lock();
                let popped = guard.with_mut(|q| q.pop_back().map(|r| (r, q.is_empty())));
                if let Some((retained, now_empty)) = popped {
                    if now_empty {
                        self.mark_bin_empty(b);
                    }
                    self.release(retained.size);
                    drop(guard);
                    return Some(retained.size);
                }
            }
        }

        None
    }

    fn recycle(&self, size: u64) {
        if size > self.max_bytes || self.max_buffers == 0 {
            return;
        }
        let bin_idx = bin_index(size);
        let mut target_guard = self.bins[bin_idx].lock();
        let mut remaining_evictions = self.retained_count.load(Ordering::Acquire);
        loop {
            if self.try_reserve(size) {
                let was_empty = target_guard.with_mut(|q| {
                    let was_empty = q.is_empty();
                    q.push_back(Retained { size });
                    was_empty
                });
                if was_empty {
                    self.mark_bin_non_empty(bin_idx);
                }
                drop(target_guard);
                return;
            }

            if remaining_evictions == 0 {
                drop(target_guard);
                return;
            }

            let mut removed = None;
            let mut mask = self.occupied_mask.load(Ordering::Acquire);
            while mask != 0 {
                let b = mask.trailing_zeros() as usize;
                mask &= mask - 1;
                if b == bin_idx {
                    let popped =
                        target_guard.with_mut(|q| q.pop_front().map(|r| (r, q.is_empty())));
                    if let Some((r, now_empty)) = popped {
                        if now_empty {
                            self.mark_bin_empty(b);
                        }
                        self.release(r.size);
                        removed = Some(r);
                    }
                } else if let Some(mut guard) = self.bins[b].try_lock() {
                    let popped = guard.with_mut(|q| q.pop_front().map(|r| (r, q.is_empty())));
                    if let Some((r, now_empty)) = popped {
                        if now_empty {
                            self.mark_bin_empty(b);
                        }
                        self.release(r.size);
                        removed = Some(r);
                    }
                }
                if removed.is_some() {
                    break;
                }
            }

            let Some(_removed) = removed else {
                drop(target_guard);
                return;
            };
            remaining_evictions -= 1;
            drop(target_guard);
            target_guard = self.bins[bin_idx].lock();
        }
    }

    fn clear(&self) {
        let mut guards = Vec::with_capacity(MODEL_BINS);
        for bin in &self.bins {
            guards.push(bin.lock());
        }
        for guard in &mut guards {
            guard.with_mut(VecDeque::clear);
        }
        self.occupied_mask.store(0, Ordering::Release);
        self.retained_bytes.store(0, Ordering::Release);
        self.retained_count.store(0, Ordering::Release);
        drop(guards);
    }

    fn assert_invariants(&self) {
        let mut expected_mask = 0u64;
        let mut expected_bytes = 0u64;
        let mut expected_count = 0usize;
        for (b, bin) in self.bins.iter().enumerate() {
            let mut guard = bin.lock();
            guard.with_mut(|q| {
                if !q.is_empty() {
                    expected_mask |= 1u64 << b;
                }
                for item in q.iter() {
                    expected_bytes += item.size;
                    expected_count += 1;
                }
            });
        }
        assert_eq!(
            self.occupied_mask.load(Ordering::Acquire),
            expected_mask,
            "occupied_mask diverged from actual bin occupancy"
        );
        assert_eq!(
            self.retained_bytes.load(Ordering::Acquire),
            expected_bytes,
            "retained_bytes diverged from actual bin contents"
        );
        assert_eq!(
            self.retained_count.load(Ordering::Acquire),
            expected_count,
            "retained_count diverged from actual bin contents"
        );
        assert!(expected_count <= self.max_buffers);
        assert!(expected_bytes <= self.max_bytes);
    }
}

#[test]
fn concurrent_take_and_clear_preserve_mask_and_never_underflow() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let shard = Arc::new(ModelShard::new(4, 16));
        shard.recycle(1); // bin 0
        shard.recycle(4); // bin 2

        let s1 = Arc::clone(&shard);
        let t1 = thread::spawn(move || s1.take_at_least(2));

        let s2 = Arc::clone(&shard);
        let t2 = thread::spawn(move || s2.clear());

        let taken = t1.join().unwrap();
        t2.join().unwrap();
        if let Some(sz) = taken {
            assert!(sz >= 2);
        }
        shard.assert_invariants();
    });
}

#[test]
fn concurrent_recycle_eviction_and_take_preserve_mask_and_counters() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        // Capacity 2 buffers / 4 bytes forces cross-bin eviction on recycle(4).
        let shard = Arc::new(ModelShard::new(2, 4));
        shard.recycle(1); // bin 0
        shard.recycle(2); // bin 1

        let s1 = Arc::clone(&shard);
        let t1 = thread::spawn(move || s1.recycle(4)); // bin 2, must evict bin 0 & 1

        let s2 = Arc::clone(&shard);
        let t2 = thread::spawn(move || s2.take_at_least(1));

        t1.join().unwrap();
        let taken = t2.join().unwrap();
        if let Some(sz) = taken {
            assert!(sz >= 1);
        }
        shard.assert_invariants();
    });
}

#[test]
fn concurrent_recycle_eviction_and_clear_preserve_mask_and_counters() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let shard = Arc::new(ModelShard::new(1, 4));
        shard.recycle(1); // bin 0

        let s1 = Arc::clone(&shard);
        let t1 = thread::spawn(move || s1.recycle(4)); // bin 2, evicts bin 0

        let s2 = Arc::clone(&shard);
        let t2 = thread::spawn(move || s2.clear());

        t1.join().unwrap();
        t2.join().unwrap();
        shard.assert_invariants();
    });
}

#[test]
fn concurrent_dual_bin_recycle_evictions_preserve_mask_and_counters() {
    let mut builder = loom::model::Builder::new();
    builder.preemption_bound = Some(2);
    builder.check(|| {
        // Capacity 1 buffer / 4 bytes: two threads concurrently recycle into
        // distinct bins (bin 1 and bin 2), both competing to evict bin 0.
        let shard = Arc::new(ModelShard::new(1, 4));
        shard.recycle(1); // bin 0

        let s1 = Arc::clone(&shard);
        let t1 = thread::spawn(move || s1.recycle(2)); // bin 1

        let s2 = Arc::clone(&shard);
        let t2 = thread::spawn(move || s2.recycle(4)); // bin 2

        t1.join().unwrap();
        t2.join().unwrap();
        shard.assert_invariants();
    });
}
