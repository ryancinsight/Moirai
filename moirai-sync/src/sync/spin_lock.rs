use moirai_utils::CacheAligned;
use std::cell::UnsafeCell;
use std::fmt;
use std::hint;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};

/// Maximum backoff iterations for `SpinLock` (TBB-inspired)
const SPINLOCK_MAX_BACKOFF: usize = 64;

/// Maximum spin attempts before yielding to scheduler
const SPINLOCK_MAX_SPINS_BEFORE_YIELD: usize = 1000;

// SpinLock backoff constants (TBB-inspired)
/// Initial backoff iterations for SpinLock
const SPINLOCK_INITIAL_BACKOFF: usize = 1;

/// Zero-sized backoff strategy invoked on contended [`SpinLock`] acquisitions.
///
/// Selecting a concrete policy as a type parameter monomorphizes the retry loop
/// without adding runtime branches or increasing [`SpinLock`]'s memory footprint.
pub trait BackoffPolicy: Copy + 'static {
    /// Per-acquisition scratch state kept on the caller's stack while spinning.
    type State: Default;

    /// Performs one backoff step using `state`.
    fn backoff(state: &mut Self::State);
}

/// Stack-local retry state for [`AdaptiveBackoff`].
#[derive(Clone, Copy, Debug)]
pub struct AdaptiveBackoffState {
    backoff: usize,
    total_spins: usize,
}

impl Default for AdaptiveBackoffState {
    #[inline]
    fn default() -> Self {
        Self {
            backoff: SPINLOCK_INITIAL_BACKOFF,
            total_spins: 0,
        }
    }
}

/// Default TBB-inspired exponential spin backoff with cooperative yielding.
///
/// Spins with `hint::spin_loop()` doubling from `1` up to `64` iterations, then
/// calls `std::thread::yield_now()` once `1000` spins accumulate.
#[derive(Clone, Copy, Debug, Default)]
pub struct AdaptiveBackoff;

impl BackoffPolicy for AdaptiveBackoff {
    type State = AdaptiveBackoffState;

    #[inline]
    fn backoff(state: &mut Self::State) {
        for _ in 0..state.backoff {
            hint::spin_loop();
        }

        if state.backoff < SPINLOCK_MAX_BACKOFF {
            state.backoff = state.backoff.saturating_mul(2);
        }

        state.total_spins += state.backoff;

        if state.total_spins >= SPINLOCK_MAX_SPINS_BEFORE_YIELD {
            std::thread::yield_now();
            state.total_spins = 0;
            state.backoff = SPINLOCK_INITIAL_BACKOFF;
        }
    }
}

/// Spin-only backoff emitting a single `hint::spin_loop()` per failed attempt.
///
/// Never yields to the OS scheduler; suited for ultra-short critical sections
/// where preemption jitter is undesirable.
#[derive(Clone, Copy, Debug, Default)]
pub struct SpinOnlyBackoff;

impl BackoffPolicy for SpinOnlyBackoff {
    type State = ();

    #[inline]
    fn backoff(_state: &mut Self::State) {
        hint::spin_loop();
    }
}

/// A spin lock for very short critical sections with pluggable zero-sized backoff.
///
/// Defaults to [`AdaptiveBackoff`] (exponential backoff and adaptive yielding).
/// The lock is cache-line aligned to prevent false sharing.
///
/// Use only when you know the critical section is extremely short (< 1μs).
///
/// `locked` is wrapped in [`CacheAligned`], which both aligns the lock to
/// `moirai_utils::DESTRUCTIVE_INTERFERENCE_SIZE` (so a neighbouring object
/// cannot share its sector) and separates the contended flag from `data` (so a
/// spinning acquirer does not invalidate the payload). The separation is
/// per-target and owned by `moirai-utils`, not a literal here.
pub struct SpinLock<T, B: BackoffPolicy = AdaptiveBackoff> {
    locked: CacheAligned<AtomicBool>,
    data: UnsafeCell<T>,
    _backoff: PhantomData<fn() -> B>,
}

const _: () = {
    assert!(core::mem::size_of::<AdaptiveBackoff>() == 0);
    assert!(core::mem::size_of::<SpinOnlyBackoff>() == 0);
    assert!(
        core::mem::size_of::<SpinLock<u64, AdaptiveBackoff>>()
            == core::mem::size_of::<SpinLock<u64, SpinOnlyBackoff>>()
    );
};

impl<T, B: BackoffPolicy> fmt::Debug for SpinLock<T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let locked = self.locked.load(Ordering::Relaxed);
        f.debug_struct("SpinLock")
            .field("locked", &locked)
            .finish_non_exhaustive()
    }
}

// SAFETY: guarded values move with the lock; `B` is stored only in `PhantomData<fn() -> B>`
// and carries no state beyond `T`.
unsafe impl<T: Send, B: BackoffPolicy> Send for SpinLock<T, B> {}
// SAFETY: the atomic `locked` bit serializes access, so data references via
// guards are exclusive while held; `T: Send` covers cross-thread transfer.
unsafe impl<T: Send, B: BackoffPolicy> Sync for SpinLock<T, B> {}

impl<T> SpinLock<T, AdaptiveBackoff> {
    /// Create a new spin lock using the default [`AdaptiveBackoff`] policy.
    pub const fn new(data: T) -> Self {
        Self::with_backoff(data)
    }
}

impl<T, B: BackoffPolicy> SpinLock<T, B> {
    /// Create a new spin lock using the specified zero-sized [`BackoffPolicy`].
    pub const fn with_backoff(data: T) -> Self {
        Self {
            locked: CacheAligned::new(AtomicBool::new(false)),
            data: UnsafeCell::new(data),
            _backoff: PhantomData,
        }
    }

    /// Lock the spin lock using the configured [`BackoffPolicy`].
    ///
    /// Uses read-before-CAS to reduce memory contention and invokes
    /// [`BackoffPolicy::backoff`] between failed acquisition attempts.
    pub fn lock(&self) -> SpinLockGuard<'_, T, B> {
        let mut backoff = B::State::default();

        loop {
            // Read-before-CAS: only attempt atomic write if lock is observed unlocked
            if !self.locked.load(Ordering::Relaxed)
                && self
                    .locked
                    .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                    .is_ok()
            {
                return SpinLockGuard {
                    lock: self,
                    _phantom: PhantomData,
                };
            }

            B::backoff(&mut backoff);
        }
    }

    /// Try to lock without spinning.
    pub fn try_lock(&self) -> Option<SpinLockGuard<'_, T, B>> {
        if !self.locked.load(Ordering::Relaxed)
            && self
                .locked
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            Some(SpinLockGuard {
                lock: self,
                _phantom: PhantomData,
            })
        } else {
            None
        }
    }
}

/// Guard for SpinLock that automatically unlocks on drop.
pub struct SpinLockGuard<'a, T, B: BackoffPolicy = AdaptiveBackoff> {
    lock: &'a SpinLock<T, B>,
    _phantom: PhantomData<T>,
}

impl<'a, T, B: BackoffPolicy> Drop for SpinLockGuard<'a, T, B> {
    fn drop(&mut self) {
        self.lock.locked.store(false, Ordering::Release);
    }
}

impl<'a, T, B: BackoffPolicy> Deref for SpinLockGuard<'a, T, B> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        // SAFETY: holding the guard proves the lock bit is ours, so no other
        // reference to `data` exists; shared reborrow cannot race a writer.
        unsafe { &*self.lock.data.get() }
    }
}

impl<'a, T, B: BackoffPolicy> DerefMut for SpinLockGuard<'a, T, B> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: unique guard plus the lock bit exclude all other access to
        // `data` for the guard's lifetime.
        unsafe { &mut *self.lock.data.get() }
    }
}
