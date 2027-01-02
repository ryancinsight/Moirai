use moirai_pal::reactor::IoReactor;
use moirai_utils::CacheAligned;
use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Coordinates reactor parking across one or more concurrent `run`/`block_on`
/// drivers sharing an [`super::AsyncExecutor`].
///
/// Only one driver polls the platform reactor at a time so secondary drivers
/// neither stall on `epoll`'s output-buffer mutex nor lose an `eventfd` wakeup
/// drained by another thread. Awake fast paths perform only an `Acquire` load.
pub(in crate::executor) struct ParkCoordinator {
    /// Count of drivers currently inside `park_until_wake` (between the
    /// pre-fence increment and exit). Paired with `enqueue`/`Wake::wake` via a
    /// `SeqCst` Dekker handshake.
    pub(super) parked_waiters: CacheAligned<AtomicUsize>,
    /// True while one elected leader thread enters or runs `reactor.run_iteration`.
    reactor_polling: AtomicBool,
    /// Monotonic counter incremented on wakeups and leader exits while waiters
    /// are parked, closing lost-wakeup windows for followers.
    wake_epoch: AtomicU64,
    follower_lock: Mutex<()>,
    follower_cv: Condvar,
}

impl ParkCoordinator {
    pub(super) fn new() -> Self {
        Self {
            parked_waiters: CacheAligned::new(AtomicUsize::new(0)),
            reactor_polling: AtomicBool::new(false),
            wake_epoch: AtomicU64::new(0),
            follower_lock: Mutex::new(()),
            follower_cv: Condvar::new(),
        }
    }

    /// Wake parked followers and the blocking reactor poll if any driver is parked.
    #[inline]
    pub(super) fn notify_wake(&self, reactor: &IoReactor) {
        if self.parked_waiters.load(Ordering::Acquire) > 0 {
            self.notify_followers();
            let _ = reactor.wake();
        }
    }

    /// Notify parked followers if any are visible, then unconditionally stop
    /// and wake the underlying reactor so the leader wakes remaining followers.
    pub(super) fn notify_stop(&self, reactor: &IoReactor) -> io::Result<()> {
        if self.parked_waiters.load(Ordering::Acquire) > 0 {
            self.notify_followers();
        }
        reactor.stop()
    }

    /// Run a non-blocking reactor poll only if no other driver is already
    /// polling, avoiding stalls on backends that serialize `run_iteration`.
    pub(super) fn poll_nonblocking(&self, reactor: &IoReactor) -> io::Result<()> {
        if self
            .reactor_polling
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            return Ok(());
        }
        let _leader = LeaderGuard {
            coordinator: self,
            min_followers_threshold: 0,
        };
        reactor.run_iteration(Some(Duration::ZERO))
    }

    /// Register as a parked waiter, fence before rechecking every wake source,
    /// and either poll the reactor as leader or wait for a wakeup/leader exit.
    pub(super) fn park_until_wake(
        &self,
        reactor: &IoReactor,
        should_abort: impl FnOnce() -> bool,
    ) -> io::Result<()> {
        let observed_epoch = self.wake_epoch.load(Ordering::Acquire);
        self.parked_waiters.fetch_add(1, Ordering::AcqRel);
        let _waiter = WaiterGuard(&self.parked_waiters);
        std::sync::atomic::fence(Ordering::SeqCst);
        if should_abort() {
            return Ok(());
        }
        if self
            .reactor_polling
            .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            let _leader = LeaderGuard {
                coordinator: self,
                min_followers_threshold: 1,
            };
            reactor.run_iteration(None)
        } else {
            let guard = self.lock_followers();
            if self.wake_epoch.load(Ordering::Relaxed) == observed_epoch
                && self.reactor_polling.load(Ordering::Acquire)
            {
                let _guard = self
                    .follower_cv
                    .wait(guard)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            Ok(())
        }
    }

    fn notify_followers(&self) {
        let _guard = self.lock_followers();
        self.wake_epoch.fetch_add(1, Ordering::Relaxed);
        self.follower_cv.notify_all();
    }

    fn lock_followers(&self) -> MutexGuard<'_, ()> {
        self.follower_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

struct WaiterGuard<'a>(&'a CacheAligned<AtomicUsize>);

impl Drop for WaiterGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

struct LeaderGuard<'a> {
    coordinator: &'a ParkCoordinator,
    /// `1` when the leader itself is counted in `parked_waiters`, `0` otherwise.
    min_followers_threshold: usize,
}

impl Drop for LeaderGuard<'_> {
    fn drop(&mut self) {
        // Release leadership with SeqCst before reading `parked_waiters` so any
        // follower that failed the leader CAS (after incrementing `parked_waiters`)
        // is guaranteed to be observed and woken.
        self.coordinator
            .reactor_polling
            .store(false, Ordering::SeqCst);
        if self.coordinator.parked_waiters.load(Ordering::SeqCst) > self.min_followers_threshold {
            self.coordinator.notify_followers();
        }
    }
}
