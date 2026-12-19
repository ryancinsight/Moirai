use std::cell::UnsafeCell;
use std::future::Future;
use std::ops::{Deref, DerefMut};
use std::pin::Pin;
use std::sync::atomic::{AtomicU8, Ordering};
use std::task::{Context, Poll, Waker};

use crate::sync::wait_queue::{WaitQueue, WaiterPoll};

const UNLOCKED: u8 = 0;
const LOCKED: u8 = 1;
const LOCKED_WITH_WAITERS: u8 = 2;

/// Async mutual-exclusion lock over `T`.
///
/// Uncontended `try_lock`, `lock`, and guard drop execute on an atomic
/// fast path without acquiring the waiter-queue mutex.
pub struct Mutex<T> {
    data: UnsafeCell<T>,
    lock_state: AtomicU8,
    waiters: std::sync::Mutex<WaitQueue<()>>,
}

// SAFETY: exclusive access to `data` is enforced either by the atomic
// `UNLOCKED -> {LOCKED, LOCKED_WITH_WAITERS}` (`Acquire`) /
// `LOCKED -> UNLOCKED` and `release_locked`'s `store(UNLOCKED)` (`Release`)
// transitions on `lock_state`, or by grant hand-off serialized under `waiters`
// (whose unlock/lock pair establishes happens-before between successive
// holders, including across cancelled granted waiters). `Sync` requires
// `T: Send` because `DerefMut` permits moving/swapping `T` across threads via
// `MutexGuard`, and `T: Sync` because guard derefs expose `&T` across threads.
unsafe impl<T: Send + Sync> Sync for Mutex<T> {}
// SAFETY: the mutex owns its data and moves with it; no thread-local or
// address-sensitive state exists beyond `T` itself.
unsafe impl<T: Send> Send for Mutex<T> {}

impl<T> Mutex<T> {
    /// Create an unlocked mutex owning `data`.
    pub fn new(data: T) -> Self {
        Self {
            data: UnsafeCell::new(data),
            lock_state: AtomicU8::new(UNLOCKED),
            waiters: std::sync::Mutex::new(WaitQueue::new()),
        }
    }

    /// Acquire the lock, waiting for the current holder to release.
    pub fn lock(&self) -> MutexLockFuture<'_, T> {
        MutexLockFuture {
            mutex: self,
            id: None,
        }
    }

    /// Acquire without waiting; `None` when already held or waiters are queued.
    pub fn try_lock(&self) -> Option<MutexGuard<'_, T>> {
        if self
            .lock_state
            .compare_exchange(UNLOCKED, LOCKED, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            Some(MutexGuard { mutex: self })
        } else {
            None
        }
    }

    fn lock_waiters(&self) -> std::sync::MutexGuard<'_, WaitQueue<()>> {
        self.waiters
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn release_locked(&self, waiters: &mut WaitQueue<()>) -> Option<Waker> {
        let waker = waiters.grant_oldest(());
        if waker.is_none() {
            // `waiters` is held, so no waiter can be lost; `Release` publishes
            // the holder's writes to the next atomic fast-path acquirer.
            self.lock_state.store(UNLOCKED, Ordering::Release);
        }
        waker
    }

    fn release(&self) {
        if self
            .lock_state
            .compare_exchange(LOCKED, UNLOCKED, Ordering::Release, Ordering::Relaxed)
            .is_ok()
        {
            return;
        }
        // Wake outside `waiters`: `Waker::wake` may poll inline and re-lock `waiters`.
        let waker = {
            let mut waiters = self.lock_waiters();
            self.release_locked(&mut waiters)
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

impl<T: Default> Default for Mutex<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> From<T> for Mutex<T> {
    fn from(data: T) -> Self {
        Self::new(data)
    }
}

/// Future returned by [`Mutex::lock`].
pub struct MutexLockFuture<'a, T> {
    mutex: &'a Mutex<T>,
    id: Option<u64>,
}

impl<'a, T> Future for MutexLockFuture<'a, T> {
    type Output = MutexGuard<'a, T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        if self.id.is_none()
            && self
                .mutex
                .lock_state
                .compare_exchange(UNLOCKED, LOCKED, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            return Poll::Ready(MutexGuard { mutex: self.mutex });
        }

        let mut waiters = self.mutex.lock_waiters();

        if let Some(id) = self.id {
            match waiters.poll_waiter(id, cx.waker()) {
                WaiterPoll::Granted(()) => {
                    if waiters.is_empty() {
                        // Drain restored: lower back to `LOCKED` so the next `release()`
                        // takes the atomic fast path instead of re-locking `waiters`.
                        self.mutex.lock_state.store(LOCKED, Ordering::Relaxed);
                    }
                    self.id = None;
                    return Poll::Ready(MutexGuard { mutex: self.mutex });
                }
                WaiterPoll::Pending => return Poll::Pending,
                WaiterPoll::NotRegistered => self.id = None,
            }
        }

        if self.mutex.lock_state.load(Ordering::Relaxed) != LOCKED_WITH_WAITERS
            && self
                .mutex
                .lock_state
                .swap(LOCKED_WITH_WAITERS, Ordering::Acquire)
                == UNLOCKED
        {
            if waiters.is_empty() {
                self.mutex.lock_state.store(LOCKED, Ordering::Relaxed);
            }
            return Poll::Ready(MutexGuard { mutex: self.mutex });
        }

        self.id = Some(waiters.register(cx.waker().clone()));
        Poll::Pending
    }
}

impl<'a, T> Drop for MutexLockFuture<'a, T> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            let waker = {
                let mut waiters = self.mutex.lock_waiters();
                if waiters.deregister(id).is_some() {
                    self.mutex.release_locked(&mut waiters)
                } else {
                    if waiters.is_empty() {
                        let _ = self.mutex.lock_state.compare_exchange(
                            LOCKED_WITH_WAITERS,
                            LOCKED,
                            Ordering::Relaxed,
                            Ordering::Relaxed,
                        );
                    }
                    None
                }
            };
            if let Some(waker) = waker {
                waker.wake();
            }
        }
    }
}

/// Exclusive access guard; releases the lock on drop.
pub struct MutexGuard<'a, T> {
    pub(crate) mutex: &'a Mutex<T>,
}

impl<'a, T> Deref for MutexGuard<'a, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        // SAFETY: the guard's existence proves exclusive ownership via either
        // the atomic `lock_state` acquisition or a `waiters`-serialized grant;
        // no other guard can coexist.
        unsafe { &*self.mutex.data.get() }
    }
}

impl<'a, T> DerefMut for MutexGuard<'a, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: unique guard plus atomic/`waiters`-serialized acquisition
        // prove no other reference to `data` exists while this guard lives.
        unsafe { &mut *self.mutex.data.get() }
    }
}

impl<'a, T> Drop for MutexGuard<'a, T> {
    fn drop(&mut self) {
        self.mutex.release();
    }
}

#[cfg(test)]
mod tests {
    use super::{LOCKED, Mutex, Ordering, UNLOCKED};
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn poll_future<F: Future + Unpin>(future: &mut F) -> Poll<F::Output> {
        let mut context = Context::from_waker(Waker::noop());
        Pin::new(future).poll(&mut context)
    }

    #[test]
    fn test_mutex_lock_unlock() {
        let lock = Mutex::new(42_u32);
        let mut guard = lock.try_lock().expect("lock must succeed");
        assert_eq!(*guard, 42);
        *guard = 7;
        drop(guard);
        let guard = lock.try_lock().expect("lock must succeed after drop");
        assert_eq!(*guard, 7);
    }

    #[test]
    fn test_mutex_async_lock_release_grants_waiter() {
        let lock = Mutex::new(10_u32);
        let guard = lock.try_lock().expect("lock must succeed");
        let mut waiter = lock.lock();
        assert!(matches!(poll_future(&mut waiter), Poll::Pending));
        assert!(lock.try_lock().is_none());
        drop(guard);
        assert!(lock.try_lock().is_none());
        match poll_future(&mut waiter) {
            Poll::Ready(mut guard) => {
                assert_eq!(lock.lock_state.load(Ordering::Relaxed), LOCKED);
                *guard += 5;
            }
            Poll::Pending => panic!("waiter must be granted after release"),
        }
        assert_eq!(lock.lock_state.load(Ordering::Relaxed), UNLOCKED);
        let guard = lock.try_lock().expect("lock must succeed after waiter");
        assert_eq!(*guard, 15);
    }

    #[test]
    fn test_mutex_cancellation_safety() {
        let lock = Mutex::new(0_u32);
        let guard = lock.try_lock().expect("lock must succeed");
        let mut waiter = lock.lock();
        assert!(matches!(poll_future(&mut waiter), Poll::Pending));
        drop(waiter);
        assert_eq!(lock.lock_state.load(Ordering::Relaxed), LOCKED);
        drop(guard);
        let guard = lock
            .try_lock()
            .expect("lock must be available after cancel+release");
        assert_eq!(*guard, 0);
    }

    #[test]
    fn test_mutex_cancellation_restores_permit() {
        let lock = Mutex::new(0_u32);
        let guard = lock.try_lock().expect("lock must succeed");
        let mut waiter = lock.lock();
        assert!(matches!(poll_future(&mut waiter), Poll::Pending));
        drop(guard);
        drop(waiter);
        let guard = lock.try_lock().expect("lock must be available");
        assert_eq!(*guard, 0);
    }

    #[test]
    fn test_mutex_fast_path_poll_and_granted_drop_handoff() {
        let lock = Mutex::new(1_u32);
        let mut first = lock.lock();
        let g1 = match poll_future(&mut first) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("uncontended lock().poll must acquire"),
        };
        assert_eq!(lock.lock_state.load(Ordering::Relaxed), LOCKED);
        let (mut w1, mut w2) = (lock.lock(), lock.lock());
        assert!(matches!(poll_future(&mut w1), Poll::Pending));
        assert!(matches!(poll_future(&mut w2), Poll::Pending));
        drop(g1);
        drop(w1);
        assert!(lock.try_lock().is_none());
        match poll_future(&mut w2) {
            Poll::Ready(g2) => {
                assert_eq!(*g2, 1);
                assert_eq!(lock.lock_state.load(Ordering::Relaxed), LOCKED);
            }
            Poll::Pending => panic!("second waiter must inherit grant from dropped first waiter"),
        }
        assert_eq!(lock.lock_state.load(Ordering::Relaxed), UNLOCKED);
    }

    #[test]
    fn test_mutex_exclusive_access() {
        let lock = Mutex::new(Vec::<i32>::new());
        let guard = lock.try_lock().expect("lock must succeed");
        let mut waiter = lock.lock();
        assert!(matches!(poll_future(&mut waiter), Poll::Pending));
        drop(guard);
        match poll_future(&mut waiter) {
            Poll::Ready(mut guard) => guard.push(1),
            Poll::Pending => panic!("waiter must be granted"),
        }
        assert!(lock.try_lock().is_some());
    }
}
