//! Async-aware RwLock for concurrent read/exclusive write access
//!
//! Provides an async-compatible RwLock that allows multiple concurrent readers
//! or a single writer, following SLAP principle design. Waiter-queue mechanics
//! live in `WaitQueue`; this module keeps only the reader/writer admission
//! predicates (writer preference for pending writers, reader-batch grants on
//! writer release) and the lock-restoration policy for cancelled futures.

use std::cell::UnsafeCell;
use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll, Waker};

use crate::sync::wait_queue::{WaitQueue, WaiterPoll, lock_unpoison};

/// Async-aware RwLock
pub struct RwLock<T> {
    data: UnsafeCell<T>,
    state: Mutex<RwLockState>,
}

// SAFETY: access to `data` is mediated exclusively by the guard types, whose
// issuance is serialized through `state` (readers-shared XOR writer-exclusive).
// `T: Send + Sync` is required so shared references handed out to concurrent
// readers on other threads are sound.
unsafe impl<T: Send + Sync> Sync for RwLock<T> {}
// SAFETY: moving the lock moves `data` by value; only `T: Send` is required.
unsafe impl<T: Send> Send for RwLock<T> {}

struct RwLockState {
    readers: usize,
    writer: bool,
    /// Reader and writer waiters in separate FIFO queues; a grant hands the
    /// lock directly to the waiter (`()` payload — the grant is the lock).
    read_waiters: WaitQueue<()>,
    write_waiters: WaitQueue<()>,
}

impl RwLockState {
    /// Grant the lock to the oldest ungranted writer, marking `writer`, and
    /// return its waker to wake. Returns `None` if no writer is waiting.
    fn grant_oldest_writer(&mut self) -> Option<Waker> {
        let waker = self.write_waiters.grant_oldest(())?;
        self.writer = true;
        Some(waker)
    }

    /// Batch-grant all pending readers and return their wakers to wake outside the lock.
    fn grant_all_readers(&mut self) -> Vec<Waker> {
        let wakers = self.read_waiters.grant_all(());
        self.readers += wakers.len();
        wakers
    }
}

impl<T> RwLock<T> {
    /// Create a new async RwLock
    pub fn new(data: T) -> Self {
        Self {
            data: UnsafeCell::new(data),
            state: Mutex::new(RwLockState {
                readers: 0,
                writer: false,
                read_waiters: WaitQueue::new(),
                write_waiters: WaitQueue::new(),
            }),
        }
    }

    /// Acquire a read lock asynchronously
    pub fn read(&self) -> RwLockReadFuture<'_, T> {
        RwLockReadFuture {
            lock: self,
            id: None,
        }
    }

    /// Acquire a write lock asynchronously
    pub fn write(&self) -> RwLockWriteFuture<'_, T> {
        RwLockWriteFuture {
            lock: self,
            id: None,
        }
    }

    /// Try to acquire a read lock immediately
    pub fn try_read(&self) -> Option<RwLockReadGuard<'_, T>> {
        let mut state = lock_unpoison(&self.state);
        if !state.writer && state.write_waiters.is_empty() {
            state.readers += 1;
            Some(RwLockReadGuard { lock: self })
        } else {
            None
        }
    }

    /// Try to acquire a write lock immediately
    pub fn try_write(&self) -> Option<RwLockWriteGuard<'_, T>> {
        let mut state = lock_unpoison(&self.state);
        if state.readers == 0 && !state.writer {
            state.writer = true;
            Some(RwLockWriteGuard { lock: self })
        } else {
            None
        }
    }

    fn release_read(&self) {
        let mut state = lock_unpoison(&self.state);
        state.readers -= 1;
        if state.readers == 0 {
            let waker = state.grant_oldest_writer();
            drop(state);
            if let Some(w) = waker {
                w.wake();
            }
        }
    }

    fn release_write(&self) {
        let mut state = lock_unpoison(&self.state);
        state.writer = false;

        // Prefer waking every pending reader (reader batch); only if there are
        // none, hand the lock to the oldest waiting writer.
        let reader_wakers = state.grant_all_readers();

        if !reader_wakers.is_empty() {
            drop(state);
            for waker in reader_wakers {
                waker.wake();
            }
        } else {
            let waker = state.grant_oldest_writer();
            drop(state);
            if let Some(w) = waker {
                w.wake();
            }
        }
    }
}

/// Future for async read lock acquisition
pub struct RwLockReadFuture<'a, T> {
    lock: &'a RwLock<T>,
    id: Option<u64>,
}

impl<'a, T> Future for RwLockReadFuture<'a, T> {
    type Output = RwLockReadGuard<'a, T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = lock_unpoison(&self.lock.state);

        // 1. Check if we were already registered and have been granted the lock
        if let Some(id) = self.id {
            match state.read_waiters.poll_waiter(id, cx.waker()) {
                WaiterPoll::Granted(()) => {
                    self.id = None;
                    return Poll::Ready(RwLockReadGuard { lock: self.lock });
                }
                WaiterPoll::Pending => return Poll::Pending,
                WaiterPoll::NotRegistered => self.id = None,
            }
        }

        // 2. Try to acquire the read lock
        if !state.writer && state.write_waiters.is_empty() {
            state.readers += 1;
            if let Some(id) = self.id.take() {
                let _removed_grant = state.read_waiters.deregister(id);
            }
            return Poll::Ready(RwLockReadGuard { lock: self.lock });
        }

        // 3. Register as a reader waiter
        if self.id.is_none() {
            self.id = Some(state.read_waiters.register(cx.waker().clone()));
        }

        Poll::Pending
    }
}

impl<'a, T> Drop for RwLockReadFuture<'a, T> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            let mut state = lock_unpoison(&self.lock.state);
            if state.read_waiters.deregister(id).is_some() {
                drop(state);
                self.lock.release_read();
            }
        }
    }
}

/// Future for async write lock acquisition
pub struct RwLockWriteFuture<'a, T> {
    lock: &'a RwLock<T>,
    id: Option<u64>,
}

impl<'a, T> Future for RwLockWriteFuture<'a, T> {
    type Output = RwLockWriteGuard<'a, T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = lock_unpoison(&self.lock.state);

        // 1. Check if we were already registered and have been granted the lock
        if let Some(id) = self.id {
            match state.write_waiters.poll_waiter(id, cx.waker()) {
                WaiterPoll::Granted(()) => {
                    self.id = None;
                    return Poll::Ready(RwLockWriteGuard { lock: self.lock });
                }
                WaiterPoll::Pending => return Poll::Pending,
                WaiterPoll::NotRegistered => self.id = None,
            }
        }

        // 2. Try to acquire the write lock
        if state.readers == 0 && !state.writer {
            state.writer = true;
            if let Some(id) = self.id.take() {
                let _removed_grant = state.write_waiters.deregister(id);
            }
            return Poll::Ready(RwLockWriteGuard { lock: self.lock });
        }

        // 3. Register as a writer waiter
        if self.id.is_none() {
            self.id = Some(state.write_waiters.register(cx.waker().clone()));
        }

        Poll::Pending
    }
}

impl<'a, T> Drop for RwLockWriteFuture<'a, T> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            let mut state = lock_unpoison(&self.lock.state);
            if state.write_waiters.deregister(id).is_some() {
                drop(state);
                self.lock.release_write();
            } else if !state.writer && state.write_waiters.is_empty() {
                // Cancelling the last pending writer unblocks readers queued behind it.
                let reader_wakers = state.grant_all_readers();
                drop(state);
                for waker in reader_wakers {
                    waker.wake();
                }
            }
        }
    }
}

/// Guard for RwLock read access
pub struct RwLockReadGuard<'a, T> {
    lock: &'a RwLock<T>,
}

impl<'a, T> std::ops::Deref for RwLockReadGuard<'a, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        // SAFETY: guard existence implies a held read lock (`readers > 0`,
        // `writer == false`), so shared access to `data` is sound.
        unsafe { &*self.lock.data.get() }
    }
}

impl<'a, T> Drop for RwLockReadGuard<'a, T> {
    fn drop(&mut self) {
        self.lock.release_read();
    }
}

/// Guard for RwLock write access
pub struct RwLockWriteGuard<'a, T> {
    lock: &'a RwLock<T>,
}

impl<'a, T> std::ops::Deref for RwLockWriteGuard<'a, T> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        // SAFETY: guard existence implies the held exclusive write lock.
        unsafe { &*self.lock.data.get() }
    }
}

impl<'a, T> std::ops::DerefMut for RwLockWriteGuard<'a, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: guard existence implies the held exclusive write lock, and
        // `&mut self` guarantees this is the sole live reference through it.
        unsafe { &mut *self.lock.data.get() }
    }
}

impl<'a, T> Drop for RwLockWriteGuard<'a, T> {
    fn drop(&mut self) {
        self.lock.release_write();
    }
}

#[cfg(test)]
mod tests {
    use super::RwLock;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn poll_future<F>(future: &mut F) -> Poll<F::Output>
    where
        F: Future + Unpin,
    {
        let mut context = Context::from_waker(Waker::noop());
        Pin::new(future).poll(&mut context)
    }

    #[test]
    fn last_reader_release_grants_first_waiting_writer() {
        let lock = RwLock::new(5_u32);
        let reader = lock.try_read().expect("read lock must be acquired");
        let mut writer = lock.write();

        assert!(matches!(poll_future(&mut writer), Poll::Pending));

        drop(reader);

        match poll_future(&mut writer) {
            Poll::Ready(mut guard) => {
                *guard += 7;
            }
            Poll::Pending => panic!("writer waiter must be granted after final reader release"),
        }

        let reader = lock
            .try_read()
            .expect("read lock must be acquired after writer release");
        assert_eq!(*reader, 12);
    }

    #[test]
    fn writer_release_grants_all_registered_readers() {
        let lock = RwLock::new(11_u32);
        let writer = lock.try_write().expect("write lock must be acquired");
        let mut first_reader = lock.read();
        let mut second_reader = lock.read();

        assert!(matches!(poll_future(&mut first_reader), Poll::Pending));
        assert!(matches!(poll_future(&mut second_reader), Poll::Pending));

        drop(writer);

        let first_guard = match poll_future(&mut first_reader) {
            Poll::Ready(guard) => guard,
            Poll::Pending => panic!("first reader waiter must be granted after writer release"),
        };
        let second_guard = match poll_future(&mut second_reader) {
            Poll::Ready(guard) => guard,
            Poll::Pending => panic!("second reader waiter must be granted after writer release"),
        };

        assert_eq!(*first_guard, 11);
        assert_eq!(*second_guard, 11);
        assert!(
            lock.try_write().is_none(),
            "active granted readers must exclude writers"
        );

        drop(first_guard);
        drop(second_guard);

        let mut writer = lock
            .try_write()
            .expect("write lock must be acquired after readers release");
        *writer = 19;
        drop(writer);

        let reader = lock
            .try_read()
            .expect("read lock must be acquired after writer release");
        assert_eq!(*reader, 19);
    }

    #[test]
    fn cancelling_pending_writer_wakes_and_admits_queued_readers() {
        let lock = RwLock::new(0_u32);
        let (wakes, r2_waker) = crate::sync::wait_queue::counting_waker();
        let mut r2_cx = Context::from_waker(&r2_waker);
        let r1 = lock.try_read().expect("R1 reads");
        let (mut w1, mut w2, mut r2) = (lock.write(), lock.write(), lock.read());
        assert!(poll_future(&mut w1).is_pending());
        assert!(poll_future(&mut w2).is_pending());
        assert!(Pin::new(&mut r2).poll(&mut r2_cx).is_pending());
        drop(w1); // W2 still queued -> writer preference holds.
        assert_eq!(wakes.load(std::sync::atomic::Ordering::Acquire), 0);
        drop(w2); // Last pending writer cancelled -> R2 wakes and is admitted.
        assert_eq!(wakes.load(std::sync::atomic::Ordering::Acquire), 1);
        let g2 = match Pin::new(&mut r2).poll(&mut r2_cx) {
            Poll::Ready(g) => g,
            Poll::Pending => panic!("R2 must be admitted once pending writers cancel"),
        };
        drop((r1, g2));
        assert!(lock.try_write().is_some());
    }

    #[test]
    fn dropped_granted_read_future_releases_lock_after_mutex_poison() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let lock = RwLock::new(10_u32);
        let writer = lock.try_write().expect("initial write lock");

        let mut reader = lock.read();
        assert!(poll_future(&mut reader).is_pending());

        let (writer_wakes, writer_waker) = crate::sync::wait_queue::counting_waker();
        let mut next_writer = lock.write();
        assert!(
            Pin::new(&mut next_writer)
                .poll(&mut Context::from_waker(&writer_waker))
                .is_pending()
        );

        let panic_waker = crate::sync::wait_queue::panicking_clone_waker();
        let mut poisoner = lock.read();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = Pin::new(&mut poisoner).poll(&mut Context::from_waker(&panic_waker));
            }))
            .is_err()
        );
        assert!(lock.state.is_poisoned());
        drop(poisoner);

        // Releasing the initial writer grants `reader`. Dropping `reader` must
        // release the read count and wake `next_writer`.
        drop(writer);
        drop(reader);

        assert_eq!(
            writer_wakes.load(std::sync::atomic::Ordering::Acquire),
            1,
            "dropped granted read future on poisoned mutex must wake waiting writer"
        );
        let Poll::Ready(mut guard) =
            Pin::new(&mut next_writer).poll(&mut Context::from_waker(&writer_waker))
        else {
            panic!("waiting writer must be granted after poisoned read future drop");
        };
        *guard = 99;
        drop(guard);
        assert_eq!(*lock.try_read().expect("read lock after writer"), 99);
    }

    #[test]
    fn dropped_write_future_restores_lock_and_unblocks_readers_after_mutex_poison() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        // Case 1: dropping a granted write future on a poisoned mutex wakes queued readers.
        let lock = RwLock::new(7_u32);
        let r1 = lock.try_read().expect("initial read lock");

        let mut writer = lock.write();
        assert!(poll_future(&mut writer).is_pending());

        let (r2_wakes, r2_waker) = crate::sync::wait_queue::counting_waker();
        let mut r2 = lock.read();
        assert!(
            Pin::new(&mut r2)
                .poll(&mut Context::from_waker(&r2_waker))
                .is_pending()
        );

        let panic_waker = crate::sync::wait_queue::panicking_clone_waker();
        let mut poisoner = lock.write();
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = Pin::new(&mut poisoner).poll(&mut Context::from_waker(&panic_waker));
            }))
            .is_err()
        );
        assert!(lock.state.is_poisoned());
        drop(poisoner);

        drop(r1); // grants `writer`
        drop(writer); // must release write lock and grant `r2`

        assert_eq!(
            r2_wakes.load(std::sync::atomic::Ordering::Acquire),
            1,
            "dropped granted write future on poisoned mutex must wake queued readers"
        );
        let Poll::Ready(g2) = Pin::new(&mut r2).poll(&mut Context::from_waker(&r2_waker)) else {
            panic!("queued reader must be granted after poisoned write future drop");
        };
        assert_eq!(*g2, 7);
        drop(g2);
        assert!(lock.try_write().is_some());

        // Case 2: cancelling the last pending writer on a poisoned mutex unblocks queued readers.
        let r3 = lock.try_read().expect("read lock");
        let mut pending_writer = lock.write();
        assert!(poll_future(&mut pending_writer).is_pending());

        let (r4_wakes, r4_waker) = crate::sync::wait_queue::counting_waker();
        let mut r4 = lock.read();
        assert!(
            Pin::new(&mut r4)
                .poll(&mut Context::from_waker(&r4_waker))
                .is_pending()
        );

        drop(pending_writer);
        assert_eq!(
            r4_wakes.load(std::sync::atomic::Ordering::Acquire),
            1,
            "cancelling last pending writer on poisoned mutex must unblock queued readers"
        );
        let Poll::Ready(g4) = Pin::new(&mut r4).poll(&mut Context::from_waker(&r4_waker)) else {
            panic!("queued reader must be admitted after poisoned pending writer drop");
        };
        drop((r3, g4));
        assert!(lock.try_write().is_some());
    }
}
