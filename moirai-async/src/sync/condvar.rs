use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use crate::sync::wait_queue::{DeregisterOutcome, WaitQueue, WaiterPoll, lock_unpoison};

use super::mutex::{Mutex, MutexGuard};

fn noop_waker() -> Waker {
    Waker::noop().clone()
}

/// Async condition variable pairing with the async [`Mutex`].
pub struct Condvar {
    state: std::sync::Mutex<CondvarState>,
}

struct CondvarState {
    waiters: WaitQueue<()>,
}

impl Condvar {
    /// Create a condition variable with no waiters.
    pub fn new() -> Self {
        Self {
            state: std::sync::Mutex::new(CondvarState {
                waiters: WaitQueue::new(),
            }),
        }
    }

    /// Release the guard, wait for a notification, and reacquire.
    pub async fn wait<'a, T>(&self, guard: MutexGuard<'a, T>) -> MutexGuard<'a, T> {
        let mutex_ref: &'a Mutex<T> = guard.mutex;
        // Register a pending waiter WHILE still holding the outer MutexGuard.
        // This closes the lost-notification window: a concurrent notify_one/all
        // after the guard is dropped will see this waiter (or will have already
        // seen it and set Granted, which poll_waiter returns immediately).
        let id = {
            let mut state = lock_unpoison(&self.state);
            state.waiters.register(noop_waker())
        };
        drop(guard);
        CondvarNotifyFuture {
            condvar: self,
            id: Some(id),
        }
        .await;
        mutex_ref.lock().await
    }

    /// Wait until `condition` on the guarded value turns false.
    pub async fn wait_while<'a, T, F>(
        &self,
        guard: MutexGuard<'a, T>,
        mut condition: F,
    ) -> MutexGuard<'a, T>
    where
        F: FnMut(&T) -> bool,
    {
        let mut guard = guard;
        while condition(&guard) {
            guard = self.wait(guard).await;
        }
        guard
    }

    /// Wake the oldest waiter, if any.
    ///
    /// The waker is taken under the state lock and woken after it is released:
    /// `Waker::wake` may poll the task inline on this thread, and that poll
    /// re-locks this state — waking under the lock would self-deadlock. Same
    /// discipline as `notify_all` below and `hybrid::notify`.
    pub fn notify_one(&self) {
        let waker = {
            let mut state = lock_unpoison(&self.state);
            state.waiters.grant_oldest(())
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// Wake every current waiter.
    pub fn notify_all(&self) {
        let mut state = lock_unpoison(&self.state);
        let wakers = state.waiters.grant_all(());
        drop(state);
        for waker in wakers {
            waker.wake();
        }
    }
}

impl Default for Condvar {
    fn default() -> Self {
        Self::new()
    }
}

struct CondvarNotifyFuture<'a> {
    condvar: &'a Condvar,
    id: Option<u64>,
}

impl<'a> Future for CondvarNotifyFuture<'a> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = lock_unpoison(&self.condvar.state);

        if let Some(id) = self.id {
            match state.waiters.poll_waiter(id, cx.waker()) {
                WaiterPoll::Granted(()) => {
                    self.id = None;
                    return Poll::Ready(());
                }
                WaiterPoll::Pending => return Poll::Pending,
                WaiterPoll::NotRegistered => self.id = None,
            }
        }

        if self.id.is_none() {
            self.id = Some(state.waiters.register(cx.waker().clone()));
        }

        Poll::Pending
    }
}

impl<'a> Drop for CondvarNotifyFuture<'a> {
    fn drop(&mut self) {
        let waker = if let Some(id) = self.id {
            let mut state = lock_unpoison(&self.condvar.state);
            match state.waiters.deregister_and_forward(id) {
                DeregisterOutcome::Forwarded(waker) => Some(waker),
                DeregisterOutcome::Unforwarded(()) | DeregisterOutcome::NoGrant => None,
            }
        } else {
            None
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_condvar_notify_one() {
        let cv = Condvar::new();
        cv.notify_one();
    }

    #[test]
    fn test_condvar_notify_all() {
        let cv = Condvar::new();
        cv.notify_all();
    }

    #[test]
    fn dropping_granted_waiter_forwards_notify_one() {
        let m = Mutex::new(false);
        let cv = Condvar::new();
        let mut cx = Context::from_waker(Waker::noop());
        let (wakes, waker) = crate::sync::wait_queue::counting_waker();
        let mut b_cx = Context::from_waker(&waker);
        let mut a = Box::pin(async {
            let g = m.lock().await;
            cv.wait(g).await;
        });
        let mut b = Box::pin(async {
            let g = m.lock().await;
            let _g = cv.wait_while(g, |ready| !*ready).await;
        });
        assert!(a.as_mut().poll(&mut cx).is_pending());
        assert!(b.as_mut().poll(&mut b_cx).is_pending());
        *m.try_lock().expect("unlocked") = true;
        cv.notify_one();
        drop(a);
        assert_eq!(wakes.load(std::sync::atomic::Ordering::Acquire), 1);
        assert!(b.as_mut().poll(&mut b_cx).is_ready());
    }

    #[test]
    fn dropping_granted_waiter_forwards_notify_one_after_mutex_poison() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        let m = Mutex::new(false);
        let cv = Condvar::new();
        let mut cx = Context::from_waker(Waker::noop());
        let (wakes, waker) = crate::sync::wait_queue::counting_waker();
        let mut b_cx = Context::from_waker(&waker);

        let mut a = Box::pin(async {
            let g = m.lock().await;
            cv.wait(g).await;
        });
        let mut b = Box::pin(async {
            let g = m.lock().await;
            let _g = cv.wait_while(g, |ready| !*ready).await;
        });
        assert!(a.as_mut().poll(&mut cx).is_pending());
        assert!(b.as_mut().poll(&mut b_cx).is_pending());

        // Poison `cv.state` via a panicking `Waker::clone` during `poll_waiter`.
        let panic_waker = crate::sync::wait_queue::panicking_clone_waker();
        let mut poisoner = Box::pin(async {
            let g = m.lock().await;
            cv.wait(g).await;
        });
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = poisoner
                    .as_mut()
                    .poll(&mut Context::from_waker(&panic_waker));
            }))
            .is_err()
        );
        assert!(cv.state.is_poisoned());
        drop(poisoner);

        *m.try_lock().expect("unlocked") = true;
        cv.notify_one(); // grants `a`
        drop(a); // must forward notify-one grant to `b` despite poison

        assert_eq!(
            wakes.load(std::sync::atomic::Ordering::Acquire),
            1,
            "dropped granted Condvar waiter on poisoned mutex must forward wakeup"
        );
        assert!(b.as_mut().poll(&mut b_cx).is_ready());
    }
}
