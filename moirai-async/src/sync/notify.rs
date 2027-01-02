//! Notification primitive for efficient async task coordination
//!
//! Provides notification mechanisms for waking up waiting async tasks,
//! following SLAP principle with focused responsibility. Waiter-queue
//! mechanics live in `WaitQueue`; this module keeps only the notify
//! admission state (the stored single permit) and the grant-restoration
//! policy for cancelled futures.

use std::future::Future;
use std::pin::Pin;
use std::sync::Mutex;
use std::task::{Context, Poll};

use crate::sync::wait_queue::{DeregisterOutcome, WaitQueue, WaiterPoll, lock_unpoison};

/// Grant payload distinguishing how a waiter was notified: a `notify_one`
/// grant is a transferable single permit (restored to the next waiter or the
/// stored-permit slot when the granted future is cancelled), while a
/// `notify_waiters` grant is a broadcast wakeup that is not restored.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NotifyGrant {
    One,
    All,
}

/// Notification primitive for efficient task coordination
pub struct Notify {
    state: Mutex<NotifyState>,
}

struct NotifyState {
    /// Single stored permit from a `notify_one` issued with no waiters.
    notified: bool,
    waiters: WaitQueue<NotifyGrant>,
}

impl Notify {
    /// Create a new notification primitive
    pub fn new() -> Self {
        Self {
            state: Mutex::new(NotifyState {
                notified: false,
                waiters: WaitQueue::new(),
            }),
        }
    }

    /// Wait for a notification
    pub fn notified(&self) -> NotifyFuture<'_> {
        NotifyFuture {
            notify: self,
            id: None,
        }
    }

    /// Notify one waiting task
    ///
    /// The waker is taken under the state lock and woken after it is released:
    /// `Waker::wake` may poll the task inline on this thread, and that poll
    /// re-locks this state — waking under the lock would self-deadlock. Same
    /// discipline as `notify_waiters` below and `hybrid::notify`.
    pub fn notify_one(&self) {
        let waker = {
            let mut state = lock_unpoison(&self.state);
            let waker = state.waiters.grant_oldest(NotifyGrant::One);
            if waker.is_none() {
                state.notified = true;
            }
            waker
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    /// Notify all waiting tasks.
    ///
    /// Wakes every currently-registered waiter. This is independent of the
    /// single-permit `notify_one` mechanism: a permit stored by a prior
    /// `notify_one` (issued with no waiters present) is left intact, so a
    /// subsequent `notified()` still observes it.
    pub fn notify_waiters(&self) {
        let mut state = lock_unpoison(&self.state);
        let wakers = state.waiters.grant_all(NotifyGrant::All);
        drop(state);

        for waker in wakers {
            waker.wake();
        }
    }
}

impl Default for Notify {
    fn default() -> Self {
        Self::new()
    }
}

/// Future for waiting on notifications
pub struct NotifyFuture<'a> {
    notify: &'a Notify,
    id: Option<u64>,
}

impl<'a> Future for NotifyFuture<'a> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = lock_unpoison(&self.notify.state);

        // 1. Check our own registration first so an already-granted waiter
        // consumes its own grant (`One` or `All`) without destroying a stored
        // `notify_one` permit meant for the next waiter.
        if let Some(id) = self.id {
            match state.waiters.poll_waiter(id, cx.waker()) {
                WaiterPoll::Granted(_) => {
                    self.id = None;
                    return Poll::Ready(());
                }
                WaiterPoll::Pending => {
                    if state.notified {
                        state.notified = false;
                        self.id = None;
                        let _ = state.waiters.deregister(id);
                        return Poll::Ready(());
                    }
                    return Poll::Pending;
                }
                WaiterPoll::NotRegistered => self.id = None,
            }
        }

        // 2. Consume a stored permit if available.
        if state.notified {
            state.notified = false;
            return Poll::Ready(());
        }

        // 3. Register a (new) waiter.
        self.id = Some(state.waiters.register(cx.waker().clone()));
        Poll::Pending
    }
}

impl<'a> Drop for NotifyFuture<'a> {
    fn drop(&mut self) {
        // The restored permit's waker leaves the state lock before it is woken;
        // `Waker::wake` may poll the task inline on this thread, and that poll
        // re-locks this state. Same discipline as `notify_one`.
        let waker = if let Some(id) = self.id {
            let mut state = lock_unpoison(&self.notify.state);
            // Forward an unconsumed `One` grant to the next pending waiter (or
            // store it); broadcast (`All`) grants are never restored.
            match state
                .waiters
                .deregister_and_forward_if(id, |grant| *grant == NotifyGrant::One)
            {
                DeregisterOutcome::Forwarded(waker) => Some(waker),
                DeregisterOutcome::Unforwarded(NotifyGrant::One) => {
                    state.notified = true;
                    None
                }
                DeregisterOutcome::Unforwarded(NotifyGrant::All) | DeregisterOutcome::NoGrant => {
                    None
                }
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
    use std::task::Waker;

    #[test]
    fn granted_waiter_does_not_consume_stored_notify_one_permit() {
        let mut cx = Context::from_waker(Waker::noop());
        for broadcast in [false, true] {
            let notify = Notify::new();
            let mut a = Box::pin(notify.notified());
            assert!(a.as_mut().poll(&mut cx).is_pending());
            if broadcast {
                notify.notify_waiters();
            } else {
                notify.notify_one();
            }
            notify.notify_one(); // stored permit for the next waiter
            assert!(a.as_mut().poll(&mut cx).is_ready());
            let mut b = Box::pin(notify.notified());
            assert!(
                b.as_mut().poll(&mut cx).is_ready(),
                "stored notify_one permit lost (broadcast={broadcast})"
            );
        }
    }

    #[test]
    fn dropped_granted_notify_future_forwards_and_restores_permit_after_mutex_poison() {
        use std::panic::{AssertUnwindSafe, catch_unwind};

        // Case 1: forward unconsumed `NotifyGrant::One` to next pending waiter.
        let notify = Notify::new();
        let mut cx = Context::from_waker(Waker::noop());
        let (b_wakes, b_waker) = crate::sync::wait_queue::counting_waker();
        let mut b_cx = Context::from_waker(&b_waker);

        let mut a = Box::pin(notify.notified());
        let mut b = Box::pin(notify.notified());
        assert!(a.as_mut().poll(&mut cx).is_pending());
        assert!(b.as_mut().poll(&mut b_cx).is_pending());

        let panic_waker = crate::sync::wait_queue::panicking_clone_waker();
        let mut poisoner = Box::pin(notify.notified());
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = poisoner
                    .as_mut()
                    .poll(&mut Context::from_waker(&panic_waker));
            }))
            .is_err()
        );
        assert!(notify.state.is_poisoned());
        drop(poisoner);

        notify.notify_one(); // grants `a`
        drop(a); // must forward `NotifyGrant::One` to `b`

        assert_eq!(
            b_wakes.load(std::sync::atomic::Ordering::Acquire),
            1,
            "dropped granted NotifyFuture on poisoned mutex must forward wakeup"
        );
        assert!(b.as_mut().poll(&mut b_cx).is_ready());

        // Case 2: sole granted waiter dropped on poisoned mutex stores permit in `notified`.
        let mut solo = Box::pin(notify.notified());
        assert!(solo.as_mut().poll(&mut cx).is_pending());
        notify.notify_one();
        drop(solo);

        let mut fresh = Box::pin(notify.notified());
        assert!(
            fresh.as_mut().poll(&mut cx).is_ready(),
            "restored NotifyGrant::One must be observed by subsequent waiter"
        );
    }
}
