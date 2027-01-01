//! Watch channel for state monitoring with change notifications
//!
//! Provides watch channel implementation that allows monitoring state changes
//! with async notifications, following SLAP principle design.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::task::{Context, Poll};

use super::subscribers::{SubscriberRegistry, wake_drained};

/// Watch channel for state monitoring with change notifications
pub struct Watch<T> {
    _phantom: std::marker::PhantomData<T>,
}

struct WatchState<T> {
    value: T,
    version: u64,
    closed: bool,
    /// One slot per receiver, shared with `Broadcast` (see `subscribers`). The
    /// cursor is the version that receiver last observed; the slot's waker is
    /// registered while it waits for a newer one.
    subscribers: SubscriberRegistry<u64>,
}

/// Lock the channel state, recovering from poisoning instead of panicking.
///
/// A poisoned payload (a `send_modify` closure that unwound) must never be
/// served as live data: the unwinding path marks the channel closed before the
/// poison propagates, so recovered state is always observed as closed.
fn lock_state<T>(state: &Mutex<WatchState<T>>) -> MutexGuard<'_, WatchState<T>> {
    state.lock().unwrap_or_else(PoisonError::into_inner)
}

impl<T: Clone + Send + 'static> Watch<T> {
    /// Create a new watch channel with an initial value
    /// Returns (sender, receiver) tuple per channel pattern conventions
    #[allow(clippy::new_ret_no_self)] // Standard channel pattern per Rust Book Ch.16
    pub fn new(initial: T) -> (WatchSender<T>, WatchReceiver<T>) {
        let state = Arc::new(Mutex::new(WatchState {
            value: initial,
            version: 0,
            closed: false,
            subscribers: SubscriberRegistry::with_initial(0),
        }));

        let sender = WatchSender {
            state: state.clone(),
        };

        let receiver = WatchReceiver {
            state: state.clone(),
            id: 0,
            version: 0,
        };

        (sender, receiver)
    }
}

/// Sender half of watch channel
pub struct WatchSender<T> {
    state: Arc<Mutex<WatchState<T>>>,
}

impl<T: Clone> WatchSender<T> {
    /// Send a new value, notifying all receivers
    pub fn send(&self, value: T) -> Result<(), WatchError> {
        let wakers = {
            let mut state = lock_state(&self.state);
            if state.closed {
                return Err(WatchError::Closed);
            }
            state.value = value;
            state.version += 1;
            state.subscribers.drain_wakers()
        };
        wake_drained(wakers);
        Ok(())
    }

    /// Get the current value
    pub fn borrow(&self) -> T {
        lock_state(&self.state).value.clone()
    }

    /// Modify the value in place and notify receivers.
    ///
    /// The closure runs under the lock; if it unwinds, the channel is marked
    /// closed (and receivers woken) before the poison propagates, so the
    /// partially-modified payload is never served as live data.
    pub fn send_modify<F>(&self, modify: F) -> Result<(), WatchError>
    where
        F: FnOnce(&mut T),
    {
        /// Marks the channel closed if the `send_modify` closure unwinds.
        struct CloseOnUnwind<'a, T> {
            state: &'a Mutex<WatchState<T>>,
            armed: bool,
        }

        impl<T> Drop for CloseOnUnwind<'_, T> {
            fn drop(&mut self) {
                if self.armed {
                    let mut state = lock_state(self.state);
                    state.closed = true;
                    let wakers = state.subscribers.drain_wakers();
                    drop(state);
                    wake_drained(wakers);
                }
            }
        }

        let wakers = {
            // Declared before the lock is taken so that, on unwind, the
            // state guard drops (and poisons) first and this guard drops
            // second: locking the poisoned mutex in `Drop` then succeeds via
            // `into_inner` instead of deadlocking on the held lock.
            let mut close_on_unwind = CloseOnUnwind {
                state: &self.state,
                armed: true,
            };
            let mut state = lock_state(&self.state);
            if state.closed {
                return Err(WatchError::Closed);
            }
            modify(&mut state.value);
            close_on_unwind.armed = false;
            state.version += 1;
            state.subscribers.drain_wakers()
        };
        wake_drained(wakers);
        Ok(())
    }

    /// Get the number of active receivers
    pub fn receiver_count(&self) -> usize {
        lock_state(&self.state).subscribers.len()
    }
}

impl<T> Drop for WatchSender<T> {
    fn drop(&mut self) {
        // `into_inner` recovery (via `lock_state`) rather than `unwrap`: Drop
        // must never panic, including while unwinding past a poisoned mutex.
        let wakers = {
            let mut state = lock_state(&self.state);
            state.closed = true;
            state.subscribers.drain_wakers()
        };
        wake_drained(wakers);
    }
}

/// Receiver half of watch channel
pub struct WatchReceiver<T> {
    state: Arc<Mutex<WatchState<T>>>,
    id: u64,
    version: u64,
}

impl<T: Clone> WatchReceiver<T> {
    /// Get the current value
    pub fn borrow(&self) -> T {
        let state = lock_state(&self.state);
        state.value.clone()
    }

    /// Wait for the value to change
    pub fn changed(&mut self) -> WatchChanged<'_, T> {
        WatchChanged { receiver: self }
    }

    /// Check if the value has changed since last check
    pub fn has_changed(&mut self) -> bool {
        let mut state = lock_state(&self.state);
        let changed = state.version > self.version;
        if changed {
            let current_version = state.version;
            self.version = current_version;
            if let Some(subscriber) = state.subscribers.get_mut(self.id) {
                subscriber.cursor = current_version;
            }
        }
        changed
    }
}

impl<T> Clone for WatchReceiver<T> {
    fn clone(&self) -> Self {
        let mut state = lock_state(&self.state);
        let current_version = state.version;
        let id = state.subscribers.register(current_version);

        WatchReceiver {
            state: self.state.clone(),
            id,
            version: current_version,
        }
    }
}

impl<T> Drop for WatchReceiver<T> {
    fn drop(&mut self) {
        let mut state = lock_state(&self.state);
        state.subscribers.remove(self.id);
    }
}

/// Future for waiting for watch value changes
pub struct WatchChanged<'a, T> {
    receiver: &'a mut WatchReceiver<T>,
}

impl<'a, T: Clone> Future for WatchChanged<'a, T> {
    type Output = Result<(), WatchError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let receiver = &mut *self.receiver;
        let mut state = lock_state(&receiver.state);

        // Check for an unobserved version before reporting closure so a final
        // send followed by sender drop is delivered (matching `has_changed()`).
        // A panicking `send_modify` sets `closed` without bumping `version`.
        let current_version = state.version;
        if current_version > receiver.version {
            receiver.version = current_version;
            if let Some(subscriber) = state.subscribers.get_mut(receiver.id) {
                subscriber.cursor = current_version;
            }
            return Poll::Ready(Ok(()));
        }

        if state.closed {
            return Poll::Ready(Err(WatchError::Closed));
        }

        if let Some(subscriber) = state.subscribers.get_mut(receiver.id) {
            subscriber.waker = Some(cx.waker().clone());
        }

        Poll::Pending
    }
}

impl<'a, T> Drop for WatchChanged<'a, T> {
    fn drop(&mut self) {
        // If this future is dropped while pending, the waker left in the
        // subscriber slot would be called by the next `send()` on a
        // now-deallocated task allocation — a use-after-free of the waker.
        // Clear it here so the sender only wakes live futures. Recovery
        // (not `if let Ok`) so the slot is cleared even on a poisoned mutex,
        // and drop the removed waker outside the lock.
        let stale_waker = {
            let mut state = lock_state(&self.receiver.state);
            state
                .subscribers
                .get_mut(self.receiver.id)
                .and_then(|subscriber| subscriber.waker.take())
        };
        drop(stale_waker);
    }
}

/// Error types for watch channel operations
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WatchError {
    /// Channel has been closed
    Closed,
}

impl std::fmt::Display for WatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WatchError::Closed => write!(f, "watch channel is closed"),
        }
    }
}

impl std::error::Error for WatchError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll};

    #[test]
    fn panicking_send_modify_closes_channel_without_poison_panics() {
        let (sender, mut receiver) = Watch::<u32>::new(7);

        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = sender.send_modify(|_| panic!("injected failure"));
        }));
        let payload = outcome.expect_err("send_modify must propagate the closure panic");
        assert_eq!(
            payload.downcast_ref::<&str>().copied(),
            Some("injected failure")
        );

        // Recovery must never panic, and the poisoned payload is not served:
        // the channel reports closed everywhere.
        assert_eq!(sender.borrow(), 7);
        assert_eq!(sender.send(8), Err(WatchError::Closed));

        // A pending change future observes the close instead of hanging.
        let waker = futures::task::noop_waker();
        let mut context = Context::from_waker(&waker);
        let mut changed = receiver.changed();
        assert!(
            matches!(
                Pin::new(&mut changed).poll(&mut context),
                Poll::Ready(Err(WatchError::Closed))
            ),
            "changed() must report the close"
        );
        drop(changed);
        drop(receiver);
        assert_eq!(sender.receiver_count(), 0);

        // Dropping the sender on poisoned state must be clean.
        drop(sender);
    }

    #[test]
    fn changed_delivers_final_update_before_closed() {
        let (tx, mut rx) = Watch::new(0_u32);
        tx.send(1).expect("send succeeds");
        drop(tx);
        let mut ctx = Context::from_waker(std::task::Waker::noop());
        let mut fut = rx.changed();
        assert_eq!(Pin::new(&mut fut).poll(&mut ctx), Poll::Ready(Ok(())));
        drop(fut);
        assert_eq!(rx.borrow(), 1);
        assert!(!rx.has_changed());
        let mut fut = rx.changed();
        assert_eq!(
            Pin::new(&mut fut).poll(&mut ctx),
            Poll::Ready(Err(WatchError::Closed))
        );
    }

    #[test]
    fn changed_returns_closed_without_unobserved_update() {
        let (tx, mut rx) = Watch::new(0_u32);
        drop(tx);
        assert!(!rx.has_changed());
        let mut ctx = Context::from_waker(std::task::Waker::noop());
        let mut fut = rx.changed();
        assert_eq!(
            Pin::new(&mut fut).poll(&mut ctx),
            Poll::Ready(Err(WatchError::Closed))
        );
    }
}
