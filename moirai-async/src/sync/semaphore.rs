//! Async-aware semaphore for resource limiting
//!
//! Provides semaphore synchronization primitive that integrates with Moirai's
//! async runtime, following SLAP principle with focused responsibility.
//! Waiter-queue mechanics live in `WaitQueue`; this module keeps only the
//! permit-counter admission predicate and the permit-restoration policy for
//! cancelled acquire futures.

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use crate::sync::wait_queue::{DeregisterOutcome, WaitQueue, WaiterPoll, lock_unpoison};

/// Async-aware semaphore for resource limiting
pub struct Semaphore {
    state: Mutex<SemaphoreState>,
}

struct SemaphoreState {
    available: usize,
    /// A grant hands a released permit directly to a waiter; the `()` payload
    /// carries no data because the grant itself is the permit.
    waiters: WaitQueue<()>,
}

impl Semaphore {
    /// Create a new semaphore with the given number of permits
    pub fn new(permits: usize) -> Self {
        Self {
            state: Mutex::new(SemaphoreState {
                available: permits,
                waiters: WaitQueue::new(),
            }),
        }
    }

    /// Acquire a permit asynchronously
    pub fn acquire(&self) -> SemaphoreAcquire<'_> {
        SemaphoreAcquire { wait: self.wait() }
    }

    /// Try to acquire a permit immediately
    pub fn try_acquire(&self) -> Option<SemaphorePermit<'_>> {
        if self.try_take() {
            Some(SemaphorePermit { semaphore: self })
        } else {
            None
        }
    }

    fn wait(&self) -> Wait<'_> {
        Wait {
            semaphore: self,
            id: None,
        }
    }

    fn try_take(&self) -> bool {
        let mut state = lock_unpoison(&self.state);
        if state.available == 0 {
            return false;
        }
        state.available -= 1;
        true
    }

    /// Wait in the borrowed FIFO and transfer the permit into an owned job.
    /// Cancellation while pending uses the same grant-forwarding Drop path.
    pub async fn acquire_owned(self: Arc<Self>) -> OwnedSemaphorePermit {
        self.wait().await;
        OwnedSemaphorePermit { semaphore: self }
    }

    /// Return the original owner unchanged on refusal.
    ///
    /// # Errors
    ///
    /// Returns the same Arc if capacity is exhausted.
    pub fn try_acquire_owned(self: Arc<Self>) -> Result<OwnedSemaphorePermit, Arc<Self>> {
        if self.try_take() {
            Ok(OwnedSemaphorePermit { semaphore: self })
        } else {
            Err(self)
        }
    }

    /// Get the number of available permits
    pub fn available_permits(&self) -> usize {
        lock_unpoison(&self.state).available
    }

    fn release(&self) {
        // The waker leaves the state lock before it is woken: `Waker::wake` may
        // poll the task inline on this thread, and that poll re-locks this
        // state — waking under the lock would self-deadlock. Same discipline as
        // `rwlock`'s release paths and `hybrid::notify`.
        let waker = {
            let mut state = lock_unpoison(&self.state);
            let waker = state.waiters.grant_oldest(());
            if waker.is_none() {
                state.available += 1;
            }
            waker
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// Future for acquiring a semaphore permit
pub struct SemaphoreAcquire<'a> {
    wait: Wait<'a>,
}

// Only the two public wrappers can consume this grant. Both construct
// the RAII guard immediately in the same poll, before any suspension.
struct Wait<'a> {
    semaphore: &'a Semaphore,
    id: Option<u64>,
}

impl<'a> Future for SemaphoreAcquire<'a> {
    type Output = SemaphorePermit<'a>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let semaphore = this.wait.semaphore;
        Pin::new(&mut this.wait)
            .poll(cx)
            .map(|()| SemaphorePermit { semaphore })
    }
}

impl Future for Wait<'_> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut state = lock_unpoison(&self.semaphore.state);

        // 1. Check if we were already registered and have been granted a permit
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

        // 2. Try to acquire an available permit
        if state.available > 0 {
            state.available -= 1;
            if let Some(id) = self.id.take() {
                let _removed_grant = state.waiters.deregister(id);
            }
            return Poll::Ready(());
        }

        // 3. Register as a waiter
        if self.id.is_none() {
            self.id = Some(state.waiters.register(cx.waker().clone()));
        }

        Poll::Pending
    }
}

impl Drop for Wait<'_> {
    fn drop(&mut self) {
        let waker = if let Some(id) = self.id {
            let mut state = lock_unpoison(&self.semaphore.state);
            // Forward an unconsumed permit directly under one lock acquisition,
            // waking outside the lock; restore to `available` if nobody waits.
            match state.waiters.deregister_and_forward(id) {
                DeregisterOutcome::Forwarded(waker) => Some(waker),
                DeregisterOutcome::Unforwarded(()) => {
                    state.available += 1;
                    None
                }
                DeregisterOutcome::NoGrant => None,
            }
        } else {
            None
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// RAII guard for semaphore permit
pub struct SemaphorePermit<'a> {
    semaphore: &'a Semaphore,
}

impl<'a> Drop for SemaphorePermit<'a> {
    fn drop(&mut self) {
        self.semaphore.release();
    }
}

/// One semaphore grant that may outlive the submitting future.
#[must_use = "dropping the permit returns its capacity"]
pub struct OwnedSemaphorePermit {
    semaphore: Arc<Semaphore>,
}

impl Drop for OwnedSemaphorePermit {
    fn drop(&mut self) {
        self.semaphore.release();
    }
}

#[cfg(test)]
mod tests;
