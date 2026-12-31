//! Ordering between a handle's stream operations and its `&self` observers.
//!
//! Stream operations run as pool jobs on any worker, and a write may still be
//! queued after its caller moved on (`poll_write` returns once the write is
//! queued). An observer such as `read_at` or `metadata` is a separate job
//! that could run first and miss those bytes. Each stream operation therefore
//! takes a [`Ticket`] when it is queued, and the ticket completes when the job
//! finishes, is skipped, or panics. An observer waits until every ticket
//! issued before it has completed.
//!
//! Lock order: the fence's mutex is a leaf. It is held only to update the
//! counters and the waker list, never across a syscall, the file's cursor
//! lock, or a wake. Wakers run after the mutex is released. The ticket
//! completes after the job has returned from the handle, so the cursor lock
//! is already released. No cycle with the cursor lock is possible.

use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

#[derive(Default)]
struct Counters {
    issued: u64,
    completed: u64,
    next_waiter_id: u64,
    /// Observers waiting for `completed` to reach their target.
    waiters: Vec<(u64, u64, Waker)>,
}

/// Counts the stream operations a handle has queued and finished.
#[derive(Default)]
pub(super) struct Fence {
    counters: Mutex<Counters>,
}

/// One queued stream operation; completes the fence entry on drop.
pub(super) struct Ticket(Arc<Fence>);

struct SettledFuture<'a> {
    fence: &'a Fence,
    target: u64,
    waiter_id: Option<u64>,
}

impl Future for SettledFuture<'_> {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut counters = self
            .fence
            .counters
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if counters.completed >= self.target {
            if let Some(id) = self.waiter_id.take() {
                counters.waiters.retain(|(wid, _, _)| *wid != id);
            }
            return Poll::Ready(());
        }
        if let Some(id) = self.waiter_id
            && let Some((_, _, waker)) = counters.waiters.iter_mut().find(|(wid, _, _)| *wid == id)
        {
            if !waker.will_wake(cx.waker()) {
                *waker = cx.waker().clone();
            }
            return Poll::Pending;
        }
        let id = counters.next_waiter_id;
        counters.next_waiter_id = counters.next_waiter_id.wrapping_add(1);
        counters.waiters.push((id, self.target, cx.waker().clone()));
        self.waiter_id = Some(id);
        Poll::Pending
    }
}

impl Drop for SettledFuture<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.waiter_id.take() {
            let mut counters = self
                .fence
                .counters
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            counters.waiters.retain(|(wid, _, _)| *wid != id);
        }
    }
}

impl Fence {
    /// Record a stream operation about to be queued.
    pub(super) fn issue(self: &Arc<Self>) -> Ticket {
        self.counters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .issued += 1;
        Ticket(Arc::clone(self))
    }

    /// Wait until every stream operation issued before this call finished.
    pub(super) async fn settled(&self) {
        let target = self
            .counters
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .issued;
        SettledFuture {
            fence: self,
            target,
            waiter_id: None,
        }
        .await;
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        // Tickets complete in any order across workers; `completed` counts
        // them, and a target is met once as many have completed as were
        // issued before it. Jobs on one handle are sequential (one stream
        // operation in flight), so the count reaches a target only when every
        // earlier ticket has completed.
        let due: Vec<Waker> = {
            let mut counters = self
                .0
                .counters
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            counters.completed += 1;
            let completed = counters.completed;
            let (due, waiting): (Vec<_>, Vec<_>) = counters
                .waiters
                .drain(..)
                .partition(|(_, target, _)| *target <= completed);
            counters.waiters = waiting;
            due.into_iter().map(|(_, _, waker)| waker).collect()
        };
        for waker in due {
            // One observer's panicking waker must not strand the others.
            let _contained = catch_unwind(AssertUnwindSafe(|| waker.wake()));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::Wake;

    struct NoopWaker(AtomicUsize);
    impl Wake for NoopWaker {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn dropped_settled_future_releases_waker_and_replaces_on_migration() {
        let fence = Arc::new(Fence::default());
        let _ticket = fence.issue();
        let w1 = Arc::new(NoopWaker(AtomicUsize::new(0)));
        let w2 = Arc::new(NoopWaker(AtomicUsize::new(0)));
        let waker1 = Waker::from(Arc::clone(&w1));
        let waker2 = Waker::from(Arc::clone(&w2));

        {
            let mut fut = std::pin::pin!(fence.settled());
            let mut cx1 = Context::from_waker(&waker1);
            assert!(fut.as_mut().poll(&mut cx1).is_pending());
            assert_eq!(Arc::strong_count(&w1), 3);

            // Migrating to a second waker must replace in place, not append.
            let mut cx2 = Context::from_waker(&waker2);
            assert!(fut.as_mut().poll(&mut cx2).is_pending());
            assert_eq!(Arc::strong_count(&w1), 2);
            assert_eq!(Arc::strong_count(&w2), 3);
            assert_eq!(
                fence
                    .counters
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .waiters
                    .len(),
                1
            );
        }

        // Dropping the pending future must immediately release its waker.
        assert_eq!(Arc::strong_count(&w2), 2);
        assert!(
            fence
                .counters
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .waiters
                .is_empty()
        );
    }
}
