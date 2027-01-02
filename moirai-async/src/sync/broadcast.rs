//! Broadcast channel for one-to-many async communication
//!
//! Provides broadcast channel implementation that allows one sender to
//! broadcast messages to multiple receivers with SLAP-compliant design.

use std::collections::VecDeque;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use super::subscribers::{SubscriberRegistry, wake_drained};

/// Broadcast channel for one-to-many communication
pub struct Broadcast<T> {
    _phantom: std::marker::PhantomData<T>,
}

struct BroadcastState<T> {
    messages: VecDeque<(u64, T)>,
    sequence: u64,
    closed: bool,
    /// One slot per receiver, shared with `Watch` (see `subscribers`). The
    /// cursor is the last sequence that receiver consumed, which doubles as the
    /// input to the retention boundary in `send`.
    subscribers: SubscriberRegistry<u64>,
    capacity: usize,
}

/// Evicted values buffered while the state mutex is held so their destructors
/// always run after unlock (including on unwind). Stays empty when
/// `!needs_drop::<T>()`, so LLVM folds buffering away for POD payloads.
struct EvictedMessages<T> {
    first: Option<T>,
    extra: Vec<T>,
}

impl<T> EvictedMessages<T> {
    fn new() -> Self {
        Self {
            first: None,
            extra: Vec::new(),
        }
    }

    fn push(&mut self, value: T) {
        if std::mem::needs_drop::<T>() {
            if self.first.is_none() {
                self.first = Some(value);
            } else {
                self.extra.push(value);
            }
        }
    }
}

impl<T> BroadcastState<T> {
    /// Pop every leading message already consumed by all live subscribers
    /// (plus any surplus beyond `capacity` when `enforce_capacity` is true),
    /// returning evicted values to drop outside the mutex.
    fn reclaim_messages(
        &mut self,
        min_position: u64,
        enforce_capacity: bool,
    ) -> EvictedMessages<T> {
        let mut evicted = EvictedMessages::new();
        while (enforce_capacity && self.messages.len() > self.capacity)
            || self
                .messages
                .front()
                .is_some_and(|(seq, _)| *seq <= min_position)
        {
            if let Some((_, value)) = self.messages.pop_front() {
                evicted.push(value);
            }
        }
        evicted
    }
}

impl<T: Clone + Send + 'static> Broadcast<T> {
    /// Create a new broadcast channel with the given capacity
    /// Returns (sender, receiver) tuple per channel pattern conventions
    ///
    /// # Panics
    ///
    /// Panics when `capacity` is zero: a zero-capacity channel would drop
    /// every message while `send` still reports success.
    #[allow(clippy::new_ret_no_self)] // Standard channel pattern per Rust Book Ch.16
    pub fn new(capacity: usize) -> (BroadcastSender<T>, BroadcastReceiver<T>) {
        assert!(
            capacity > 0,
            "broadcast channel capacity must be greater than zero"
        );
        let state = Arc::new(Mutex::new(BroadcastState {
            messages: VecDeque::new(),
            sequence: 0,
            closed: false,
            subscribers: SubscriberRegistry::with_initial(0),
            capacity,
        }));

        let sender = BroadcastSender {
            state: state.clone(),
        };

        let receiver = BroadcastReceiver {
            state: state.clone(),
            id: 0,
            position: 0,
        };

        (sender, receiver)
    }
}

/// Sender half of broadcast channel
pub struct BroadcastSender<T> {
    state: Arc<Mutex<BroadcastState<T>>>,
}

impl<T: Clone> BroadcastSender<T> {
    /// Send a message to all receivers
    pub fn send(&self, message: T) -> Result<usize, BroadcastError> {
        // Declared outside the lock so `state` unlocks before evicted values
        // drop even on unwind.
        let (receiver_count, wakers, evicted) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if state.closed {
                return Err(BroadcastError::Closed);
            }

            // Add new message first, then reclaim messages already read by every
            // receiver.  The retention boundary is the minimum position across
            // all live receivers; messages with sequence <= that boundary have
            // been consumed by everyone and can be dropped.
            state.sequence += 1;
            let sequence = state.sequence;
            state.messages.push_back((sequence, message));

            // Publication is done; take the registered wakers. They observe
            // either the appended message or the explicit lag state retained by
            // the capacity contract. Woken only after the lock is released —
            // see `drain_wakers`.
            let receiver_count = state.subscribers.len();
            let (wakers, min_position) = state.subscribers.drain_wakers_and_min_cursor();
            let min_position = min_position.unwrap_or(sequence);
            let evicted = state.reclaim_messages(min_position, true);

            (receiver_count, wakers, evicted)
        };
        wake_drained(wakers);
        drop(evicted);

        Ok(receiver_count)
    }

    /// Get the number of active receivers
    pub fn receiver_count(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .subscribers
            .len()
    }
}

impl<T> Drop for BroadcastSender<T> {
    fn drop(&mut self) {
        let wakers = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.closed = true;
            state.subscribers.drain_wakers()
        };
        wake_drained(wakers);
    }
}

/// Receiver half of broadcast channel
pub struct BroadcastReceiver<T> {
    state: Arc<Mutex<BroadcastState<T>>>,
    id: u64,
    position: u64,
}

impl<T: Clone> BroadcastReceiver<T> {
    /// Receive the next message
    pub fn recv(&mut self) -> BroadcastRecv<'_, T> {
        BroadcastRecv { receiver: self }
    }

    /// Try to receive a message immediately
    pub fn try_recv(&mut self) -> Result<T, BroadcastError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let Some(&(oldest_seq, _)) = state.messages.front() else {
            if state.closed {
                return Err(BroadcastError::Closed);
            }
            return Err(BroadcastError::Empty);
        };

        // Lagging check
        if self.position + 1 < oldest_seq {
            self.position = oldest_seq - 1;
            if let Some(subscriber) = state.subscribers.get_mut(self.id) {
                subscriber.cursor = self.position;
            }
            return Err(BroadcastError::Lagged);
        }

        // Sequences are dense (each `send` appends `sequence + 1` and only
        // `pop_front` removes), so the next unread message sits at a directly
        // computable offset from the front — no scan. After the lag check,
        // `position + 1 >= oldest_seq`, and `position <= sequence` bounds the
        // offset by the queue length, so the conversion cannot truncate.
        let offset = usize::try_from(self.position + 1 - oldest_seq)
            .expect("invariant: unread offset is bounded by the message queue length");
        let found = state.messages.get(offset).map(|(seq, message)| {
            debug_assert_eq!(*seq, self.position + 1, "broadcast sequences must be dense");
            let cloned = message.clone();
            self.position = *seq;
            cloned
        });
        if let Some(message) = found {
            if let Some(subscriber) = state.subscribers.get_mut(self.id) {
                subscriber.cursor = self.position;
            }
            let min_position = state.subscribers.min_cursor().unwrap_or(state.sequence);
            let evicted = state.reclaim_messages(min_position, false);
            drop(state);
            drop(evicted);
            return Ok(message);
        }

        if state.closed {
            Err(BroadcastError::Closed)
        } else {
            Err(BroadcastError::Empty)
        }
    }

    /// Clone this receiver to create a new independent receiver
    pub fn resubscribe(&self) -> BroadcastReceiver<T> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current_sequence = state.sequence;
        let id = state.subscribers.register(current_sequence);

        BroadcastReceiver {
            state: self.state.clone(),
            id,
            position: current_sequence,
        }
    }

    /// Poll to receive a message, registering waker if empty.
    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Result<T, BroadcastError>> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let Some(&(oldest_seq, _)) = state.messages.front() else {
            if state.closed {
                return Poll::Ready(Err(BroadcastError::Closed));
            }
            if let Some(subscriber) = state.subscribers.get_mut(self.id) {
                subscriber.waker = Some(cx.waker().clone());
            }
            return Poll::Pending;
        };

        // Lagging check
        if self.position + 1 < oldest_seq {
            self.position = oldest_seq - 1;
            if let Some(subscriber) = state.subscribers.get_mut(self.id) {
                subscriber.cursor = self.position;
            }
            return Poll::Ready(Err(BroadcastError::Lagged));
        }

        // Dense-sequence direct index; see `try_recv` for the derivation.
        let offset = usize::try_from(self.position + 1 - oldest_seq)
            .expect("invariant: unread offset is bounded by the message queue length");
        let found_msg = state.messages.get(offset).map(|(seq, message)| {
            debug_assert_eq!(*seq, self.position + 1, "broadcast sequences must be dense");
            let cloned = message.clone();
            self.position = *seq;
            (*seq, cloned)
        });

        if let Some((_, message)) = found_msg {
            if let Some(subscriber) = state.subscribers.get_mut(self.id) {
                subscriber.cursor = self.position;
            }
            let min_position = state.subscribers.min_cursor().unwrap_or(state.sequence);
            let evicted = state.reclaim_messages(min_position, false);
            drop(state);
            drop(evicted);
            Poll::Ready(Ok(message))
        } else if state.closed {
            Poll::Ready(Err(BroadcastError::Closed))
        } else {
            if let Some(subscriber) = state.subscribers.get_mut(self.id) {
                subscriber.waker = Some(cx.waker().clone());
            }
            Poll::Pending
        }
    }
}

impl<T: Clone> Clone for BroadcastReceiver<T> {
    fn clone(&self) -> Self {
        self.resubscribe()
    }
}

impl<T> Drop for BroadcastReceiver<T> {
    fn drop(&mut self) {
        let evicted = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            state.subscribers.remove(self.id);
            let min_position = state.subscribers.min_cursor().unwrap_or(state.sequence);
            state.reclaim_messages(min_position, false)
        };
        drop(evicted);
    }
}

/// Future for receiving from broadcast channel
pub struct BroadcastRecv<'a, T> {
    receiver: &'a mut BroadcastReceiver<T>,
}

impl<'a, T: Clone> Future for BroadcastRecv<'a, T> {
    type Output = Result<T, BroadcastError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        self.receiver.poll_recv(cx)
    }
}

impl<'a, T> Drop for BroadcastRecv<'a, T> {
    fn drop(&mut self) {
        // Clear the waker registered by `poll_recv` so a cancelled recv future
        // does not leave a stale waker that the next `send` would spuriously wake
        // (and retain until overwritten). This mirrors `WatchChanged::drop`. The
        // future holds `&mut BroadcastReceiver`, so it is the unique registrant
        // for this receiver id — clearing here cannot drop another future's waker.
        let mut state = self
            .receiver
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let id = self.receiver.id;
        if let Some(subscriber) = state.subscribers.get_mut(id) {
            subscriber.waker = None;
        }
    }
}

/// Error types for broadcast channel operations
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BroadcastError {
    /// Channel is empty
    Empty,
    /// Channel has been closed
    Closed,
    /// Message was lost due to channel overflow
    Lagged,
}

impl std::fmt::Display for BroadcastError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BroadcastError::Empty => write!(f, "broadcast channel is empty"),
            BroadcastError::Closed => write!(f, "broadcast channel is closed"),
            BroadcastError::Lagged => write!(f, "broadcast channel lagged"),
        }
    }
}

impl std::error::Error for BroadcastError {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Wake, Waker};

    struct CountingWake(Arc<AtomicUsize>);
    impl Wake for CountingWake {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Release);
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.fetch_add(1, Ordering::Release);
        }
    }

    #[test]
    fn cancelled_recv_clears_waker_and_is_not_spuriously_woken() {
        let (tx, mut rx) = Broadcast::<u32>::new(8);
        let count = Arc::new(AtomicUsize::new(0));
        let waker = Waker::from(Arc::new(CountingWake(Arc::clone(&count))));
        let mut cx = Context::from_waker(&waker);

        {
            let mut fut = rx.recv();
            assert!(Pin::new(&mut fut).poll(&mut cx).is_pending());
            // `fut` is dropped here; its Drop must clear the registered waker.
        }

        // The cancelled future's waker must not fire on the next send.
        tx.send(42).expect("send must succeed");
        assert_eq!(
            count.load(Ordering::Acquire),
            0,
            "a cancelled recv future must not be spuriously woken"
        );

        // The message is still deliverable to a fresh recv on the same receiver.
        assert_eq!(rx.try_recv(), Ok(42));
    }

    #[test]
    #[should_panic(expected = "broadcast channel capacity must be greater than zero")]
    fn zero_capacity_fails_at_construction() {
        let _ = Broadcast::<u32>::new(0);
    }

    #[test]
    fn live_recv_is_woken_on_send() {
        // Control: a still-live registered waker IS woken by send.
        let (tx, mut rx) = Broadcast::<u32>::new(8);
        let count = Arc::new(AtomicUsize::new(0));
        let waker = Waker::from(Arc::new(CountingWake(Arc::clone(&count))));
        let mut cx = Context::from_waker(&waker);

        let mut fut = rx.recv();
        assert!(Pin::new(&mut fut).poll(&mut cx).is_pending());
        tx.send(7).expect("send must succeed");
        assert_eq!(
            count.load(Ordering::Acquire),
            1,
            "a live recv future must be woken by send"
        );
        // Keep `fut` alive across the send so its waker stays registered.
        drop(fut);
    }

    #[test]
    fn messages_read_by_every_receiver_are_reclaimed_on_next_send() {
        let (tx, mut first) = Broadcast::<u32>::new(8);
        let mut second = first.resubscribe();

        tx.send(10).expect("first send must succeed");
        tx.send(20).expect("second send must succeed");
        assert_eq!(first.try_recv(), Ok(10));
        assert_eq!(second.try_recv(), Ok(10));
        assert_eq!(first.try_recv(), Ok(20));
        assert_eq!(second.try_recv(), Ok(20));

        tx.send(30).expect("third send must succeed");
        let state = tx.state.lock().expect("broadcast state must not poison");
        assert_eq!(
            state.messages.iter().copied().collect::<Vec<_>>(),
            vec![(3, 30)],
            "the next send must retain only the new unread message"
        );
    }

    #[test]
    fn panicking_clone_does_not_skip_message_or_leak_subscriber_on_drop() {
        use std::panic::{AssertUnwindSafe, catch_unwind};
        use std::sync::atomic::AtomicBool;

        struct PanicOnce {
            value: u32,
            armed: Arc<AtomicBool>,
        }
        impl Clone for PanicOnce {
            fn clone(&self) -> Self {
                if self.armed.swap(false, Ordering::SeqCst) {
                    panic!("clone boom");
                }
                Self {
                    value: self.value,
                    armed: Arc::clone(&self.armed),
                }
            }
        }

        let armed = Arc::new(AtomicBool::new(true));
        let (tx, mut rx) = Broadcast::<PanicOnce>::new(4);
        tx.send(PanicOnce {
            value: 99,
            armed: Arc::clone(&armed),
        })
        .expect("send must succeed");

        assert!(catch_unwind(AssertUnwindSafe(|| rx.try_recv())).is_err());
        // Message must not be skipped after the panicking clone.
        let got = rx
            .try_recv()
            .expect("retry must deliver undelivered message");
        assert_eq!(got.value, 99);
        // Dropping receiver after mutex poisoning must still decrement count.
        drop(rx);
        assert_eq!(tx.receiver_count(), 0);
    }

    #[test]
    fn consumed_and_abandoned_messages_are_reclaimed_without_waiting_for_next_send() {
        let (tx, mut rx1) = Broadcast::<Arc<u64>>::new(4);
        let mut rx2 = rx1.resubscribe();

        let p1 = Arc::new(1u64);
        let p2 = Arc::new(2u64);
        tx.send(Arc::clone(&p1)).expect("send 1");
        tx.send(Arc::clone(&p2)).expect("send 2");

        // Consuming on only one receiver keeps messages alive for the lagging peer.
        let r1 = rx1.try_recv().expect("rx1 recv 1");
        drop(r1);
        assert_eq!(Arc::strong_count(&p1), 2);

        // Once the slowest receiver consumes p1 via poll_recv, p1 is reclaimed immediately.
        let mut cx = Context::from_waker(Waker::noop());
        match rx2.poll_recv(&mut cx) {
            Poll::Ready(Ok(r2)) => drop(r2),
            other => panic!("expected Ready(Ok) for rx2, got {other:?}"),
        }
        assert_eq!(
            Arc::strong_count(&p1),
            1,
            "consumed message must be reclaimed immediately on poll_recv"
        );
        assert_eq!(Arc::strong_count(&p2), 2);

        // rx1 consumes p2; dropping lagging rx2 advances min_cursor and reclaims p2 immediately.
        let r1_2 = rx1.try_recv().expect("rx1 recv 2");
        drop(r1_2);
        assert_eq!(Arc::strong_count(&p2), 2);
        drop(rx2);
        assert_eq!(
            Arc::strong_count(&p2),
            1,
            "dropping lagging receiver must immediately reclaim already-consumed messages"
        );

        // Dropping the last receiver immediately reclaims unread buffered messages.
        let p3 = Arc::new(3u64);
        tx.send(Arc::clone(&p3)).expect("send 3");
        assert_eq!(Arc::strong_count(&p3), 2);
        drop(rx1);
        assert_eq!(
            Arc::strong_count(&p3),
            1,
            "dropping final receiver must immediately reclaim unread messages"
        );
    }
}
