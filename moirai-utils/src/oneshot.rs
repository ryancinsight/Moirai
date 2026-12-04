#![expect(
    clippy::unwrap_used,
    reason = "ratchet MOIRAI-UNWRAP-1: pre-existing debt"
)]

use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

enum OneshotState<T> {
    Empty,
    Value(T),
    Closed,
}

struct SharedState<T> {
    state: OneshotState<T>,
    rx_waker: Option<Waker>,
}

impl<T> SharedState<T> {
    fn take_result(&mut self) -> Poll<Result<T, ()>> {
        if matches!(self.state, OneshotState::Empty) {
            return Poll::Pending;
        }
        match std::mem::replace(&mut self.state, OneshotState::Closed) {
            OneshotState::Value(value) => Poll::Ready(Ok(value)),
            OneshotState::Closed => Poll::Ready(Err(())),
            OneshotState::Empty => unreachable!(),
        }
    }

    fn poll(channel: &Mutex<Self>, cx: &mut Context<'_>) -> Poll<Result<T, ()>> {
        {
            let mut shared = channel.lock().unwrap();
            let result = shared.take_result();
            if result.is_ready()
                || shared
                    .rx_waker
                    .as_ref()
                    .is_some_and(|waker| waker.will_wake(cx.waker()))
            {
                return result;
            }
        }

        // Clone and drop wakers outside the lock: their callbacks can reenter
        // the channel. Recheck the result after cloning, in case a producer
        // completed while no waker had been registered.
        let waker = cx.waker().clone();
        let (result, previous) = {
            let mut shared = channel.lock().unwrap();
            let result = shared.take_result();
            let previous = if result.is_pending() {
                shared.rx_waker.replace(waker)
            } else {
                None
            };
            (result, previous)
        };
        drop(previous);
        result
    }
}

/// Sending half; consumed by the single send.
pub struct Sender<T> {
    shared: Option<Arc<Mutex<SharedState<T>>>>,
}

impl<T> Sender<T> {
    /// Send the value, completing the channel.
    ///
    /// # Errors
    ///
    /// Returns `Err(value)` when the receiver already closed.
    pub fn send(mut self, value: T) -> Result<(), T> {
        let channel = self.shared.take().expect("sender has a channel");
        // The waker leaves the state lock before it is woken: `Waker::wake` may
        // poll the task inline on this thread, and that poll re-locks this
        // state. Same discipline as `mpsc`, `rwlock` and `hybrid::notify`.
        let waker = {
            let mut shared = channel.lock().unwrap();
            match shared.state {
                OneshotState::Empty => {
                    shared.state = OneshotState::Value(value);
                    shared.rx_waker.take()
                }
                OneshotState::Closed => return Err(value),
                OneshotState::Value(_) => unreachable!(),
            }
        };
        if let Some(waker) = waker {
            waker.wake();
        }
        Ok(())
    }

    /// Return whether the receiver closed the channel.
    pub fn is_closed(&self) -> bool {
        let shared = self
            .shared
            .as_ref()
            .expect("sender has a channel")
            .lock()
            .unwrap();
        matches!(shared.state, OneshotState::Closed)
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        let Some(channel) = self.shared.take() else {
            return;
        };
        let waker = {
            let mut shared = channel.lock().unwrap();
            if matches!(shared.state, OneshotState::Empty) {
                shared.state = OneshotState::Closed;
                shared.rx_waker.take()
            } else {
                None
            }
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// Receiving half of the single-value channel.
pub struct Receiver<T> {
    // Terminal reads already close the channel. Retire the receiver's share
    // immediately so dropping a completed receiver never locks again.
    shared: Option<Arc<Mutex<SharedState<T>>>>,
}

impl<T> Receiver<T> {
    /// Receive the value, waiting for the send.
    ///
    /// The returned future resolves `Err(())` when the sender dropped
    /// without sending.
    pub fn recv(&mut self) -> RecvFuture<'_, T> {
        RecvFuture {
            receiver: self,
            registered: false,
        }
    }

    /// Poll for the value, registering `cx`'s waker while it is not yet
    /// sent. Resolves `Err(())` when the sender dropped without sending.
    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Result<T, ()>> {
        let Some(shared) = self.shared.as_ref() else {
            return Poll::Ready(Err(()));
        };
        let result = SharedState::poll(shared, cx);
        if result.is_ready() {
            self.shared = None;
        }
        result
    }

    /// Take the value without waiting; `None` when not yet sent.
    pub fn try_recv(&mut self) -> Option<T> {
        let result = self.shared.as_ref()?.lock().unwrap().take_result();
        let Poll::Ready(result) = result else {
            return None;
        };
        self.shared = None;
        result.ok()
    }

    /// Close the channel and discard any buffered value.
    pub fn close(&mut self) {
        let Some(channel) = self.shared.take() else {
            return;
        };
        let discarded = {
            let mut shared = channel.lock().unwrap();
            (
                std::mem::replace(&mut shared.state, OneshotState::Closed),
                shared.rx_waker.take(),
            )
        };
        drop(discarded);
    }
}

impl<T> Drop for Receiver<T> {
    fn drop(&mut self) {
        self.close();
    }
}

/// Future returned by [`Receiver::recv`].
pub struct RecvFuture<'a, T> {
    receiver: &'a mut Receiver<T>,
    registered: bool,
}

impl<T> Drop for RecvFuture<'_, T> {
    fn drop(&mut self) {
        // An unpolled future may have borrowed a receiver with an earlier
        // registration from `poll_recv`.
        if !self.registered {
            return;
        }
        let registered = self
            .receiver
            .shared
            .as_ref()
            .and_then(|channel| channel.lock().ok())
            .and_then(|mut state| state.rx_waker.take());
        drop(registered);
    }
}

impl<'a, T> Future for RecvFuture<'a, T> {
    type Output = Result<T, ()>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let result = self.receiver.poll_recv(cx);
        self.registered = result.is_pending();
        result
    }
}

/// Create a single-value channel.
#[must_use]
pub fn channel<T>() -> (Sender<T>, Receiver<T>) {
    let shared = Arc::new(Mutex::new(SharedState {
        state: OneshotState::Empty,
        rx_waker: None,
    }));
    (
        Sender {
            shared: Some(Arc::clone(&shared)),
        },
        Receiver {
            shared: Some(shared),
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::Future;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};

    fn poll_future<F: Future + Unpin>(future: &mut F) -> Poll<F::Output> {
        let mut context = Context::from_waker(Waker::noop());
        Pin::new(future).poll(&mut context)
    }

    #[test]
    fn test_oneshot_send_recv() {
        let (tx, mut rx) = channel();
        tx.send(42).unwrap();
        assert_eq!(rx.try_recv(), Some(42));
        assert!(rx.try_recv().is_none());
    }

    #[test]
    fn test_oneshot_recv_pending_then_ready() {
        let (tx, mut rx) = channel();
        let mut recv = rx.recv();
        assert!(matches!(poll_future(&mut recv), Poll::Pending));
        tx.send(99).unwrap();
        assert!(matches!(poll_future(&mut recv), Poll::Ready(Ok(99))));
    }

    #[test]
    fn test_oneshot_sender_dropped_recv_err() {
        let (tx, mut rx) = channel::<i32>();
        drop(tx);
        assert!(rx.try_recv().is_none());
    }

    #[test]
    fn test_oneshot_recv_closed_err() {
        let (_, mut rx) = channel::<i32>();
        rx.close();
        assert!(rx.try_recv().is_none());
    }

    #[test]
    fn test_oneshot_is_closed() {
        let (tx, mut rx) = channel::<i32>();
        assert!(!tx.is_closed());
        rx.close();
        assert!(tx.is_closed());
    }

    #[test]
    fn test_oneshot_double_send_err() {
        let (tx, rx) = channel();
        drop(rx);
        assert!(tx.send(1).is_err());
    }

    #[test]
    fn test_oneshot_recv_future_ready() {
        let (tx, mut rx) = channel();
        tx.send(7).unwrap();
        let mut recv = rx.recv();
        assert!(matches!(poll_future(&mut recv), Poll::Ready(Ok(7))));
    }

    #[test]
    fn terminal_receive_releases_channel_before_receiver_is_dropped() {
        let (sender, mut receiver) = channel();
        let shared = Arc::downgrade(receiver.shared.as_ref().unwrap());
        sender.send(42).unwrap();

        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(receiver.poll_recv(&mut cx), Poll::Ready(Ok(42)));
        assert!(shared.upgrade().is_none());
        assert_eq!(receiver.poll_recv(&mut cx), Poll::Ready(Err(())));
        assert!(receiver.try_recv().is_none());
        receiver.close();
    }

    struct ReentrantWaker {
        channel: std::sync::Weak<Mutex<SharedState<u32>>>,
        wakes: Arc<std::sync::atomic::AtomicUsize>,
        dropped: Arc<std::sync::atomic::AtomicBool>,
    }

    impl std::task::Wake for ReentrantWaker {
        fn wake(self: Arc<Self>) {
            let channel = self.channel.upgrade().expect("receiver owns the channel");
            assert!(channel.try_lock().is_ok(), "wake must run outside the lock");
            self.wakes
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    impl Drop for ReentrantWaker {
        fn drop(&mut self) {
            let channel = self.channel.upgrade().expect("receiver owns the channel");
            assert!(
                channel.try_lock().is_ok(),
                "waker drop must run outside the lock"
            );
            self.dropped
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[test]
    fn pending_receiver_is_notified_from_the_sending_thread() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let (sender, mut receiver) = channel();
        let wakes = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let waker = Waker::from(Arc::new(ReentrantWaker {
            channel: Arc::downgrade(receiver.shared.as_ref().unwrap()),
            wakes: Arc::clone(&wakes),
            dropped: Arc::clone(&dropped),
        }));
        assert_eq!(
            receiver.poll_recv(&mut Context::from_waker(&waker)),
            Poll::Pending
        );
        drop(waker);

        std::thread::scope(|scope| {
            scope
                .spawn(move || sender.send(77).unwrap())
                .join()
                .unwrap();
        });

        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        assert!(dropped.load(Ordering::Relaxed));
        assert_eq!(receiver.try_recv(), Some(77));
    }

    #[test]
    fn dropping_unpolled_receive_preserves_the_direct_poll_waker() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        for completion in [Ok(91), Err(())] {
            let (sender, mut receiver) = channel();
            let wakes = Arc::new(AtomicUsize::new(0));
            let dropped = Arc::new(AtomicBool::new(false));
            let waker = Waker::from(Arc::new(ReentrantWaker {
                channel: Arc::downgrade(receiver.shared.as_ref().unwrap()),
                wakes: Arc::clone(&wakes),
                dropped: Arc::clone(&dropped),
            }));
            assert!(
                receiver
                    .poll_recv(&mut Context::from_waker(&waker))
                    .is_pending()
            );
            drop(waker);

            drop(receiver.recv());
            match completion {
                Ok(value) => sender.send(value).unwrap(),
                Err(()) => drop(sender),
            }

            assert_eq!(
                wakes.load(Ordering::Relaxed),
                1,
                "completion: {completion:?}"
            );
            assert!(dropped.load(Ordering::Relaxed));
            assert_eq!(
                receiver.poll_recv(&mut Context::from_waker(Waker::noop())),
                Poll::Ready(completion)
            );
        }
    }

    #[test]
    fn dropping_receive_future_releases_its_waker_and_keeps_the_channel() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        let (sender, mut receiver) = channel();
        let wakes = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let waker = Waker::from(Arc::new(ReentrantWaker {
            channel: Arc::downgrade(receiver.shared.as_ref().unwrap()),
            wakes: Arc::clone(&wakes),
            dropped: Arc::clone(&dropped),
        }));
        {
            let mut future = receiver.recv();
            assert_eq!(
                Pin::new(&mut future).poll(&mut Context::from_waker(&waker)),
                Poll::Pending
            );
            drop(waker);
        }
        assert!(dropped.load(Ordering::Relaxed));
        sender.send(91).unwrap();
        assert_eq!(wakes.load(Ordering::Relaxed), 0);
        assert_eq!(receiver.try_recv(), Some(91));
    }
}
