use std::future::Future;
use std::pin::Pin;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::task::{Context, Poll, Waker};

enum OneshotState<T> {
    // The producer registration and the value never coexist.
    Empty(Option<Waker>),
    Value(T),
    Closed,
}

struct Channel<T> {
    inner: Mutex<SharedState<T>>,
    // Receiver close is one-way. Producers can check it without contending
    // with the receiver for the state mutex on every future poll.
    closed: AtomicBool,
}

struct SharedState<T> {
    state: OneshotState<T>,
    rx_waker: Option<Waker>,
}

impl<T> SharedState<T> {
    fn take_result(&mut self) -> Poll<Result<T, ()>> {
        if matches!(self.state, OneshotState::Empty(_)) {
            return Poll::Pending;
        }
        match std::mem::replace(&mut self.state, OneshotState::Closed) {
            OneshotState::Value(value) => Poll::Ready(Ok(value)),
            OneshotState::Closed => Poll::Ready(Err(())),
            OneshotState::Empty(_) => unreachable!(),
        }
    }

    fn poll(channel: &Mutex<Self>, cx: &mut Context<'_>) -> Poll<Result<T, ()>> {
        {
            let mut shared = channel
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
            let mut shared = channel
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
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
    shared: Option<Arc<Channel<T>>>,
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
        let (waker, registration) = {
            let mut shared = channel
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let OneshotState::Empty(slot) = &mut shared.state else {
                return Err(value);
            };
            let registration = slot.take();
            shared.state = OneshotState::Value(value);
            (shared.rx_waker.take(), registration)
        };
        drop(registration);
        if let Some(waker) = waker {
            waker.wake();
        }
        Ok(())
    }

    /// Register the current producer for notification when the receiver closes.
    ///
    /// Returns ready if already closed. The latest registration replaces any
    /// previous one. Check this after a pending operation to make cancellation
    /// independent of the operation's own wake source.
    ///
    /// # Examples
    ///
    /// ```
    /// use moirai_utils::oneshot;
    /// use std::task::{Context, Waker};
    /// let (mut sender, receiver) = oneshot::channel::<usize>();
    /// let mut cx = Context::from_waker(Waker::noop());
    /// assert!(sender.poll_closed(&mut cx).is_pending());
    /// drop(receiver);
    /// assert!(sender.poll_closed(&mut cx).is_ready());
    /// ```
    pub fn poll_closed(&mut self, cx: &mut Context<'_>) -> Poll<()> {
        // Clone before locking. The earlier declaration also ensures the stale
        // waker drops after the guard, even if its destructor reenters.
        let mut registration = Some(cx.waker().clone());
        let mut shared = self
            .shared
            .as_ref()
            .expect("sender has a channel")
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match &mut shared.state {
            OneshotState::Empty(slot) => {
                std::mem::swap(slot, &mut registration);
                Poll::Pending
            }
            OneshotState::Closed => Poll::Ready(()),
            OneshotState::Value(_) => unreachable!("send consumes the sender"),
        }
    }

    /// Return whether the receiver closed the channel.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.shared
            .as_ref()
            .expect("sender has a channel")
            .closed
            .load(Ordering::Acquire)
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        let Some(channel) = self.shared.take() else {
            return;
        };
        let (waker, previous) = {
            let mut shared = channel
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                shared.rx_waker.take(),
                std::mem::replace(&mut shared.state, OneshotState::Closed),
            )
        };
        drop(previous);
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

/// Receiving half of the single-value channel.
pub struct Receiver<T> {
    // Terminal reads already close the channel. Retire the receiver's share
    // immediately so dropping a completed receiver never locks again.
    shared: Option<Arc<Channel<T>>>,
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
        let result = SharedState::poll(&shared.inner, cx);
        if result.is_ready() {
            self.shared = None;
        }
        result
    }

    /// Take the value without waiting; `None` when not yet sent.
    pub fn try_recv(&mut self) -> Option<T> {
        let result = self
            .shared
            .as_ref()?
            .inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take_result();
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
            let mut shared = channel
                .inner
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            channel.closed.store(true, Ordering::Release);
            (
                std::mem::replace(&mut shared.state, OneshotState::Closed),
                shared.rx_waker.take(),
            )
        };
        // Registration and closure linearize under the same mutex. A wake
        // can synchronously poll the producer, so unlock before calling it.
        if let (OneshotState::Empty(Some(waker)), _) = discarded {
            waker.wake();
        }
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
            .and_then(|channel| channel.inner.lock().ok())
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
    let shared = Arc::new(Channel {
        closed: AtomicBool::new(false),
        inner: Mutex::new(SharedState {
            state: OneshotState::Empty(None),
            rx_waker: None,
        }),
    });
    (
        Sender {
            shared: Some(Arc::clone(&shared)),
        },
        Receiver {
            shared: Some(shared),
        },
    )
}

#[cfg_attr(
    not(test),
    expect(dead_code, reason = "wired into oneshot handles in R4-4b-1b")
)]
mod state;
#[cfg(test)]
mod tests;
