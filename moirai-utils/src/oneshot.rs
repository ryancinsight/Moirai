use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

mod state;

/// Sending half; consumed by the single send.
pub struct Sender<T> {
    shared: Option<Arc<state::Channel<T>>>,
}

impl<T> Sender<T> {
    /// Send the value, completing the channel.
    ///
    /// # Errors
    ///
    /// Returns `Err(value)` when the receiver already closed.
    pub fn send(mut self, value: T) -> Result<(), T> {
        let channel = self.shared.take().expect("sender has a channel");
        // SAFETY: `Sender` is unique and `self.shared` is now `None`, so
        // `drop_sender` will not run.
        unsafe { channel.send(value) }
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
    #[inline]
    pub fn poll_closed(&mut self, cx: &mut Context<'_>) -> Poll<()> {
        let channel = self.shared.as_ref().expect("sender has a channel");
        // SAFETY: `&mut self` serializes all sender accesses before `send`/`drop_sender`.
        unsafe { channel.poll_closed(cx) }
    }

    /// Return whether the receiver closed the channel.
    #[inline]
    pub fn is_closed(&self) -> bool {
        self.shared
            .as_ref()
            .expect("sender has a channel")
            .is_closed()
    }
}

impl<T> Drop for Sender<T> {
    fn drop(&mut self) {
        let Some(channel) = self.shared.take() else {
            return;
        };
        // SAFETY: `self.shared` was just taken and `send` did not consume it.
        unsafe { channel.drop_sender() };
    }
}

/// Receiving half of the single-value channel.
pub struct Receiver<T> {
    // Terminal reads already close the channel. Retire the receiver's share
    // immediately so dropping a completed receiver never touches state again.
    shared: Option<Arc<state::Channel<T>>>,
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
    #[inline]
    pub fn poll_recv(&mut self, cx: &mut Context<'_>) -> Poll<Result<T, ()>> {
        let Some(channel) = self.shared.as_ref() else {
            return Poll::Ready(Err(()));
        };
        // SAFETY: `&mut self` serializes all receiver accesses; `self.shared`
        // is cleared below on `Ready` so no second terminal read occurs.
        let result = unsafe { channel.poll_recv(cx) };
        if result.is_ready() {
            self.shared = None;
        }
        result
    }

    /// Take the value without waiting; `None` when not yet sent.
    #[inline]
    pub fn try_recv(&mut self) -> Option<T> {
        let channel = self.shared.as_ref()?;
        // SAFETY: `&mut self` serializes all receiver accesses; `self.shared`
        // is cleared below on `Ready`.
        let Poll::Ready(result) = (unsafe { channel.try_recv() }) else {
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
        // SAFETY: `self.shared` was just taken and no terminal read consumed it.
        unsafe { channel.close() };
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
        if let Some(channel) = self.receiver.shared.as_ref() {
            // SAFETY: `RecvFuture` holds `&'a mut Receiver<T>`, serializing `rx_waker`.
            unsafe { channel.clear_rx_waker() };
        }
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
    let shared = Arc::new(state::Channel::new());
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
mod tests;
