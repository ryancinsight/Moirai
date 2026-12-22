//! Datagram readiness adapters backed by the same reactor registrations
//! as ordinary TCP and UDP operations.

use super::{SocketLease, register_readiness};
use crate::Interest;
use crate::reactor::{IoReactor, waiter_cancellation::WaiterCancellation};
use std::io;
use std::net::UdpSocket;
use std::sync::Arc;
use std::task::{Context, Poll};

/// Independently owned UDP readiness subscriber.
///
/// Every currently armed waiter receives the readiness hint. A later
/// subscriber registers its own interest; readiness never guarantees I/O.
/// Dropping one subscriber cancels only its registration.
pub struct UdpReady {
    // Retire the registration before closing the descriptor.
    registration: Option<WaiterCancellation>,
    socket: Arc<UdpSocket>,
    interest: Interest,
}

impl UdpReady {
    pub(super) const fn new(socket: Arc<UdpSocket>, interest: Interest) -> Self {
        Self {
            registration: None,
            socket,
            interest,
        }
    }

    /// Wait for the subscribed socket interest without periodic polling.
    /// # Errors
    /// Returns registration errors or a missing native reactor.
    pub fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        if let Some(token) = self.registration.as_ref() {
            match token.refresh(cx.waker()) {
                Ok(true) => return Poll::Pending,
                Ok(false) => {
                    self.registration.take();
                    return Poll::Ready(Ok(()));
                }
                Err(error) => {
                    self.registration.take();
                    return Poll::Ready(Err(error));
                }
            }
        }
        let owner = SocketLease::from(&self.socket);
        let result = IoReactor::with_current(|reactor| {
            let reactor = reactor
                .ok_or_else(|| io::Error::other("UDP readiness requires a native reactor"))?;
            register_readiness(reactor, &owner, self.interest, cx)
        });
        match result {
            Ok(token) => {
                self.registration = Some(token);
                Poll::Pending
            }
            Err(error) => Poll::Ready(Err(error)),
        }
    }
}

/// Polls nonblocking datagram I/O through shared, cancellable readiness.
pub struct UdpIoPoller {
    ready: UdpReady,
}

impl UdpIoPoller {
    pub(super) const fn new(ready: UdpReady) -> Self {
        Self { ready }
    }

    /// Attempt `operation`, then wait for readiness if it returns `WouldBlock`.
    /// The operation receives no stored user buffer; cancellation only retires
    /// readiness. A readiness hint is consumed before retrying, so a drained
    /// socket rearms rather than spinning.
    /// # Errors
    /// Propagates the operation's error or a readiness registration failure.
    pub fn poll_io<T>(
        &mut self,
        cx: &mut Context<'_>,
        mut operation: impl FnMut() -> io::Result<T>,
    ) -> Poll<io::Result<T>> {
        loop {
            match operation() {
                Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                    match self.ready.poll_ready(cx) {
                        Poll::Ready(Ok(())) => {}
                        Poll::Ready(Err(error)) => return Poll::Ready(Err(error)),
                        Poll::Pending => return Poll::Pending,
                    }
                }
                result => {
                    self.ready.registration.take();
                    return Poll::Ready(result);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests;
