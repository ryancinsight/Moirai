use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use crate::pin::pin_future;
use crate::timer::delay::Delay;

pin_future! {
    /// A future that polls its input until it completes or the deadline elapses.
    ///
    /// A pinned timeout only implements `Unpin` when its input does.
    ///
    /// ```compile_fail,E0277
    /// use std::{pin::Pin, time::Duration};
    /// use moirai_async::timer::timeout;
    ///
    /// let mut timed = timeout(Duration::ZERO, async {});
    /// let _ = Pin::new(&mut timed);
    /// ```
    pub struct Timeout<F> {
        #[pin]
        future: F,
        delay: Delay,
    }
}

impl<F> Timeout<F>
where
    F: Future,
{
    pub(super) fn new(future: F, duration: Duration) -> Self {
        Self {
            future,
            delay: Delay::new(duration),
        }
    }
}

impl<F> Future for Timeout<F>
where
    F: Future,
{
    type Output = Result<F::Output, TimeoutError>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let (future, delay) = self.project();
        if let Poll::Ready(output) = future.poll(cx) {
            return Poll::Ready(Ok(output));
        }

        // Then check if the timeout has elapsed
        if let Poll::Ready(()) = Pin::new(delay).poll(cx) {
            return Poll::Ready(Err(TimeoutError));
        }

        Poll::Pending
    }
}

/// Error returned when a timeout elapses
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimeoutError;

impl std::fmt::Display for TimeoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("operation timed out")
    }
}

impl std::error::Error for TimeoutError {}

#[cfg(test)]
mod tests {
    use super::{Timeout, TimeoutError};
    use crate::timer::timeout;
    use std::cell::Cell;
    use std::future::{Future, Ready, pending, ready};
    use std::marker::PhantomPinned;
    use std::pin::{Pin, pin};
    use std::ptr;
    use std::task::{Context, Poll, Waker};
    use std::time::Duration;

    struct AddressSensitive<'a> {
        address: Cell<*const Self>,
        drops: &'a Cell<usize>,
        _pin: PhantomPinned,
    }

    impl Future for AddressSensitive<'_> {
        type Output = ();

        fn poll(self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Self::Output> {
            let this = self.as_ref().get_ref();
            let address = ptr::from_ref(this);
            let previous = this.address.replace(address);
            if previous.is_null() {
                Poll::Pending
            } else {
                assert_eq!(address, previous);
                Poll::Ready(())
            }
        }
    }

    impl Drop for AddressSensitive<'_> {
        fn drop(&mut self) {
            assert_eq!(self.address.get(), ptr::from_ref(self));
            self.drops.set(self.drops.get() + 1);
        }
    }

    #[test]
    fn projects_address_sensitive_future_across_polls_and_drop() {
        let drops = Cell::new(0);
        {
            let input = AddressSensitive {
                address: Cell::new(ptr::null()),
                drops: &drops,
                _pin: PhantomPinned,
            };
            let mut future = pin!(timeout(Duration::ZERO, input));
            let mut cx = Context::from_waker(Waker::noop());
            // Poll the input directly once to leave the timer unregistered.
            assert_eq!(future.as_mut().project().0.poll(&mut cx), Poll::Pending);
            assert_eq!(future.as_mut().poll(&mut cx), Poll::Ready(Ok(())));
            assert_eq!(drops.get(), 0);
        }
        assert_eq!(drops.get(), 1);
    }

    #[test]
    fn unpin_input_can_be_polled_without_stack_pinning() {
        let mut future: Timeout<Ready<u8>> = timeout(Duration::ZERO, ready(7));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(Pin::new(&mut future).poll(&mut cx), Poll::Ready(Ok(7)));
    }

    #[test]
    fn elapsed_deadline_errors_for_pending_input() {
        let mut future = pin!(timeout(Duration::ZERO, pending::<()>()));
        let mut cx = Context::from_waker(Waker::noop());
        assert_eq!(
            future.as_mut().poll(&mut cx),
            Poll::Ready(Err(TimeoutError))
        );
    }
}
