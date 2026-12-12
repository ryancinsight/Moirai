//! One terminal rule for all policies, including unwind during admission.
use core::{
    pin::Pin,
    task::{Context, Poll},
};
use futures_core::Stream;

pub(super) struct Through<S>(pub Option<S>);

struct Retire<'a, S> {
    driver: &'a mut Option<S>,
    armed: bool,
}
impl<S> Drop for Retire<'_, S> {
    fn drop(&mut self) {
        if self.armed {
            // Clear the state before running any user destructor.
            drop(self.driver.take());
        }
    }
}

impl<S> Through<S> {
    #[inline]
    fn advance<T, E>(
        &mut self,
        poll: impl FnOnce(&mut S) -> Poll<Option<Result<T, E>>>,
    ) -> Poll<Option<Result<T, E>>> {
        let mut guard = Retire {
            driver: &mut self.0,
            armed: true,
        };
        let Some(driver) = guard.driver.as_mut() else {
            return Poll::Ready(None);
        };
        let result = poll(driver);
        // Pending and successful delivery alone preserve admission rights.
        // On exhaustion, error or panic, retire every slot before returning.
        guard.armed = !matches!(result, Poll::Pending | Poll::Ready(Some(Ok(_))));
        result
    }
}

impl<S, T, E> Iterator for Through<S>
where
    S: Iterator<Item = Result<T, E>>,
{
    type Item = Result<T, E>;
    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self.advance(|iter| Poll::Ready(iter.next())) {
            Poll::Ready(item) => item,
            Poll::Pending => unreachable!("iterator delivery is synchronous"),
        }
    }
}

impl<S, T, E> Stream for Through<S>
where
    S: Stream<Item = Result<T, E>> + Unpin,
{
    type Item = Result<T, E>;
    #[inline]
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut()
            .advance(|inner| Pin::new(inner).poll_next(cx))
    }
}
