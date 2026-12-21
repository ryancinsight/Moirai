use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use moirai_pal::timer::Timer;

/// A future that completes after a specified duration
///
/// A thin adapter over [`moirai_pal::timer::Timer`]: every delay is an entry
/// in the PAL's process-wide timer driver, which one worker thread serves.
pub struct Delay {
    timer: Timer,
}

impl Delay {
    /// Create a new delay that will complete after the specified duration
    pub fn new(duration: Duration) -> Self {
        Self {
            timer: Timer::new(duration),
        }
    }

    /// Create a delay that completes at a specific instant
    pub fn until(deadline: Instant) -> Self {
        Self {
            timer: Timer::until(deadline),
        }
    }

    /// Get the deadline for this delay
    pub fn deadline(&self) -> Instant {
        self.timer.deadline()
    }

    /// Reset the delay to a new duration from now
    ///
    /// A registered waker is woken so the awaiting task re-polls against the
    /// new deadline.
    pub fn reset(&mut self, duration: Duration) {
        self.timer.reset(duration);
    }
}

impl Future for Delay {
    type Output = ();

    /// # Panics
    ///
    /// Panics if the process-wide timer driver's worker thread cannot be
    /// started; `Delay` has no error channel. [`moirai_pal::timer::Timer`]
    /// reports the same failure as an `io::Error`.
    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        match Pin::new(&mut self.timer).poll(cx) {
            Poll::Ready(Ok(())) => Poll::Ready(()),
            Poll::Ready(Err(error)) => panic!("failed to start Moirai timer driver: {error}"),
            Poll::Pending => Poll::Pending,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Delay;
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::task::{Context, Wake, Waker};
    use std::time::Duration;

    struct TestWake {
        owner: Arc<()>,
        wakes: Arc<AtomicUsize>,
    }

    impl Wake for TestWake {
        fn wake(self: Arc<Self>) {
            assert!(Arc::strong_count(&self.owner) > 0);
            self.wakes.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn test_waker(owner: &Arc<()>, wakes: &Arc<AtomicUsize>) -> Waker {
        Waker::from(Arc::new(TestWake {
            owner: Arc::clone(owner),
            wakes: Arc::clone(wakes),
        }))
    }

    #[test]
    fn drop_detaches_registered_delay_waker() {
        let owner = Arc::new(());
        let wakes = Arc::new(AtomicUsize::new(0));
        let waker = test_waker(&owner, &wakes);
        let mut context = Context::from_waker(&waker);
        let mut delay = Delay::new(Duration::from_secs(60));
        assert!(Pin::new(&mut delay).poll(&mut context).is_pending());
        drop(waker);
        assert_eq!(Arc::strong_count(&owner), 2);

        drop(delay);

        assert_eq!(Arc::strong_count(&owner), 1);
        assert_eq!(wakes.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn reset_wakes_detached_registration() {
        let owner = Arc::new(());
        let wakes = Arc::new(AtomicUsize::new(0));
        let waker = test_waker(&owner, &wakes);
        let mut context = Context::from_waker(&waker);
        let mut delay = Delay::new(Duration::from_secs(60));
        assert!(Pin::new(&mut delay).poll(&mut context).is_pending());

        delay.reset(Duration::ZERO);

        assert_eq!(wakes.load(Ordering::SeqCst), 1);
        assert!(Pin::new(&mut delay).poll(&mut context).is_ready());
    }
}
