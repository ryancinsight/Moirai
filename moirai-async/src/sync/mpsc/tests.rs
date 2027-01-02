use super::*;
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::task::{Context, Poll, Wake, Waker};

fn poll_future<F: Future + Unpin>(future: &mut F) -> Poll<F::Output> {
    let mut context = Context::from_waker(Waker::noop());
    Pin::new(future).poll(&mut context)
}

fn poll_future_with_waker<F: Future + Unpin>(future: &mut F, waker: &Waker) -> Poll<F::Output> {
    let mut context = Context::from_waker(waker);
    Pin::new(future).poll(&mut context)
}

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
fn test_mpsc_send_recv() {
    let (tx, mut rx) = channel(10);
    tx.try_send(1).unwrap();
    tx.try_send(2).unwrap();
    tx.try_send(3).unwrap();
    assert_eq!(rx.try_recv(), Some(1));
    assert_eq!(rx.try_recv(), Some(2));
    assert_eq!(rx.try_recv(), Some(3));
    assert!(rx.try_recv().is_none());
}

#[test]
fn test_mpsc_closed_sender() {
    let (tx, mut rx) = channel::<i32>(10);
    tx.try_send(1).unwrap();
    drop(tx);
    assert_eq!(rx.try_recv(), Some(1));
    assert!(rx.try_recv().is_none());
}

#[test]
fn test_mpsc_closed_receiver() {
    let (tx, rx) = channel::<i32>(10);
    drop(rx);
    assert!(tx.try_send(1).is_err());
}

#[test]
fn test_mpsc_capacity() {
    let (tx, mut rx) = channel(2);
    assert!(tx.try_send(1).is_ok());
    assert!(tx.try_send(2).is_ok());
    assert!(tx.try_send(3).is_err());
    let _ = rx.try_recv();
    assert!(tx.try_send(3).is_ok());
}

#[test]
fn test_mpsc_sender_clone() {
    let (tx1, mut rx) = channel(10);
    let tx2 = tx1.clone();
    tx1.try_send(1).unwrap();
    tx2.try_send(2).unwrap();
    drop(tx1);
    drop(tx2);
    assert_eq!(rx.try_recv(), Some(1));
    assert_eq!(rx.try_recv(), Some(2));
    assert!(rx.try_recv().is_none());
}

#[test]
fn test_mpsc_sender_strong_count() {
    let (tx1, _) = channel::<i32>(10);
    assert_eq!(tx1.sender_strong_count(), 1);
    let tx2 = tx1.clone();
    assert_eq!(tx1.sender_strong_count(), 2);
    drop(tx2);
    assert_eq!(tx1.sender_strong_count(), 1);
}

#[test]
fn test_mpsc_send_pending_then_recv() {
    let (tx, mut rx) = channel(1);
    tx.try_send(1).unwrap();
    let mut send = tx.send(2);
    assert!(matches!(poll_future(&mut send), Poll::Pending));
    let _ = rx.try_recv();
    assert!(matches!(poll_future(&mut send), Poll::Ready(Ok(()))));
}

#[test]
fn test_mpsc_async_recv_pending_then_send() {
    let (tx, mut rx) = channel(1);
    let mut recv = rx.recv();
    assert!(matches!(poll_future(&mut recv), Poll::Pending));
    tx.try_send(42).unwrap();
    assert!(matches!(poll_future(&mut recv), Poll::Ready(Ok(42))));
}

#[test]
fn test_mpsc_send_future_dropped_cancels_waiter() {
    let (tx, _rx) = channel(1);
    tx.try_send(1).unwrap();
    // Send future goes pending, then is dropped without completing
    let mut send = tx.send(2);
    assert!(matches!(poll_future(&mut send), Poll::Pending));
    drop(send);
    // The full send_waiters queue must be empty after the drop
    assert!(tx.shared.lock().unwrap().send_waiters.is_empty());
}

#[test]
fn test_mpsc_recv_future_dropped_cancels_waiter() {
    let (tx, mut rx) = channel(1);
    tx.try_send(1).unwrap();
    // Consume the item, then recv goes pending waiting for next item
    let _ = rx.try_recv();
    let mut recv = rx.recv();
    assert!(matches!(poll_future(&mut recv), Poll::Pending));
    drop(recv);
    // The full recv_waiters queue must be empty after the drop
    assert!(tx.shared.lock().unwrap().recv_waiters.is_empty());
}

#[test]
fn oldest_pending_sender_is_woken_first() {
    let (tx, mut rx) = channel(1);
    tx.try_send(1).expect("initial send must fill the channel");

    let first_wakes = Arc::new(AtomicUsize::new(0));
    let second_wakes = Arc::new(AtomicUsize::new(0));
    let first_waker = Waker::from(Arc::new(CountingWake(Arc::clone(&first_wakes))));
    let second_waker = Waker::from(Arc::new(CountingWake(Arc::clone(&second_wakes))));
    let mut first = tx.send(2);
    let mut second = tx.send(3);

    assert!(poll_future_with_waker(&mut first, &first_waker).is_pending());
    assert!(poll_future_with_waker(&mut second, &second_waker).is_pending());

    assert_eq!(rx.try_recv(), Some(1));
    assert_eq!(first_wakes.load(Ordering::Acquire), 1);
    assert_eq!(second_wakes.load(Ordering::Acquire), 0);

    assert!(matches!(
        poll_future_with_waker(&mut first, &first_waker),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(rx.try_recv(), Some(2));
    assert_eq!(second_wakes.load(Ordering::Acquire), 1);
    assert!(matches!(
        poll_future_with_waker(&mut second, &second_waker),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(rx.try_recv(), Some(3));
}

#[test]
fn dropping_granted_send_future_forwards_wakeup_to_next_sender() {
    let (tx, mut rx) = channel::<u32>(1);
    tx.try_send(0).expect("fill buffer");
    let b_wakes = Arc::new(AtomicUsize::new(0));
    let b_waker = Waker::from(Arc::new(CountingWake(Arc::clone(&b_wakes))));
    let mut a = tx.send(1);
    let mut b = tx.send(2);
    assert!(poll_future(&mut a).is_pending());
    assert!(poll_future_with_waker(&mut b, &b_waker).is_pending());
    assert_eq!(rx.try_recv(), Some(0)); // grants A
    drop(a); // must forward grant to B
    assert_eq!(b_wakes.load(Ordering::Acquire), 1);
    assert!(matches!(
        poll_future_with_waker(&mut b, &b_waker),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(rx.try_recv(), Some(2));
}

#[test]
#[should_panic(expected = "capacity > 0")]
fn zero_capacity_channel_panics() {
    let _ = channel::<u32>(0);
}

#[test]
fn max_capacity_channel_does_not_panic() {
    let (tx, mut rx) = channel::<u32>(usize::MAX);
    tx.try_send(7).expect("send succeeds");
    assert_eq!(rx.try_recv(), Some(7));
}

#[test]
fn dropped_granted_send_future_forwards_wakeup_after_mutex_poison() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let (tx, mut rx) = channel::<u32>(1);
    tx.try_send(0).expect("fill buffer");

    let b_wakes = Arc::new(AtomicUsize::new(0));
    let b_waker = Waker::from(Arc::new(CountingWake(Arc::clone(&b_wakes))));
    let mut a = tx.send(1);
    let mut b = tx.send(2);
    assert!(poll_future(&mut a).is_pending());
    assert!(poll_future_with_waker(&mut b, &b_waker).is_pending());

    let panic_waker = crate::sync::wait_queue::panicking_clone_waker();
    let mut poisoner = tx.send(3);
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            let _ = poll_future_with_waker(&mut poisoner, &panic_waker);
        }))
        .is_err()
    );
    assert!(tx.shared.is_poisoned());
    drop(poisoner);

    assert_eq!(rx.try_recv(), Some(0)); // grants `a`
    drop(a); // must forward wakeup to `b` even though mutex is poisoned

    assert_eq!(
        b_wakes.load(Ordering::Acquire),
        1,
        "dropped granted SendFuture on poisoned mutex must forward wakeup"
    );
    assert!(matches!(
        poll_future_with_waker(&mut b, &b_waker),
        Poll::Ready(Ok(()))
    ));
    assert_eq!(rx.try_recv(), Some(2));
}

#[test]
fn dropped_recv_future_deregisters_waiter_after_mutex_poison() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let (tx, mut rx) = channel::<u32>(1);
    let panic_waker = crate::sync::wait_queue::panicking_clone_waker();

    // Register a pending receiver, then poison `shared` via a panicking
    // `Waker::clone` during `poll_waiter` waker refresh.
    {
        let mut first_recv = rx.recv();
        assert!(poll_future(&mut first_recv).is_pending());
        assert!(
            catch_unwind(AssertUnwindSafe(|| {
                let _ = poll_future_with_waker(&mut first_recv, &panic_waker);
            }))
            .is_err()
        );
        assert!(tx.shared.is_poisoned());
        // Dropping `first_recv` must deregister its slot even on poisoned mutex;
        // otherwise `try_send` below wakes the leaked ghost slot instead of `second_recv`.
    }

    assert!(
        crate::sync::wait_queue::lock_unpoison(&tx.shared)
            .recv_waiters
            .is_empty(),
        "dropped RecvFuture on poisoned mutex must remove its waiter slot"
    );

    let second_wakes = Arc::new(AtomicUsize::new(0));
    let second_waker = Waker::from(Arc::new(CountingWake(Arc::clone(&second_wakes))));
    let mut second_recv = rx.recv();
    assert!(poll_future_with_waker(&mut second_recv, &second_waker).is_pending());

    tx.try_send(42).expect("send must succeed");
    assert_eq!(
        second_wakes.load(Ordering::Acquire),
        1,
        "live receiver must be woken rather than a leaked ghost slot"
    );
    assert!(matches!(
        poll_future_with_waker(&mut second_recv, &second_waker),
        Poll::Ready(Ok(42))
    ));
}
