//! Single-use channel ownership and wake regressions.
#![allow(clippy::unwrap_used, reason = "test scope")]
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
    channel: std::sync::Weak<Channel<u32>>,
    wakes: Arc<std::sync::atomic::AtomicUsize>,
    dropped: Arc<std::sync::atomic::AtomicBool>,
}

impl std::task::Wake for ReentrantWaker {
    fn wake(self: Arc<Self>) {
        let channel = self.channel.upgrade().expect("receiver owns the channel");
        assert!(
            channel.inner.try_lock().is_ok(),
            "wake must run outside the lock"
        );
        self.wakes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for ReentrantWaker {
    fn drop(&mut self) {
        let channel = self.channel.upgrade().expect("receiver owns the channel");
        assert!(
            channel.inner.try_lock().is_ok(),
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

#[test]
fn sender_observes_close_and_retires_registrations_outside_the_lock() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    for close in [true, false] {
        let (mut sender, mut receiver) = channel();
        let wakes = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicBool::new(false));
        let waker = Waker::from(Arc::new(ReentrantWaker {
            channel: Arc::downgrade(receiver.shared.as_ref().expect("channel")),
            wakes: wakes.clone(),
            dropped: dropped.clone(),
        }));
        assert!(
            sender
                .poll_closed(&mut Context::from_waker(&waker))
                .is_pending()
        );
        drop(waker);
        if close {
            receiver.close();
            assert!(
                sender
                    .poll_closed(&mut Context::from_waker(Waker::noop()))
                    .is_ready()
            );
        } else {
            sender.send(41).expect("open");
            assert_eq!(receiver.try_recv(), Some(41));
        }
        assert_eq!(wakes.load(Ordering::Relaxed), usize::from(close));
        assert!(dropped.load(Ordering::Relaxed));
    }
}
