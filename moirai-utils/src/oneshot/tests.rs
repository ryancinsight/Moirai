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
    channel: std::sync::Weak<state::Channel<u32>>,
    wakes: Arc<std::sync::atomic::AtomicUsize>,
    dropped: Arc<std::sync::atomic::AtomicBool>,
}

impl std::task::Wake for ReentrantWaker {
    fn wake(self: Arc<Self>) {
        let channel = self.channel.upgrade().expect("receiver owns the channel");
        assert!(
            !channel.has_locked_slot(),
            "wake must run outside the slot lock"
        );
        self.wakes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

impl Drop for ReentrantWaker {
    fn drop(&mut self) {
        let channel = self.channel.upgrade().expect("receiver owns the channel");
        assert!(
            !channel.has_locked_slot(),
            "waker drop must run outside the slot lock"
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

#[test]
fn public_api_bounds_and_concurrent_races() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Sender<core::cell::Cell<u32>>>();
    assert_send_sync::<Receiver<core::cell::Cell<u32>>>();
    struct Tracked(Arc<AtomicUsize>, Arc<AtomicUsize>);
    impl std::task::Wake for Tracked {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    impl Drop for Tracked {
        fn drop(&mut self) {
            self.1.fetch_add(1, Ordering::Relaxed);
        }
    }
    let tracked = || {
        let (w, d) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        (
            Waker::from(Arc::new(Tracked(Arc::clone(&w), Arc::clone(&d)))),
            w,
            d,
        )
    };
    let iters = if cfg!(miri) { 8 } else { 64 };
    for i in 0..iters {
        // 1. concurrent send vs poll_recv waker replacement
        let (tx, mut rx) = channel();
        let ((k1, _, d1), (k2, _, d2)) = (tracked(), tracked());
        assert!(rx.poll_recv(&mut Context::from_waker(&k1)).is_pending());
        let got = std::thread::scope(|s| {
            let t = s.spawn(move || tx.send(i));
            match rx.poll_recv(&mut Context::from_waker(&k2)) {
                Poll::Ready(v) => v.unwrap(),
                Poll::Pending => rx.try_recv().unwrap_or_else(|| {
                    t.join().unwrap().unwrap();
                    rx.try_recv().unwrap()
                }),
            }
        });
        drop((k1, k2));
        assert_eq!(
            (got, d1.load(Ordering::Relaxed), d2.load(Ordering::Relaxed)),
            (i, 1, 1)
        );
        // 2. concurrent poll_closed vs close
        let (mut tx, mut rx) = channel::<u32>();
        let (k, w, d) = tracked();
        let ready = std::thread::scope(|s| {
            s.spawn(move || rx.close());
            tx.poll_closed(&mut Context::from_waker(&k)).is_ready()
        });
        drop((tx, k));
        assert!(ready || w.load(Ordering::Relaxed) == 1);
        assert_eq!(d.load(Ordering::Relaxed), 1);
        // 3. concurrent Sender::drop vs RecvFuture::drop
        let (tx, mut rx) = channel::<u32>();
        let (k, _, d) = tracked();
        let mut fut = rx.recv();
        assert!(
            Pin::new(&mut fut)
                .poll(&mut Context::from_waker(&k))
                .is_pending()
        );
        drop(k);
        std::thread::scope(|s| {
            s.spawn(move || drop(tx));
            s.spawn(move || drop(fut));
        });
        assert_eq!(d.load(Ordering::Relaxed), 1);
    }
}
