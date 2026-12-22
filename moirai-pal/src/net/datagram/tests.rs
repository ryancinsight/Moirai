use super::*;
use crate::net::AsyncUdpSocket;
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawSocket;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Wake, Waker};

fn raw_id(socket: &AsyncUdpSocket) -> crate::RawFd {
    #[cfg(unix)]
    {
        socket.as_std().as_raw_fd()
    }
    #[cfg(windows)]
    {
        socket.as_std().as_raw_socket() as crate::RawFd
    }
}
use std::time::Duration;

#[derive(Default)]
struct CountWake(AtomicUsize);

impl Wake for CountWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}

#[test]
fn shared_waiters_preserve_notifications_and_cancellation() {
    let reactor = IoReactor::new().expect("reactor");
    reactor.with_active(|| {
        let socket = AsyncUdpSocket::from_std(UdpSocket::bind("127.0.0.1:0").expect("socket"))
            .expect("nonblocking socket");
        let mut first = socket.writable();
        let mut second = socket.writable();
        let first_wake = Arc::new(CountWake::default());
        let second_wake = Arc::new(CountWake::default());
        let first_waker = Waker::from(Arc::clone(&first_wake));
        let second_waker = Waker::from(Arc::clone(&second_wake));
        assert!(
            first
                .poll_ready(&mut Context::from_waker(&first_waker))
                .is_pending()
        );
        assert!(
            second
                .poll_ready(&mut Context::from_waker(&second_waker))
                .is_pending()
        );
        assert!(reactor.platform_reactor.has_registration(raw_id(&socket)));
        reactor
            .run_iteration(Some(Duration::from_secs(1)))
            .expect("dispatch writable");
        assert_eq!(first_wake.0.load(Ordering::Relaxed), 1);
        assert_eq!(second_wake.0.load(Ordering::Relaxed), 1);
        assert!(matches!(
            first.poll_ready(&mut Context::from_waker(&first_waker)),
            Poll::Ready(Ok(()))
        ));
        // Rearm first, then consume second's old notification. The old event
        // must not retire the new registration and strand first.
        assert!(
            first
                .poll_ready(&mut Context::from_waker(&first_waker))
                .is_pending()
        );
        assert!(matches!(
            second.poll_ready(&mut Context::from_waker(&second_waker)),
            Poll::Ready(Ok(()))
        ));
        assert!(reactor.platform_reactor.has_registration(raw_id(&socket)));
        drop(second);
        assert!(reactor.platform_reactor.has_registration(raw_id(&socket)));
        reactor
            .run_iteration(Some(Duration::from_secs(1)))
            .expect("dispatch rearmed writable");
        assert_eq!(first_wake.0.load(Ordering::Relaxed), 2);
        drop(first);
        assert!(!reactor.platform_reactor.has_registration(raw_id(&socket)));
    });
}

#[test]
fn batched_receive_rearms_and_preserves_payload_and_address() {
    let reactor = IoReactor::new().expect("reactor");
    reactor.with_active(|| {
        let socket = AsyncUdpSocket::from_std(UdpSocket::bind("127.0.0.1:0").expect("receiver"))
            .expect("nonblocking receiver");
        let sender = UdpSocket::bind("127.0.0.1:0").expect("sender");
        let mut poller = socket.recv_poller();
        let wake = Waker::from(Arc::new(CountWake::default()));
        let mut cx = Context::from_waker(&wake);
        let mut bytes = [0; 37];
        assert!(
            poller
                .poll_io(&mut cx, || socket.as_std().recv_from(&mut bytes))
                .is_pending()
        );
        let expected: Vec<_> = (0..37).map(|index| index * 7 % 251).collect();
        assert_eq!(
            sender
                .send_to(&expected, socket.local_addr().expect("receiver address"))
                .expect("send"),
            expected.len()
        );
        reactor
            .run_iteration(Some(Duration::from_secs(1)))
            .expect("dispatch readable");
        let Poll::Ready(Ok((length, address))) =
            poller.poll_io(&mut cx, || socket.as_std().recv_from(&mut bytes))
        else {
            panic!("receive must produce a datagram");
        };
        assert_eq!(&bytes[..length], expected);
        assert_eq!(address, sender.local_addr().expect("sender address"));
        assert!(
            poller
                .poll_io(&mut cx, || socket.as_std().recv_from(&mut bytes))
                .is_pending()
        );
        drop(poller);
        assert!(!reactor.platform_reactor.has_registration(raw_id(&socket)));
    });
}

#[test]
fn late_subscriber_arms_fresh_readiness_without_consuming_old_hint() {
    let reactor = IoReactor::new().expect("reactor");
    reactor.with_active(|| {
        let socket = AsyncUdpSocket::from_std(UdpSocket::bind("127.0.0.1:0").expect("socket"))
            .expect("nonblocking socket");
        let mut first = socket.writable();
        let first_wake = Arc::new(CountWake::default());
        let first_waker = Waker::from(Arc::clone(&first_wake));
        let mut first_cx = Context::from_waker(&first_waker);
        assert!(first.poll_ready(&mut first_cx).is_pending());
        reactor
            .run_iteration(Some(Duration::from_secs(1)))
            .expect("first dispatch");
        assert_eq!(first_wake.0.load(Ordering::Relaxed), 1);
        let mut late = socket.writable();
        let late_wake = Arc::new(CountWake::default());
        let late_waker = Waker::from(Arc::clone(&late_wake));
        let mut late_cx = Context::from_waker(&late_waker);
        assert!(late.poll_ready(&mut late_cx).is_pending());
        assert!(matches!(
            first.poll_ready(&mut first_cx),
            Poll::Ready(Ok(()))
        ));
        assert!(reactor.platform_reactor.has_registration(raw_id(&socket)));
        reactor
            .run_iteration(Some(Duration::from_secs(1)))
            .expect("late dispatch");
        assert_eq!(late_wake.0.load(Ordering::Relaxed), 1);
        assert!(matches!(late.poll_ready(&mut late_cx), Poll::Ready(Ok(()))));
    });
}
