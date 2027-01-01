//! UDP readiness, cancellation and rearming on shared sockets.
use super::*;

#[test]
fn concurrent_udp_receives_receive_independent_readiness() {
    receive_pair::<false>();
}

#[test]
fn second_udp_waiter_rearms_after_the_first_consumes_readiness() {
    receive_pair::<true>();
}

fn receive_pair<const STAGGERED: bool>() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .without_time()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let arrange = tracing::info_span!("arrange", staggered = STAGGERED).entered();
    let reactor = IoReactor::new().expect("reactor");
    let receiver = block_on(AsyncUdpSocket::bind(
        "127.0.0.1:0".parse().expect("loopback"),
    ))
    .expect("receiver");
    let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender");
    let addr = receiver.local_addr().expect("receiver address");
    let a = WakeCounter::new();
    let b = WakeCounter::new();
    let aw = std::task::Waker::from(Arc::clone(&a));
    let bw = std::task::Waker::from(Arc::clone(&b));
    let mut ac = Context::from_waker(&aw);
    let mut bc = Context::from_waker(&bw);
    let mut aa = [0_u8; 1];
    let mut bb = [0_u8; 1];
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    reactor.with_active(|| {
        let mut first = std::pin::pin!(receiver.recv_from(&mut aa));
        let mut second = std::pin::pin!(receiver.recv_from(&mut bb));
        assert!(first.as_mut().poll(&mut ac).is_pending());
        assert!(second.as_mut().poll(&mut bc).is_pending());
        reactor
            .run_iteration(Some(Duration::ZERO))
            .expect("idle dispatch");
        assert_eq!((a.count(), b.count()), (0, 0));
        sender.send_to(b"a", addr).expect("first datagram");
        if !STAGGERED {
            sender.send_to(b"b", addr).expect("second datagram");
        }
        drive_until_woken(&reactor, &[&a, &b]);
        let peer = sender.local_addr().expect("sender address");
        assert!(matches!(first.as_mut().poll(&mut ac), Poll::Ready(Ok((1, p))) if p == peer));
        // Readiness grants a chance to receive, not a reserved datagram.
        // Both registrations can fire for one packet. If the first consumes
        // it, only a *new* wake permits polling the second receiver again.
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut before = b.count();
        let mut next = second.as_mut().poll(&mut bc);
        if STAGGERED {
            assert!(next.is_pending());
            assert_eq!(b.count(), before, "no self-wake on rearm");
            sender.send_to(b"b", addr).expect("second datagram");
        }
        while next.is_pending() {
            assert_eq!(b.count(), before, "no self-wake on rearm");
            drive_until(&reactor, deadline, || b.count() > before);
            before = b.count();
            next = second.as_mut().poll(&mut bc);
        }
        assert!(matches!(next, Poll::Ready(Ok((1, p))) if p == peer));
    });
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    let mut actual = [aa[0], bb[0]];
    actual.sort_unstable();
    assert_eq!(actual, *b"ab");
}

#[test]
fn cancelling_latest_udp_receive_preserves_earlier_waiter() {
    let reactor = IoReactor::new().expect("reactor");
    let receiver = block_on(AsyncUdpSocket::bind(
        "127.0.0.1:0".parse().expect("loopback"),
    ))
    .expect("receiver");
    let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender");
    let a = WakeCounter::new();
    let b = WakeCounter::new();
    let aw = std::task::Waker::from(Arc::clone(&a));
    let bw = std::task::Waker::from(Arc::clone(&b));
    let mut ac = Context::from_waker(&aw);
    let mut bc = Context::from_waker(&bw);
    let mut aa = [0_u8; 1];
    let mut bb = [0_u8; 1];
    reactor.with_active(|| {
        let mut first = std::pin::pin!(receiver.recv_from(&mut aa));
        assert!(first.as_mut().poll(&mut ac).is_pending());
        {
            let mut cancelled = std::pin::pin!(receiver.recv_from(&mut bb));
            assert!(cancelled.as_mut().poll(&mut bc).is_pending());
        }
        sender
            .send_to(b"x", receiver.local_addr().expect("receiver address"))
            .expect("datagram");
        drive_until_woken(&reactor, &[&a]);
        assert_eq!(b.count(), 0, "cancelled waiter must not be woken");
        assert!(matches!(
            first.as_mut().poll(&mut ac),
            Poll::Ready(Ok((1, _)))
        ));
    });
    assert_eq!(aa, *b"x");
    assert_eq!(bb, [0]);
}

// This is a deterministic writable backpressure seam for the exact helper
// used by send_to. Real UDP send buffers cannot be forced to WouldBlock
// portably: several kernels discard datagrams instead of blocking.
#[test]
fn concurrent_udp_send_readiness_preserves_payloads() {
    let reactor = IoReactor::new().expect("reactor");
    let sender = block_on(AsyncUdpSocket::bind(
        "127.0.0.1:0".parse().expect("loopback"),
    ))
    .expect("sender");
    let receiver = std::net::UdpSocket::bind("127.0.0.1:0").expect("receiver");
    receiver
        .set_read_timeout(Some(Duration::from_secs(5)))
        .expect("read deadline");
    let target = receiver.local_addr().expect("target");
    let a = WakeCounter::new();
    let b = WakeCounter::new();
    let aw = std::task::Waker::from(Arc::clone(&a));
    let bw = std::task::Waker::from(Arc::clone(&b));
    let mut ac = Context::from_waker(&aw);
    let mut bc = Context::from_waker(&bw);
    let mut first = None;
    let mut second = None;
    let owner = SocketLease::from(&sender.inner);
    reactor.with_active(|| {
        assert!(
            poll_ready_op::<usize>(
                &mut ac,
                owner.clone(),
                Interest::WRITABLE,
                &mut first,
                || Err(io::ErrorKind::WouldBlock.into()),
            )
            .is_pending()
        );
        assert!(
            poll_ready_op::<usize>(
                &mut bc,
                owner.clone(),
                Interest::WRITABLE,
                &mut second,
                || Err(io::ErrorKind::WouldBlock.into()),
            )
            .is_pending()
        );
        drive_until_woken(&reactor, &[&a, &b]);
        assert!(matches!(
            poll_ready_op(
                &mut ac,
                owner.clone(),
                Interest::WRITABLE,
                &mut first,
                || sender.inner.send_to(b"a", target),
            ),
            Poll::Ready(Ok(1))
        ));
        assert!(matches!(
            poll_ready_op(&mut bc, owner, Interest::WRITABLE, &mut second, || sender
                .inner
                .send_to(b"b", target),),
            Poll::Ready(Ok(1))
        ));
    });
    let mut actual = [0_u8; 2];
    for item in &mut actual {
        let mut payload = [0_u8; 1];
        assert_eq!(receiver.recv_from(&mut payload).expect("datagram").0, 1);
        *item = payload[0];
    }
    actual.sort_unstable();
    assert_eq!(actual, *b"ab");
}

#[test]
fn ordinary_udp_receive_and_batched_poller_share_readiness() {
    let reactor = IoReactor::new().expect("reactor");
    let receiver = block_on(AsyncUdpSocket::bind(
        "127.0.0.1:0".parse().expect("loopback"),
    ))
    .expect("receiver");
    let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender");
    let addr = receiver.local_addr().expect("receiver address");
    let a = WakeCounter::new();
    let b = WakeCounter::new();
    let aw = std::task::Waker::from(Arc::clone(&a));
    let bw = std::task::Waker::from(Arc::clone(&b));
    let mut ac = Context::from_waker(&aw);
    let mut bc = Context::from_waker(&bw);
    let mut aa = [0_u8; 1];
    let mut bb = [0_u8; 1];
    reactor.with_active(|| {
        let mut ordinary = std::pin::pin!(receiver.recv_from(&mut aa));
        let mut batched = receiver.recv_poller();
        assert!(ordinary.as_mut().poll(&mut ac).is_pending());
        assert!(
            batched
                .poll_io(&mut bc, || receiver.as_std().recv_from(&mut bb))
                .is_pending()
        );
        sender.send_to(b"a", addr).expect("first datagram");
        drive_until_woken(&reactor, &[&a, &b]);
        assert!(matches!(
            ordinary.as_mut().poll(&mut ac),
            Poll::Ready(Ok((1, _)))
        ));
        // The first consumer drained the only available packet. The other
        // waiter must re-arm without a self-wake or an unrelated timer.
        assert!(
            batched
                .poll_io(&mut bc, || receiver.as_std().recv_from(&mut bb))
                .is_pending()
        );
        let before = b.count();
        assert_eq!(before, 1);
        sender.send_to(b"b", addr).expect("second datagram");
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        drive_until(&reactor, deadline, || b.count() > before);
        assert!(matches!(
            batched.poll_io(&mut bc, || receiver.as_std().recv_from(&mut bb)),
            Poll::Ready(Ok((1, _)))
        ));
    });
    assert_eq!(aa, *b"a");
    assert_eq!(bb, *b"b");
}
