use super::*;
use futures::executor::block_on;
use std::future::Future;
use std::io::{Read, Write};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawSocket;
use std::time::Duration;

const MAX_SELF_WAKE_POLLS: usize = 100_000;

#[cfg(unix)]
fn raw_id(socket: &impl AsRawFd) -> crate::RawFd {
    socket.as_raw_fd()
}

#[cfg(windows)]
fn raw_id(socket: &impl AsRawSocket) -> crate::RawFd {
    socket.as_raw_socket() as crate::RawFd
}

fn poll_until_ready<F>(mut future: std::pin::Pin<&mut F>, context: &mut Context<'_>) -> F::Output
where
    F: Future,
{
    for _ in 0..MAX_SELF_WAKE_POLLS {
        if let Poll::Ready(output) = future.as_mut().poll(context) {
            return output;
        }
        std::thread::yield_now();
    }
    panic!("self-wake operation did not resolve within the poll bound");
}

#[test]
fn tcp_accept_read_write_self_wakes_without_active_reactor() {
    // Suppress the global reactor for this thread, so `accept`/`read`/
    // `write` make progress only via the `wake_without_active_reactor`
    // self-wake fallback (busy-poll). Polling before the client exists
    // deterministically exercises the initial `WouldBlock` path; the
    // client is started only after that pending event is observed.
    IoReactor::with_reactor_disabled(|| {
        assert!(
            IoReactor::with_current(|reactor| reactor.is_none()),
            "self-wake path requires no active reactor"
        );
        block_on(async {
            let listener =
                AsyncTcpListener::bind("127.0.0.1:0".parse().expect("loopback address must parse"))
                    .await
                    .expect("listener bind must succeed");
            let addr = listener.local_addr().expect("listener address must exist");

            let (mut stream, peer, client) = {
                let noop_waker = futures::task::noop_waker();
                let mut context = Context::from_waker(&noop_waker);
                let mut accept = std::pin::pin!(listener.accept());
                assert!(matches!(accept.as_mut().poll(&mut context), Poll::Pending));

                let client = std::thread::spawn(move || {
                    let mut stream =
                        StdTcpStream::connect(addr).expect("client connection must succeed");
                    stream
                        .set_read_timeout(Some(Duration::from_secs(2)))
                        .expect("client read timeout must be set");
                    stream
                        .set_write_timeout(Some(Duration::from_secs(2)))
                        .expect("client write timeout must be set");
                    stream
                        .write_all(b"ping")
                        .expect("client write must succeed");

                    let mut echo = [0_u8; 4];
                    stream
                        .read_exact(&mut echo)
                        .expect("client echo must be readable");
                    assert_eq!(&echo, b"pong");
                });

                let (stream, peer) =
                    poll_until_ready(accept.as_mut(), &mut context).expect("accept must complete");
                (stream, peer, client)
            };
            assert_eq!(peer.ip(), addr.ip());

            let mut inbound = [0_u8; 4];
            let read = stream.read(&mut inbound).await.expect("read must complete");
            assert_eq!(read, 4);
            assert_eq!(&inbound, b"ping");

            let mut written = 0;
            while written < 4 {
                let n = stream
                    .write(&b"pong"[written..])
                    .await
                    .expect("write must complete");
                assert_ne!(n, 0);
                written += n;
            }

            client.join().expect("client thread must complete");
        });
    });
}

#[test]
fn udp_recv_self_wakes_without_active_reactor() {
    // As above: with the global reactor suppressed, `recv_from` completes
    // only through the self-wake busy-poll fallback.
    IoReactor::with_reactor_disabled(|| {
        assert!(
            IoReactor::with_current(|reactor| reactor.is_none()),
            "self-wake path requires no active reactor"
        );
        block_on(async {
            let receiver =
                AsyncUdpSocket::bind("127.0.0.1:0".parse().expect("loopback address must parse"))
                    .await
                    .expect("receiver bind must succeed");
            let target = receiver.local_addr().expect("receiver address must exist");

            let noop_waker = futures::task::noop_waker();
            let mut context = Context::from_waker(&noop_waker);
            let mut buf = [0_u8; 16];
            let (result, sender) = {
                let mut receive = std::pin::pin!(receiver.recv_from(&mut buf));
                assert!(matches!(receive.as_mut().poll(&mut context), Poll::Pending));

                // Publish the sender only after the first poll observes
                // WouldBlock. Otherwise a fast localhost datagram can arrive
                // before that poll and turn the assertion into a race.
                let sender = std::thread::spawn(move || {
                    let socket =
                        std::net::UdpSocket::bind("127.0.0.1:0").expect("sender bind must succeed");
                    let sent = socket
                        .send_to(b"datagram", target)
                        .expect("datagram send must succeed");
                    assert_eq!(sent, 8);
                });

                let result = poll_until_ready(receive.as_mut(), &mut context);
                (result, sender)
            };
            let (received, _peer) = result.expect("recv_from must complete");
            assert_eq!(received, 8);
            assert_eq!(&buf[..received], b"datagram");

            sender.join().expect("sender thread must complete");
        });
    });
}

#[test]
fn dropping_owned_recv_future_retires_only_its_waiter() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _test = tracing::info_span!("owned_receive_cancellation").entered();
    let reactor = IoReactor::new().expect("reactor");
    let socket = block_on(AsyncUdpSocket::bind(
        "127.0.0.1:0".parse().expect("loopback address"),
    ))
    .expect("receiver bind");
    let fd = raw_id(&*socket.inner);
    let noop = futures::task::noop_waker();
    let mut context = Context::from_waker(&noop);
    let mut buffer = [0_u8; 8];
    {
        let mut receive = std::pin::pin!(socket.recv_from(&mut buffer));
        reactor.with_active(|| {
            assert!(matches!(receive.as_mut().poll(&mut context), Poll::Pending));
        });
    }
    assert!(
        !reactor
            .registered_fds
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .contains_key(&crate::reactor::core::FdKey::from(fd))
    );
    assert!(!reactor.platform_reactor.has_registration(fd));

    let sender = std::net::UdpSocket::bind("127.0.0.1:0").expect("sender bind");
    assert_eq!(
        sender
            .send_to(b"survives", socket.local_addr().expect("receiver address"))
            .expect("send replacement payload"),
        8
    );
    let received = {
        let mut receive = std::pin::pin!(socket.recv_from(&mut buffer));
        // send_to does not promise the receiver's first poll is Ready. Drive
        // the real readiness reactor under the suite's 60-second budget,
        // preserving the cancellation and exact-payload oracles on Darwin.
        let deadline = std::time::Instant::now() + Duration::from_secs(60);
        tracing::info_span!("act").in_scope(|| {
            loop {
                match reactor.with_active(|| receive.as_mut().poll(&mut context)) {
                    Poll::Ready(result) => break result.expect("replacement receive").0,
                    Poll::Pending => {
                        let remaining = deadline
                            .checked_duration_since(std::time::Instant::now())
                            .expect("replacement receive exceeds verification budget");
                        reactor
                            .run_iteration(Some(remaining))
                            .expect("replacement readiness delivery");
                    }
                }
            }
        })
    };
    tracing::info_span!("assert").in_scope(|| {
        assert_eq!(received, 8);
        assert_eq!(&buffer, b"survives");
        assert!(!reactor.platform_reactor.has_registration(fd));
        assert!(
            !reactor
                .registered_fds
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .contains_key(&crate::reactor::core::FdKey::from(fd))
        );
    });
}

#[test]
fn dropping_polled_stream_retires_waiter_before_socket() {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("listener bind");
    let client = StdTcpStream::connect(listener.local_addr().expect("listener address"))
        .expect("client connect");
    let (server, _) = listener.accept().expect("server accept");
    let mut stream = AsyncTcpStream::from_std(server).expect("async stream");
    let fd = raw_id(&*stream.inner);
    let reactor_a = IoReactor::new().expect("reactor A");
    let reactor_b = IoReactor::new().expect("reactor B");
    let noop = futures::task::noop_waker();
    let mut context = Context::from_waker(&noop);
    let mut byte = [0_u8; 1];
    reactor_a.with_active(|| {
        assert!(matches!(
            stream.poll_read(&mut context, &mut byte),
            Poll::Pending
        ));
    });
    reactor_b.with_active(|| drop(stream));
    assert!(
        !reactor_a
            .registered_fds
            .lock()
            .unwrap_or_else(|poison| poison.into_inner())
            .contains_key(&crate::reactor::core::FdKey::from(fd))
    );
    assert!(!reactor_a.platform_reactor.has_registration(fd));
    drop(client);
}

/// Waker that counts wake-ups, so a test observes how often a pending
/// operation is told to re-poll.
struct WakeCounter(std::sync::atomic::AtomicUsize);

impl WakeCounter {
    fn new() -> Arc<Self> {
        Arc::new(Self(std::sync::atomic::AtomicUsize::new(0)))
    }

    fn count(&self) -> usize {
        self.0.load(std::sync::atomic::Ordering::Relaxed)
    }
}

impl std::task::Wake for WakeCounter {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

fn connected_pair() -> (AsyncTcpStream, StdTcpStream) {
    let listener = StdTcpListener::bind("127.0.0.1:0").expect("listener bind");
    let peer = StdTcpStream::connect(listener.local_addr().expect("listener address"))
        .expect("client connect");
    let (server, _) = listener.accept().expect("server accept");
    (
        AsyncTcpStream::from_std(server).expect("async stream"),
        peer,
    )
}

#[test]
fn tcp_vectored_write_delivers_each_slice_in_order() {
    let (mut stream, mut peer) = connected_pair();
    peer.set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set peer read timeout");
    let mut remaining = &mut [IoSlice::new(b"head"), IoSlice::new(b"body")][..];
    block_on(async {
        while !remaining.is_empty() {
            let written = std::future::poll_fn(|cx| stream.poll_write_vectored(cx, remaining))
                .await
                .expect("vectored write");
            assert_ne!(written, 0);
            IoSlice::advance_slices(&mut remaining, written);
        }
    });
    let mut received = [0; 8];
    peer.read_exact(&mut received).expect("read both slices");
    assert_eq!(&received, b"headbody");
}

#[test]
fn self_wake_fallback_wakes_once_per_pending_poll() {
    // Without an active reactor every `WouldBlock` poll re-wakes its own task:
    // N pending polls produce N wakes however long the socket stays idle.
    const POLLS: usize = 1_000;
    let (mut stream, peer) = connected_pair();
    let counter = WakeCounter::new();
    let waker = std::task::Waker::from(Arc::clone(&counter));
    let mut context = Context::from_waker(&waker);
    let mut byte = [0_u8; 1];
    IoReactor::with_reactor_disabled(|| {
        for _ in 0..POLLS {
            assert!(matches!(
                stream.poll_read(&mut context, &mut byte),
                Poll::Pending
            ));
        }
    });
    assert_eq!(counter.count(), POLLS);
    drop(peer);
}

#[test]
fn reactor_readiness_wakes_an_idle_read_exactly_once() {
    // With a reactor the idle read registers once and is woken only by
    // readiness: zero wakes over any number of idle reactor iterations, then
    // one wake when the peer writes.
    const IDLE_ITERATIONS: usize = 1_000;
    let (mut stream, mut peer) = connected_pair();
    let counter = WakeCounter::new();
    let waker = std::task::Waker::from(Arc::clone(&counter));
    let mut context = Context::from_waker(&waker);
    let mut byte = [0_u8; 1];
    let reactor = IoReactor::new().expect("reactor must build");
    reactor.with_active(|| {
        assert!(matches!(
            stream.poll_read(&mut context, &mut byte),
            Poll::Pending
        ));
        for _ in 0..IDLE_ITERATIONS {
            reactor
                .run_iteration(Some(Duration::ZERO))
                .expect("idle iteration must succeed");
        }
        assert_eq!(counter.count(), 0);

        peer.write_all(b"x").expect("peer write");
        reactor
            .run_iteration(Some(Duration::from_secs(5)))
            .expect("readiness iteration must succeed");
        assert_eq!(counter.count(), 1);
        assert!(matches!(
            stream.poll_read(&mut context, &mut byte),
            Poll::Ready(Ok(1))
        ));
        assert_eq!(&byte, b"x");
    });
}

// A deadline bounds the driver, not the socket futures: never poll a parked
// future until its own waker has been notified. A timer on the future would
// mask a lost readiness registration (#787).
fn drive_until_woken(reactor: &IoReactor, counters: &[&WakeCounter]) {
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while counters.iter().any(|counter| counter.count() == 0) {
        let remaining = deadline
            .checked_duration_since(std::time::Instant::now())
            .expect("each parked socket waiter must receive readiness");
        reactor
            .run_iteration(Some(remaining))
            .expect("readiness dispatch");
    }
}

#[test]
fn concurrent_tcp_accepts_receive_independent_readiness() {
    let reactor = IoReactor::new().expect("reactor");
    let listener = block_on(AsyncTcpListener::bind(
        "127.0.0.1:0".parse().expect("loopback"),
    ))
    .expect("listener");
    let addr = listener.local_addr().expect("address");
    let a = WakeCounter::new();
    let b = WakeCounter::new();
    let aw = std::task::Waker::from(Arc::clone(&a));
    let bw = std::task::Waker::from(Arc::clone(&b));
    let mut ac = Context::from_waker(&aw);
    let mut bc = Context::from_waker(&bw);
    let mut first = std::pin::pin!(listener.accept());
    let mut second = std::pin::pin!(listener.accept());
    reactor.with_active(|| {
        assert!(first.as_mut().poll(&mut ac).is_pending());
        assert!(second.as_mut().poll(&mut bc).is_pending());
        reactor
            .run_iteration(Some(Duration::ZERO))
            .expect("idle dispatch");
        assert_eq!((a.count(), b.count()), (0, 0));
        let client_a = StdTcpStream::connect(addr).expect("first client");
        let client_b = StdTcpStream::connect(addr).expect("second client");
        drive_until_woken(&reactor, &[&a, &b]);
        let Poll::Ready(Ok((_, peer_a))) = first.as_mut().poll(&mut ac) else {
            panic!("first accept must complete");
        };
        let Poll::Ready(Ok((_, peer_b))) = second.as_mut().poll(&mut bc) else {
            panic!("second accept must complete");
        };
        let mut actual = [peer_a, peer_b];
        let mut expected = [
            client_a.local_addr().expect("first client address"),
            client_b.local_addr().expect("second client address"),
        ];
        actual.sort_unstable();
        expected.sort_unstable();
        assert_eq!(actual, expected);
    });
}

#[test]
fn concurrent_udp_receives_receive_independent_readiness() {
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
        let mut first = std::pin::pin!(receiver.recv_from(&mut aa));
        let mut second = std::pin::pin!(receiver.recv_from(&mut bb));
        assert!(first.as_mut().poll(&mut ac).is_pending());
        assert!(second.as_mut().poll(&mut bc).is_pending());
        reactor
            .run_iteration(Some(Duration::ZERO))
            .expect("idle dispatch");
        assert_eq!((a.count(), b.count()), (0, 0));
        sender.send_to(b"a", addr).expect("first datagram");
        sender.send_to(b"b", addr).expect("second datagram");
        drive_until_woken(&reactor, &[&a, &b]);
        let peer = sender.local_addr().expect("sender address");
        assert!(matches!(first.as_mut().poll(&mut ac), Poll::Ready(Ok((1, p))) if p == peer));
        assert!(matches!(second.as_mut().poll(&mut bc), Poll::Ready(Ok((1, p))) if p == peer));
    });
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
        while b.count() == before {
            let remaining = deadline
                .checked_duration_since(std::time::Instant::now())
                .expect("rearmed batched receive must wake");
            reactor
                .run_iteration(Some(remaining))
                .expect("readiness dispatch");
        }
        assert!(matches!(
            batched.poll_io(&mut bc, || receiver.as_std().recv_from(&mut bb)),
            Poll::Ready(Ok((1, _)))
        ));
    });
    assert_eq!(aa, *b"a");
    assert_eq!(bb, *b"b");
}
