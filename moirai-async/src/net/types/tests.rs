use super::ConnectionPool;
use std::net::SocketAddr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::task::{Context, Poll, Wake, Waker};

struct FlagWaker(AtomicBool);

impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::Release);
    }
}

#[test]
fn add_connection_reserved_preserves_total_count_atomically() {
    let pool = ConnectionPool::new(Some(2));
    let addr: SocketAddr = "127.0.0.1:8080".parse().expect("valid addr");
    assert!(pool.try_reserve());
    let first = pool.add_connection_reserved(addr);
    assert!(pool.try_reserve());
    let flag = Arc::new(FlagWaker(AtomicBool::new(false)));
    let waker = Waker::from(Arc::clone(&flag));
    let mut acquire = Box::pin(pool.acquire());
    assert!(matches!(
        acquire.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Pending
    ));
    let second = pool.add_connection_reserved(addr);
    {
        let state = pool.lock_state();
        assert_eq!(state.active.len() + state.reserved, 2);
        assert_eq!(state.reserved, 0);
    }
    assert!(pool.remove_connection(first));
    assert!(flag.0.load(Ordering::Acquire));
    assert!(matches!(
        acquire.as_mut().poll(&mut Context::from_waker(&waker)),
        Poll::Ready(())
    ));
    pool.cancel_reservation();
    assert!(pool.remove_connection(second));
    assert!(pool.has_capacity());
}

#[test]
fn concurrent_pool_conversions_never_over_admit() {
    let pool = Arc::new(ConnectionPool::new(Some(2)));
    let addr: SocketAddr = "127.0.0.1:9090".parse().expect("valid addr");
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let pool = Arc::clone(&pool);
            scope.spawn(move || {
                for i in 0..200 {
                    if pool.try_reserve() {
                        let state = pool.lock_state();
                        assert!(state.active.len() + state.reserved <= 2);
                        drop(state);
                        if i % 3 == 0 {
                            pool.cancel_reservation();
                        } else {
                            let id = pool.add_connection_reserved(addr);
                            assert!(pool.remove_connection(id));
                        }
                    }
                }
            });
        }
    });
    let state = pool.lock_state();
    assert_eq!(state.active.len(), 0);
    assert_eq!(state.reserved, 0);
}

#[test]
fn typed_byte_counters_round_trip_and_reject_out_of_range() {
    use super::{ConnectionStats, ServerStats, TcpServerStats, UdpSocketStats, UdpStats};
    use moirai_core::bytes::{ByteSize, ByteSizeError, MAX_BYTES, byte_size};

    let pool = ConnectionPool::new(None);
    let peer: SocketAddr = "127.0.0.1:9".parse().expect("socket address");
    let id = pool.add_connection(peer);
    pool.record_data(id, byte_size(7), byte_size(9))
        .expect("whole bytes");
    let info = pool
        .get_active_connections()
        .remove(&id)
        .expect("tracked connection");
    assert_eq!(info.data_received(), Ok(byte_size(7)));
    assert_eq!(info.data_sent(), Ok(byte_size(9)));

    // One and a half bytes is not a byte count; nothing is recorded.
    let partial = ByteSize::from_base(byte_size(1).into_base() + 4);
    assert_eq!(
        pool.record_data(id, partial, byte_size(1)),
        Err(ByteSizeError::NotWholeBytes)
    );
    assert_eq!(
        pool.get_active_connections()[&id].data_received(),
        Ok(byte_size(7)),
        "a rejected record leaves the counters unchanged"
    );
    assert!(matches!(
        ConnectionStats::from_data(byte_size(1), partial, 0, 0),
        Err(ByteSizeError::NotWholeBytes)
    ));
    let stats = ConnectionStats::from_data(byte_size(3), byte_size(4), 1, 2).expect("whole bytes");
    assert_eq!(
        (stats.data_read(), stats.data_written()),
        (Ok(byte_size(3)), Ok(byte_size(4)))
    );

    // The typed constructors and writers reject a partial byte the same way.
    let now = std::time::Instant::now();
    assert!(matches!(
        super::ConnectionInfo::from_data(peer, now, partial, byte_size(1), now),
        Err(ByteSizeError::NotWholeBytes)
    ));
    assert!(matches!(
        TcpServerStats::from_data(1, 1, byte_size(1), partial),
        Err(ByteSizeError::NotWholeBytes)
    ));
    assert!(matches!(
        UdpSocketStats::from_data(1, 1, partial, byte_size(1)),
        Err(ByteSizeError::NotWholeBytes)
    ));
    let live = ServerStats::default();
    live.record_received(byte_size(5)).expect("whole bytes");
    live.record_sent(byte_size(6)).expect("whole bytes");
    assert_eq!(
        live.record_received(partial),
        Err(ByteSizeError::NotWholeBytes)
    );
    assert_eq!(live.record_sent(partial), Err(ByteSizeError::NotWholeBytes));
    assert_eq!(
        (live.data_received(), live.data_sent()),
        (Ok(byte_size(5)), Ok(byte_size(6))),
        "a rejected record leaves the counters unchanged"
    );
    let live = UdpStats::default();
    live.record_received(byte_size(2)).expect("whole bytes");
    live.record_sent(byte_size(3)).expect("whole bytes");
    assert_eq!(
        live.record_received(partial),
        Err(ByteSizeError::NotWholeBytes)
    );
    assert_eq!(live.record_sent(partial), Err(ByteSizeError::NotWholeBytes));
    assert_eq!(
        (live.data_received(), live.data_sent()),
        (Ok(byte_size(2)), Ok(byte_size(3)))
    );

    let over = MAX_BYTES + 1;
    let server = ServerStats::default();
    server.bytes_received.store(over, Ordering::Relaxed);
    server.bytes_sent.store(MAX_BYTES, Ordering::Relaxed);
    assert_eq!(server.data_received(), Err(ByteSizeError::TooLarge));
    assert!(server.data_sent().is_ok());
    let snapshot: TcpServerStats = server.snapshot();
    assert_eq!(snapshot.data_received(), Err(ByteSizeError::TooLarge));
    assert!(snapshot.data_sent().is_ok());

    let udp = UdpStats::default();
    udp.bytes_sent.store(over, Ordering::Relaxed);
    assert_eq!(udp.data_sent(), Err(ByteSizeError::TooLarge));
    assert_eq!(udp.data_received(), Ok(byte_size(0)));
    let snapshot: UdpSocketStats = udp.snapshot();
    assert_eq!(snapshot.data_sent(), Err(ByteSizeError::TooLarge));
    assert_eq!(snapshot.data_received(), Ok(byte_size(0)));

    let stats = ConnectionStats::from_bytes(over, over, 0, 0);
    assert_eq!(stats.data_read(), Err(ByteSizeError::TooLarge));
    assert_eq!(stats.data_written(), Err(ByteSizeError::TooLarge));
}
