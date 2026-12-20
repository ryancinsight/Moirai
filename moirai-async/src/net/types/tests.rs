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
