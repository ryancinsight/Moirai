//! Shared waiter fan-out, cancellation, generation and failure regressions.
use super::super::core::IoReactor;
use super::super::waiter_cancellation::WaiterCancellation;
use super::harness::{
    InjectedDriverFailure, LockObservingWake, WakeCount, assert_injected_driver_source,
    socket_to_raw,
};
use crate::{Event, Interest};
use std::net::UdpSocket;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::Waker;
use std::time::Duration;

fn register(
    reactor: &IoReactor,
    socket: &Arc<UdpSocket>,
    interest: Interest,
    waker: Waker,
) -> WaiterCancellation {
    let fd = socket_to_raw(socket);
    #[cfg(unix)]
    let result = reactor.register_owned_waker(fd, interest, waker);
    #[cfg(windows)]
    let result = reactor.register_owned_waker(
        fd,
        interest,
        waker,
        super::super::socket_owner::SocketLease::from(socket),
    );
    result.expect("owned waiter")
}

fn socket() -> Arc<UdpSocket> {
    let socket = Arc::new(UdpSocket::bind("127.0.0.1:0").expect("socket"));
    socket.set_nonblocking(true).expect("nonblocking");
    socket
}

#[test]
fn shared_waiters_cancel_one_and_wake_each_remaining_direction() {
    let reactor = IoReactor::new().expect("reactor");
    let socket = socket();
    let fd = socket_to_raw(&socket);
    let counts: Vec<_> = (0..8).map(|_| Arc::new(WakeCount::default())).collect();
    let mut tokens: Vec<_> = counts
        .iter()
        .enumerate()
        .map(|(index, count)| {
            Some(register(
                &reactor,
                &socket,
                if index < 6 {
                    Interest::READABLE
                } else {
                    Interest::WRITABLE
                },
                Waker::from(Arc::clone(count)),
            ))
        })
        .collect();
    drop(tokens[0].take());
    drop(tokens[3].take());
    drop(tokens[5].take());
    reactor
        .wake_fd_waiters(Event {
            fd,
            readable: true,
            writable: false,
            error: false,
            hangup: false,
        })
        .expect("read event");
    for (index, count) in counts.iter().enumerate() {
        assert_eq!(
            count.0.load(Ordering::Relaxed),
            if [1, 2, 4].contains(&index) { 1 } else { 0 }
        );
    }
    assert!(reactor.platform_reactor.has_registration(fd));
    reactor
        .wake_fd_waiters(Event {
            fd,
            readable: false,
            writable: true,
            error: false,
            hangup: false,
        })
        .expect("write event");
    assert_eq!(counts[6].0.load(Ordering::Relaxed), 1);
    assert_eq!(counts[7].0.load(Ordering::Relaxed), 1);
    drop(tokens);
    assert!(!reactor.platform_reactor.has_registration(fd));
}

#[test]
fn shared_waiters_refresh_and_stale_tokens_do_not_cancel_new_generation() {
    let reactor = IoReactor::new().expect("reactor");
    let socket = socket();
    let sender = UdpSocket::bind("127.0.0.1:0").expect("sender");
    let fd = socket_to_raw(&socket);
    let old = Arc::new(WakeCount::default());
    let updated = Arc::new(WakeCount::default());
    let sibling = Arc::new(WakeCount::default());
    let token = register(
        &reactor,
        &socket,
        Interest::READABLE,
        Waker::from(Arc::clone(&old)),
    );
    let second = register(
        &reactor,
        &socket,
        Interest::READABLE,
        Waker::from(Arc::clone(&sibling)),
    );
    assert!(
        token
            .refresh(&Waker::from(Arc::clone(&updated)))
            .expect("refresh")
    );
    sender
        .send_to(b"x", socket.local_addr().expect("address"))
        .expect("send");
    let stale = reactor
        .platform_reactor
        .poll_registered_events(Some(Duration::from_secs(5)))
        .expect("poll")
        .into_iter()
        .find(|event| event.descriptor() == fd)
        .expect("read event");
    // Deliver readiness to both identities, then register a fresh generation.
    reactor
        .wake_fd_waiters(Event {
            fd,
            readable: true,
            writable: false,
            error: false,
            hangup: false,
        })
        .expect("consume");
    assert_eq!(old.0.load(Ordering::Relaxed), 0);
    assert_eq!(updated.0.load(Ordering::Relaxed), 1);
    assert_eq!(sibling.0.load(Ordering::Relaxed), 1);
    let fresh = Arc::new(WakeCount::default());
    let current = register(
        &reactor,
        &socket,
        Interest::READABLE,
        Waker::from(Arc::clone(&fresh)),
    );
    drop(token);
    drop(second);
    reactor
        .handle_polled_event(stale)
        .expect("ignore old generation");
    assert_eq!(fresh.0.load(Ordering::Relaxed), 0);
    assert!(
        current
            .refresh(&Waker::from(Arc::clone(&fresh)))
            .expect("fresh identity")
    );
    reactor
        .run_iteration(Some(Duration::from_secs(5)))
        .expect("fresh readiness");
    assert_eq!(fresh.0.load(Ordering::Relaxed), 1);
    drop(current);
    assert!(!reactor.platform_reactor.has_registration(fd));
}

#[test]
fn shared_waiters_terminal_failure_wakes_every_live_identity_unlocked() {
    let reactor = IoReactor::new().expect("reactor");
    let socket = socket();
    let counts: Vec<_> = (0..8)
        .map(|_| {
            Arc::new(LockObservingWake {
                count: AtomicUsize::new(0),
                woke_while_locked: AtomicBool::new(false),
                registrations: Arc::downgrade(&reactor.registered_fds),
            })
        })
        .collect();
    let mut tokens: Vec<_> = counts
        .iter()
        .enumerate()
        .map(|(index, count)| {
            Some(register(
                &reactor,
                &socket,
                if index < 4 {
                    Interest::READABLE
                } else {
                    Interest::WRITABLE
                },
                Waker::from(Arc::clone(count)),
            ))
        })
        .collect();
    drop(tokens[2].take());
    let error = reactor.inject_driver_failure(std::io::Error::new(
        std::io::ErrorKind::ConnectionAborted,
        InjectedDriverFailure(787),
    ));
    assert_injected_driver_source(&error, 787);
    for (index, count) in counts.iter().enumerate() {
        assert_eq!(
            count.count.load(Ordering::Relaxed),
            if index != 2 { 1 } else { 0 }
        );
        assert!(!count.woke_while_locked.load(Ordering::Relaxed));
        if let Some(token) = &tokens[index] {
            let error = token.refresh(Waker::noop()).expect_err("terminal error");
            assert_injected_driver_source(&error, 787);
        }
    }
    drop(tokens);
    assert!(
        reactor
            .registered_fds
            .lock()
            .expect("central state")
            .is_empty()
    );
}
