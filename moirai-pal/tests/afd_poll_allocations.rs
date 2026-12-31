//! Allocation contract for arming and dispatching AFD polls.
//!
//! This binary installs the Mnemosyne per-thread counting allocator, so it
//! stays isolated from the ordinary unit-test harness. After one warm-up cycle
//! (device open and lazy process state), a full arm, readiness, dequeue, and
//! dispatch cycle must perform no heap allocation.

#![cfg(windows)]

use mnemosyne::counting::{CountingAllocator, measure};
use moirai_pal::Interest;
use moirai_pal::windows::afd::AfdPort;
use std::alloc::System;
use std::net::{TcpListener, TcpStream};
use std::os::windows::io::AsRawSocket;
use std::time::Duration;

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

#[test]
fn an_arm_and_dispatch_cycle_allocates_nothing() {
    const CYCLES: usize = 64;
    let listener = TcpListener::bind("127.0.0.1:0").expect("listener bind");
    let _client = TcpStream::connect(listener.local_addr().expect("listener address"))
        .expect("client connect");
    let (server, _) = listener.accept().expect("server accept");
    let port = AfdPort::new(8).expect("port");
    let socket = server.as_raw_socket();

    let cycle = || {
        port.arm(socket, Interest::WRITABLE).expect("arm");
        let mut delivered = 0_usize;
        let polls = port
            .poll(Some(Duration::from_secs(5)), |_, event| {
                delivered += usize::from(event.is_ok_and(|event| event.writable));
            })
            .expect("poll");
        assert_eq!((polls, delivered), (1, 1));
    };
    cycle();

    let ((), delta) = measure(|| {
        for _ in 0..CYCLES {
            cycle();
        }
    });
    let allocated = delta.allocations + delta.reallocations;
    assert_eq!(
        allocated, 0,
        "{CYCLES} arm and dispatch cycles performed {allocated} allocations"
    );
}
