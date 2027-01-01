//! Allocation contract for batch wake delivery.
//!
//! This binary installs the Mnemosyne per-thread counting allocator, so it
//! remains isolated from the ordinary async synchronization test harness.
//! Waiter registration occurs before the measured window; the window covers
//! only the public `Notify::notify_waiters` batch-grant operation.

use core::{
    future::Future,
    pin::Pin,
    task::{Context, Poll, Waker},
};
use mnemosyne::counting::{CountingAllocator, measure};
use moirai_async::Notify;
use std::alloc::System;

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

const WAITER_COUNT: usize = 64;
const BATCH_ALLOCATIONS: usize = 1;

#[test]
fn notify_waiters_uses_one_owned_waker_allocation() {
    let notify = Notify::new();
    let mut waiters = (0..WAITER_COUNT)
        .map(|_| notify.notified())
        .collect::<Vec<_>>();
    let mut context = Context::from_waker(Waker::noop());

    for waiter in &mut waiters {
        assert_eq!(Pin::new(waiter).poll(&mut context), Poll::Pending);
    }

    let ((), delta) = measure(|| notify.notify_waiters());
    let allocations = delta.allocations + delta.reallocations;

    assert_eq!(allocations, BATCH_ALLOCATIONS);
    for waiter in &mut waiters {
        assert_eq!(Pin::new(waiter).poll(&mut context), Poll::Ready(()));
    }
}
