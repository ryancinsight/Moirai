//! Single-threaded permit allocation controls, isolated from the test harness.

use mnemosyne::counting::{CountingAllocator, measure};
use moirai_async::sync::Semaphore;
use std::alloc::System;
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::task::{Context, Waker};

#[global_allocator]
static ALLOCATOR: CountingAllocator<System> = CountingAllocator::new(System);

fn cycle(sem: &Arc<Semaphore>) {
    let mut cx = Context::from_waker(Waker::noop());
    let held = sem.try_acquire().expect("one free");
    let mut pending = pin!(Arc::clone(sem).acquire_owned());
    assert!(pending.as_mut().poll(&mut cx).is_pending());
    drop(held);
    let grant = pending.as_mut().poll(&mut cx);
    assert!(grant.is_ready());
    assert!(sem.try_acquire().is_none());
    drop(grant);
    let Ok(immediate) = Arc::clone(sem).try_acquire_owned() else {
        panic!("grant not restored");
    };
    drop(immediate);
}

#[test]
fn warm_owned_and_borrowed_grants_do_not_allocate() {
    let sem = Arc::new(Semaphore::new(1));
    cycle(&sem);
    let ((), delta) = measure(|| {
        for _ in 0..4096 {
            cycle(&sem);
        }
    });
    assert_eq!(delta.allocations + delta.reallocations, 0);
    assert_eq!(delta.bytes_retained(), 0);
    let (control, positive) = measure(|| Arc::new(Semaphore::new(1)));
    assert!(positive.allocations > 0);
    drop(control);
    assert_eq!(Arc::strong_count(&sem), 1);
}
