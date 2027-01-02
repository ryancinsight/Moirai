//! Cancelling a pending acquire must neither lose a permit nor lose the wake
//! owed to the next waiter.

use super::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Wake, Waker};

/// Counts wakes delivered to one waiter.
#[derive(Default)]
struct WakeCount(AtomicUsize);

impl Wake for WakeCount {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl WakeCount {
    fn count(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }
}

fn poll_acquire<'a>(
    acquire: &mut Pin<Box<SemaphoreAcquire<'a>>>,
    wakes: &Arc<WakeCount>,
) -> Poll<SemaphorePermit<'a>> {
    let waker = Waker::from(Arc::clone(wakes));
    acquire.as_mut().poll(&mut Context::from_waker(&waker))
}

#[test]
fn dropped_pending_acquire_passes_the_next_permit_to_the_following_waiter() {
    let semaphore = Semaphore::new(1);
    let held = semaphore.try_acquire().expect("one permit is free");

    let first_wakes = Arc::new(WakeCount::default());
    let mut first = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut first, &first_wakes).is_pending());
    let second_wakes = Arc::new(WakeCount::default());
    let mut second = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut second, &second_wakes).is_pending());

    drop(first);
    drop(held);

    assert_eq!(
        first_wakes.count(),
        0,
        "a dropped waiter must not be granted"
    );
    assert_eq!(
        second_wakes.count(),
        1,
        "the surviving waiter must be woken"
    );
    let Poll::Ready(permit) = poll_acquire(&mut second, &second_wakes) else {
        panic!("the woken waiter must hold the released permit");
    };
    assert_eq!(semaphore.available_permits(), 0);
    drop(permit);
    assert_eq!(semaphore.available_permits(), 1);
}

#[test]
fn dropped_granted_acquire_hands_its_permit_to_the_following_waiter() {
    let semaphore = Semaphore::new(1);
    let held = semaphore.try_acquire().expect("one permit is free");

    let first_wakes = Arc::new(WakeCount::default());
    let mut first = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut first, &first_wakes).is_pending());
    let second_wakes = Arc::new(WakeCount::default());
    let mut second = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut second, &second_wakes).is_pending());

    // The release grants the oldest waiter, which is dropped before it polls
    // and takes the grant.
    drop(held);
    assert_eq!(first_wakes.count(), 1);
    drop(first);

    assert_eq!(second_wakes.count(), 1, "the unconsumed grant must move on");
    let Poll::Ready(permit) = poll_acquire(&mut second, &second_wakes) else {
        panic!("the woken waiter must hold the forwarded permit");
    };
    drop(permit);
    assert_eq!(semaphore.available_permits(), 1);
}

#[test]
fn dropped_last_waiter_returns_an_unconsumed_grant_to_the_pool() {
    let semaphore = Semaphore::new(1);
    let held = semaphore.try_acquire().expect("one permit is free");
    let wakes = Arc::new(WakeCount::default());
    let mut waiter = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut waiter, &wakes).is_pending());

    drop(held);
    assert_eq!(wakes.count(), 1);
    drop(waiter);

    assert_eq!(semaphore.available_permits(), 1);
    assert!(semaphore.try_acquire().is_some());
}

#[test]
fn dropped_granted_acquire_restores_and_forwards_permit_after_mutex_poison() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    // Case 1: forward unconsumed grant to next waiter on poisoned mutex.
    let semaphore = Semaphore::new(1);
    let held = semaphore.try_acquire().expect("one permit is free");

    let first_wakes = Arc::new(WakeCount::default());
    let mut first = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut first, &first_wakes).is_pending());

    let second_wakes = Arc::new(WakeCount::default());
    let mut second = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut second, &second_wakes).is_pending());

    // Poison `semaphore.state` via a panicking `Waker::clone` while registering.
    let panic_waker = crate::sync::wait_queue::panicking_clone_waker();
    let mut poisoner = Box::pin(semaphore.acquire());
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = poisoner
            .as_mut()
            .poll(&mut Context::from_waker(&panic_waker));
    }));
    assert!(
        result.is_err(),
        "panicking waker must poison semaphore mutex"
    );
    assert!(semaphore.state.is_poisoned());
    drop(poisoner);

    // Release grants `first`; dropping `first` must forward the permit to `second`.
    drop(held);
    assert_eq!(first_wakes.count(), 1);
    drop(first);

    assert_eq!(
        second_wakes.count(),
        1,
        "granted waiter dropped on poisoned mutex must forward wakeup"
    );
    let Poll::Ready(permit) = poll_acquire(&mut second, &second_wakes) else {
        panic!("second waiter must receive forwarded permit after poison");
    };
    drop(permit);
    assert_eq!(semaphore.available_permits(), 1);

    // Case 2: dropping sole granted waiter on poisoned mutex restores permit to `available`.
    let held2 = semaphore.try_acquire().expect("one permit is free");
    let solo_wakes = Arc::new(WakeCount::default());
    let mut solo = Box::pin(semaphore.acquire());
    assert!(poll_acquire(&mut solo, &solo_wakes).is_pending());
    drop(held2);
    assert_eq!(solo_wakes.count(), 1);
    drop(solo);
    assert_eq!(semaphore.available_permits(), 1);
    assert!(semaphore.try_acquire().is_some());
}

#[test]
fn owned_cancel_forward_and_restore() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let sem = Arc::new(Semaphore::new(1));
    let Ok(held) = Arc::clone(&sem).try_acquire_owned() else {
        panic!("one free");
    };
    let Err(refused) = Arc::clone(&sem).try_acquire_owned() else {
        panic!("full");
    };
    assert!(Arc::ptr_eq(&refused, &sem));
    drop(refused);
    let wakes = Arc::new(WakeCount::default());
    let waker = Waker::from(Arc::clone(&wakes));
    let mut cx = Context::from_waker(&waker);
    let mut pending = Box::pin(Arc::clone(&sem).acquire_owned());
    assert!(pending.as_mut().poll(&mut cx).is_pending());
    drop(pending);
    let mut first = Box::pin(Arc::clone(&sem).acquire_owned());
    assert!(first.as_mut().poll(&mut cx).is_pending());
    let mut second = Box::pin(sem.acquire());
    let next = Arc::new(WakeCount::default());
    assert!(poll_acquire(&mut second, &next).is_pending());
    drop(held);
    assert_eq!(wakes.count(), 1);
    assert!(sem.try_acquire().is_none());

    let bad = crate::sync::wait_queue::panicking_clone_waker();
    let mut poisoner = Box::pin(Arc::clone(&sem).acquire_owned());
    let result = catch_unwind(AssertUnwindSafe(|| {
        let _ = poisoner.as_mut().poll(&mut Context::from_waker(&bad));
    }));
    assert!(result.is_err());
    assert!(sem.state.is_poisoned());
    drop(poisoner);
    drop(first);
    assert_eq!(next.count(), 1);
    let Poll::Ready(permit) = poll_acquire(&mut second, &next) else {
        panic!("expected forwarded grant");
    };
    drop(permit);

    let held = sem.try_acquire().expect("borrowed");
    let mut solo = Box::pin(Arc::clone(&sem).acquire_owned());
    assert!(solo.as_mut().poll(&mut cx).is_pending());
    drop(held);
    drop(solo);
    assert_eq!(sem.available_permits(), 1);
    assert_eq!(Arc::strong_count(&sem), 1);
}

#[test]
fn owned_ready_moves_one_owner_into_worker() {
    let sem = Arc::new(Semaphore::new(1));
    let mut future = Box::pin(Arc::clone(&sem).acquire_owned());
    let Poll::Ready(permit) = future.as_mut().poll(&mut Context::from_waker(Waker::noop())) else {
        panic!("expected immediate grant");
    };
    assert_eq!(Arc::strong_count(&sem), 2);
    drop(future);
    assert!(sem.try_acquire().is_none());
    std::thread::spawn(move || drop(permit))
        .join()
        .expect("worker");
    assert_eq!(Arc::strong_count(&sem), 1);
    assert_eq!(sem.available_permits(), 1);
}

// Loom schedules calls at the semaphore's public operation boundaries.
// The internal std mutex remains real. Miri covers the queue implementation.
#[cfg(loom)]
#[test]
fn owned_drop_races_with_release() {
    loom::model(|| {
        let sem = Arc::new(Semaphore::new(1));
        let Ok(held) = Arc::clone(&sem).try_acquire_owned() else {
            panic!("initial grant");
        };
        let mut first = Box::pin(Arc::clone(&sem).acquire_owned());
        let mut second = Box::pin(sem.acquire());
        let wakes = Arc::new(WakeCount::default());
        let mut cx = Context::from_waker(Waker::noop());
        assert!(first.as_mut().poll(&mut cx).is_pending());
        assert!(poll_acquire(&mut second, &wakes).is_pending());

        let release = loom::thread::spawn(move || drop(held));
        loom::thread::yield_now();
        drop(first);
        release.join().expect("release completes");

        assert_eq!(wakes.count(), 1);
        assert!(sem.try_acquire().is_none());
        let Poll::Ready(permit) = poll_acquire(&mut second, &wakes) else {
            panic!("lost permit");
        };
        drop(permit);
        assert_eq!(sem.available_permits(), 1);
    });
}
