//! Consumer waiter removal (`take_waiter`) and by-value registration.

use super::{CountingWake, PanicDropWaiter, ReentrantCompletion, ReentrantDropWaiter};
use crate::result_cell::{RESULT_PENDING, RESULT_READY, ResultCell, Waiter};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::task::Waker;
use std::thread;

fn counting_waker() -> (Waker, Arc<CountingWake>) {
    let wake = Arc::new(CountingWake(AtomicUsize::new(0)));
    (Waker::from(Arc::clone(&wake)), wake)
}

#[test]
fn removal_returns_the_parked_waiter_and_allows_reregistration() {
    let (first, first_wakes) = counting_waker();
    let (second, second_wakes) = counting_waker();
    let cell = ResultCell::<usize, Waker>::new();

    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register(&first) };
    // SAFETY: registration returned and this thread remains the only consumer.
    let removed = unsafe { cell.take_waiter() };
    // `Waker::will_wake` compares vtable pointers, which Miri does not keep
    // unique, so identify the removed waker by what it wakes instead.
    removed.expect("the parked waker is returned").wake();
    assert_eq!(first_wakes.0.load(Ordering::SeqCst), 1);
    assert!(!cell.has_registered_waiter());
    assert_eq!(cell.state.load(Ordering::Acquire), RESULT_PENDING);
    // SAFETY: the preceding removal returned.
    assert!(unsafe { cell.take_waiter() }.is_none());

    // SAFETY: all earlier consumer operations returned.
    unsafe { cell.register(&second) };
    cell.complete(89);
    assert_eq!(cell.try_take_ready(), Some(89));
    assert_eq!(
        first_wakes.0.load(Ordering::SeqCst),
        1,
        "the removed waker is never woken by completion"
    );
    assert_eq!(second_wakes.0.load(Ordering::SeqCst), 1);
}

#[test]
fn removal_without_a_parked_waiter_is_a_no_op() {
    let cell = ResultCell::<usize, Waker>::new();
    // SAFETY: this thread is the cell's only consumer.
    assert!(unsafe { cell.take_waiter() }.is_none());
    assert_eq!(cell.state.load(Ordering::Acquire), RESULT_PENDING);
    cell.complete(5);
    // SAFETY: as above.
    assert!(unsafe { cell.take_waiter() }.is_none());
    assert_eq!(cell.state.load(Ordering::Acquire), RESULT_READY);
    assert_eq!(cell.try_take_ready(), Some(5));
}

#[test]
fn removal_after_completion_leaves_the_wake_to_the_producer() {
    let (waker, wakes) = counting_waker();
    let cell = ResultCell::<usize, Waker>::new();
    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register(&waker) };
    cell.complete(11);

    // SAFETY: registration returned and this thread remains the only consumer.
    assert!(unsafe { cell.take_waiter() }.is_none());
    assert_eq!(wakes.0.load(Ordering::SeqCst), 1);
    assert_eq!(cell.try_take_ready(), Some(11));
}

#[test]
fn a_thread_waiter_can_be_removed() {
    let cell = ResultCell::<usize, thread::Thread>::new();
    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register(&thread::current()) };
    // SAFETY: registration returned and this thread remains the only consumer.
    let removed = unsafe { cell.take_waiter() };
    assert_eq!(
        removed.map(|waiter| waiter.id()),
        Some(thread::current().id())
    );
    assert!(!cell.has_registered_waiter());
}

#[test]
fn removed_waiter_drop_may_complete_the_same_cell() {
    let cell = Arc::new(ResultCell::<usize, ReentrantDropWaiter>::new());
    let calls = Arc::new(AtomicUsize::new(0));
    let wakes = Arc::new(AtomicUsize::new(0));
    let mut waiter = ReentrantDropWaiter {
        completion: Some(ReentrantCompletion {
            cell: Arc::downgrade(&cell),
            calls: Arc::clone(&calls),
            value: 101,
        }),
        wakes: Arc::clone(&wakes),
    };
    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register(&waiter) };
    waiter.completion = None;

    // SAFETY: registration returned and this thread remains the only consumer.
    let removed = unsafe { cell.take_waiter() };
    assert_eq!(cell.state.load(Ordering::Acquire), RESULT_PENDING);
    drop(removed);

    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(wakes.load(Ordering::SeqCst), 0);
    assert_eq!(cell.try_take_ready(), Some(101));
}

#[test]
fn removed_waiter_drop_panic_does_not_strand_the_cell() {
    let panic_drops = Arc::new(AtomicUsize::new(0));
    let wakes = Arc::new(AtomicUsize::new(0));
    let cell = ResultCell::<usize, PanicDropWaiter>::new();
    let mut waiter = PanicDropWaiter {
        panic_on_drop: true,
        panic_drops: Arc::clone(&panic_drops),
        wakes: Arc::clone(&wakes),
    };
    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register(&waiter) };
    waiter.panic_on_drop = false;
    // SAFETY: registration returned and this thread remains the only consumer.
    let removed = unsafe { cell.take_waiter() };

    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| drop(removed)))
        .expect_err("removed waiter drop must panic");
    assert_eq!(panic.downcast_ref::<&str>(), Some(&"replaced waiter drop"));
    assert_eq!(cell.state.load(Ordering::Acquire), RESULT_PENDING);
    cell.complete(103);
    assert_eq!(cell.try_take_ready(), Some(103));
    assert_eq!(panic_drops.load(Ordering::SeqCst), 1);
    assert_eq!(wakes.load(Ordering::SeqCst), 0);
}

#[test]
fn completion_racing_removal_wakes_exactly_when_removal_lost() {
    for _ in 0..2_000 {
        let (waker, wakes) = counting_waker();
        let cell = Arc::new(ResultCell::<usize, Waker>::new());
        // SAFETY: this thread is the cell's only consumer.
        unsafe { cell.register(&waker) };
        let producer = {
            let cell = Arc::clone(&cell);
            thread::spawn(move || cell.complete(7))
        };
        // SAFETY: registration returned and this thread remains the only consumer.
        let removed = unsafe { cell.take_waiter() };
        producer.join().expect("invariant: producer completes");

        assert_eq!(
            wakes.0.load(Ordering::SeqCst),
            usize::from(removed.is_none())
        );
        assert_eq!(cell.try_take_ready(), Some(7));
        assert_eq!(cell.try_take_ready(), None);
    }
}

#[derive(Default)]
struct CloneCount {
    clones: AtomicUsize,
    drops: AtomicUsize,
    wakes: AtomicUsize,
}

struct CountedWaiter(Arc<CloneCount>);

impl Clone for CountedWaiter {
    fn clone(&self) -> Self {
        self.0.clones.fetch_add(1, Ordering::SeqCst);
        Self(Arc::clone(&self.0))
    }
}

impl Drop for CountedWaiter {
    fn drop(&mut self) {
        self.0.drops.fetch_add(1, Ordering::SeqCst);
    }
}

impl Waiter for CountedWaiter {
    const REPLACE_ON_REPEAT: bool = true;

    fn wake(self) {
        self.0.wakes.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn owned_registration_installs_without_cloning() {
    let counts = Arc::new(CloneCount::default());
    let cell = ResultCell::<usize, CountedWaiter>::new();
    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register_owned(CountedWaiter(Arc::clone(&counts))) };
    assert!(cell.has_registered_waiter());
    assert_eq!(counts.clones.load(Ordering::SeqCst), 0);
    assert_eq!(counts.drops.load(Ordering::SeqCst), 0);

    cell.complete(3);
    assert_eq!(counts.wakes.load(Ordering::SeqCst), 1);
    assert_eq!(counts.drops.load(Ordering::SeqCst), 1);
    assert_eq!(cell.try_take_ready(), Some(3));
}

#[test]
fn owned_registration_after_completion_drops_the_waiter() {
    let counts = Arc::new(CloneCount::default());
    let cell = ResultCell::<usize, CountedWaiter>::new();
    cell.complete(4);
    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register_owned(CountedWaiter(Arc::clone(&counts))) };
    assert_eq!(counts.drops.load(Ordering::SeqCst), 1);
    assert_eq!(counts.wakes.load(Ordering::SeqCst), 0);
    assert_eq!(cell.try_take_ready(), Some(4));
}

#[test]
fn borrowed_registration_clones_once() {
    let counts = Arc::new(CloneCount::default());
    let waiter = CountedWaiter(Arc::clone(&counts));
    let cell = ResultCell::<usize, CountedWaiter>::new();
    // SAFETY: this thread is the cell's only consumer.
    unsafe { cell.register(&waiter) };
    // SAFETY: as above; a waker-like waiter replaces on repeat.
    unsafe { cell.register(&waiter) };
    assert_eq!(counts.clones.load(Ordering::SeqCst), 2);
    assert_eq!(counts.drops.load(Ordering::SeqCst), 1, "replaced clone");
    cell.complete(1);
    assert_eq!(counts.wakes.load(Ordering::SeqCst), 1);
}
