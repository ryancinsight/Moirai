use core::future::Future;
use core::marker::PhantomPinned;
use core::pin::Pin;
use core::sync::atomic::{AtomicUsize, Ordering};
use core::task::{Context, Poll};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use futures::task::{ArcWake, waker};
use futures::{Stream, StreamExt};

use super::wake::{WAKE_TOKEN_BYTES, WakeBlock};
use super::{RetainedSlots, SlotKey, retained_buffered, retained_unordered};

mod ordered_storage;

struct PendingOnce<T> {
    value: Option<T>,
    pending: bool,
}

#[test]
fn retained_slot_metadata_word_is_overlapped() {
    let word = core::mem::size_of::<usize>();
    let future = core::mem::size_of::<PendingOnce<u64>>();
    let slot = core::mem::size_of::<super::cell::FutureSlot<PendingOnce<u64>>>();
    let optional_output = core::mem::size_of::<Option<u64>>();
    let retained_output = core::mem::size_of::<core::mem::MaybeUninit<u64>>();

    assert_eq!(WAKE_TOKEN_BYTES, word);
    assert_eq!(slot, future + 2 * word);
    assert!(optional_output >= retained_output);
    #[cfg(target_pointer_width = "64")]
    {
        assert_eq!(future, 24);
        assert_eq!(slot, 40);
        assert_eq!(WAKE_TOKEN_BYTES, 8);
        assert_eq!(optional_output, 16);
        assert_eq!(retained_output, 8);
    }
}

impl<T> Unpin for PendingOnce<T> {}

impl<T> Future for PendingOnce<T> {
    type Output = T;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        if this.pending {
            this.pending = false;
            context.waker().wake_by_ref();
            Poll::Pending
        } else {
            Poll::Ready(
                this.value
                    .take()
                    .expect("pending-once future polled after completion"),
            )
        }
    }
}

struct ReadyZst;

impl Future for ReadyZst {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<Self::Output> {
        Poll::Ready(())
    }
}

fn pending_once<T>(value: T) -> PendingOnce<T> {
    PendingOnce {
        value: Some(value),
        pending: true,
    }
}

struct AddressCheckingFuture {
    expected_address: *const Self,
    value: usize,
    pending: bool,
    _pin: PhantomPinned,
}

impl AddressCheckingFuture {
    const fn new(value: usize) -> Self {
        Self {
            expected_address: core::ptr::null(),
            value,
            pending: true,
            _pin: PhantomPinned,
        }
    }
}

impl Future for AddressCheckingFuture {
    type Output = usize;

    fn poll(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        let address = self.as_ref().get_ref() as *const Self;
        // SAFETY: the future is pinned for this poll. The implementation
        // mutates scalar state only and never moves the `PhantomPinned` value
        // or exposes an unpinned reference.
        let this = unsafe { self.get_unchecked_mut() };
        if this.expected_address.is_null() {
            this.expected_address = address;
            this.pending = false;
            context.waker().wake_by_ref();
            Poll::Pending
        } else {
            assert_eq!(this.expected_address, address);
            Poll::Ready(this.value)
        }
    }
}

struct CrossThreadWake {
    value: Option<usize>,
    started: bool,
}

impl Future for CrossThreadWake {
    type Output = usize;

    fn poll(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Self::Output> {
        if self.started {
            return Poll::Ready(
                self.value
                    .take()
                    .expect("cross-thread future polled after completion"),
            );
        }
        self.started = true;
        let waker = context.waker().clone();
        std::thread::spawn(move || waker.wake());
        Poll::Pending
    }
}

struct DropFuture {
    drops: Arc<AtomicUsize>,
    panic_on_poll: bool,
}

impl Future for DropFuture {
    type Output = ();

    fn poll(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<Self::Output> {
        assert!(!self.panic_on_poll, "poll failure sentinel");
        Poll::Pending
    }
}

impl Drop for DropFuture {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

struct ParentWake {
    wakes: AtomicUsize,
}

impl ArcWake for ParentWake {
    fn wake_by_ref(arc_self: &Arc<Self>) {
        arc_self.wakes.fetch_add(1, Ordering::SeqCst);
    }
}

struct PanicWake;

impl ArcWake for PanicWake {
    fn wake_by_ref(_arc_self: &Arc<Self>) {
        panic!("parent wake failure sentinel");
    }
}

#[test]
fn ordered_slots_preserve_values_across_pending_refills() {
    let stream = futures::stream::iter((0..37).map(pending_once));
    let values = futures::executor::block_on(retained_buffered(stream, 5).collect::<Vec<_>>());
    assert_eq!(values, (0..37).collect::<Vec<_>>());
}

#[test]
fn exact_empty_stream_does_not_reserve_a_large_limit() {
    let stream = futures::stream::empty::<PendingOnce<usize>>();
    let values =
        futures::executor::block_on(retained_buffered(stream, usize::MAX).collect::<Vec<_>>());
    assert!(values.is_empty());
}

#[test]
fn exact_single_item_clamps_a_large_limit() {
    let stream = futures::stream::iter([pending_once(17)]);
    let values =
        futures::executor::block_on(retained_buffered(stream, usize::MAX).collect::<Vec<_>>());
    assert_eq!(values, [17]);
}

#[test]
fn unknown_single_item_grows_only_after_admission() {
    let mut future = Some(pending_once(23));
    let stream = futures::stream::poll_fn(move |_| Poll::Ready(future.take()));
    let values =
        futures::executor::block_on(retained_buffered(stream, usize::MAX).collect::<Vec<_>>());
    assert_eq!(values, [23]);
}

#[test]
fn unknown_stream_preserves_values_across_geometric_blocks() {
    let mut next = 0_u64;
    let stream = futures::stream::poll_fn(move |_| {
        if next == 9 {
            Poll::Ready(None)
        } else {
            let value = next;
            next += 1;
            Poll::Ready(Some(pending_once(value)))
        }
    });

    let values =
        futures::executor::block_on(retained_buffered(stream, usize::MAX).collect::<Vec<_>>());

    assert_eq!(values, (0..9).collect::<Vec<_>>());
}

#[test]
fn stale_wake_on_completed_output_is_not_repolled() {
    let mut slots = RetainedSlots::new(1, true);
    let slot = slots.insert(core::future::ready(17));
    let stale = WakeBlock::waker(&slots.block(slot.block).wake, slot.slot);
    assert_eq!(slots.poll(slot), Poll::Ready(17));
    slots.mark_completed(slot);

    stale.wake_by_ref();
    let claimed = slots
        .take_ready()
        .expect("stale wake must publish the physical slot bit");
    assert_eq!(claimed, slot);
    assert!(!slots.is_pollable(claimed));

    assert_eq!(slots.take_completed_next(slot), Some(super::ORDER_END));
    slots.return_vacant(slot);
}

#[test]
fn repeated_tail_slot_refill_uses_one_word_and_head_probe() {
    const CAPACITY: usize = 64;
    const REPLACEMENTS: usize = 128;

    let mut slots = RetainedSlots::new(CAPACITY, true);
    for index in 0..CAPACITY {
        slots.insert(core::future::ready(index));
    }
    let tail = SlotKey {
        block: 0,
        slot: CAPACITY - 1,
    };
    let baseline_probes = slots.vacancy_probe_counts();
    let mut expected = CAPACITY - 1;

    for replacement in 0..REPLACEMENTS {
        assert_eq!(slots.poll(tail), Poll::Ready(expected));
        slots.return_vacant(tail);
        expected = CAPACITY + replacement;
        assert_eq!(slots.insert(core::future::ready(expected)), tail);
    }

    let final_probes = slots.vacancy_probe_counts();
    assert_eq!(
        final_probes.0 - baseline_probes.0,
        REPLACEMENTS,
        "each refill must inspect only the first vacancy bitmap word"
    );
    assert_eq!(
        final_probes.1 - baseline_probes.1,
        REPLACEMENTS,
        "each refill must inspect only the intrusive vacancy head"
    );
}

#[test]
fn zero_sized_futures_refill_every_physical_slot() {
    let mut slots = RetainedSlots::new(3, true);

    for _ in 0..3 {
        slots.insert(ReadyZst);
    }
    let mut first = Vec::new();
    while let Some(key) = slots.take_ready() {
        let Poll::Ready(()) = slots.poll(key) else {
            panic!("ready zero-sized future returned Pending");
        };
        first.push(key.global_index());
        slots.return_vacant(key);
    }
    first.sort_unstable();
    assert_eq!(first, [0, 1, 2]);

    for _ in 0..3 {
        slots.insert(ReadyZst);
    }
    let mut refill = Vec::new();
    while let Some(key) = slots.take_ready() {
        let Poll::Ready(()) = slots.poll(key) else {
            panic!("refilled zero-sized future returned Pending");
        };
        refill.push(key.global_index());
        slots.return_vacant(key);
    }
    refill.sort_unstable();
    assert_eq!(refill, [0, 1, 2]);
}

#[test]
fn ready_blocks_rotate_after_lazy_growth() {
    let mut slots = RetainedSlots::new(8, false);
    assert_eq!(slots.take_ready(), None);
    for value in 0..8 {
        slots.insert(core::future::ready(value));
    }

    for expected in [0, 1, 2, 4, 3, 5, 6, 7] {
        let key = slots.take_ready().expect("slot is ready");
        assert_eq!(key.global_index(), expected);
        assert_eq!(slots.poll(key), Poll::Ready(expected));
        slots.return_vacant(key);
    }
    assert_eq!(slots.take_ready(), None);
}

#[test]
fn unordered_slots_complete_every_value_once() {
    let stream = futures::stream::iter((0..37).map(pending_once));
    let mut values = futures::executor::block_on(retained_unordered(stream, 5).collect::<Vec<_>>());
    values.sort_unstable();
    assert_eq!(values, (0..37).collect::<Vec<_>>());
}

#[test]
fn ordered_slot_indices_round_trip_in_fixed_and_growing_buffers() {
    for eager in [true, false] {
        let mut slots = RetainedSlots::new(130, eager);
        for global in 0..130 {
            let key = slots.insert(core::future::ready(global));
            assert_eq!(key.global_index(), global);
            assert_eq!(slots.key_from_global(global), key);
        }
        assert_eq!(slots.capacity(), 130);
    }
}

#[test]
fn retained_slots_do_not_move_non_unpin_futures() {
    let stream = futures::stream::iter((0..37).map(AddressCheckingFuture::new));
    let values = futures::executor::block_on(retained_buffered(stream, 5).collect::<Vec<_>>());
    assert_eq!(values, (0..37).collect::<Vec<_>>());
}

#[test]
fn retained_slots_route_cross_thread_wakes() {
    let stream = futures::stream::iter((0..37).map(|value| CrossThreadWake {
        value: Some(value),
        started: false,
    }));
    let values = futures::executor::block_on(retained_buffered(stream, 5).collect::<Vec<_>>());
    assert_eq!(values, (0..37).collect::<Vec<_>>());
}

#[test]
fn wake_during_admission_routes_to_the_current_parent() {
    use core::cell::{Cell, RefCell};

    let ready = Cell::new(false);
    let saved = RefCell::new(None::<core::task::Waker>);
    let mut future = Some(core::future::poll_fn(|context| {
        if ready.get() {
            Poll::Ready(5)
        } else {
            saved.replace(Some(context.waker().clone()));
            Poll::Pending
        }
    }));
    let mut source_polls = 0;
    let source = futures::stream::poll_fn(|_| {
        source_polls += 1;
        match source_polls {
            1 => Poll::Ready(future.take()),
            2 => Poll::Pending,
            3 => {
                ready.set(true);
                saved.take().expect("first poll registered a waker").wake();
                Poll::Pending
            }
            _ => Poll::Ready(None),
        }
    });
    let mut stream = retained_unordered(source, 2);
    let old_parent = Arc::new(ParentWake {
        wakes: AtomicUsize::new(0),
    });
    let old_waker = waker(Arc::clone(&old_parent));
    assert!(
        Pin::new(&mut stream)
            .poll_next(&mut Context::from_waker(&old_waker))
            .is_pending()
    );
    let new_parent = Arc::new(ParentWake {
        wakes: AtomicUsize::new(0),
    });
    let new_waker = waker(Arc::clone(&new_parent));
    let mut context = Context::from_waker(&new_waker);
    assert_eq!(
        Pin::new(&mut stream).poll_next(&mut context),
        Poll::Ready(Some(5))
    );
    assert_eq!(old_parent.wakes.load(Ordering::SeqCst), 0);
    assert_eq!(new_parent.wakes.load(Ordering::SeqCst), 1);
    assert_eq!(
        Pin::new(&mut stream).poll_next(&mut context),
        Poll::Ready(None)
    );
}

#[test]
fn cloned_slot_wakers_keep_the_shared_block_alive() {
    let parent = Arc::new(ParentWake {
        wakes: AtomicUsize::new(0),
    });
    let parent_waker = waker(Arc::clone(&parent));
    let block = WakeBlock::new_root(1);
    block.register(&parent_waker);
    let owner = Arc::downgrade(&block);
    let first = WakeBlock::waker(&block, 0);
    let last = first.clone();

    drop(block);
    assert!(owner.upgrade().is_some());
    first.wake_by_ref();
    assert_eq!(parent.wakes.load(Ordering::SeqCst), 1);
    drop(first);
    let retained = owner
        .upgrade()
        .expect("cloned waker must retain the shared wake block");
    retained.register(&parent_waker);
    drop(retained);

    last.wake();
    assert_eq!(parent.wakes.load(Ordering::SeqCst), 2);
    assert!(owner.upgrade().is_none());
}

#[test]
fn terminal_buffers_release_the_parent_with_a_stale_slot_waker_alive() {
    use core::cell::RefCell;
    use futures::future::Either;

    for (ordered, exhaust) in [(true, true), (true, false), (false, true), (false, false)] {
        let saved = RefCell::new(None);
        // An unknown-length source admits these futures into distinct blocks.
        let mut futures = core::iter::repeat_with(|| {
            core::future::poll_fn(|context| {
                saved.replace(Some(context.waker().clone()));
                if exhaust {
                    Poll::Ready(())
                } else {
                    Poll::Pending
                }
            })
        })
        .take(2);
        let source = futures::stream::poll_fn(|_| Poll::Ready(futures.next()));
        let mut stream = if ordered {
            Either::Left(retained_buffered(source, 2))
        } else {
            Either::Right(retained_unordered(source, 2))
        };
        let parent = Arc::new(ParentWake {
            wakes: AtomicUsize::new(0),
        });
        let parent_waker = waker(Arc::clone(&parent));
        let mut context = Context::from_waker(&parent_waker);
        let first = Pin::new(&mut stream).poll_next(&mut context);
        assert_eq!(
            first,
            if exhaust {
                Poll::Ready(Some(()))
            } else {
                Poll::Pending
            }
        );
        assert_eq!(Arc::strong_count(&parent), 3);
        if exhaust {
            assert_eq!(
                Pin::new(&mut stream).poll_next(&mut context),
                Poll::Ready(Some(()))
            );
            assert_eq!(
                Pin::new(&mut stream).poll_next(&mut context),
                Poll::Ready(None)
            );
            assert_eq!(Arc::strong_count(&parent), 2);
            assert_eq!(
                Pin::new(&mut stream).poll_next(&mut context),
                Poll::Ready(None)
            );
        }
        drop(stream);
        assert_eq!(Arc::strong_count(&parent), 2);

        saved.take().expect("slot waker escaped").wake();
        assert_eq!(parent.wakes.load(Ordering::SeqCst), 0);
    }
}

#[test]
fn terminal_buffers_release_the_source_after_delivering_pending_outputs() {
    use futures::future::Either;

    for ordered in [true, false] {
        let resource = Arc::new(());
        let live = Arc::downgrade(&resource);
        let mut next = Some(pending_once(42));
        let source = futures::stream::poll_fn(move |_| {
            let _ = &resource;
            Poll::Ready(next.take())
        });
        let mut stream = if ordered {
            Either::Left(retained_buffered(source, 2))
        } else {
            Either::Right(retained_unordered(source, 2))
        };
        let mut context = Context::from_waker(core::task::Waker::noop());

        assert!(Pin::new(&mut stream).poll_next(&mut context).is_pending());
        assert!(live.upgrade().is_some());
        assert_eq!(
            Pin::new(&mut stream).poll_next(&mut context),
            Poll::Ready(Some(42))
        );
        assert!(live.upgrade().is_some());
        assert_eq!(
            Pin::new(&mut stream).poll_next(&mut context),
            Poll::Ready(None)
        );
        assert!(live.upgrade().is_none());
        assert_eq!(
            Pin::new(&mut stream).poll_next(&mut context),
            Poll::Ready(None)
        );
    }
}

#[test]
fn recreated_slot_wakers_preserve_identity() {
    let block = WakeBlock::new_root(67);
    let first = WakeBlock::waker(&block, 0);
    let recreated = WakeBlock::waker(&block, 0);
    let other = WakeBlock::waker(&block, 66);

    assert!(first.will_wake(&recreated));
    assert!(!first.will_wake(&other));
    other.wake();
    let mut cursor = 0;
    assert_eq!(block.take_one(&mut cursor), Some(66));
}

#[test]
fn consuming_wake_releases_ownership_when_parent_panics() {
    let parent_waker = waker(Arc::new(PanicWake));
    let block = WakeBlock::new_root(1);
    block.register(&parent_waker);
    let owner = Arc::downgrade(&block);
    let slot_waker = WakeBlock::waker(&block, 0);
    drop(block);

    let result = catch_unwind(AssertUnwindSafe(|| slot_waker.wake()));

    let Err(payload) = result else {
        panic!("invariant: the parent's wake panic must unwind through the slot waker");
    };
    assert_eq!(
        crate::test_support::panic_message(payload.as_ref()),
        "parent wake failure sentinel"
    );
    assert!(owner.upgrade().is_none());
}

#[test]
fn dropping_ordered_slots_drops_each_constructed_future_once() {
    let drops = Arc::new(AtomicUsize::new(0));
    let stream = futures::stream::iter((0..11).map({
        let drops = Arc::clone(&drops);
        move |_| DropFuture {
            drops: Arc::clone(&drops),
            panic_on_poll: false,
        }
    }));
    let mut buffered = retained_buffered(stream, 4);
    assert!(futures::executor::block_on(futures::future::poll_fn(
        |context| {
            assert!(Pin::new(&mut buffered).poll_next(context).is_pending());
            Poll::Ready(true)
        }
    )));
    drop(buffered);
    assert_eq!(drops.load(Ordering::SeqCst), 4);
}

#[test]
fn poll_panic_drops_all_initialized_slots_once() {
    let drops = Arc::new(AtomicUsize::new(0));
    let stream = futures::stream::iter((0..4).map({
        let drops = Arc::clone(&drops);
        move |index| DropFuture {
            drops: Arc::clone(&drops),
            panic_on_poll: index == 0,
        }
    }));
    let result = catch_unwind(AssertUnwindSafe(|| {
        futures::executor::block_on(retained_unordered(stream, 4).collect::<Vec<_>>())
    }));
    let Err(payload) = result else {
        panic!("invariant: the first future's poll panic must unwind through the stream");
    };
    assert_eq!(
        crate::test_support::panic_message(payload.as_ref()),
        "poll failure sentinel"
    );
    assert_eq!(drops.load(Ordering::SeqCst), 4);
}

/// Holds a `&mut` to its own state across a pending poll, the shape of a leaf
/// future such as a cooperative yield. The borrow is a child of the pointer the
/// slab handed to `poll`, so the slab must never form a reference over the
/// future's bytes between polls (Stacked Borrows, checked under Miri).
async fn borrow_own_state_across_pending(value: usize) -> usize {
    let mut yielded = false;
    let flag = &mut yielded;
    core::future::poll_fn(|context| {
        if *flag {
            Poll::Ready(())
        } else {
            *flag = true;
            context.waker().wake_by_ref();
            Poll::Pending
        }
    })
    .await;
    value
}

#[test]
fn ordered_slots_keep_futures_borrowing_their_own_state_valid() {
    let stream = futures::stream::iter((0..37).map(borrow_own_state_across_pending));
    let values = futures::executor::block_on(retained_buffered(stream, 5).collect::<Vec<_>>());
    assert_eq!(values, (0..37).collect::<Vec<_>>());
}

#[test]
fn unordered_slots_keep_futures_borrowing_their_own_state_valid() {
    let stream = futures::stream::iter((0..37).map(borrow_own_state_across_pending));
    let mut values = futures::executor::block_on(retained_unordered(stream, 5).collect::<Vec<_>>());
    values.sort_unstable();
    assert_eq!(values, (0..37).collect::<Vec<_>>());
}

#[test]
fn slot_slab_keeps_the_auto_traits_of_its_futures() {
    fn is_send<T: Send>() {}
    fn is_sync<T: Sync>() {}
    fn is_unpin<T: Unpin>() {}

    is_send::<RetainedSlots<PendingOnce<u64>>>();
    is_sync::<RetainedSlots<PendingOnce<u64>>>();
    is_unpin::<RetainedSlots<PhantomPinned>>();
}
