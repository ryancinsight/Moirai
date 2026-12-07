use super::*;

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
