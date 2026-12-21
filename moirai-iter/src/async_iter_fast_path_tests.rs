//! Tests for the ready fast paths: futures that finish on their first poll,
//! the drain loop, and in-place collection into the source vector.

use super::*;
use moirai_executor::block_on;
use std::collections::BTreeSet;
use std::future::Future;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::{Pin, pin};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll, Waker};

/// Counts how many values were dropped.
#[derive(Clone, Debug, Default)]
struct Drops(Arc<AtomicUsize>);

impl Drops {
    fn count(&self) -> usize {
        self.0.load(Ordering::SeqCst)
    }

    fn item(&self, value: u64) -> Tracked {
        Tracked {
            value,
            drops: self.clone(),
        }
    }
}

/// A value whose drop is counted.
#[derive(Debug)]
struct Tracked {
    value: u64,
    drops: Drops,
}

impl Drop for Tracked {
    fn drop(&mut self) {
        self.drops.0.fetch_add(1, Ordering::SeqCst);
    }
}

/// A future that is pending `pending` times (re-waking itself) and then
/// yields `value`. A panic message makes it panic instead of finishing.
struct Scripted<T> {
    value: Option<T>,
    pending: usize,
    panic_with: Option<&'static str>,
    _guard: Option<Tracked>,
}

impl<T> Scripted<T> {
    fn ready(value: T) -> Self {
        Self::after(0, value)
    }

    fn after(pending: usize, value: T) -> Self {
        Self {
            value: Some(value),
            pending,
            panic_with: None,
            _guard: None,
        }
    }

    fn guarded(mut self, guard: Tracked) -> Self {
        self._guard = Some(guard);
        self
    }

    fn panicking(mut self, message: &'static str) -> Self {
        self.panic_with = Some(message);
        self
    }
}

impl<T: Unpin> Future for Scripted<T> {
    type Output = T;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        if self.pending > 0 {
            self.pending -= 1;
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        if let Some(message) = self.panic_with {
            panic!("{message}");
        }
        Poll::Ready(self.value.take().expect("polled after completion"))
    }
}

fn poll_once<F: Future + ?Sized>(fut: Pin<&mut F>) -> Poll<F::Output> {
    fut.poll(&mut Context::from_waker(Waker::noop()))
}

fn poll_next_once<I: AsyncIterator + Unpin>(iter: &mut I) -> Poll<Option<I::Item>> {
    Pin::new(iter).poll_next(&mut Context::from_waker(Waker::noop()))
}

#[test]
fn a_ready_future_is_dropped_before_its_output_is_yielded() {
    let futures = Drops::default();
    let mut iter = vec![1_u64, 2, 3]
        .into_async_iter()
        .map(|x| Scripted::ready(x * 10).guarded(futures.item(x)));
    assert_eq!(poll_next_once(&mut iter), Poll::Ready(Some(10)));
    assert_eq!(futures.count(), 1, "the finished future is gone");
    // A ready future never occupies the slot, so nothing is counted in flight.
    assert_eq!(iter.size_hint(), (2, Some(2)));
    assert_eq!(block_on(iter.collect::<Vec<_>>()), vec![20, 30]);
    assert_eq!(futures.count(), 3);
}

#[test]
fn a_pending_future_stays_in_flight_until_it_finishes() {
    let futures = Drops::default();
    let mut iter = vec![1_u64, 2]
        .into_async_iter()
        .map(|x| Scripted::after(1, x).guarded(futures.item(x)));
    assert_eq!(poll_next_once(&mut iter), Poll::Pending);
    assert_eq!(
        iter.size_hint(),
        (2, Some(2)),
        "one source item, one in flight"
    );
    assert_eq!(futures.count(), 0);
    assert_eq!(poll_next_once(&mut iter), Poll::Ready(Some(1)));
    assert_eq!(futures.count(), 1);
    assert_eq!(iter.size_hint(), (1, Some(1)));
}

#[test]
fn dropping_an_adapter_drops_its_pending_future_once() {
    let futures = Drops::default();
    let items = Drops::default();
    let source: Vec<Tracked> = (0..4).map(|x| items.item(x)).collect();
    let mut iter = source
        .into_async_iter()
        .filter(|item| Scripted::after(1, item.value % 2 == 0).guarded(futures.item(0)));
    assert_eq!(
        poll_next_once(&mut iter).map(|item| item.is_some()),
        Poll::Pending
    );
    drop(iter);
    assert_eq!(futures.count(), 1, "the pending predicate is dropped once");
    assert_eq!(
        items.count(),
        4,
        "the parked candidate and the unread items"
    );
}

#[test]
fn a_panicking_future_is_dropped_once_with_its_adapter() {
    let futures = Drops::default();
    for pending in [0, 1] {
        let mut iter = vec![1_u64].into_async_iter().map(|x| {
            Scripted::after(pending, x)
                .guarded(futures.item(x))
                .panicking("item future failed")
        });
        let unwound = catch_unwind(AssertUnwindSafe(|| block_on(iter.next())))
            .expect_err("the item future panics");
        assert_eq!(
            crate::test_support::panic_message(&*unwound),
            "item future failed"
        );
        drop(iter);
    }
    assert_eq!(
        futures.count(),
        2,
        "each panicked future is dropped exactly once"
    );
}

#[test]
fn ready_terminals_finish_in_one_poll() {
    let fut = pin!(
        AsyncRangeIter::new(0, 1000)
            .map(|x| async move { x + 1 })
            .filter(|x| {
                let x = *x;
                async move { x % 3 == 0 }
            })
            .fold(0, |sum, x| async move { sum + x })
    );
    let expected = (1..=1000).filter(|x| x % 3 == 0).sum::<usize>();
    assert_eq!(poll_once(fut), Poll::Ready(expected));

    let seen = AtomicUsize::new(0);
    let fut = pin!(
        AsyncRangeIter::new(0, 100)
            .enumerate()
            .skip(10)
            .take(50)
            .for_each(|(position, x)| {
                assert_eq!(position, x);
                seen.fetch_add(1, Ordering::SeqCst);
                async {}
            })
    );
    assert_eq!(poll_once(fut), Poll::Ready(()));
    assert_eq!(seen.load(Ordering::SeqCst), 50);
}

#[test]
fn a_drain_resumes_after_each_pending_stage() {
    // Every third item pends in the map, every fifth in the filter.
    let fut = (0..30_u64)
        .collect::<Vec<_>>()
        .into_async_iter()
        .map(|x| Scripted::after(usize::from(x % 3 == 0), x))
        .filter(|x| Scripted::after(usize::from(x % 5 == 0), x % 2 == 0))
        .zip(AsyncRangeIter::new(0, 100).map(|y| Scripted::after(usize::from(y % 7 == 0), y)))
        .enumerate()
        .skip(2)
        .take(10)
        .collect::<Vec<_>>();
    let collected = block_on(fut);
    let expected: Vec<_> = (0..30_u64)
        .filter(|x| x % 2 == 0)
        .zip(0..100)
        .enumerate()
        .skip(2)
        .take(10)
        .collect();
    assert_eq!(collected, expected);
}

#[test]
fn skip_past_the_end_stays_exhausted() {
    let mut iter = vec![1, 2, 3].into_async_iter().skip(10);
    block_on(async {
        assert_eq!(iter.next().await, None);
        assert_eq!(iter.next().await, None);
    });
    assert_eq!(block_on(iter.collect::<Vec<_>>()), Vec::<i32>::new());
}

#[test]
fn in_place_collect_reuses_the_source_allocation() {
    let source: Vec<u64> = (0..1000).collect();
    let allocation = source.as_ptr();
    let kept: Vec<u64> = block_on(
        source
            .into_async_iter()
            .map(|x| async move { x * 3 })
            .filter(|x| {
                let x = *x;
                async move { x % 4 != 0 }
            })
            .skip(5)
            .take(600)
            .collect(),
    );
    assert_eq!(kept.as_ptr(), allocation);
    assert_eq!(
        kept.capacity(),
        1000,
        "at least half full, so the source capacity is kept"
    );
    let expected: Vec<u64> = (0..1000)
        .map(|x| x * 3)
        .filter(|x| x % 4 != 0)
        .skip(5)
        .take(600)
        .collect();
    assert_eq!(kept, expected);
}

#[test]
fn in_place_collect_shrinks_a_mostly_empty_result() {
    let source: Vec<u64> = (0..1000).collect();
    let kept: Vec<u64> = block_on(
        source
            .into_async_iter()
            .map(|x| async move { x * 3 })
            .skip(5)
            .take(200)
            .collect(),
    );
    assert_eq!(kept, (5..205).map(|x| x * 3).collect::<Vec<u64>>());
    assert_eq!(
        kept.capacity(),
        kept.len(),
        "a short window does not keep the whole source allocation"
    );
}

#[test]
fn in_place_collect_starts_after_items_already_pulled() {
    // Eight outputs in sixteen slots: exactly half full, so nothing shrinks.
    let mut source = Vec::with_capacity(16);
    source.extend(0..10_u64);
    let allocation = source.as_ptr();
    let mut iter = source.into_async_iter().map(|x| Scripted::ready(x + 100));
    block_on(async {
        assert_eq!(iter.next().await, Some(100));
        assert_eq!(iter.next().await, Some(101));
    });
    let rest: Vec<u64> = block_on(iter.collect());
    assert_eq!(rest, (102..110).collect::<Vec<_>>());
    assert_eq!(rest.as_ptr(), allocation);
    assert_eq!(rest.capacity(), 16);
}

#[test]
fn in_place_collect_drops_unread_items_and_outputs_once() {
    let drops = Drops::default();
    let source: Vec<Tracked> = (0..10).map(|x| drops.item(x)).collect();
    let taken: Vec<Tracked> = block_on(
        source
            .into_async_iter()
            .map(|item| async move { item })
            .take(3)
            .collect(),
    );
    assert_eq!(drops.count(), 7, "the seven unread items");
    assert_eq!(
        taken.iter().map(|item| item.value).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
    drop(taken);
    assert_eq!(drops.count(), 10);
}

#[test]
fn dropping_a_pending_in_place_collect_drops_everything_once() {
    let drops = Drops::default();
    let source: Vec<Tracked> = (0..10).map(|x| drops.item(x)).collect();
    let mut collect = Box::pin(
        source
            .into_async_iter()
            .map(|item| Scripted::after(usize::from(item.value == 4), item))
            .collect::<Vec<_>>(),
    );
    assert!(poll_once(collect.as_mut()).is_pending());
    assert_eq!(drops.count(), 0, "four outputs written, one item in flight");
    drop(collect);
    assert_eq!(drops.count(), 10);
}

#[test]
fn a_panic_during_an_in_place_collect_leaks_and_double_drops_nothing() {
    let drops = Drops::default();
    let source: Vec<Tracked> = (0..10).map(|x| drops.item(x)).collect();
    let collect = source
        .into_async_iter()
        .map(|item| {
            assert!(item.value != 6, "map closure failed");
            async move { item }
        })
        .collect::<Vec<_>>();
    let unwound =
        catch_unwind(AssertUnwindSafe(|| block_on(collect))).expect_err("the map closure panics");
    assert_eq!(
        crate::test_support::panic_message(&*unwound),
        "map closure failed"
    );
    assert_eq!(drops.count(), 10);
}

#[test]
fn collects_that_cannot_reuse_the_source_still_collect() {
    // A different output layout gets a buffer of its own.
    let narrowed: Vec<u32> = block_on(
        (0..100_u64)
            .collect::<Vec<_>>()
            .into_async_iter()
            .map(|x| async move { u32::try_from(x).expect("small") })
            .collect(),
    );
    assert_eq!(narrowed, (0..100).collect::<Vec<u32>>());

    // Zero-sized items are counted, not stored.
    let units: Vec<()> = block_on(vec![(); 7].into_async_iter().map(|()| async {}).collect());
    assert_eq!(units.len(), 7);

    // Any `FromIterator` target works from the reused buffer.
    let set: BTreeSet<u64> = block_on(
        vec![3_u64, 1, 3, 2]
            .into_async_iter()
            .map(|x| async move { x })
            .collect(),
    );
    assert_eq!(set.into_iter().collect::<Vec<_>>(), vec![1, 2, 3]);
}

/// An adapter from outside the crate: it may yield more than it pulls, so it
/// must never be handed the source buffer.
struct Doubling<I: AsyncIterator> {
    iter: I,
    held: Option<I::Item>,
}

impl<I> AsyncIterator for Doubling<I>
where
    I: AsyncIterator + Unpin,
    I::Item: Clone + Unpin,
{
    type Item = I::Item;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if let Some(item) = this.held.take() {
            return Poll::Ready(Some(item));
        }
        let next = std::task::ready!(Pin::new(&mut this.iter).poll_next(cx));
        this.held.clone_from(&next);
        Poll::Ready(next)
    }
}

#[test]
fn a_foreign_adapter_never_collects_in_place() {
    let source: Vec<u64> = (0..50).collect();
    let allocation = source.as_ptr();
    let doubled: Vec<u64> = block_on(
        Doubling {
            iter: source.into_async_iter(),
            held: None,
        }
        .map(|x| async move { x })
        .collect(),
    );
    assert_ne!(doubled.as_ptr(), allocation);
    let expected: Vec<u64> = (0..50).flat_map(|x| [x, x]).collect();
    assert_eq!(doubled, expected);
}

#[test]
fn parallel_adapters_forward_size_hints() {
    let mapped = AsyncRangeIter::new(0, 10)
        .into_parallel()
        .par_map(4, |x| async move { x });
    assert_eq!(mapped.size_hint(), (10, Some(10)));
    let mut filtered = mapped.into_parallel().par_filter(4, |x| {
        let x = *x;
        async move { x % 2 == 0 }
    });
    assert_eq!(filtered.size_hint(), (0, Some(10)));
    block_on(async {
        assert_eq!(filtered.next().await, Some(0));
    });
    let (_, upper) = filtered.size_hint();
    assert!(
        upper.is_some_and(|upper| upper <= 9),
        "upper bound {upper:?}"
    );
    let rest: Vec<usize> = block_on(filtered.collect());
    assert_eq!(rest, vec![2, 4, 6, 8]);
}

#[test]
fn the_trait_stays_object_safe_and_terminals_keep_their_auto_traits() {
    fn assert_send_sync<T: Send + Sync>(_: &T) {}
    let mut boxed: Box<dyn AsyncIterator<Item = u8> + Unpin> =
        Box::new(vec![1, 2].into_async_iter());
    let mut borrowed = &mut *boxed;
    assert_eq!(poll_next_once(&mut borrowed), Poll::Ready(Some(1)));
    let collect = vec![1_u64]
        .into_async_iter()
        .map(|x| async move { x })
        .collect::<Vec<_>>();
    assert_send_sync(&collect);
    assert_eq!(block_on(collect), vec![1]);
}
