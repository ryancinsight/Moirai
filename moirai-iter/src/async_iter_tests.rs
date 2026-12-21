use super::*;
use moirai_executor::block_on;
use std::future::Future;
use std::pin::pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::{Context, Poll, Wake, Waker};

/// A user future that returns `Pending` exactly once (re-waking itself) before
/// yielding its value. Driving a terminal over items backed by this future
/// forces the terminal's `poll` to observe `Pending` — proving it awaits
/// cooperatively instead of blocking the executor synchronously.
struct PendingOnce<T> {
    value: Option<T>,
    yielded: bool,
}

impl<T> PendingOnce<T> {
    fn new(value: T) -> Self {
        Self {
            value: Some(value),
            yielded: false,
        }
    }
}

impl<T: Unpin> Future for PendingOnce<T> {
    type Output = T;

    fn poll(mut self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<T> {
        if !self.yielded {
            self.yielded = true;
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        Poll::Ready(
            self.value
                .take()
                .expect("PendingOnce polled after completion"),
        )
    }
}

/// Waker that records whether it was woken, so a manual poll loop can advance
/// only when the future asked to be re-polled.
struct FlagWaker(AtomicBool);

impl Wake for FlagWaker {
    fn wake(self: Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
    fn wake_by_ref(self: &Arc<Self>) {
        self.0.store(true, Ordering::SeqCst);
    }
}

/// Manually drive a future to completion, counting how many `Pending` polls it
/// returns. A synchronous `block_on`-in-`poll` terminal would complete in a
/// single poll (count `0`); a cooperative terminal yields `Pending` at least
/// once per pending item future.
fn drive_counting_pending<F: Future>(fut: F) -> (F::Output, usize) {
    let flag = Arc::new(FlagWaker(AtomicBool::new(true)));
    let waker = Waker::from(Arc::clone(&flag));
    let mut cx = Context::from_waker(&waker);
    let mut fut = pin!(fut);
    let mut pending_polls = 0usize;
    loop {
        assert!(
            flag.0.swap(false, Ordering::SeqCst),
            "future returned Pending without registering a wake — would stall"
        );
        match fut.as_mut().poll(&mut cx) {
            Poll::Ready(out) => return (out, pending_polls),
            Poll::Pending => pending_polls += 1,
        }
    }
}

#[test]
fn for_each_awaits_cooperatively_without_blocking() {
    let seen = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_for_closure = Arc::clone(&seen);
    let fut = vec![1, 2, 3].into_async_iter().for_each(move |item| {
        let seen = Arc::clone(&seen_for_closure);
        async move {
            let doubled = PendingOnce::new(item * 2).await;
            seen.lock().expect("mutex poisoned").push(doubled);
        }
    });
    let ((), pending_polls) = drive_counting_pending(fut);
    assert_eq!(*seen.lock().expect("mutex poisoned"), vec![2, 4, 6]);
    assert_eq!(pending_polls, 3, "one Pending per item future");
}

#[test]
fn fold_threads_accumulator_across_cooperative_polls() {
    let fut = vec![1, 2, 3, 4]
        .into_async_iter()
        .fold(100, |acc, item| async move {
            PendingOnce::new(acc - item).await
        });
    let (folded, pending_polls) = drive_counting_pending(fut);
    assert_eq!(folded, 90);
    assert_eq!(pending_polls, 4);
}

#[test]
fn reduce_accumulates_across_cooperative_polls() {
    let fut = vec![1, 2, 3, 4]
        .into_async_iter()
        .reduce(|left, right| async move { PendingOnce::new(left + right).await });
    let (reduced, pending_polls) = drive_counting_pending(fut);
    assert_eq!(reduced, Some(10));
    // Three reduce steps for four items, each pending once.
    assert_eq!(pending_polls, 3);
}

#[test]
fn reduce_empty_input_yields_none_without_pending() {
    let fut = Vec::<i32>::new()
        .into_async_iter()
        .reduce(|left, right| async move { PendingOnce::new(left + right).await });
    let (reduced, pending_polls) = drive_counting_pending(fut);
    assert_eq!(reduced, None);
    assert_eq!(pending_polls, 0);
}

#[test]
fn async_source_iterators_store_only_their_cursor() {
    // The allocation, its cursor and one erased drop function: the extra word
    // keeps `std::vec::IntoIter`'s dropck semantics on stable Rust.
    assert_eq!(
        std::mem::size_of::<AsyncVecIter<u64>>(),
        std::mem::size_of::<std::vec::IntoIter<u64>>() + std::mem::size_of::<usize>()
    );
    assert_eq!(
        std::mem::size_of::<AsyncRangeIter>(),
        std::mem::size_of::<std::ops::Range<usize>>()
    );
}

#[test]
#[expect(
    clippy::needless_late_init,
    reason = "declaring the iterator before the data it borrows is the dropck case under test"
)]
fn async_vec_iter_may_outlive_data_its_items_borrow() {
    // Compiles only if dropping the iterator does not require `&String` to be
    // live, as with `std::vec::IntoIter` (#[may_dangle]).
    let it: AsyncVecIter<&String>;
    let s = String::from("x");
    it = vec![&s].into_async_iter();
    assert_eq!(it.size_hint(), (1, Some(1)));
}

#[test]
fn test_async_vec_iter() {
    block_on(async {
        let data = vec![1, 2, 3, 4, 5];
        let iter = data.into_async_iter();

        let result: Vec<i32> = iter.collect().await;
        assert_eq!(result, vec![1, 2, 3, 4, 5]);
    });
}

#[test]
fn test_async_map() {
    block_on(async {
        let data = vec![1, 2, 3, 4, 5];
        let iter = data.into_async_iter();

        let doubled = iter.map(|x| async move { x * 2 });
        let result: Vec<i32> = doubled.collect().await;
        assert_eq!(result, vec![2, 4, 6, 8, 10]);
    });
}

#[test]
fn test_async_take_skip_window_values() {
    block_on(async {
        let result: Vec<i32> = vec![1, 2, 3, 4, 5, 6]
            .into_async_iter()
            .take(5)
            .skip(2)
            .collect()
            .await;

        assert_eq!(result, vec![3, 4, 5]);

        let empty: Vec<i32> = vec![1, 2].into_async_iter().skip(3).collect().await;
        assert_eq!(empty, Vec::<i32>::new());
    });
}

#[test]
fn test_async_enumerate_zip_values() {
    block_on(async {
        let right = vec![10, 20, 30, 40].into_async_iter();
        let result: Vec<(usize, (i32, i32))> = vec![1, 2, 3]
            .into_async_iter()
            .zip(right)
            .enumerate()
            .collect()
            .await;

        assert_eq!(result, vec![(0, (1, 10)), (1, (2, 20)), (2, (3, 30))]);
    });
}

#[test]
fn test_parallel_async_map() {
    block_on(async {
        let data = vec![1, 2, 3, 4, 5];
        let iter = data.into_async_iter().into_parallel();

        let doubled = iter.par_map(2, |x| async move { x * 2 });
        let result: Vec<i32> = doubled.collect().await;
        assert_eq!(result, vec![2, 4, 6, 8, 10]);
    });
}

#[test]
fn test_parallel_async_map_uses_bounded_in_flight_work() {
    block_on(async {
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let result: Vec<usize> = (0..8)
            .collect::<Vec<_>>()
            .into_async_iter()
            .into_parallel()
            .par_map(3, {
                let active = Arc::clone(&active);
                let max_active = Arc::clone(&max_active);
                move |item| {
                    let active = Arc::clone(&active);
                    let max_active = Arc::clone(&max_active);
                    let mut yielded = false;
                    futures::future::poll_fn(move |cx| {
                        if !yielded {
                            yielded = true;
                            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                            max_active.fetch_max(now, Ordering::SeqCst);
                            cx.waker().wake_by_ref();
                            return Poll::Pending;
                        }
                        active.fetch_sub(1, Ordering::SeqCst);
                        Poll::Ready(item * 2)
                    })
                }
            })
            .collect()
            .await;

        assert_eq!(result, vec![0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(max_active.load(Ordering::SeqCst), 3);
        assert_eq!(active.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn test_parallel_async_filter_uses_bounded_in_flight_work() {
    block_on(async {
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let result: Vec<usize> = (0..8)
            .collect::<Vec<_>>()
            .into_async_iter()
            .into_parallel()
            .par_filter(4, {
                let active = Arc::clone(&active);
                let max_active = Arc::clone(&max_active);
                move |item| {
                    let item = *item;
                    let active = Arc::clone(&active);
                    let max_active = Arc::clone(&max_active);
                    let mut yielded = false;
                    futures::future::poll_fn(move |cx| {
                        if !yielded {
                            yielded = true;
                            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                            max_active.fetch_max(now, Ordering::SeqCst);
                            cx.waker().wake_by_ref();
                            return Poll::Pending;
                        }
                        active.fetch_sub(1, Ordering::SeqCst);
                        Poll::Ready(item % 2 == 0)
                    })
                }
            })
            .collect()
            .await;

        assert_eq!(result, vec![0, 2, 4, 6]);
        assert_eq!(max_active.load(Ordering::SeqCst), 4);
        assert_eq!(active.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn test_parallel_async_for_each_uses_bounded_in_flight_work() {
    block_on(async {
        let active = Arc::new(AtomicUsize::new(0));
        let max_active = Arc::new(AtomicUsize::new(0));
        let sum = Arc::new(AtomicUsize::new(0));
        (0..8)
            .collect::<Vec<_>>()
            .into_async_iter()
            .into_parallel()
            .par_for_each(2, {
                let active = Arc::clone(&active);
                let max_active = Arc::clone(&max_active);
                let sum = Arc::clone(&sum);
                move |item| {
                    let active = Arc::clone(&active);
                    let max_active = Arc::clone(&max_active);
                    let sum = Arc::clone(&sum);
                    let mut yielded = false;
                    futures::future::poll_fn(move |cx| {
                        if !yielded {
                            yielded = true;
                            let now = active.fetch_add(1, Ordering::SeqCst) + 1;
                            max_active.fetch_max(now, Ordering::SeqCst);
                            cx.waker().wake_by_ref();
                            return Poll::Pending;
                        }
                        sum.fetch_add(item, Ordering::SeqCst);
                        active.fetch_sub(1, Ordering::SeqCst);
                        Poll::Ready(())
                    })
                }
            })
            .await;

        assert_eq!(sum.load(Ordering::SeqCst), 28);
        assert_eq!(max_active.load(Ordering::SeqCst), 2);
        assert_eq!(active.load(Ordering::SeqCst), 0);
    });
}

#[test]
fn par_for_each_completes_work_awaiting_native_moirai_timers() {
    block_on(async {
        let count = Arc::new(AtomicUsize::new(0));
        let count_for_items = Arc::clone(&count);

        (0..4)
            .collect::<Vec<_>>()
            .into_async_iter()
            .into_parallel()
            .par_for_each(2, move |_| {
                let count = Arc::clone(&count_for_items);
                async move {
                    moirai_async::timer::sleep(std::time::Duration::from_millis(5)).await;
                    count.fetch_add(1, Ordering::SeqCst);
                }
            })
            .await;

        assert_eq!(count.load(Ordering::SeqCst), 4);
    });
}

#[test]
fn test_async_filter_fold_reduce_values() {
    block_on(async {
        let filtered: Vec<i32> = vec![1, 2, 3, 4, 5, 6]
            .into_async_iter()
            .filter(|value| {
                let value = *value;
                async move { value % 2 == 0 }
            })
            .collect()
            .await;
        assert_eq!(filtered, vec![2, 4, 6]);

        let folded = vec![1, 2, 3]
            .into_async_iter()
            .fold(10, |acc, item| async move { acc - item })
            .await;
        assert_eq!(folded, 4);

        let reduced = vec![1, 2, 3, 4]
            .into_async_iter()
            .reduce(|left, right| async move { left + right })
            .await;
        assert_eq!(reduced, Some(10));
    });
}

#[test]
fn nothing_runs_before_the_terminal_is_polled() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_in_map = Arc::clone(&calls);
    let terminal = AsyncRangeIter::new(0, 1000)
        .map(move |x| {
            calls_in_map.fetch_add(1, Ordering::SeqCst);
            async move { x }
        })
        .take(2)
        .for_each(|_| async {});
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "constructing a terminal runs no user code"
    );
    drop(terminal);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "dropping it unpolled runs none either"
    );
}

#[test]
fn take_stops_pulling_its_upstream() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_in_map = Arc::clone(&calls);
    let taken: Vec<usize> = block_on(
        AsyncRangeIter::new(0, 1000)
            .map(move |x| {
                calls_in_map.fetch_add(1, Ordering::SeqCst);
                async move { x * 3 }
            })
            .take(2)
            .collect(),
    );
    assert_eq!(taken, vec![0, 3]);
    assert_eq!(
        calls.load(Ordering::SeqCst),
        2,
        "take(2) runs the map closure twice"
    );
}

#[test]
fn skip_then_take_pulls_only_the_needed_prefix() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_in_map = Arc::clone(&calls);
    let window: Vec<usize> = block_on(
        AsyncRangeIter::new(0, 1000)
            .map(move |x| {
                calls_in_map.fetch_add(1, Ordering::SeqCst);
                async move { x }
            })
            .skip(3)
            .take(2)
            .collect(),
    );
    assert_eq!(window, vec![3, 4]);
    assert_eq!(calls.load(Ordering::SeqCst), 5);
}

/// One-shot signal: a future that completes once a sibling sets it.
#[derive(Default)]
struct Signal {
    set: bool,
    waker: Option<Waker>,
}

struct WaitSignal(Arc<std::sync::Mutex<Signal>>);

impl Future for WaitSignal {
    type Output = ();

    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut signal = self.0.lock().expect("signal mutex");
        if signal.set {
            Poll::Ready(())
        } else {
            signal.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

#[test]
fn pipeline_completes_when_a_sibling_future_releases_its_items() {
    // Regression for #801: `collect` used to park the polling thread in a nested
    // `block_on`, so the sibling that completes the map future never ran.
    let signal = Arc::new(std::sync::Mutex::new(Signal::default()));
    let waiting = Arc::clone(&signal);
    let collect = AsyncRangeIter::new(0, 3)
        .map(move |x| {
            let wait = WaitSignal(Arc::clone(&waiting));
            async move {
                wait.await;
                x + 10
            }
        })
        .collect::<Vec<_>>();
    let producer = async move {
        let mut state = signal.lock().expect("signal mutex");
        state.set = true;
        if let Some(waker) = state.waker.take() {
            waker.wake();
        }
    };
    let (collected, ()) = block_on(async { futures::join!(collect, producer) });
    assert_eq!(collected, vec![10, 11, 12]);
}

#[test]
fn map_and_filter_propagate_pending_from_item_futures() {
    let fut = vec![1, 2, 3, 4]
        .into_async_iter()
        .map(|x| PendingOnce::new(x * 2))
        .filter(|x| PendingOnce::new(*x != 4))
        .collect::<Vec<_>>();
    let (collected, pending_polls) = drive_counting_pending(fut);
    assert_eq!(collected, vec![2, 6, 8]);
    assert_eq!(
        pending_polls, 8,
        "one Pending per map and per filter future"
    );
}

#[test]
fn next_pulls_items_one_at_a_time() {
    let mut iter = vec!["a", "b"].into_async_iter().enumerate();
    block_on(async {
        assert_eq!(iter.next().await, Some((0, "a")));
        assert_eq!(iter.next().await, Some((1, "b")));
        assert_eq!(iter.next().await, None);
        assert_eq!(iter.next().await, None);
    });
}

#[test]
fn zip_holds_the_left_item_while_the_right_side_is_pending() {
    let left = vec![1, 2, 3].into_async_iter();
    let right = vec![10, 20].into_async_iter().map(PendingOnce::new);
    let fut = left.zip(right).collect::<Vec<_>>();
    let (pairs, pending_polls) = drive_counting_pending(fut);
    assert_eq!(pairs, vec![(1, 10), (2, 20)]);
    assert_eq!(pending_polls, 2);
}

#[test]
fn par_map_pulls_lazily_and_respects_take() {
    let calls = Arc::new(AtomicUsize::new(0));
    let calls_in_map = Arc::clone(&calls);
    let taken: Vec<usize> = block_on(
        AsyncRangeIter::new(0, 1000)
            .into_parallel()
            .par_map(4, move |x| {
                calls_in_map.fetch_add(1, Ordering::SeqCst);
                async move { x }
            })
            .take(3)
            .collect(),
    );
    assert_eq!(taken, vec![0, 1, 2]);
    let ran = calls.load(Ordering::SeqCst);
    assert!(
        (3..=4 + 3).contains(&ran),
        "at most the concurrency window beyond what take needs, ran {ran}"
    );
}

#[test]
fn size_hints_are_exact_for_exact_sources() {
    let iter = AsyncRangeIter::new(2, 12)
        .map(|x| async move { x })
        .skip(3)
        .take(4);
    assert_eq!(iter.size_hint(), (4, Some(4)));
    assert_eq!(
        vec![1u8; 5].into_async_iter().enumerate().size_hint(),
        (5, Some(5))
    );
}

/// Source with no size hint, so `collect` grows its buffer batch by batch.
struct Unhinted(usize);

impl AsyncIterator for Unhinted {
    type Item = usize;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.0 == 0 {
            return Poll::Ready(None);
        }
        this.0 -= 1;
        Poll::Ready(Some(this.0))
    }
}

#[test]
fn collect_crosses_batch_boundaries_without_a_size_hint() {
    let collected: Vec<usize> = block_on(Unhinted(200).collect());
    assert_eq!(collected, (0..200).rev().collect::<Vec<_>>());
}

#[test]
fn collect_keeps_items_buffered_across_pending_polls() {
    let fut = AsyncRangeIter::new(0, 150)
        .map(|x| async move {
            if x % 50 == 0 {
                PendingOnce::new(x).await
            } else {
                x
            }
        })
        .collect::<Vec<_>>();
    let (collected, pending_polls) = drive_counting_pending(fut);
    assert_eq!(collected, (0..150).collect::<Vec<_>>());
    assert_eq!(pending_polls, 3);
}

#[test]
fn filtered_collect_returns_excess_presized_capacity() {
    let kept: Vec<usize> = block_on(
        AsyncRangeIter::new(0, 1000)
            .filter(|x| {
                let x = *x;
                async move { x % 10 == 0 }
            })
            .collect(),
    );
    assert_eq!(kept.len(), 100);
    assert!(
        kept.capacity() <= 2 * kept.len(),
        "capacity {}",
        kept.capacity()
    );
}
