//! Cooperative driver with an explicit per-poll work bound.
use core::{future::poll_fn, num::NonZeroUsize, pin::pin, task::Poll};
use futures_core::Stream;

/// Consume a stream with one concrete, potentially suspending transition.
///
/// A pending transition retains its item and exclusive access to the
/// accumulator. No next item is requested until that transition succeeds.
/// The source and step futures are pinned in the driver without boxing.
/// The driver self-wakes and yields after each `budget` successes,
/// including an exact final multiple before the end-of-stream poll.
///
/// # Errors
/// Returns the first step error in delivery order. Cancellation by drop
/// releases owned work. External effects of prior steps are retained.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use moirai_stream::try_fold_async;
/// let work = try_fold_async(futures::stream::iter([2, 3]), 1,
///     NonZeroUsize::MIN, async |s: &mut u32, n| {
///         *s *= core::future::ready(n).await;
///         Ok::<_, ()>(())
///     });
/// assert_eq!(futures::executor::block_on(work), Ok(6));
/// ```
#[inline]
pub async fn try_fold_async<S, State, F, E>(
    source: S,
    mut state: State,
    budget: NonZeroUsize,
    mut step: F,
) -> Result<State, E>
where
    S: Stream,
    F: AsyncFnMut(&mut State, S::Item) -> Result<(), E>,
{
    let mut input = pin!(source);
    loop {
        for _ in 0..budget.get() {
            let Some(item) = poll_fn(|cx| input.as_mut().poll_next(cx)).await else {
                return Ok(state);
            };
            step(&mut state, item).await?;
        }
        let mut yield_once = true;
        poll_fn(|cx| {
            if core::mem::take(&mut yield_once) {
                cx.waker().wake_by_ref();
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await;
    }
}
