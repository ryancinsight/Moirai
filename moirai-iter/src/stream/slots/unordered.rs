//! Completion-order retained-future stream execution.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

use futures_core::Stream;

use super::buffer::BufferedSource;

/// Completion-order bounded stream used when output order is irrelevant.
pub(crate) struct RetainedUnordered<S>
where
    S: Stream,
    S::Item: Future,
{
    buffer: BufferedSource<S>,
}

/// Buffer `source` without retaining a task node per item.
pub(crate) fn retained_unordered<S>(source: S, limit: usize) -> RetainedUnordered<S>
where
    S: Stream,
    S::Item: Future,
{
    RetainedUnordered {
        buffer: BufferedSource::new(source, limit),
    }
}

impl<S> Stream for RetainedUnordered<S>
where
    S: Stream,
    S::Item: Future,
{
    type Item = <S::Item as Future>::Output;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // `source` and each future have independent pinned ownership. The
        // outer value contains no self-reference and may therefore be moved.
        let this = self.get_mut();
        this.buffer.fill(context, |_, _| {});
        let mut budget = this.buffer.slots.capacity();
        if let Some((slot, output)) = this.buffer.poll_ready(&mut budget) {
            this.buffer.release(slot);
            return Poll::Ready(Some(output));
        }

        if this.buffer.is_finished() {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    }
}
