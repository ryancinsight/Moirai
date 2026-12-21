//! Ordered retained-future stream execution.

use core::future::Future;
use core::mem::MaybeUninit;
use core::pin::Pin;
use core::task::{Context, Poll};

use futures_core::Stream;

use super::{ORDER_END, buffer::BufferedSource};

/// Ordered bounded stream whose future slabs are retained and refilled.
pub(crate) struct RetainedBuffered<S>
where
    S: Stream,
    S::Item: Future,
{
    buffer: BufferedSource<S>,
    outputs: Vec<MaybeUninit<<S::Item as Future>::Output>>,
    ordered_head: usize,
    ordered_tail: usize,
}

// Moving the stream moves only owning pointers and the output-vector header.
// In-flight futures remain in independently pinned boxes, and completed output
// elements are not exposed through a pinned reference.
impl<S> Unpin for RetainedBuffered<S>
where
    S: Stream,
    S::Item: Future,
{
}

struct CompletedOutputDropGuard<'a, S>
where
    S: Stream,
    S::Item: Future,
{
    stream: &'a mut RetainedBuffered<S>,
}

impl<S> Drop for CompletedOutputDropGuard<'_, S>
where
    S: Stream,
    S::Item: Future,
{
    fn drop(&mut self) {
        while self.stream.drop_next_completed_output() {}
    }
}

/// Buffer `source` in input order with storage proportional to reachable work.
pub(crate) fn retained_buffered<S>(source: S, limit: usize) -> RetainedBuffered<S>
where
    S: Stream,
    S::Item: Future,
{
    let buffer = BufferedSource::new(source, limit);
    let output_capacity = buffer.slots.capacity();
    let mut outputs = Vec::with_capacity(output_capacity);
    outputs.resize_with(output_capacity, MaybeUninit::uninit);
    RetainedBuffered {
        buffer,
        outputs,
        ordered_head: ORDER_END,
        ordered_tail: ORDER_END,
    }
}

impl<S> RetainedBuffered<S>
where
    S: Stream,
    S::Item: Future,
{
    fn fill(&mut self, context: &mut Context<'_>) {
        let Self {
            buffer,
            outputs,
            ordered_head,
            ordered_tail,
        } = self;
        buffer.fill(context, |slots, slot| {
            if outputs.len() < slots.capacity() {
                outputs.resize_with(slots.capacity(), MaybeUninit::uninit);
            }
            let global = slot.global_index();
            if *ordered_tail == ORDER_END {
                debug_assert_eq!(*ordered_head, ORDER_END);
                *ordered_head = global;
            } else {
                let tail = slots.key_from_global(*ordered_tail);
                slots.set_order_next(tail, global);
            }
            *ordered_tail = global;
        });
    }

    fn take_next_output(&mut self) -> Option<<S::Item as Future>::Output> {
        if self.ordered_head == ORDER_END {
            return None;
        }
        let slot = self.buffer.slots.key_from_global(self.ordered_head);
        let output = self
            .outputs
            .get_mut(self.ordered_head)
            .expect("invariant: retained output slot is in bounds");
        let next = self.buffer.slots.take_completed_next(slot)?;
        self.ordered_head = next;
        if next == ORDER_END {
            self.ordered_tail = ORDER_END;
        }
        // SAFETY: `Completed` is published only after this physical output
        // cell is initialized. `take_completed_next` transitioned the slot to
        // `Detached`, making this the unique read before vacancy reuse.
        let output = unsafe { output.assume_init_read() };
        self.buffer.release(slot);
        Some(output)
    }

    fn drop_next_completed_output(&mut self) -> bool {
        if self.ordered_head == ORDER_END {
            return false;
        }
        let global = self.ordered_head;
        let slot = self.buffer.slots.key_from_global(global);
        let next = self.buffer.slots.order_next(slot);
        self.ordered_head = next;
        if next == ORDER_END {
            self.ordered_tail = ORDER_END;
        }
        if self.buffer.slots.take_completed_next(slot).is_some() {
            let output = self
                .outputs
                .get_mut(global)
                .expect("invariant: completed output slot is in bounds");
            // SAFETY: `Completed` proves this cell was initialized, and the
            // transition to `Detached` plus the advanced head makes this its
            // unique drop even if the output destructor unwinds.
            unsafe { output.assume_init_drop() };
        }
        true
    }

    #[cfg(test)]
    pub(super) fn storage_capacities(&self) -> (usize, usize) {
        (self.buffer.slots.capacity(), self.outputs.len())
    }
}

impl<S> Drop for RetainedBuffered<S>
where
    S: Stream,
    S::Item: Future,
{
    fn drop(&mut self) {
        let guard = CompletedOutputDropGuard { stream: self };
        while guard.stream.drop_next_completed_output() {}
    }
}

impl<S> Stream for RetainedBuffered<S>
where
    S: Stream,
    S::Item: Future,
{
    type Item = <S::Item as Future>::Output;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // `source` and each future have independent pinned ownership. The
        // outer value contains no self-reference and may therefore be moved.
        let this = self.get_mut();
        this.fill(context);

        if let Some(output) = this.take_next_output() {
            return Poll::Ready(Some(output));
        }

        let mut budget = this.buffer.slots.capacity();
        while let Some((slot, output)) = this.buffer.poll_ready(&mut budget) {
            let destination = this
                .outputs
                .get_mut(slot.global_index())
                .expect("invariant: retained output index is in bounds");
            destination.write(output);
            this.buffer.slots.mark_completed(slot);
        }

        if let Some(output) = this.take_next_output() {
            Poll::Ready(Some(output))
        } else if this.buffer.finish() {
            // Every initialized output has been yielded when the buffer
            // finishes, so the remaining cells hold no values to drop.
            this.outputs = Vec::new();
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        // Every admitted future yields exactly one output, in order.
        self.buffer.size_hint()
    }
}
