//! Shared admission and polling for bounded future streams.

use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll};

use futures_core::Stream;

use super::{RetainedSlots, SlotKey};

pub(super) struct BufferedSource<S>
where
    S: Stream,
    S::Item: Future,
{
    source: Pin<Box<S>>,
    pub(super) slots: RetainedSlots<S::Item>,
    in_flight: usize,
    source_done: bool,
}

impl<S> BufferedSource<S>
where
    S: Stream,
    S::Item: Future,
{
    pub(super) fn new(source: S, limit: usize) -> Self {
        let limit = limit.max(1);
        let (lower, upper) = source.size_hint();
        let limit = upper.map_or(limit, |bound| limit.min(bound.max(1)));
        let exact = upper == Some(lower);
        let initial = if exact { limit.min(lower.max(1)) } else { 1 };
        Self {
            source: Box::pin(source),
            slots: RetainedSlots::new(limit, initial, exact && lower > 0),
            in_flight: 0,
            source_done: false,
        }
    }

    pub(super) fn fill(
        &mut self,
        context: &mut Context<'_>,
        mut inserted: impl FnMut(&mut RetainedSlots<S::Item>, SlotKey),
    ) {
        if !self.source_done {
            for _ in self.in_flight..self.slots.limit() {
                match self.source.as_mut().poll_next(context) {
                    Poll::Ready(Some(future)) => {
                        let slot = self.slots.insert(future);
                        self.in_flight += 1;
                        inserted(&mut self.slots, slot);
                    }
                    Poll::Ready(None) => {
                        self.source_done = true;
                        break;
                    }
                    Poll::Pending => break,
                }
            }
        }
        // Polling checks the retained ready bits after registration. A wake
        // during admission is therefore visible even before the parent waker
        // is registered or when the first block is allocated here.
        if !self.is_finished() {
            self.slots.register(context);
        }
    }

    #[inline]
    pub(super) fn poll_ready(
        &mut self,
        budget: &mut usize,
    ) -> Option<(SlotKey, <S::Item as Future>::Output)> {
        while *budget != 0 {
            *budget -= 1;
            let slot = self.slots.take_ready()?;
            if let Poll::Ready(output) = self.slots.poll(slot) {
                return Some((slot, output));
            }
        }
        None
    }

    pub(super) fn release(&mut self, slot: SlotKey) {
        self.slots.return_vacant(slot);
        self.in_flight -= 1;
    }

    fn is_finished(&self) -> bool {
        self.source_done && self.in_flight == 0
    }

    pub(super) fn finish(&mut self) -> bool {
        if !self.is_finished() {
            return false;
        }
        self.slots.retire();
        true
    }
}
