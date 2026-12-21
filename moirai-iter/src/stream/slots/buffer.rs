//! Shared admission and polling for bounded future streams.

use core::future::Future;
use core::mem;
use core::pin::Pin;
use core::task::{Context, Poll};

use futures_core::Stream;

use super::{RetainedSlots, SlotKey};

enum Source<S> {
    Polling(Pin<Box<S>>),
    Draining(Pin<Box<S>>),
    Released,
}

pub(super) struct BufferedSource<S>
where
    S: Stream,
    S::Item: Future,
{
    source: Source<S>,
    pub(super) slots: RetainedSlots<S::Item>,
    in_flight: usize,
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
        Self {
            source: Source::Polling(Box::pin(source)),
            slots: RetainedSlots::new(limit, exact && lower > 0),
            in_flight: 0,
        }
    }

    pub(super) fn fill(
        &mut self,
        context: &mut Context<'_>,
        mut inserted: impl FnMut(&mut RetainedSlots<S::Item>, SlotKey),
    ) {
        let has_slots = self.slots.capacity() != 0;
        self.slots.register(context);
        if let Source::Polling(source) = &mut self.source {
            for _ in self.in_flight..self.slots.limit() {
                match source.as_mut().poll_next(context) {
                    Poll::Ready(Some(future)) => {
                        let slot = self.slots.insert(future);
                        self.in_flight += 1;
                        inserted(&mut self.slots, slot);
                    }
                    Poll::Ready(None) => {
                        let Source::Polling(source) =
                            mem::replace(&mut self.source, Source::Released)
                        else {
                            unreachable!("source was still polling");
                        };
                        self.source = Source::Draining(source);
                        break;
                    }
                    Poll::Pending => break,
                }
            }
        }
        // A lazy buffer can allocate its first wake block during admission.
        if !has_slots {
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

    /// Bounds on the outputs still to come: admitted items not yet released
    /// plus whatever the source has left.
    pub(super) fn size_hint(&self) -> (usize, Option<usize>) {
        let admitted = self.in_flight;
        match &self.source {
            Source::Polling(source) => {
                let (lower, upper) = source.size_hint();
                (
                    lower.saturating_add(admitted),
                    upper.and_then(|upper| upper.checked_add(admitted)),
                )
            }
            Source::Draining(_) | Source::Released => (admitted, Some(admitted)),
        }
    }

    pub(super) fn release(&mut self, slot: SlotKey) {
        self.slots.return_vacant(slot);
        self.in_flight -= 1;
    }

    pub(super) fn finish(&mut self) -> bool {
        match self.source {
            Source::Polling(_) => false,
            Source::Draining(_) if self.in_flight != 0 => false,
            Source::Draining(_) => {
                self.slots.retire();
                // The pending futures may need resources owned by the source.
                // Drop it after every admitted item has been delivered.
                let source = mem::replace(&mut self.source, Source::Released);
                if let Source::Draining(source) = source {
                    drop(source);
                }
                true
            }
            Source::Released => true,
        }
    }
}
