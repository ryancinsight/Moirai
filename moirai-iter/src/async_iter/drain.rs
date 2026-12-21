//! Internal iteration for ready runs of items.
//!
//! [`AsyncIterator::poll_drain`](super::AsyncIterator::poll_drain) pushes every item that is ready now into a
//! [`DrainSink`] instead of returning them one `poll_next` at a time. A source
//! then walks its items in a local loop and each adapter becomes a sink stage
//! that wraps the next one, so the terminal's loop keeps the cursor, the
//! output position and the adapters' "anything in flight?" checks out of the
//! per-item path. Laziness is unchanged: a stage polls its user future where
//! it is stored and, on `Pending`, stops the drain with the future still in
//! place, exactly where `poll_next` would have returned `Pending`.

use std::ops::ControlFlow;
use std::task::Context;

/// Receiver of the items a drain pushes.
pub trait DrainSink<T> {
    /// Take one item. `Break` stops the drain after this item.
    fn push(&mut self, item: T, cx: &mut Context<'_>) -> ControlFlow<()>;
}

/// How a drain that did not return `Pending` ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Drained {
    /// The iterator returned its last item; later polls yield nothing.
    Exhausted,
    /// The sink asked to stop; the iterator may have more items.
    Stopped,
}

/// A count copied out of an iterator for the length of one drain.
///
/// The drain loop updates `value` in a register; dropping the guard writes
/// it back, also when a sink unwinds, so the iterator's state is never stale.
pub(super) struct Count<'a> {
    home: &'a mut usize,
    pub(super) value: usize,
}

impl<'a> Count<'a> {
    #[inline]
    pub(super) fn new(home: &'a mut usize) -> Self {
        let value = *home;
        Self { home, value }
    }
}

impl Drop for Count<'_> {
    #[inline]
    fn drop(&mut self) {
        *self.home = self.value;
    }
}
