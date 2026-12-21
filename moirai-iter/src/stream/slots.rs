//! Retained bounded storage for in-flight futures.

use core::future::Future;
use core::task::{Context, Poll, Waker};

use std::sync::Arc;

mod buffer;
mod cell;
mod ordered;
mod unordered;
mod wake;

pub(crate) use ordered::{RetainedBuffered, retained_buffered};
pub(crate) use unordered::retained_unordered;

use wake::WakeBlock;

use cell::SlotSlab;

const VACANT_END: usize = usize::MAX;
const ORDER_END: usize = usize::MAX;
// One-slot geometric growth needs at most `usize::BITS + 1` blocks, including
// the final truncated block below `usize::MAX`; two words cover that bound.
const VACANT_BLOCK_WORDS: usize = 2;
const _: () = assert!(
    VACANT_BLOCK_WORDS * usize::BITS as usize > usize::BITS as usize,
    "vacancy bitset must cover every geometric slot block",
);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SlotKey {
    block: usize,
    slot: usize,
}

impl SlotKey {
    const fn global_index(self) -> usize {
        if self.block == 0 {
            self.slot
        } else {
            // Growing buffers start with one slot and double thereafter.
            // The block's start is the top bit of each of its global indices.
            (1 << (self.block - 1)) | self.slot
        }
    }
}

/// One independently pinned block in a lazily growing slot set.
struct SlotBlock<Fut> {
    slots: SlotSlab<Fut>,
    wake: Arc<WakeBlock>,
    ready_cursor: usize,
    vacant_head: usize,
}

impl<Fut> SlotBlock<Fut> {
    fn new_root(len: usize) -> Self {
        Self::new(len, WakeBlock::new_root(len))
    }

    fn new_child(len: usize, root: Arc<WakeBlock>) -> Self {
        Self::new(len, WakeBlock::new_child(len, root))
    }

    fn new(len: usize, wake: Arc<WakeBlock>) -> Self {
        Self {
            slots: SlotSlab::new(len),
            wake,
            ready_cursor: 0,
            vacant_head: 0,
        }
    }

    fn is_pollable(&self, index: usize) -> bool {
        self.slots.is_pollable(index)
    }

    fn insert(&mut self, index: usize, future: Fut) {
        self.slots.insert(index, future);
        self.wake.set(index);
    }

    fn set_order_next(&mut self, index: usize, next: usize) {
        self.slots.set_order_next(index, next);
    }

    fn order_next(&self, index: usize) -> usize {
        self.slots.order_next(index)
    }

    fn mark_completed(&mut self, index: usize) {
        self.slots.mark_completed(index);
    }

    fn take_completed_next(&mut self, index: usize) -> Option<usize> {
        self.slots.take_completed_next(index)
    }

    fn take_ready(&mut self) -> Option<usize> {
        self.wake.take_one(&mut self.ready_cursor)
    }

    fn take_vacant(&mut self) -> Option<usize> {
        if self.vacant_head == VACANT_END {
            return None;
        }
        let index = self.vacant_head;
        self.vacant_head = self.slots.take_vacant_next(index);
        Some(index)
    }

    fn return_vacant(&mut self, index: usize) {
        let next = self.vacant_head;
        self.slots.return_to_vacant(index, next);
        self.vacant_head = index;
    }

    const fn has_vacant(&self) -> bool {
        self.vacant_head != VACANT_END
    }
}

impl<Fut> SlotBlock<Fut>
where
    Fut: Future,
{
    fn poll(&mut self, index: usize) -> Poll<Fut::Output> {
        let waker = WakeBlock::waker(&self.wake, index);
        let mut context = Context::from_waker(&waker);
        self.slots.poll(index, &mut context)
    }
}

/// Lazily segmented pinned storage reused for every bounded batch.
///
/// Each block remains at one address even when the block directory grows.
/// Exact-size sources allocate at most their reachable concurrency on first
/// admission. Streams without an upper bound grow geometrically only after
/// yielding another future, so a large configured ceiling is not an eager
/// reservation.
struct RetainedSlots<Fut> {
    first: Option<SlotBlock<Fut>>,
    overflow: Vec<SlotBlock<Fut>>,
    capacity: usize,
    limit: usize,
    vacant_blocks: [usize; VACANT_BLOCK_WORDS],
    ready_block_cursor: usize,
    #[cfg(test)]
    vacancy_word_probes: usize,
    #[cfg(test)]
    vacancy_head_probes: usize,
}

impl<Fut> RetainedSlots<Fut> {
    fn new(limit: usize, eager: bool) -> Self {
        debug_assert!(limit > 0, "retained future limit must be positive");
        let mut slots = Self {
            first: None,
            overflow: Vec::new(),
            capacity: 0,
            limit,
            vacant_blocks: [0; VACANT_BLOCK_WORDS],
            ready_block_cursor: 0,
            #[cfg(test)]
            vacancy_word_probes: 0,
            #[cfg(test)]
            vacancy_head_probes: 0,
        };
        if eager {
            slots.add_block(limit);
        }
        slots
    }

    fn limit(&self) -> usize {
        self.limit
    }

    fn capacity(&self) -> usize {
        self.capacity
    }

    fn register(&self, context: &Context<'_>) {
        if let Some(first) = &self.first {
            // `AtomicWaker` owns the register-versus-wake race. The Moirai
            // ready bit remains the durable event when concurrent wakes
            // coalesce into one parent scheduling edge.
            first.wake.register(context.waker());
        }
    }

    /// Release storage once the exhausted stream has yielded every value.
    fn retire(&mut self) {
        if self.first.is_none() {
            return;
        }
        let parent = self.take_parent();
        self.capacity = 0;
        self.ready_block_cursor = 0;
        self.vacant_blocks = [0; VACANT_BLOCK_WORDS];
        self.first = None;
        self.overflow = Vec::new();
        drop(parent);
    }

    fn take_parent(&self) -> Option<Waker> {
        self.first.as_ref()?.wake.take_parent()
    }

    fn block_count(&self) -> usize {
        usize::from(self.first.is_some()) + self.overflow.len()
    }

    fn block(&self, index: usize) -> &SlotBlock<Fut> {
        if index == 0 {
            self.first
                .as_ref()
                .expect("invariant: retained first block exists")
        } else {
            self.overflow
                .get(index - 1)
                .expect("invariant: retained overflow block index is in bounds")
        }
    }

    fn block_mut(&mut self, index: usize) -> &mut SlotBlock<Fut> {
        if index == 0 {
            self.first
                .as_mut()
                .expect("invariant: retained first block exists")
        } else {
            self.overflow
                .get_mut(index - 1)
                .expect("invariant: retained overflow block index is in bounds")
        }
    }

    fn key_from_global(&self, global: usize) -> SlotKey {
        debug_assert!(global < self.capacity);
        // An eager source fits in its first block. A growing source begins
        // with a single slot, so the highest set bit selects each later block.
        if global == 0 || self.overflow.is_empty() {
            return SlotKey {
                block: 0,
                slot: global,
            };
        }
        let top = global.ilog2() as usize;
        SlotKey {
            block: top + 1,
            slot: global ^ (1 << top),
        }
    }

    fn grow(&mut self) {
        self.add_block(self.capacity.max(1).min(self.limit - self.capacity));
    }

    fn add_block(&mut self, block_len: usize) {
        debug_assert!(block_len > 0 && block_len <= self.limit - self.capacity);
        debug_assert!(self.capacity == 0 || self.capacity.is_power_of_two());
        let block_index = self.block_count();
        if let Some(first) = &self.first {
            self.overflow
                .push(SlotBlock::new_child(block_len, Arc::clone(&first.wake)));
        } else {
            self.first = Some(SlotBlock::new_root(block_len));
        }
        self.capacity += block_len;
        self.mark_block_vacant(block_index);
    }

    fn mark_block_vacant(&mut self, block: usize) {
        let word = block / usize::BITS as usize;
        let bit = block % usize::BITS as usize;
        let vacant_word = self
            .vacant_blocks
            .get_mut(word)
            .expect("invariant: geometric slot growth fits the vacancy bitset");
        *vacant_word |= 1usize << bit;
    }

    fn clear_block_vacant(&mut self, block: usize) {
        let word = block / usize::BITS as usize;
        let bit = block % usize::BITS as usize;
        let vacant_word = self
            .vacant_blocks
            .get_mut(word)
            .expect("invariant: geometric slot growth fits the vacancy bitset");
        *vacant_word &= !(1usize << bit);
    }

    fn first_vacant_block(&mut self) -> Option<usize> {
        for word_index in 0..VACANT_BLOCK_WORDS {
            #[cfg(test)]
            {
                self.vacancy_word_probes += 1;
            }
            let word = self.vacant_blocks[word_index];
            if word != 0 {
                return Some(word_index * usize::BITS as usize + word.trailing_zeros() as usize);
            }
        }
        None
    }

    fn take_vacant(&mut self) -> Option<SlotKey> {
        let block = self.first_vacant_block()?;
        #[cfg(test)]
        {
            self.vacancy_head_probes += 1;
        }
        let slot = self
            .block_mut(block)
            .take_vacant()
            .expect("invariant: marked vacancy block contains a vacant slot");
        if !self.block(block).has_vacant() {
            self.clear_block_vacant(block);
        }
        Some(SlotKey { block, slot })
    }

    fn insert(&mut self, future: Fut) -> SlotKey {
        let key = self.take_vacant().unwrap_or_else(|| {
            self.grow();
            self.take_vacant()
                .expect("invariant: a grown slot block contains a vacancy")
        });
        self.block_mut(key.block).insert(key.slot, future);
        key
    }

    #[cfg(test)]
    fn is_pollable(&self, key: SlotKey) -> bool {
        self.block(key.block).is_pollable(key.slot)
    }

    fn set_order_next(&mut self, key: SlotKey, next: usize) {
        self.block_mut(key.block).set_order_next(key.slot, next);
    }

    fn order_next(&self, key: SlotKey) -> usize {
        self.block(key.block).order_next(key.slot)
    }

    fn mark_completed(&mut self, key: SlotKey) {
        self.block_mut(key.block).mark_completed(key.slot);
    }

    fn take_completed_next(&mut self, key: SlotKey) -> Option<usize> {
        self.block_mut(key.block).take_completed_next(key.slot)
    }

    fn return_vacant(&mut self, key: SlotKey) {
        self.block_mut(key.block).return_vacant(key.slot);
        self.mark_block_vacant(key.block);
    }

    #[cfg(test)]
    const fn vacancy_probe_counts(&self) -> (usize, usize) {
        (self.vacancy_word_probes, self.vacancy_head_probes)
    }

    fn take_ready(&mut self) -> Option<SlotKey> {
        if self.overflow.is_empty() {
            let slot = self.first.as_mut()?.take_ready()?;
            return Some(SlotKey { block: 0, slot });
        }
        let block_count = self.block_count();
        let mut block = self.ready_block_cursor;
        debug_assert!(block < block_count);
        for _ in 0..block_count {
            let slot = self.block_mut(block).take_ready();
            let next = if block + 1 == block_count {
                0
            } else {
                block + 1
            };
            if let Some(slot) = slot {
                self.ready_block_cursor = next;
                return Some(SlotKey { block, slot });
            }
            block = next;
        }
        None
    }
}

impl<Fut> Drop for RetainedSlots<Fut> {
    fn drop(&mut self) {
        // Slot wakers may outlive the stream and still own their wake blocks.
        // Release the consuming task before dropping the pending futures.
        drop(self.take_parent());
    }
}

impl<Fut> RetainedSlots<Fut>
where
    Fut: Future,
{
    fn poll(&mut self, key: SlotKey) -> Poll<Fut::Output> {
        let block = self.block_mut(key.block);
        // A retained waker may outlive its original slot occupant.
        if block.is_pollable(key.slot) {
            block.poll(key.slot)
        } else {
            Poll::Pending
        }
    }
}

#[cfg(test)]
mod tests;
