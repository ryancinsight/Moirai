mod generation;
pub(super) use generation::Generation;
mod region;
mod states;

use crate::deque::loom_interop::atomic::{AtomicIsize, Ordering};
use region::Region;
use states::States;
use std::{cell::UnsafeCell, mem::MaybeUninit, ptr};

use super::contention::ContentionWait;

pub(super) struct Array<T> {
    slots: Region<UnsafeCell<MaybeUninit<T>>>,
    states: States,
}

// SAFETY: allocation ownership moves with `Array`; slots are accessed only by
// the deque protocol, which transfers values rather than exposing references.
unsafe impl<T: Send> Send for Array<T> {}
// SAFETY: slot mutation is synchronized by the owner/stealer index protocol.
unsafe impl<T: Sync> Sync for Array<T> {}

impl<T> Array<T> {
    pub(super) fn new(capacity: usize, first_index: isize) -> Self {
        Self {
            slots: Region::new(capacity),
            states: States::new(capacity, first_index),
        }
    }

    pub(super) fn claim(&self, index: isize) -> bool {
        let slot = (index as usize) & self.slots.mask();
        self.states[slot]
            .compare_exchange(index, !index, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
    }

    pub(super) fn publish(&self, index: isize) {
        let slot = (index as usize) & self.slots.mask();
        self.states[slot].store(index, Ordering::Release);
    }

    pub(super) fn release(&self, index: isize) {
        let slot = (index as usize) & self.slots.mask();
        self.states[slot].store(
            index.wrapping_add(self.states.len() as isize),
            Ordering::Release,
        );
    }

    pub(super) fn claim_for_write(&self, index: isize) {
        let mut wait = ContentionWait::new();
        while !self.claim(index) {
            wait.wait();
        }
    }

    #[cfg(test)]
    pub(super) fn reset_states(&self, first_index: isize) {
        self.states.reset(first_index);
    }

    pub(super) unsafe fn write(&self, index: isize, item: T) {
        let index = (index as usize) & self.slots.mask();
        // SAFETY: masking keeps the pointer within the allocation (for ZSTs
        // `add` scales by size zero on the dangling base, and the write below
        // moves zero bytes, valid at any aligned non-null pointer); the unique
        // owner writes this unpublished slot exactly once.
        let cell = unsafe { self.slots.as_ptr().add(index) };
        // SAFETY: the caller proves this slot is uninitialized and owner-only.
        unsafe { (*(*cell).get()).write(item) };
    }

    pub(super) unsafe fn read(&self, index: isize) -> T {
        let index = (index as usize) & self.slots.mask();
        // SAFETY: masking keeps the pointer within the allocation (for ZSTs
        // `add` scales by size zero on the dangling base, and the read below
        // moves zero bytes, valid at any aligned non-null pointer).
        let cell = unsafe { self.slots.as_ptr().add(index) };
        // SAFETY: the caller proves ownership of this initialized slot.
        unsafe { (*(*cell).get()).assume_init_read() }
    }

    pub(super) unsafe fn copy_slot_to(&self, target: &Self, index: isize) {
        let source_index = (index as usize) & self.slots.mask();
        let target_index = (index as usize) & target.slots.mask();
        // SAFETY: both masked indices are within their respective allocations
        // (ZST bases are dangling but their accesses move zero bytes).
        let source = unsafe { self.slots.as_ptr().add(source_index) };
        // SAFETY: both masked indices are within their respective allocations
        // (ZST bases are dangling but their accesses move zero bytes).
        let target_cell = unsafe { target.slots.as_ptr().add(target_index) };
        // SAFETY: source and target allocations are distinct and the target
        // slot is uninitialized during owner-only resize. For ZSTs the copy
        // count is `1 × size_of::<T>() == 0` bytes, valid even though both
        // bases are the same dangling address.
        unsafe {
            ptr::copy_nonoverlapping(
                (*(*source).get()).as_ptr(),
                (*(*target_cell).get()).as_mut_ptr(),
                1,
            )
        };
        let state = self.states[source_index].load(Ordering::Acquire);
        target.states[target_index].store(state, Ordering::Release);
    }

    pub(super) fn capacity(&self) -> usize {
        self.states.len()
    }
}

#[cfg(test)]
mod tests {
    use crate::deque::{ChaseLevDeque, StealResult};

    /// M3 regression: a ZST element makes `Layout::array` zero-size, and the
    /// pre-fix `Array::new`/`Drop` passed that layout to the global allocator
    /// — library UB reachable from the safe `ChaseLevDeque::<()>::new`. The
    /// dangling-base path must construct, resize, and conserve items: every
    /// push comes back exactly once through pop or steal, with slot identity
    /// carried by the `states` protocol rather than element addresses.
    #[test]
    fn zst_deque_moves_items_without_element_storage() {
        const PUSHED: usize = 64;

        // The normalized minimum forces resizes (dangling-base `copy_slot_to`) on the way
        // to 64 queued ZSTs.
        let capacity = super::super::DequeCapacity::<()>::minimum();
        let mut deque: ChaseLevDeque<()> = ChaseLevDeque::new(capacity);
        let stealer = deque.stealer();
        for _ in 0..PUSHED {
            deque.push(());
        }
        assert_eq!(deque.len(), PUSHED);

        let mut stolen = 0usize;
        while stolen < PUSHED / 2 {
            match stealer.steal() {
                StealResult::Success(()) => stolen += 1,
                StealResult::Retry => {}
                StealResult::Empty => break,
            }
        }
        assert_eq!(stolen, PUSHED / 2, "single-threaded steals cannot miss");

        let mut popped = 0usize;
        while deque.pop().is_some() {
            popped += 1;
        }
        assert_eq!(
            stolen + popped,
            PUSHED,
            "each pushed ZST is delivered exactly once"
        );
        assert!(deque.is_empty());
        assert!(matches!(stealer.steal(), StealResult::Empty));
    }
}
