use super::{AtomicIsize, region::Region};
use std::{ops::Deref, ptr, slice};

pub(super) struct States {
    region: Region<AtomicIsize>,
    initialized: usize,
}

impl States {
    /// Each slot starts at the first index at or after first_index congruent
    /// to that slot modulo capacity. Wrapping preserves the congruence because
    /// the power-of-two capacity divides the machine-word modulus.
    fn initial(slot: usize, capacity: usize, first_index: isize) -> isize {
        let distance = slot.wrapping_sub(first_index as usize) & (capacity - 1);
        first_index.wrapping_add(distance as isize)
    }

    pub(super) fn new(capacity: usize, first_index: isize) -> Self {
        let mut states = Self {
            region: Region::new(capacity),
            initialized: 0,
        };
        for slot in 0..capacity {
            let state = AtomicIsize::new(Self::initial(slot, capacity, first_index));
            // SAFETY: this private region has capacity slots. Exactly the
            // preceding slots have been initialized, even if Loom unwinds.
            unsafe { states.region.as_ptr().add(slot).write(state) };
            states.initialized += 1;
        }
        states
    }

    #[cfg(test)]
    pub(super) fn reset(&self, first_index: isize) {
        for (slot, state) in self.iter().enumerate() {
            state.store(
                Self::initial(slot, self.len(), first_index),
                super::Ordering::Relaxed,
            );
        }
    }
}

impl Deref for States {
    type Target = [AtomicIsize];

    fn deref(&self) -> &Self::Target {
        // SAFETY: only initialized atomics are exposed. The borrow keeps the
        // region alive and all shared mutation goes through atomic operations.
        unsafe { slice::from_raw_parts(self.region.as_ptr(), self.initialized) }
    }
}

impl Drop for States {
    fn drop(&mut self) {
        let prefix = ptr::slice_from_raw_parts_mut(self.region.as_ptr(), self.initialized);
        // SAFETY: exclusive ownership, exactly the initialized prefix, and
        // Region releases the bytes afterward. Loom atomics have drop glue.
        unsafe { ptr::drop_in_place(prefix) };
    }
}
