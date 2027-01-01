//! Each non-caller chunk owns one slot. Before enqueue it holds the
//! identity clone. The worker takes that value and returns its result
//! to the same slot. On refusal only the caller runs the operation.
//! A panic leaves an empty slot. Dropping the table releases any seeds
//! or results still present, including after a failed final combine.
use core::cell::Cell;

pub(crate) struct ReduceSlot<T>(Cell<Option<T>>);

// SAFETY: the only operation through a shared reference requires exclusive
// access by contract. Seeding and final extraction require mutable borrows.
// The scheduler publishes the seed and joins before the final mutable borrow.
unsafe impl<T: Send> Sync for ReduceSlot<T> {}

impl<T> Default for ReduceSlot<T> {
    fn default() -> Self {
        Self(Cell::new(None))
    }
}

impl<T> ReduceSlot<T> {
    pub(crate) fn seed(&mut self, identity: T) -> &Self {
        *self.0.get_mut() = Some(identity);
        self
    }

    /// # Safety
    /// Exactly one lane may access this slot from admission until drain.
    pub(crate) unsafe fn run(&self, compute: impl FnOnce(T) -> T) {
        let seed = self.0.take().expect("chunk owns a seed");
        self.0.set(Some(compute(seed)));
    }

    pub(crate) fn result(&mut self) -> T {
        self.0
            .get_mut()
            .take()
            .expect("joined chunk published its result")
    }
}
