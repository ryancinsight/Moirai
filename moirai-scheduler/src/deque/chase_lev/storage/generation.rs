//! One descriptor per ring, allocated by the same provider as both arrays.
//! The owner endpoint controls the head. The atomic pointer only publishes its array.
//! Growth links the old head into the replacement without a side allocation.
//! Every retained edge halves capacity, so even recursive destruction is
//! bounded by usize::BITS. Shrink detaches the entire old chain.

use super::{Array, region::Region};
use std::ptr;

struct Node<T> {
    array: Array<T>,
    older: Option<Generation<T>>,
}

pub(in crate::deque::chase_lev) struct Generation<T>(Region<Node<T>>);

impl<T> Generation<T> {
    pub(in crate::deque::chase_lev) fn new(capacity: usize, bottom: isize) -> Self {
        let node = Node {
            array: Array::new(capacity, bottom),
            older: None,
        };
        let region = Region::<Node<T>>::new(1);
        // SAFETY: the region owns one aligned, uninitialized Node. Moving
        // the region later never changes the address of the initialized node.
        unsafe { region.as_ptr().write(node) };
        Self(region)
    }

    pub(in crate::deque::chase_lev) fn array(&self) -> &Array<T> {
        // SAFETY: the node stays initialized and stationary until Drop.
        unsafe { &(*self.0.as_ptr()).array }
    }

    pub(in crate::deque::chase_lev) fn replace(&mut self, next: Self) {
        let previous = std::mem::replace(self, next);
        // SAFETY: the owner exclusively holds the head and its
        // links. Readers only ever receive pointers to the disjoint array.
        unsafe { (*self.0.as_ptr()).older = Some(previous) };
    }

    /// The caller holds the resize gate and has excluded all retired readers.
    pub(in crate::deque::chase_lev) unsafe fn reclaim(&mut self) -> bool {
        // SAFETY: the resize claim grants exclusive access to the link. The caller
        // proves that dropping its previous chain cannot invalidate a reader.
        unsafe { (*self.0.as_ptr()).older.take().is_some() }
    }

    #[cfg(test)]
    pub(in crate::deque::chase_lev) fn retired_count(&self) -> usize {
        std::iter::successors(Some(self), |head| {
            // SAFETY: the test holds the claim for the entire traversal.
            unsafe { (*head.0.as_ptr()).older.as_ref() }
        })
        .skip(1)
        .count()
    }
}

impl<T> Drop for Generation<T> {
    fn drop(&mut self) {
        // SAFETY: the descriptor was initialized once. Release its regions
        // and predecessor before Region frees the descriptor itself. Only
        // ChaseLevInner drops live tasks, never retired bitwise copies.
        unsafe { ptr::drop_in_place(self.0.as_ptr()) };
    }
}
