//! A fixed region avoids allocator changes after publication. Core's
//! CacheAlignedAllocator chooses the provider once at compile time for both
//! allocation and release. The stack owns initialized payloads independently
//! of the node metadata, which has no destructor.
use super::{SENTINEL, StackNode};
use crate::{memory::CacheAlignedAllocator, platform::*};

pub(super) struct Nodes<T>(NonNull<[StackNode<T>]>);

impl<T> Nodes<T> {
    pub(super) fn new(capacity: usize) -> Self {
        let count = u32::try_from(capacity)
            .ok()
            .filter(|&n| n < SENTINEL)
            .expect("LockFreeStack capacity must be < u32::MAX");
        let ptr = if count == 0 {
            NonNull::dangling()
        } else {
            CacheAlignedAllocator::allocate::<StackNode<T>>(capacity)
                .expect("LockFreeStack slot allocation failed")
        };
        for i in 0..count {
            // i + 1 <= count < SENTINEL. Each distinct index receives
            // exactly one initialized node before any shared borrow.
            let next = if i + 1 == count { SENTINEL } else { i + 1 };
            let node = StackNode {
                data: UnsafeCell::new(MaybeUninit::uninit()),
                next: AtomicU32::new(next),
            };
            // SAFETY: i < capacity, the checked array layout fits, and
            // this construction has exclusive access to the region.
            unsafe { ptr.as_ptr().add(i as usize).write(node) };
        }
        Self(NonNull::slice_from_raw_parts(ptr, capacity))
    }
}

impl<T> core::ops::Deref for Nodes<T> {
    type Target = [StackNode<T>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: all metadata is initialized, even when the payload
        // is absent. Empty slices use an aligned dangling pointer.
        unsafe { self.0.as_ref() }
    }
}

impl<T> Drop for Nodes<T> {
    fn drop(&mut self) {
        let count = self.0.len();
        if count != 0 {
            // SAFETY: this owner outlives all node accesses. The stack
            // drains payloads separately. StackNode contains only an atomic
            // and MaybeUninit storage, so no metadata drop is required.
            // The node type and count match the original allocation.
            unsafe { CacheAlignedAllocator::deallocate(self.0.cast::<StackNode<T>>(), count) };
        }
    }
}

// Preserve the by-value unwind boundary of the owning Box<[StackNode<T>]>.
// Moving this unique owner transfers every node. Shared references still
// require RefUnwindSafe, which the interior-mutable payload does not grant.
impl<T> core::panic::UnwindSafe for Nodes<T> where [StackNode<T>]: core::panic::UnwindSafe {}
