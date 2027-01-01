//! A fixed region avoids allocator changes after publication. Core's
//! CacheAlignedAllocator chooses the provider once at compile time for both
//! allocation and release. The stack owns initialized payloads independently
//! of the node metadata, which has no destructor.
use super::{SENTINEL, StackNode};
use crate::{
    memory::{CACHE_LINE_SIZE, CacheAlignedAllocator},
    platform::*,
};

pub(super) struct Nodes<T> {
    base: NonNull<u8>,
    count: usize,
    owns: PhantomData<StackNode<T>>,
}

impl<T> Nodes<T> {
    #[cfg(feature = "mnemosyne")]
    const PAD: bool = align_of::<StackNode<T>>() > mnemosyne_core::constants::SEGMENT_SIZE;
    #[cfg(not(feature = "mnemosyne"))]
    const PAD: bool = false;

    // A cache-line aligned base needs at most A - CACHE_LINE_SIZE bytes
    // before the next A boundary, since both are powers of two and A is
    // larger. Retain the original base for the matching byte deallocation.
    fn padded_bytes(count: usize) -> usize {
        size_of::<StackNode<T>>()
            .checked_mul(count)
            .and_then(|bytes| bytes.checked_add(align_of::<StackNode<T>>() - CACHE_LINE_SIZE))
            .expect("LockFreeStack padded layout overflow")
    }

    #[inline]
    fn start(&self) -> *mut StackNode<T> {
        let base = self.base.as_ptr();
        if Self::PAD {
            base.wrapping_add(base.align_offset(align_of::<StackNode<T>>()))
                .cast()
        } else {
            base.cast()
        }
    }

    pub(super) fn new(capacity: usize) -> Self {
        let count = u32::try_from(capacity)
            .ok()
            .filter(|&n| n < SENTINEL)
            .expect("LockFreeStack capacity must be < u32::MAX");
        let base = if count == 0 {
            NonNull::<StackNode<T>>::dangling().cast()
        } else if Self::PAD {
            CacheAlignedAllocator::allocate::<u8>(Self::padded_bytes(capacity))
                .expect("LockFreeStack padded slot allocation failed")
        } else {
            CacheAlignedAllocator::allocate::<StackNode<T>>(capacity)
                .expect("LockFreeStack slot allocation failed")
                .cast()
        };
        let nodes = Self {
            base,
            count: capacity,
            owns: PhantomData,
        };
        let ptr = nodes.start();
        for i in 0..count {
            // i + 1 <= count < SENTINEL. Initialize only the link in place.
            // UnsafeCell<MaybeUninit<T>> permits uninitialized bytes. This
            // avoids a potentially multi-megabyte aligned stack temporary.
            let next = if i + 1 == count { SENTINEL } else { i + 1 };
            // SAFETY: i < capacity and the checked array fits at start().
            // No references exist until all links have been initialized.
            unsafe { (&raw mut (*ptr.add(i as usize)).next).write(AtomicU32::new(next)) };
        }
        nodes
    }
}

impl<T> core::ops::Deref for Nodes<T> {
    type Target = [StackNode<T>];

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: all links are initialized and the payload permits any
        // bytes. Empty slices have an aligned dangling base. Nonempty
        // slices fit in one region and borrow it only through this owner.
        unsafe { core::slice::from_raw_parts(self.start(), self.count) }
    }
}

impl<T> Drop for Nodes<T> {
    fn drop(&mut self) {
        if self.count != 0 {
            // SAFETY: the stack drains payloads separately. The metadata
            // needs no destructor. Both branches pair the original base,
            // element type and count with the same allocator as new().
            unsafe {
                if Self::PAD {
                    CacheAlignedAllocator::deallocate(self.base, Self::padded_bytes(self.count));
                } else {
                    CacheAlignedAllocator::deallocate(self.base.cast::<StackNode<T>>(), self.count);
                }
            }
        }
    }
}

// As with the previous boxed slice, moving the handle only transfers the
// base and count. No slot or payload moves with it.
impl<T> Unpin for Nodes<T> {}
