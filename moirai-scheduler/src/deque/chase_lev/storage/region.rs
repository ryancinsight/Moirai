//! Separate regions preserve the two independent Layout bounds accepted by
//! DequeCapacity. A combined layout could overflow even when both arrays fit.
//! This owner releases bytes only. The ring protocol owns live tasks and
//! States owns its initialized atomics.
use std::{alloc::Layout, ptr::NonNull};

use moirai_core::memory::{alloc_raw, dealloc_raw};

pub(super) struct Region<T> {
    ptr: NonNull<T>,
    mask: usize,
}

impl<T> Region<T> {
    fn layout(count: usize) -> Layout {
        Layout::array::<T>(count).expect("validated deque array layout")
    }

    pub(super) fn new(count: usize) -> Self {
        assert!(count.is_power_of_two());
        let layout = Self::layout(count);
        let ptr = if layout.size() == 0 {
            // ZST slots require alignment but never own any bytes.
            NonNull::dangling()
        } else {
            // SAFETY: the checked array layout is nonempty. Drop selects
            // the same allocator and reconstructs this exact layout.
            let raw = unsafe { alloc_raw(layout) };
            NonNull::new(raw.cast()).unwrap_or_else(|| std::alloc::handle_alloc_error(layout))
        };
        Self {
            ptr,
            mask: count - 1,
        }
    }

    /// The mask encodes the nonzero capacity without a separate length field.
    pub(super) fn mask(&self) -> usize {
        self.mask
    }

    pub(super) fn as_ptr(&self) -> *mut T {
        self.ptr.as_ptr()
    }
}

impl<T> Drop for Region<T> {
    fn drop(&mut self) {
        let layout = Self::layout(self.mask + 1);
        if layout.size() != 0 {
            // SAFETY: this unique owner retains its original nonempty region
            // until all slot accesses or initialized-state drops have ended.
            unsafe { dealloc_raw(self.ptr.as_ptr().cast(), layout) };
        }
    }
}
