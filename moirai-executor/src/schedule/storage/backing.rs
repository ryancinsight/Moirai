//! One cache line of inline space. Larger requests use the same
//! Core allocator on acquisition and release, including extended alignment.
use core::{alloc::Layout, mem::MaybeUninit, ptr::NonNull};
use moirai_core::memory::{CACHE_LINE_SIZE, CacheAlignedAllocator};

type Inline = [MaybeUninit<usize>; CACHE_LINE_SIZE / size_of::<usize>()];

pub(super) enum Storage {
    Inline(Inline),
    Region { base: NonNull<u8>, bytes: usize },
}

impl Storage {
    pub(super) fn new<T>(count: usize) -> Self {
        let layout = Layout::array::<T>(count).expect("scratch layout overflow");
        if layout.size() == 0
            || (layout.size() <= size_of::<Inline>() && layout.align() <= align_of::<Inline>())
        {
            return Self::Inline([MaybeUninit::uninit(); CACHE_LINE_SIZE / size_of::<usize>()]);
        }
        // Both alignments are powers of two. From a cache-line boundary
        // at most A - CACHE_LINE_SIZE bytes precede the next A boundary.
        let bytes = layout
            .size()
            .checked_add(layout.align().saturating_sub(CACHE_LINE_SIZE))
            .expect("scratch padding overflow");
        let base = CacheAlignedAllocator::allocate::<u8>(bytes)
            .expect("executor scratch must be available");
        Self::Region { base, bytes }
    }

    pub(super) fn ptr<T>(&mut self) -> *mut T {
        if size_of::<T>() == 0 {
            return NonNull::<T>::dangling().as_ptr();
        }
        match self {
            Self::Inline(words) => words.as_mut_ptr().cast(),
            Self::Region { base, .. } => {
                let ptr = base.as_ptr();
                ptr.wrapping_add(ptr.align_offset(align_of::<T>())).cast()
            }
        }
    }

    pub(super) fn bytes(&self) -> *const u8 {
        match self {
            Self::Inline(words) => words.as_ptr().cast(),
            Self::Region { base, .. } => base.as_ptr(),
        }
    }
}

impl Drop for Storage {
    fn drop(&mut self) {
        if let Self::Region { base, bytes } = *self {
            // SAFETY: retain the original base, byte type and exact count until
            // the owner has dropped all elements and ended all slice borrows.
            unsafe {
                CacheAlignedAllocator::deallocate(base, bytes);
            }
        }
    }
}
