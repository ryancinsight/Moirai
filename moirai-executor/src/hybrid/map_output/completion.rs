//! One byte per independently owned chunk. Packing concurrent writers
//! into a bitmap would require atomic read-modify-write operations.
//! One cache line covers small maps without a second allocation.
//! Core owns allocator selection and the matching release layout.
use core::{ptr::NonNull, slice};
use moirai_core::memory::{CACHE_LINE_SIZE, CacheAlignedAllocator};

enum Storage {
    Inline([u8; CACHE_LINE_SIZE]),
    Region(NonNull<u8>),
}

pub(super) struct Completion {
    storage: Storage,
    count: usize,
}

impl Completion {
    pub(super) fn new(count: usize) -> Self {
        let storage = if count <= CACHE_LINE_SIZE {
            Storage::Inline([0; CACHE_LINE_SIZE])
        } else {
            let ptr = CacheAlignedAllocator::allocate::<u8>(count)
                .expect("ordered map completion storage must fit and be available");
            // SAFETY: the fresh region contains count writable bytes.
            unsafe { ptr.as_ptr().write_bytes(0, count) };
            Storage::Region(ptr)
        };
        Self { storage, count }
    }

    pub(super) fn flags(&self) -> &[u8] {
        match &self.storage {
            Storage::Inline(bytes) => &bytes[..self.count],
            Storage::Region(ptr) => {
                // SAFETY: all bytes were initialized. The exclusive chunks
                // borrow ends after the executor joins every writer.
                unsafe { slice::from_raw_parts(ptr.as_ptr(), self.count) }
            }
        }
    }

    pub(super) fn as_mut_ptr(&mut self) -> *mut u8 {
        match &mut self.storage {
            Storage::Inline(bytes) => bytes.as_mut_ptr(),
            Storage::Region(ptr) => ptr.as_ptr(),
        }
    }
}

impl Drop for Completion {
    fn drop(&mut self) {
        if let Storage::Region(ptr) = self.storage {
            // SAFETY: unique allocation from Core with this exact count,
            // after every writer and the final flags borrow have ended.
            unsafe { CacheAlignedAllocator::deallocate(ptr, self.count) };
        }
    }
}
