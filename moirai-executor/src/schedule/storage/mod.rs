//! Fixed scratch shared by ordered maps and indexed reductions.
//! The owner initializes a prefix before lending an exclusive slice.
//! It never reallocates. Storage outlives element destruction on unwind.
mod backing;

use backing::Storage;
use core::{marker::PhantomData, ptr, slice};

pub(crate) struct Scratch<T> {
    storage: Storage,
    initialized: usize,
    owns: PhantomData<T>,
}

impl<T> Scratch<T> {
    pub(crate) fn new(len: usize) -> Self
    where
        T: Default,
    {
        let mut owner = Self {
            storage: Storage::new::<T>(len),
            initialized: 0,
            owns: PhantomData,
        };
        if len == 0 {
            return owner;
        }
        let base = owner.storage.ptr::<T>();
        for i in 0..len {
            // SAFETY: storage admits len elements. Increment the prefix only
            // after writing this slot, including when Default unwinds.
            unsafe {
                base.add(i).write(T::default());
            }
            owner.initialized += 1;
        }
        owner
    }

    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        if self.initialized == 0 {
            return &mut [];
        }
        // SAFETY: the exclusive borrow prevents moves while this view lives.
        unsafe { slice::from_raw_parts_mut(self.storage.ptr::<T>(), self.initialized) }
    }
}

impl Scratch<u8> {
    pub(crate) fn flags(&self) -> &[u8] {
        // SAFETY: all visible bytes are initialized and no writer is live.
        unsafe { slice::from_raw_parts(self.storage.bytes(), self.initialized) }
    }
}

impl<T> Drop for Scratch<T> {
    fn drop(&mut self) {
        // SAFETY: only the initialized prefix is live. Slice drop also
        // cleans up remaining slots if one payload destructor unwinds.
        unsafe {
            ptr::drop_in_place(self.as_mut_slice());
        }
    }
}
