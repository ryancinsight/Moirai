use super::stack::CacheAligned;
use crate::platform::*;

#[cfg(target_has_atomic = "64")]
mod pack {
    pub type Packed = u64;
    pub type AtomicPacked = super::AtomicU64;
    pub const INDEX_MASK: Packed = 0xFFFF_FFFF;
    pub const GEN_SHIFT: u32 = 32;
}

#[cfg(not(target_has_atomic = "64"))]
mod pack {
    pub type Packed = usize;
    pub type AtomicPacked = super::AtomicUsize;
    pub const INDEX_MASK: Packed = 0xFFFF;
    pub const GEN_SHIFT: u32 = 16;
}

use pack::{AtomicPacked, GEN_SHIFT, INDEX_MASK, Packed};

const _: () = assert!(Packed::BITS > GEN_SHIFT && INDEX_MASK == (1 << GEN_SHIFT) - 1);

#[inline]
fn pack(index: usize, generation: Packed) -> Packed {
    let idx = Packed::try_from(index).expect("invariant: slab index fits within Packed");
    (idx & INDEX_MASK) | (generation << GEN_SHIFT)
}

#[inline]
fn unpack(val: Packed) -> (usize, Packed) {
    let idx = usize::try_from(val & INDEX_MASK).expect("invariant: masked slab index fits usize");
    (idx, val >> GEN_SHIFT)
}

/// Slab allocator for efficient task storage (inspired by Tokio)
///
/// This provides O(1) allocation and deallocation with minimal fragmentation.
///
/// Sharing the slab across threads moves stored values between them, so it is
/// `Sync` only for `T: Send + Sync`. A thread-affine value is refused:
///
/// ```compile_fail
/// fn assert_sync<T: Sync>() {}
/// assert_sync::<moirai_core::pool::SlabAllocator<std::sync::MutexGuard<'static, u8>>>();
/// ```
pub struct SlabAllocator<T> {
    /// Storage for all items
    entries: Box<[SlabEntry<T>]>,
    /// Next free slot (generation-packed to prevent ABA; destructive-interference-sector isolated)
    next_free: CacheAligned<AtomicPacked>,
    /// Number of allocated items (destructive-interference-sector isolated)
    len: CacheAligned<AtomicUsize>,
}

const _: () = {
    use core::mem::{align_of, offset_of, size_of};
    use moirai_utils::DESTRUCTIVE_INTERFERENCE_SIZE;

    let sector = DESTRUCTIVE_INTERFERENCE_SIZE;
    assert!(align_of::<SlabAllocator<u64>>() == sector);
    assert!(size_of::<SlabAllocator<u64>>() == 3 * sector);
    let entries = offset_of!(SlabAllocator<u64>, entries) / sector;
    let next_free = offset_of!(SlabAllocator<u64>, next_free) / sector;
    let len = offset_of!(SlabAllocator<u64>, len) / sector;
    assert!(entries != next_free && entries != len && next_free != len);
};

struct SlabEntry<T> {
    /// The stored value (if occupied)
    value: UnsafeCell<MaybeUninit<T>>,
    /// Next free index (if vacant)
    next: AtomicUsize,
    /// Whether this slot is occupied
    occupied: AtomicBool,
}

// SAFETY: a value moves into and out of an entry through `&self`, so sharing an
// entry across threads transfers `T` between them (`T: Send`), and the unsafe
// `get` hands out `&T` (`T: Sync`).
unsafe impl<T: Send> Send for SlabEntry<T> {}
// SAFETY: See above; `get` exposes `&T` requiring `T: Sync`.
unsafe impl<T: Send + Sync> Sync for SlabEntry<T> {}

impl<T> SlabAllocator<T> {
    /// Create a new slab allocator with the given capacity
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        assert!(
            Packed::try_from(capacity).is_ok_and(|c| c <= INDEX_MASK),
            "Capacity exceeds maximum allowed for SlabAllocator"
        );
        let mut entries = Vec::with_capacity(capacity);

        // Initialize free list
        for i in 0..capacity {
            entries.push(SlabEntry {
                value: UnsafeCell::new(MaybeUninit::uninit()),
                next: AtomicUsize::new(i + 1),
                occupied: AtomicBool::new(false),
            });
        }

        Self {
            entries: entries.into_boxed_slice(),
            next_free: CacheAligned::new(AtomicPacked::new(pack(0, 0))),
            len: CacheAligned::new(AtomicUsize::new(0)),
        }
    }

    /// Allocate a slot and store the value
    ///
    /// Returns the index of the allocated slot, or None if full
    pub fn insert(&self, value: T) -> Option<usize> {
        loop {
            let packed_free = self.next_free.0.load(Ordering::Acquire);
            let (free_idx, r#gen) = unpack(packed_free);

            if free_idx >= self.entries.len() {
                return None; // Slab is full
            }

            let entry = &self.entries[free_idx];
            let next_idx = entry.next.load(Ordering::Relaxed);

            let new_packed = pack(next_idx, r#gen.wrapping_add(1));

            // Acquire on success pairs with `remove`'s Release push (closing
            // any ABA-wrap ordering edge; logical ABA relies on generation
            // width). The initial Acquire load is still required before
            // reading `entry.next`.
            if self
                .next_free
                .0
                .compare_exchange_weak(
                    packed_free,
                    new_packed,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                // Successfully claimed the slot
                // SAFETY: winning the free-list CAS grants exclusive
                // ownership of `free_idx` until it re-enters the list; writing
                // `MaybeUninit::write` never drops the previous value and
                // cannot alias a live reader or writer (absent ABA wraparound).
                unsafe {
                    (*entry.value.get()).write(value);
                }

                // Increment `len` before publishing `occupied = true` so a
                // racing `remove` cannot observe `occupied` and wrap `len`
                // from 0 to `usize::MAX` via `fetch_sub`.
                self.len.0.fetch_add(1, Ordering::Relaxed);
                debug_assert!(
                    !entry.occupied.load(Ordering::Relaxed),
                    "Slot should be vacant before marking occupied"
                );
                entry.occupied.store(true, Ordering::Release);

                return Some(free_idx);
            }
        }
    }

    /// Remove and return the value at the given index
    pub fn remove(&self, idx: usize) -> Option<T> {
        if idx >= self.entries.len() {
            return None;
        }

        let entry = &self.entries[idx];

        if !entry.occupied.swap(false, Ordering::Acquire) {
            return None; // Slot was already vacant
        }

        // Extract the value
        // SAFETY: The occupied flag ensures this slot contains initialized data.
        // The swap(false) above gives us exclusive access to this slot.
        // The data was initialized in insert() with write(value).
        let value = unsafe { (*entry.value.get()).assume_init_read() };

        // Decrement `len` before returning the slot to the free list so a
        // racing reuse cannot transiently push `len` above `capacity`.
        self.len.0.fetch_sub(1, Ordering::Relaxed);

        // Add to free list
        loop {
            let packed_free = self.next_free.0.load(Ordering::Relaxed);
            let (free_idx, r#gen) = unpack(packed_free);
            entry.next.store(free_idx, Ordering::Relaxed);

            let new_packed = pack(idx, r#gen.wrapping_add(1));

            if self
                .next_free
                .0
                .compare_exchange_weak(
                    packed_free,
                    new_packed,
                    Ordering::Release,
                    Ordering::Relaxed,
                )
                .is_ok()
            {
                break;
            }
        }

        Some(value)
    }

    /// Get a reference to the value at the given index.
    ///
    /// # Safety
    ///
    /// The caller must ensure that no concurrent `remove` call targets `idx`
    /// during this call and for as long as the returned reference is live.
    /// Concurrent read access to different indices is safe, but concurrent
    /// read/write to the same index requires external synchronization.
    pub unsafe fn get(&self, idx: usize) -> Option<&T> {
        let entry = self.entries.get(idx)?;
        if entry.occupied.load(Ordering::Acquire) {
            // SAFETY: `occupied` Acquire load pairs with `insert`'s Release
            // store after initialization, and the caller guarantees no
            // concurrent `remove` targets `idx` during this call or while the
            // returned `&T` lives.
            unsafe { Some(&*(*entry.value.get()).as_ptr()) }
        } else {
            None
        }
    }

    /// Get the number of allocated items
    pub fn len(&self) -> usize {
        self.len.0.load(Ordering::Relaxed)
    }

    /// Check if the slab allocator is empty
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl<T> Drop for SlabAllocator<T> {
    fn drop(&mut self) {
        // Iterate through all entries and drop occupied ones.
        for entry in &mut self.entries {
            if *entry.occupied.get_mut() {
                // SAFETY: `occupied` is set only after `value` is initialized, and
                // `&mut self` makes this the sole drop of the occupied entry.
                unsafe {
                    entry.value.get_mut().assume_init_drop();
                }
            }
        }
    }
}
