use crate::memory::CACHE_LINE_SIZE;
#[cfg(all(any(not(feature = "mnemosyne"), loom), not(feature = "std")))]
use alloc::alloc as host_alloc;
use core::alloc::Layout;
use core::ptr::NonNull;
#[cfg(all(any(not(feature = "mnemosyne"), loom), feature = "std"))]
use std::alloc as host_alloc;

/// Allocate raw memory for a non-zero `layout`, routing through Mnemosyne when
/// the `mnemosyne` feature is active (outside `cfg(loom)`), or the host
/// allocator otherwise.
///
/// Under `cfg(loom)`, allocations route to the host allocator because
/// Mnemosyne's per-thread state releases through a TLS destructor that runs
/// after Loom tears down its model state.
///
/// # Safety
/// `layout.size()` must be non-zero.
#[inline]
pub unsafe fn alloc_raw(layout: Layout) -> *mut u8 {
    debug_assert_ne!(layout.size(), 0);
    // SAFETY: caller guarantees `layout` is valid and non-zero-sized.
    unsafe {
        #[cfg(all(feature = "mnemosyne", not(loom)))]
        {
            use core::alloc::GlobalAlloc;
            mnemosyne::Mnemosyne.alloc(layout)
        }
        #[cfg(any(not(feature = "mnemosyne"), loom))]
        {
            host_alloc::alloc(layout)
        }
    }
}

/// Deallocate raw memory previously returned by [`alloc_raw`] with the exact
/// same `layout`.
///
/// # Safety
/// `ptr` must be a live allocation returned by [`alloc_raw`] under the same
/// configuration with an identical `layout`, uniquely owned and unused
/// afterwards.
#[inline]
pub unsafe fn dealloc_raw(ptr: *mut u8, layout: Layout) {
    debug_assert_ne!(layout.size(), 0);
    // SAFETY: forwarded from caller contract.
    unsafe {
        #[cfg(all(feature = "mnemosyne", not(loom)))]
        {
            use core::alloc::GlobalAlloc;
            mnemosyne::Mnemosyne.dealloc(ptr, layout);
        }
        #[cfg(any(not(feature = "mnemosyne"), loom))]
        {
            host_alloc::dealloc(ptr, layout);
        }
    }
}

/// Default minimum interval between cooperative quiescent maintenance sweeps
/// on the same worker or reactor thread.
#[cfg(all(feature = "std", feature = "mnemosyne", not(loom)))]
const QUIESCENT_MAINTENANCE_INTERVAL: std::time::Duration = std::time::Duration::from_millis(500);

#[cfg(all(feature = "std", feature = "mnemosyne", not(loom)))]
std::thread_local! {
    static LAST_QUIESCENT_MAINTENANCE: core::cell::Cell<Option<std::time::Instant>> =
        const { core::cell::Cell::new(None) };
}

/// Run cooperative thread-local Mnemosyne quiescent maintenance at most once
/// per `QUIESCENT_MAINTENANCE_INTERVAL` (500 ms) on the calling thread.
///
/// Intended to be invoked by Moirai compute workers, blocking-lane workers,
/// async executors, and blocking pools right before parking at an idle
/// boundary. Performs only a single null check when the calling thread has
/// never allocated through Mnemosyne, and compiles to a no-op when the
/// `mnemosyne` feature is disabled or under `cfg(loom)`.
#[inline]
pub fn quiescent_maintenance_throttled() {
    #[cfg(all(feature = "std", feature = "mnemosyne", not(loom)))]
    {
        if !mnemosyne::has_initialized_local_allocator() {
            return;
        }
        let now = std::time::Instant::now();
        let should_run = LAST_QUIESCENT_MAINTENANCE
            .try_with(|cell| match cell.get() {
                Some(last) if now.duration_since(last) < QUIESCENT_MAINTENANCE_INTERVAL => false,
                _ => {
                    cell.set(Some(now));
                    true
                }
            })
            .unwrap_or(false);
        if should_run {
            let _ = mnemosyne::quiescent_maintenance();
        }
    }
}

/// Flush the calling thread's batched Mnemosyne bin statistics into the
/// process-global tables before thread teardown.
///
/// Compiles to a no-op when the `mnemosyne` feature is disabled or under
/// `cfg(loom)`.
#[inline]
pub fn flush_thread_allocator_stats() {
    #[cfg(all(feature = "mnemosyne", not(loom)))]
    mnemosyne::flush_tls_stats();
}

/// Refresh Mnemosyne's cached CPU and NUMA locality metadata for the calling
/// thread after pinning or changing thread affinity.
///
/// Compiles to a no-op when the `mnemosyne` feature is disabled or under
/// `cfg(loom)`.
#[inline]
pub fn refresh_thread_locality() {
    #[cfg(all(feature = "mnemosyne", not(loom)))]
    mnemosyne::refresh_thread_locality();
}

/// Cache-aligned memory allocator for high-performance data structures.
pub struct CacheAlignedAllocator;

/// Layout of `count` values of `T` starting on a cache-line boundary.
///
/// Transfer granularity: this places the *start* of the array on a line
/// boundary so element 0 does not straddle two lines. Separating two
/// concurrently written atomics is a different problem, solved by
/// `CacheAligned` at the field level, not by widening this alignment. The size
/// comes from `Layout::array`, so a count whose byte size overflows `isize` is
/// refused instead of wrapping into an undersized allocation.
fn cache_aligned_array<T>(count: usize) -> Option<Layout> {
    Layout::array::<T>(count)
        .ok()?
        .align_to(CACHE_LINE_SIZE)
        .ok()
}

impl CacheAlignedAllocator {
    /// Allocate cache-aligned memory for optimal performance
    pub fn allocate<T>(count: usize) -> Option<NonNull<T>> {
        let layout = cache_aligned_array::<T>(count)?;
        // A zero-sized layout violates `GlobalAlloc::alloc`'s contract.
        if layout.size() == 0 {
            return None;
        }

        // SAFETY: `layout` is valid and non-zero-sized; allocation failure
        // is surfaced as `None` through the null check.
        let ptr = unsafe { alloc_raw(layout) };
        NonNull::new(ptr.cast::<T>())
    }

    /// Deallocate cache-aligned memory
    ///
    /// # Safety
    ///
    /// The caller must ensure that:
    /// - `ptr` was allocated by `allocate` with the same type and count
    /// - `ptr` is valid and properly aligned
    /// - No other references to the memory exist
    /// - The memory is not accessed after deallocation
    pub unsafe fn deallocate<T>(ptr: NonNull<T>, count: usize) {
        if let Some(layout) = cache_aligned_array::<T>(count) {
            debug_assert_ne!(layout.size(), 0);
            // SAFETY: caller upholds the `# Safety` contract above (`ptr` is
            // currently live from `allocate` with matching `T` and `count`,
            // uniquely owned, and unused afterwards), and `layout` is non-zero
            // and matches `allocate`.
            unsafe { dealloc_raw(ptr.as_ptr().cast::<u8>(), layout) };
        }
    }
}
