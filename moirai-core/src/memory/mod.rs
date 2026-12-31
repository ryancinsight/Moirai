//! Advanced memory management for Moirai concurrency library.

mod allocator;
// Deprecated for callers outside the Moirai cohort; the executor owns its use.
#[allow(deprecated)]
mod map_output;
mod pool;

#[cfg(test)]
mod tests;

/// Cache line size for alignment optimizations.
///
/// Re-exported from `moirai-utils`, which owns the per-target table. See
/// [`moirai_utils::DESTRUCTIVE_INTERFERENCE_SIZE`] for the (larger) separation
/// that concurrently written data needs.
pub use moirai_utils::CACHE_LINE_SIZE;

pub use allocator::{
    CacheAlignedAllocator, alloc_raw, dealloc_raw, flush_thread_allocator_stats,
    quiescent_maintenance_throttled, refresh_thread_locality,
};
#[allow(deprecated)]
pub use map_output::{MapOutput, MapOutputChunks};
pub use pool::MemoryPool;
