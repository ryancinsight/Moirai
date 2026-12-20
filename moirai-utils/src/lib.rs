//! Utility functions and data structures for Moirai concurrency library.
//!
//! This crate provides modular utility components organized by domain:
//!
//! - [`cache`] - Cache alignment utilities for performance optimization
//! - [`atomic`] - Atomic operations and counters for lock-free programming
//! - [`queue`] - Lock-free queues for high-performance data structures
//! - [`result_cell`] - One-shot completion cell shared by the task and async handles
//! - [`memory`] - Memory utilities for cache prefetching
//! - `oneshot` - Single-value asynchronous channels on standard-library targets

#![cfg_attr(not(feature = "std"), no_std)]
#![deny(missing_docs)]

#[cfg(feature = "std")]
extern crate std;

#[cfg(not(feature = "std"))]
extern crate alloc;

// Modular organization following SOC and domain-oriented design
pub mod atomic;
pub mod cache;
pub mod memory;
#[cfg(feature = "std")]
/// Single-value asynchronous channels.
pub mod oneshot;
pub mod queue;
pub mod result_cell;

// SIMD optimizations for high-performance computing
#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub mod simd;

// Re-export commonly used types for convenience
pub use atomic::AtomicCounter;
pub use cache::{
    CACHE_LINE_SIZE, CacheAligned, CachePad, DESTRUCTIVE_INTERFERENCE_SIZE, align_to_cache_line,
};
pub use memory::{prefetch_read, prefetch_write};
pub use queue::LockFreeQueue;
pub use result_cell::{ResultCell, Waiter};

// SIMD scalar contracts (retired in Wave R4-3e).
#[cfg(all(feature = "std", any(target_arch = "x86_64", target_arch = "aarch64")))]
pub use simd::{SimdReal, SimdScalar, has_native_vector_path};

#[cfg(test)]
mod integration_tests {
    use super::*;

    #[test]
    fn test_modular_integration() {
        // Test that all modules work together
        let aligned_data = CacheAligned::new(42);
        assert_eq!(*aligned_data, 42);

        let counter = AtomicCounter::new();
        counter.increment();
        assert_eq!(counter.get(), 1);

        let queue = LockFreeQueue::<i32>::with_capacity(4);
        queue.enqueue(1);
        assert_eq!(queue.try_dequeue(), Some(1));
    }
}
