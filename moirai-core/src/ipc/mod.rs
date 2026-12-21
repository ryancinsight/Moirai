//! Same-machine inter-process communication over shared memory.

#[cfg(unix)]
mod backing_store;
mod error;
mod memory;
mod queue;

#[cfg(test)]
mod tests;

/// Owner-only segment regression tests (Unix POSIX shared memory only).
#[cfg(all(test, unix))]
mod tests_ownership;

pub use error::IpcError;
pub use memory::SharedMemory;
pub use queue::{SendError, SharedQueue};

/// Exercise the pure shared-queue layout arithmetic.
///
/// This entry point exists only in cargo-fuzz builds; production builds do not
/// expose a test-only API surface.
#[cfg(fuzzing)]
#[doc(hidden)]
pub fn __fuzz_ipc_layout(
    elem_size: usize,
    elem_align: usize,
    capacity: usize,
) -> Result<usize, IpcError> {
    queue::layout_total(queue::QUEUE_META_SIZE, elem_size, elem_align, capacity)
}

/// Header bytes `__fuzz_ipc_layout` adds, for the fuzz target's oracle.
#[cfg(fuzzing)]
#[doc(hidden)]
pub const __FUZZ_IPC_META_SIZE: usize = queue::QUEUE_META_SIZE;

/// Largest element alignment the shared queue accepts, for the fuzz oracle.
#[cfg(fuzzing)]
#[doc(hidden)]
pub const __FUZZ_IPC_MAX_ALIGN: usize = queue::HEADER_ALIGN;
