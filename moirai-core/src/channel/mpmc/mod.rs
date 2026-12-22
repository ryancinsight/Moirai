//! Multi-Producer Multi-Consumer channel with bounded capacity.
//!
//! Uses mutex-based implementation for simplicity and correctness,
//! with a lock-free `LockFreeQueue` fast-path for bounded cases.

mod block;
mod channel;
mod recv;
mod send;
mod signals;
mod unbounded;

pub use self::channel::MpmcChannel;
pub use self::recv::MpmcReceiver;
pub use self::send::MpmcSender;

/// Exponential-backoff spin rounds (`1 << round` spin-loop hints per round,
/// ~1023 total hints) before a blocked send/recv falls back to a condvar wait.
/// Tuned for this channel's mutex+condvar slow path; intentionally local
/// rather than a crate-wide constant because SPSC uses a different budget
/// matched to its yield-based fallback.
const MPMC_BLOCK_SPINS: usize = 10;

/// The mutex-guarded control block of one MPMC channel.
///
/// Element-type-free: the unbounded path's item deque sits beside the mutex in
/// `MpmcChannel::queue`, guarded by it, so the lock, condvar waits and close
/// bookkeeping compile once rather than once per element type.
///
/// `repr(C)` puts `closed`, the one field the unbounded send and receive read
/// under the lock, right after the mutex word.
#[repr(C)]
pub(super) struct MpmcControl {
    pub(super) closed: bool,
    pub(super) capacity: Option<usize>,
    pub(super) sender_count: usize,
    pub(super) receiver_count: usize,
}
