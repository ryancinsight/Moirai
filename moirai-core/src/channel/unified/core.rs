//! Core implementation of the adaptive UnifiedChannel.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard};

use crate::channel::config::ChannelConfig;
use crate::channel::error::ChannelError;
use crate::channel::stats::{ChannelStatistics, ChannelStats};
use moirai_utils::queue::LockFreeQueue;

/// High bit of `overflow_gate`: set while `overflow_queue` is non-empty or
/// while a locked slow-path sender is transitioning it from empty to non-empty.
/// All sets and clears of this bit are serialized by `overflow_queue`'s mutex.
const OVERFLOW_ACTIVE: usize = 1 << (usize::BITS - 1);
/// Low bits of `overflow_gate`: count of lock-free fast-path senders currently
/// executing `ring_buffer.try_enqueue`.
const FAST_SENDER_MASK: usize = !OVERFLOW_ACTIVE;
const FAST_SENDER_SPIN_LIMIT: u32 = 64;

#[inline]
fn wait_for_fast_senders(gate: &AtomicUsize) {
    let mut spins = 0u32;
    while (gate.load(Ordering::Acquire) & FAST_SENDER_MASK) != 0 {
        if spins < FAST_SENDER_SPIN_LIMIT {
            core::hint::spin_loop();
            spins += 1;
        } else {
            std::thread::yield_now();
        }
    }
}

/// Decrements the fast-path sender count on scope exit, even on unwind.
struct FastSenderGuard<'a>(&'a AtomicUsize);

impl Drop for FastSenderGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

/// Holds `overflow_queue`'s mutex and clears `OVERFLOW_ACTIVE` before
/// unlocking whenever the overflow queue is empty on exit (including unwind).
struct OverflowLockGuard<'a, T> {
    gate: &'a AtomicUsize,
    overflow: MutexGuard<'a, VecDeque<T>>,
}

impl<T> Drop for OverflowLockGuard<'_, T> {
    fn drop(&mut self) {
        if self.overflow.is_empty() {
            self.gate.fetch_and(!OVERFLOW_ACTIVE, Ordering::Release);
        }
    }
}

/// Unified channel that adapts to different usage patterns
pub struct UnifiedChannel<T> {
    /// Primary ring: the workspace's one bounded MPMC queue core (ADR-0016),
    /// shared with the scheduler injector, both executors' run queues, and
    /// `moirai-core`'s bounded MPMC channel. It replaced a per-channel copy of
    /// the same ring that serialized each side behind its own mutex.
    pub(crate) ring_buffer: LockFreeQueue<T>,
    /// Unbounded/pooled fallback overflow queue
    pub(crate) overflow_queue: Mutex<VecDeque<T>>,
    /// Packed atomic gate synchronizing lock-free ring enqueues against
    /// locked overflow transitions so no fast-path producer can enqueue into
    /// `ring_buffer` while `overflow_queue` is non-empty (preserving strict
    /// MPMC FIFO ordering across ring and overflow).
    pub(crate) overflow_gate: AtomicUsize,
    /// Count of elements currently stored in `overflow_queue`, updated under
    /// `overflow_queue`'s lock for lock-free `len()` / `is_empty()` queries.
    pub(crate) overflow_count: AtomicUsize,
    /// Configuration parameters
    pub(crate) config: ChannelConfig,
    /// Channel state flags
    pub(crate) is_closed: AtomicBool,
    /// Active [`UnifiedSender`](super::UnifiedSender) count; dropping the final sender closes the channel.
    pub(crate) sender_count: AtomicUsize,
    /// Active [`UnifiedReceiver`](super::UnifiedReceiver) count; dropping the final receiver closes the channel.
    pub(crate) receiver_count: AtomicUsize,
    /// Statistics for adaptive behavior
    pub(crate) stats: ChannelStats,
}

impl<T> UnifiedChannel<T> {
    /// Create a new unified channel with given configuration
    pub fn new(config: ChannelConfig) -> Result<Self, ChannelError> {
        // The queue sizes its ring for any request of one slot or more and
        // reports the request itself through `capacity`, so the config's
        // capacity is exactly what the channel bounds itself at.
        let ring_buffer = LockFreeQueue::with_capacity(config.capacity);

        Ok(Self {
            ring_buffer,
            overflow_queue: Mutex::new(VecDeque::new()),
            overflow_gate: AtomicUsize::new(0),
            overflow_count: AtomicUsize::new(0),
            config,
            is_closed: AtomicBool::new(false),
            sender_count: AtomicUsize::new(0),
            receiver_count: AtomicUsize::new(0),
            stats: ChannelStats::new(),
        })
    }

    /// Create with default configuration
    pub fn with_capacity(capacity: usize) -> Result<Self, ChannelError> {
        let config = ChannelConfig {
            capacity,
            ..Default::default()
        };
        Self::new(config)
    }

    /// Send a message with automatic overflow handling (non-blocking).
    ///
    /// Returns `Err(ChannelError::Full)` when both the ring buffer and the
    /// overflow pool are full (or pooling is disabled), and `Err(Closed)` when the
    /// channel is closed. In both error cases the `message` is **consumed** (dropped):
    /// the failure is surfaced explicitly, but the value cannot be recovered. A
    /// caller that needs the value back to retry must use [`Self::try_send`], which
    /// returns it in the error. This delegates to `try_send` (single SSOT for the
    /// send path) rather than duplicating the overflow logic.
    pub fn send(&self, message: T) -> Result<(), ChannelError> {
        self.try_send(message).map_err(|(_message, err)| err)
    }

    /// Try to send without blocking, returning the message back on failure.
    pub fn try_send(&self, mut message: T) -> Result<(), (T, ChannelError)> {
        if self.is_closed.load(Ordering::Acquire) {
            return Err((message, ChannelError::Closed));
        }

        // Fast path: enter the lock-free ring only when `OVERFLOW_ACTIVE` is
        // clear, registering in `overflow_gate` so neither a concurrent
        // slow-path overflow transition nor `close_and_drain()` can race past
        // our enqueue. Re-checking `is_closed` after `fetch_add(1, AcqRel)`
        // closes the window where `close_and_drain()` completed and cleared
        // `OVERFLOW_ACTIVE` between the initial `is_closed` load and entry.
        if (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) == 0 {
            let prev = self.overflow_gate.fetch_add(1, Ordering::AcqRel);
            let guard = FastSenderGuard(&self.overflow_gate);
            if (prev & OVERFLOW_ACTIVE) == 0 {
                if self.is_closed.load(Ordering::Acquire) {
                    return Err((message, ChannelError::Closed));
                }
                let result = self.ring_buffer.try_enqueue(message);
                drop(guard);
                match result {
                    Ok(()) => {
                        self.stats.record_send();
                        return Ok(());
                    }
                    Err(msg) => {
                        if !self.config.enable_pooling || self.config.max_pool_size == 0 {
                            return Err((msg, ChannelError::Full));
                        }
                        message = msg;
                    }
                }
            } else {
                drop(guard);
            }
        }

        // Fallback: serialize overflow transition under `overflow_queue`'s lock
        // (also reached if `OVERFLOW_ACTIVE` was raised by `close_and_drain()`).
        let overflow = self
            .overflow_queue
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if self.is_closed.load(Ordering::Acquire) {
            return Err((message, ChannelError::Closed));
        }
        if !self.config.enable_pooling || self.config.max_pool_size == 0 {
            drop(overflow);
            return Err((message, ChannelError::Full));
        }

        // Block any new fast-path ring enqueues and wait for in-flight ones
        // (each a bounded lock-free `try_enqueue`) to complete before touching
        // `overflow_queue`. `OverflowLockGuard` clears `OVERFLOW_ACTIVE` on
        // drop iff `overflow` ends up empty.
        self.overflow_gate
            .fetch_or(OVERFLOW_ACTIVE, Ordering::AcqRel);
        let mut guard = OverflowLockGuard {
            gate: &self.overflow_gate,
            overflow,
        };
        wait_for_fast_senders(&self.overflow_gate);

        self.drain_locked_keep_gate(&mut guard.overflow);

        if guard.overflow.is_empty() {
            match self.ring_buffer.try_enqueue(message) {
                Ok(()) => {
                    self.stats.record_send();
                    return Ok(());
                }
                Err(msg) => {
                    message = msg;
                }
            }
        }

        if guard.overflow.len() < self.config.max_pool_size {
            guard.overflow.push_back(message);
            self.overflow_count
                .store(guard.overflow.len(), Ordering::Release);
            self.stats.record_send();
            self.stats.record_overflow();
            self.stats.record_contention();
            Ok(())
        } else {
            Err((message, ChannelError::Full))
        }
    }

    /// Receive a message (non-blocking).
    ///
    /// Returns `Err(Empty)` when no message is currently available and
    /// `Err(Closed)` once the channel is closed and drained; this channel has
    /// no blocking receive path.
    pub fn recv(&self) -> Result<T, ChannelError> {
        // Snapshot `OVERFLOW_ACTIVE` *before* polling the ring so a concurrent
        // drain that moves an already-published overflow item into the ring and
        // clears `OVERFLOW_ACTIVE` cannot cause a false `Empty`.
        let had_overflow = (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) != 0;

        // Try fast path first: pop from ring buffer
        if let Some(message) = self.ring_buffer.try_dequeue() {
            self.stats.record_receive();
            // If overflow queue contains items, trigger lazy drain under lock
            if (had_overflow || (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) != 0)
                && let Ok(mut overflow) = self.overflow_queue.try_lock()
            {
                self.drain_locked(&mut overflow);
            }
            return Ok(message);
        }

        // If ring buffer appeared empty while overflow was active before or
        // after our poll, acquire the overflow lock and re-check the ring
        // buffer BEFORE popping overflow so an item drained from overflow into
        // the ring is never overtaken by a newer overflow item (FIFO order).
        if had_overflow || (self.overflow_gate.load(Ordering::Acquire) & OVERFLOW_ACTIVE) != 0 {
            let mut overflow = self
                .overflow_queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(message) = self.ring_buffer.try_dequeue() {
                self.stats.record_receive();
                self.drain_locked(&mut overflow);
                return Ok(message);
            }
            if let Some(message) = overflow.pop_front() {
                self.overflow_count.store(overflow.len(), Ordering::Release);
                self.stats.record_receive();
                self.drain_locked(&mut overflow);
                return Ok(message);
            }
            if overflow.is_empty() {
                self.overflow_gate
                    .fetch_and(!OVERFLOW_ACTIVE, Ordering::Release);
            }
        }

        // Check if channel is closed and empty. Once `is_closed` is observed
        // with `Acquire`, re-attempt dequeue from both the ring and overflow
        // queue (ring first under the overflow lock to preserve FIFO order) so
        // any item published immediately before the final sender dropped or
        // called `close()` is drained before reporting `Closed`.
        if self.is_closed.load(Ordering::Acquire) {
            if let Some(message) = self.ring_buffer.try_dequeue() {
                self.stats.record_receive();
                return Ok(message);
            }
            let mut overflow = self
                .overflow_queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(message) = self.ring_buffer.try_dequeue() {
                self.stats.record_receive();
                self.drain_locked(&mut overflow);
                return Ok(message);
            }
            if let Some(message) = overflow.pop_front() {
                self.overflow_count.store(overflow.len(), Ordering::Release);
                self.stats.record_receive();
                self.drain_locked(&mut overflow);
                return Ok(message);
            }
            if overflow.is_empty() {
                self.overflow_gate
                    .fetch_and(!OVERFLOW_ACTIVE, Ordering::Release);
            }
            return Err(ChannelError::Closed);
        }

        Err(ChannelError::Empty)
    }

    /// Send multiple messages in batch (if batching enabled)
    pub fn send_batch(&self, messages: Vec<T>) -> Result<usize, ChannelError> {
        if !self.config.enable_batching {
            return Err(ChannelError::InvalidConfig);
        }

        if self.is_closed.load(Ordering::Acquire) {
            return Err(ChannelError::Closed);
        }

        let mut sent_count = 0;
        for message in messages {
            match self.send(message) {
                Ok(()) => sent_count += 1,
                Err(ChannelError::Full) => break,
                Err(e) => return Err(e),
            }
        }

        Ok(sent_count)
    }

    /// Receive multiple messages in batch
    pub fn recv_batch(&self, max_count: usize) -> Vec<T> {
        let mut messages = Vec::with_capacity(max_count.min(self.config.batch_size));

        for _ in 0..max_count {
            match self.recv() {
                Ok(message) => messages.push(message),
                Err(_) => break,
            }
        }

        messages
    }

    /// Close the channel
    pub fn close(&self) {
        self.is_closed.store(true, Ordering::Release);
    }

    /// Close the channel and immediately reclaim all buffered items from both
    /// the primary ring and overflow queue outside the overflow mutex lock.
    ///
    /// Called by [`super::UnifiedReceiver::drop`] when the final receiver
    /// disconnects so unreachable payloads (and any nested reply handles) are
    /// dropped immediately instead of remaining pinned until the last sender
    /// drops.
    pub(crate) fn close_and_drain(&self) {
        self.is_closed.store(true, Ordering::Release);
        let (drained_ring, drained_overflow) = {
            let overflow = self
                .overflow_queue
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.overflow_gate
                .fetch_or(OVERFLOW_ACTIVE, Ordering::AcqRel);
            let mut guard = OverflowLockGuard {
                gate: &self.overflow_gate,
                overflow,
            };
            wait_for_fast_senders(&self.overflow_gate);

            let mut drained_ring = Vec::new();
            while let Some(item) = self.ring_buffer.try_dequeue() {
                if core::mem::needs_drop::<T>() {
                    drained_ring.push(item);
                }
            }
            let drained_overflow = std::mem::take(&mut *guard.overflow);
            self.overflow_count.store(0, Ordering::Release);
            (drained_ring, drained_overflow)
        };
        drop(drained_ring);
        drop(drained_overflow);
    }

    /// Check if channel is closed
    pub fn is_closed(&self) -> bool {
        self.is_closed.load(Ordering::Acquire)
    }

    /// Get current buffer length
    pub fn len(&self) -> usize {
        self.ring_buffer.len() + self.overflow_count.load(Ordering::Acquire)
    }

    /// Check if buffer is empty
    pub fn is_empty(&self) -> bool {
        self.overflow_count.load(Ordering::Acquire) == 0
            && self.ring_buffer.is_empty()
            && self.overflow_count.load(Ordering::Acquire) == 0
    }

    /// Get buffer capacity
    pub fn capacity(&self) -> usize {
        self.ring_buffer.capacity() + self.config.max_pool_size
    }

    /// Get channel statistics for monitoring
    pub fn stats(&self) -> ChannelStatistics {
        ChannelStatistics {
            messages_sent: self.stats.messages_sent.load(Ordering::Relaxed),
            messages_received: self.stats.messages_received.load(Ordering::Relaxed),
            overflow_events: self.stats.overflow_events.load(Ordering::Relaxed),
            contention_count: self.stats.contention_count.load(Ordering::Relaxed),
            current_length: self.len(),
            capacity: self.capacity(),
            throughput_ratio: self.stats.get_throughput_ratio(),
        }
    }

    /// Drain as many overflow items into the ring buffer as possible while
    /// leaving `OVERFLOW_ACTIVE` managed by the caller's [`OverflowLockGuard`].
    fn drain_locked_keep_gate(&self, overflow: &mut VecDeque<T>) {
        while let Some(item) = overflow.pop_front() {
            match self.ring_buffer.try_enqueue(item) {
                Ok(_) => {}
                Err(item) => {
                    overflow.push_front(item);
                    break;
                }
            }
        }
        self.overflow_count.store(overflow.len(), Ordering::Release);
    }

    /// Drain as many overflow items into the ring buffer as possible and clear
    /// `OVERFLOW_ACTIVE` once the overflow queue is completely empty.
    fn drain_locked(&self, overflow: &mut VecDeque<T>) {
        self.drain_locked_keep_gate(overflow);
        if overflow.is_empty() {
            self.overflow_gate
                .fetch_and(!OVERFLOW_ACTIVE, Ordering::Release);
        }
    }
}
