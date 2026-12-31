//! Receiver half of a unified channel.

use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::core::UnifiedChannel;
use crate::channel::error::ChannelError;
use crate::channel::stats::ChannelStatistics;

/// Receiver half of a unified channel
pub struct UnifiedReceiver<T> {
    pub(crate) channel: Arc<UnifiedChannel<T>>,
    pub(crate) _phantom: PhantomData<T>,
}

impl<T> UnifiedReceiver<T> {
    /// Receive a message (non-blocking; returns `Err(Empty)` when none is available).
    pub fn recv(&self) -> Result<T, ChannelError> {
        self.channel.recv()
    }

    /// Try to receive without blocking.
    ///
    /// Identical to [`Self::recv`] — this channel has no blocking receive
    /// path. Retained for consumers written against the `try_recv` name.
    pub fn try_recv(&self) -> Result<T, ChannelError> {
        self.channel.recv()
    }

    /// Receive batch of messages
    pub fn recv_batch(&self, max_count: usize) -> Vec<T> {
        self.channel.recv_batch(max_count)
    }

    /// Close the channel so senders fail with [`ChannelError::Closed`].
    pub fn close(&self) {
        self.channel.close();
    }

    /// Check if channel is closed
    pub fn is_closed(&self) -> bool {
        self.channel.is_closed()
    }

    /// Get channel statistics
    pub fn stats(&self) -> ChannelStatistics {
        self.channel.stats()
    }
}

impl<T> Clone for UnifiedReceiver<T> {
    fn clone(&self) -> Self {
        self.channel.receiver_count.fetch_add(1, Ordering::Relaxed);
        Self {
            channel: self.channel.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<T> Drop for UnifiedReceiver<T> {
    fn drop(&mut self) {
        if self.channel.receiver_count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.channel.close_and_drain();
        }
    }
}

// SAFETY: `channel` is `Arc<UnifiedChannel<T>>` (`LockFreeQueue<T>` + `Mutex<VecDeque<T>>`),
// which moves `T` without exposing `&T`/`&mut T`, so `T: Send` suffices despite `PhantomData<T>`.
unsafe impl<T: Send> Send for UnifiedReceiver<T> {}
// SAFETY: see above; `UnifiedChannel<T>` synchronizes all shared `&self` access (receive, close, stats, Clone).
unsafe impl<T: Send> Sync for UnifiedReceiver<T> {}
