//! Sender half of a unified channel.

use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use super::core::UnifiedChannel;
use crate::channel::error::ChannelError;

/// Sender half of a unified channel
pub struct UnifiedSender<T> {
    pub(crate) channel: Arc<UnifiedChannel<T>>,
    pub(crate) _phantom: PhantomData<T>,
}

impl<T> UnifiedSender<T> {
    /// Send a message
    pub fn send(&self, message: T) -> Result<(), ChannelError> {
        self.channel.send(message)
    }

    /// Try to send without blocking
    pub fn try_send(&self, message: T) -> Result<(), (T, ChannelError)> {
        self.channel.try_send(message)
    }

    /// Send batch of messages
    pub fn send_batch(&self, messages: Vec<T>) -> Result<usize, ChannelError> {
        self.channel.send_batch(messages)
    }

    /// Close the channel so receivers drain remaining items and observe closure.
    pub fn close(&self) {
        self.channel.close();
    }

    /// Check if channel is closed
    pub fn is_closed(&self) -> bool {
        self.channel.is_closed()
    }
}

impl<T> Clone for UnifiedSender<T> {
    fn clone(&self) -> Self {
        self.channel.sender_count.fetch_add(1, Ordering::Relaxed);
        Self {
            channel: self.channel.clone(),
            _phantom: PhantomData,
        }
    }
}

impl<T> Drop for UnifiedSender<T> {
    fn drop(&mut self) {
        if self.channel.sender_count.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.channel.close();
        }
    }
}

// SAFETY: `channel` is `Arc<UnifiedChannel<T>>` (`LockFreeQueue<T>` + `Mutex<VecDeque<T>>`),
// which moves `T` without exposing `&T`/`&mut T`, so `T: Send` suffices despite `PhantomData<T>`.
unsafe impl<T: Send> Send for UnifiedSender<T> {}
// SAFETY: see above; `UnifiedChannel<T>` synchronizes all shared `&self` access (send, close, len, Clone).
unsafe impl<T: Send> Sync for UnifiedSender<T> {}
