use crate::channel::error::{Channel, Result};
use crate::channel::mpmc::MpmcChannel;
use std::sync::Arc;

/// Receiver half of MPMC channel
pub struct MpmcReceiver<T> {
    pub(super) channel: Arc<MpmcChannel<T>>,
}

impl<T: Send> MpmcReceiver<T> {
    /// Receive a value from the channel, blocking if necessary
    pub fn recv(&self) -> Result<T> {
        self.channel.recv()
    }

    /// Try to receive a value without blocking
    pub fn try_recv(&self) -> Result<T> {
        self.channel.try_recv()
    }
}

impl<T: Send> crate::channel::roles::Consumer<T> for MpmcReceiver<T> {
    #[inline]
    fn recv(&self) -> Result<T> {
        MpmcReceiver::recv(self)
    }

    #[inline]
    fn try_recv(&self) -> Result<T> {
        MpmcReceiver::try_recv(self)
    }

    #[inline]
    fn is_empty(&self) -> bool {
        Channel::is_empty(&*self.channel)
    }
}

impl<T> Clone for MpmcReceiver<T> {
    fn clone(&self) -> Self {
        self.channel.signals().add_receiver();
        Self {
            channel: self.channel.clone(),
        }
    }
}

impl<T> Drop for MpmcReceiver<T> {
    fn drop(&mut self) {
        self.channel.signals().release_receiver();
    }
}
