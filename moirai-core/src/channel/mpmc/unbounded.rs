//! Unbounded path of the MPMC channel.
//!
//! A bounded channel keeps its items in the lock-free ring; a channel with no
//! capacity keeps them in the mutex-guarded `VecDeque` instead. Those two
//! disciplines share nothing but the state they read, so each keeps its own
//! module: the ring path and the notifier live in `channel.rs`, and the mutex
//! path lives here.

use super::channel::MpmcChannel;
use crate::channel::error::{ChannelError, Result};

impl<T: Send> MpmcChannel<T> {
    /// Send on the unbounded path.
    ///
    /// The unbounded path has no capacity to wait for — `MpmcChannel::new`
    /// routes every `Some(capacity)` to the ring — so a send here never
    /// blocks and never reports `Full`; it fails only on a closed channel.
    #[inline]
    pub(super) fn send_unbounded(&self, value: T) -> Result<()> {
        self.try_send_unbounded(value)
    }

    /// Send without waiting; `Err(Closed)` as for the ring path.
    #[inline(always)]
    pub(super) fn try_send_unbounded(&self, value: T) -> Result<()> {
        let mut held = self.lock_queue();
        debug_assert!(
            held.control().capacity.is_none(),
            "a bounded channel uses the ring"
        );

        if held.control().closed {
            return Err(ChannelError::Closed);
        }

        held.queue_mut().push_back(value);
        drop(held);

        self.signals().notify_receiver_if_parked();
        Ok(())
    }

    /// Receive on the unbounded path, waiting on the not-empty condvar while the
    /// queue is empty.
    pub(super) fn recv_unbounded(&self) -> Result<T> {
        let mut held = self.lock_queue();

        // A close releases this wait as well; the `pop_front` below reports it.
        // The first check stays inline so a receive that finds an item pays
        // no call into the shared wait loop.
        if held.queue().is_empty() && !held.control().closed {
            held = held.wait_for_item(self.signals());
        }

        match held.queue_mut().pop_front() {
            Some(value) => {
                drop(held);
                self.signals().notify_sender_if_parked();
                Ok(value)
            }
            _ => Err(ChannelError::Closed),
        }
    }

    /// Receive without waiting; `Err(Empty)` and `Err(Closed)` as for the ring
    /// path.
    pub(super) fn try_recv_unbounded(&self) -> Result<T> {
        let mut held = self.lock_queue();

        match held.queue_mut().pop_front() {
            Some(value) => {
                drop(held);
                self.signals().notify_sender_if_parked();
                Ok(value)
            }
            _ => {
                if held.control().closed {
                    Err(ChannelError::Closed)
                } else {
                    Err(ChannelError::Empty)
                }
            }
        }
    }

    /// Whether the unbounded queue holds nothing.
    pub(super) fn is_empty_unbounded(&self) -> bool {
        self.lock_queue().queue().is_empty()
    }

    /// Whether the unbounded queue is at its configured capacity: never, as
    /// it has none (see [`Self::send_unbounded`]).
    #[allow(clippy::unused_self, reason = "mirrors the ring-path dispatch")]
    pub(super) fn is_full_unbounded(&self) -> bool {
        false
    }

    /// The unbounded channel's configured capacity.
    pub(super) fn capacity_unbounded(&self) -> Option<usize> {
        self.signals().lock().capacity
    }
}
