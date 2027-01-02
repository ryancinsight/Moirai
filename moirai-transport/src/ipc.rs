//! Same-machine inter-process [`Transport`] over shared memory.
//!
//! Messages are carried as fixed-size [`IpcFrame`]s through a
//! [`moirai_core::ipc::SharedQueue`] (a lock-free SPSC-style ring in a named
//! shared-memory segment), one segment per [`Address::Local`] name. Unlike
//! [`crate::InMemoryTransport`] — which routes within a single process via
//! channels — this crosses the process boundary, so two processes mapping the
//! same segment name exchange bytes directly.
//!
//! Scope and limits:
//! - A single message is at most [`IPC_FRAME_DATA`] bytes; larger payloads are
//!   rejected with [`TransportError::Full`] (fragmentation is intentionally out of
//!   scope — callers chunk).
//! - The first party to touch a segment creates it; others attach. Creation is
//!   exclusive, so concurrent first touches resolve to one creator and the rest
//!   attach.
//! - Each segment is single-producer, single-consumer: at most one handle sends
//!   and one receives (a handle may do both). A second sender or receiver on the
//!   same name gets [`TransportError::Closed`]; use distinct names per direction
//!   for two-way traffic.
//! - This is deliberately not registered in [`crate::TransportManager`]: it would
//!   collide with `InMemoryTransport` on `Address::Local`. Construct and use it
//!   directly when shared-memory IPC is wanted.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError, RwLock};

use moirai_core::ipc::{SendError, SharedQueue};

use crate::{Address, Transport, TransportError, TransportResult, lock_mutex};

mod attach;
use attach::{AttachFlight, AttachGuard, attach};

/// Per-message payload capacity. The backing frame is `4 + IPC_FRAME_DATA`
/// bytes; keeping the total a 4 KiB multiple (and a multiple of the frame
/// alignment) makes [`IpcFrame`] padding-free POD.
pub const IPC_FRAME_DATA: usize = 4096 - core::mem::size_of::<u32>();

/// Number of in-flight frames a segment's ring can hold before `send` reports
/// [`TransportError::Full`].
const IPC_QUEUE_CAPACITY: usize = 64;

/// Yields an attach spends waiting for a concurrent creator to finish
/// initialising a segment before reporting it unreachable.
const ATTACH_ATTEMPTS: u32 = 1024;

type QueueHandle = Arc<Mutex<SharedQueue<IpcFrame>>>;

struct SegmentEntry {
    handle: QueueHandle,
    last_used: AtomicU64,
}

impl SegmentEntry {
    fn new(handle: QueueHandle, access_stamp: u64) -> Self {
        Self {
            handle,
            last_used: AtomicU64::new(access_stamp),
        }
    }
}

/// A fixed-size shared-memory frame: a length-prefixed byte payload.
#[repr(C)]
#[derive(Clone, Copy)]
struct IpcFrame {
    /// Number of valid bytes in `data` (always `<= IPC_FRAME_DATA`).
    len: u32,
    data: [u8; IPC_FRAME_DATA],
}

// SAFETY: `IpcFrame` is `#[repr(C)]` over a `u32` followed by `[u8; IPC_FRAME_DATA]`
// where `IPC_FRAME_DATA` is a multiple of 4, so the struct has size `4 +
// IPC_FRAME_DATA` (a multiple of its 4-byte alignment) with no padding, and every
// bit pattern is a valid value — exactly the `Zeroable`/`Pod` contract. This is
// required because `SharedQueue<T>` writes/reads `T` across the process boundary.
unsafe impl bytemuck::Zeroable for IpcFrame {}
// SAFETY: see above; `#[repr(C)]` with no padding and every bit pattern valid satisfies `Pod`.
unsafe impl bytemuck::Pod for IpcFrame {}

/// Shared-memory IPC transport. Holds one `SharedQueue` handle per segment name,
/// created lazily on first use.
pub struct IpcTransport {
    // Per-segment `Mutex<SharedQueue<IpcFrame>>` behind a `RwLock<HashMap<..>>`
    // allows concurrent send/recv across distinct segments while keeping map
    // updates short and never holding the lock across OS attach syscalls.
    segments: RwLock<HashMap<String, SegmentEntry>>,
    // Coordinates concurrent first-touch attaches for the same name so only one
    // thread creates/opens inside this transport and no `owner: true` handle is
    // spuriously dropped and unlinked.
    attaching: Mutex<HashMap<String, Arc<AttachFlight>>>,
    access_clock: AtomicU64,
    max_segments: usize,
}

impl IpcTransport {
    /// Default maximum number of cached shared-memory segment handles.
    pub const DEFAULT_MAX_SEGMENTS: usize = 256;

    /// Create an IPC transport with no open segments and
    /// [`Self::DEFAULT_MAX_SEGMENTS`] cached-handle retention.
    #[must_use]
    pub fn new() -> Self {
        Self::with_max_segments(Self::DEFAULT_MAX_SEGMENTS)
    }

    /// Create an IPC transport retaining at most `max_segments` cached handles.
    ///
    /// When the cache reaches `max_segments`, the least-recently-used handle
    /// (preferring entries with no in-flight operation) is evicted and dropped
    /// outside the segment-map lock. A limit of `0` disables caching.
    #[must_use]
    pub fn with_max_segments(max_segments: usize) -> Self {
        Self {
            segments: RwLock::new(HashMap::new()),
            attaching: Mutex::new(HashMap::new()),
            access_clock: AtomicU64::new(0),
            max_segments,
        }
    }

    /// Close and remove the cached handle for `name`, returning `true` if present.
    ///
    /// The underlying mapping is released outside the segment-map lock once any
    /// in-flight `send`/`recv` holding a clone finishes.
    pub fn close_segment(&self, name: &str) -> bool {
        let removed = {
            let mut segments = self
                .segments
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            segments.remove(name)
        };
        removed.is_some()
    }

    /// Remove all cached segment handles, dropping their mappings outside the lock.
    pub fn clear_segments(&self) {
        let drained = {
            let mut segments = self
                .segments
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            std::mem::take(&mut *segments)
        };
        drop(drained);
    }

    /// Return the number of currently cached segment handles.
    #[must_use]
    pub fn segment_count(&self) -> usize {
        self.segments
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .len()
    }

    fn next_access(&self) -> u64 {
        self.access_clock.fetch_add(1, Ordering::Relaxed)
    }

    fn get_cached(&self, name: &str) -> Option<QueueHandle> {
        let segments = self.segments.read().unwrap_or_else(PoisonError::into_inner);
        segments.get(name).map(|entry| {
            entry.last_used.store(self.next_access(), Ordering::Relaxed);
            Arc::clone(&entry.handle)
        })
    }

    fn evict_one_locked(segments: &mut HashMap<String, SegmentEntry>) -> Option<SegmentEntry> {
        let idle_key = segments
            .iter()
            .filter(|(_, entry)| Arc::strong_count(&entry.handle) == 1)
            .min_by_key(|(_, entry)| entry.last_used.load(Ordering::Relaxed))
            .map(|(key, _)| key.clone());
        let target = idle_key.or_else(|| {
            segments
                .iter()
                .min_by_key(|(_, entry)| entry.last_used.load(Ordering::Relaxed))
                .map(|(key, _)| key.clone())
        })?;
        segments.remove(&target)
    }

    fn insert_cached(&self, name: &str, handle: QueueHandle) -> QueueHandle {
        if self.max_segments == 0 {
            return handle;
        }
        let stamp = self.next_access();
        let (result, evicted) = {
            let mut segments = self
                .segments
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(entry) = segments.get(name) {
                entry.last_used.store(stamp, Ordering::Relaxed);
                return Arc::clone(&entry.handle);
            }
            // Drop any evicted handle outside the write lock.
            let evicted = (segments.len() >= self.max_segments)
                .then(|| Self::evict_one_locked(&mut segments))
                .flatten();
            let entry = segments
                .entry(name.to_string())
                .or_insert_with(|| SegmentEntry::new(handle, stamp));
            (Arc::clone(&entry.handle), evicted)
        };
        drop(evicted);
        result
    }

    /// Look up (attaching or creating on first use) the segment handle for `name`.
    fn segment_handle_with(
        &self,
        name: &str,
        attach_fn: impl FnOnce(&str) -> TransportResult<SharedQueue<IpcFrame>>,
    ) -> TransportResult<QueueHandle> {
        if let Some(handle) = self.get_cached(name) {
            return Ok(handle);
        }

        let (flight, is_owner) = {
            let mut attaching = lock_mutex(&self.attaching);
            if let Some(existing) = attaching.get(name) {
                (Arc::clone(existing), false)
            } else {
                let flight = Arc::new(AttachFlight::new());
                attaching.insert(name.to_string(), Arc::clone(&flight));
                (flight, true)
            }
        };

        if !is_owner {
            return flight.wait().ok_or(TransportError::Closed);
        }

        let mut guard = AttachGuard {
            attaching: &self.attaching,
            name,
            flight: &flight,
            completed: false,
        };

        // Re-check after claiming the per-name attach slot in case a prior owner
        // inserted the handle and removed its slot right before we entered.
        let handle = if let Some(cached) = self.get_cached(name) {
            Some(cached)
        } else if let Ok(queue) = attach_fn(name) {
            Some(self.insert_cached(name, Arc::new(Mutex::new(queue))))
        } else {
            None
        };

        {
            let mut attaching = lock_mutex(&self.attaching);
            attaching.remove(name);
        }
        guard.completed = true;
        flight.complete(handle.clone());
        handle.ok_or(TransportError::Closed)
    }

    fn segment_handle(&self, name: &str) -> TransportResult<QueueHandle> {
        self.segment_handle_with(name, attach)
    }
}

impl Default for IpcTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl Transport for IpcTransport {
    fn send(&self, target: &Address, data: Vec<u8>) -> TransportResult<()> {
        let Address::Local(name) = target else {
            return Err(TransportError::Closed);
        };
        // Bound the payload to one frame; oversized messages are backpressure-class
        // failures the caller must chunk around.
        let len = u32::try_from(data.len())
            .ok()
            .filter(|&n| (n as usize) <= IPC_FRAME_DATA)
            .ok_or(TransportError::Full)?;

        let mut frame = IpcFrame {
            len,
            data: [0u8; IPC_FRAME_DATA],
        };
        frame.data[..data.len()].copy_from_slice(&data);

        let handle = self.segment_handle(name)?;
        let mut queue = lock_mutex(&handle);
        // SharedQueue::send returns the value back on a full ring.
        queue.send(frame).map_err(|error| match error {
            SendError::Full(_) => TransportError::Full,
            SendError::Closed(_) | SendError::EndpointInUse(_) => TransportError::Closed,
        })
    }

    fn recv(&self, source: &Address) -> TransportResult<Vec<u8>> {
        let Address::Local(name) = source else {
            return Err(TransportError::Closed);
        };
        let handle = self.segment_handle(name)?;
        let mut queue = lock_mutex(&handle);
        match queue.recv().map_err(|_| TransportError::Closed)? {
            Some(frame) => {
                let len = frame.len as usize;
                // Guard against a corrupt/hostile length from shared memory.
                if len > IPC_FRAME_DATA {
                    return Err(TransportError::Closed);
                }
                Ok(frame.data[..len].to_vec())
            }
            None => Err(TransportError::Empty),
        }
    }

    fn supports(&self, address: &Address) -> bool {
        matches!(address, Address::Local(_))
    }
}

#[cfg(test)]
mod tests;
