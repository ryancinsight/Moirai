//! Network configuration and statistics types.

use std::collections::HashMap;
use std::future::poll_fn;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::task::{Poll, Waker};
use std::time::{Duration, Instant};

/// Configuration for TCP server behavior
#[derive(Debug, Clone)]
pub struct TcpServerConfig {
    /// Maximum number of concurrent connections
    pub max_connections: Option<usize>,
    /// Socket TCP_NODELAY setting, applied to every accepted stream.
    pub nodelay: bool,
    /// TCP keep-alive duration.
    ///
    /// Currently not applied: neither `std::net::TcpStream` nor
    /// `moirai_pal::net::AsyncTcpStream` exposes a keep-alive setter (it
    /// requires `SO_KEEPALIVE`/`TCP_KEEPIDLE` support in the PAL). Pending PAL
    /// wiring; until then the value is configuration-only.
    pub keep_alive: Option<Duration>,
    /// Connection timeout.
    ///
    /// Currently not applied: accepted sockets are non-blocking (reactor
    /// driven), where `SO_RCVTIMEO`/`SO_SNDTIMEO` have no effect. Async
    /// deadlines are expressed by wrapping operations in
    /// [`crate::timer::timeout()`]; automatic application of this value is
    /// pending.
    pub timeout: Option<Duration>,
}

impl Default for TcpServerConfig {
    fn default() -> Self {
        Self {
            max_connections: Some(1000),
            nodelay: true,
            keep_alive: Some(Duration::from_secs(300)),
            timeout: Some(Duration::from_secs(30)),
        }
    }
}

/// TCP server statistics for monitoring
#[derive(Debug, Default)]
pub struct ServerStats {
    /// Connections accepted over the server's lifetime.
    pub total_connections: AtomicU64,
    /// Connections currently tracked as open.
    pub active_connections: AtomicU64,
    /// Bytes received across all connections.
    pub bytes_received: AtomicU64,
    /// Bytes sent across all connections.
    pub bytes_sent: AtomicU64,
}

/// Unique, monotonically-assigned identifier for a tracked connection.
///
/// Connections are keyed by id rather than by peer [`std::net::SocketAddr`] so that
/// (a) a stream can be removed from the pool at drop time without re-querying
/// the (possibly already-reset) socket, and (b) two connections sharing a peer
/// address (NAT, rapid address reuse) cannot collide in the tracking map.
pub type ConnectionId = u64;

/// Connection information tracking
#[derive(Debug, Clone)]
pub struct ConnectionInfo {
    /// Peer address captured at accept/connect time (never re-queried).
    pub peer_addr: std::net::SocketAddr,
    /// Instant the connection entered the pool.
    pub connected_at: Instant,
    /// Bytes received on this connection.
    pub bytes_received: u64,
    /// Bytes sent on this connection.
    pub bytes_sent: u64,
    /// Instant of the most recent recorded activity.
    pub last_activity: Instant,
}

/// Connection pool for managing active connections
#[derive(Debug)]
pub struct ConnectionPool {
    active_connections: Mutex<HashMap<ConnectionId, ConnectionInfo>>,
    reserved_connections: AtomicUsize,
    next_connection_id: AtomicU64,
    max_connections: Option<usize>,
    /// Tasks parked in [`Self::acquire`] while the pool is full, keyed by a
    /// registration id so a cancelled acquire can unregister. Woken in full on
    /// every slot release *without* being removed; each waiter re-checks
    /// admission on wake and removes itself only on admission or cancellation.
    waiters: Mutex<Vec<(u64, Waker)>>,
    next_waiter_id: AtomicU64,
}

impl ConnectionPool {
    /// Create a pool bounded to `max_connections`, or unbounded on `None`.
    #[must_use]
    pub fn new(max_connections: Option<usize>) -> Self {
        Self {
            active_connections: Mutex::new(HashMap::new()),
            reserved_connections: AtomicUsize::new(0),
            next_connection_id: AtomicU64::new(0),
            max_connections,
            waiters: Mutex::new(Vec::new()),
            next_waiter_id: AtomicU64::new(0),
        }
    }

    /// Wait until the pool can admit another connection, then reserve the slot.
    ///
    /// Unlike [`Self::try_reserve`], an over-limit caller parks here instead of
    /// failing: the returned reservation is taken before the caller touches the
    /// kernel backlog, so no connection is dequeued without a slot to hold it.
    /// Unbounded pools admit immediately.
    pub(crate) async fn acquire(&self) {
        /// Removes the waiter registration if the acquire future is dropped
        /// while still parked (e.g. a cancelled `accept`).
        struct Parked<'a> {
            pool: &'a ConnectionPool,
            id: Option<u64>,
        }

        impl Drop for Parked<'_> {
            fn drop(&mut self) {
                if let Some(id) = self.id.take() {
                    self.pool.remove_waiter(id);
                }
            }
        }

        let mut parked = Parked {
            pool: self,
            id: None,
        };
        poll_fn(|cx| {
            if self.try_reserve() {
                if let Some(id) = parked.id.take() {
                    self.remove_waiter(id);
                }
                return Poll::Ready(());
            }
            match parked.id {
                Some(id) => self.update_waiter(id, cx.waker().clone()),
                None => parked.id = Some(self.add_waiter(cx.waker().clone())),
            }
            // A release that raced registration either woke the previous
            // waker (spurious; re-check now) or lands after this point and
            // observes the fresh registration — no wakeup is missed.
            if self.try_reserve() {
                if let Some(id) = parked.id.take() {
                    self.remove_waiter(id);
                }
                return Poll::Ready(());
            }
            Poll::Pending
        })
        .await;
    }

    /// Register the caller's waker for admission; returns the registration id.
    fn add_waiter(&self, waker: Waker) -> u64 {
        let id = self.next_waiter_id.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut waiters) = self.waiters.lock() {
            waiters.push((id, waker));
        }
        id
    }

    /// Replace the waker for a live registration (the task re-polled).
    fn update_waiter(&self, id: u64, waker: Waker) {
        if let Ok(mut waiters) = self.waiters.lock()
            && let Some(slot) = waiters.iter_mut().find(|(slot_id, _)| *slot_id == id)
        {
            slot.1 = waker;
        }
    }

    /// Remove a waiter registration (admitted or cancelled).
    fn remove_waiter(&self, id: u64) {
        if let Ok(mut waiters) = self.waiters.lock() {
            waiters.retain(|(slot_id, _)| *slot_id != id);
        }
    }

    /// Wake every parked acquirer. Called after any transition that may have
    /// freed a slot; each waiter re-checks admission before proceeding, so
    /// spurious wakes only cost a re-poll.
    ///
    /// Registrations are retained, not drained: a woken waiter that loses the
    /// race for the slot re-parks with its existing id, and draining the list
    /// here would leave that waiter `Pending` with no registered waker. The
    /// wakers are cloned under the lock and woken outside it.
    fn notify_waiters(&self) {
        let wakers: Vec<Waker> = self
            .waiters
            .lock()
            .map(|waiters| waiters.iter().map(|(_, waker)| waker.clone()).collect())
            .unwrap_or_default();
        for waker in wakers {
            waker.wake();
        }
    }

    /// Reserve one connection slot ahead of an accept.
    ///
    /// Returns false when the pool (active plus reserved) is at capacity.
    pub fn try_reserve(&self) -> bool {
        let max = match self.max_connections {
            Some(m) => m,
            None => return true,
        };

        let connections = self
            .active_connections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let current = connections.len();
        // The mutex orders all admission increments. Releases may race this
        // snapshot, but they only reduce the reservation count; a stale release
        // can conservatively reject an admission, never over-admit one. The
        // counter carries no payload, so Relaxed is sufficient for its atomic
        // accounting.
        let reserved = self.reserved_connections.load(Ordering::Relaxed);
        if current + reserved < max {
            self.reserved_connections.fetch_add(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    }

    /// Release a slot taken by [`Self::try_reserve`] without admitting a
    /// connection.
    pub fn cancel_reservation(&self) {
        if self.max_connections.is_some() {
            self.reserved_connections.fetch_sub(1, Ordering::Relaxed);
            self.notify_waiters();
        }
    }

    /// Register a connection and return its unique id. The id is what the owning
    /// stream stores and later passes to [`Self::remove_connection`].
    pub fn add_connection(&self, addr: std::net::SocketAddr) -> ConnectionId {
        let id = self.next_connection_id.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        self.active_connections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .insert(
                id,
                ConnectionInfo {
                    peer_addr: addr,
                    connected_at: now,
                    bytes_received: 0,
                    bytes_sent: 0,
                    last_activity: now,
                },
            );
        id
    }

    /// Convert a successful reservation into a tracked connection, returning the
    /// new connection id. Releases exactly the one reservation taken by
    /// [`Self::try_reserve`].
    pub fn add_connection_reserved(&self, addr: std::net::SocketAddr) -> ConnectionId {
        let id = self.add_connection(addr);
        if self.max_connections.is_some() {
            self.reserved_connections.fetch_sub(1, Ordering::Relaxed);
        }
        id
    }

    /// Record I/O activity on a tracked connection, updating its byte counters
    /// and `last_activity` timestamp. No-op when the connection is no longer
    /// tracked (already removed or never pool-tracked).
    pub fn record_io(&self, id: ConnectionId, bytes_received: u64, bytes_sent: u64) {
        let mut connections = self
            .active_connections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(info) = connections.get_mut(&id) {
            info.bytes_received += bytes_received;
            info.bytes_sent += bytes_sent;
            info.last_activity = Instant::now();
        }
    }

    /// Remove a tracked connection; returns whether it was present.
    pub fn remove_connection(&self, id: ConnectionId) -> bool {
        let removed = self
            .active_connections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .remove(&id)
            .is_some();
        if removed {
            self.notify_waiters();
        }
        removed
    }

    /// Return whether the pool can admit another connection.
    pub fn has_capacity(&self) -> bool {
        match self.max_connections {
            Some(max) => {
                let current = self.connection_count();
                let reserved = self.reserved_connections.load(Ordering::Relaxed);
                current + reserved < max
            }
            None => true,
        }
    }

    /// Snapshot the tracked connections.
    pub fn get_active_connections(&self) -> HashMap<ConnectionId, ConnectionInfo> {
        self.active_connections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    /// Count of connections currently tracked as open.
    pub fn connection_count(&self) -> usize {
        self.active_connections
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len()
    }
}

/// Statistics for individual TCP connections
#[derive(Debug, Clone)]
pub struct ConnectionStats {
    /// Bytes read on the connection.
    pub bytes_read: u64,
    /// Bytes written on the connection.
    pub bytes_written: u64,
    /// Completed read operations.
    pub read_ops: u64,
    /// Completed write operations.
    pub write_ops: u64,
}

/// Statistics for UDP socket operations
#[derive(Debug, Default)]
pub struct UdpStats {
    /// Datagrams sent.
    pub packets_sent: AtomicU64,
    /// Datagrams received.
    pub packets_received: AtomicU64,
    /// Bytes sent.
    pub bytes_sent: AtomicU64,
    /// Bytes received.
    pub bytes_received: AtomicU64,
}

/// Public TCP server statistics
#[derive(Debug, Clone)]
pub struct TcpServerStats {
    /// Connections accepted over the server's lifetime.
    pub total_connections: u64,
    /// Connections currently open.
    pub active_connections: u64,
    /// Bytes received across all connections.
    pub bytes_received: u64,
    /// Bytes sent across all connections.
    pub bytes_sent: u64,
}

/// Public UDP socket statistics  
#[derive(Debug, Clone)]
pub struct UdpSocketStats {
    /// Datagrams sent.
    pub packets_sent: u64,
    /// Datagrams received.
    pub packets_received: u64,
    /// Bytes sent.
    pub bytes_sent: u64,
    /// Bytes received.
    pub bytes_received: u64,
}
