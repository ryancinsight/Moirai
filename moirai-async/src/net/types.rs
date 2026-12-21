//! Network configuration and statistics types.

use std::collections::HashMap;
use std::future::poll_fn;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};
use std::task::{Poll, Waker};
use std::time::{Duration, Instant};

use moirai_core::bytes::{ByteSize, ByteSizeError, byte_count_u64, try_byte_size};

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

impl TcpServerConfig {
    /// Set the maximum number of concurrent connections, or `None` for no
    /// bound.
    ///
    /// ```
    /// use moirai_async::TcpServerConfig;
    /// use std::time::Duration;
    ///
    /// let config = TcpServerConfig::default()
    ///     .with_max_connections(Some(64))
    ///     .with_nodelay(false)
    ///     .with_keep_alive(None)
    ///     .with_timeout(Some(Duration::from_secs(5)));
    ///
    /// assert_eq!(config.max_connections(), Some(64));
    /// assert!(!config.nodelay());
    /// assert_eq!(config.keep_alive(), None);
    /// assert_eq!(config.timeout(), Some(Duration::from_secs(5)));
    /// ```
    #[must_use]
    pub const fn with_max_connections(mut self, max_connections: Option<usize>) -> Self {
        self.max_connections = max_connections;
        self
    }

    /// Set `TCP_NODELAY` for every accepted stream.
    #[must_use]
    pub const fn with_nodelay(mut self, nodelay: bool) -> Self {
        self.nodelay = nodelay;
        self
    }

    /// Set the TCP keep-alive duration (configuration-only today; see the
    /// field docs).
    #[must_use]
    pub const fn with_keep_alive(mut self, keep_alive: Option<Duration>) -> Self {
        self.keep_alive = keep_alive;
        self
    }

    /// Set the connection timeout (configuration-only today; see the field
    /// docs).
    #[must_use]
    pub const fn with_timeout(mut self, timeout: Option<Duration>) -> Self {
        self.timeout = timeout;
        self
    }

    /// Maximum number of concurrent connections, or `None` for no bound.
    #[must_use]
    pub const fn max_connections(&self) -> Option<usize> {
        self.max_connections
    }

    /// Whether `TCP_NODELAY` is set on accepted streams.
    #[must_use]
    pub const fn nodelay(&self) -> bool {
        self.nodelay
    }

    /// Configured TCP keep-alive duration.
    #[must_use]
    pub const fn keep_alive(&self) -> Option<Duration> {
        self.keep_alive
    }

    /// Configured connection timeout.
    #[must_use]
    pub const fn timeout(&self) -> Option<Duration> {
        self.timeout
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

impl ServerStats {
    /// Connections accepted over the server's lifetime.
    ///
    /// ```
    /// use moirai_async::net::ServerStats;
    /// use std::sync::atomic::Ordering;
    ///
    /// let stats = ServerStats::default();
    /// stats.total_connections.fetch_add(2, Ordering::Relaxed);
    /// stats.bytes_sent.fetch_add(512, Ordering::Relaxed);
    /// assert_eq!(stats.total_connections(), 2);
    ///
    /// let snapshot = stats.snapshot();
    /// assert_eq!(snapshot.total_connections(), 2);
    /// assert_eq!(snapshot.active_connections(), 0);
    /// assert_eq!(snapshot.bytes_sent(), 512);
    /// ```
    #[must_use]
    pub fn total_connections(&self) -> u64 {
        self.total_connections.load(Ordering::Relaxed)
    }

    /// Connections currently tracked as open.
    #[must_use]
    pub fn active_connections(&self) -> u64 {
        self.active_connections.load(Ordering::Relaxed)
    }

    /// Bytes received across all connections.
    #[must_use]
    pub fn bytes_received(&self) -> u64 {
        self.bytes_received.load(Ordering::Relaxed)
    }

    /// Bytes sent across all connections.
    #[must_use]
    pub fn bytes_sent(&self) -> u64 {
        self.bytes_sent.load(Ordering::Relaxed)
    }

    /// Data received across all connections, as a typed size.
    ///
    /// ```
    /// use moirai_async::net::ServerStats;
    /// use moirai_core::bytes::byte_size;
    /// use std::sync::atomic::Ordering;
    ///
    /// let stats = ServerStats::default();
    /// stats.bytes_received.fetch_add(512, Ordering::Relaxed);
    /// assert_eq!(stats.data_received(), Ok(byte_size(512)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_received(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_received())
    }

    /// Data sent across all connections, as a typed size.
    ///
    /// ```
    /// use moirai_async::net::ServerStats;
    /// use moirai_core::bytes::byte_size;
    /// use std::sync::atomic::Ordering;
    ///
    /// let stats = ServerStats::default();
    /// stats.bytes_sent.fetch_add(256, Ordering::Relaxed);
    /// assert_eq!(stats.data_sent(), Ok(byte_size(256)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_sent(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_sent())
    }

    /// Read every counter into a [`TcpServerStats`] value.
    ///
    /// Each counter is read once with `Relaxed` ordering, so the snapshot is
    /// consistent per field, not across fields.
    #[must_use]
    pub fn snapshot(&self) -> TcpServerStats {
        TcpServerStats {
            total_connections: self.total_connections(),
            active_connections: self.active_connections(),
            bytes_received: self.bytes_received(),
            bytes_sent: self.bytes_sent(),
        }
    }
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

impl ConnectionInfo {
    /// Peer address captured at accept or connect time.
    ///
    /// ```
    /// use moirai_async::ConnectionPool;
    ///
    /// let pool = ConnectionPool::new(None);
    /// let peer = "127.0.0.1:8080".parse().expect("socket address");
    /// let id = pool.add_connection(peer);
    /// pool.record_io(id, 10, 20);
    ///
    /// let info = pool.get_active_connections().remove(&id).expect("tracked");
    /// assert_eq!(info.peer_addr(), peer);
    /// assert_eq!(info.bytes_received(), 10);
    /// assert_eq!(info.bytes_sent(), 20);
    /// assert!(info.last_activity() >= info.connected_at());
    /// ```
    #[must_use]
    pub const fn peer_addr(&self) -> std::net::SocketAddr {
        self.peer_addr
    }

    /// Instant the connection entered the pool.
    #[must_use]
    pub const fn connected_at(&self) -> Instant {
        self.connected_at
    }

    /// Bytes received on this connection.
    #[must_use]
    pub const fn bytes_received(&self) -> u64 {
        self.bytes_received
    }

    /// Bytes sent on this connection.
    #[must_use]
    pub const fn bytes_sent(&self) -> u64 {
        self.bytes_sent
    }

    /// Data received on this connection, as a typed size.
    ///
    /// ```
    /// use moirai_async::ConnectionPool;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let pool = ConnectionPool::new(None);
    /// let id = pool.add_connection("127.0.0.1:8080".parse().expect("socket address"));
    /// pool.record_io(id, 10, 20);
    /// let info = pool.get_active_connections().remove(&id).expect("tracked");
    /// assert_eq!(info.data_received(), Ok(byte_size(10)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_received(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_received)
    }

    /// Data sent on this connection, as a typed size.
    ///
    /// ```
    /// use moirai_async::ConnectionPool;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let pool = ConnectionPool::new(None);
    /// let id = pool.add_connection("127.0.0.1:8080".parse().expect("socket address"));
    /// pool.record_io(id, 10, 20);
    /// let info = pool.get_active_connections().remove(&id).expect("tracked");
    /// assert_eq!(info.data_sent(), Ok(byte_size(20)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_sent(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_sent)
    }

    /// Instant of the most recent recorded activity.
    #[must_use]
    pub const fn last_activity(&self) -> Instant {
        self.last_activity
    }
}

#[derive(Debug, Default)]
struct PoolState {
    active: HashMap<ConnectionId, ConnectionInfo>,
    reserved: usize,
}

/// Connection pool for managing active connections
#[derive(Debug)]
pub struct ConnectionPool {
    state: Mutex<PoolState>,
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
            state: Mutex::new(PoolState::default()),
            next_connection_id: AtomicU64::new(0),
            max_connections,
            waiters: Mutex::new(Vec::new()),
            next_waiter_id: AtomicU64::new(0),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_waiters(&self) -> MutexGuard<'_, Vec<(u64, Waker)>> {
        self.waiters.lock().unwrap_or_else(PoisonError::into_inner)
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
        self.lock_waiters().push((id, waker));
        id
    }

    /// Replace the waker for a live registration (the task re-polled).
    fn update_waiter(&self, id: u64, waker: Waker) {
        if let Some(slot) = self
            .lock_waiters()
            .iter_mut()
            .find(|(slot_id, _)| *slot_id == id)
        {
            slot.1 = waker;
        }
    }

    /// Remove a waiter registration (admitted or cancelled).
    fn remove_waiter(&self, id: u64) {
        self.lock_waiters().retain(|(slot_id, _)| *slot_id != id);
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
            .lock_waiters()
            .iter()
            .map(|(_, waker)| waker.clone())
            .collect();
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
        let mut state = self.lock_state();
        if state.active.len() + state.reserved < max {
            state.reserved += 1;
            true
        } else {
            false
        }
    }

    /// Release a slot taken by [`Self::try_reserve`] without admitting a
    /// connection.
    pub fn cancel_reservation(&self) {
        if self.max_connections.is_some() {
            {
                let mut state = self.lock_state();
                state.reserved = state.reserved.saturating_sub(1);
            }
            self.notify_waiters();
        }
    }

    fn insert_connection(&self, state: &mut PoolState, addr: std::net::SocketAddr) -> ConnectionId {
        let id = self.next_connection_id.fetch_add(1, Ordering::Relaxed);
        let now = Instant::now();
        state.active.insert(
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

    /// Register a connection and return its unique id. The id is what the owning
    /// stream stores and later passes to [`Self::remove_connection`].
    pub fn add_connection(&self, addr: std::net::SocketAddr) -> ConnectionId {
        let mut state = self.lock_state();
        self.insert_connection(&mut state, addr)
    }

    /// Convert a successful reservation into a tracked connection atomically,
    /// returning the new connection id so concurrent checks never see a
    /// transient double count.
    pub fn add_connection_reserved(&self, addr: std::net::SocketAddr) -> ConnectionId {
        let mut state = self.lock_state();
        let id = self.insert_connection(&mut state, addr);
        if self.max_connections.is_some() {
            state.reserved = state.reserved.saturating_sub(1);
        }
        id
    }

    /// Record I/O activity on a tracked connection, updating its byte counters
    /// and `last_activity` timestamp. No-op when the connection is no longer
    /// tracked (already removed or never pool-tracked).
    pub fn record_io(&self, id: ConnectionId, bytes_received: u64, bytes_sent: u64) {
        let mut state = self.lock_state();
        if let Some(info) = state.active.get_mut(&id) {
            info.bytes_received += bytes_received;
            info.bytes_sent += bytes_sent;
            info.last_activity = Instant::now();
        }
    }

    /// [`Self::record_io`] with typed sizes.
    ///
    /// ```
    /// use moirai_async::ConnectionPool;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let pool = ConnectionPool::new(None);
    /// let id = pool.add_connection("127.0.0.1:8080".parse().expect("socket address"));
    /// pool.record_data(id, byte_size(64), byte_size(32))?;
    /// let info = pool.get_active_connections().remove(&id).expect("tracked");
    /// assert_eq!(info.bytes_received(), 64);
    /// assert_eq!(info.bytes_sent(), 32);
    /// # Ok::<(), moirai_core::bytes::ByteSizeError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::NotWholeBytes`] when either size is not a
    /// whole number of bytes; nothing is recorded then.
    pub fn record_data(
        &self,
        id: ConnectionId,
        received: ByteSize,
        sent: ByteSize,
    ) -> Result<(), ByteSizeError> {
        self.record_io(id, byte_count_u64(received)?, byte_count_u64(sent)?);
        Ok(())
    }

    /// Remove a tracked connection; returns whether it was present.
    pub fn remove_connection(&self, id: ConnectionId) -> bool {
        let removed = self.lock_state().active.remove(&id).is_some();
        if removed {
            self.notify_waiters();
        }
        removed
    }

    /// Return whether the pool can admit another connection.
    pub fn has_capacity(&self) -> bool {
        match self.max_connections {
            Some(max) => {
                let state = self.lock_state();
                state.active.len() + state.reserved < max
            }
            None => true,
        }
    }

    /// Snapshot the tracked connections.
    pub fn get_active_connections(&self) -> HashMap<ConnectionId, ConnectionInfo> {
        self.lock_state().active.clone()
    }

    /// Count of connections currently tracked as open.
    pub fn connection_count(&self) -> usize {
        self.lock_state().active.len()
    }
}

#[cfg(test)]
mod tests;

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

impl ConnectionStats {
    /// Statistics from their four counters.
    ///
    /// ```
    /// use moirai_async::ConnectionStats;
    ///
    /// let stats = ConnectionStats::new(100, 40, 3, 1);
    /// assert_eq!(stats.bytes_read(), 100);
    /// assert_eq!(stats.bytes_written(), 40);
    /// assert_eq!(stats.read_ops(), 3);
    /// assert_eq!(stats.write_ops(), 1);
    /// ```
    #[must_use]
    pub const fn new(bytes_read: u64, bytes_written: u64, read_ops: u64, write_ops: u64) -> Self {
        Self {
            bytes_read,
            bytes_written,
            read_ops,
            write_ops,
        }
    }

    /// Bytes read on the connection.
    #[must_use]
    pub const fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// Bytes written on the connection.
    #[must_use]
    pub const fn bytes_written(&self) -> u64 {
        self.bytes_written
    }

    /// Statistics from typed read and written sizes and the two operation
    /// counts.
    ///
    /// ```
    /// use moirai_async::ConnectionStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = ConnectionStats::from_data(byte_size(100), byte_size(40), 3, 1)?;
    /// assert_eq!(stats.bytes_read(), 100);
    /// assert_eq!(stats.bytes_written(), 40);
    /// # Ok::<(), moirai_core::bytes::ByteSizeError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::NotWholeBytes`] when either size is not a
    /// whole number of bytes.
    pub fn from_data(
        read: ByteSize,
        written: ByteSize,
        read_ops: u64,
        write_ops: u64,
    ) -> Result<Self, ByteSizeError> {
        Ok(Self::new(
            byte_count_u64(read)?,
            byte_count_u64(written)?,
            read_ops,
            write_ops,
        ))
    }

    /// Data read on the connection, as a typed size.
    ///
    /// ```
    /// use moirai_async::ConnectionStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// assert_eq!(ConnectionStats::new(100, 40, 3, 1).data_read(), Ok(byte_size(100)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_read(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_read)
    }

    /// Data written on the connection, as a typed size.
    ///
    /// ```
    /// use moirai_async::ConnectionStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// assert_eq!(ConnectionStats::new(100, 40, 3, 1).data_written(), Ok(byte_size(40)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_written(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_written)
    }

    /// Completed read operations.
    #[must_use]
    pub const fn read_ops(&self) -> u64 {
        self.read_ops
    }

    /// Completed write operations.
    #[must_use]
    pub const fn write_ops(&self) -> u64 {
        self.write_ops
    }
}

impl UdpStats {
    /// Datagrams sent.
    ///
    /// ```
    /// use moirai_async::net::UdpStats;
    /// use std::sync::atomic::Ordering;
    ///
    /// let stats = UdpStats::default();
    /// stats.packets_sent.fetch_add(1, Ordering::Relaxed);
    /// stats.bytes_sent.fetch_add(64, Ordering::Relaxed);
    /// assert_eq!(stats.packets_sent(), 1);
    ///
    /// let snapshot = stats.snapshot();
    /// assert_eq!(snapshot.packets_sent(), 1);
    /// assert_eq!(snapshot.packets_received(), 0);
    /// assert_eq!(snapshot.bytes_sent(), 64);
    /// assert_eq!(snapshot.bytes_received(), 0);
    /// ```
    #[must_use]
    pub fn packets_sent(&self) -> u64 {
        self.packets_sent.load(Ordering::Relaxed)
    }

    /// Datagrams received.
    #[must_use]
    pub fn packets_received(&self) -> u64 {
        self.packets_received.load(Ordering::Relaxed)
    }

    /// Bytes sent.
    #[must_use]
    pub fn bytes_sent(&self) -> u64 {
        self.bytes_sent.load(Ordering::Relaxed)
    }

    /// Bytes received.
    #[must_use]
    pub fn bytes_received(&self) -> u64 {
        self.bytes_received.load(Ordering::Relaxed)
    }

    /// Data sent, as a typed size.
    ///
    /// ```
    /// use moirai_async::net::UdpStats;
    /// use moirai_core::bytes::byte_size;
    /// use std::sync::atomic::Ordering;
    ///
    /// let stats = UdpStats::default();
    /// stats.bytes_sent.fetch_add(64, Ordering::Relaxed);
    /// assert_eq!(stats.data_sent(), Ok(byte_size(64)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_sent(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_sent())
    }

    /// Data received, as a typed size.
    ///
    /// ```
    /// use moirai_async::net::UdpStats;
    /// use moirai_core::bytes::byte_size;
    /// use std::sync::atomic::Ordering;
    ///
    /// let stats = UdpStats::default();
    /// stats.bytes_received.fetch_add(48, Ordering::Relaxed);
    /// assert_eq!(stats.data_received(), Ok(byte_size(48)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_received(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_received())
    }

    /// Read every counter into a [`UdpSocketStats`] value.
    ///
    /// Each counter is read once with `Relaxed` ordering, so the snapshot is
    /// consistent per field, not across fields.
    #[must_use]
    pub fn snapshot(&self) -> UdpSocketStats {
        UdpSocketStats {
            packets_sent: self.packets_sent(),
            packets_received: self.packets_received(),
            bytes_sent: self.bytes_sent(),
            bytes_received: self.bytes_received(),
        }
    }
}

impl TcpServerStats {
    /// Connections accepted over the server's lifetime.
    #[must_use]
    pub const fn total_connections(&self) -> u64 {
        self.total_connections
    }

    /// Connections open when the snapshot was taken.
    #[must_use]
    pub const fn active_connections(&self) -> u64 {
        self.active_connections
    }

    /// Bytes received across all connections.
    #[must_use]
    pub const fn bytes_received(&self) -> u64 {
        self.bytes_received
    }

    /// Bytes sent across all connections.
    #[must_use]
    pub const fn bytes_sent(&self) -> u64 {
        self.bytes_sent
    }

    /// Data received across all connections, as a typed size.
    ///
    /// ```
    /// use moirai_async::TcpServerStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = TcpServerStats {
    ///     total_connections: 1,
    ///     active_connections: 0,
    ///     bytes_received: 128,
    ///     bytes_sent: 64,
    /// };
    /// assert_eq!(stats.data_received(), Ok(byte_size(128)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_received(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_received)
    }

    /// Data sent across all connections, as a typed size.
    ///
    /// ```
    /// use moirai_async::TcpServerStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = TcpServerStats {
    ///     total_connections: 1,
    ///     active_connections: 0,
    ///     bytes_received: 128,
    ///     bytes_sent: 64,
    /// };
    /// assert_eq!(stats.data_sent(), Ok(byte_size(64)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_sent(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_sent)
    }
}

impl UdpSocketStats {
    /// Datagrams sent.
    #[must_use]
    pub const fn packets_sent(&self) -> u64 {
        self.packets_sent
    }

    /// Datagrams received.
    #[must_use]
    pub const fn packets_received(&self) -> u64 {
        self.packets_received
    }

    /// Bytes sent.
    #[must_use]
    pub const fn bytes_sent(&self) -> u64 {
        self.bytes_sent
    }

    /// Bytes received.
    #[must_use]
    pub const fn bytes_received(&self) -> u64 {
        self.bytes_received
    }

    /// Data sent, as a typed size.
    ///
    /// ```
    /// use moirai_async::UdpSocketStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = UdpSocketStats {
    ///     packets_sent: 2,
    ///     packets_received: 1,
    ///     bytes_sent: 96,
    ///     bytes_received: 48,
    /// };
    /// assert_eq!(stats.data_sent(), Ok(byte_size(96)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_sent(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_sent)
    }

    /// Data received, as a typed size.
    ///
    /// ```
    /// use moirai_async::UdpSocketStats;
    /// use moirai_core::bytes::byte_size;
    ///
    /// let stats = UdpSocketStats {
    ///     packets_sent: 2,
    ///     packets_received: 1,
    ///     bytes_sent: 96,
    ///     bytes_received: 48,
    /// };
    /// assert_eq!(stats.data_received(), Ok(byte_size(48)));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the counter is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    pub fn data_received(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size(self.bytes_received)
    }
}
