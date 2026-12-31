use super::{
    RemoteTaskEnvelope, RemoteTaskId, encode_prefixed_remote_task_result, execute_remote_task,
};
use crate::{
    Address, NETWORK_IO_TIMEOUT, NetworkTransport, RemoteAddress, Transport, TransportError,
    TransportResult, accept_nonblocking_listener_timeout, connect_network_stream,
    payload::{ServerPayloadRegion, TransportPayload, archive_transport_payload},
    read_network_frame_from_stream, read_network_frame_into,
    safe_channel::{ArchiveView, ArchivedMessage},
    write_network_frame_to_stream, write_prefixed_network_frame,
};
use std::{
    net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpListener, TcpStream},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Duration,
};

/// Environment variable set by routed child-process launchers when the child
/// uses ephemeral port `0`, letting the child dial the parent's already-bound
/// listener directly over one bidirectional TCP stream (zero bind-drop-rebind
/// TOCTOU, zero extra handshake socket, and immediate crash detection).
pub const PROCESS_READY_ADDR_ENV: &str = "MOIRAI_PROCESS_READY_ADDR";

/// Single-request remote task server configuration.
#[derive(Debug, Clone)]
pub struct RemoteTaskServer {
    bind: RemoteAddress,
}

/// Single-request remote task server holding an already-bound listener.
///
/// Created by [`RemoteTaskServer::bind`] so callers can inspect the resolved
/// [`Self::local_address`] and publish it before serving with
/// [`Self::serve_one`], eliminating bind-drop-rebind port races by construction.
pub struct BoundRemoteTaskServer {
    listener: crate::NetworkListener,
    local_address: RemoteAddress,
}

impl BoundRemoteTaskServer {
    /// Return the bound server address, including any OS-assigned ephemeral port.
    #[must_use]
    pub fn local_address(&self) -> &RemoteAddress {
        &self.local_address
    }

    /// Receive, execute, and return one remote task from the bound listener.
    pub fn serve_one(self) -> TransportResult<RemoteTaskId> {
        RemoteTaskServer::serve_listener(self.listener)
    }

    /// Accept one persistent bidirectional TCP session and execute up to
    /// `limit` sequential requests over that stream, reusing framing buffers.
    ///
    /// Exits cleanly with the processed counts if the client closes the
    /// connection on a frame boundary before reaching `limit`.
    pub fn serve_session(
        self,
        limit: RemoteTaskRequestLimit,
    ) -> TransportResult<RemoteTaskServerStats> {
        if limit.get() == 0 {
            return Ok(RemoteTaskServerStats::new(0, 0));
        }
        let mut stream = self.listener.accept_stream()?;
        serve_persistent_stream(&mut stream, limit)
    }
}

impl RemoteTaskServer {
    /// Construct a remote task server bound to `bind`.
    pub fn new(bind: RemoteAddress) -> Self {
        Self { bind }
    }

    /// Bind the listening socket and return a type-state handle carrying the
    /// live listener and resolved [`BoundRemoteTaskServer::local_address`].
    pub fn bind(&self) -> TransportResult<BoundRemoteTaskServer> {
        let listener = NetworkTransport {}.listen(&self.bind)?;
        let port = listener.local_port()?;
        let local_address = RemoteAddress {
            host: self.bind.host.clone(),
            port,
            service: self.bind.service.clone(),
        };
        Ok(BoundRemoteTaskServer {
            listener,
            local_address,
        })
    }

    /// Receive, execute, and return one remote task.
    ///
    /// When `bind.port == 0` and [`PROCESS_READY_ADDR_ENV`] is set by a routed
    /// process launcher, the child dials the parent's already-bound listener
    /// directly and serves the request/response over that single bidirectional
    /// TCP stream — eliminating both bind-drop-rebind port races and a second
    /// handshake connection.
    pub fn serve_one(&self) -> TransportResult<RemoteTaskId> {
        if self.bind.port == 0
            && let Some(mut stream) = connect_ready_parent_stream(&self.bind.service)?
        {
            let bytes = read_network_frame_from_stream(&mut stream)?;
            return execute_and_reply(bytes, stream);
        }
        self.bind()?.serve_one()
    }

    /// Bind and serve one persistent bidirectional TCP session for up to
    /// `limit` sequential requests.
    pub fn serve_session(
        &self,
        limit: RemoteTaskRequestLimit,
    ) -> TransportResult<RemoteTaskServerStats> {
        if limit.get() == 0 {
            return Ok(RemoteTaskServerStats::new(0, 0));
        }
        if self.bind.port == 0
            && let Some(mut stream) = connect_ready_parent_stream(&self.bind.service)?
        {
            return serve_persistent_stream(&mut stream, limit);
        }
        self.bind()?.serve_session(limit)
    }

    /// Receive, execute, and return one remote task from an already-bound listener.
    pub fn serve_listener(listener: crate::NetworkListener) -> TransportResult<RemoteTaskId> {
        let mut stream = listener.accept_stream()?;
        let bytes = read_network_frame_from_stream(&mut stream)?;
        execute_and_reply(bytes, stream)
    }
}

fn connect_ready_parent_stream(service: &str) -> TransportResult<Option<TcpStream>> {
    let Ok(ready_addr) = std::env::var(PROCESS_READY_ADDR_ENV) else {
        return Ok(None);
    };
    let addr = ready_addr
        .parse::<SocketAddr>()
        .map_err(|_| TransportError::Closed)?;
    let parent = RemoteAddress {
        host: addr.ip().to_string(),
        port: addr.port(),
        service: service.to_owned(),
    };
    connect_network_stream(&parent).map(Some)
}

/// Bounded request queue capacity for a remote task server.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteTaskQueueCapacity(usize);

impl RemoteTaskQueueCapacity {
    /// Construct a non-zero queue capacity.
    pub const fn new(capacity: usize) -> Self {
        Self(if capacity == 0 { 1 } else { capacity })
    }

    /// Return the normalized queue capacity.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Worker count for a bounded remote task server.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteTaskWorkerCount(usize);

impl RemoteTaskWorkerCount {
    /// Construct a non-zero worker count.
    pub const fn new(workers: usize) -> Self {
        Self(if workers == 0 { 1 } else { workers })
    }

    /// Return the normalized worker count.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Request limit for one bounded server run.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteTaskRequestLimit(usize);

impl RemoteTaskRequestLimit {
    /// Construct a request limit.
    pub const fn new(requests: usize) -> Self {
        Self(requests)
    }

    /// Return the request limit.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Bounded remote task server run summary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteTaskServerStats {
    /// Accepted requests.
    pub accepted: usize,
    /// Completed requests.
    pub completed: usize,
}

impl RemoteTaskServerStats {
    /// A run summary from its two counts.
    ///
    /// ```
    /// use moirai_transport::remote_task::RemoteTaskServerStats;
    ///
    /// let stats = RemoteTaskServerStats::new(4, 3);
    /// assert_eq!(stats.accepted(), 4);
    /// assert_eq!(stats.completed(), 3);
    /// ```
    #[must_use]
    pub const fn new(accepted: usize, completed: usize) -> Self {
        Self {
            accepted,
            completed,
        }
    }

    /// Accepted requests.
    #[must_use]
    pub const fn accepted(&self) -> usize {
        self.accepted
    }

    /// Completed requests.
    #[must_use]
    pub const fn completed(&self) -> usize {
        self.completed
    }
}

/// Remote task server with persistent listener ownership and bounded request buffering.
#[derive(Debug, Clone)]
pub struct BoundedRemoteTaskServer {
    bind: RemoteAddress,
    queue_capacity: RemoteTaskQueueCapacity,
    worker_count: RemoteTaskWorkerCount,
}

/// Bounded remote task server holding an already-bound TCP listener.
///
/// Created by [`BoundedRemoteTaskServer::bind`] so callers can publish
/// [`Self::local_address`] before serving requests with [`Self::serve`].
pub struct BoundBoundedRemoteTaskServer {
    listener: TcpListener,
    server: BoundedRemoteTaskServer,
}

impl BoundBoundedRemoteTaskServer {
    /// Return the bound server address, including any OS-assigned ephemeral port.
    #[must_use]
    pub fn local_address(&self) -> &RemoteAddress {
        &self.server.bind
    }

    /// Serve a bounded number of requests from the bound listener.
    pub fn serve(self, limit: RemoteTaskRequestLimit) -> TransportResult<RemoteTaskServerStats> {
        self.server.serve_listener(self.listener, limit)
    }

    /// Serve up to `limit` total requests across persistent keep-alive
    /// bidirectional TCP sessions using this server's bounded connection queue
    /// and bounded worker pool.
    ///
    /// Each accepted connection stays pinned to a worker while the client
    /// streams frames over it, reusing per-worker framing buffers and encoding
    /// inline `EchoBytes`/`SumU64` replies with zero intermediate allocations
    /// and zero per-RPC `TIME_WAIT` churn. Clean client EOF on a frame
    /// boundary releases the worker immediately to accept the next queued
    /// session. Once `limit` total requests are claimed, idle keep-alive
    /// readers and the accept loop wake and shut down deterministically without
    /// interrupting in-flight replies.
    pub fn serve_sessions(
        self,
        limit: RemoteTaskRequestLimit,
    ) -> TransportResult<RemoteTaskServerStats> {
        self.server.serve_sessions_listener(self.listener, limit)
    }
}

impl BoundedRemoteTaskServer {
    /// Construct a bounded remote task server.
    pub fn new(
        bind: RemoteAddress,
        queue_capacity: RemoteTaskQueueCapacity,
        worker_count: RemoteTaskWorkerCount,
    ) -> Self {
        Self {
            bind,
            queue_capacity,
            worker_count,
        }
    }

    /// Bind the listening socket and return a type-state handle carrying the
    /// live listener and resolved [`BoundBoundedRemoteTaskServer::local_address`].
    pub fn bind(&self) -> TransportResult<BoundBoundedRemoteTaskServer> {
        let listener = if let Ok(ip) = self.bind.host.parse::<IpAddr>() {
            TcpListener::bind(SocketAddr::new(ip, self.bind.port))
        } else {
            TcpListener::bind(remote_socket(&self.bind))
        }
        .map_err(|_| TransportError::Closed)?;
        let port = listener
            .local_addr()
            .map_err(|_| TransportError::Closed)?
            .port();
        let local_address = RemoteAddress {
            host: self.bind.host.clone(),
            port,
            service: self.bind.service.clone(),
        };
        Ok(BoundBoundedRemoteTaskServer {
            listener,
            server: Self::new(local_address, self.queue_capacity, self.worker_count),
        })
    }

    /// Serve a bounded number of requests using one listener and one bounded queue.
    pub fn serve(&self, limit: RemoteTaskRequestLimit) -> TransportResult<RemoteTaskServerStats> {
        self.bind()?.serve(limit)
    }

    /// Bind and serve up to `limit` total requests across persistent
    /// keep-alive bidirectional TCP sessions using this server's bounded
    /// connection queue and bounded worker pool.
    pub fn serve_sessions(
        &self,
        limit: RemoteTaskRequestLimit,
    ) -> TransportResult<RemoteTaskServerStats> {
        if limit.get() == 0 {
            return Ok(RemoteTaskServerStats::new(0, 0));
        }
        self.bind()?.serve_sessions(limit)
    }

    /// Serve up to `limit` total requests across persistent keep-alive
    /// bidirectional TCP sessions from an already-bound TCP listener.
    pub fn serve_sessions_listener(
        &self,
        listener: TcpListener,
        limit: RemoteTaskRequestLimit,
    ) -> TransportResult<RemoteTaskServerStats> {
        if limit.get() == 0 {
            return Ok(RemoteTaskServerStats::new(0, 0));
        }
        listener
            .set_nonblocking(true)
            .map_err(|_| TransportError::Closed)?;
        let wake_addr = listener.local_addr().ok().map(loopback_wake_address);
        let worker_count = self.worker_count.get();
        let slots = (0..worker_count)
            .map(|_| SessionSlot {
                state: AtomicU8::new(SLOT_IDLE),
                stream: Mutex::new(None),
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let pool = Arc::new(SessionPoolState {
            live_workers: AtomicUsize::new(worker_count),
            accepting: AtomicBool::new(true),
            workers_exhausted: AtomicBool::new(false),
            shutting_down: AtomicBool::new(false),
            remaining_budget: AtomicUsize::new(limit.get()),
            accepted: AtomicUsize::new(0),
            wake_addr,
            slots,
        });

        let (sender, receiver) = mpsc::sync_channel::<TcpStream>(self.queue_capacity.get());
        let queue = Arc::new(Mutex::new(receiver));
        let mut workers = Vec::with_capacity(worker_count);

        for slot_index in 0..worker_count {
            let receiver = SessionWorkerReceiver {
                slot_index,
                queue: Arc::clone(&queue),
                pool: Arc::clone(&pool),
            };
            workers.push(thread::spawn(move || remote_task_session_worker(receiver)));
        }
        // Drop the accept-loop clone immediately so worker exhaustion or
        // limit-reached shutdown disconnects the channel and unblocks any
        // `sender.send` waiting on a saturated connection queue.
        drop(queue);

        let mut accept_error = None;
        {
            let _accept_guard = SessionAcceptLoopGuard(&pool);
            loop {
                if pool.workers_exhausted.load(Ordering::Acquire) {
                    accept_error = Some(TransportError::Closed);
                    break;
                }
                if pool.shutting_down.load(Ordering::Acquire) {
                    break;
                }
                let stream =
                    match accept_nonblocking_listener_timeout(&listener, NETWORK_IO_TIMEOUT) {
                        Ok(stream) => stream,
                        Err(err) => {
                            if pool.shutting_down.load(Ordering::Acquire)
                                && !pool.workers_exhausted.load(Ordering::Acquire)
                            {
                                break;
                            }
                            accept_error = Some(err);
                            break;
                        }
                    };
                if pool.workers_exhausted.load(Ordering::Acquire) {
                    drop(stream);
                    accept_error = Some(TransportError::Closed);
                    break;
                }
                if pool.shutting_down.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                if let Err(err) = sender.send(stream) {
                    drop(err);
                    if !pool.shutting_down.load(Ordering::Acquire)
                        || pool.workers_exhausted.load(Ordering::Acquire)
                    {
                        accept_error = Some(TransportError::Closed);
                    }
                    break;
                }
            }
        }
        // Drop listener and sender first so idle workers in `queue.recv()` wake
        // with `Disconnected`, and wake any worker parked in `SLOT_READING` if
        // the accept loop exited on an error.
        drop(listener);
        drop(sender);
        if accept_error.is_some() {
            pool.trigger_shutdown(None);
        }

        let mut completed = 0usize;
        let mut worker_error = None;
        for worker in workers {
            match worker.join() {
                Ok(Ok(count)) => completed += count,
                Ok(Err(err)) => {
                    if worker_error.is_none() {
                        worker_error = Some(err);
                    }
                }
                Err(_) => {
                    if worker_error.is_none() {
                        worker_error = Some(TransportError::Closed);
                    }
                }
            }
        }

        if let Some(err) = accept_error {
            return Err(err);
        }
        if let Some(err) = worker_error {
            return Err(err);
        }

        let accepted = pool.accepted.load(Ordering::Acquire);
        Ok(RemoteTaskServerStats::new(accepted, completed))
    }

    /// Serve a bounded number of requests from an already-bound TCP listener.
    ///
    /// Separating binding from serving lets callers bind an ephemeral port
    /// (`127.0.0.1:0`) and publish the actual address before starting the
    /// server thread, avoiding port-reuse races and connect-retry timeouts.
    pub fn serve_listener(
        &self,
        listener: TcpListener,
        limit: RemoteTaskRequestLimit,
    ) -> TransportResult<RemoteTaskServerStats> {
        listener
            .set_nonblocking(true)
            .map_err(|_| TransportError::Closed)?;
        let wake_addr = listener.local_addr().ok().map(loopback_wake_address);
        let worker_count = self.worker_count.get();
        let pool = Arc::new(WorkerPoolState {
            live_workers: AtomicUsize::new(worker_count),
            accepting: AtomicBool::new(true),
            workers_exhausted: AtomicBool::new(false),
            wake_addr,
        });

        let (sender, receiver) = mpsc::sync_channel(self.queue_capacity.get());
        let queue = Arc::new(Mutex::new(receiver));
        let mut workers = Vec::with_capacity(worker_count);

        for _ in 0..worker_count {
            let receiver = WorkerReceiver {
                queue: Arc::clone(&queue),
                pool: Arc::clone(&pool),
            };
            workers.push(thread::spawn(move || remote_task_worker(receiver)));
        }
        // Release the accept-loop clone immediately so that if every worker exits
        // or panics, the channel disconnects at once: queued `(bytes, stream)`
        // entries drop (delivering TCP EOF to waiting clients) and `sender.send`
        // fails instead of blocking forever on a full queue with zero consumers.
        drop(queue);

        let mut accepted = 0usize;
        let mut accept_error = None;
        {
            let _accept_guard = AcceptLoopGuard(&pool);
            for _ in 0..limit.get() {
                if pool.workers_exhausted.load(Ordering::Acquire) {
                    accept_error = Some(TransportError::Closed);
                    break;
                }
                let mut stream =
                    match accept_nonblocking_listener_timeout(&listener, NETWORK_IO_TIMEOUT) {
                        Ok(stream) => stream,
                        Err(err) => {
                            accept_error = Some(err);
                            break;
                        }
                    };
                if pool.workers_exhausted.load(Ordering::Acquire) {
                    drop(stream);
                    accept_error = Some(TransportError::Closed);
                    break;
                }
                let bytes = match read_network_frame_from_stream(&mut stream) {
                    Ok(bytes) => bytes,
                    Err(err) => {
                        accept_error = Some(err);
                        break;
                    }
                };
                if let Err(err) = sender.send((bytes, stream)) {
                    drop(err);
                    accept_error = Some(TransportError::Closed);
                    break;
                }
                accepted += 1;
            }
        }
        // Drop the listener and sender before joining workers: the accept loop
        // has stopped (`accepting == false`), so normal worker exit performs no
        // wakeup connect, and closing the listener ensures any racing wakeup
        // gets immediate `ECONNREFUSED`.
        drop(listener);
        drop(sender);

        let mut completed = 0usize;
        let mut worker_error = None;
        for worker in workers {
            match worker.join() {
                Ok(Ok(count)) => completed += count,
                Ok(Err(err)) => {
                    if worker_error.is_none() {
                        worker_error = Some(err);
                    }
                }
                Err(_) => {
                    if worker_error.is_none() {
                        worker_error = Some(TransportError::Closed);
                    }
                }
            }
        }

        if let Some(err) = accept_error {
            return Err(err);
        }
        if let Some(err) = worker_error {
            return Err(err);
        }

        Ok(RemoteTaskServerStats::new(accepted, completed))
    }
}

type QueuedRemoteTask = (Vec<u8>, TcpStream);

struct WorkerPoolState {
    live_workers: AtomicUsize,
    accepting: AtomicBool,
    workers_exhausted: AtomicBool,
    wake_addr: Option<SocketAddr>,
}

struct WorkerReceiver {
    queue: Arc<Mutex<mpsc::Receiver<QueuedRemoteTask>>>,
    pool: Arc<WorkerPoolState>,
}

struct AcceptLoopGuard<'a>(&'a WorkerPoolState);

impl Drop for AcceptLoopGuard<'_> {
    fn drop(&mut self) {
        self.0.accepting.store(false, Ordering::SeqCst);
    }
}

struct WorkerExitGuard<'a>(&'a WorkerPoolState);

impl Drop for WorkerExitGuard<'_> {
    fn drop(&mut self) {
        if self.0.live_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.workers_exhausted.store(true, Ordering::SeqCst);
            if self.0.accepting.load(Ordering::SeqCst)
                && let Some(addr) = self.0.wake_addr
            {
                // Wake a blocked `accept` in the accept loop immediately rather
                // than waiting out `NETWORK_IO_TIMEOUT` when 0 workers remain.
                let _ = TcpStream::connect_timeout(&addr, Duration::from_millis(50));
            }
        }
    }
}

fn loopback_wake_address(addr: SocketAddr) -> SocketAddr {
    match addr.ip() {
        IpAddr::V4(ip) if ip.is_unspecified() => {
            SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), addr.port())
        }
        IpAddr::V6(ip) if ip.is_unspecified() => {
            SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), addr.port())
        }
        _ => addr,
    }
}

fn remote_task_worker(receiver: WorkerReceiver) -> TransportResult<usize> {
    let WorkerReceiver { queue, pool } = receiver;
    // Drop `queue` before `_exit_guard` so the bounded `sync_channel`
    // disconnects before the last worker wakes the accept loop.
    let _exit_guard = WorkerExitGuard(&pool);
    let queue = queue;
    let mut completed = 0usize;
    loop {
        let next = {
            let queue = queue.lock().map_err(|_| TransportError::Closed)?;
            queue.recv()
        };
        let Ok((bytes, stream)) = next else {
            break;
        };
        let _task_id = execute_and_reply(bytes, stream)?;
        completed += 1;
    }
    Ok(completed)
}

const SLOT_IDLE: u8 = 0;
const SLOT_READING: u8 = 1;
const SLOT_CLAIMING: u8 = 2;
const SLOT_EXECUTING: u8 = 3;

struct SessionWakeHandle {
    stream: TcpStream,
    #[cfg(windows)]
    worker_socket: std::os::windows::io::RawSocket,
}

impl SessionWakeHandle {
    fn new(worker_stream: &TcpStream) -> TransportResult<Self> {
        let stream = worker_stream
            .try_clone()
            .map_err(|_| TransportError::Closed)?;
        #[cfg(windows)]
        let worker_socket = std::os::windows::io::AsRawSocket::as_raw_socket(worker_stream);
        Ok(Self {
            stream,
            #[cfg(windows)]
            worker_socket,
        })
    }

    fn wake_reader(&self) {
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
        #[cfg(windows)]
        {
            const SD_BOTH: i32 = 2;
            // SAFETY: `shutdown` is a standard Winsock2 API in `ws2_32` taking a
            // live `SOCKET` handle and shutdown mode (`SD_BOTH = 2`).
            #[link(name = "ws2_32")]
            unsafe extern "system" {
                fn shutdown(s: usize, how: i32) -> i32;
            }
            // SAFETY: `CancelIoEx` is a standard Win32 API in `kernel32` taking
            // an open file/socket `HANDLE` and an optional `OVERLAPPED` pointer.
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn CancelIoEx(
                    file: *mut core::ffi::c_void,
                    overlapped: *mut core::ffi::c_void,
                ) -> i32;
            }
            // SAFETY: caller holds `SessionSlot::stream`, and `ActiveSessionSlotGuard`
            // clears the slot under that same mutex before the worker's `TcpStream`
            // drops, so `worker_socket` is guaranteed to remain an open `SOCKET`
            // for the entire call. Calling `shutdown` marks `SD_BOTH` on the
            // worker's handle (unblocking any subsequent `recv`), and `CancelIoEx`
            // immediately cancels any synchronous `recv` already blocked on it
            // (Winsock2 `shutdown` alone does not wake an in-flight `recv`).
            unsafe {
                let _ = shutdown(self.worker_socket as usize, SD_BOTH);
                let _ = CancelIoEx(
                    self.worker_socket as *mut core::ffi::c_void,
                    core::ptr::null_mut(),
                );
            }
        }
    }
}

struct SessionSlot {
    state: AtomicU8,
    stream: Mutex<Option<SessionWakeHandle>>,
}

struct SessionPoolState {
    live_workers: AtomicUsize,
    accepting: AtomicBool,
    workers_exhausted: AtomicBool,
    shutting_down: AtomicBool,
    remaining_budget: AtomicUsize,
    accepted: AtomicUsize,
    wake_addr: Option<SocketAddr>,
    slots: Box<[SessionSlot]>,
}

impl SessionPoolState {
    fn try_claim_ticket(&self) -> Option<usize> {
        let mut current = self.remaining_budget.load(Ordering::Acquire);
        while current > 0 {
            match self.remaining_budget.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(prev) => return Some(prev),
                Err(actual) => current = actual,
            }
        }
        None
    }

    fn trigger_shutdown(&self, caller_slot: Option<usize>) {
        let first_shutdown = !self.shutting_down.swap(true, Ordering::SeqCst);
        if first_shutdown
            && self.accepting.load(Ordering::SeqCst)
            && let Some(addr) = self.wake_addr
        {
            let _ = TcpStream::connect_timeout(&addr, Duration::from_millis(50));
        }
        for (idx, slot) in self.slots.iter().enumerate() {
            if caller_slot == Some(idx) {
                continue;
            }
            loop {
                match slot.state.load(Ordering::SeqCst) {
                    SLOT_READING => {
                        let handle = crate::lock_mutex(&slot.stream);
                        if slot.state.load(Ordering::SeqCst) == SLOT_READING
                            && let Some(ref wake_handle) = *handle
                        {
                            wake_handle.wake_reader();
                        }
                        break;
                    }
                    SLOT_CLAIMING => core::hint::spin_loop(),
                    _ => break,
                }
            }
        }
    }
}

struct SessionWorkerReceiver {
    slot_index: usize,
    queue: Arc<Mutex<mpsc::Receiver<TcpStream>>>,
    pool: Arc<SessionPoolState>,
}

struct SessionAcceptLoopGuard<'a>(&'a SessionPoolState);

impl Drop for SessionAcceptLoopGuard<'_> {
    fn drop(&mut self) {
        self.0.accepting.store(false, Ordering::SeqCst);
    }
}

struct SessionWorkerExitGuard<'a> {
    pool: &'a SessionPoolState,
    slot_index: usize,
    completed_ok: bool,
}

impl Drop for SessionWorkerExitGuard<'_> {
    fn drop(&mut self) {
        let was_last = self.pool.live_workers.fetch_sub(1, Ordering::AcqRel) == 1;
        if !self.completed_ok {
            // Any worker error or panic guarantees `serve_sessions_listener`
            // will return `Err(worker_error)`. Trigger shutdown immediately so
            // sibling workers parked in `SLOT_READING` / `queue.recv()` and the
            // accept loop unwind right away (without interrupting in-flight
            // `SLOT_EXECUTING` replies or masking `worker_error` as
            // `workers_exhausted`), even if this worker failed after claiming
            // `prev_budget == 1`.
            self.pool.trigger_shutdown(Some(self.slot_index));
        } else if was_last && !self.pool.shutting_down.load(Ordering::SeqCst) {
            self.pool.workers_exhausted.store(true, Ordering::SeqCst);
            self.pool.trigger_shutdown(Some(self.slot_index));
        }
    }
}

struct ActiveSessionSlotGuard<'a>(&'a SessionSlot);

impl Drop for ActiveSessionSlotGuard<'_> {
    fn drop(&mut self) {
        self.0.state.store(SLOT_IDLE, Ordering::Release);
        *crate::lock_mutex(&self.0.stream) = None;
    }
}

fn remote_task_session_worker(receiver: SessionWorkerReceiver) -> TransportResult<usize> {
    let SessionWorkerReceiver {
        slot_index,
        queue,
        pool,
    } = receiver;
    // Drop `queue` before `exit_guard` so the bounded `sync_channel`
    // disconnects before the last worker wakes the accept loop.
    let mut exit_guard = SessionWorkerExitGuard {
        pool: &pool,
        slot_index,
        completed_ok: false,
    };
    let queue = queue;
    let slot = &pool.slots[slot_index];
    let mut rx_buf = Vec::with_capacity(128);
    let mut tx_buf = Vec::with_capacity(128);
    let mut completed = 0usize;

    'worker: loop {
        if pool.shutting_down.load(Ordering::Acquire) {
            break;
        }
        let next = {
            let queue = queue.lock().map_err(|_| TransportError::Closed)?;
            if pool.shutting_down.load(Ordering::Acquire) {
                break;
            }
            queue.recv()
        };
        let Ok(mut stream) = next else {
            break;
        };
        if pool.shutting_down.load(Ordering::Acquire) {
            drop(stream);
            break;
        }

        // Register a cloned handle once per accepted connection so another
        // worker reaching `limit` can unblock this worker immediately if it is
        // parked waiting for a frame header (`SLOT_READING`), without per-frame
        // syscalls or timers.
        let wake_handle = SessionWakeHandle::new(&stream)?;
        *crate::lock_mutex(&slot.stream) = Some(wake_handle);
        let _slot_guard = ActiveSessionSlotGuard(slot);

        loop {
            slot.state.store(SLOT_READING, Ordering::SeqCst);
            if pool.shutting_down.load(Ordering::SeqCst) {
                break 'worker;
            }
            match read_network_frame_into(&mut stream, &mut rx_buf) {
                Ok(true) => {}
                Ok(false) => break,
                Err(err) => {
                    if pool.shutting_down.load(Ordering::Acquire) {
                        break 'worker;
                    }
                    return Err(err);
                }
            }

            slot.state.store(SLOT_CLAIMING, Ordering::SeqCst);
            if pool.shutting_down.load(Ordering::SeqCst) {
                break 'worker;
            }
            let Some(prev_budget) = pool.try_claim_ticket() else {
                // Budget is exhausted; no further tickets can ever be claimed.
                break 'worker;
            };
            slot.state.store(SLOT_EXECUTING, Ordering::Release);
            pool.accepted.fetch_add(1, Ordering::Relaxed);

            let request = RemoteTaskEnvelope::view_archive(&rx_buf)?;
            if request.reply_to.port == 0 {
                encode_prefixed_remote_task_result(&request, &mut tx_buf)?;
                write_prefixed_network_frame(&mut stream, &mut tx_buf)?;
            } else {
                let result = execute_remote_task(&request);
                let payload = archive_transport_payload::<ServerPayloadRegion, _>(&result)?;
                NetworkTransport {}
                    .send(&Address::Remote(request.reply_to), payload.into_bytes())?;
            }
            completed += 1;

            if prev_budget == 1 {
                slot.state.store(SLOT_IDLE, Ordering::Release);
                pool.trigger_shutdown(Some(slot_index));
                break 'worker;
            }
        }
    }

    exit_guard.completed_ok = true;
    Ok(completed)
}

fn serve_persistent_stream(
    stream: &mut TcpStream,
    limit: RemoteTaskRequestLimit,
) -> TransportResult<RemoteTaskServerStats> {
    let mut rx_buf = Vec::with_capacity(128);
    let mut tx_buf = Vec::with_capacity(128);
    let mut accepted = 0usize;
    let mut completed = 0usize;

    for _ in 0..limit.get() {
        if !read_network_frame_into(stream, &mut rx_buf)? {
            break;
        }
        accepted += 1;
        let request = RemoteTaskEnvelope::view_archive(&rx_buf)?;
        if request.reply_to.port == 0 {
            encode_prefixed_remote_task_result(&request, &mut tx_buf)?;
            write_prefixed_network_frame(stream, &mut tx_buf)?;
        } else {
            let result = execute_remote_task(&request);
            let payload = archive_transport_payload::<ServerPayloadRegion, _>(&result)?;
            NetworkTransport {}.send(&Address::Remote(request.reply_to), payload.into_bytes())?;
        }
        completed += 1;
    }

    Ok(RemoteTaskServerStats::new(accepted, completed))
}

fn execute_and_reply(bytes: Vec<u8>, mut stream: TcpStream) -> TransportResult<RemoteTaskId> {
    let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(bytes);
    let message = ArchivedMessage::<RemoteTaskEnvelope>::from_bytes(payload.into_bytes());
    let request = message.get()?;
    let result = execute_remote_task(&request);
    let task_id = result.task_id;

    let payload = archive_transport_payload::<ServerPayloadRegion, _>(&result)?;
    if request.reply_to.port == 0 {
        write_network_frame_to_stream(&mut stream, &payload.into_bytes())?;
    } else {
        drop(stream);
        NetworkTransport {}.send(&Address::Remote(request.reply_to), payload.into_bytes())?;
    }
    Ok(task_id)
}

fn remote_socket(address: &RemoteAddress) -> String {
    format!("{}:{}", address.host, address.port)
}

#[cfg(test)]
mod wake_tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::Barrier;
    use std::time::Instant;

    fn connected_timeout_pair() -> (TcpStream, TcpStream) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("loopback listener bind");
        let addr = listener.local_addr().expect("listener local_addr");
        let client = TcpStream::connect(addr).expect("loopback connect");
        let (server, _) = listener.accept().expect("loopback accept");
        server
            .set_read_timeout(Some(Duration::from_secs(30)))
            .expect("set read timeout");
        (server, client)
    }

    #[test]
    fn session_wake_handle_unblocks_read_started_after_wake() {
        let (mut server, _idle_client) = connected_timeout_pair();
        let wake_handle = SessionWakeHandle::new(&server).expect("wake handle");

        // Simulates the preemption window where `trigger_shutdown` invokes
        // `wake_reader()` after the worker sets `SLOT_READING` and reads
        // `shutting_down == false`, but before the worker enters `recv()`.
        wake_handle.wake_reader();

        let mut buf = Vec::new();
        let started = Instant::now();
        let outcome = read_network_frame_into(&mut server, &mut buf);
        let elapsed = started.elapsed();

        assert!(
            matches!(outcome, Ok(false) | Err(TransportError::Closed)),
            "expected immediate EOF or Closed after pre-read wake, got {outcome:?}"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "read after wake_reader blocked for {elapsed:?}"
        );
    }

    #[test]
    fn session_wake_handle_unblocks_inflight_blocked_read() {
        let (mut server, _idle_client) = connected_timeout_pair();
        let wake_handle = SessionWakeHandle::new(&server).expect("wake handle");
        let entered = Arc::new(Barrier::new(2));
        let entered_worker = Arc::clone(&entered);

        let reader = std::thread::spawn(move || {
            let mut buf = Vec::new();
            entered_worker.wait();
            let started = Instant::now();
            let outcome = read_network_frame_into(&mut server, &mut buf);
            (outcome, started.elapsed())
        });

        entered.wait();
        // Give the reader thread time to enter the blocking kernel `recv()`.
        std::thread::sleep(Duration::from_millis(50));
        wake_handle.wake_reader();

        let (outcome, elapsed) = reader.join().expect("reader thread must not panic");
        assert!(
            matches!(outcome, Ok(false) | Err(TransportError::Closed)),
            "expected EOF or Closed when waking blocked reader, got {outcome:?}"
        );
        assert!(
            elapsed < Duration::from_secs(1),
            "in-flight blocked read waited {elapsed:?} after wake_reader"
        );
    }
}
