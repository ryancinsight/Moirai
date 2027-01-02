use super::{RemoteTaskEnvelope, RemoteTaskId, execute_remote_task};
use crate::{
    Address, NETWORK_IO_TIMEOUT, NetworkTransport, RemoteAddress, Transport, TransportError,
    TransportResult, bind_network_listener,
    payload::{ServerPayloadRegion, TransportPayload, archive_transport_payload},
    read_network_frame_from_listener, read_network_frame_from_stream,
    safe_channel::ArchivedMessage,
};
use std::{
    net::TcpListener,
    sync::{Arc, Mutex, mpsc},
    thread,
};

/// Single-request remote task server.
///
/// `RemoteTaskServer` stores only its address: [`serve_one`](Self::serve_one)
/// binds the listener when it is called, on the calling thread. A client that
/// connects before that bind exists (for example one started right after
/// spawning `serve_one` on another thread) can exhaust its connection attempts
/// and fail with [`TransportError::Closed`]. Use [`RemoteTaskServer::bind`] to
/// own the listener from construction instead; it also supports port `0` and
/// reports the port the operating system assigned.
#[derive(Debug, Clone)]
pub struct RemoteTaskServer {
    bind: RemoteAddress,
}

impl RemoteTaskServer {
    /// Construct a remote task server bound to `bind`.
    ///
    /// The listener is created lazily by [`serve_one`](Self::serve_one); see
    /// [`RemoteTaskServer::bind`] for a server whose listener exists as soon
    /// as it is constructed.
    pub fn new(bind: RemoteAddress) -> Self {
        Self { bind }
    }

    /// Bind a listener at `bind` now and return a server that owns it.
    ///
    /// The listener exists when this returns, so clients may connect at once:
    /// their connection waits in the operating-system backlog until
    /// [`BoundRemoteTaskServer::serve_one`] (or
    /// [`BoundRemoteTaskServer::serve_bounded`]) accepts it. A port of `0`
    /// requests an operating-system-assigned port; read it back from
    /// [`BoundRemoteTaskServer::address`]. The wire format is the same as
    /// [`RemoteTaskServer::serve_one`]'s.
    ///
    /// ```
    /// use moirai_transport::RemoteAddress;
    /// use moirai_transport::remote_task::{
    ///     RemoteTaskClient, RemoteTaskId, RemoteTaskOperation, RemoteTaskOutput, RemoteTaskServer,
    /// };
    ///
    /// # fn main() -> moirai_transport::TransportResult<()> {
    /// let loopback = |port| RemoteAddress {
    ///     host: "127.0.0.1".to_string(),
    ///     port,
    ///     service: "doc-remote-task".to_string(),
    /// };
    /// let server = RemoteTaskServer::bind(loopback(0))?;
    /// let client = RemoteTaskClient::new(server.address().clone(), loopback(0));
    /// let serving = std::thread::spawn(move || server.serve_one());
    ///
    /// let result = client.execute(RemoteTaskId::new(1), RemoteTaskOperation::SumU64(vec![2, 3]))?;
    ///
    /// assert_eq!(serving.join().expect("server thread")?, RemoteTaskId::new(1));
    /// assert_eq!(result.output, RemoteTaskOutput::U64(5));
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Errors
    /// Returns [`TransportError::Closed`] when the address cannot be bound or
    /// the bound socket address cannot be read.
    pub fn bind(bind: RemoteAddress) -> TransportResult<BoundRemoteTaskServer> {
        BoundRemoteTaskServer::bind(bind)
    }

    /// Receive, execute, and return one remote task.
    pub fn serve_one(&self) -> TransportResult<RemoteTaskId> {
        let bytes = NetworkTransport {}.recv(&Address::Remote(self.bind.clone()))?;
        serve_request(bytes)
    }
}

/// Remote task server that owns a listener bound at construction.
///
/// Built by [`RemoteTaskServer::bind`]. The listener stays open for the
/// server's lifetime, so [`serve_one`](Self::serve_one) may be called
/// repeatedly and clients never race the bind.
#[derive(Debug)]
pub struct BoundRemoteTaskServer {
    listener: TcpListener,
    address: RemoteAddress,
}

impl BoundRemoteTaskServer {
    fn bind(bind: RemoteAddress) -> TransportResult<Self> {
        let listener = bind_network_listener(&bind)?;
        let port = listener
            .local_addr()
            .map_err(|_| TransportError::Closed)?
            .port();
        Ok(Self {
            listener,
            address: RemoteAddress { port, ..bind },
        })
    }

    /// The address clients connect to.
    ///
    /// Host and service are the ones passed to [`RemoteTaskServer::bind`];
    /// the port is the one actually bound, so a requested port of `0` reads
    /// back as the operating-system-assigned port.
    #[must_use]
    pub fn address(&self) -> &RemoteAddress {
        &self.address
    }

    /// The bound port (see [`address`](Self::address)).
    #[must_use]
    pub fn port(&self) -> u16 {
        self.address.port
    }

    /// Accept one connection on the bound listener, execute its task, and
    /// send the result to the envelope's reply address.
    ///
    /// # Errors
    /// Returns [`TransportError::Closed`] when accepting, reading, decoding or
    /// replying fails, or [`TransportError::Full`] when the peer declares an
    /// oversized frame.
    pub fn serve_one(&self) -> TransportResult<RemoteTaskId> {
        serve_request(read_network_frame_from_listener(&self.listener)?)
    }

    /// Serve up to `limit` requests from the bound listener through one bounded
    /// queue drained by `worker_count` workers.
    ///
    /// This is [`BoundedRemoteTaskServer::serve`] on a listener that already
    /// exists, so clients may connect before the call.
    ///
    /// # Errors
    /// Returns the first accept, read or worker error, as
    /// [`BoundedRemoteTaskServer::serve`] does.
    pub fn serve_bounded(
        &self,
        queue_capacity: RemoteTaskQueueCapacity,
        worker_count: RemoteTaskWorkerCount,
        limit: RemoteTaskRequestLimit,
    ) -> TransportResult<RemoteTaskServerStats> {
        serve_bounded_on(&self.listener, queue_capacity, worker_count, limit)
    }
}

/// Decode one request frame, execute it, and reply to its `reply_to` address.
fn serve_request(bytes: Vec<u8>) -> TransportResult<RemoteTaskId> {
    let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(bytes);
    let message = ArchivedMessage::<RemoteTaskEnvelope>::from_bytes(payload.into_bytes());
    let request = message.get()?;
    let result = execute_remote_task(&request);
    let task_id = result.task_id;

    let payload = archive_transport_payload::<ServerPayloadRegion, _>(&result)?;
    NetworkTransport {}.send(&Address::Remote(request.reply_to), payload.into_bytes())?;
    Ok(task_id)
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

    /// Serve a bounded number of requests using one listener and one bounded queue.
    ///
    /// The listener is bound when this is called; for a listener that exists
    /// before the call (so clients cannot race the bind), use
    /// [`RemoteTaskServer::bind`] and [`BoundRemoteTaskServer::serve_bounded`].
    pub fn serve(&self, limit: RemoteTaskRequestLimit) -> TransportResult<RemoteTaskServerStats> {
        let listener =
            TcpListener::bind(remote_socket(&self.bind)).map_err(|_| TransportError::Closed)?;
        serve_bounded_on(&listener, self.queue_capacity, self.worker_count, limit)
    }
}

fn serve_bounded_on(
    listener: &TcpListener,
    queue_capacity: RemoteTaskQueueCapacity,
    worker_count: RemoteTaskWorkerCount,
    limit: RemoteTaskRequestLimit,
) -> TransportResult<RemoteTaskServerStats> {
    let (sender, receiver) = mpsc::sync_channel(queue_capacity.get());
    let receiver = Arc::new(Mutex::new(receiver));
    let mut workers = Vec::with_capacity(worker_count.get());

    for _ in 0..worker_count.get() {
        let receiver = Arc::clone(&receiver);
        workers.push(thread::spawn(move || remote_task_worker(receiver)));
    }

    let mut accepted = 0usize;
    let mut first_error = None;
    for _ in 0..limit.get() {
        let (mut stream, _) = match listener.accept() {
            Ok(conn) => conn,
            Err(_) => {
                first_error = Some(TransportError::Closed);
                break;
            }
        };
        // Bound the per-connection frame read so a stalled peer cannot wedge
        // the single-threaded accept loop and starve all workers.
        if stream.set_read_timeout(Some(NETWORK_IO_TIMEOUT)).is_err() {
            first_error = Some(TransportError::Closed);
            break;
        }
        let bytes = match read_network_frame_from_stream(&mut stream) {
            Ok(bytes) => bytes,
            Err(err) => {
                first_error = Some(err);
                break;
            }
        };
        if sender.send(bytes).is_err() {
            first_error = Some(TransportError::Closed);
            break;
        }
        accepted += 1;
    }
    drop(sender);

    let mut completed = 0usize;
    for worker in workers {
        match worker.join() {
            Ok(Ok(count)) => completed += count,
            Ok(Err(err)) => {
                if first_error.is_none() {
                    first_error = Some(err);
                }
            }
            Err(_) => {
                if first_error.is_none() {
                    first_error = Some(TransportError::Closed);
                }
            }
        }
    }

    if let Some(err) = first_error {
        return Err(err);
    }
    Ok(RemoteTaskServerStats::new(accepted, completed))
}

fn remote_task_worker(receiver: Arc<Mutex<mpsc::Receiver<Vec<u8>>>>) -> TransportResult<usize> {
    let mut completed = 0usize;
    loop {
        let bytes = {
            let receiver = receiver.lock().map_err(|_| TransportError::Closed)?;
            receiver.recv()
        };
        let Ok(bytes) = bytes else {
            break;
        };
        let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(bytes);
        let message = ArchivedMessage::<RemoteTaskEnvelope>::from_bytes(payload.into_bytes());
        let Ok(request) = message.get() else {
            continue;
        };
        let result = execute_remote_task(&request);
        let Ok(payload) = archive_transport_payload::<ServerPayloadRegion, _>(&result) else {
            continue;
        };
        let sent =
            NetworkTransport {}.send(&Address::Remote(request.reply_to), payload.into_bytes());
        if sent.is_err() {
            continue;
        }
        completed += 1;
    }
    Ok(completed)
}

fn remote_socket(address: &RemoteAddress) -> String {
    format!("{}:{}", address.host, address.port)
}
