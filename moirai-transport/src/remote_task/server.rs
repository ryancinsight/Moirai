use super::{RemoteTaskEnvelope, RemoteTaskId, execute_remote_task};
use crate::{
    Address, NETWORK_IO_TIMEOUT, NetworkTransport, RemoteAddress, Transport, TransportError,
    TransportResult,
    payload::{ServerPayloadRegion, TransportPayload, archive_transport_payload},
    read_network_frame_from_stream,
    safe_channel::ArchivedMessage,
};
use std::{
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex, mpsc},
    thread,
};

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
}

impl RemoteTaskServer {
    /// Construct a remote task server bound to `bind`.
    pub fn new(bind: RemoteAddress) -> Self {
        Self { bind }
    }

    /// Bind the listening socket and return a type-state handle carrying the
    /// live listener and resolved [`BoundRemoteTaskServer::local_address`].
    ///
    /// The listener exists when this returns, so a client may connect before
    /// [`BoundRemoteTaskServer::serve_one`] runs: its connection waits in the
    /// operating-system backlog. A port of `0` requests an OS-assigned port.
    ///
    /// ```
    /// use moirai_transport::RemoteAddress;
    /// use moirai_transport::remote_task::{
    ///     RemoteTaskClient, RemoteTaskId, RemoteTaskOperation, RemoteTaskOutput, RemoteTaskServer,
    /// };
    ///
    /// # fn main() -> moirai_transport::TransportResult<()> {
    /// let ephemeral = || RemoteAddress {
    ///     host: "127.0.0.1".to_string(),
    ///     port: 0,
    ///     service: "doc-remote-task".to_string(),
    /// };
    /// let server = RemoteTaskServer::new(ephemeral()).bind()?;
    /// let client = RemoteTaskClient::new(server.local_address().clone(), ephemeral());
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
    /// the bound port cannot be read.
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
    /// This binds when it is called, so a client that connects before then
    /// can exhaust its connection attempts. Use [`Self::bind`] to own the
    /// listener before any client starts.
    pub fn serve_one(&self) -> TransportResult<RemoteTaskId> {
        self.bind()?.serve_one()
    }

    /// Receive, execute, and return one remote task from an already-bound listener.
    pub fn serve_listener(listener: crate::NetworkListener) -> TransportResult<RemoteTaskId> {
        let mut stream = listener.accept_stream()?;
        let bytes = read_network_frame_from_stream(&mut stream)?;
        execute_and_reply(bytes, stream)
    }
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
    ///
    /// # Errors
    /// Returns [`TransportError::Closed`] when the address cannot be bound or
    /// the bound port cannot be read.
    pub fn bind(&self) -> TransportResult<BoundBoundedRemoteTaskServer> {
        let listener =
            TcpListener::bind(remote_socket(&self.bind)).map_err(|_| TransportError::Closed)?;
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
        let (sender, receiver) = mpsc::sync_channel(self.queue_capacity.get());
        let receiver = Arc::new(Mutex::new(receiver));
        let mut workers = Vec::with_capacity(self.worker_count.get());

        for _ in 0..self.worker_count.get() {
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

fn execute_and_reply(bytes: Vec<u8>, stream: TcpStream) -> TransportResult<RemoteTaskId> {
    let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(bytes);
    let message = ArchivedMessage::<RemoteTaskEnvelope>::from_bytes(payload.into_bytes());
    let request = message.get()?;
    let result = execute_remote_task(&request);
    let task_id = result.task_id;

    let payload = archive_transport_payload::<ServerPayloadRegion, _>(&result)?;
    // The request stream carries no reply: close it before dialing `reply_to`.
    drop(stream);
    NetworkTransport {}.send(&Address::Remote(request.reply_to), payload.into_bytes())?;
    Ok(task_id)
}

fn remote_socket(address: &RemoteAddress) -> String {
    format!("{}:{}", address.host, address.port)
}
