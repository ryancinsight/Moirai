//! Remote task envelopes over transport-owned bytes.

use crate::{
    Address, NetworkTransport, RemoteAddress, Transport, TransportError, TransportResult,
    payload::{ServerPayloadRegion, TransportPayload, archive_transport_payload},
    safe_channel::{ArchiveSerialize, ArchiveView, ArchivedMessage},
};

mod capability;
mod server;

pub use capability::{
    EchoBytesCapability, IntoRemoteOperation, RemoteCapability, RemoteCapabilityToken,
    RemoteTaskOperationKind, SumU64Capability, build_remote_operation,
};
pub use server::{
    BoundBoundedRemoteTaskServer, BoundRemoteTaskServer, BoundedRemoteTaskServer,
    PROCESS_READY_ADDR_ENV, RemoteTaskQueueCapacity, RemoteTaskRequestLimit, RemoteTaskServer,
    RemoteTaskServerStats, RemoteTaskWorkerCount,
};

const OP_ECHO_BYTES: u8 = 1;
const OP_SUM_U64: u8 = 2;
const RESULT_BYTES: u8 = 1;
const RESULT_U64: u8 = 2;

/// Remote task identifier.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RemoteTaskId(u64);

impl RemoteTaskId {
    /// Construct a remote task id.
    pub const fn new(id: u64) -> Self {
        Self(id)
    }

    /// Return the raw id.
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Built-in remote task operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteTaskOperation {
    /// Return the same byte payload.
    EchoBytes(Vec<u8>),
    /// Sum `u64` values with wrapping arithmetic.
    SumU64(Vec<u64>),
}

/// Owned remote task envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTaskEnvelope {
    /// Task id copied into the result envelope.
    pub task_id: RemoteTaskId,
    /// Address where the server sends the result.
    pub reply_to: RemoteAddress,
    /// Operation to execute.
    pub operation: RemoteTaskOperation,
}

/// Borrowed remote task operation view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteTaskOperationView<'a> {
    /// Borrowed byte payload.
    EchoBytes(&'a [u8]),
    /// Borrowed little-endian u64 list.
    SumU64(RemoteU64List<'a>),
}

/// Borrowed `u64` list backed by archive bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteU64List<'a> {
    bytes: &'a [u8],
    len: usize,
}

impl RemoteU64List<'_> {
    /// Number of `u64` values in the list.
    pub const fn len(self) -> usize {
        self.len
    }

    /// Whether the list is empty.
    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    /// Compute the wrapping sum without materializing an owned vector.
    pub fn wrapping_sum(self) -> u64 {
        self.bytes
            .chunks_exact(core::mem::size_of::<u64>())
            .fold(0u64, |sum, chunk| {
                let bytes: [u8; 8] = chunk.try_into().expect("chunk size is fixed");
                sum.wrapping_add(u64::from_le_bytes(bytes))
            })
    }
}

/// Borrowed remote task envelope view.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTaskEnvelopeView<'a> {
    /// Task id copied into the result envelope.
    pub task_id: RemoteTaskId,
    /// Address where the server sends the result.
    pub reply_to: RemoteAddress,
    /// Borrowed operation view.
    pub operation: RemoteTaskOperationView<'a>,
}

/// Built-in remote task result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RemoteTaskOutput {
    /// Returned byte payload.
    Bytes(Vec<u8>),
    /// Returned `u64` value.
    U64(u64),
}

/// Owned remote task result envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteTaskResult {
    /// Completed task id.
    pub task_id: RemoteTaskId,
    /// Operation output.
    pub output: RemoteTaskOutput,
}

/// Borrowed remote task result output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteTaskOutputView<'a> {
    /// Borrowed result bytes.
    Bytes(&'a [u8]),
    /// Result integer.
    U64(u64),
}

/// Borrowed remote task result envelope view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RemoteTaskResultView<'a> {
    /// Completed task id.
    pub task_id: RemoteTaskId,
    /// Borrowed operation output.
    pub output: RemoteTaskOutputView<'a>,
}

/// Remote task client for a fixed server and reply endpoint.
#[derive(Debug, Clone)]
pub struct RemoteTaskClient {
    server: RemoteAddress,
    reply_to: RemoteAddress,
}

impl RemoteTaskClient {
    /// Construct a remote task client.
    ///
    /// A reply address with port `0` uses the request's bidirectional TCP
    /// stream directly for the reply frame — halving connections/syscalls and
    /// coupling the waiter's liveness to the server's socket so a crashed or
    /// panicked server immediately delivers TCP EOF instead of deadlocking a
    /// separate reply listener. Nonzero ports retain explicit pre-bound
    /// callback listener semantics and fail-before-dispatch rejection.
    pub fn new(server: RemoteAddress, reply_to: RemoteAddress) -> Self {
        Self { server, reply_to }
    }

    /// Open a persistent bidirectional TCP session to this server for repeated
    /// task executions without per-request TCP handshakes or `TIME_WAIT` port
    /// exhaustion.
    ///
    /// Persistent sessions require inline bidirectional replies
    /// (`reply_to.port == 0`); calling this with a nonzero callback port
    /// returns [`TransportError::Closed`].
    pub fn connect_session(&self) -> TransportResult<RemoteTaskSession> {
        if self.reply_to.port != 0 {
            return Err(TransportError::Closed);
        }
        let stream = crate::connect_network_stream(&self.server)?;
        Ok(RemoteTaskSession {
            stream,
            reply_to: self.reply_to.clone(),
            tx_buf: Vec::with_capacity(128),
            rx_buf: Vec::with_capacity(128),
            closed: false,
        })
    }

    /// Send a task, wait for its result, and validate the returned id.
    pub fn execute(
        &self,
        task_id: RemoteTaskId,
        operation: RemoteTaskOperation,
    ) -> TransportResult<RemoteTaskResult> {
        let bytes = if self.reply_to.port == 0 {
            let envelope = RemoteTaskEnvelope {
                task_id,
                reply_to: self.reply_to.clone(),
                operation,
            };
            let payload = archive_transport_payload::<ServerPayloadRegion, _>(&envelope)?;
            let mut stream = crate::connect_network_stream(&self.server)?;
            crate::write_network_frame_to_stream(&mut stream, &payload.into_bytes())?;
            crate::read_network_frame_from_stream(&mut stream)?
        } else {
            // The receiver must exist before publishing its address. Binding
            // after send races a fast server reply and can exhaust connection
            // attempts, and rejects occupied reply endpoints before dispatch.
            let reply = NetworkTransport {}.listen(&self.reply_to)?;
            let envelope = RemoteTaskEnvelope {
                task_id,
                reply_to: self.reply_to.clone(),
                operation,
            };
            let payload = archive_transport_payload::<ServerPayloadRegion, _>(&envelope)?;
            NetworkTransport {}
                .send(&Address::Remote(self.server.clone()), payload.into_bytes())?;
            reply.recv()?
        };

        decode_remote_task_result(task_id, bytes)
    }
}

/// Persistent bidirectional TCP session for executing multiple remote tasks
/// over a single connection with reusable framing buffers.
///
/// Created by [`RemoteTaskClient::connect_session`]. Steady-state calls reuse
/// the underlying `TcpStream` and internal send/receive buffers (one write
/// syscall and one read syscall per RPC, zero per-call TCP handshakes, and
/// immediate `TransportError::Closed` if the server drops or panics).
pub struct RemoteTaskSession {
    stream: std::net::TcpStream,
    reply_to: RemoteAddress,
    tx_buf: Vec<u8>,
    rx_buf: Vec<u8>,
    closed: bool,
}

impl RemoteTaskSession {
    /// Return `true` if this session was poisoned or closed by an unrecoverable
    /// wire or protocol error.
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    fn poison(&mut self) {
        self.closed = true;
        let _ = self.stream.shutdown(std::net::Shutdown::Both);
    }

    /// Execute one remote task on this persistent bidirectional session.
    ///
    /// Pre-write client-side rejections (such as an oversized payload returning
    /// [`TransportError::Full`]) leave the stream framing intact so the session
    /// remains usable. Any wire-level I/O error, EOF, oversized server frame,
    /// malformed reply, or task-id mismatch permanently closes the session so
    /// subsequent calls fail deterministically with [`TransportError::Closed`]
    /// instead of reading desynchronized bytes.
    pub fn execute(
        &mut self,
        task_id: RemoteTaskId,
        operation: RemoteTaskOperation,
    ) -> TransportResult<RemoteTaskResult> {
        if self.closed {
            return Err(TransportError::Closed);
        }

        let envelope = RemoteTaskEnvelope {
            task_id,
            reply_to: self.reply_to.clone(),
            operation,
        };
        let hint = envelope.archive_size_hint();
        self.tx_buf.clear();
        self.tx_buf
            .reserve(crate::NETWORK_LENGTH_PREFIX_BYTES + hint);
        self.tx_buf.resize(crate::NETWORK_LENGTH_PREFIX_BYTES, 0u8);
        envelope.encode_archive(&mut self.tx_buf)?;
        match crate::write_prefixed_network_frame(&mut self.stream, &mut self.tx_buf) {
            Ok(()) => {}
            // Length validation runs before writing to the socket, so `Full`
            // leaves the stream framing synchronized.
            Err(TransportError::Full) => return Err(TransportError::Full),
            Err(err) => {
                self.poison();
                return Err(err);
            }
        }

        match crate::read_network_frame_into(&mut self.stream, &mut self.rx_buf) {
            Ok(true) => {}
            Ok(false) => {
                self.poison();
                return Err(TransportError::Closed);
            }
            Err(err) => {
                // Both `Closed` (EOF/timeout/truncated) and `Full` (header
                // consumed with oversized body left on wire) desynchronize the
                // stream, so poison the session before returning.
                self.poison();
                return Err(err);
            }
        }

        let Ok(view) = RemoteTaskResult::view_archive(&self.rx_buf) else {
            self.poison();
            return Err(TransportError::Closed);
        };
        if view.task_id != task_id {
            self.poison();
            return Err(TransportError::Closed);
        }
        Ok(view.into_owned())
    }
}

pub(crate) fn decode_remote_task_result(
    task_id: RemoteTaskId,
    bytes: Vec<u8>,
) -> TransportResult<RemoteTaskResult> {
    let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(bytes);
    let message = ArchivedMessage::<RemoteTaskResult>::from_bytes(payload.into_bytes());
    let view = message.get()?;
    if view.task_id != task_id {
        return Err(TransportError::Closed);
    }

    Ok(view.into_owned())
}

/// Parent-bound reverse-connect channel for ephemeral child-process servers.
///
/// Keeps raw TCP socket handling inside `remote_task` so route consumers never
/// touch `TcpListener` / `TcpStream` directly while preserving single-stream
/// bidirectional RPC, zero TOCTOU port binding, and immediate child-exit
/// detection.
#[cfg(feature = "scheduler-routes")]
pub(crate) struct ReverseRemoteTaskChannel {
    listener: std::net::TcpListener,
    ready_addr: String,
    reply_to: RemoteAddress,
    callback_reply: Option<crate::NetworkListener>,
}

#[cfg(feature = "scheduler-routes")]
impl ReverseRemoteTaskChannel {
    pub(crate) fn bind(reply_to: RemoteAddress) -> TransportResult<Self> {
        let callback_reply = if reply_to.port != 0 {
            let reply = NetworkTransport {}.listen(&reply_to)?;
            reply.set_nonblocking(true)?;
            Some(reply)
        } else {
            None
        };
        let listener = std::net::TcpListener::bind(std::net::SocketAddr::new(
            std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST),
            0,
        ))
        .map_err(|_| TransportError::Closed)?;
        listener
            .set_nonblocking(true)
            .map_err(|_| TransportError::Closed)?;
        let ready_addr = listener
            .local_addr()
            .map_err(|_| TransportError::Closed)?
            .to_string();
        Ok(Self {
            listener,
            ready_addr,
            reply_to,
            callback_reply,
        })
    }

    pub(crate) fn ready_addr(&self) -> &str {
        &self.ready_addr
    }

    fn accept_from_child(
        listener: &std::net::TcpListener,
        process: &mut crate::process::ManagedProcess,
    ) -> Result<TransportResult<std::net::TcpStream>, crate::process::ProcessError> {
        const POLL_SLICE: std::time::Duration = std::time::Duration::from_millis(10);
        let deadline = std::time::Instant::now().checked_add(crate::NETWORK_IO_TIMEOUT);
        loop {
            let slice = match deadline {
                Some(deadline) => {
                    let Some(rem) = deadline.checked_duration_since(std::time::Instant::now())
                    else {
                        return Ok(Err(TransportError::Closed));
                    };
                    if rem.is_zero() {
                        return Ok(Err(TransportError::Closed));
                    }
                    rem.min(POLL_SLICE)
                }
                None => POLL_SLICE,
            };
            match crate::accept_nonblocking_listener_timeout_status(listener, slice) {
                Ok(stream) => return Ok(Ok(stream)),
                Err(crate::AcceptWaitError::TimedOut) => {
                    if process.try_wait()?.is_some() {
                        return Ok(Err(TransportError::Closed));
                    }
                }
                Err(crate::AcceptWaitError::Closed) => return Ok(Err(TransportError::Closed)),
            }
        }
    }

    pub(crate) fn execute_when_ready(
        self,
        task_id: RemoteTaskId,
        operation: RemoteTaskOperation,
        process: &mut crate::process::ManagedProcess,
    ) -> Result<TransportResult<RemoteTaskResult>, crate::process::ProcessError> {
        let mut stream = match Self::accept_from_child(&self.listener, process)? {
            Ok(stream) => stream,
            Err(err) => return Ok(Err(err)),
        };
        drop(self.listener);

        let envelope = RemoteTaskEnvelope {
            task_id,
            reply_to: self.reply_to,
            operation,
        };
        let payload = match archive_transport_payload::<ServerPayloadRegion, _>(&envelope) {
            Ok(payload) => payload,
            Err(err) => return Ok(Err(err)),
        };
        if let Err(err) = crate::write_network_frame_to_stream(&mut stream, &payload.into_bytes()) {
            return Ok(Err(err));
        }
        let bytes = match self.callback_reply {
            Some(reply) => {
                let mut reply_stream =
                    match Self::accept_from_child(reply.as_tcp_listener(), process)? {
                        Ok(stream) => stream,
                        Err(err) => return Ok(Err(err)),
                    };
                match crate::read_network_frame_from_stream(&mut reply_stream) {
                    Ok(bytes) => bytes,
                    Err(err) => return Ok(Err(err)),
                }
            }
            None => match crate::read_network_frame_from_stream(&mut stream) {
                Ok(bytes) => bytes,
                Err(err) => return Ok(Err(err)),
            },
        };
        Ok(decode_remote_task_result(task_id, bytes))
    }
}

impl ArchiveSerialize for RemoteTaskEnvelope {
    fn archive_size_hint(&self) -> usize {
        core::mem::size_of::<u64>()
            + remote_address_size(&self.reply_to)
            + operation_size(&self.operation)
    }

    fn encode_archive(&self, output: &mut Vec<u8>) -> TransportResult<()> {
        output.extend_from_slice(&self.task_id.get().to_le_bytes());
        encode_remote_address(&self.reply_to, output)?;
        match &self.operation {
            RemoteTaskOperation::EchoBytes(bytes) => {
                output.push(OP_ECHO_BYTES);
                encode_len_prefixed_bytes(bytes, output)?;
            }
            RemoteTaskOperation::SumU64(values) => {
                output.push(OP_SUM_U64);
                let len = u32::try_from(values.len()).map_err(|_| TransportError::Closed)?;
                output.extend_from_slice(&len.to_le_bytes());
                for value in values {
                    output.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        Ok(())
    }
}

impl ArchiveView for RemoteTaskEnvelope {
    type Archived<'a> = RemoteTaskEnvelopeView<'a>;

    fn view_archive(bytes: &[u8]) -> TransportResult<Self::Archived<'_>> {
        let mut cursor = ByteCursor::new(bytes);
        let task_id = RemoteTaskId::new(u64::from_le_bytes(cursor.read_array()?));
        let reply_to = cursor.read_remote_address()?;
        let op = cursor.read_array::<1>()?[0];
        let operation = match op {
            OP_ECHO_BYTES => RemoteTaskOperationView::EchoBytes(cursor.read_len_prefixed_bytes()?),
            OP_SUM_U64 => {
                let len = usize::try_from(u32::from_le_bytes(cursor.read_array()?))
                    .map_err(|_| TransportError::Closed)?;
                let byte_len = len
                    .checked_mul(core::mem::size_of::<u64>())
                    .ok_or(TransportError::Closed)?;
                let payload = cursor.read_exact(byte_len)?;
                RemoteTaskOperationView::SumU64(RemoteU64List {
                    bytes: payload,
                    len,
                })
            }
            _ => return Err(TransportError::Closed),
        };
        cursor.finish()?;

        Ok(RemoteTaskEnvelopeView {
            task_id,
            reply_to,
            operation,
        })
    }
}

impl ArchiveSerialize for RemoteTaskResult {
    fn archive_size_hint(&self) -> usize {
        core::mem::size_of::<u64>()
            + 1
            + match &self.output {
                RemoteTaskOutput::Bytes(bytes) => core::mem::size_of::<u32>() + bytes.len(),
                RemoteTaskOutput::U64(_) => core::mem::size_of::<u64>(),
            }
    }

    fn encode_archive(&self, output: &mut Vec<u8>) -> TransportResult<()> {
        output.extend_from_slice(&self.task_id.get().to_le_bytes());
        match &self.output {
            RemoteTaskOutput::Bytes(bytes) => {
                output.push(RESULT_BYTES);
                encode_len_prefixed_bytes(bytes, output)?;
            }
            RemoteTaskOutput::U64(value) => {
                output.push(RESULT_U64);
                output.extend_from_slice(&value.to_le_bytes());
            }
        }
        Ok(())
    }
}

impl ArchiveView for RemoteTaskResult {
    type Archived<'a> = RemoteTaskResultView<'a>;

    fn view_archive(bytes: &[u8]) -> TransportResult<Self::Archived<'_>> {
        let mut cursor = ByteCursor::new(bytes);
        let task_id = RemoteTaskId::new(u64::from_le_bytes(cursor.read_array()?));
        let tag = cursor.read_array::<1>()?[0];
        let output = match tag {
            RESULT_BYTES => RemoteTaskOutputView::Bytes(cursor.read_len_prefixed_bytes()?),
            RESULT_U64 => RemoteTaskOutputView::U64(u64::from_le_bytes(cursor.read_array()?)),
            _ => return Err(TransportError::Closed),
        };
        cursor.finish()?;

        Ok(RemoteTaskResultView { task_id, output })
    }
}

impl RemoteTaskResultView<'_> {
    /// Materialize the borrowed result view into an owned result.
    pub fn into_owned(self) -> RemoteTaskResult {
        RemoteTaskResult {
            task_id: self.task_id,
            output: match self.output {
                RemoteTaskOutputView::Bytes(bytes) => RemoteTaskOutput::Bytes(bytes.to_vec()),
                RemoteTaskOutputView::U64(value) => RemoteTaskOutput::U64(value),
            },
        }
    }
}

pub(super) fn execute_remote_task(request: &RemoteTaskEnvelopeView<'_>) -> RemoteTaskResult {
    let output = match request.operation {
        RemoteTaskOperationView::EchoBytes(bytes) => RemoteTaskOutput::Bytes(bytes.to_vec()),
        RemoteTaskOperationView::SumU64(values) => RemoteTaskOutput::U64(values.wrapping_sum()),
    };

    RemoteTaskResult {
        task_id: request.task_id,
        output,
    }
}

/// Execute `request` and encode the length-prefix-reserved result archive
/// directly into `tx_buf`, avoiding any intermediate `Vec<u8>` allocation on
/// `EchoBytes` replies in persistent sessions.
pub(super) fn encode_prefixed_remote_task_result(
    request: &RemoteTaskEnvelopeView<'_>,
    tx_buf: &mut Vec<u8>,
) -> TransportResult<()> {
    let body_hint = core::mem::size_of::<u64>()
        + 1
        + match request.operation {
            RemoteTaskOperationView::EchoBytes(bytes) => core::mem::size_of::<u32>() + bytes.len(),
            RemoteTaskOperationView::SumU64(_) => core::mem::size_of::<u64>(),
        };
    tx_buf.clear();
    tx_buf.reserve(crate::NETWORK_LENGTH_PREFIX_BYTES + body_hint);
    tx_buf.resize(crate::NETWORK_LENGTH_PREFIX_BYTES, 0u8);
    tx_buf.extend_from_slice(&request.task_id.get().to_le_bytes());
    match request.operation {
        RemoteTaskOperationView::EchoBytes(bytes) => {
            tx_buf.push(RESULT_BYTES);
            encode_len_prefixed_bytes(bytes, tx_buf)?;
        }
        RemoteTaskOperationView::SumU64(values) => {
            tx_buf.push(RESULT_U64);
            tx_buf.extend_from_slice(&values.wrapping_sum().to_le_bytes());
        }
    }
    Ok(())
}

fn encode_remote_address(address: &RemoteAddress, output: &mut Vec<u8>) -> TransportResult<()> {
    encode_len_prefixed_str(&address.host, output)?;
    output.extend_from_slice(&address.port.to_le_bytes());
    encode_len_prefixed_str(&address.service, output)
}

fn remote_address_size(address: &RemoteAddress) -> usize {
    core::mem::size_of::<u32>()
        + address.host.len()
        + core::mem::size_of::<u16>()
        + core::mem::size_of::<u32>()
        + address.service.len()
}

fn operation_size(operation: &RemoteTaskOperation) -> usize {
    1 + match operation {
        RemoteTaskOperation::EchoBytes(bytes) => core::mem::size_of::<u32>() + bytes.len(),
        RemoteTaskOperation::SumU64(values) => {
            core::mem::size_of::<u32>() + values.len() * core::mem::size_of::<u64>()
        }
    }
}

fn encode_len_prefixed_str(value: &str, output: &mut Vec<u8>) -> TransportResult<()> {
    encode_len_prefixed_bytes(value.as_bytes(), output)
}

fn encode_len_prefixed_bytes(value: &[u8], output: &mut Vec<u8>) -> TransportResult<()> {
    let len = u32::try_from(value.len()).map_err(|_| TransportError::Closed)?;
    output.extend_from_slice(&len.to_le_bytes());
    output.extend_from_slice(value);
    Ok(())
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    offset: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, offset: 0 }
    }

    /// Read exactly `N` bytes and return them as a fixed-size array.
    ///
    /// One generic reader replaces the per-width `read_u16`/`read_u32`/
    /// `read_u64` clones that previously differed only in the array length and
    /// the `from_le_bytes` call. `N` is inferred at the call site from the
    /// integer type it is converted into, so callers stay width-explicit
    /// (`u32::from_le_bytes(cursor.read_array()?)`) without a per-width
    /// method.
    fn read_array<const N: usize>(&mut self) -> TransportResult<[u8; N]> {
        self.read_exact(N)?
            .try_into()
            .map_err(|_| TransportError::Closed)
    }

    fn read_len_prefixed_bytes(&mut self) -> TransportResult<&'a [u8]> {
        let len = usize::try_from(u32::from_le_bytes(self.read_array()?))
            .map_err(|_| TransportError::Closed)?;
        self.read_exact(len)
    }

    fn read_len_prefixed_string(&mut self) -> TransportResult<String> {
        let bytes = self.read_len_prefixed_bytes()?;
        let value = core::str::from_utf8(bytes).map_err(|_| TransportError::Closed)?;
        Ok(value.to_string())
    }

    fn read_remote_address(&mut self) -> TransportResult<RemoteAddress> {
        let host = self.read_len_prefixed_string()?;
        let port = u16::from_le_bytes(self.read_array()?);
        let service = self.read_len_prefixed_string()?;
        Ok(RemoteAddress {
            host,
            port,
            service,
        })
    }

    fn read_exact(&mut self, len: usize) -> TransportResult<&'a [u8]> {
        let end = self.offset.checked_add(len).ok_or(TransportError::Closed)?;
        let bytes = self
            .bytes
            .get(self.offset..end)
            .ok_or(TransportError::Closed)?;
        self.offset = end;
        Ok(bytes)
    }

    fn finish(self) -> TransportResult<()> {
        if self.offset == self.bytes.len() {
            Ok(())
        } else {
            Err(TransportError::Closed)
        }
    }
}

#[cfg(test)]
mod tests;
