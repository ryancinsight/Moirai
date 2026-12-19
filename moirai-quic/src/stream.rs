use super::error::bounded;
use super::{QuicConfig, QuicError};

/// One ordered, reliable application-message stream.
///
/// Wire format: four-byte big-endian length, then exactly that many bytes.
/// A cancelled or failed I/O future aborts this stream, so a partial message is
/// never interpreted as a new prefix. Sibling streams remain independent.
pub struct QuicStream {
    pub(super) send: quinn::SendStream,
    pub(super) recv: quinn::RecvStream,
    max_frame_bytes: u32,
    deadline: std::time::Duration,
    alpn: std::sync::Arc<[u8]>,
    health: std::sync::Arc<super::runtime::RuntimeHealth>,
    _permit: super::admission::StreamPermit,
    aborted: bool,
    send_finished: bool,
    receive_finished: bool,
}

impl QuicStream {
    pub(super) fn new(
        (send, recv): (quinn::SendStream, quinn::RecvStream),
        config: &QuicConfig,
        health: std::sync::Arc<super::runtime::RuntimeHealth>,
        permit: super::admission::StreamPermit,
    ) -> Self {
        Self {
            send,
            recv,
            max_frame_bytes: config.max_frame_bytes,
            deadline: config.operation_timeout,
            alpn: std::sync::Arc::clone(&config.alpn),
            health,
            _permit: permit,
            aborted: false,
            send_finished: false,
            receive_finished: false,
        }
    }

    /// Maximum application bytes in one message.
    pub const fn max_frame_bytes(&self) -> u32 {
        self.max_frame_bytes
    }

    /// TLS-negotiated application protocol of this stream's parent connection.
    pub fn alpn(&self) -> &[u8] {
        &self.alpn
    }

    /// QUIC stream identifier, including initiator and direction bits.
    pub fn id(&self) -> u64 {
        u64::from(self.send.id())
    }

    /// Write one complete bounded message within one deadline.
    ///
    /// The prefix and payload are copied once into one exact-size frame that
    /// the transport retains until acknowledgement, instead of one buffer
    /// for the prefix and one per accepted payload write. While the stream
    /// waits for flow-control credit, the frame (at most the frame bound plus
    /// four bytes) is held whole, not copied piecemeal as credit arrives. Use
    /// [`Self::send_message_owned`] to hand over a buffer without copying.
    ///
    /// # Errors
    /// Returns size, closed, timeout or write failures. Oversized local input is
    /// rejected before writing and leaves framing intact; failed/partial writes
    /// invalidate the stream.
    pub async fn send_message(&mut self, bytes: &[u8]) -> Result<(), QuicError> {
        let prefix = self.admit(bytes.len())?;
        let mut frame = Vec::new();
        frame
            .try_reserve_exact(prefix.len() + bytes.len())
            .map_err(out_of_memory)?;
        frame.extend_from_slice(&prefix);
        frame.extend_from_slice(bytes);
        self.write_frame(frame, None).await
    }

    /// Write one complete bounded message, taking ownership of its bytes.
    ///
    /// The transport retains `bytes` itself until acknowledgement, so no
    /// payload byte is copied; only the four-byte prefix is allocated.
    /// The transport keeps the whole `Vec`, including any spare capacity,
    /// until its last byte is acknowledged.
    /// Framing, admission, deadline and abort behaviour equal
    /// [`Self::send_message`]. A rejected message is dropped.
    ///
    /// # Errors
    /// Returns size, closed, timeout or write failures, as
    /// [`Self::send_message`] does.
    pub async fn send_message_owned(&mut self, bytes: Vec<u8>) -> Result<(), QuicError> {
        let prefix = self.admit(bytes.len())?;
        self.write_frame(prefix.to_vec(), Some(bytes)).await
    }

    /// Admit one local message and return its length prefix.
    fn admit(&self, length: usize) -> Result<[u8; 4], QuicError> {
        self.health.check()?;
        let size = u64::try_from(length).unwrap_or(u64::MAX);
        let too_large = QuicError::MessageTooLarge {
            size,
            limit: self.max_frame_bytes,
        };
        if size > u64::from(self.max_frame_bytes) {
            return Err(too_large);
        }
        if self.aborted || self.send_finished {
            return Err(QuicError::Closed);
        }
        u32::try_from(length)
            .map(u32::to_be_bytes)
            .map_err(|_| too_large)
    }

    /// Hand owned frame chunks to the transport within one deadline.
    async fn write_frame(&mut self, head: Vec<u8>, tail: Option<Vec<u8>>) -> Result<(), QuicError> {
        let deadline = self.deadline;
        let mut guard = FrameGuard {
            stream: self,
            complete: false,
        };
        // Quinn queues owned chunks by reference count; borrowed slices would
        // be copied again into one allocation per accepted write.
        let operation = async {
            let send = &mut guard.stream.send;
            match tail {
                None => send.write_chunk(head.into()).await,
                Some(tail) => send.write_all_chunks(&mut [head.into(), tail.into()]).await,
            }
            .map_err(QuicError::Write)
        };
        let result = bounded(deadline, "send message", operation).await;
        guard.stream.health.check()?;
        result??;
        guard.complete = true;
        Ok(())
    }

    /// Read one complete message. `None` means clean EOF before a new prefix.
    ///
    /// Length admission precedes payload allocation. Truncation, oversized
    /// prefixes, timeout and cancellation abort the stream. Empty messages are
    /// valid and distinct from EOF. Allocates one exact-capacity buffer per
    /// message; use [`Self::recv_message_into`] to reuse a buffer instead.
    ///
    /// # Errors
    /// Returns size, allocation, timeout, truncation, reset or connection errors.
    pub async fn recv_message(&mut self) -> Result<Option<Vec<u8>>, QuicError> {
        let mut payload = Vec::new();
        Ok(self
            .recv_message_into(&mut payload)
            .await?
            .then_some(payload))
    }

    /// Read one complete message into `payload`, reusing its allocation.
    ///
    /// Returns `true` with `payload` holding exactly the message bytes, or
    /// `false` with `payload` empty on clean EOF before a new prefix; any error
    /// also leaves it empty. The admitted length reuses the buffer's existing
    /// length and capacity: only growth beyond its current length is
    /// allocated and zero-initialised, so a caller that keeps one buffer per
    /// stream receives equal-sized messages without allocating or clearing.
    /// Framing, admission, deadline and abort behaviour equal
    /// [`Self::recv_message`]. If the future is dropped before it completes,
    /// `payload`'s contents are unspecified, and the stream has been aborted,
    /// so the next call returns a closed error.
    ///
    /// # Errors
    /// Returns size, allocation, timeout, truncation, reset or connection errors.
    pub async fn recv_message_into(&mut self, payload: &mut Vec<u8>) -> Result<bool, QuicError> {
        let received = self.read_frame(payload).await;
        if !matches!(received, Ok(true)) {
            payload.clear();
        }
        received
    }

    async fn read_frame(&mut self, payload: &mut Vec<u8>) -> Result<bool, QuicError> {
        self.health.check()?;
        if self.aborted {
            return Err(QuicError::Closed);
        }
        if self.receive_finished {
            return Ok(false);
        }
        let deadline = self.deadline;
        let mut guard = FrameGuard {
            stream: self,
            complete: false,
        };
        let operation = async {
            let mut prefix = [0; 4];
            if guard
                .stream
                .recv
                .read(&mut prefix[..1])
                .await
                .map_err(QuicError::Read)?
                .is_none()
            {
                guard.stream.receive_finished = true;
                return Ok(false);
            }
            guard
                .stream
                .recv
                .read_exact(&mut prefix[1..])
                .await
                .map_err(QuicError::ReadExact)?;
            let length = u32::from_be_bytes(prefix);
            if length > guard.stream.max_frame_bytes {
                return Err(QuicError::MessageTooLarge {
                    size: u64::from(length),
                    limit: guard.stream.max_frame_bytes,
                });
            }
            let capacity = usize::try_from(length).map_err(|_| QuicError::MessageTooLarge {
                size: u64::from(length),
                limit: guard.stream.max_frame_bytes,
            })?;
            // Retained bytes are overwritten by the exact read below, so only
            // growth beyond the current length is reserved and initialised.
            if payload.len() > capacity {
                payload.truncate(capacity);
            } else {
                payload
                    .try_reserve_exact(capacity - payload.len())
                    .map_err(out_of_memory)?;
                payload.resize(capacity, 0);
            }
            guard
                .stream
                .recv
                .read_exact(payload)
                .await
                .map_err(QuicError::ReadExact)?;
            Ok(true)
        };
        let message = bounded(deadline, "receive message", operation).await;
        guard.stream.health.check()?;
        let message = message??;
        guard.complete = true;
        Ok(message)
    }

    /// Finish the sending half; the peer can still send its response.
    ///
    /// This queues FIN. Keep the parent connection alive until the peer consumes
    /// the response; closing the connection can discard outstanding data.
    ///
    /// # Errors
    /// Returns closed stream when sending is already finished or cancelled.
    pub fn finish(&mut self) -> Result<(), QuicError> {
        self.health.check()?;
        if self.aborted || self.send_finished {
            return Err(QuicError::Closed);
        }
        self.send.finish().map_err(|_| QuicError::Closed)?;
        self.send_finished = true;
        Ok(())
    }

    /// Queue FIN and wait for acknowledgement of every queued byte and FIN.
    ///
    /// This completes transport delivery before the connection owner closes.
    /// It does not prove application dispatch or authorize a command retry.
    /// Cancellation aborts the stream; peer STOP remains a distinct write error.
    ///
    /// # Errors
    /// Returns closed, deadline, peer-stop, connection or executor errors.
    pub async fn finish_and_wait(&mut self) -> Result<(), QuicError> {
        self.health.check()?;
        if self.aborted {
            return Err(QuicError::Closed);
        }
        if !self.send_finished {
            self.finish()?;
        }
        let deadline = self.deadline;
        let mut guard = FrameGuard {
            stream: self,
            complete: false,
        };
        let result = bounded(deadline, "finish stream", guard.stream.send.stopped()).await;
        guard.stream.health.check()?;
        let stopped = result?.map_err(|error| QuicError::Write(error.into()))?;
        if let Some(code) = stopped {
            return Err(QuicError::Write(quinn::WriteError::Stopped(code)));
        }
        guard.complete = true;
        Ok(())
    }

    /// Reset sending and stop receiving without closing sibling streams.
    ///
    /// Cleanup is best effort when the peer already closed the stream.
    pub fn abort(&mut self) {
        self.aborted = true;
        let _ = self.send.reset(super::error::CANCELLED);
        let _ = self.recv.stop(super::error::CANCELLED);
    }
}

fn out_of_memory(error: std::collections::TryReserveError) -> QuicError {
    QuicError::Io(std::io::Error::new(std::io::ErrorKind::OutOfMemory, error))
}

struct FrameGuard<'a> {
    stream: &'a mut QuicStream,
    complete: bool,
}

impl Drop for FrameGuard<'_> {
    fn drop(&mut self) {
        if !self.complete {
            self.stream.abort();
        }
    }
}

impl Drop for QuicStream {
    fn drop(&mut self) {
        // Successful FIN preserves buffered bytes. A stream dropped without
        // FIN is an abandoned session, so partial output must not be delivered.
        if !self.send_finished {
            let _ = self.send.reset(super::error::CANCELLED);
        }
        let _ = self.recv.stop(super::error::CANCELLED);
    }
}
