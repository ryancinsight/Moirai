//! Bounded RFC 6455 message framing over a Moirai async byte stream.

use std::io;

mod close;
pub use close::WebSocketPeerClosed;
use close::{parse_close_payload, protocol_error};

use moirai_async::io::{AsyncRead, AsyncReadExt, AsyncWrite};
use moirai_async::timer::timeout;

use crate::upgrade::WebSocketConfig;
use crate::wire::write_head_and_body;

const FIN: u8 = 0x80;
const RSV_MASK: u8 = 0x70;
const OPCODE_MASK: u8 = 0x0f;
const MASK: u8 = 0x80;
const CLOSE: u8 = 0x8;
const PING: u8 = 0x9;
const PONG: u8 = 0xa;
const BINARY: u8 = 0x2;
const MAX_CONTROL_PAYLOAD: usize = 125;

/// A bounded, message-oriented RFC 6455 stream.
pub struct WebSocketStream<S> {
    stream: S,
    config: WebSocketConfig,
    prefix: Vec<u8>,
    prefix_position: usize,
    closed: bool,
}

impl<S> WebSocketStream<S> {
    pub(crate) fn new(stream: S, config: WebSocketConfig, prefix: Vec<u8>) -> Self {
        Self {
            stream,
            config,
            prefix,
            prefix_position: 0,
            closed: false,
        }
    }
}

impl<S: AsyncRead + AsyncWrite + Unpin> WebSocketStream<S> {
    /// Receive the next complete binary message.
    ///
    /// Ping frames are answered with pong frames and are not returned. Text,
    /// continuation, fragmented, reserved-bit and unmasked client frames are
    /// rejected, and non-minimal payload lengths are invalid. A close frame or
    /// any frame I/O error transitions the stream to a terminal state; a
    /// partially consumed or written frame is never retried on the same stream.
    ///
    /// # Errors
    /// Returns malformed-frame, timeout, connection, or write failures.
    pub async fn recv_message(&mut self) -> io::Result<Vec<u8>> {
        if self.closed {
            return Err(closed_error());
        }
        let mut guard = CloseOnDrop::new(self);
        let timeout_duration = guard.stream.config.frame_timeout;
        match timeout(timeout_duration, guard.stream.recv_message_inner()).await {
            Ok(Ok(message)) => {
                guard.complete = true;
                Ok(message)
            }
            Ok(Err(error)) => Err(error),
            Err(_) => Err(timed_out("WebSocket frame receive")),
        }
    }

    /// Send one unfragmented binary message to the peer.
    ///
    /// A frame I/O error or timeout transitions the stream to a terminal state
    /// because a partial write cannot be retried without duplicating bytes.
    ///
    /// # Errors
    /// Returns a size, timeout, connection, or write failure.
    pub async fn send_binary(&mut self, payload: &[u8]) -> io::Result<()> {
        if self.closed {
            return Err(closed_error());
        }
        if payload.len() > self.config.message_bytes() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "WebSocket message exceeds configured byte bound",
            ));
        }
        let mut guard = CloseOnDrop::new(self);
        let timeout_duration = guard.stream.config.frame_timeout;
        match timeout(timeout_duration, guard.stream.send_frame(BINARY, payload)).await {
            Ok(Ok(())) => {
                guard.complete = true;
                Ok(())
            }
            Ok(Err(error)) => Err(error),
            Err(_) => Err(timed_out("WebSocket binary send")),
        }
    }

    /// Send a close frame and transition the stream to a terminal state.
    ///
    /// # Errors
    /// Returns invalid-input, timeout, connection, or write failures.
    pub async fn close(&mut self, code: u16, reason: &[u8]) -> io::Result<()> {
        if self.closed {
            return Ok(());
        }
        if reason.len() > MAX_CONTROL_PAYLOAD.saturating_sub(2)
            || std::str::from_utf8(reason).is_err()
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "WebSocket close reason must be valid UTF-8 and at most 123 bytes",
            ));
        }
        let mut payload = [0; MAX_CONTROL_PAYLOAD];
        let (status, tail) = payload.split_at_mut(2);
        status.copy_from_slice(&code.to_be_bytes());
        tail.split_at_mut(reason.len()).0.copy_from_slice(reason);
        let payload = payload.split_at(reason.len().saturating_add(2)).0;
        parse_close_payload(payload)?;
        // Never disarm: once close begins wire I/O, the stream is always terminal.
        let guard = CloseOnDrop::new(self);
        let timeout_duration = guard.stream.config.frame_timeout;
        match timeout(timeout_duration, guard.stream.send_frame(CLOSE, payload)).await {
            Ok(result) => result,
            Err(_) => Err(timed_out("WebSocket close send")),
        }
    }

    async fn recv_message_inner(&mut self) -> io::Result<Vec<u8>> {
        loop {
            let mut header = [0u8; 2];
            self.read_exact(&mut header).await?;
            let first = header[0];
            let second = header[1];
            if first & RSV_MASK != 0 {
                return Err(protocol_error("WebSocket reserved bits are not supported"));
            }
            let opcode = first & OPCODE_MASK;
            let final_frame = first & FIN != 0;
            let masked = second & MASK != 0;
            let length_code = second & 0x7f;
            let payload_length = self.read_length(length_code).await?;
            if (length_code == 126 && payload_length < 126)
                || (length_code == 127 && payload_length <= 65_535)
            {
                return Err(protocol_error(
                    "WebSocket payload length is not minimally encoded",
                ));
            }
            let control = opcode >= CLOSE;
            if control {
                if !final_frame || payload_length > MAX_CONTROL_PAYLOAD {
                    return Err(protocol_error("WebSocket control frame is invalid"));
                }
            } else if !final_frame {
                return Err(protocol_error(
                    "Fragmented WebSocket messages are not supported",
                ));
            }
            if (!control && opcode != BINARY) || (control && !matches!(opcode, CLOSE | PING | PONG))
            {
                return Err(protocol_error(
                    "WebSocket frame opcode is not a supported message or control frame",
                ));
            }
            if !masked {
                return Err(protocol_error("Client WebSocket frames must be masked"));
            }
            let mask = self.read_mask().await?;
            if opcode == BINARY {
                if payload_length > self.config.message_bytes() {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "WebSocket message exceeds configured byte bound",
                    ));
                }
                let mut payload = vec![0; payload_length];
                self.read_masked_payload(&mut payload, mask).await?;
                return Ok(payload);
            }
            let mut control_payload = [0; MAX_CONTROL_PAYLOAD];
            let payload = control_payload.split_at_mut(payload_length).0;
            self.read_masked_payload(payload, mask).await?;
            match opcode {
                PING => self.send_frame(PONG, payload).await?,
                PONG => {}
                CLOSE => {
                    let peer_close = WebSocketPeerClosed::from(parse_close_payload(payload)?);
                    self.closed = true;
                    self.send_frame(CLOSE, payload).await?;
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, peer_close));
                }
                _ => return Err(protocol_error("WebSocket frame opcode is not supported")),
            }
        }
    }

    async fn read_length(&mut self, length_code: u8) -> io::Result<usize> {
        match length_code {
            0..=125 => Ok(usize::from(length_code)),
            126 => {
                let mut bytes = [0u8; 2];
                self.read_exact(&mut bytes).await?;
                Ok(usize::from(u16::from_be_bytes(bytes)))
            }
            127 => {
                let mut bytes = [0u8; 8];
                self.read_exact(&mut bytes).await?;
                let length = u64::from_be_bytes(bytes);
                if length & (1u64 << 63) != 0 {
                    return Err(protocol_error(
                        "WebSocket payload length has its high bit set",
                    ));
                }
                usize::try_from(length).map_err(|_| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "WebSocket payload length cannot be represented",
                    )
                })
            }
            _ => Err(protocol_error("WebSocket payload length code is invalid")),
        }
    }

    async fn read_mask(&mut self) -> io::Result<[u8; 4]> {
        let mut mask = [0u8; 4];
        self.read_exact(&mut mask).await?;
        Ok(mask)
    }

    async fn read_masked_payload(&mut self, payload: &mut [u8], mask: [u8; 4]) -> io::Result<()> {
        self.read_exact(payload).await?;
        for (byte, mask_byte) in payload.iter_mut().zip(mask.iter().cycle()) {
            *byte ^= *mask_byte;
        }
        Ok(())
    }

    async fn read_exact(&mut self, output: &mut [u8]) -> io::Result<()> {
        let prefix_available = self.prefix.len().saturating_sub(self.prefix_position);
        let from_prefix = output.len().min(prefix_available);
        if from_prefix != 0 {
            let start = self.prefix_position;
            let end = start.checked_add(from_prefix).ok_or_else(|| {
                io::Error::other("WebSocket prefix position arithmetic overflowed")
            })?;
            let source = self
                .prefix
                .get(start..end)
                .ok_or_else(|| io::Error::other("WebSocket prefix bounds are inconsistent"))?;
            let destination = output
                .get_mut(..from_prefix)
                .ok_or_else(|| io::Error::other("WebSocket output bounds are inconsistent"))?;
            destination.copy_from_slice(source);
            if end == self.prefix.len() {
                self.prefix = Vec::new();
                self.prefix_position = 0;
            } else {
                self.prefix_position = end;
            }
        }
        let mut filled = from_prefix;
        while filled < output.len() {
            let destination = output
                .get_mut(filled..)
                .ok_or_else(|| io::Error::other("WebSocket output bounds are inconsistent"))?;
            let count = self.stream.read(destination).await?;
            if count == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "connection closed inside a WebSocket frame",
                ));
            }
            filled = filled
                .checked_add(count)
                .ok_or_else(|| io::Error::other("WebSocket read length overflow"))?;
        }
        Ok(())
    }

    async fn send_frame(&mut self, opcode: u8, payload: &[u8]) -> io::Result<()> {
        let mut header = [0; 10];
        let [first, length_code, extended @ ..] = &mut header;
        *first = FIN | opcode;
        let header_len = match payload.len() {
            length @ 0..=125 => {
                *length_code = u8::try_from(length).expect("invariant: length <= 125");
                2
            }
            length @ 126..=65_535 => {
                *length_code = 126;
                let length =
                    u16::try_from(length).expect("invariant: extended WebSocket length fits u16");
                extended
                    .split_at_mut(2)
                    .0
                    .copy_from_slice(&length.to_be_bytes());
                4
            }
            length => {
                *length_code = 127;
                let length = u64::try_from(length).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "message is too large")
                })?;
                extended.copy_from_slice(&length.to_be_bytes());
                10
            }
        };
        write_head_and_body(&mut self.stream, header.split_at(header_len).0, payload).await
    }

    #[cfg(test)]
    pub(crate) fn initial_bytes(&self) -> &[u8] {
        self.prefix
            .get(self.prefix_position..)
            .expect("invariant: WebSocket prefix position stays within the prefix")
    }

    #[cfg(test)]
    pub(crate) fn output_bytes(&self) -> &[u8]
    where
        S: OutputBytes,
    {
        self.stream.output_bytes()
    }
}

struct CloseOnDrop<'a, S> {
    stream: &'a mut WebSocketStream<S>,
    complete: bool,
}

impl<'a, S> CloseOnDrop<'a, S> {
    fn new(stream: &'a mut WebSocketStream<S>) -> Self {
        Self {
            stream,
            complete: false,
        }
    }
}

impl<S> Drop for CloseOnDrop<'_, S> {
    fn drop(&mut self) {
        if !self.complete {
            self.stream.closed = true;
        }
    }
}

fn timed_out(operation: &str) -> io::Error {
    io::Error::new(io::ErrorKind::TimedOut, operation)
}

fn closed_error() -> io::Error {
    io::Error::new(io::ErrorKind::BrokenPipe, "WebSocket is closed")
}

#[cfg(test)]
pub(crate) trait OutputBytes {
    fn output_bytes(&self) -> &[u8];
}

#[cfg(test)]
#[path = "websocket_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "websocket_cancel_tests.rs"]
mod cancel_tests;
