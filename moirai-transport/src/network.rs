//! Blocking length-prefixed network transport.

use crate::{Address, RemoteAddress, Transport, TransportError, TransportResult};
use std::{
    io::{ErrorKind, Read, Write},
    net::{TcpListener, TcpStream},
    thread,
    time::{Duration, Instant},
};

const NETWORK_LENGTH_PREFIX_BYTES: usize = core::mem::size_of::<u64>();
const MAX_NETWORK_MESSAGE_BYTES: u64 = 16 * 1024 * 1024;
const NETWORK_CONNECT_ATTEMPTS: usize = 64;
/// Bound on a single blocking read/write so a peer that connects then stalls
/// mid-frame cannot pin the calling thread indefinitely. A timeout surfaces as
/// `TransportError::Closed` rather than an unbounded hang.
pub(crate) const NETWORK_IO_TIMEOUT: Duration = Duration::from_secs(30);

/// Network transport for distributed communication.
pub struct NetworkTransport {}

/// A bound endpoint for receiving one length-prefixed network frame.
pub struct NetworkListener {
    listener: TcpListener,
}

impl NetworkListener {
    pub(crate) fn local_port(&self) -> TransportResult<u16> {
        self.listener
            .local_addr()
            .map(|address| address.port())
            .map_err(|_| TransportError::Closed)
    }

    /// Receive one frame from the bound endpoint.
    ///
    /// The listener accepts one connection and then consumes itself. The
    /// accepted frame remains bounded by the transport's 16 MiB message
    /// limit.
    ///
    /// # Errors
    /// Returns [`TransportError::Closed`] when accepting or reading the frame
    /// fails, or [`TransportError::Full`] when the peer declares an oversized
    /// frame.
    pub fn recv(self) -> TransportResult<Vec<u8>> {
        read_network_frame_from_listener(self.listener)
    }

    /// Receive one frame from the bound endpoint before `timeout` elapses.
    ///
    /// The deadline bounds both waiting for a peer connection to be accepted
    /// and reading the full length-prefixed frame from the accepted stream.
    ///
    /// # Errors
    /// Returns [`TransportError::Closed`] when the deadline expires, accepting
    /// fails, or reading the frame fails, or [`TransportError::Full`] when the
    /// peer declares an oversized frame.
    pub fn recv_timeout(self, timeout: Duration) -> TransportResult<Vec<u8>> {
        read_network_frame_from_listener_timeout(self.listener, timeout)
    }
}

impl NetworkTransport {
    /// Bind a receiver before starting a producer or advertising readiness.
    ///
    /// Binding is separated from [`Transport::recv`] so callers can publish a
    /// readiness event after the operating-system listener exists, avoiding
    /// timing guesses between communicating threads.
    ///
    /// # Errors
    /// Returns [`TransportError::Closed`] when the address cannot be bound.
    pub fn listen(&self, address: &RemoteAddress) -> TransportResult<NetworkListener> {
        Ok(NetworkListener {
            listener: bind_network_listener(address)?,
        })
    }
}

impl Transport for NetworkTransport {
    fn send(&self, target: &Address, data: Vec<u8>) -> TransportResult<()> {
        match target {
            Address::Remote(address) => write_network_frame(address, &data),
            Address::Local(_) => Err(TransportError::Closed),
        }
    }

    fn recv(&self, source: &Address) -> TransportResult<Vec<u8>> {
        match source {
            Address::Remote(address) => self.listen(address)?.recv(),
            Address::Local(_) => Err(TransportError::Closed),
        }
    }

    fn supports(&self, address: &Address) -> bool {
        matches!(address, Address::Remote(_))
    }
}

/// TCP transport for reliable network communication.
#[cfg(feature = "network")]
pub struct TcpTransport {
    network: NetworkTransport,
}

#[cfg(feature = "network")]
impl TcpTransport {
    /// Construct a TCP transport.
    pub fn new() -> Self {
        Self {
            network: NetworkTransport {},
        }
    }
}

#[cfg(feature = "network")]
impl Default for TcpTransport {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "network")]
impl Transport for TcpTransport {
    fn send(&self, target: &Address, data: Vec<u8>) -> TransportResult<()> {
        self.network.send(target, data)
    }

    fn recv(&self, source: &Address) -> TransportResult<Vec<u8>> {
        self.network.recv(source)
    }

    fn supports(&self, address: &Address) -> bool {
        matches!(address, Address::Remote(_))
    }
}

fn write_network_frame(address: &RemoteAddress, data: &[u8]) -> TransportResult<()> {
    let length = u64::try_from(data.len()).map_err(|_| TransportError::Closed)?;
    if length > MAX_NETWORK_MESSAGE_BYTES {
        return Err(TransportError::Full);
    }

    let mut stream = connect_network_stream(address)?;
    write_network_frame_to_stream(&mut stream, data)
}

pub(crate) fn bind_network_listener(address: &RemoteAddress) -> TransportResult<TcpListener> {
    TcpListener::bind(socket_address(address)).map_err(|_| TransportError::Closed)
}

pub(crate) fn read_network_frame_from_listener(listener: TcpListener) -> TransportResult<Vec<u8>> {
    let (mut stream, _) = listener.accept().map_err(|_| TransportError::Closed)?;
    // Bound the frame read: a peer that connects then stalls must not hang the
    // thread forever in `read_exact`.
    stream
        .set_read_timeout(Some(NETWORK_IO_TIMEOUT))
        .map_err(|_| TransportError::Closed)?;
    read_network_frame_from_stream(&mut stream)
}

pub(crate) fn read_network_frame_from_listener_timeout(
    listener: TcpListener,
    timeout: Duration,
) -> TransportResult<Vec<u8>> {
    let Some(deadline) = Instant::now().checked_add(timeout) else {
        return read_network_frame_from_listener(listener);
    };
    let mut stream = accept_stream_before_deadline(&listener, deadline)?;
    read_network_frame_from_stream_before_deadline(&mut stream, deadline)
}

fn accept_stream_before_deadline(
    listener: &TcpListener,
    deadline: Instant,
) -> TransportResult<TcpStream> {
    listener
        .set_nonblocking(true)
        .map_err(|_| TransportError::Closed)?;

    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                // On BSD/macOS an accepted socket can inherit `O_NONBLOCK` from
                // its listener; restore blocking mode so `set_read_timeout`
                // enforces the remaining deadline below.
                stream
                    .set_nonblocking(false)
                    .map_err(|_| TransportError::Closed)?;
                return Ok(stream);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(TransportError::Closed);
                }
                wait_listener_readable(listener, remaining)?;
            }
            Err(_) => return Err(TransportError::Closed),
        }
    }
}

#[cfg(unix)]
fn wait_listener_readable(listener: &TcpListener, timeout: Duration) -> TransportResult<()> {
    use std::os::fd::AsRawFd;

    let millis = timeout.as_millis();
    let timeout_ms = if millis == 0 {
        1
    } else {
        i32::try_from(millis).unwrap_or(i32::MAX)
    };
    let mut pfd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    // SAFETY: `pfd` points to a single valid stack-allocated `pollfd`
    // referencing the live `listener` file descriptor for the duration of this
    // call.
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if rc > 0 && (pfd.revents & (libc::POLLERR | libc::POLLNVAL)) != 0 {
        return Err(TransportError::Closed);
    }
    if rc >= 0 || std::io::Error::last_os_error().kind() == ErrorKind::Interrupted {
        Ok(())
    } else {
        Err(TransportError::Closed)
    }
}

#[cfg(not(unix))]
fn wait_listener_readable(_listener: &TcpListener, timeout: Duration) -> TransportResult<()> {
    thread::sleep(timeout.min(Duration::from_millis(2)));
    Ok(())
}

fn read_network_frame_from_stream_before_deadline(
    stream: &mut TcpStream,
    deadline: Instant,
) -> TransportResult<Vec<u8>> {
    let mut length_bytes = [0u8; NETWORK_LENGTH_PREFIX_BYTES];
    read_exact_before_deadline(stream, &mut length_bytes, deadline)?;

    let length = u64::from_le_bytes(length_bytes);
    if length > MAX_NETWORK_MESSAGE_BYTES {
        return Err(TransportError::Full);
    }

    let payload_len = usize::try_from(length).map_err(|_| TransportError::Full)?;
    let mut data = vec![0u8; payload_len];
    read_exact_before_deadline(stream, &mut data, deadline)?;
    Ok(data)
}

fn read_exact_before_deadline(
    stream: &mut TcpStream,
    mut buf: &mut [u8],
    deadline: Instant,
) -> TransportResult<()> {
    while !buf.is_empty() {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(TransportError::Closed);
        }
        stream
            .set_read_timeout(Some(remaining))
            .map_err(|_| TransportError::Closed)?;
        match stream.read(buf) {
            Ok(0) => return Err(TransportError::Closed),
            Ok(n) => buf = &mut buf[n..],
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return Err(TransportError::Closed),
        }
    }
    Ok(())
}

pub(crate) fn write_network_frame_to_stream(
    stream: &mut impl Write,
    data: &[u8],
) -> TransportResult<()> {
    let length = u64::try_from(data.len()).map_err(|_| TransportError::Closed)?;
    if length > MAX_NETWORK_MESSAGE_BYTES {
        return Err(TransportError::Full);
    }

    stream
        .write_all(&length.to_le_bytes())
        .and_then(|_| stream.write_all(data))
        .map_err(|_| TransportError::Closed)
}

pub(crate) fn read_network_frame_from_stream(stream: &mut impl Read) -> TransportResult<Vec<u8>> {
    let mut length_bytes = [0u8; NETWORK_LENGTH_PREFIX_BYTES];
    stream
        .read_exact(&mut length_bytes)
        .map_err(|_| TransportError::Closed)?;

    let length = u64::from_le_bytes(length_bytes);
    if length > MAX_NETWORK_MESSAGE_BYTES {
        return Err(TransportError::Full);
    }

    let mut data = vec![0u8; length as usize];
    stream
        .read_exact(&mut data)
        .map_err(|_| TransportError::Closed)?;
    Ok(data)
}

fn socket_address(address: &RemoteAddress) -> (&str, u16) {
    (address.host.as_str(), address.port)
}

fn connect_network_stream(address: &RemoteAddress) -> TransportResult<TcpStream> {
    let socket = socket_address(address);
    for attempt in 0..NETWORK_CONNECT_ATTEMPTS {
        match TcpStream::connect(socket) {
            Ok(stream) => {
                // Bound writes so a peer whose receive buffer fills (and never
                // drains) cannot block the sender indefinitely.
                stream
                    .set_write_timeout(Some(NETWORK_IO_TIMEOUT))
                    .map_err(|_| TransportError::Closed)?;
                return Ok(stream);
            }
            Err(_) if attempt + 1 < NETWORK_CONNECT_ATTEMPTS => {
                thread::sleep(Duration::from_millis(1));
            }
            Err(_) => return Err(TransportError::Closed),
        }
    }

    Err(TransportError::Closed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn socket_address_preserves_bare_ipv6_literal() {
        let addr = RemoteAddress {
            host: "::1".to_string(),
            port: 0,
            service: "test".to_string(),
        };
        assert_eq!(socket_address(&addr), ("::1", 0));
    }
}
