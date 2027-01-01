//! Blocking length-prefixed network transport.

use crate::{Address, RemoteAddress, Transport, TransportError, TransportResult};
use std::{
    io::{Read, Write},
    net::{IpAddr, SocketAddr, TcpListener, TcpStream, ToSocketAddrs},
    thread,
    time::{Duration, Instant},
};

pub(crate) const NETWORK_LENGTH_PREFIX_BYTES: usize = core::mem::size_of::<u64>();
const STACK_FRAME_BUFFER_BYTES: usize = 1024;
const STACK_FRAME_PAYLOAD_MAX: usize = STACK_FRAME_BUFFER_BYTES - NETWORK_LENGTH_PREFIX_BYTES;
const MAX_NETWORK_MESSAGE_BYTES: u64 = 16 * 1024 * 1024;
const NETWORK_CONNECT_ATTEMPTS: usize = 64;
/// Bound on a single blocking read/write so a peer that connects then stalls
/// mid-frame cannot pin the calling thread indefinitely. A timeout surfaces as
/// `TransportError::Closed` rather than an unbounded hang.
pub(crate) const NETWORK_IO_TIMEOUT: Duration = Duration::from_secs(30);

/// Internal accept-wait error distinguishing a deadline expiration from a fatal
/// listener error so callers like child-process readiness handshakes can check
/// peer liveness between poll slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AcceptWaitError {
    TimedOut,
    Closed,
}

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

    pub(crate) fn accept_stream(self) -> TransportResult<TcpStream> {
        accept_network_stream(&self.listener)
    }

    #[cfg(feature = "scheduler-routes")]
    pub(crate) fn set_nonblocking(&self, nonblocking: bool) -> TransportResult<()> {
        self.listener
            .set_nonblocking(nonblocking)
            .map_err(|_| TransportError::Closed)
    }

    #[cfg(feature = "scheduler-routes")]
    pub(crate) fn as_tcp_listener(&self) -> &TcpListener {
        &self.listener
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
    if let Ok(ip) = address.host.parse::<IpAddr>() {
        return TcpListener::bind(SocketAddr::new(ip, address.port))
            .map_err(|_| TransportError::Closed);
    }
    TcpListener::bind(socket_address(address)).map_err(|_| TransportError::Closed)
}

pub(crate) fn accept_network_stream(listener: &TcpListener) -> TransportResult<TcpStream> {
    accept_network_stream_timeout(listener, NETWORK_IO_TIMEOUT)
}

/// Accept one TCP stream with a kernel-enforced deadline (`poll` / `WSAPoll`)
/// and zero busy-waiting.
///
/// The fast path attempts a non-blocking `accept` immediately so an already
/// queued connection pays no extra syscall. When no connection is ready, the
/// thread sleeps in the kernel until either a peer connects or `timeout`
/// elapses, preventing an unbounded hang if a peer crashes before dialing.
pub(crate) fn accept_network_stream_timeout(
    listener: &TcpListener,
    timeout: Duration,
) -> TransportResult<TcpStream> {
    listener
        .set_nonblocking(true)
        .map_err(|_| TransportError::Closed)?;
    accept_nonblocking_listener_timeout(listener, timeout)
}

/// Accept one TCP stream from a listener already configured in non-blocking
/// mode, avoiding repeated `fcntl` syscalls across multi-request accept loops.
pub(crate) fn accept_nonblocking_listener_timeout(
    listener: &TcpListener,
    timeout: Duration,
) -> TransportResult<TcpStream> {
    accept_nonblocking_listener_timeout_status(listener, timeout)
        .map_err(|_| TransportError::Closed)
}

/// Accept one TCP stream from a non-blocking listener, preserving whether a
/// failure was a clean deadline expiration (`TimedOut`) or a fatal error.
pub(crate) fn accept_nonblocking_listener_timeout_status(
    listener: &TcpListener,
    timeout: Duration,
) -> Result<TcpStream, AcceptWaitError> {
    let deadline = Instant::now().checked_add(timeout);

    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                // On BSD/macOS accepted sockets inherit `O_NONBLOCK` from the
                // listening socket; restore blocking mode before framed I/O.
                stream
                    .set_nonblocking(false)
                    .map_err(|_| AcceptWaitError::Closed)?;
                configure_network_stream(&stream).map_err(|_| AcceptWaitError::Closed)?;
                return Ok(stream);
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                let remaining = match deadline {
                    Some(deadline) => {
                        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                            return Err(AcceptWaitError::TimedOut);
                        };
                        if rem.is_zero() {
                            return Err(AcceptWaitError::TimedOut);
                        }
                        rem
                    }
                    None => Duration::from_millis(i32::MAX as u64),
                };
                wait_listener_readable(listener, remaining)?;
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Err(AcceptWaitError::Closed),
        }
    }
}

pub(crate) fn read_network_frame_from_listener(listener: TcpListener) -> TransportResult<Vec<u8>> {
    let mut stream = accept_network_stream(&listener)?;
    read_network_frame_from_stream(&mut stream)
}

pub(crate) fn write_network_frame_to_stream(
    stream: &mut impl Write,
    data: &[u8],
) -> TransportResult<()> {
    let length = u64::try_from(data.len()).map_err(|_| TransportError::Closed)?;
    if length > MAX_NETWORK_MESSAGE_BYTES {
        return Err(TransportError::Full);
    }

    // Coalesce small frames into a single stack buffer so the length prefix
    // and payload go out in one `write` syscall instead of two.
    if data.len() <= STACK_FRAME_PAYLOAD_MAX {
        let mut frame = [0u8; STACK_FRAME_BUFFER_BYTES];
        frame[..NETWORK_LENGTH_PREFIX_BYTES].copy_from_slice(&length.to_le_bytes());
        let total = NETWORK_LENGTH_PREFIX_BYTES + data.len();
        frame[NETWORK_LENGTH_PREFIX_BYTES..total].copy_from_slice(data);
        return stream
            .write_all(&frame[..total])
            .map_err(|_| TransportError::Closed);
    }

    stream
        .write_all(&length.to_le_bytes())
        .and_then(|_| stream.write_all(data))
        .map_err(|_| TransportError::Closed)
}

/// Write a frame whose caller already placed the payload in
/// `buf[NETWORK_LENGTH_PREFIX_BYTES..]` so the 8-byte length prefix and body
/// are transmitted in one syscall with zero extra allocation or copy.
pub(crate) fn write_prefixed_network_frame(
    stream: &mut impl Write,
    buf: &mut [u8],
) -> TransportResult<()> {
    if buf.len() < NETWORK_LENGTH_PREFIX_BYTES {
        return Err(TransportError::Closed);
    }
    let payload_len = buf.len() - NETWORK_LENGTH_PREFIX_BYTES;
    let length = u64::try_from(payload_len).map_err(|_| TransportError::Closed)?;
    if length > MAX_NETWORK_MESSAGE_BYTES {
        return Err(TransportError::Full);
    }
    buf[..NETWORK_LENGTH_PREFIX_BYTES].copy_from_slice(&length.to_le_bytes());
    stream.write_all(buf).map_err(|_| TransportError::Closed)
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

/// Read one length-prefixed network frame into reusable `buf`.
///
/// Returns:
/// - `Ok(true)` when a complete frame was read into `buf`.
/// - `Ok(false)` on a clean EOF before any byte of the next length prefix was
///   received (normal persistent-session close).
/// - `Err(TransportError::Full)` if the declared length exceeds the transport
///   message limit.
/// - `Err(TransportError::Closed)` on truncated mid-frame EOF, timeout, or I/O
///   failure.
pub(crate) fn read_network_frame_into(
    stream: &mut impl Read,
    buf: &mut Vec<u8>,
) -> TransportResult<bool> {
    let mut length_bytes = [0u8; NETWORK_LENGTH_PREFIX_BYTES];
    let mut read_so_far = 0usize;
    while read_so_far < NETWORK_LENGTH_PREFIX_BYTES {
        match stream.read(&mut length_bytes[read_so_far..]) {
            Ok(0) => {
                return if read_so_far == 0 {
                    Ok(false)
                } else {
                    Err(TransportError::Closed)
                };
            }
            Ok(n) => read_so_far += n,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return Err(TransportError::Closed),
        }
    }

    let length = u64::from_le_bytes(length_bytes);
    if length > MAX_NETWORK_MESSAGE_BYTES {
        return Err(TransportError::Full);
    }

    buf.resize(length as usize, 0);
    stream.read_exact(buf).map_err(|_| TransportError::Closed)?;
    Ok(true)
}

fn socket_address(address: &RemoteAddress) -> (&str, u16) {
    (address.host.as_str(), address.port)
}

fn configure_network_stream(stream: &TcpStream) -> TransportResult<()> {
    // Bound both reads and writes so a peer that stalls mid-frame or stops
    // draining its receive buffer cannot pin the calling thread indefinitely.
    stream
        .set_read_timeout(Some(NETWORK_IO_TIMEOUT))
        .map_err(|_| TransportError::Closed)?;
    stream
        .set_write_timeout(Some(NETWORK_IO_TIMEOUT))
        .map_err(|_| TransportError::Closed)?;
    // Disable Nagle's algorithm so small request/reply RPC frames do not incur
    // delayed-ACK stalls on loopback or LAN links.
    let _ = stream.set_nodelay(true);
    Ok(())
}

#[cfg(any(unix, windows, test))]
fn duration_to_poll_ms(duration: Duration) -> i32 {
    let millis = duration.as_millis();
    if millis == 0 {
        1
    } else {
        i32::try_from(millis).unwrap_or(i32::MAX)
    }
}

/// Pure poll/WSAPoll return-value and `revents` classifier shared by both Unix
/// `poll(2)` and Windows `WSAPoll` so error/timeout/readable semantics stay
/// identical across platforms and unit-testable everywhere.
#[cfg(any(unix, windows, test))]
fn classify_poll_outcome(
    rc: i32,
    revents: i16,
    readable_mask: i16,
    error_mask: i16,
    is_interrupted: bool,
) -> Result<(), AcceptWaitError> {
    if rc > 0 {
        if (revents & error_mask) != 0 && (revents & readable_mask) == 0 {
            return Err(AcceptWaitError::Closed);
        }
        Ok(())
    } else if rc == 0 {
        Err(AcceptWaitError::TimedOut)
    } else if is_interrupted {
        Ok(())
    } else {
        Err(AcceptWaitError::Closed)
    }
}

/// Windows `WSAPOLLFD` layout and event-flag constants from `winsock2.h`.
/// Compiled unconditionally under `#[cfg(any(windows, test))]` so struct
/// layout and flag classification are verified on non-Windows hosts as well.
#[cfg(any(windows, test))]
mod wsa_poll_abi {
    #[repr(C)]
    pub(super) struct WsaPollFd {
        pub(super) fd: usize,
        pub(super) events: i16,
        pub(super) revents: i16,
    }

    pub(super) const POLLRDNORM: i16 = 0x0100;
    pub(super) const POLLERR: i16 = 0x0001;
    pub(super) const POLLHUP: i16 = 0x0002;
    pub(super) const POLLNVAL: i16 = 0x0004;

    #[cfg(target_pointer_width = "64")]
    const _: () = assert!(core::mem::size_of::<WsaPollFd>() == 16);
    #[cfg(target_pointer_width = "32")]
    const _: () = assert!(core::mem::size_of::<WsaPollFd>() == 8);
}

#[cfg(unix)]
fn wait_listener_readable(
    listener: &TcpListener,
    remaining: Duration,
) -> Result<(), AcceptWaitError> {
    use std::os::fd::AsRawFd;

    let mut pfd = libc::pollfd {
        fd: listener.as_raw_fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    let timeout_ms = duration_to_poll_ms(remaining);
    // SAFETY: `pfd` is a valid, stack-allocated `pollfd` pointing to the live
    // file descriptor owned by `listener` for the duration of this call.
    let rc = unsafe { libc::poll(&raw mut pfd, 1, timeout_ms) };
    let interrupted =
        rc < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted;
    classify_poll_outcome(
        rc,
        pfd.revents,
        libc::POLLIN,
        libc::POLLERR | libc::POLLHUP | libc::POLLNVAL,
        interrupted,
    )
}

#[cfg(windows)]
fn wait_listener_readable(
    listener: &TcpListener,
    remaining: Duration,
) -> Result<(), AcceptWaitError> {
    use std::os::windows::io::AsRawSocket;
    use wsa_poll_abi::{POLLERR, POLLHUP, POLLNVAL, POLLRDNORM, WsaPollFd};

    // SAFETY: `WSAPoll` is a standard Winsock2 API in `ws2_32` matching the
    // `WSAPOLLFD` ABI declared by `wsa_poll_abi::WsaPollFd`.
    #[link(name = "ws2_32")]
    unsafe extern "system" {
        fn WSAPoll(fdarray: *mut WsaPollFd, fds: u32, timeout: i32) -> i32;
    }

    let mut pfd = WsaPollFd {
        fd: listener.as_raw_socket() as usize,
        events: POLLRDNORM,
        revents: 0,
    };
    let timeout_ms = duration_to_poll_ms(remaining);
    // SAFETY: `pfd` is a valid `WSAPOLLFD` referencing the live socket owned
    // by `listener` for the duration of this synchronous `WSAPoll` call.
    let rc = unsafe { WSAPoll(&raw mut pfd, 1, timeout_ms) };
    let interrupted =
        rc < 0 && std::io::Error::last_os_error().kind() == std::io::ErrorKind::Interrupted;
    classify_poll_outcome(
        rc,
        pfd.revents,
        POLLRDNORM,
        POLLERR | POLLHUP | POLLNVAL,
        interrupted,
    )
}

#[cfg(not(any(unix, windows)))]
fn wait_listener_readable(
    _listener: &TcpListener,
    remaining: Duration,
) -> Result<(), AcceptWaitError> {
    thread::sleep(remaining.min(Duration::from_millis(1)));
    Ok(())
}

pub(crate) fn connect_network_stream(address: &RemoteAddress) -> TransportResult<TcpStream> {
    let parsed = address
        .host
        .parse::<IpAddr>()
        .ok()
        .map(|ip| SocketAddr::new(ip, address.port));
    let resolved: Vec<SocketAddr> = if parsed.is_some() {
        Vec::new()
    } else {
        let socket = socket_address(address);
        let addrs: Vec<SocketAddr> = socket
            .to_socket_addrs()
            .map_err(|_| TransportError::Closed)?
            .collect();
        if addrs.is_empty() {
            return Err(TransportError::Closed);
        }
        addrs
    };
    let candidates: &[SocketAddr] = match parsed.as_ref() {
        Some(addr) => core::slice::from_ref(addr),
        None => &resolved,
    };

    let deadline = Instant::now().checked_add(NETWORK_IO_TIMEOUT);
    for attempt in 0..NETWORK_CONNECT_ATTEMPTS {
        let mut last_timed_out = false;
        for addr in candidates {
            let remaining = match deadline {
                Some(deadline) => {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        return Err(TransportError::Closed);
                    };
                    if rem.is_zero() {
                        return Err(TransportError::Closed);
                    }
                    rem
                }
                None => NETWORK_IO_TIMEOUT,
            };
            match TcpStream::connect_timeout(addr, remaining) {
                Ok(stream) => {
                    configure_network_stream(&stream)?;
                    return Ok(stream);
                }
                Err(err) if err.kind() == std::io::ErrorKind::TimedOut => {
                    last_timed_out = true;
                }
                Err(_) => {}
            }
        }
        if last_timed_out {
            return Err(TransportError::Closed);
        }
        if attempt + 1 < NETWORK_CONNECT_ATTEMPTS {
            thread::sleep(Duration::from_millis(1));
        }
    }

    Err(TransportError::Closed)
}

#[cfg(test)]
mod poll_tests {
    use super::{AcceptWaitError, classify_poll_outcome, duration_to_poll_ms, wsa_poll_abi};
    use std::time::Duration;

    #[test]
    fn duration_to_poll_ms_clamps_sub_millisecond_and_overflow_bounds() {
        assert_eq!(duration_to_poll_ms(Duration::ZERO), 1);
        assert_eq!(duration_to_poll_ms(Duration::from_micros(250)), 1);
        assert_eq!(duration_to_poll_ms(Duration::from_millis(1)), 1);
        assert_eq!(duration_to_poll_ms(Duration::from_millis(42)), 42);
        assert_eq!(duration_to_poll_ms(Duration::MAX), i32::MAX);
    }

    #[test]
    fn classify_poll_outcome_matches_unix_and_windows_wsa_poll_semantics() {
        let wsa_err = wsa_poll_abi::POLLERR | wsa_poll_abi::POLLHUP | wsa_poll_abi::POLLNVAL;
        // Readable without errors -> Ok
        assert_eq!(
            classify_poll_outcome(
                1,
                wsa_poll_abi::POLLRDNORM,
                wsa_poll_abi::POLLRDNORM,
                wsa_err,
                false
            ),
            Ok(())
        );
        // Readable AND HUP -> still Ok so caller can accept/drain before observing close
        assert_eq!(
            classify_poll_outcome(
                1,
                wsa_poll_abi::POLLRDNORM | wsa_poll_abi::POLLHUP,
                wsa_poll_abi::POLLRDNORM,
                wsa_err,
                false
            ),
            Ok(())
        );
        // Error/HUP/NVAL without readable -> Closed
        for flag in [
            wsa_poll_abi::POLLERR,
            wsa_poll_abi::POLLHUP,
            wsa_poll_abi::POLLNVAL,
        ] {
            assert_eq!(
                classify_poll_outcome(1, flag, wsa_poll_abi::POLLRDNORM, wsa_err, false),
                Err(AcceptWaitError::Closed)
            );
        }
        // rc == 0 -> TimedOut
        assert_eq!(
            classify_poll_outcome(0, 0, wsa_poll_abi::POLLRDNORM, wsa_err, false),
            Err(AcceptWaitError::TimedOut)
        );
        // rc < 0 interrupted -> Ok (retry); fatal -> Closed
        assert_eq!(
            classify_poll_outcome(-1, 0, wsa_poll_abi::POLLRDNORM, wsa_err, true),
            Ok(())
        );
        assert_eq!(
            classify_poll_outcome(-1, 0, wsa_poll_abi::POLLRDNORM, wsa_err, false),
            Err(AcceptWaitError::Closed)
        );
    }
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
