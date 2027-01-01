//! Applied native datagram configuration; see ADR 0081.

use moirai_core::bytes::{ByteSize, ByteSizeError, byte_count, try_byte_size_usize};
use socket2::{Domain, Protocol, SockRef, Socket, Type};
use std::io;
use std::net::{Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
use std::num::NonZeroUsize;

/// Independent socket-queue requests. Absent requests retain kernel defaults.
///
/// These are native SO_RCVBUF/SO_SNDBUF values, independent of application
/// message size and protocol flow control. Kernels may round or cap requests;
/// [`UdpBufferSizes`] reports their effective values without normalization.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UdpBufferConfig {
    /// Requested native receive-buffer size in bytes.
    pub receive: Option<NonZeroUsize>,
    /// Requested native send-buffer size in bytes.
    pub send: Option<NonZeroUsize>,
}

impl UdpBufferConfig {
    /// Request a native receive-buffer size in bytes.
    ///
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferConfig::with_receive_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub const fn with_receive(mut self, size: NonZeroUsize) -> Self {
        self.receive = Some(size);
        self
    }

    /// Request a native send-buffer size in bytes.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferConfig::with_send_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub const fn with_send(mut self, size: NonZeroUsize) -> Self {
        self.send = Some(size);
        self
    }

    /// Requested native receive-buffer size in bytes, if any.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferConfig::receive_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub const fn receive(&self) -> Option<NonZeroUsize> {
        self.receive
    }

    /// Requested native send-buffer size in bytes, if any.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferConfig::send_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub const fn send(&self) -> Option<NonZeroUsize> {
        self.send
    }

    /// Request a typed native receive-buffer size, or `None` to keep the
    /// kernel default.
    ///
    /// `None` clears an earlier request, which [`Self::with_receive`] cannot.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::UdpBufferConfig;
    ///
    /// let buffers = UdpBufferConfig::default().with_receive_size(Some(byte_size(64 * 1024)))?;
    /// assert_eq!(buffers.receive_size(), Ok(Some(byte_size(64 * 1024))));
    /// assert_eq!(buffers.send_size(), Ok(None));
    /// buffers.validate()?;
    ///
    /// let cleared = buffers.with_receive_size(None)?;
    /// assert_eq!(cleared.receive_size(), Ok(None));
    /// assert!(UdpBufferConfig::default().with_receive_size(Some(byte_size(0))).is_err());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] when `size` is zero bytes, is
    /// not a whole number of bytes, or does not fit in `usize`; `self` is
    /// consumed either way. The `i32` bound of the native option is checked by
    /// [`Self::validate`], as for the raw setter.
    pub fn with_receive_size(mut self, size: Option<ByteSize>) -> io::Result<Self> {
        self.receive = buffer_request(size)?;
        Ok(self)
    }

    /// Request a typed native send-buffer size, or `None` to keep the kernel
    /// default.
    ///
    /// `None` clears an earlier request, which [`Self::with_send`] cannot.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::UdpBufferConfig;
    ///
    /// let buffers = UdpBufferConfig::default().with_send_size(Some(byte_size(32 * 1024)))?;
    /// assert_eq!(buffers.send_size(), Ok(Some(byte_size(32 * 1024))));
    /// assert_eq!(buffers.with_send_size(None)?.send_size(), Ok(None));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`io::ErrorKind::InvalidInput`] when `size` is zero bytes, is
    /// not a whole number of bytes, or does not fit in `usize`.
    pub fn with_send_size(mut self, size: Option<ByteSize>) -> io::Result<Self> {
        self.send = buffer_request(size)?;
        Ok(self)
    }

    /// Requested native receive-buffer size, if any, as a typed size.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::UdpBufferConfig;
    /// use std::num::NonZeroUsize;
    ///
    /// let buffers = UdpBufferConfig {
    ///     receive: NonZeroUsize::new(4096),
    ///     send: None,
    /// };
    /// assert_eq!(buffers.receive_size(), Ok(Some(byte_size(4096))));
    /// assert_eq!(UdpBufferConfig::default().receive_size(), Ok(None));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the raw request is above
    /// [`moirai_core::bytes::MAX_BYTES`], such as `usize::MAX`.
    pub fn receive_size(&self) -> Result<Option<ByteSize>, ByteSizeError> {
        buffer_size(self.receive)
    }

    /// Requested native send-buffer size, if any, as a typed size.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::UdpBufferConfig;
    /// use std::num::NonZeroUsize;
    ///
    /// let buffers = UdpBufferConfig {
    ///     receive: None,
    ///     send: NonZeroUsize::new(8192),
    /// };
    /// assert_eq!(buffers.send_size(), Ok(Some(byte_size(8192))));
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the raw request is above
    /// [`moirai_core::bytes::MAX_BYTES`], such as `usize::MAX`.
    pub fn send_size(&self) -> Result<Option<ByteSize>, ByteSizeError> {
        buffer_size(self.send)
    }

    /// Validate the signed native socket-option representation before casting.
    ///
    /// # Errors
    /// Returns `InvalidInput` for a request above `i32::MAX` bytes.
    pub fn validate(&self) -> io::Result<()> {
        for size in [self.receive, self.send].into_iter().flatten() {
            i32::try_from(size.get()).map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "UDP buffer exceeds native signed integer",
                )
            })?;
        }
        Ok(())
    }

    fn apply(&self, socket: &Socket) -> io::Result<()> {
        self.validate()?;
        if let Some(size) = self.receive {
            socket.set_recv_buffer_size(size.get())?;
        }
        if let Some(size) = self.send {
            socket.set_send_buffer_size(size.get())?;
        }
        Ok(())
    }
}

/// A typed buffer request as the raw non-zero byte count.
fn buffer_request(size: Option<ByteSize>) -> io::Result<Option<NonZeroUsize>> {
    size.map(|size| {
        NonZeroUsize::new(byte_count(size)?).ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "UDP buffer request is zero bytes; pass None to keep the kernel default",
            )
        })
    })
    .transpose()
}

/// A raw buffer request as a typed size.
fn buffer_size(request: Option<NonZeroUsize>) -> Result<Option<ByteSize>, ByteSizeError> {
    request
        .map(|request| try_byte_size_usize(request.get()))
        .transpose()
}

/// Effective native socket-queue values, including kernel accounting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UdpBufferSizes {
    /// Value returned by SO_RCVBUF in bytes.
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferSizes::receive_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub receive: usize,
    /// Value returned by SO_SNDBUF in bytes.
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferSizes::send_size` with `moirai_core::bytes::ByteSize`"
    )]
    pub send: usize,
}

impl UdpBufferSizes {
    /// Buffer sizes from typed receive and send sizes.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::UdpBufferSizes;
    ///
    /// let sizes = UdpBufferSizes::from_sizes(byte_size(64 * 1024), byte_size(32 * 1024))?;
    /// assert_eq!(sizes.receive_size(), Ok(byte_size(64 * 1024)));
    /// assert_eq!(sizes.send_size(), Ok(byte_size(32 * 1024)));
    /// # Ok::<(), moirai_core::bytes::ByteSizeError>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError`] when either size is not a whole number of
    /// bytes or does not fit in `usize`.
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub fn from_sizes(receive: ByteSize, send: ByteSize) -> Result<Self, ByteSizeError> {
        Ok(Self {
            receive: byte_count(receive)?,
            send: byte_count(send)?,
        })
    }

    /// Value returned by `SO_RCVBUF` in bytes.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferSizes::receive_size` with `moirai_core::bytes::ByteSize`"
    )]
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub const fn receive(&self) -> usize {
        self.receive
    }

    /// Value returned by `SO_SNDBUF` in bytes.
    #[must_use]
    #[deprecated(
        since = "0.16.0",
        note = "use `UdpBufferSizes::send_size` with `moirai_core::bytes::ByteSize`"
    )]
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub const fn send(&self) -> usize {
        self.send
    }

    /// Value returned by `SO_RCVBUF`, as a typed size.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::UdpBufferSizes;
    /// use std::net::UdpSocket;
    ///
    /// let socket = UdpSocket::bind("127.0.0.1:0")?;
    /// let sizes = UdpBufferSizes::read(&socket)?;
    /// assert!(sizes.receive_size()? > byte_size(0));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the value is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub fn receive_size(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size_usize(self.receive)
    }

    /// Value returned by `SO_SNDBUF`, as a typed size.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::UdpBufferSizes;
    /// use std::net::UdpSocket;
    ///
    /// let socket = UdpSocket::bind("127.0.0.1:0")?;
    /// let sizes = UdpBufferSizes::read(&socket)?;
    /// assert!(sizes.send_size()? > byte_size(0));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    /// Returns [`ByteSizeError::TooLarge`] when the value is above
    /// [`moirai_core::bytes::MAX_BYTES`].
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub fn send_size(&self) -> Result<ByteSize, ByteSizeError> {
        try_byte_size_usize(self.send)
    }

    /// Read both effective native options without modifying the socket.
    ///
    /// # Errors
    /// Propagates a native socket-option read error.
    #[allow(deprecated)] // The deprecated raw fields remain this type's storage until 0.17.0.
    pub fn read(socket: &UdpSocket) -> io::Result<Self> {
        let socket = SockRef::from(socket);
        Ok(Self {
            receive: socket.recv_buffer_size()?,
            send: socket.send_buffer_size()?,
        })
    }
}

/// One multicast group and its receive/outgoing interface.
///
/// A socket joins the group and selects the same interface for outbound
/// multicast. Membership lasts until socket closure. This supplies neither
/// authenticated peer identity nor reliable delivery.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MulticastConfig {
    /// IPv4 group and local interface address; unspecified chooses the OS route.
    V4 {
        /// Address in the IPv4 multicast range.
        group: Ipv4Addr,
        /// Address of the local multicast interface.
        interface: Ipv4Addr,
    },
    /// IPv6 group and local interface index; zero chooses the OS interface.
    V6 {
        /// Address in the IPv6 multicast range.
        group: Ipv6Addr,
        /// Native local interface index.
        interface: u32,
    },
}

impl MulticastConfig {
    fn validate(self, address: SocketAddr) -> io::Result<()> {
        let valid = match self {
            Self::V4 { group, interface } => {
                address.is_ipv4()
                    && group.is_multicast()
                    && !interface.is_multicast()
                    && !interface.is_broadcast()
            }
            Self::V6 { group, .. } => address.is_ipv6() && group.is_multicast(),
        };
        if !valid {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "UDP multicast requires a multicast group, local interface and matching socket family",
            ));
        }
        Ok(())
    }

    fn apply(self, socket: &Socket) -> io::Result<()> {
        match self {
            Self::V4 { group, interface } => {
                socket.join_multicast_v4(&group, &interface)?;
                socket.set_multicast_if_v4(&interface)
            }
            Self::V6 { group, interface } => {
                socket.join_multicast_v6(&group, interface)?;
                socket.set_multicast_if_v6(interface)
            }
        }
    }
}

/// PAL-owned UDP options, applied before the bound socket is published.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct UdpConfig {
    /// Independent native queue requests; default retains kernel settings.
    pub buffers: UdpBufferConfig,
    /// Enable IPv4 broadcast through SO_BROADCAST.
    pub broadcast: bool,
    /// Group membership and outgoing multicast interface, when requested.
    pub multicast: Option<MulticastConfig>,
}

impl UdpConfig {
    /// Set the native queue requests.
    ///
    /// ```
    /// use moirai_core::bytes::byte_size;
    /// use moirai_pal::net::{MulticastConfig, UdpBufferConfig, UdpConfig};
    /// use std::net::Ipv4Addr;
    ///
    /// let size = byte_size(32 * 1024);
    /// let multicast = MulticastConfig::V4 {
    ///     group: Ipv4Addr::new(239, 1, 2, 3),
    ///     interface: Ipv4Addr::UNSPECIFIED,
    /// };
    /// let config = UdpConfig::default()
    ///     .with_buffers(UdpBufferConfig::default().with_send_size(Some(size))?)
    ///     .with_broadcast(true)
    ///     .with_multicast(Some(multicast));
    ///
    /// assert_eq!(config.buffers().send_size(), Ok(Some(size)));
    /// assert!(config.broadcast());
    /// assert_eq!(config.multicast(), Some(multicast));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    #[must_use]
    pub const fn with_buffers(mut self, buffers: UdpBufferConfig) -> Self {
        self.buffers = buffers;
        self
    }

    /// Set whether IPv4 broadcast is enabled through `SO_BROADCAST`.
    #[must_use]
    pub const fn with_broadcast(mut self, broadcast: bool) -> Self {
        self.broadcast = broadcast;
        self
    }

    /// Set the multicast group and outgoing interface, or `None` for none.
    #[must_use]
    pub const fn with_multicast(mut self, multicast: Option<MulticastConfig>) -> Self {
        self.multicast = multicast;
        self
    }

    /// Independent native queue requests.
    #[must_use]
    pub const fn buffers(&self) -> UdpBufferConfig {
        self.buffers
    }

    /// Whether IPv4 broadcast is enabled.
    #[must_use]
    pub const fn broadcast(&self) -> bool {
        self.broadcast
    }

    /// Group membership and outgoing multicast interface, if requested.
    #[must_use]
    pub const fn multicast(&self) -> Option<MulticastConfig> {
        self.multicast
    }

    /// Create and configure a nonblocking native UDP socket.
    ///
    /// # Errors
    /// Rejects out-of-range buffers, IPv6 broadcast, invalid multicast groups
    /// and group/socket-family mismatch. Propagates native bind/option errors.
    /// Any failure drops the unpublished socket and its group membership.
    pub fn bind(&self, address: SocketAddr) -> io::Result<UdpSocket> {
        self.buffers.validate()?;
        if self.broadcast && address.is_ipv6() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "IPv6 has no broadcast",
            ));
        }
        if let Some(multicast) = self.multicast {
            multicast.validate(address)?;
        }
        let socket = Socket::new(
            Domain::for_address(address),
            Type::DGRAM,
            Some(Protocol::UDP),
        )?;
        self.buffers.apply(&socket)?;
        if self.broadcast {
            socket.set_broadcast(true)?;
        }
        socket.set_nonblocking(true)?;
        socket.bind(&address.into())?;
        if let Some(multicast) = self.multicast {
            multicast.apply(&socket)?;
        }
        Ok(socket.into())
    }
}

#[cfg(test)]
#[path = "config/tests.rs"]
mod tests;
