//! Transport connection: a plain or TLS-wrapped Moirai TCP stream, unified as a
//! single Moirai async stream via a static enum (no `dyn` on the hot path).

use std::borrow::Cow;
use std::io::{self, IoSlice};
use std::pin::Pin;
use std::task::{Context, Poll};

use moirai_async::io::{AsyncRead, AsyncWrite};
use moirai_async::net::TcpStream;
#[cfg(test)]
use moirai_tls::ServerName;
use moirai_tls::{TlsClientStream, TlsConnector, TlsServerName, TlsStream};

/// Connection target: scheme/host/port identifying a pool bucket.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Origin {
    /// True for `https`, false for `http`.
    pub secure: bool,
    /// Host name (used for TCP connect and TLS SNI / cert validation).
    pub host: String,
    /// TCP port.
    pub port: u16,
}

impl Origin {
    /// Address string `host:port` for [`TcpStream::connect`].
    #[must_use]
    pub fn authority(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    /// Value for the `Host` header: `host`, or `host:port` when the port is
    /// non-default for the scheme (443 for https, 80 for http).
    #[must_use]
    pub fn host_header(&self) -> String {
        self.host_header_value().into_owned()
    }

    pub(crate) fn host_header_value(&self) -> Cow<'_, str> {
        let default = if self.secure { 443 } else { 80 };
        if self.port == default {
            Cow::Borrowed(&self.host)
        } else {
            Cow::Owned(self.authority())
        }
    }
}

/// An established HTTP transport connection.
///
/// The `Tls` variant holds the raw [`TlsStream`] alias; [`Conn::from_tls`]
/// and [`Conn::into_tls`] are its Moirai-typed forms over
/// [`TlsClientStream`].
pub enum Conn {
    /// Plaintext HTTP over TCP.
    Plain(TcpStream),
    /// HTTPS: TLS over TCP (boxed — the rustls stream is large).
    Tls(Box<TlsStream<TcpStream>>),
}

fn tls_server_name(host: &str) -> io::Result<TlsServerName> {
    TlsServerName::new(host).map_err(io::Error::from)
}

impl Conn {
    /// Open a new connection to `origin`, performing the TLS handshake when secure.
    ///
    /// # Errors
    /// Propagates DNS/connect and TLS handshake failures.
    pub async fn connect(origin: &Origin, tls: &TlsConnector) -> io::Result<Self> {
        let tcp = TcpStream::connect(&origin.authority()).await?;
        if origin.secure {
            let domain = tls_server_name(&origin.host)?;
            let stream = tls.handshake(domain, tcp).await?;
            Ok(Self::from_tls(stream))
        } else {
            Ok(Conn::Plain(tcp))
        }
    }

    /// An HTTPS connection over a negotiated TLS stream.
    ///
    /// ```no_run
    /// # async fn example(tcp: moirai_async::net::TcpStream) -> std::io::Result<()> {
    /// use moirai_http::conn::Conn;
    /// use moirai_tls::{TlsConnector, TlsServerName};
    ///
    /// let tls = TlsConnector::with_webpki_roots()
    ///     .handshake(TlsServerName::new("example.com")?, tcp)
    ///     .await?;
    /// let conn = Conn::from_tls(tls);
    /// assert!(conn.is_tls());
    /// # Ok(()) }
    /// ```
    #[must_use]
    pub fn from_tls(stream: TlsClientStream<TcpStream>) -> Self {
        Conn::Tls(Box::new(stream.into_rustls()))
    }

    /// The TLS stream of an HTTPS connection, or the plaintext connection
    /// unchanged as the error.
    ///
    /// # Errors
    /// Returns `self` when the connection is plaintext.
    ///
    /// ```no_run
    /// # fn example(conn: moirai_http::conn::Conn) {
    /// match conn.into_tls() {
    ///     Ok(tls) => { let _negotiated = tls.alpn_protocol(); }
    ///     Err(plain) => assert!(!plain.is_tls()),
    /// }
    /// # }
    /// ```
    pub fn into_tls(self) -> Result<TlsClientStream<TcpStream>, Self> {
        match self {
            Conn::Tls(stream) => Ok(TlsClientStream::from_rustls(*stream)),
            plain @ Conn::Plain(_) => Err(plain),
        }
    }

    /// Whether the connection is TLS-wrapped.
    ///
    /// ```no_run
    /// # fn example(tcp: moirai_async::net::TcpStream) {
    /// assert!(!moirai_http::conn::Conn::Plain(tcp).is_tls());
    /// # }
    /// ```
    #[must_use]
    pub const fn is_tls(&self) -> bool {
        matches!(self, Conn::Tls(_))
    }
}

/// Same as [`Conn::from_tls`].
///
/// ```no_run
/// # fn example(tls: moirai_tls::TlsClientStream<moirai_async::net::TcpStream>) {
/// let conn = moirai_http::conn::Conn::from(tls);
/// assert!(conn.is_tls());
/// # }
/// ```
impl From<TlsClientStream<TcpStream>> for Conn {
    fn from(stream: TlsClientStream<TcpStream>) -> Self {
        Self::from_tls(stream)
    }
}

impl AsyncRead for Conn {
    #[inline]
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut [u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Conn::Plain(s) => AsyncRead::poll_read(Pin::new(s), cx, buf),
            Conn::Tls(s) => AsyncRead::poll_read(Pin::new(s.as_mut()), cx, buf),
        }
    }
}

impl AsyncWrite for Conn {
    #[inline]
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Conn::Plain(s) => AsyncWrite::poll_write(Pin::new(s), cx, buf),
            Conn::Tls(s) => AsyncWrite::poll_write(Pin::new(s.as_mut()), cx, buf),
        }
    }

    #[inline]
    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Conn::Plain(s) => AsyncWrite::poll_write_vectored(Pin::new(s), cx, bufs),
            Conn::Tls(s) => AsyncWrite::poll_write_vectored(Pin::new(s.as_mut()), cx, bufs),
        }
    }

    #[inline]
    fn is_write_vectored(&self) -> bool {
        match self {
            Conn::Plain(s) => s.is_write_vectored(),
            Conn::Tls(s) => s.is_write_vectored(),
        }
    }

    #[inline]
    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Conn::Plain(s) => AsyncWrite::poll_flush(Pin::new(s), cx),
            Conn::Tls(s) => AsyncWrite::poll_flush(Pin::new(s.as_mut()), cx),
        }
    }

    #[inline]
    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Conn::Plain(s) => AsyncWrite::poll_shutdown(Pin::new(s), cx),
            Conn::Tls(s) => AsyncWrite::poll_shutdown(Pin::new(s.as_mut()), cx),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_port_host_is_borrowed_and_nondefault_keeps_authority() {
        for (secure, port) in [(false, 80), (true, 443)] {
            let mut origin = Origin {
                host: "[::1]".to_owned(),
                secure,
                port,
            };
            assert!(matches!(origin.host_header_value(), Cow::Borrowed("[::1]")));
            assert_eq!(origin.host_header(), "[::1]");
            origin.port = 8080;
            assert_eq!(origin.host_header(), "[::1]:8080");
        }
    }

    #[test]
    fn tls_server_name_handles_ipv6_bare_ip_dns_and_rejects_invalid_brackets() {
        assert_eq!(
            tls_server_name("[::1]")
                .expect("bracketed loopback IPv6")
                .into_rustls(),
            ServerName::IpAddress(std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST).into())
        );
        assert_eq!(
            tls_server_name("[2001:db8::1]")
                .expect("bracketed IPv6")
                .into_rustls(),
            ServerName::IpAddress(
                "2001:db8::1"
                    .parse::<std::net::IpAddr>()
                    .expect("valid IPv6")
                    .into()
            )
        );
        assert_eq!(
            tls_server_name("127.0.0.1")
                .expect("bare IPv4")
                .into_rustls(),
            ServerName::IpAddress(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST).into())
        );
        assert_eq!(
            tls_server_name("example.com")
                .expect("DNS name")
                .into_rustls(),
            ServerName::try_from("example.com".to_owned()).expect("valid DNS")
        );
        assert_eq!(
            tls_server_name("[127.0.0.1]")
                .expect_err("bracketed IPv4 must be rejected")
                .kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            tls_server_name("[example.com]")
                .expect_err("bracketed DNS name must be rejected")
                .kind(),
            io::ErrorKind::InvalidInput
        );
    }
}
