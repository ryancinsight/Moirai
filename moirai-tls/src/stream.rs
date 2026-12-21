//! Moirai-owned negotiated TLS streams and the server acceptor.

use std::io::{self, IoSlice};
use std::pin::Pin;
use std::task::{Context, Poll};

use moirai_async::io::{AsyncRead, AsyncWrite};

use crate::{TlsCertificate, TlsServerConfig, TlsStream, ToFuturesIo, ToMoiraiIo};

/// The raw server stream that [`TlsServerStream`] wraps.
type RawServerStream<S> = ToMoiraiIo<futures_rustls::server::TlsStream<ToFuturesIo<S>>>;

/// Copy a negotiated peer chain into Moirai certificates.
fn certificates(
    chain: Option<&[rustls_pki_types::CertificateDer<'static>]>,
) -> Option<Vec<TlsCertificate>> {
    chain.map(|chain| {
        chain
            .iter()
            .cloned()
            .map(TlsCertificate::from_rustls)
            .collect()
    })
}

/// Delegate Moirai async I/O to the wrapped raw stream (field `0`).
macro_rules! delegate_async_io {
    ($stream:ident) => {
        impl<S: AsyncRead + AsyncWrite + Unpin> AsyncRead for $stream<S> {
            #[inline]
            fn poll_read(
                self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &mut [u8],
            ) -> Poll<io::Result<usize>> {
                AsyncRead::poll_read(Pin::new(&mut self.get_mut().0), cx, buf)
            }
        }

        impl<S: AsyncRead + AsyncWrite + Unpin> AsyncWrite for $stream<S> {
            #[inline]
            fn poll_write(
                self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                buf: &[u8],
            ) -> Poll<io::Result<usize>> {
                AsyncWrite::poll_write(Pin::new(&mut self.get_mut().0), cx, buf)
            }

            #[inline]
            fn poll_write_vectored(
                self: Pin<&mut Self>,
                cx: &mut Context<'_>,
                bufs: &[IoSlice<'_>],
            ) -> Poll<io::Result<usize>> {
                AsyncWrite::poll_write_vectored(Pin::new(&mut self.get_mut().0), cx, bufs)
            }

            #[inline]
            fn is_write_vectored(&self) -> bool {
                self.0.is_write_vectored()
            }

            #[inline]
            fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
                AsyncWrite::poll_flush(Pin::new(&mut self.get_mut().0), cx)
            }

            #[inline]
            fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
                AsyncWrite::poll_shutdown(Pin::new(&mut self.get_mut().0), cx)
            }
        }
    };
}

/// A negotiated client-side TLS stream over a Moirai async socket `S`.
///
/// Returned by [`TlsConnector::handshake`](crate::TlsConnector::handshake).
/// Implements Moirai's [`AsyncRead`] and [`AsyncWrite`], so upper layers
/// treat it like a plaintext socket. Wraps the raw [`TlsStream`] alias;
/// [`from_rustls`](Self::from_rustls), [`into_rustls`](Self::into_rustls) and
/// the `From` impls convert both ways at no cost.
///
/// ```no_run
/// # async fn example(socket: moirai_async::net::TcpStream) -> std::io::Result<()> {
/// use moirai_async::io::AsyncWriteExt;
/// use moirai_tls::{TlsClientStream, TlsConnector, TlsServerName};
///
/// let connector = TlsConnector::with_webpki_roots();
/// let mut tls: TlsClientStream<_> = connector
///     .handshake(TlsServerName::new("example.com")?, socket)
///     .await?;
/// tls.write_all(b"GET / HTTP/1.1\r\nHost: example.com\r\n\r\n").await?;
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct TlsClientStream<S>(TlsStream<S>);

impl<S> TlsClientStream<S> {
    /// The underlying socket.
    ///
    /// ```no_run
    /// # async fn example(tls: moirai_tls::TlsClientStream<moirai_async::net::TcpStream>) {
    /// let _peer = tls.get_ref().peer_addr();
    /// # }
    /// ```
    #[must_use]
    pub fn get_ref(&self) -> &S {
        &self.0.0.get_ref().0.0
    }

    /// The underlying socket, mutably. Reading or writing it directly
    /// corrupts the TLS session.
    ///
    /// ```no_run
    /// # fn example(mut tls: moirai_tls::TlsClientStream<moirai_async::net::TcpStream>) {
    /// let _socket = tls.get_mut();
    /// # }
    /// ```
    #[must_use]
    pub fn get_mut(&mut self) -> &mut S {
        &mut self.0.0.get_mut().0.0
    }

    /// The ALPN protocol the server selected, if any.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsClientStream<moirai_async::net::TcpStream>) {
    /// if tls.alpn_protocol() == Some(b"http/1.1") { /* ... */ }
    /// # }
    /// ```
    #[must_use]
    pub fn alpn_protocol(&self) -> Option<&[u8]> {
        self.0.0.get_ref().1.alpn_protocol()
    }

    /// The certificate chain the server presented, leaf first, as copies of
    /// the DER bytes.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsClientStream<moirai_async::net::TcpStream>) {
    /// if let Some(chain) = tls.peer_certificates() {
    ///     let _leaf = chain.first().map(moirai_tls::TlsCertificate::as_der);
    /// }
    /// # }
    /// ```
    #[must_use]
    pub fn peer_certificates(&self) -> Option<Vec<TlsCertificate>> {
        certificates(self.0.0.get_ref().1.peer_certificates())
    }

    /// Wrap the raw stream that [`TlsConnector::connect`](crate::TlsConnector::connect) returns.
    ///
    /// ```no_run
    /// # async fn example(socket: moirai_async::net::TcpStream) -> std::io::Result<()> {
    /// use moirai_tls::{ServerName, TlsClientStream, TlsConnector};
    ///
    /// let raw = TlsConnector::with_webpki_roots()
    ///     .connect(ServerName::try_from("example.com").unwrap(), socket)
    ///     .await?;
    /// let _tls = TlsClientStream::from_rustls(raw);
    /// # Ok(()) }
    /// ```
    #[must_use]
    pub const fn from_rustls(stream: TlsStream<S>) -> Self {
        Self(stream)
    }

    /// Unwrap the raw stream.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsClientStream<moirai_async::net::TcpStream>) {
    /// let _raw: moirai_tls::TlsStream<_> = tls.into_rustls();
    /// # }
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> TlsStream<S> {
        self.0
    }
}

delegate_async_io!(TlsClientStream);

/// Same as [`TlsClientStream::from_rustls`].
///
/// ```no_run
/// # fn example(raw: moirai_tls::TlsStream<moirai_async::net::TcpStream>) {
/// let _tls = moirai_tls::TlsClientStream::from(raw);
/// # }
/// ```
impl<S> From<TlsStream<S>> for TlsClientStream<S> {
    fn from(stream: TlsStream<S>) -> Self {
        Self(stream)
    }
}

/// Same as [`TlsClientStream::into_rustls`].
///
/// ```no_run
/// # fn example(tls: moirai_tls::TlsClientStream<moirai_async::net::TcpStream>) {
/// let _raw = moirai_tls::TlsStream::from(tls);
/// # }
/// ```
impl<S> From<TlsClientStream<S>> for TlsStream<S> {
    fn from(stream: TlsClientStream<S>) -> Self {
        stream.0
    }
}

/// A negotiated server-side TLS stream over a Moirai async socket `S`.
///
/// Returned by [`TlsAcceptor::accept`]. Implements Moirai's [`AsyncRead`]
/// and [`AsyncWrite`]. [`from_rustls`](Self::from_rustls) and
/// [`into_rustls`](Self::into_rustls) convert to and from the
/// `futures-rustls` server stream at no cost.
///
/// ```no_run
/// # async fn example(acceptor: moirai_tls::TlsAcceptor, socket: moirai_async::net::TcpStream) -> std::io::Result<()> {
/// use moirai_async::io::AsyncReadExt;
///
/// let mut tls = acceptor.accept(socket).await?;
/// let mut request = [0u8; 16];
/// let _read = tls.read(&mut request).await?;
/// # Ok(()) }
/// ```
#[derive(Debug)]
pub struct TlsServerStream<S>(RawServerStream<S>);

impl<S> TlsServerStream<S> {
    /// The underlying socket.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsServerStream<moirai_async::net::TcpStream>) {
    /// let _peer = tls.get_ref().peer_addr();
    /// # }
    /// ```
    #[must_use]
    pub fn get_ref(&self) -> &S {
        &self.0.0.get_ref().0.0
    }

    /// The underlying socket, mutably. Reading or writing it directly
    /// corrupts the TLS session.
    ///
    /// ```no_run
    /// # fn example(mut tls: moirai_tls::TlsServerStream<moirai_async::net::TcpStream>) {
    /// let _socket = tls.get_mut();
    /// # }
    /// ```
    #[must_use]
    pub fn get_mut(&mut self) -> &mut S {
        &mut self.0.0.get_mut().0.0
    }

    /// The ALPN protocol this server selected, if any.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsServerStream<moirai_async::net::TcpStream>) {
    /// let _protocol = tls.alpn_protocol();
    /// # }
    /// ```
    #[must_use]
    pub fn alpn_protocol(&self) -> Option<&[u8]> {
        self.0.0.get_ref().1.alpn_protocol()
    }

    /// The SNI host name the client sent, if any.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsServerStream<moirai_async::net::TcpStream>) {
    /// let _host = tls.server_name();
    /// # }
    /// ```
    #[must_use]
    pub fn server_name(&self) -> Option<&str> {
        self.0.0.get_ref().1.server_name()
    }

    /// The certificate chain the client presented, leaf first, as copies of
    /// the DER bytes. `None` unless the configuration asks for client
    /// certificates, which [`TlsServerConfig::new`] does not.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsServerStream<moirai_async::net::TcpStream>) {
    /// assert!(tls.peer_certificates().is_none());
    /// # }
    /// ```
    #[must_use]
    pub fn peer_certificates(&self) -> Option<Vec<TlsCertificate>> {
        certificates(self.0.0.get_ref().1.peer_certificates())
    }

    /// Wrap a raw `futures-rustls` server stream.
    ///
    /// ```no_run
    /// # fn example(raw: futures_rustls::server::TlsStream<moirai_tls::ToFuturesIo<moirai_async::net::TcpStream>>) {
    /// use moirai_tls::{TlsServerStream, ToMoiraiIo};
    ///
    /// let _tls = TlsServerStream::from_rustls(ToMoiraiIo(raw));
    /// # }
    /// ```
    #[must_use]
    pub const fn from_rustls(
        stream: ToMoiraiIo<futures_rustls::server::TlsStream<ToFuturesIo<S>>>,
    ) -> Self {
        Self(stream)
    }

    /// Unwrap the raw `futures-rustls` server stream.
    ///
    /// ```no_run
    /// # fn example(tls: moirai_tls::TlsServerStream<moirai_async::net::TcpStream>) {
    /// let _raw = tls.into_rustls().0;
    /// # }
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> ToMoiraiIo<futures_rustls::server::TlsStream<ToFuturesIo<S>>> {
        self.0
    }
}

delegate_async_io!(TlsServerStream);

/// Same as [`TlsServerStream::from_rustls`].
///
/// ```no_run
/// # fn example(raw: futures_rustls::server::TlsStream<moirai_tls::ToFuturesIo<moirai_async::net::TcpStream>>) {
/// let _tls = moirai_tls::TlsServerStream::from(moirai_tls::ToMoiraiIo(raw));
/// # }
/// ```
impl<S> From<RawServerStream<S>> for TlsServerStream<S> {
    fn from(stream: RawServerStream<S>) -> Self {
        Self(stream)
    }
}

/// Same as [`TlsServerStream::into_rustls`].
///
/// ```no_run
/// # fn example(tls: moirai_tls::TlsServerStream<moirai_async::net::TcpStream>) {
/// let _raw = moirai_tls::ToMoiraiIo::from(tls);
/// # }
/// ```
impl<S> From<TlsServerStream<S>> for RawServerStream<S> {
    fn from(stream: TlsServerStream<S>) -> Self {
        stream.0
    }
}

/// Server TLS acceptor sharing one [`TlsServerConfig`].
///
/// ```
/// use moirai_tls::{TlsAcceptor, TlsCertificate, TlsPrivateKey, TlsServerConfig};
///
/// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// let acceptor = TlsAcceptor::from(TlsServerConfig::new(chain, key).unwrap());
/// let _shared = acceptor.clone();
/// ```
#[derive(Clone)]
pub struct TlsAcceptor(futures_rustls::TlsAcceptor);

impl TlsAcceptor {
    /// An acceptor presenting `config`'s identity.
    ///
    /// ```
    /// use moirai_tls::{TlsAcceptor, TlsCertificate, TlsPrivateKey, TlsServerConfig};
    ///
    /// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    /// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
    /// let _acceptor = TlsAcceptor::new(TlsServerConfig::new(chain, key).unwrap());
    /// ```
    #[must_use]
    pub fn new(config: TlsServerConfig) -> Self {
        Self(futures_rustls::TlsAcceptor::from(config.into_rustls()))
    }

    /// Perform the server side of the TLS handshake over `stream`.
    ///
    /// # Errors
    /// Propagates handshake and underlying socket errors.
    ///
    /// ```no_run
    /// # async fn example(acceptor: moirai_tls::TlsAcceptor, listener: moirai_async::net::TcpListener) -> std::io::Result<()> {
    /// let (socket, _peer) = listener.accept().await?;
    /// let _tls = acceptor.accept(socket).await?;
    /// # Ok(()) }
    /// ```
    pub async fn accept<S>(&self, stream: S) -> io::Result<TlsServerStream<S>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let raw = self.0.accept(ToFuturesIo(stream)).await?;
        Ok(TlsServerStream(ToMoiraiIo(raw)))
    }

    /// Wrap a `futures-rustls` acceptor.
    ///
    /// ```
    /// # use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
    /// # let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    /// # let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
    /// # let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
    /// # let config = TlsServerConfig::new(chain, key).unwrap();
    /// use moirai_tls::TlsAcceptor;
    ///
    /// let raw = futures_rustls::TlsAcceptor::from(config.into_rustls());
    /// let _acceptor = TlsAcceptor::from_rustls(raw);
    /// ```
    #[must_use]
    pub const fn from_rustls(acceptor: futures_rustls::TlsAcceptor) -> Self {
        Self(acceptor)
    }

    /// Unwrap the `futures-rustls` acceptor.
    ///
    /// ```
    /// # use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
    /// # let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    /// # let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
    /// # let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
    /// # let config = TlsServerConfig::new(chain, key).unwrap();
    /// use moirai_tls::TlsAcceptor;
    ///
    /// let _raw: futures_rustls::TlsAcceptor = TlsAcceptor::new(config).into_rustls();
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> futures_rustls::TlsAcceptor {
        self.0
    }
}

/// Same as [`TlsAcceptor::new`].
///
/// ```
/// # use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
/// # let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// # let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// # let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// # let config = TlsServerConfig::new(chain, key).unwrap();
/// let _acceptor = moirai_tls::TlsAcceptor::from(config);
/// ```
impl From<TlsServerConfig> for TlsAcceptor {
    fn from(config: TlsServerConfig) -> Self {
        Self::new(config)
    }
}

/// Same as [`TlsAcceptor::from_rustls`].
///
/// ```
/// # use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
/// # let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// # let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// # let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// # let config = TlsServerConfig::new(chain, key).unwrap();
/// let raw = futures_rustls::TlsAcceptor::from(config.into_rustls());
/// let _acceptor = moirai_tls::TlsAcceptor::from(raw);
/// ```
impl From<futures_rustls::TlsAcceptor> for TlsAcceptor {
    fn from(acceptor: futures_rustls::TlsAcceptor) -> Self {
        Self(acceptor)
    }
}

/// Same as [`TlsAcceptor::into_rustls`].
///
/// ```
/// # use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
/// # let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// # let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// # let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// # let config = TlsServerConfig::new(chain, key).unwrap();
/// let _raw = futures_rustls::TlsAcceptor::from(moirai_tls::TlsAcceptor::new(config));
/// ```
impl From<TlsAcceptor> for futures_rustls::TlsAcceptor {
    fn from(acceptor: TlsAcceptor) -> Self {
        acceptor.0
    }
}
