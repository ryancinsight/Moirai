//! Async TLS client for the Moirai runtime.
//!
//! Drives the sans-I/O [`rustls`] state machine (via the runtime-agnostic
//! [`futures_rustls`] adapter) over a Moirai async socket — **no Tokio**. Moirai's
//! [`moirai_async::io::AsyncRead`]/[`AsyncWrite`](moirai_async::io::AsyncWrite)
//! traits are signature-identical to `futures_io`, so the bridge is two zero-cost
//! newtypes. Rustls handles record framing and delegates cryptography to
//! `moirai-crypto`.
//!
//! ```no_run
//! # async fn ex<S: moirai_async::io::AsyncRead + moirai_async::io::AsyncWrite + Unpin>(sock: S) {
//! use moirai_tls::{TlsConnector, TlsServerName};
//! let connector = TlsConnector::with_webpki_roots();
//! let domain = TlsServerName::new("example.com").unwrap();
//! let _tls = connector.handshake(domain, sock).await.unwrap();
//! # }
//! ```
//!
//! # Moirai types and the raw `rustls` surface
//!
//! Every `rustls`, `rustls-pki-types` and `futures-rustls` type on this
//! crate's API has a Moirai-owned counterpart that wraps it and converts both
//! ways (`from_rustls`/`into_rustls` and `From`):
//!
//! | Raw type | Moirai type |
//! | --- | --- |
//! | [`ServerName`] | [`TlsServerName`] |
//! | `CertificateDer` | [`TlsCertificate`] |
//! | `PrivateKeyDer` | [`TlsPrivateKey`] |
//! | [`rustls::RootCertStore`] | [`TlsRootStore`] |
//! | `Arc<`[`rustls::ClientConfig`]`>` | [`TlsClientConfig`] |
//! | `Arc<`[`rustls::ServerConfig`]`>` | [`TlsServerConfig`] |
//! | [`TlsStream`] | [`TlsClientStream`] |
//! | `futures_rustls::TlsAcceptor` | [`TlsAcceptor`] |
//! | `rustls::Error`, `InvalidDnsNameError`, `pem::Error` | [`TlsError`] |
//!
//! [`TlsConnector::handshake`], [`TlsConnector::from_client_config`] and
//! [`TlsClientConfig::with_roots`] are the Moirai-typed forms of
//! [`TlsConnector::connect`], [`TlsConnector::from_config`] and
//! [`client_config_with_roots`]. The raw re-exports ([`rustls`],
//! [`ServerName`], [`TlsStream`]) stay for now and move behind a
//! `rustls-compat` feature in 0.21.0 (see `docs/roadmap-1.0.md`).

#![forbid(unsafe_code)]
#![deny(missing_docs)]

use std::io;
use std::sync::{Arc, LazyLock, OnceLock};

use futures_rustls::TlsConnector as RustlsConnector;
use futures_rustls::rustls::client::WebPkiServerVerifier;
use futures_rustls::rustls::crypto::CryptoProvider;
use futures_rustls::rustls::{ClientConfig, ConfigBuilder, RootCertStore, WantsVerifier};
use moirai_async::io::{AsyncRead as MoiraiRead, AsyncWrite as MoiraiWrite};

mod config;
mod error;
mod name;
mod pki;
mod stream;

pub use config::{TlsClientConfig, TlsServerConfig};
pub use error::{TlsError, TlsErrorKind};
pub use name::TlsServerName;
pub use pki::{TlsCertificate, TlsPrivateKey, TlsRootStore};
pub use stream::{TlsAcceptor, TlsClientStream, TlsServerStream};

/// Re-export of the underlying `rustls` types (config, crypto, errors).
pub use futures_rustls::rustls;
/// Server name used for SNI and certificate validation.
pub use rustls_pki_types::ServerName;

pub use moirai_async::io::compat::{ToFuturesIo, ToMoiraiIo};

/// A negotiated client-side TLS stream over a Moirai async socket `S`.
///
/// Implements Moirai's [`AsyncRead`](moirai_async::io::AsyncRead) and
/// [`AsyncWrite`](moirai_async::io::AsyncWrite), so upper layers (HTTP) treat it
/// exactly like a plaintext socket. [`TlsClientStream`] is the Moirai-owned
/// wrapper; it converts to and from this alias at no cost.
pub type TlsStream<S> = ToMoiraiIo<futures_rustls::client::TlsStream<ToFuturesIo<S>>>;

/// Client TLS connector wrapping a shared [`rustls::ClientConfig`].
#[derive(Clone)]
pub struct TlsConnector {
    inner: Connector,
}

#[derive(Clone)]
enum Connector {
    Configured(RustlsConnector),
    WebPki(Arc<OnceLock<RustlsConnector>>),
}

pub(crate) static PROVIDER: LazyLock<Arc<CryptoProvider>> =
    LazyLock::new(|| Arc::new(moirai_crypto::provider()));

pub(crate) static WEBPKI_VERIFIER: LazyLock<Arc<WebPkiServerVerifier>> = LazyLock::new(|| {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    WebPkiServerVerifier::builder_with_provider(Arc::new(roots), Arc::clone(&PROVIDER))
        .build()
        .expect("embedded Mozilla root store is non-empty")
});

impl TlsConnector {
    /// Build a connector from an existing `rustls` client configuration.
    /// [`from_client_config`](Self::from_client_config) is the Moirai-typed form.
    #[must_use]
    pub fn from_config(config: Arc<ClientConfig>) -> Self {
        Self {
            inner: Connector::Configured(RustlsConnector::from(config)),
        }
    }

    /// Build a connector from a Moirai client configuration.
    ///
    /// ```
    /// use moirai_tls::{TlsClientConfig, TlsConnector, TlsRootStore};
    ///
    /// let config = TlsClientConfig::with_roots(TlsRootStore::with_webpki_roots());
    /// let _connector = TlsConnector::from_client_config(config);
    /// ```
    #[must_use]
    pub fn from_client_config(config: TlsClientConfig) -> Self {
        Self::from_config(config.into_rustls())
    }

    /// Build a connector trusting the Mozilla root CA set ([`webpki_roots`]),
    /// using the pure-Rust Moirai provider and safe default protocol versions.
    /// The first connection initializes the configuration. Clones share its
    /// session cache, while independently created connectors have separate caches.
    #[must_use]
    pub fn with_webpki_roots() -> Self {
        Self {
            inner: Connector::WebPki(Arc::new(OnceLock::new())),
        }
    }

    /// Perform the TLS handshake over `stream`, validating the peer certificate
    /// against `domain`. Returns a [`TlsStream`] exposing Moirai async I/O.
    ///
    /// # Errors
    /// Propagates handshake, certificate-validation, and underlying socket errors.
    pub async fn connect<S>(
        &self,
        domain: ServerName<'static>,
        stream: S,
    ) -> io::Result<TlsStream<S>>
    where
        S: MoiraiRead + MoiraiWrite + Unpin,
    {
        let raw = self
            .connector()
            .connect(domain, ToFuturesIo(stream))
            .await?;
        Ok(ToMoiraiIo(raw))
    }

    /// Perform the TLS handshake over `stream`, validating the peer certificate
    /// against `name`. The Moirai-typed form of [`connect`](Self::connect).
    ///
    /// # Errors
    /// Propagates handshake, certificate-validation, and underlying socket errors.
    ///
    /// ```no_run
    /// # async fn example(socket: moirai_async::net::TcpStream) -> std::io::Result<()> {
    /// use moirai_tls::{TlsConnector, TlsServerName};
    ///
    /// let _tls = TlsConnector::with_webpki_roots()
    ///     .handshake(TlsServerName::new("example.com")?, socket)
    ///     .await?;
    /// # Ok(()) }
    /// ```
    pub async fn handshake<S>(
        &self,
        name: TlsServerName,
        stream: S,
    ) -> io::Result<TlsClientStream<S>>
    where
        S: MoiraiRead + MoiraiWrite + Unpin,
    {
        self.connect(name.into_rustls(), stream)
            .await
            .map(TlsClientStream::from_rustls)
    }

    fn connector(&self) -> &RustlsConnector {
        match &self.inner {
            Connector::Configured(connector) => connector,
            Connector::WebPki(connector) => connector.get_or_init(|| {
                RustlsConnector::from(TlsClientConfig::with_webpki_roots().into_rustls())
            }),
        }
    }
}

/// Same as [`TlsConnector::from_client_config`].
///
/// ```
/// use moirai_tls::{TlsClientConfig, TlsConnector};
///
/// let _connector = TlsConnector::from(TlsClientConfig::with_webpki_roots());
/// ```
impl From<TlsClientConfig> for TlsConnector {
    fn from(config: TlsClientConfig) -> Self {
        Self::from_client_config(config)
    }
}

/// Construct a pure-Rust Moirai-backed [`ClientConfig`] with safe default
/// protocol versions trusting `roots`. Uses [`moirai_crypto::provider`] instead
/// of `ring` — zero C dependencies. Shared by [`TlsConnector::with_webpki_roots`]
/// and tests that supply a custom root (self-signed) store.
/// [`TlsClientConfig::with_roots`] is the Moirai-typed form.
#[must_use]
pub fn client_config_with_roots(roots: RootCertStore) -> ClientConfig {
    client_builder()
        .with_root_certificates(roots)
        .with_no_client_auth()
}

pub(crate) fn client_builder() -> ConfigBuilder<ClientConfig, WantsVerifier> {
    ClientConfig::builder_with_provider(Arc::clone(&PROVIDER))
        .with_safe_default_protocol_versions()
        .expect("moirai-crypto provider supports safe default protocol versions")
}

#[cfg(test)]
mod tests {
    use super::{Connector, TlsConnector};

    #[test]
    fn webpki_connectors_build_lazily_and_clones_share_their_configuration() {
        let first = TlsConnector::with_webpki_roots();
        let second = TlsConnector::with_webpki_roots();
        let clone = first.clone();
        let Connector::WebPki(first_cell) = &first.inner else {
            panic!("expected the default WebPKI connector");
        };
        let Connector::WebPki(second_cell) = &second.inner else {
            panic!("expected an independent default WebPKI connector");
        };
        assert!(first_cell.get().is_none());
        assert!(std::ptr::eq(first.connector(), clone.connector()));
        assert!(second_cell.get().is_none());
        assert!(!std::ptr::eq(first.connector(), second.connector()));
    }
}
