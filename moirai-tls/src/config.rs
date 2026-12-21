//! Moirai-owned client and server TLS configurations.

use std::sync::Arc;

use futures_rustls::rustls::{ClientConfig, ServerConfig};

use crate::{
    PROVIDER, TlsCertificate, TlsError, TlsErrorKind, TlsPrivateKey, TlsRootStore, WEBPKI_VERIFIER,
    client_builder, client_config_with_roots,
};

/// A shared client TLS configuration.
///
/// Built on the pure-Rust [`moirai_crypto::provider`] with safe default
/// protocol versions. Wraps `Arc<`[`rustls::ClientConfig`](crate::rustls::ClientConfig)`>`;
/// [`from_rustls`](Self::from_rustls), [`into_rustls`](Self::into_rustls) and
/// the `From` impls convert both ways. Clones share one configuration and its
/// session cache.
///
/// ```
/// use moirai_tls::{TlsClientConfig, TlsConnector};
///
/// let config = TlsClientConfig::with_webpki_roots().with_alpn_protocols(&[b"http/1.1"]).unwrap();
/// let _connector = TlsConnector::from_client_config(config);
/// ```
#[derive(Clone, Debug)]
pub struct TlsClientConfig(Arc<ClientConfig>);

impl TlsClientConfig {
    /// Trust exactly `roots`, without client authentication.
    ///
    /// ```
    /// use moirai_tls::{TlsClientConfig, TlsRootStore};
    ///
    /// let config = TlsClientConfig::with_roots(TlsRootStore::empty());
    /// assert_eq!(config.alpn_protocols().count(), 0);
    /// ```
    #[must_use]
    pub fn with_roots(roots: TlsRootStore) -> Self {
        Self::from(client_config_with_roots(roots.into_rustls()))
    }

    /// Trust the Mozilla root CA set ([`webpki_roots`]), without client
    /// authentication. The parsed roots are shared by every such config.
    ///
    /// ```
    /// use moirai_tls::TlsClientConfig;
    ///
    /// let _config = TlsClientConfig::with_webpki_roots();
    /// ```
    #[must_use]
    pub fn with_webpki_roots() -> Self {
        Self(Arc::new(
            client_builder()
                .with_webpki_verifier(Arc::clone(&WEBPKI_VERIFIER))
                .with_no_client_auth(),
        ))
    }

    /// Offer `protocols` through ALPN, most preferred first, replacing any
    /// earlier list. A configuration shared with clones is copied first. An
    /// empty list turns ALPN off.
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidAlpnProtocol`] when a protocol name is
    /// empty or longer than 255 bytes, or when the encoded list (each name
    /// plus its one-byte length) exceeds 65,535 bytes.
    ///
    /// ```
    /// use moirai_tls::{TlsClientConfig, TlsErrorKind};
    ///
    /// let config = TlsClientConfig::with_webpki_roots()
    ///     .with_alpn_protocols(&[b"h2", b"http/1.1"])
    ///     .unwrap();
    /// assert!(config.alpn_protocols().eq([&b"h2"[..], b"http/1.1"]));
    ///
    /// let error = config.with_alpn_protocols(&[b""]).unwrap_err();
    /// assert_eq!(error.kind(), TlsErrorKind::InvalidAlpnProtocol);
    /// ```
    pub fn with_alpn_protocols(mut self, protocols: &[&[u8]]) -> Result<Self, TlsError> {
        Arc::make_mut(&mut self.0).alpn_protocols = alpn_list(protocols)?;
        Ok(self)
    }

    /// The ALPN protocols offered, most preferred first.
    ///
    /// ```
    /// use moirai_tls::TlsClientConfig;
    ///
    /// assert_eq!(TlsClientConfig::with_webpki_roots().alpn_protocols().len(), 0);
    /// ```
    pub fn alpn_protocols(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        self.0.alpn_protocols.iter().map(Vec::as_slice)
    }

    /// Wrap a shared `rustls` client configuration.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use moirai_tls::{TlsClientConfig, TlsRootStore};
    ///
    /// let raw = TlsClientConfig::with_roots(TlsRootStore::empty()).into_rustls();
    /// let config = TlsClientConfig::from_rustls(Arc::clone(&raw));
    /// assert!(Arc::ptr_eq(&config.into_rustls(), &raw));
    /// ```
    #[must_use]
    pub const fn from_rustls(config: Arc<ClientConfig>) -> Self {
        Self(config)
    }

    /// Unwrap the shared `rustls` client configuration.
    ///
    /// ```
    /// use moirai_tls::TlsClientConfig;
    ///
    /// let raw = TlsClientConfig::with_webpki_roots().with_alpn_protocols(&[b"h2"]).unwrap().into_rustls();
    /// assert_eq!(raw.alpn_protocols, [b"h2".to_vec()]);
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> Arc<ClientConfig> {
        self.0
    }
}

/// Same as [`TlsClientConfig::from_rustls`].
///
/// ```
/// use std::sync::Arc;
/// use moirai_tls::{TlsClientConfig, TlsRootStore};
///
/// let raw = TlsClientConfig::with_roots(TlsRootStore::empty()).into_rustls();
/// let _config = TlsClientConfig::from(raw);
/// ```
impl From<Arc<ClientConfig>> for TlsClientConfig {
    fn from(config: Arc<ClientConfig>) -> Self {
        Self(config)
    }
}

/// Wraps an owned `rustls` client configuration in a new `Arc`.
///
/// ```
/// use moirai_tls::{TlsClientConfig, TlsRootStore, client_config_with_roots};
///
/// let raw = client_config_with_roots(TlsRootStore::empty().into_rustls());
/// let _config = TlsClientConfig::from(raw);
/// ```
impl From<ClientConfig> for TlsClientConfig {
    fn from(config: ClientConfig) -> Self {
        Self(Arc::new(config))
    }
}

/// Same as [`TlsClientConfig::into_rustls`].
///
/// ```
/// use std::sync::Arc;
/// use moirai_tls::{TlsClientConfig, rustls::ClientConfig};
///
/// let _raw: Arc<ClientConfig> = TlsClientConfig::with_webpki_roots().into();
/// ```
impl From<TlsClientConfig> for Arc<ClientConfig> {
    fn from(config: TlsClientConfig) -> Self {
        config.0
    }
}

/// A shared server TLS configuration.
///
/// Built on the pure-Rust [`moirai_crypto::provider`] with safe default
/// protocol versions and no client authentication. Wraps
/// `Arc<`[`rustls::ServerConfig`](crate::rustls::ServerConfig)`>`;
/// [`from_rustls`](Self::from_rustls), [`into_rustls`](Self::into_rustls) and
/// the `From` impls convert both ways.
///
/// ```
/// use moirai_tls::{TlsAcceptor, TlsCertificate, TlsPrivateKey, TlsServerConfig};
///
/// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// let config = TlsServerConfig::new(chain, key).unwrap();
/// let _acceptor = TlsAcceptor::new(config);
/// ```
#[derive(Clone, Debug)]
pub struct TlsServerConfig(Arc<ServerConfig>);

impl TlsServerConfig {
    /// Present `certificates` (leaf first) and sign with `key`.
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidCertificate`] when `certificates` is
    /// empty, and [`TlsErrorKind::Config`] when the provider cannot load
    /// `key`.
    ///
    /// # Panics
    /// Never: the Moirai provider supports the safe default protocol versions.
    ///
    /// ```
    /// use moirai_tls::{TlsErrorKind, TlsPrivateKey, TlsServerConfig};
    ///
    /// let key = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&key).unwrap();
    /// let error = TlsServerConfig::new(Vec::new(), key).unwrap_err();
    /// assert_eq!(error.kind(), TlsErrorKind::InvalidCertificate);
    /// ```
    pub fn new(certificates: Vec<TlsCertificate>, key: TlsPrivateKey) -> Result<Self, TlsError> {
        if certificates.is_empty() {
            return Err(TlsError::new(TlsErrorKind::InvalidCertificate));
        }
        let chain = certificates
            .into_iter()
            .map(TlsCertificate::into_rustls)
            .collect();
        ServerConfig::builder_with_provider(Arc::clone(&PROVIDER))
            .with_safe_default_protocol_versions()
            .expect("moirai-crypto provider supports safe default protocol versions")
            .with_no_client_auth()
            .with_single_cert(chain, key.into_rustls())
            .map(|config| Self(Arc::new(config)))
            .map_err(|error| TlsError::rustls(TlsErrorKind::Config, error))
    }

    /// Accept `protocols` through ALPN, most preferred first, replacing any
    /// earlier list. A configuration shared with clones is copied first. An
    /// empty list turns ALPN off.
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidAlpnProtocol`] when a protocol name is
    /// empty or longer than 255 bytes, or when the encoded list (each name
    /// plus its one-byte length) exceeds 65,535 bytes.
    ///
    /// ```
    /// use moirai_tls::{TlsCertificate, TlsErrorKind, TlsPrivateKey, TlsServerConfig};
    ///
    /// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    /// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
    /// let config = TlsServerConfig::new(chain, key)
    ///     .unwrap()
    ///     .with_alpn_protocols(&[b"http/1.1"])
    ///     .unwrap();
    /// assert!(config.alpn_protocols().eq([&b"http/1.1"[..]]));
    ///
    /// let error = config.with_alpn_protocols(&[&[b'x'; 256]]).unwrap_err();
    /// assert_eq!(error.kind(), TlsErrorKind::InvalidAlpnProtocol);
    /// ```
    pub fn with_alpn_protocols(mut self, protocols: &[&[u8]]) -> Result<Self, TlsError> {
        Arc::make_mut(&mut self.0).alpn_protocols = alpn_list(protocols)?;
        Ok(self)
    }

    /// The ALPN protocols accepted, most preferred first.
    ///
    /// ```
    /// use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
    ///
    /// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    /// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
    /// assert_eq!(TlsServerConfig::new(chain, key).unwrap().alpn_protocols().len(), 0);
    /// ```
    pub fn alpn_protocols(&self) -> impl ExactSizeIterator<Item = &[u8]> {
        self.0.alpn_protocols.iter().map(Vec::as_slice)
    }

    /// Wrap a shared `rustls` server configuration.
    ///
    /// ```
    /// use std::sync::Arc;
    /// use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
    ///
    /// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    /// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
    /// let raw = TlsServerConfig::new(chain, key).unwrap().into_rustls();
    /// let config = TlsServerConfig::from_rustls(Arc::clone(&raw));
    /// assert!(Arc::ptr_eq(&config.into_rustls(), &raw));
    /// ```
    #[must_use]
    pub const fn from_rustls(config: Arc<ServerConfig>) -> Self {
        Self(config)
    }

    /// Unwrap the shared `rustls` server configuration.
    ///
    /// ```
    /// use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
    ///
    /// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
    /// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
    /// let raw = TlsServerConfig::new(chain, key).unwrap().with_alpn_protocols(&[b"h2"]).unwrap().into_rustls();
    /// assert_eq!(raw.alpn_protocols, [b"h2".to_vec()]);
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> Arc<ServerConfig> {
        self.0
    }
}

/// Same as [`TlsServerConfig::from_rustls`].
///
/// ```
/// use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
///
/// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// let raw = TlsServerConfig::new(chain, key).unwrap().into_rustls();
/// let _config = TlsServerConfig::from(raw);
/// ```
impl From<Arc<ServerConfig>> for TlsServerConfig {
    fn from(config: Arc<ServerConfig>) -> Self {
        Self(config)
    }
}

/// Wraps an owned `rustls` server configuration in a new `Arc`.
///
/// ```
/// use std::sync::Arc;
/// use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig};
///
/// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// let raw = TlsServerConfig::new(chain, key).unwrap().into_rustls();
/// let _config = TlsServerConfig::from(Arc::unwrap_or_clone(raw));
/// ```
impl From<ServerConfig> for TlsServerConfig {
    fn from(config: ServerConfig) -> Self {
        Self(Arc::new(config))
    }
}

/// Same as [`TlsServerConfig::into_rustls`].
///
/// ```
/// use std::sync::Arc;
/// use moirai_tls::{TlsCertificate, TlsPrivateKey, TlsServerConfig, rustls::ServerConfig};
///
/// let fixture = |name: &str| std::fs::read(format!("{}/../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"))).unwrap();
/// let chain = TlsCertificate::chain_from_pem(&fixture("localhost-cert.pem")).unwrap();
/// let key = TlsPrivateKey::from_pem(&fixture("localhost-key.pem")).unwrap();
/// let _raw: Arc<ServerConfig> = TlsServerConfig::new(chain, key).unwrap().into();
/// ```
impl From<TlsServerConfig> for Arc<ServerConfig> {
    fn from(config: TlsServerConfig) -> Self {
        config.0
    }
}

/// The longest ALPN protocol name: its length travels in one byte.
const MAX_ALPN_PROTOCOL_LEN: usize = u8::MAX as usize;

/// The longest encoded ALPN protocol list: its length travels in two bytes.
const MAX_ALPN_LIST_LEN: usize = u16::MAX as usize;

/// Copy `protocols` after checking them against RFC 7301's wire limits, which
/// `rustls` assumes rather than checks: an empty name panics its encoder in
/// debug builds and an oversized one corrupts the `ClientHello`.
fn alpn_list(protocols: &[&[u8]]) -> Result<Vec<Vec<u8>>, TlsError> {
    let mut encoded_len = 0usize;
    for protocol in protocols {
        if protocol.is_empty() {
            return Err(TlsError::detail(
                TlsErrorKind::InvalidAlpnProtocol,
                "empty protocol name",
            ));
        }
        if protocol.len() > MAX_ALPN_PROTOCOL_LEN {
            return Err(TlsError::detail(
                TlsErrorKind::InvalidAlpnProtocol,
                "protocol name longer than 255 bytes",
            ));
        }
        encoded_len += 1 + protocol.len();
    }
    if encoded_len > MAX_ALPN_LIST_LEN {
        return Err(TlsError::detail(
            TlsErrorKind::InvalidAlpnProtocol,
            "protocol list longer than 65,535 bytes",
        ));
    }
    Ok(protocols.iter().map(|protocol| protocol.to_vec()).collect())
}
