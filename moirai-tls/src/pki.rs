//! Moirai-owned certificates, private keys and trust stores.

use std::fmt;

use futures_rustls::rustls::RootCertStore;
use rustls_pki_types::pem::{PemObject, SectionKind};
use rustls_pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use zeroize::{Zeroize, ZeroizeOnDrop};

use crate::{TlsError, TlsErrorKind};

/// One DER-encoded X.509 certificate.
///
/// Wraps [`rustls_pki_types::CertificateDer`]; [`from_rustls`](Self::from_rustls),
/// [`into_rustls`](Self::into_rustls) and the `From` impls convert both ways.
///
/// ```
/// use moirai_tls::TlsCertificate;
///
/// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-cert.pem")).unwrap();
/// let leaf = TlsCertificate::from_pem(&pem).unwrap();
/// let chain = TlsCertificate::chain_from_pem(&pem).unwrap();
/// assert_eq!(chain.len(), 3);
/// assert_eq!(chain[0], leaf);
/// assert_eq!(TlsCertificate::from_der(leaf.as_der().to_vec()), leaf);
/// ```
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TlsCertificate(CertificateDer<'static>);

impl TlsCertificate {
    /// Wrap DER bytes. They are parsed when a store or configuration uses
    /// them, not here.
    ///
    /// ```
    /// use moirai_tls::TlsCertificate;
    ///
    /// let certificate = TlsCertificate::from_der(vec![0x30, 0x00]);
    /// assert_eq!(certificate.as_der(), &[0x30, 0x00]);
    /// ```
    #[must_use]
    pub fn from_der(der: Vec<u8>) -> Self {
        Self(CertificateDer::from(der))
    }

    /// The first `CERTIFICATE` section of a PEM document.
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidCertificate`] when the document holds no
    /// certificate or its PEM framing is malformed.
    ///
    /// ```
    /// use moirai_tls::TlsCertificate;
    ///
    /// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-cert.pem")).unwrap();
    /// assert!(!TlsCertificate::from_pem(&pem).unwrap().as_der().is_empty());
    /// ```
    pub fn from_pem(pem: &[u8]) -> Result<Self, TlsError> {
        CertificateDer::from_pem_slice(pem)
            .map(Self)
            .map_err(|error| TlsError::pem(TlsErrorKind::InvalidCertificate, error))
    }

    /// Every `CERTIFICATE` section of a PEM document, in order: a leaf-first
    /// chain for [`TlsServerConfig::new`](crate::TlsServerConfig::new).
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidCertificate`] when the document holds no
    /// certificate or its PEM framing is malformed.
    ///
    /// ```
    /// use moirai_tls::TlsCertificate;
    ///
    /// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-cert.pem")).unwrap();
    /// assert_eq!(TlsCertificate::chain_from_pem(&pem).unwrap().len(), 3);
    /// assert!(TlsCertificate::chain_from_pem(b"").is_err());
    /// ```
    pub fn chain_from_pem(pem: &[u8]) -> Result<Vec<Self>, TlsError> {
        let chain = CertificateDer::pem_slice_iter(pem)
            .map(|certificate| certificate.map(Self))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| TlsError::pem(TlsErrorKind::InvalidCertificate, error))?;
        if chain.is_empty() {
            return Err(TlsError::new(TlsErrorKind::InvalidCertificate));
        }
        Ok(chain)
    }

    /// The DER bytes.
    ///
    /// ```
    /// use moirai_tls::TlsCertificate;
    ///
    /// assert_eq!(TlsCertificate::from_der(vec![1, 2]).as_der(), &[1, 2]);
    /// ```
    #[must_use]
    pub fn as_der(&self) -> &[u8] {
        &self.0
    }

    /// Wrap a `rustls` certificate.
    ///
    /// ```
    /// use moirai_tls::TlsCertificate;
    /// use rustls_pki_types::CertificateDer;
    ///
    /// let raw = CertificateDer::from(vec![1, 2]);
    /// assert_eq!(TlsCertificate::from_rustls(raw.clone()).into_rustls(), raw);
    /// ```
    #[must_use]
    pub const fn from_rustls(certificate: CertificateDer<'static>) -> Self {
        Self(certificate)
    }

    /// Unwrap the `rustls` certificate.
    ///
    /// ```
    /// use moirai_tls::TlsCertificate;
    ///
    /// let raw = TlsCertificate::from_der(vec![1, 2]).into_rustls();
    /// assert_eq!(raw.as_ref(), &[1, 2]);
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> CertificateDer<'static> {
        self.0
    }
}

/// Same as [`TlsCertificate::from_rustls`].
///
/// ```
/// use moirai_tls::TlsCertificate;
/// use rustls_pki_types::CertificateDer;
///
/// let certificate = TlsCertificate::from(CertificateDer::from(vec![1, 2]));
/// assert_eq!(certificate.as_der(), &[1, 2]);
/// ```
impl From<CertificateDer<'static>> for TlsCertificate {
    fn from(certificate: CertificateDer<'static>) -> Self {
        Self(certificate)
    }
}

/// Same as [`TlsCertificate::into_rustls`].
///
/// ```
/// use moirai_tls::TlsCertificate;
/// use rustls_pki_types::CertificateDer;
///
/// let raw = CertificateDer::from(TlsCertificate::from_der(vec![1, 2]));
/// assert_eq!(raw.as_ref(), &[1, 2]);
/// ```
impl From<TlsCertificate> for CertificateDer<'static> {
    fn from(certificate: TlsCertificate) -> Self {
        certificate.0
    }
}

/// A DER-encoded private key in PKCS#1, SEC1 or PKCS#8 form.
///
/// Wraps [`rustls_pki_types::PrivateKeyDer`]; [`from_rustls`](Self::from_rustls),
/// [`into_rustls`](Self::into_rustls) and the `From` impls convert both ways.
/// `Debug` never prints key material.
///
/// The key bytes are overwritten with zeros when the value is dropped, and so
/// is every clone; [`into_rustls`](Self::into_rustls) hands them to `rustls`
/// without wiping them. Buffers decoded while loading a key are wiped too,
/// except the base64 scratch buffer internal to `rustls-pki-types`' PEM
/// reader.
///
/// ```
/// use moirai_tls::TlsPrivateKey;
///
/// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
/// let key = TlsPrivateKey::from_pem(&pem).unwrap();
/// assert_eq!(format!("{key:?}"), "TlsPrivateKey { .. }");
/// ```
pub struct TlsPrivateKey(PrivateKeyDer<'static>);

impl TlsPrivateKey {
    /// The first private key section of a PEM document (`PRIVATE KEY`,
    /// `RSA PRIVATE KEY` or `EC PRIVATE KEY`).
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidPrivateKey`] when the document holds no
    /// key or its PEM framing is malformed.
    ///
    /// ```
    /// use moirai_tls::{TlsErrorKind, TlsPrivateKey};
    ///
    /// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
    /// assert!(TlsPrivateKey::from_pem(&pem).is_ok());
    /// assert_eq!(
    ///     TlsPrivateKey::from_pem(b"").unwrap_err().kind(),
    ///     TlsErrorKind::InvalidPrivateKey
    /// );
    /// ```
    pub fn from_pem(pem: &[u8]) -> Result<Self, TlsError> {
        // Walk every section ourselves rather than through
        // `PrivateKeyDer::from_pem_slice`, so each decoded section that is not
        // the key is wiped before it is freed.
        for section in <(SectionKind, Vec<u8>)>::pem_slice_iter(pem) {
            let (kind, mut der) =
                section.map_err(|error| TlsError::pem(TlsErrorKind::InvalidPrivateKey, error))?;
            let key = match kind {
                SectionKind::RsaPrivateKey => PrivateKeyDer::Pkcs1(der.into()),
                SectionKind::EcPrivateKey => PrivateKeyDer::Sec1(der.into()),
                SectionKind::PrivateKey => PrivateKeyDer::Pkcs8(der.into()),
                _ => {
                    der.zeroize();
                    continue;
                }
            };
            return Ok(Self(key));
        }
        Err(TlsError::pem(
            TlsErrorKind::InvalidPrivateKey,
            rustls_pki_types::pem::Error::NoItemsFound,
        ))
    }

    /// DER bytes whose form (PKCS#1, SEC1 or PKCS#8) is detected from their
    /// structure.
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidPrivateKey`] when the bytes are none of
    /// these forms; `der` is wiped before it is freed.
    ///
    /// ```
    /// use moirai_tls::{TlsErrorKind, TlsPrivateKey};
    ///
    /// assert_eq!(
    ///     TlsPrivateKey::from_der(vec![0, 1, 2]).unwrap_err().kind(),
    ///     TlsErrorKind::InvalidPrivateKey
    /// );
    /// ```
    pub fn from_der(mut der: Vec<u8>) -> Result<Self, TlsError> {
        // Detect the form on a borrow so a rejected buffer is still ours to wipe.
        let wrap: fn(Vec<u8>) -> PrivateKeyDer<'static> =
            match PrivateKeyDer::try_from(der.as_slice()) {
                Ok(PrivateKeyDer::Pkcs1(_)) => |der| PrivateKeyDer::Pkcs1(der.into()),
                Ok(PrivateKeyDer::Sec1(_)) => |der| PrivateKeyDer::Sec1(der.into()),
                Ok(PrivateKeyDer::Pkcs8(_)) => |der| PrivateKeyDer::Pkcs8(der.into()),
                Ok(_) => {
                    der.zeroize();
                    return Err(TlsError::detail(
                        TlsErrorKind::InvalidPrivateKey,
                        "unsupported private key form",
                    ));
                }
                Err(error) => {
                    der.zeroize();
                    return Err(TlsError::detail(TlsErrorKind::InvalidPrivateKey, error));
                }
            };
        Ok(Self(wrap(der)))
    }

    /// The DER bytes of the key.
    ///
    /// ```
    /// use moirai_tls::TlsPrivateKey;
    ///
    /// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&pem).unwrap();
    /// assert!(TlsPrivateKey::from_der(key.secret_der().to_vec()).is_ok());
    /// ```
    #[must_use]
    pub fn secret_der(&self) -> &[u8] {
        self.0.secret_der()
    }

    /// Wrap a `rustls` private key.
    ///
    /// ```
    /// use moirai_tls::TlsPrivateKey;
    /// use rustls_pki_types::{PrivateKeyDer, pem::PemObject};
    ///
    /// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
    /// let raw = PrivateKeyDer::from_pem_slice(&pem).unwrap();
    /// let key = TlsPrivateKey::from_rustls(raw.clone_key());
    /// assert_eq!(key.into_rustls().secret_der(), raw.secret_der());
    /// ```
    #[must_use]
    pub const fn from_rustls(key: PrivateKeyDer<'static>) -> Self {
        Self(key)
    }

    /// Unwrap the `rustls` private key. Ownership of the key bytes moves to
    /// the returned value unwiped; `PrivateKeyDer` itself does not wipe them
    /// on drop.
    ///
    /// ```
    /// use moirai_tls::TlsPrivateKey;
    ///
    /// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
    /// let key = TlsPrivateKey::from_pem(&pem).unwrap();
    /// let der = key.secret_der().to_vec();
    /// assert_eq!(key.into_rustls().secret_der(), der.as_slice());
    /// ```
    #[must_use]
    pub fn into_rustls(mut self) -> PrivateKeyDer<'static> {
        // Leave an empty key behind (no allocation) for `Drop` to wipe.
        std::mem::replace(
            &mut self.0,
            PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(Vec::new())),
        )
    }
}

/// Copies the key material; the copy is wiped when it is dropped.
impl Clone for TlsPrivateKey {
    fn clone(&self) -> Self {
        Self(self.0.clone_key())
    }
}

/// Overwrites the key bytes with zeros.
impl Drop for TlsPrivateKey {
    fn drop(&mut self) {
        self.0.zeroize();
    }
}

impl ZeroizeOnDrop for TlsPrivateKey {}

impl fmt::Debug for TlsPrivateKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TlsPrivateKey")
            .finish_non_exhaustive()
    }
}

/// Same as [`TlsPrivateKey::from_rustls`].
///
/// ```
/// use moirai_tls::TlsPrivateKey;
/// use rustls_pki_types::{PrivateKeyDer, pem::PemObject};
///
/// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
/// let key = TlsPrivateKey::from(PrivateKeyDer::from_pem_slice(&pem).unwrap());
/// assert!(!key.secret_der().is_empty());
/// ```
impl From<PrivateKeyDer<'static>> for TlsPrivateKey {
    fn from(key: PrivateKeyDer<'static>) -> Self {
        Self(key)
    }
}

/// Same as [`TlsPrivateKey::into_rustls`].
///
/// ```
/// use moirai_tls::TlsPrivateKey;
/// use rustls_pki_types::PrivateKeyDer;
///
/// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-key.pem")).unwrap();
/// let raw = PrivateKeyDer::from(TlsPrivateKey::from_pem(&pem).unwrap());
/// assert!(!raw.secret_der().is_empty());
/// ```
impl From<TlsPrivateKey> for PrivateKeyDer<'static> {
    fn from(key: TlsPrivateKey) -> Self {
        key.into_rustls()
    }
}

/// The trust anchors a client validates server certificates against.
///
/// Wraps [`rustls::RootCertStore`](crate::rustls::RootCertStore);
/// [`from_rustls`](Self::from_rustls), [`into_rustls`](Self::into_rustls) and
/// the `From` impls convert both ways.
///
/// ```
/// use moirai_tls::{TlsCertificate, TlsRootStore};
///
/// let pem = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/../tests/fixtures/localhost-cert.pem")).unwrap();
/// let root = TlsCertificate::chain_from_pem(&pem).unwrap().pop().unwrap();
/// let mut roots = TlsRootStore::empty();
/// roots.add(root).unwrap();
/// assert_eq!(roots.len(), 1);
/// ```
#[derive(Clone, Debug)]
pub struct TlsRootStore(RootCertStore);

impl TlsRootStore {
    /// A store that trusts nothing.
    ///
    /// ```
    /// use moirai_tls::TlsRootStore;
    ///
    /// assert!(TlsRootStore::empty().is_empty());
    /// ```
    #[must_use]
    pub const fn empty() -> Self {
        Self(RootCertStore { roots: Vec::new() })
    }

    /// A store holding the Mozilla root CA set ([`webpki_roots`]).
    ///
    /// ```
    /// use moirai_tls::TlsRootStore;
    ///
    /// assert!(TlsRootStore::with_webpki_roots().len() > 100);
    /// ```
    #[must_use]
    pub fn with_webpki_roots() -> Self {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        Self(roots)
    }

    /// Trust `certificate` as a root.
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidCertificate`] when the certificate does
    /// not parse as a trust anchor.
    ///
    /// ```
    /// use moirai_tls::{TlsCertificate, TlsErrorKind, TlsRootStore};
    ///
    /// let mut roots = TlsRootStore::empty();
    /// let error = roots.add(TlsCertificate::from_der(vec![0x30, 0x00])).unwrap_err();
    /// assert_eq!(error.kind(), TlsErrorKind::InvalidCertificate);
    /// assert!(roots.is_empty());
    /// ```
    pub fn add(&mut self, certificate: TlsCertificate) -> Result<(), TlsError> {
        self.0
            .add(certificate.0)
            .map_err(|error| TlsError::rustls(TlsErrorKind::InvalidCertificate, error))
    }

    /// The number of trusted roots.
    ///
    /// ```
    /// use moirai_tls::TlsRootStore;
    ///
    /// assert_eq!(TlsRootStore::empty().len(), 0);
    /// ```
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }

    /// Whether the store trusts nothing.
    ///
    /// ```
    /// use moirai_tls::TlsRootStore;
    ///
    /// assert!(!TlsRootStore::with_webpki_roots().is_empty());
    /// ```
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Wrap a `rustls` root store.
    ///
    /// ```
    /// use moirai_tls::{TlsRootStore, rustls::RootCertStore};
    ///
    /// let roots = TlsRootStore::from_rustls(RootCertStore::empty());
    /// assert!(roots.into_rustls().is_empty());
    /// ```
    #[must_use]
    pub const fn from_rustls(roots: RootCertStore) -> Self {
        Self(roots)
    }

    /// Unwrap the `rustls` root store.
    ///
    /// ```
    /// use moirai_tls::TlsRootStore;
    ///
    /// let raw = TlsRootStore::with_webpki_roots().into_rustls();
    /// assert!(!raw.is_empty());
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> RootCertStore {
        self.0
    }
}

/// Same as [`TlsRootStore::empty`].
///
/// ```
/// use moirai_tls::TlsRootStore;
///
/// assert!(TlsRootStore::default().is_empty());
/// ```
impl Default for TlsRootStore {
    fn default() -> Self {
        Self::empty()
    }
}

/// Same as [`TlsRootStore::from_rustls`].
///
/// ```
/// use moirai_tls::{TlsRootStore, rustls::RootCertStore};
///
/// assert!(TlsRootStore::from(RootCertStore::empty()).is_empty());
/// ```
impl From<RootCertStore> for TlsRootStore {
    fn from(roots: RootCertStore) -> Self {
        Self(roots)
    }
}

/// Same as [`TlsRootStore::into_rustls`].
///
/// ```
/// use moirai_tls::{TlsRootStore, rustls::RootCertStore};
///
/// assert!(RootCertStore::from(TlsRootStore::empty()).is_empty());
/// ```
impl From<TlsRootStore> for RootCertStore {
    fn from(roots: TlsRootStore) -> Self {
        roots.0
    }
}
