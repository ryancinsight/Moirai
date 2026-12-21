//! The Moirai-owned TLS configuration error.

use std::error::Error;
use std::fmt;
use std::io;
use std::net::AddrParseError;

use futures_rustls::rustls;
use rustls_pki_types::InvalidDnsNameError;
use rustls_pki_types::pem;

/// What a TLS name, credential or configuration step rejected.
///
/// ```
/// use moirai_tls::{TlsErrorKind, TlsServerName};
///
/// let error = TlsServerName::new("not a host").unwrap_err();
/// assert_eq!(error.kind(), TlsErrorKind::InvalidServerName);
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TlsErrorKind {
    /// The text is neither a DNS name nor an IP address.
    InvalidServerName,
    /// The input holds no certificate, or a certificate that does not parse.
    InvalidCertificate,
    /// The input holds no private key, or a key that does not parse.
    InvalidPrivateKey,
    /// The TLS stack refused the configuration, for example a key that does
    /// not match its certificate.
    Config,
    /// An ALPN protocol name is empty or longer than 255 bytes, or the list
    /// does not fit the 65,535-byte ALPN extension.
    InvalidAlpnProtocol,
}

impl TlsErrorKind {
    const fn message(self) -> &'static str {
        match self {
            Self::InvalidServerName => "invalid TLS server name",
            Self::InvalidCertificate => "invalid TLS certificate",
            Self::InvalidPrivateKey => "invalid TLS private key",
            Self::Config => "invalid TLS configuration",
            Self::InvalidAlpnProtocol => "invalid ALPN protocol",
        }
    }
}

impl fmt::Display for TlsErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.message())
    }
}

/// A TLS name, credential or configuration error.
///
/// [`kind`](Self::kind) classifies it without naming any `rustls` type; the
/// underlying cause stays reachable through [`Error::source`]. It converts
/// into [`io::Error`] with [`io::ErrorKind::InvalidInput`], so `?` works in
/// I/O code.
///
/// ```
/// use moirai_tls::{TlsCertificate, TlsErrorKind};
///
/// let error = TlsCertificate::from_pem(b"no PEM here").unwrap_err();
/// assert_eq!(error.kind(), TlsErrorKind::InvalidCertificate);
/// let io: std::io::Error = error.into();
/// assert_eq!(io.kind(), std::io::ErrorKind::InvalidInput);
/// ```
#[derive(Debug)]
pub struct TlsError {
    kind: TlsErrorKind,
    cause: Option<Cause>,
}

#[derive(Debug)]
enum Cause {
    DnsName(InvalidDnsNameError),
    IpAddress(AddrParseError),
    Pem(pem::Error),
    Detail(&'static str),
    Rustls(rustls::Error),
}

impl TlsError {
    pub(crate) const fn new(kind: TlsErrorKind) -> Self {
        Self { kind, cause: None }
    }

    pub(crate) const fn dns_name(error: InvalidDnsNameError) -> Self {
        Self {
            kind: TlsErrorKind::InvalidServerName,
            cause: Some(Cause::DnsName(error)),
        }
    }

    pub(crate) const fn ip_address(error: AddrParseError) -> Self {
        Self {
            kind: TlsErrorKind::InvalidServerName,
            cause: Some(Cause::IpAddress(error)),
        }
    }

    pub(crate) const fn pem(kind: TlsErrorKind, error: pem::Error) -> Self {
        Self {
            kind,
            cause: Some(Cause::Pem(error)),
        }
    }

    pub(crate) const fn detail(kind: TlsErrorKind, detail: &'static str) -> Self {
        Self {
            kind,
            cause: Some(Cause::Detail(detail)),
        }
    }

    pub(crate) const fn rustls(kind: TlsErrorKind, error: rustls::Error) -> Self {
        Self {
            kind,
            cause: Some(Cause::Rustls(error)),
        }
    }

    /// What was rejected.
    ///
    /// ```
    /// use moirai_tls::{TlsErrorKind, TlsPrivateKey};
    ///
    /// let error = TlsPrivateKey::from_pem(b"").unwrap_err();
    /// assert_eq!(error.kind(), TlsErrorKind::InvalidPrivateKey);
    /// assert_ne!(error.kind(), TlsErrorKind::InvalidCertificate);
    /// ```
    #[must_use]
    pub const fn kind(&self) -> TlsErrorKind {
        self.kind
    }
}

impl fmt::Display for TlsError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.kind.message())?;
        match &self.cause {
            None => Ok(()),
            Some(Cause::DnsName(error)) => write!(formatter, ": {error}"),
            Some(Cause::IpAddress(error)) => write!(formatter, ": {error}"),
            Some(Cause::Pem(error)) => write!(formatter, ": {error}"),
            Some(Cause::Detail(detail)) => write!(formatter, ": {detail}"),
            Some(Cause::Rustls(error)) => write!(formatter, ": {error}"),
        }
    }
}

impl Error for TlsError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self.cause.as_ref()? {
            Cause::DnsName(error) => Some(error),
            Cause::IpAddress(error) => Some(error),
            Cause::Pem(error) => Some(error),
            Cause::Detail(_) => None,
            Cause::Rustls(error) => Some(error),
        }
    }
}

impl From<TlsError> for io::Error {
    fn from(error: TlsError) -> Self {
        Self::new(io::ErrorKind::InvalidInput, error)
    }
}
