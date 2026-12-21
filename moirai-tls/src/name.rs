//! The Moirai-owned TLS server name.

use std::fmt;
use std::net::{IpAddr, Ipv6Addr};
use std::str::FromStr;

use rustls_pki_types::ServerName;

use crate::TlsError;

/// The name a client validates the server certificate against, and sends as
/// SNI when it is a DNS name.
///
/// Wraps [`rustls_pki_types::ServerName`]; [`from_rustls`](Self::from_rustls),
/// [`into_rustls`](Self::into_rustls) and the `From` impls convert both ways.
///
/// ```
/// use std::net::{IpAddr, Ipv6Addr};
/// use moirai_tls::TlsServerName;
///
/// let dns = TlsServerName::new("example.com").unwrap();
/// assert_eq!(dns.to_string(), "example.com");
///
/// // URL authority syntax: a bracketed IPv6 literal is an IP name.
/// let ip = TlsServerName::new("[::1]").unwrap();
/// assert_eq!(ip, TlsServerName::from(IpAddr::V6(Ipv6Addr::LOCALHOST)));
/// assert!(TlsServerName::new("[example.com]").is_err());
/// ```
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct TlsServerName(ServerName<'static>);

impl TlsServerName {
    /// Parse a DNS name, an IPv4 or IPv6 literal, or a bracketed IPv6 literal
    /// such as `[::1]`, the form a URL authority uses.
    ///
    /// # Errors
    /// Returns [`TlsErrorKind::InvalidServerName`](crate::TlsErrorKind::InvalidServerName)
    /// when `host` is none of these, including a bracketed name that is not
    /// an IPv6 literal.
    pub fn new(host: &str) -> Result<Self, TlsError> {
        if let Some(inner) = host.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
            let ip = inner.parse::<Ipv6Addr>().map_err(TlsError::ip_address)?;
            return Ok(Self::from_ip(IpAddr::V6(ip)));
        }
        if let Ok(ip) = host.parse::<IpAddr>() {
            return Ok(Self::from_ip(ip));
        }
        ServerName::try_from(host.to_owned())
            .map(Self)
            .map_err(TlsError::dns_name)
    }

    /// The name of a server reached by IP address; no SNI is sent.
    ///
    /// ```
    /// use std::net::{IpAddr, Ipv4Addr};
    /// use moirai_tls::TlsServerName;
    ///
    /// let name = TlsServerName::from_ip(IpAddr::V4(Ipv4Addr::LOCALHOST));
    /// assert_eq!(name.to_string(), "127.0.0.1");
    /// ```
    #[must_use]
    pub fn from_ip(ip: IpAddr) -> Self {
        Self(ServerName::IpAddress(ip.into()))
    }

    /// Wrap a `rustls` server name.
    ///
    /// ```
    /// use moirai_tls::{ServerName, TlsServerName};
    ///
    /// let raw = ServerName::try_from("example.com").unwrap().to_owned();
    /// let name = TlsServerName::from_rustls(raw.clone());
    /// assert_eq!(name.into_rustls(), raw);
    /// ```
    #[must_use]
    pub const fn from_rustls(name: ServerName<'static>) -> Self {
        Self(name)
    }

    /// Unwrap the `rustls` server name.
    ///
    /// ```
    /// use moirai_tls::{ServerName, TlsServerName};
    ///
    /// let raw: ServerName<'static> = TlsServerName::new("example.com").unwrap().into_rustls();
    /// assert_eq!(raw.to_str(), "example.com");
    /// ```
    #[must_use]
    pub fn into_rustls(self) -> ServerName<'static> {
        self.0
    }

    /// Borrow the `rustls` server name.
    ///
    /// ```
    /// use moirai_tls::TlsServerName;
    ///
    /// let name = TlsServerName::new("example.com").unwrap();
    /// assert_eq!(name.as_rustls().to_str(), "example.com");
    /// ```
    #[must_use]
    pub const fn as_rustls(&self) -> &ServerName<'static> {
        &self.0
    }
}

impl fmt::Display for TlsServerName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0.to_str())
    }
}

impl fmt::Debug for TlsServerName {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("TlsServerName")
            .field(&self.0)
            .finish()
    }
}

/// Same as [`TlsServerName::new`].
///
/// ```
/// use moirai_tls::TlsServerName;
///
/// let name: TlsServerName = "localhost".parse().unwrap();
/// assert_eq!(name.to_string(), "localhost");
/// ```
impl FromStr for TlsServerName {
    type Err = TlsError;

    fn from_str(host: &str) -> Result<Self, Self::Err> {
        Self::new(host)
    }
}

/// Same as [`TlsServerName::new`].
///
/// ```
/// use moirai_tls::TlsServerName;
///
/// let name = TlsServerName::try_from("localhost").unwrap();
/// assert_eq!(name.to_string(), "localhost");
/// ```
impl TryFrom<&str> for TlsServerName {
    type Error = TlsError;

    fn try_from(host: &str) -> Result<Self, Self::Error> {
        Self::new(host)
    }
}

/// Same as [`TlsServerName::from_ip`].
///
/// ```
/// use std::net::{IpAddr, Ipv4Addr};
/// use moirai_tls::TlsServerName;
///
/// let name = TlsServerName::from(IpAddr::V4(Ipv4Addr::LOCALHOST));
/// assert_eq!(name.to_string(), "127.0.0.1");
/// ```
impl From<IpAddr> for TlsServerName {
    fn from(ip: IpAddr) -> Self {
        Self::from_ip(ip)
    }
}

/// Same as [`TlsServerName::from_rustls`].
///
/// ```
/// use moirai_tls::{ServerName, TlsServerName};
///
/// let name = TlsServerName::from(ServerName::try_from("example.com").unwrap().to_owned());
/// assert_eq!(name.to_string(), "example.com");
/// ```
impl From<ServerName<'static>> for TlsServerName {
    fn from(name: ServerName<'static>) -> Self {
        Self(name)
    }
}

/// Same as [`TlsServerName::into_rustls`].
///
/// ```
/// use moirai_tls::{ServerName, TlsServerName};
///
/// let raw = ServerName::from(TlsServerName::new("example.com").unwrap());
/// assert_eq!(raw.to_str(), "example.com");
/// ```
impl From<TlsServerName> for ServerName<'static> {
    fn from(name: TlsServerName) -> Self {
        name.0
    }
}
