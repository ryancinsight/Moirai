//! Host-owned external destinations and the packaged navigation contract.
//!
//! External authority is an exact destination allowlist, not a prefix or
//! origin grant. The full URI, including its query and fragment, remains
//! unchanged. Link activation identifies a navigation kind; it does not
//! prove a trusted user gesture. External handoff therefore requires a
//! new-window request, where WebKit's automatic popup prohibition also
//! applies, and never replaces an existing packaged frame.

#[cfg(any(target_os = "macos", target_os = "ios", test))]
use crate::ResourceRoot;
use std::io;

/// Maximum host-configured external destinations in one application.
///
/// This allocation bound matches Metis's existing 64-origin opener budget.
pub const MAX_EXTERNAL_LINKS: usize = 64;

/// Maximum UTF-8 bytes in one host-configured external destination.
///
/// This admission bound matches Metis's existing 2048-byte opener budget.
pub const MAX_EXTERNAL_LINK_BYTES: usize = 2048;
// TODO(aequitas#223): integer byte count until `Information` can be built in `Byte` exactly.

/// Exact HTTPS destinations authorized by the native application host.
///
/// An empty policy denies all external handoffs. Destinations are retained
/// verbatim and matched byte for byte: admitting one path does not admit
/// another path, fragment, query, port, spelling or origin.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExternalLinks {
    destinations: Box<[Box<str>]>,
}

impl ExternalLinks {
    /// Validates and owns a bounded set of exact HTTPS destinations.
    ///
    /// # Errors
    /// Returns `InvalidInput` if the iterator contains more than
    /// [`MAX_EXTERNAL_LINKS`] entries, or a destination exceeds
    /// [`MAX_EXTERNAL_LINK_BYTES`], lacks a canonical lowercase `https://`
    /// authority/host/path, contains credentials, contains characters outside
    /// the RFC 3986 URI alphabet, has incomplete percent escapes, specifies a
    /// non-canonical host or default (`:443`), zero, leading-zero, or invalid
    /// port, has unescaped `'` in the query, or contains path dot segments
    /// (`.` / `..` or percent-encoded equivalents).
    pub fn new<I, U>(destinations: I) -> io::Result<Self>
    where
        I: IntoIterator<Item = U>,
        U: AsRef<str>,
    {
        let mut owned: Vec<Box<str>> = Vec::new();
        for (index, destination) in destinations.into_iter().enumerate() {
            if index == MAX_EXTERNAL_LINKS {
                return Err(invalid("external destination count exceeds the host bound"));
            }
            let destination = destination.as_ref();
            validate(destination)?;
            if !owned.iter().any(|value| &**value == destination) {
                owned.push(Box::<str>::from(destination));
            }
        }
        Ok(Self {
            destinations: owned.into_boxed_slice(),
        })
    }

    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    pub(crate) fn decide(
        &self,
        destination: &str,
        source: Option<&str>,
        main_source: bool,
        link_activated: bool,
        download: bool,
        target: Frame,
    ) -> Decision {
        if ResourceRoot::permits(destination) && target != Frame::NewWindow {
            return Decision::Allow;
        }
        if target == Frame::NewWindow
            && main_source
            && link_activated
            && !download
            && source.is_some_and(ResourceRoot::permits)
            && self
                .destinations
                .iter()
                .any(|value| &**value == destination)
        {
            Decision::ExternalPopup
        } else {
            Decision::Deny
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(target_os = "macos", target_os = "ios", test))]
pub(crate) enum Frame {
    Main,
    Subframe,
    NewWindow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg(any(target_os = "macos", target_os = "ios", test))]
pub(crate) enum Decision {
    Allow,
    ExternalPopup,
    Deny,
}

fn validate(destination: &str) -> io::Result<()> {
    if destination.is_empty()
        || destination.len() > MAX_EXTERNAL_LINK_BYTES
        || !destination.bytes().all(is_uri_byte)
    {
        return Err(invalid(
            "external destination violates the URI byte contract",
        ));
    }
    if !destination.starts_with("https://") {
        return Err(invalid(
            "external destination must use canonical lowercase https://",
        ));
    }
    for (index, byte) in destination.bytes().enumerate() {
        if byte == b'%'
            && !destination
                .as_bytes()
                .get(index + 1..index + 3)
                .is_some_and(|pair| pair.iter().all(u8::is_ascii_hexdigit))
        {
            return Err(invalid("external destination has invalid percent encoding"));
        }
    }
    // http::Uri represents a request target and discards its fragment. Parse
    // only the transport part, validate the full URI alphabet above, and keep
    // the original string as the sole identity used by the allowlist.
    let transport = if let Some((transport, fragment)) = destination.split_once('#') {
        if fragment.contains('#') {
            return Err(invalid("external destination has an invalid fragment"));
        }
        transport
    } else {
        destination
    };
    let uri = transport
        .parse::<http::Uri>()
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
    if uri.scheme_str() != Some("https") {
        return Err(invalid("external destination must use absolute HTTPS"));
    }
    let authority = uri
        .authority()
        .ok_or_else(|| invalid("external destination has no authority"))?;
    if authority.as_str().contains('@') {
        return Err(invalid("external destination contains credentials"));
    }
    let host = uri
        .host()
        .filter(|host| !host.is_empty())
        .ok_or_else(|| invalid("external destination has no host"))?;
    validate_canonical_host(host)?;
    let suffix = authority
        .as_str()
        .strip_prefix(host)
        .ok_or_else(|| invalid("external destination has an invalid authority"))?;
    if !suffix.is_empty()
        && !suffix.strip_prefix(':').is_some_and(|port| {
            !port.is_empty()
                && !port.starts_with('0')
                && port != "443"
                && port.bytes().all(|byte| byte.is_ascii_digit())
                && authority.port_u16().is_some()
        })
    {
        return Err(invalid("external destination has a non-canonical port"));
    }
    let after_authority = transport
        .strip_prefix("https://")
        .and_then(|rest| rest.strip_prefix(authority.as_str()))
        .ok_or_else(|| invalid("external destination has a non-canonical authority"))?;
    if !after_authority.starts_with('/') {
        return Err(invalid(
            "external destination must include a canonical '/' path",
        ));
    }
    let (path, query) = after_authority
        .split_once('?')
        .map_or((after_authority, None), |(path, query)| (path, Some(query)));
    if path.split('/').any(is_dot_segment) {
        return Err(invalid("external destination contains dot segments"));
    }
    if query.is_some_and(|q| q.contains('\'')) {
        return Err(invalid(
            "external destination query contains unescaped single quote",
        ));
    }
    Ok(())
}

fn validate_canonical_host(host: &str) -> io::Result<()> {
    if host.starts_with('[') {
        let inner = host
            .strip_prefix('[')
            .and_then(|rest| rest.strip_suffix(']'))
            .ok_or_else(|| invalid("external destination has an invalid IPv6 host"))?;
        let ipv6 = inner
            .parse::<std::net::Ipv6Addr>()
            .map_err(|_| invalid("external destination has an invalid IPv6 host"))?;
        if host != format!("[{}]", format_whatwg_ipv6(ipv6)) {
            return Err(invalid(
                "external destination has a non-canonical IPv6 host",
            ));
        }
        return Ok(());
    }
    if host.contains('%') || host.bytes().any(|byte| byte.is_ascii_uppercase()) {
        return Err(invalid("external destination has a non-canonical host"));
    }
    let trimmed = host.strip_suffix('.').unwrap_or(host);
    let last = trimmed.rsplit('.').next().unwrap_or("");
    let ends_in_number = !last.is_empty()
        && (last.bytes().all(|byte| byte.is_ascii_digit())
            || last
                .strip_prefix("0x")
                .or_else(|| last.strip_prefix("0X"))
                .is_some_and(|hex| hex.bytes().all(|byte| byte.is_ascii_hexdigit())));
    if ends_in_number {
        let ipv4 = host
            .parse::<std::net::Ipv4Addr>()
            .map_err(|_| invalid("external destination has a non-canonical IPv4 host"))?;
        if ipv4.to_string() != host {
            return Err(invalid(
                "external destination has a non-canonical IPv4 host",
            ));
        }
    }
    Ok(())
}

/// Formats an IPv6 address per WHATWG URL Standard §3.6.3 (always hex groups,
/// never dotted-quad IPv4-mapped form, longest zero run >= 2 compressed).
fn format_whatwg_ipv6(addr: std::net::Ipv6Addr) -> String {
    use std::fmt::Write as _;
    let segments = addr.segments();
    let (mut best_start, mut best_len) = (0usize, 0usize);
    let mut i = 0usize;
    while i < segments.len() {
        if segments[i] == 0 {
            let start = i;
            while i < segments.len() && segments[i] == 0 {
                i += 1;
            }
            let len = i - start;
            if len > best_len && len >= 2 {
                best_start = start;
                best_len = len;
            }
        } else {
            i += 1;
        }
    }
    let mut out = String::new();
    let mut idx = 0usize;
    while idx < segments.len() {
        if best_len > 0 && idx == best_start {
            out.push_str("::");
            idx += best_len;
            continue;
        }
        if idx > 0 && !(best_len > 0 && idx == best_start + best_len) {
            out.push(':');
        }
        let _ = write!(out, "{:x}", segments[idx]);
        idx += 1;
    }
    out
}

fn is_dot_segment(segment: &str) -> bool {
    segment == "."
        || segment == ".."
        || segment.eq_ignore_ascii_case("%2e")
        || segment.eq_ignore_ascii_case(".%2e")
        || segment.eq_ignore_ascii_case("%2e.")
        || segment.eq_ignore_ascii_case("%2e%2e")
}

const fn is_uri_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'-' | b'.'
                | b'_'
                | b'~'
                | b':'
                | b'/'
                | b'?'
                | b'#'
                | b'['
                | b']'
                | b'@'
                | b'!'
                | b'$'
                | b'&'
                | b'\''
                | b'('
                | b')'
                | b'*'
                | b'+'
                | b','
                | b';'
                | b'='
                | b'%'
        )
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests;
