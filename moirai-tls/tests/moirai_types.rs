//! The Moirai-owned TLS types: conversions round-trip to the raw `rustls`
//! types and back, and a server and client built only from Moirai types
//! complete a real handshake over Moirai sockets.

use std::io;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::Arc;

use moirai_async::io::{AsyncReadExt, AsyncWriteExt};
use moirai_async::net::{TcpListener, TcpStream};
use moirai_core::executor::{ExecutorControl, TaskSpawner};
use moirai_executor::HybridExecutor;
use moirai_tls::rustls::pki_types::PrivateKeyDer;
use moirai_tls::{
    ServerName, TlsAcceptor, TlsCertificate, TlsClientConfig, TlsClientStream, TlsConnector,
    TlsErrorKind, TlsPrivateKey, TlsRootStore, TlsServerConfig, TlsServerName,
};

const CHAIN_PEM: &[u8] = include_bytes!("fixtures/localhost-cert.pem");
const KEY_PEM: &[u8] = include_bytes!("fixtures/localhost-key.pem");
const HTTP_1_1: &[u8] = b"http/1.1";

fn server_config() -> TlsServerConfig {
    let chain = TlsCertificate::chain_from_pem(CHAIN_PEM).expect("fixture chain");
    let key = TlsPrivateKey::from_pem(KEY_PEM).expect("fixture key");
    TlsServerConfig::new(chain, key).expect("server config")
}

fn fixture_roots() -> TlsRootStore {
    let root = TlsCertificate::chain_from_pem(CHAIN_PEM)
        .expect("fixture chain")
        .pop()
        .expect("root certificate");
    let mut roots = TlsRootStore::empty();
    roots.add(root).expect("trusted root");
    roots
}

#[test]
fn server_names_round_trip_through_rustls() {
    for host in ["localhost", "example.com", "127.0.0.1", "::1"] {
        let name = TlsServerName::new(host).expect("valid host");
        let raw: ServerName<'static> = name.clone().into();
        assert_eq!(raw, ServerName::try_from(host).expect("raw").to_owned());
        assert_eq!(TlsServerName::from(raw.clone()), name);
        assert_eq!(
            TlsServerName::from_rustls(raw).into_rustls(),
            name.clone().into_rustls()
        );
        assert_eq!(name.as_rustls().to_str(), host);
        assert_eq!(name.to_string(), host);
    }
    assert_eq!(
        TlsServerName::new("[::1]").expect("bracketed IPv6"),
        TlsServerName::from(IpAddr::V6(Ipv6Addr::LOCALHOST))
    );
    assert_eq!(
        "127.0.0.1".parse::<TlsServerName>().expect("IPv4"),
        TlsServerName::from_ip(IpAddr::V4(Ipv4Addr::LOCALHOST))
    );
    for invalid in ["", "not a host", "[127.0.0.1]", "[example.com]"] {
        let error = TlsServerName::new(invalid).expect_err("invalid host");
        assert_eq!(error.kind(), TlsErrorKind::InvalidServerName, "{invalid:?}");
        assert_eq!(io::Error::from(error).kind(), io::ErrorKind::InvalidInput);
    }
}

#[test]
fn certificates_keys_and_roots_round_trip_through_rustls() {
    let chain = TlsCertificate::chain_from_pem(CHAIN_PEM).expect("fixture chain");
    assert_eq!(chain.len(), 3);
    for certificate in &chain {
        let raw = certificate.clone().into_rustls();
        assert_eq!(raw.as_ref(), certificate.as_der());
        assert_eq!(&TlsCertificate::from(raw.clone()), certificate);
        assert_eq!(&TlsCertificate::from_rustls(raw), certificate);
        assert_eq!(
            &TlsCertificate::from_der(certificate.as_der().to_vec()),
            certificate
        );
    }
    assert_eq!(TlsCertificate::from_pem(CHAIN_PEM).expect("leaf"), chain[0]);

    let key = TlsPrivateKey::from_pem(KEY_PEM).expect("fixture key");
    let der = key.secret_der().to_vec();
    let raw = key.clone().into_rustls();
    assert_eq!(raw.secret_der(), der.as_slice());
    assert_eq!(TlsPrivateKey::from(raw).secret_der(), der.as_slice());
    assert_eq!(
        TlsPrivateKey::from_der(der.clone())
            .expect("DER key")
            .secret_der(),
        der.as_slice()
    );
    assert_eq!(
        TlsPrivateKey::from_pem(CHAIN_PEM)
            .expect_err("a certificate is not a key")
            .kind(),
        TlsErrorKind::InvalidPrivateKey
    );

    let roots = fixture_roots();
    assert_eq!(roots.len(), 1);
    let raw = roots.into_rustls();
    assert_eq!(raw.len(), 1);
    assert_eq!(TlsRootStore::from(raw.clone()).len(), 1);
    assert_eq!(TlsRootStore::from_rustls(raw).len(), 1);
    assert!(TlsRootStore::with_webpki_roots().len() > 100);
}

#[test]
fn configs_and_acceptor_round_trip_through_rustls() {
    let client = TlsClientConfig::with_roots(fixture_roots())
        .with_alpn_protocols(&[HTTP_1_1])
        .expect("valid ALPN");
    let raw = client.clone().into_rustls();
    assert!(Arc::ptr_eq(&raw, &Arc::<_>::from(client.clone())));
    assert_eq!(raw.alpn_protocols, [HTTP_1_1.to_vec()]);
    assert!(Arc::ptr_eq(
        &TlsClientConfig::from(Arc::clone(&raw)).into_rustls(),
        &raw
    ));
    let owned = TlsClientConfig::from(Arc::unwrap_or_clone(Arc::clone(&raw)));
    assert!(owned.alpn_protocols().eq([HTTP_1_1]));
    // Changing a shared config copies it, leaving the clone untouched.
    let changed = client
        .clone()
        .with_alpn_protocols(&[b"h2"])
        .expect("valid ALPN");
    assert!(changed.alpn_protocols().eq([&b"h2"[..]]));
    assert!(client.alpn_protocols().eq([HTTP_1_1]));

    let server = server_config()
        .with_alpn_protocols(&[HTTP_1_1])
        .expect("valid ALPN");
    let raw = server.clone().into_rustls();
    assert!(Arc::ptr_eq(&raw, &Arc::<_>::from(server.clone())));
    assert_eq!(raw.alpn_protocols, [HTTP_1_1.to_vec()]);
    assert!(Arc::ptr_eq(
        &TlsServerConfig::from(Arc::clone(&raw)).into_rustls(),
        &raw
    ));

    let acceptor = TlsAcceptor::new(server);
    let raw_acceptor: futures_rustls::TlsAcceptor = acceptor.into();
    let _acceptor = TlsAcceptor::from_rustls(raw_acceptor);
}

#[test]
fn server_config_rejects_an_empty_chain_and_an_unloadable_key() {
    let key = TlsPrivateKey::from_pem(KEY_PEM).expect("fixture key");
    let error = TlsServerConfig::new(Vec::new(), key).expect_err("empty chain");
    assert_eq!(error.kind(), TlsErrorKind::InvalidCertificate);

    let chain = TlsCertificate::chain_from_pem(CHAIN_PEM).expect("fixture chain");
    let unloadable = TlsPrivateKey::from_rustls(PrivateKeyDer::Pkcs8(vec![0x30, 0x00].into()));
    let error = TlsServerConfig::new(chain, unloadable).expect_err("unloadable key");
    assert_eq!(error.kind(), TlsErrorKind::Config);
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(io::Error::from(error).kind(), io::ErrorKind::InvalidInput);
}

/// A server and a client built only from Moirai types negotiate ALPN and
/// carry an encrypted echo over Moirai sockets.
#[test]
fn moirai_typed_server_and_client_complete_a_handshake() {
    let rt = HybridExecutor::new(Default::default()).expect("test executor");
    let acceptor = TlsAcceptor::from(
        server_config()
            .with_alpn_protocols(&[HTTP_1_1])
            .expect("valid ALPN"),
    );
    let connector = TlsConnector::from(
        TlsClientConfig::with_roots(fixture_roots())
            .with_alpn_protocols(&[HTTP_1_1])
            .expect("valid ALPN"),
    );

    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let addr = listener.local_addr().expect("addr");

    let server = rt
        .spawn_async(async move {
            let (socket, _peer) = listener.accept().await.expect("accept");
            let mut tls = acceptor.accept(socket).await.expect("server handshake");
            assert!(tls.peer_certificates().is_none(), "no client auth");
            let negotiated = (
                tls.alpn_protocol().map(<[u8]>::to_vec),
                tls.server_name().map(str::to_owned),
            );
            let mut buf = [0u8; 5];
            tls.read_exact(&mut buf).await.expect("server read");
            tls.write_all(&buf).await.expect("server echo");
            tls.flush().await.expect("server flush");
            (buf, negotiated)
        })
        .expect("spawn server task");

    let (echo, client_alpn) = rt.block_on(async move {
        let socket = TcpStream::connect(&addr.to_string())
            .await
            .expect("connect");
        let name = TlsServerName::new("localhost").expect("server name");
        let tls: TlsClientStream<TcpStream> = connector
            .handshake(name, socket)
            .await
            .expect("client handshake");
        assert_eq!(tls.get_ref().peer_addr().expect("peer"), addr);
        let client_alpn = tls.alpn_protocol().map(<[u8]>::to_vec);
        let presented = tls.peer_certificates().expect("server chain");
        assert_eq!(
            presented,
            TlsCertificate::chain_from_pem(CHAIN_PEM).expect("fixture chain")
        );
        // The raw alias round-trip keeps the live session.
        let mut tls = TlsClientStream::from(tls.into_rustls());
        tls.write_all(b"hello").await.expect("client write");
        let mut echo = [0u8; 5];
        tls.read_exact(&mut echo).await.expect("client read echo");
        (echo, client_alpn)
    });

    assert_eq!(&echo, b"hello");
    assert_eq!(client_alpn.as_deref(), Some(HTTP_1_1));
    let (received, (server_alpn, sni)) = server.join().expect("server task").expect("no panic");
    assert_eq!(&received, b"hello");
    assert_eq!(server_alpn.as_deref(), Some(HTTP_1_1));
    assert_eq!(sni.as_deref(), Some("localhost"));
}

/// A Moirai-typed client that does not trust the server's root fails closed.
#[test]
fn moirai_typed_client_rejects_an_untrusted_server() {
    let rt = HybridExecutor::new(Default::default()).expect("test executor");
    let acceptor = TlsAcceptor::new(server_config());
    let connector = TlsConnector::from_client_config(TlsClientConfig::with_roots(
        TlsRootStore::with_webpki_roots(),
    ));

    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let addr = listener.local_addr().expect("addr");
    let server = rt
        .spawn_async(async move {
            let (socket, _peer) = listener.accept().await?;
            acceptor.accept(socket).await.map(|_| ())
        })
        .expect("spawn server task");

    let result = rt.block_on(async move {
        let socket = TcpStream::connect(&addr.to_string())
            .await
            .expect("connect");
        connector
            .handshake(TlsServerName::new("localhost").expect("name"), socket)
            .await
            .map(|_| ())
    });

    let error = result.expect_err("untrusted root must fail the handshake");
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    assert!(
        server
            .join()
            .expect("server task")
            .expect("no panic")
            .is_err(),
        "server sees the client's rejection"
    );
}

/// ALPN lists that `rustls` would panic on or mis-encode are refused up
/// front, and a refused list leaves the configuration untouched.
#[test]
fn alpn_lists_outside_the_wire_limits_are_rejected() {
    let client = TlsClientConfig::with_roots(fixture_roots())
        .with_alpn_protocols(&[HTTP_1_1])
        .expect("valid ALPN");
    let server = server_config()
        .with_alpn_protocols(&[HTTP_1_1])
        .expect("valid ALPN");

    let longest = [b'x'; 255];
    let too_long = [b'x'; 256];
    // 257 names of 255 bytes encode to 257 * 256 = 65,792 bytes.
    let oversized_list = vec![&longest[..]; 257];
    // 255 names of 255 bytes encode to 255 * 256 = 65,280 bytes.
    let largest_list = vec![&longest[..]; 255];

    for invalid in [
        &[&b""[..]][..],
        &[HTTP_1_1, b""][..],
        &[&too_long[..]][..],
        &oversized_list[..],
    ] {
        let error = client
            .clone()
            .with_alpn_protocols(invalid)
            .expect_err("client must reject");
        assert_eq!(error.kind(), TlsErrorKind::InvalidAlpnProtocol);
        assert!(error.to_string().starts_with("invalid ALPN protocol: "));
        assert_eq!(io::Error::from(error).kind(), io::ErrorKind::InvalidInput);
        let error = server
            .clone()
            .with_alpn_protocols(invalid)
            .expect_err("server must reject");
        assert_eq!(error.kind(), TlsErrorKind::InvalidAlpnProtocol);
    }
    assert!(client.alpn_protocols().eq([HTTP_1_1]));
    assert!(server.alpn_protocols().eq([HTTP_1_1]));

    let client = client
        .with_alpn_protocols(&largest_list)
        .expect("255-byte names within the list limit");
    assert_eq!(client.alpn_protocols().len(), 255);
    let server = server
        .with_alpn_protocols(&[&longest[..]])
        .expect("a 255-byte name");
    assert_eq!(server.alpn_protocols().len(), 1);
    assert_eq!(
        TlsClientConfig::with_webpki_roots()
            .with_alpn_protocols(&[])
            .expect("ALPN off")
            .alpn_protocols()
            .len(),
        0
    );
}

/// Private keys wipe themselves on drop. What memory holds after a free
/// cannot be inspected soundly, so this checks the contract: the type is
/// `ZeroizeOnDrop`, every path that creates or drops key bytes runs, and no
/// path prints them.
#[test]
fn private_keys_wipe_on_drop_and_never_print() {
    fn assert_zeroize_on_drop<T: zeroize::ZeroizeOnDrop>() {}
    assert_zeroize_on_drop::<TlsPrivateKey>();

    let key = TlsPrivateKey::from_pem(KEY_PEM).expect("fixture key");
    let der = key.secret_der().to_vec();
    assert_eq!(format!("{key:?}"), "TlsPrivateKey { .. }");
    assert_eq!(format!("{key:#?}"), "TlsPrivateKey { .. }");

    // A clone owns its own copy and wipes it independently.
    let clone = key.clone();
    drop(key);
    assert_eq!(clone.secret_der(), der.as_slice());

    // `into_rustls` hands the bytes over intact; the shell it leaves behind
    // is dropped (and wiped) without touching them.
    let raw = clone.into_rustls();
    assert_eq!(raw.secret_der(), der.as_slice());
    let wrapped = TlsPrivateKey::from(raw);
    assert_eq!(PrivateKeyDer::from(wrapped).secret_der(), der.as_slice());

    // A rejected DER buffer is wiped and freed on the error path.
    let mut corrupt = der.clone();
    corrupt[0] = 0x00;
    let error = TlsPrivateKey::from_der(corrupt).expect_err("not a SEQUENCE");
    assert_eq!(error.kind(), TlsErrorKind::InvalidPrivateKey);
    assert!(!format!("{error:?}").contains(&format!("{:?}", &der[..8])));
    assert_eq!(
        TlsPrivateKey::from_der(Vec::new())
            .expect_err("empty")
            .kind(),
        TlsErrorKind::InvalidPrivateKey
    );

    // PEM documents mixing certificates and a key still yield the key.
    let mut bundle = CHAIN_PEM.to_vec();
    bundle.extend_from_slice(KEY_PEM);
    let key = TlsPrivateKey::from_pem(&bundle).expect("key after certificates");
    assert_eq!(key.secret_der(), der.as_slice());
    let error = TlsPrivateKey::from_pem(CHAIN_PEM).expect_err("certificates only");
    assert_eq!(error.kind(), TlsErrorKind::InvalidPrivateKey);
}
