//! HTTPS over a loopback server whose TLS server and client configurations
//! are built only from Moirai-owned `moirai_tls` types.

use moirai_async::io::{AsyncReadExt, AsyncWriteExt};
use moirai_async::net::TcpListener;
use moirai_core::executor::{ExecutorControl, TaskSpawner};
use moirai_http::conn::Conn;
use moirai_http::{HttpClient, Origin};
use moirai_tls::{
    TlsAcceptor, TlsCertificate, TlsClientConfig, TlsConnector, TlsPrivateKey, TlsRootStore,
    TlsServerConfig,
};

const CHAIN_PEM: &[u8] = include_bytes!("fixtures/localhost-cert.pem");
const KEY_PEM: &[u8] = include_bytes!("fixtures/localhost-key.pem");
const RESPONSE: &[u8] =
    b"HTTP/1.1 200 OK\r\nContent-Length: 11\r\nConnection: close\r\n\r\nhello world";

fn acceptor() -> TlsAcceptor {
    let chain = TlsCertificate::chain_from_pem(CHAIN_PEM).expect("fixture chain");
    let key = TlsPrivateKey::from_pem(KEY_PEM).expect("fixture key");
    TlsAcceptor::new(TlsServerConfig::new(chain, key).expect("server config"))
}

fn connector() -> TlsConnector {
    let root = TlsCertificate::chain_from_pem(CHAIN_PEM)
        .expect("fixture chain")
        .pop()
        .expect("root certificate");
    let mut roots = TlsRootStore::empty();
    roots.add(root).expect("trusted root");
    TlsConnector::from(TlsClientConfig::with_roots(roots))
}

/// Serve one HTTPS request with [`RESPONSE`], then close.
async fn serve_once(listener: TcpListener, acceptor: TlsAcceptor) -> std::io::Result<()> {
    let (socket, _peer) = listener.accept().await?;
    let mut tls = acceptor.accept(socket).await?;
    let mut head = Vec::new();
    let mut chunk = [0u8; 512];
    while !head.windows(4).any(|window| window == b"\r\n\r\n") {
        let read = tls.read(&mut chunk).await?;
        if read == 0 {
            return Ok(());
        }
        head.extend_from_slice(&chunk[..read]);
    }
    tls.write_all(RESPONSE).await?;
    tls.flush().await?;
    tls.shutdown().await
}

#[test]
fn https_get_through_moirai_typed_tls_configs() {
    let rt = moirai_executor::shared();
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = rt
        .spawn_async(serve_once(listener, acceptor()))
        .expect("spawn server task");

    let client = HttpClient::with_tls(connector());
    let response = rt
        .block_on(client.get(&format!("https://localhost:{port}/"), &[]))
        .expect("HTTPS GET");

    assert_eq!(response.status, 200);
    assert_eq!(response.body, b"hello world");
    server
        .join()
        .expect("server task")
        .expect("no panic")
        .expect("server served");
}

#[test]
fn tls_connections_convert_to_and_from_the_moirai_stream() {
    let rt = moirai_executor::shared();
    let listener = rt.block_on(TcpListener::bind("127.0.0.1:0")).expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let server = rt
        .spawn_async(serve_once(listener, acceptor()))
        .expect("spawn server task");

    let origin = Origin {
        secure: true,
        host: "localhost".to_owned(),
        port,
    };
    let reply = rt.block_on(async move {
        let conn = Conn::connect(&origin, &connector()).await.expect("connect");
        assert!(conn.is_tls());
        let tls = conn.into_tls().ok().expect("a TLS connection");
        let mut conn = Conn::from(tls);
        assert!(conn.is_tls());
        conn.write_all(b"GET / HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .await
            .expect("request");
        let mut reply = vec![0u8; RESPONSE.len()];
        conn.read_exact(&mut reply).await.expect("response");
        reply
    });

    assert_eq!(reply, RESPONSE);
    server
        .join()
        .expect("server task")
        .expect("no panic")
        .expect("server served");
}
