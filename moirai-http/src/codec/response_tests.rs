//! Interim responses, persistence and framing through `read_response` (#766).

use super::tests::read;
use super::*;

const LIMIT: usize = 1 << 20;

fn parse(wire: &[u8]) -> Response {
    read(wire.to_vec(), LIMIT).expect("response parses")
}

#[test]
fn early_hints_are_skipped_and_the_final_response_is_returned() {
    let response = parse(
        b"HTTP/1.1 103 Early Hints\r\nLink: </app.css>; rel=preload\r\n\r\n\
          HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nfirst!",
    );
    assert_eq!(response.status, 200);
    assert_eq!(response.body, b"first!");
    assert!(response.keep_alive);
    assert_eq!(
        response.header("link"),
        None,
        "interim fields are discarded"
    );
}

#[test]
fn several_interim_responses_are_skipped() {
    let response = parse(
        b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 102 Processing\r\n\r\n\
          HTTP/1.1 103 Early Hints\r\n\r\nHTTP/1.1 204 No Content\r\n\r\n",
    );
    assert_eq!(response.status, 204);
    assert!(response.keep_alive);
}

#[test]
fn too_many_interim_responses_are_rejected() {
    let wire = b"HTTP/1.1 103 Early Hints\r\n\r\n".repeat(MAX_INTERIM_RESPONSES + 1);
    let error = read(wire, LIMIT).expect_err("interim flood rejected");
    assert_eq!(error.kind(), io::ErrorKind::InvalidData);
}

#[test]
fn bytes_read_past_the_response_prevent_pooling() {
    // Two responses arrive together: the first must not be pooled with the
    // second one's bytes already consumed from the socket.
    let response = parse(
        b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\nfirst!\
          HTTP/1.1 200 OK\r\nContent-Length: 7\r\n\r\nsecond!",
    );
    assert_eq!(response.body, b"first!");
    assert!(!response.keep_alive);
}

#[test]
fn switching_protocols_is_final_and_never_pooled() {
    let response = parse(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n\r\n");
    assert_eq!(response.status, 101);
    assert!(!response.keep_alive);
}

#[test]
fn connection_close_inside_a_token_list_disables_reuse() {
    for connection in ["close, keep-alive", "Upgrade, close", "keep-alive, CLOSE"] {
        let wire =
            format!("HTTP/1.1 200 OK\r\nConnection: {connection}\r\nContent-Length: 0\r\n\r\n");
        assert!(!parse(wire.as_bytes()).keep_alive, "{connection}");
    }
}

#[test]
fn http_1_0_reuses_only_with_keep_alive() {
    assert!(!parse(b"HTTP/1.0 200 OK\r\nContent-Length: 0\r\n\r\n").keep_alive);
    assert!(
        parse(b"HTTP/1.0 200 OK\r\nConnection: keep-alive\r\nContent-Length: 0\r\n\r\n").keep_alive
    );
}

#[test]
fn content_length_must_be_digits_and_agree() {
    for bad in [
        &b"HTTP/1.1 200 OK\r\nContent-Length: +5\r\n\r\nhello"[..],
        b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 6\r\n\r\nhello!",
        b"HTTP/1.1 200 OK\r\nContent-Length: 5, 6\r\n\r\nhello!",
    ] {
        let error = read(bad.to_vec(), LIMIT).expect_err("bad Content-Length rejected");
        assert_eq!(error.kind(), io::ErrorKind::InvalidData);
    }
    let same = parse(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\nContent-Length: 5\r\n\r\nhello");
    assert_eq!(same.body, b"hello");
}

#[test]
fn chunked_must_be_the_final_transfer_coding() {
    let chunked =
        parse(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip, chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n");
    assert_eq!(chunked.body, b"abc");
    assert!(chunked.keep_alive);

    let not_final = parse(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip\r\n\r\nraw bytes");
    assert_eq!(not_final.body, b"raw bytes", "read until close");
    assert!(!not_final.keep_alive);
}

#[test]
fn transfer_encoding_with_content_length_is_not_pooled() {
    let response = parse(
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 3\r\n\r\n3\r\nabc\r\n0\r\n\r\n",
    );
    assert_eq!(response.body, b"abc");
    assert!(!response.keep_alive);
}

#[test]
fn chunked_with_a_malformed_or_conflicting_content_length_is_not_pooled() {
    for content_length in [
        "Content-Length: abc",
        "Content-Length: 1\r\nContent-Length: 2",
    ] {
        let wire = format!(
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n{content_length}\r\n\r\n3\r\nabc\r\n0\r\n\r\n"
        );
        let response = parse(wire.as_bytes());
        assert_eq!(response.body, b"abc", "Transfer-Encoding frames the body");
        assert!(!response.keep_alive, "{content_length}");
    }
}

#[test]
fn http_1_0_with_transfer_encoding_is_not_pooled() {
    let response = parse(
        b"HTTP/1.0 200 OK\r\nConnection: keep-alive\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n",
    );
    assert_eq!(response.body, b"abc");
    assert!(!response.keep_alive);
}
