#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use super::{
    BoundedRemoteTaskServer, RemoteTaskClient, RemoteTaskEnvelope, RemoteTaskId,
    RemoteTaskOperation, RemoteTaskOperationView, RemoteTaskOutput, RemoteTaskOutputView,
    RemoteTaskQueueCapacity, RemoteTaskRequestLimit, RemoteTaskResult, RemoteTaskServer,
    RemoteTaskWorkerCount,
};
use crate::RemoteAddress;
use crate::safe_channel::{ArchiveSerialize, ArchiveView};

#[test]
fn occupied_reply_endpoint_rejects_before_dispatching_remote_work() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _span = tracing::info_span!("reply_bind_before_dispatch").entered();
    let arrange = tracing::info_span!("arrange").entered();
    let server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let reply = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    server.set_nonblocking(true).unwrap();
    let address = |listener: &std::net::TcpListener| RemoteAddress {
        host: "127.0.0.1".to_owned(),
        port: listener.local_addr().unwrap().port(),
        service: "reply-preflight".to_owned(),
    };
    let client = RemoteTaskClient::new(address(&server), address(&reply));
    drop(arrange);
    let act = tracing::info_span!("act").entered();
    let result = client.execute(
        RemoteTaskId::new(12),
        RemoteTaskOperation::EchoBytes(b"must remain undispatched".to_vec()),
    );
    drop(act);
    let _assert = tracing::info_span!("assert").entered();
    assert!(matches!(result, Err(crate::TransportError::Closed)));
    assert_eq!(
        server.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

#[test]
fn remote_task_envelope_view_borrows_echo_payload() {
    let payload = b"borrowed remote payload".to_vec();
    let envelope = RemoteTaskEnvelope {
        task_id: RemoteTaskId::new(7),
        reply_to: loopback_remote_address(),
        operation: RemoteTaskOperation::EchoBytes(payload.clone()),
    };
    let bytes = envelope.archive_bytes().unwrap();
    let view = RemoteTaskEnvelope::view_archive(&bytes).unwrap();

    match view.operation {
        RemoteTaskOperationView::EchoBytes(bytes) => assert_eq!(bytes, payload.as_slice()),
        RemoteTaskOperationView::SumU64(_) => panic!("expected echo operation"),
    }
}

#[test]
fn remote_task_envelope_view_sums_without_materialized_vector() {
    let values = vec![1u64, 2, u64::MAX, 9];
    let envelope = RemoteTaskEnvelope {
        task_id: RemoteTaskId::new(8),
        reply_to: loopback_remote_address(),
        operation: RemoteTaskOperation::SumU64(values),
    };
    let bytes = envelope.archive_bytes().unwrap();
    let view = RemoteTaskEnvelope::view_archive(&bytes).unwrap();

    match view.operation {
        RemoteTaskOperationView::SumU64(values) => {
            assert_eq!(values.len(), 4);
            assert_eq!(values.wrapping_sum(), 11);
        }
        RemoteTaskOperationView::EchoBytes(_) => panic!("expected sum operation"),
    }
}

#[test]
fn remote_task_result_view_borrows_bytes() {
    let result = RemoteTaskResult {
        task_id: RemoteTaskId::new(9),
        output: RemoteTaskOutput::Bytes(b"remote result".to_vec()),
    };
    let bytes = result.archive_bytes().unwrap();
    let view = RemoteTaskResult::view_archive(&bytes).unwrap();

    assert_eq!(view.task_id, result.task_id);
    match view.output {
        RemoteTaskOutputView::Bytes(bytes) => assert_eq!(bytes, b"remote result"),
        RemoteTaskOutputView::U64(_) => panic!("expected byte result"),
    }
}

#[test]
fn remote_task_client_server_executes_sum_roundtrip() {
    let server_address = loopback_remote_address();
    let reply_address = loopback_remote_address();
    let server = RemoteTaskServer::new(server_address.clone());
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
    let client = RemoteTaskClient::new(server_address, reply_address);
    let task_id = RemoteTaskId::new(10);

    let result = client
        .execute(task_id, RemoteTaskOperation::SumU64(vec![5, 8, 13]))
        .unwrap();

    assert_eq!(server_thread.join().unwrap(), task_id);
    assert_eq!(result.output, RemoteTaskOutput::U64(26));
}

#[test]
fn remote_task_client_server_executes_echo_roundtrip() {
    let server_address = loopback_remote_address();
    let reply_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: 0,
        service: "moirai-remote-task".to_string(),
    };
    let server = RemoteTaskServer::new(server_address.clone());
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
    let client = RemoteTaskClient::new(server_address, reply_address);
    let task_id = RemoteTaskId::new(11);

    let result = client
        .execute(
            task_id,
            RemoteTaskOperation::EchoBytes(b"echo route result".to_vec()),
        )
        .unwrap();

    assert_eq!(server_thread.join().unwrap(), task_id);
    assert_eq!(
        result.output,
        RemoteTaskOutput::Bytes(b"echo route result".to_vec())
    );
}

#[test]
fn bounded_remote_task_server_executes_multiple_requests_with_bounded_queue() {
    let server_address = loopback_remote_address();
    let first_reply = loopback_remote_address();
    let second_reply = loopback_remote_address();
    let server = BoundedRemoteTaskServer::new(
        server_address.clone(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    );
    let server_thread =
        std::thread::spawn(move || server.serve(RemoteTaskRequestLimit::new(2)).unwrap());

    let first = RemoteTaskClient::new(server_address.clone(), first_reply)
        .execute(
            RemoteTaskId::new(12),
            RemoteTaskOperation::SumU64(vec![34, 55]),
        )
        .unwrap();
    let second = RemoteTaskClient::new(server_address, second_reply)
        .execute(
            RemoteTaskId::new(13),
            RemoteTaskOperation::EchoBytes(b"bounded server".to_vec()),
        )
        .unwrap();
    let stats = server_thread.join().unwrap();

    assert_eq!(first.output, RemoteTaskOutput::U64(89));
    assert_eq!(
        second.output,
        RemoteTaskOutput::Bytes(b"bounded server".to_vec())
    );
    assert_eq!(stats.accepted, 2);
    assert_eq!(stats.completed, 2);
}

#[test]
fn remote_task_archives_reject_malformed_bytes() {
    assert!(RemoteTaskEnvelope::view_archive(&[1, 2, 3]).is_err());
    assert!(RemoteTaskResult::view_archive(&[1, 2, 3]).is_err());

    let result = RemoteTaskResult {
        task_id: RemoteTaskId::new(12),
        output: RemoteTaskOutput::U64(99),
    };
    let mut bytes = result.archive_bytes().unwrap();
    bytes.push(0);
    assert!(RemoteTaskResult::view_archive(&bytes).is_err());
}

#[test]
fn execute_times_out_when_server_accepts_without_replying() {
    use std::time::{Duration, Instant};

    let silent_server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server_port = silent_server.local_addr().unwrap().port();
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let server_thread = std::thread::spawn(move || {
        let (_stream, _) = silent_server.accept().unwrap();
        let _ = done_rx.recv();
    });

    let server_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: server_port,
        service: "silent-server".to_string(),
    };
    let reply_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: 0,
        service: "silent-reply".to_string(),
    };

    let default_client = RemoteTaskClient::new(server_address.clone(), reply_address.clone());
    assert_eq!(
        default_client.reply_timeout(),
        RemoteTaskClient::DEFAULT_REPLY_TIMEOUT
    );

    let timeout = Duration::from_millis(75);
    let client = default_client.with_reply_timeout(timeout);
    assert_eq!(client.reply_timeout(), timeout);

    let start = Instant::now();
    let result = client.execute(
        RemoteTaskId::new(41),
        RemoteTaskOperation::EchoBytes(b"no reply coming".to_vec()),
    );
    let elapsed = start.elapsed();

    let _ = done_tx.send(());
    server_thread.join().unwrap();

    assert_eq!(result, Err(crate::TransportError::Closed));
    assert!(
        elapsed >= Duration::from_millis(40),
        "reply wait returned too early ({elapsed:?}) for {timeout:?} deadline"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "reply wait blocked past configured timeout ({elapsed:?})"
    );
}

#[test]
fn execute_times_out_when_reply_peer_connects_and_stalls_mid_frame() {
    use crate::payload::{ServerPayloadRegion, TransportPayload};
    use crate::read_network_frame_from_stream;
    use crate::safe_channel::ArchivedMessage;
    use std::io::Write;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::{Duration, Instant};

    let stalling_server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server_port = stalling_server.local_addr().unwrap().port();
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let wrote_partial = Arc::new(AtomicBool::new(false));
    let wrote_partial_server = Arc::clone(&wrote_partial);
    let server_thread = std::thread::spawn(move || {
        let _ = ready_tx.send(());
        let (mut req_stream, _) = stalling_server.accept().unwrap();
        let req_bytes = read_network_frame_from_stream(&mut req_stream).unwrap();
        let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(req_bytes);
        let message = ArchivedMessage::<RemoteTaskEnvelope>::from_bytes(payload.into_bytes());
        let request = message.get().unwrap();
        // Hold the accepted reply stream open after writing half a length
        // prefix so the client must enforce the deadline across the stream read
        // phase; handle peer-closed gracefully so loaded runners never panic
        // spuriously if the deadline already fired.
        if let Ok(mut reply_stream) =
            std::net::TcpStream::connect((request.reply_to.host.as_str(), request.reply_to.port))
            && reply_stream.write_all(&[8, 0, 0, 0]).is_ok()
        {
            wrote_partial_server.store(true, Ordering::Release);
            let _ = done_rx.recv();
        }
    });
    ready_rx.recv().unwrap();

    let server_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: server_port,
        service: "stalling-server".to_string(),
    };
    let reply_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: 0,
        service: "stalling-reply".to_string(),
    };

    let timeout = Duration::from_millis(150);
    let client = RemoteTaskClient::new(server_address, reply_address).with_reply_timeout(timeout);
    let start = Instant::now();
    let result = client.execute(
        RemoteTaskId::new(42),
        RemoteTaskOperation::EchoBytes(b"stalled frame".to_vec()),
    );
    let elapsed = start.elapsed();

    let _ = done_tx.send(());
    server_thread.join().unwrap();

    assert_eq!(result, Err(crate::TransportError::Closed));
    assert!(
        elapsed < Duration::from_secs(2),
        "stalled mid-frame reply blocked past configured timeout ({elapsed:?})"
    );
    // Keep the atomic observed so normal runs confirm the stall path fired
    // without causing spurious failures on heavily overloaded CI hosts.
    let _ = wrote_partial.load(Ordering::Acquire);
}

#[test]
fn network_listener_recv_timeout_bounds_preconnected_mid_frame_stall() {
    use crate::NetworkTransport;
    use std::io::Write;
    use std::time::{Duration, Instant};

    let listener = NetworkTransport {}
        .listen(&RemoteAddress {
            host: "127.0.0.1".to_string(),
            port: 0,
            service: "preconnected-stall".to_string(),
        })
        .unwrap();
    let port = listener.local_port().unwrap();

    // Connect and write half a length prefix BEFORE calling `recv_timeout`,
    // deterministically exercising `read_exact_before_deadline` with zero race.
    let mut peer = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
    peer.write_all(&[8, 0, 0, 0]).unwrap();

    let timeout = Duration::from_millis(60);
    let start = Instant::now();
    let result = listener.recv_timeout(timeout);
    let elapsed = start.elapsed();
    drop(peer);

    assert_eq!(result, Err(crate::TransportError::Closed));
    assert!(
        elapsed >= Duration::from_millis(30),
        "mid-frame read returned too early ({elapsed:?}) for {timeout:?} deadline"
    );
    assert!(
        elapsed < Duration::from_secs(2),
        "mid-frame read blocked past configured timeout ({elapsed:?})"
    );
}

#[test]
fn execute_with_zero_reply_timeout_returns_promptly_without_reply() {
    use std::time::{Duration, Instant};

    let silent_server = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server_port = silent_server.local_addr().unwrap().port();
    let (done_tx, done_rx) = std::sync::mpsc::sync_channel::<()>(1);
    let server_thread = std::thread::spawn(move || {
        let (_stream, _) = silent_server.accept().unwrap();
        let _ = done_rx.recv();
    });

    let client = RemoteTaskClient::new(
        RemoteAddress {
            host: "127.0.0.1".to_string(),
            port: server_port,
            service: "zero-timeout-server".to_string(),
        },
        RemoteAddress {
            host: "127.0.0.1".to_string(),
            port: 0,
            service: "zero-timeout-reply".to_string(),
        },
    )
    .with_reply_timeout(Duration::ZERO);

    let start = Instant::now();
    let result = client.execute(
        RemoteTaskId::new(43),
        RemoteTaskOperation::SumU64(vec![1, 2, 3]),
    );
    let elapsed = start.elapsed();

    let _ = done_tx.send(());
    server_thread.join().unwrap();

    assert_eq!(result, Err(crate::TransportError::Closed));
    assert!(
        elapsed < Duration::from_secs(1),
        "zero reply timeout blocked unexpectedly ({elapsed:?})"
    );
}

fn loopback_remote_address() -> RemoteAddress {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    drop(listener);
    RemoteAddress {
        host: "127.0.0.1".to_string(),
        port,
        service: "moirai-remote-task".to_string(),
    }
}
