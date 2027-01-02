#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use super::{
    BoundedRemoteTaskServer, RemoteTaskClient, RemoteTaskEnvelope, RemoteTaskId,
    RemoteTaskOperation, RemoteTaskOperationView, RemoteTaskOutput, RemoteTaskOutputView,
    RemoteTaskQueueCapacity, RemoteTaskRequestLimit, RemoteTaskResult, RemoteTaskServer,
    RemoteTaskServerStats, RemoteTaskWorkerCount,
};
use crate::payload::{ServerPayloadRegion, TransportPayload, archive_transport_payload};
use crate::safe_channel::{ArchiveSerialize, ArchiveView, ArchivedMessage};
use crate::{Address, NetworkTransport, RemoteAddress, Transport, TransportError};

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
        reply_to: ephemeral_reply_address(),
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
        reply_to: ephemeral_reply_address(),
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
    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let task_id = RemoteTaskId::new(10);

    let result = client
        .execute(task_id, RemoteTaskOperation::SumU64(vec![5, 8, 13]))
        .unwrap();

    assert_eq!(server_thread.join().unwrap(), task_id);
    assert_eq!(result.output, RemoteTaskOutput::U64(26));
}

#[test]
fn remote_task_client_server_executes_echo_roundtrip() {
    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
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
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread =
        std::thread::spawn(move || server.serve(RemoteTaskRequestLimit::new(2)).unwrap());

    let first = RemoteTaskClient::new(server_address.clone(), ephemeral_reply_address())
        .execute(
            RemoteTaskId::new(12),
            RemoteTaskOperation::SumU64(vec![34, 55]),
        )
        .unwrap();
    let second = RemoteTaskClient::new(server_address, ephemeral_reply_address())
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

/// The lazily binding `RemoteTaskServer::new(..).serve_one()` path still
/// completes a round trip. That path binds inside `serve_one`, so the client
/// can reach the port before the listener exists (#1127); a refused connect
/// consumes nothing, so the client retries until it is served.
#[test]
fn lazily_bound_remote_task_server_serve_one_round_trips_sum_after_client_retries() {
    let server_address = probed_loopback_address();
    let server = RemoteTaskServer::new(server_address.clone());
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let task_id = RemoteTaskId::new(14);
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);

    let result = loop {
        match client.execute(task_id, RemoteTaskOperation::SumU64(vec![3, 5, 8])) {
            Ok(result) => break result,
            Err(TransportError::Closed) if std::time::Instant::now() < deadline => {}
            Err(err) => panic!("lazily bound server never served the request: {err:?}"),
        }
    };

    assert_eq!(server_thread.join().unwrap(), task_id);
    assert_eq!(result.task_id, task_id);
    assert_eq!(result.output, RemoteTaskOutput::U64(16));
}

/// Regression for #1127: proves the bind-first path serves a request that
/// was sent before `serve_one` was called. The request waits in the bound
/// listener's backlog. Everything runs on one thread with no sleeps or
/// retries, so the order is deterministic.
#[test]
fn bound_remote_task_server_serves_request_sent_before_serve_one() {
    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    assert_ne!(
        server_address.port, 0,
        "port 0 must read back as the bound port"
    );
    assert_eq!(server_address.host, "127.0.0.1");
    assert_eq!(server_address.service, "moirai-remote-task");

    let reply = NetworkTransport {}
        .listen(&ephemeral_reply_address())
        .unwrap();
    let reply_to = RemoteAddress {
        port: reply.local_port().unwrap(),
        ..ephemeral_reply_address()
    };
    let task_id = RemoteTaskId::new(15);
    let envelope = RemoteTaskEnvelope {
        task_id,
        reply_to,
        operation: RemoteTaskOperation::SumU64(vec![1, 2, 3, 4]),
    };
    let request = archive_transport_payload::<ServerPayloadRegion, _>(&envelope).unwrap();

    NetworkTransport {}
        .send(&Address::Remote(server_address), request.into_bytes())
        .unwrap();
    assert_eq!(server.serve_one().unwrap(), task_id);

    let bytes = reply.recv().unwrap();
    let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(bytes);
    let message = ArchivedMessage::<RemoteTaskResult>::from_bytes(payload.into_bytes());
    let result = message.get().unwrap().into_owned();
    assert_eq!(result.task_id, task_id);
    assert_eq!(result.output, RemoteTaskOutput::U64(10));
}

#[test]
fn remote_task_server_bind_rejects_occupied_address() {
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = RemoteAddress {
        port: occupied.local_addr().unwrap().port(),
        ..ephemeral_reply_address()
    };

    assert!(matches!(
        RemoteTaskServer::new(address).bind(),
        Err(TransportError::Closed)
    ));
}

/// Regression for #1127 on the bounded path: clients connect before `serve`
/// runs, and their connections wait in the bound listener's backlog.
#[test]
fn bound_bounded_remote_task_server_serves_requests_sent_before_serve() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(2),
        RemoteTaskWorkerCount::new(2),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    assert_ne!(
        server_address.port, 0,
        "port 0 must read back as the bound port"
    );
    let clients = (0..3u64)
        .map(|request| {
            let server_address = server_address.clone();
            std::thread::spawn(move || {
                RemoteTaskClient::new(server_address, ephemeral_reply_address())
                    .execute(
                        RemoteTaskId::new(200 + request),
                        RemoteTaskOperation::SumU64(vec![request, request]),
                    )
                    .unwrap()
            })
        })
        .collect::<Vec<_>>();

    let stats = server.serve(RemoteTaskRequestLimit::new(3)).unwrap();

    for (request, client) in (0..3u64).zip(clients) {
        let result = client.join().unwrap();
        assert_eq!(result.task_id, RemoteTaskId::new(200 + request));
        assert_eq!(result.output, RemoteTaskOutput::U64(request * 2));
    }
    assert_eq!(stats, RemoteTaskServerStats::new(3, 3));
}

#[test]
fn bounded_remote_task_server_bind_and_serve_reject_occupied_address() {
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server = BoundedRemoteTaskServer::new(
        RemoteAddress {
            port: occupied.local_addr().unwrap().port(),
            ..ephemeral_reply_address()
        },
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    );

    assert!(matches!(server.bind(), Err(TransportError::Closed)));
    assert!(matches!(
        server.serve(RemoteTaskRequestLimit::new(1)),
        Err(TransportError::Closed)
    ));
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

fn ephemeral_reply_address() -> RemoteAddress {
    RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: 0,
        service: "moirai-remote-task".to_string(),
    }
}

/// A free loopback address for the lazily binding `RemoteTaskServer::new`
/// path, which cannot report an OS-assigned port.
///
/// The probe is released before `serve_one` binds, so the port is taken below
/// the default ephemeral ranges (Linux 32768+, macOS and Windows 49152+): no
/// port-`0` bind elsewhere in this test binary can be handed it in between,
/// and a client connect cannot self-connect to it.
fn probed_loopback_address() -> RemoteAddress {
    let port = (20_000..32_000)
        .find(|&port| std::net::TcpListener::bind(("127.0.0.1", port)).is_ok())
        .expect("a free loopback port below the ephemeral range");
    RemoteAddress {
        port,
        ..ephemeral_reply_address()
    }
}
