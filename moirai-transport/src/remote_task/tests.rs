#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use super::{
    BoundedRemoteTaskServer, RemoteTaskClient, RemoteTaskEnvelope, RemoteTaskId,
    RemoteTaskOperation, RemoteTaskOperationView, RemoteTaskOutput, RemoteTaskOutputView,
    RemoteTaskQueueCapacity, RemoteTaskRequestLimit, RemoteTaskResult, RemoteTaskServer,
    RemoteTaskServerStats, RemoteTaskWorkerCount,
};
use crate::payload::{ServerPayloadRegion, TransportPayload, archive_transport_payload};
use crate::safe_channel::{ArchiveSerialize, ArchiveView, ArchivedMessage};
use crate::{Address, NetworkTransport, RemoteAddress, Transport};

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
        reply_to: loopback(9),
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
        reply_to: loopback(9),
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
    let server = RemoteTaskServer::bind(loopback(0)).unwrap();
    let client = RemoteTaskClient::new(server.address().clone(), loopback(0));
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
    let task_id = RemoteTaskId::new(10);

    let result = client
        .execute(task_id, RemoteTaskOperation::SumU64(vec![5, 8, 13]))
        .unwrap();

    assert_eq!(server_thread.join().unwrap(), task_id);
    assert_eq!(result.output, RemoteTaskOutput::U64(26));
}

#[test]
fn remote_task_client_server_executes_echo_roundtrip() {
    let server = RemoteTaskServer::bind(loopback(0)).unwrap();
    let client = RemoteTaskClient::new(server.address().clone(), loopback(0));
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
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

/// Regression for #1127: a request sent before `serve_one` is even called
/// must be served. The lazily binding `RemoteTaskServer::new` creates its
/// listener inside `serve_one`, so this send would exhaust its connection
/// attempts and fail with `Closed`. Everything runs on one thread, with no
/// sleeps, so the order is deterministic.
#[test]
fn bound_remote_task_server_accepts_request_sent_before_serving() {
    let server = RemoteTaskServer::bind(loopback(0)).unwrap();
    assert_ne!(server.port(), 0, "port 0 must read back as the bound port");
    assert_eq!(server.address().port, server.port());
    assert_eq!(server.address().host, "127.0.0.1");
    assert_eq!(server.address().service, "moirai-remote-task");

    let reply = NetworkTransport {}.listen(&loopback(0)).unwrap();
    let reply_to = loopback(reply.local_port().unwrap());
    let task_id = RemoteTaskId::new(14);
    let envelope = RemoteTaskEnvelope {
        task_id,
        reply_to,
        operation: RemoteTaskOperation::SumU64(vec![1, 2, 3, 4]),
    };
    let request = archive_transport_payload::<ServerPayloadRegion, _>(&envelope).unwrap();

    NetworkTransport {}
        .send(
            &Address::Remote(server.address().clone()),
            request.into_bytes(),
        )
        .unwrap();
    assert_eq!(server.serve_one().unwrap(), task_id);

    let bytes = reply.recv().unwrap();
    let payload = TransportPayload::<ServerPayloadRegion>::from_bytes(bytes);
    let message = ArchivedMessage::<RemoteTaskResult>::from_bytes(payload.into_bytes());
    let result = message.get().unwrap().into_owned();
    assert_eq!(result.task_id, task_id);
    assert_eq!(result.output, RemoteTaskOutput::U64(10));
}

/// Regression for #1127: the client starts immediately after the serving
/// thread is spawned, with no readiness handshake or sleep, and the bound
/// listener serves repeated requests on the same port.
#[test]
fn bound_remote_task_server_serves_clients_started_immediately_after_spawn() {
    const REQUESTS: u64 = 8;
    let server = RemoteTaskServer::bind(loopback(0)).unwrap();
    let address = server.address().clone();
    let server_thread = std::thread::spawn(move || {
        (0..REQUESTS)
            .map(|_| server.serve_one().unwrap())
            .collect::<Vec<_>>()
    });

    for request in 0..REQUESTS {
        let result = RemoteTaskClient::new(address.clone(), loopback(0))
            .execute(
                RemoteTaskId::new(100 + request),
                RemoteTaskOperation::SumU64(vec![request, 1]),
            )
            .unwrap();
        assert_eq!(result.task_id, RemoteTaskId::new(100 + request));
        assert_eq!(result.output, RemoteTaskOutput::U64(request + 1));
    }

    let served = server_thread.join().unwrap();
    assert_eq!(
        served,
        (0..REQUESTS)
            .map(|request| RemoteTaskId::new(100 + request))
            .collect::<Vec<_>>()
    );
}

#[test]
fn bound_remote_task_server_rejects_occupied_address() {
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port();

    assert!(matches!(
        RemoteTaskServer::bind(loopback(port)),
        Err(crate::TransportError::Closed)
    ));
}

#[test]
fn bounded_remote_task_server_executes_multiple_requests_with_bounded_queue() {
    let server = RemoteTaskServer::bind(loopback(0)).unwrap();
    let server_address = server.address().clone();
    let server_thread = std::thread::spawn(move || {
        server
            .serve_bounded(
                RemoteTaskQueueCapacity::new(1),
                RemoteTaskWorkerCount::new(1),
                RemoteTaskRequestLimit::new(2),
            )
            .unwrap()
    });

    let first = RemoteTaskClient::new(server_address.clone(), loopback(0))
        .execute(
            RemoteTaskId::new(12),
            RemoteTaskOperation::SumU64(vec![34, 55]),
        )
        .unwrap();
    let second = RemoteTaskClient::new(server_address, loopback(0))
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
fn bounded_remote_task_server_serves_requests_queued_before_serving() {
    let server = RemoteTaskServer::bind(loopback(0)).unwrap();
    let server_address = server.address().clone();
    // Clients start before the bounded loop runs; their connections wait in
    // the bound listener's backlog.
    let clients = (0..3u64)
        .map(|request| {
            let server_address = server_address.clone();
            std::thread::spawn(move || {
                RemoteTaskClient::new(server_address, loopback(0))
                    .execute(
                        RemoteTaskId::new(200 + request),
                        RemoteTaskOperation::SumU64(vec![request, request]),
                    )
                    .unwrap()
            })
        })
        .collect::<Vec<_>>();

    let stats = server
        .serve_bounded(
            RemoteTaskQueueCapacity::new(2),
            RemoteTaskWorkerCount::new(2),
            RemoteTaskRequestLimit::new(3),
        )
        .unwrap();

    for (request, client) in (0..3u64).zip(clients) {
        let result = client.join().unwrap();
        assert_eq!(result.task_id, RemoteTaskId::new(200 + request));
        assert_eq!(result.output, RemoteTaskOutput::U64(request * 2));
    }
    assert_eq!(stats, RemoteTaskServerStats::new(3, 3));
}

#[test]
fn bounded_remote_task_server_type_still_serves_through_its_own_bind() {
    // `BoundedRemoteTaskServer::serve` keeps its bind-on-call behaviour; an
    // unbindable address still surfaces as `Closed` before any worker runs.
    let occupied = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let port = occupied.local_addr().unwrap().port();
    let server = BoundedRemoteTaskServer::new(
        loopback(port),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    );

    assert!(matches!(
        server.serve(RemoteTaskRequestLimit::new(1)),
        Err(crate::TransportError::Closed)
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

fn loopback(port: u16) -> RemoteAddress {
    RemoteAddress {
        host: "127.0.0.1".to_string(),
        port,
        service: "moirai-remote-task".to_string(),
    }
}
