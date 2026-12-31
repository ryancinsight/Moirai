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

#[test]
fn remote_task_client_unblocks_immediately_when_server_drops_without_replying() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: listener.local_addr().unwrap().port(),
        service: "moirai-drop-server".to_string(),
    };
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _request = crate::read_network_frame_from_stream(&mut stream).unwrap();
        // Drop the stream without sending a reply frame.
    });

    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let started = std::time::Instant::now();
    let result = client.execute(
        RemoteTaskId::new(20),
        RemoteTaskOperation::EchoBytes(b"expect immediate eof".to_vec()),
    );
    let elapsed = started.elapsed();

    server_thread.join().unwrap();
    assert!(matches!(result, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "client waited {elapsed:?} instead of unblocking immediately on peer EOF"
    );
}

#[test]
fn remote_task_client_unblocks_immediately_when_server_panics_before_replying() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: listener.local_addr().unwrap().port(),
        service: "moirai-panic-server".to_string(),
    };
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let _request = crate::read_network_frame_from_stream(&mut stream).unwrap();
        panic!("simulated server worker crash before replying");
    });

    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let started = std::time::Instant::now();
    let result = client.execute(
        RemoteTaskId::new(21),
        RemoteTaskOperation::SumU64(vec![1, 2, 3]),
    );
    let elapsed = started.elapsed();

    assert!(server_thread.join().is_err());
    assert!(matches!(result, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "client waited {elapsed:?} instead of unblocking immediately on server panic"
    );
}

#[test]
fn remote_task_server_supports_explicit_callback_reply_port() {
    use crate::Transport;

    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());

    let reply_listener = crate::NetworkTransport {}
        .listen(&ephemeral_reply_address())
        .unwrap();
    let reply_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: reply_listener.local_port().unwrap(),
        service: "moirai-callback-reply".to_string(),
    };
    let task_id = RemoteTaskId::new(22);
    let envelope = RemoteTaskEnvelope {
        task_id,
        reply_to: reply_address,
        operation: RemoteTaskOperation::SumU64(vec![10, 20, 30]),
    };
    let payload =
        crate::payload::archive_transport_payload::<crate::payload::ServerPayloadRegion, _>(
            &envelope,
        )
        .unwrap();
    crate::NetworkTransport {}
        .send(
            &crate::Address::Remote(server_address),
            payload.into_bytes(),
        )
        .unwrap();

    let reply_bytes = reply_listener.recv().unwrap();
    let view = RemoteTaskResult::view_archive(&reply_bytes).unwrap();
    assert_eq!(view.task_id, task_id);
    assert_eq!(view.output, RemoteTaskOutputView::U64(60));
    assert_eq!(server_thread.join().unwrap(), task_id);
}

#[test]
fn bounded_accept_timeout_unblocks_when_no_peer_connects() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let started = std::time::Instant::now();
    let result =
        crate::accept_network_stream_timeout(&listener, std::time::Duration::from_millis(40));
    let elapsed = started.elapsed();

    assert!(matches!(result, Err(crate::TransportError::Closed)));
    assert!(
        elapsed >= std::time::Duration::from_millis(30)
            && elapsed < std::time::Duration::from_secs(1),
        "bounded accept returned after unexpected duration {elapsed:?}"
    );
}

#[test]
fn bounded_remote_task_server_does_not_deadlock_when_worker_exits_on_malformed_request() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || server.serve(RemoteTaskRequestLimit::new(3)));

    // First connection sends malformed archive bytes, causing the single worker
    // to return an error and exit.
    let mut bad_stream = crate::connect_network_stream(&server_address).unwrap();
    crate::write_network_frame_to_stream(&mut bad_stream, &[1, 2, 3]).unwrap();
    // Wait for the server worker to drop `bad_stream` after rejecting it.
    assert!(matches!(
        crate::read_network_frame_from_stream(&mut bad_stream),
        Err(crate::TransportError::Closed)
    ));

    // Subsequent client requests must fail fast (never blocking in either the
    // client read or the server's bounded `sync_channel::send`).
    let started = std::time::Instant::now();
    let follow_up = RemoteTaskClient::new(server_address, ephemeral_reply_address()).execute(
        RemoteTaskId::new(23),
        RemoteTaskOperation::EchoBytes(b"after worker exit".to_vec()),
    );
    let elapsed = started.elapsed();

    assert!(matches!(follow_up, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "follow-up client waited {elapsed:?} after worker exit"
    );
    assert!(matches!(
        server_thread.join().unwrap(),
        Err(crate::TransportError::Closed)
    ));
}

#[test]
fn bounded_remote_task_server_exits_immediately_when_last_worker_dies_without_follow_up_client() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || server.serve(RemoteTaskRequestLimit::new(3)));

    // Send a single malformed request so the sole worker exits while the accept
    // loop is waiting for request #2 — with NO follow-up client ever connecting.
    let mut bad_stream = crate::connect_network_stream(&server_address).unwrap();
    crate::write_network_frame_to_stream(&mut bad_stream, &[0xFF, 0xFE, 0xFD]).unwrap();
    assert!(matches!(
        crate::read_network_frame_from_stream(&mut bad_stream),
        Err(crate::TransportError::Closed)
    ));

    let started = std::time::Instant::now();
    let server_result = server_thread.join().unwrap();
    let elapsed = started.elapsed();

    assert!(matches!(server_result, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "server waited {elapsed:?} in accept() after all workers exited"
    );
}

#[test]
fn bounded_remote_task_server_drains_concurrent_queue_saturation_cleanly_on_malformed_request() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || server.serve(RemoteTaskRequestLimit::new(4)));

    // Saturate the 1-slot queue with a malformed request alongside concurrent
    // valid clients so queued and in-flight streams must all unwind promptly.
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(4));
    let mut handles = Vec::new();
    {
        let addr = server_address.clone();
        let barrier = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            if let Ok(mut bad) = crate::connect_network_stream(&addr) {
                let _ = crate::write_network_frame_to_stream(&mut bad, &[1, 2, 3]);
                let _ = crate::read_network_frame_from_stream(&mut bad);
            }
        }));
    }
    for id in 30u64..33 {
        let addr = server_address.clone();
        let barrier = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            let result = RemoteTaskClient::new(addr, ephemeral_reply_address()).execute(
                RemoteTaskId::new(id),
                RemoteTaskOperation::SumU64(vec![id, 1]),
            );
            // Each valid client either completed before the malformed frame
            // killed the worker, or received immediate `Closed`.
            if let Ok(res) = result {
                assert_eq!(res.output, RemoteTaskOutput::U64(id + 1));
            }
        }));
    }

    let started = std::time::Instant::now();
    for handle in handles {
        handle.join().unwrap();
    }
    let server_result = server_thread.join().unwrap();
    let elapsed = started.elapsed();

    assert!(matches!(server_result, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(2),
        "saturated bounded server took {elapsed:?} to unwind after malformed request"
    );
}

#[test]
fn remote_task_client_unblocks_immediately_on_partial_length_prefix_and_partial_body_eof() {
    use std::io::Write;

    for (label, reply_chunks) in [
        ("partial-length-prefix", vec![0x10u8, 0x00, 0x00, 0x00]),
        ("partial-body-after-1024-header", {
            let mut bytes = 1024u64.to_le_bytes().to_vec();
            bytes.extend_from_slice(&[0xABu8; 10]);
            bytes
        }),
    ] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let server_address = RemoteAddress {
            host: "127.0.0.1".to_string(),
            port: listener.local_addr().unwrap().port(),
            service: label.to_string(),
        };
        let server_thread = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _request = crate::read_network_frame_from_stream(&mut stream).unwrap();
            stream.write_all(&reply_chunks).unwrap();
            // Drop stream immediately to send TCP FIN mid-frame.
        });

        let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
        let started = std::time::Instant::now();
        let result = client.execute(
            RemoteTaskId::new(24),
            RemoteTaskOperation::EchoBytes(b"expect immediate partial eof".to_vec()),
        );
        let elapsed = started.elapsed();

        server_thread.join().unwrap();
        assert!(
            matches!(result, Err(crate::TransportError::Closed)),
            "{label} must surface TransportError::Closed"
        );
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "{label} waited {elapsed:?} instead of failing immediately on EOF"
        );
    }
}

#[test]
fn bounded_accept_handles_duration_max_without_overflow_when_peer_connects() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let connector = std::thread::spawn(move || {
        let _stream = std::net::TcpStream::connect(addr).unwrap();
    });

    let stream = crate::accept_network_stream_timeout(&listener, std::time::Duration::MAX).unwrap();
    drop(stream);
    connector.join().unwrap();
}

#[test]
fn remote_task_session_reuses_single_bidirectional_stream_across_many_rpcs() {
    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    let count = 64usize;
    let server_thread = std::thread::spawn(move || {
        server
            .serve_session(RemoteTaskRequestLimit::new(count))
            .unwrap()
    });

    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let mut session = client.connect_session().unwrap();
    for i in 0..count as u64 {
        let res = session
            .execute(
                RemoteTaskId::new(100 + i),
                RemoteTaskOperation::SumU64(vec![i, i + 1, 10]),
            )
            .unwrap();
        assert_eq!(res.output, RemoteTaskOutput::U64(2 * i + 11));
    }
    // Clean client close after completing `count` RPCs.
    drop(session);

    let stats = server_thread.join().unwrap();
    assert_eq!(stats.accepted, count);
    assert_eq!(stats.completed, count);
}

#[test]
fn remote_task_session_server_exits_cleanly_on_early_client_eof() {
    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || {
        server
            .serve_session(RemoteTaskRequestLimit::new(16))
            .unwrap()
    });

    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let mut session = client.connect_session().unwrap();
    for i in 0..3u64 {
        let res = session
            .execute(
                RemoteTaskId::new(200 + i),
                RemoteTaskOperation::EchoBytes(vec![i as u8; 16]),
            )
            .unwrap();
        assert_eq!(res.output, RemoteTaskOutput::Bytes(vec![i as u8; 16]));
    }
    drop(session);

    let stats = server_thread.join().unwrap();
    assert_eq!(stats.accepted, 3);
    assert_eq!(stats.completed, 3);
}

#[test]
fn remote_task_session_unblocks_immediately_when_server_drops_mid_session() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: listener.local_addr().unwrap().port(),
        service: "moirai-session-drop".to_string(),
    };
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        // Serve the first request normally, then read the second and drop without replying.
        let mut rx = Vec::new();
        assert!(crate::read_network_frame_into(&mut stream, &mut rx).unwrap());
        let req = RemoteTaskEnvelope::view_archive(&rx).unwrap();
        let res = super::execute_remote_task(&req);
        let bytes = crate::payload::archive_transport_payload::<
            crate::payload::ServerPayloadRegion,
            _,
        >(&res)
        .unwrap()
        .into_bytes();
        crate::write_network_frame_to_stream(&mut stream, &bytes).unwrap();

        assert!(crate::read_network_frame_into(&mut stream, &mut rx).unwrap());
        // Drop stream without replying to request #2.
    });

    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let mut session = client.connect_session().unwrap();
    let first = session
        .execute(
            RemoteTaskId::new(301),
            RemoteTaskOperation::SumU64(vec![4, 5]),
        )
        .unwrap();
    assert_eq!(first.output, RemoteTaskOutput::U64(9));

    let started = std::time::Instant::now();
    let second = session.execute(
        RemoteTaskId::new(302),
        RemoteTaskOperation::SumU64(vec![6, 7]),
    );
    let elapsed = started.elapsed();

    server_thread.join().unwrap();
    assert!(matches!(second, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "session waited {elapsed:?} instead of failing immediately on server EOF"
    );
}

#[test]
fn remote_task_session_zero_limit_returns_immediately_without_blocking() {
    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let started = std::time::Instant::now();
    let stats = server
        .serve_session(RemoteTaskRequestLimit::new(0))
        .unwrap();
    let elapsed = started.elapsed();

    assert_eq!(stats.accepted, 0);
    assert_eq!(stats.completed, 0);
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "zero-limit serve_session waited {elapsed:?} instead of returning immediately"
    );

    let unbound = RemoteTaskServer::new(ephemeral_reply_address());
    let started = std::time::Instant::now();
    let stats = unbound
        .serve_session(RemoteTaskRequestLimit::new(0))
        .unwrap();
    assert_eq!(stats.accepted, 0);
    assert_eq!(stats.completed, 0);
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
}

#[test]
fn remote_task_session_handles_large_payloads_and_rejects_oversized_request_without_poisoning() {
    let server = RemoteTaskServer::new(ephemeral_reply_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || {
        server
            .serve_session(RemoteTaskRequestLimit::new(3))
            .unwrap()
    });

    let client = RemoteTaskClient::new(server_address, ephemeral_reply_address());
    let mut session = client.connect_session().unwrap();

    // Exercise payloads well above the 1016-byte stack-coalescing threshold.
    let large_echo: Vec<u8> = (0..8192).map(|i| (i % 251) as u8).collect();
    let echo_res = session
        .execute(
            RemoteTaskId::new(401),
            RemoteTaskOperation::EchoBytes(large_echo.clone()),
        )
        .unwrap();
    assert_eq!(echo_res.output, RemoteTaskOutput::Bytes(large_echo));

    // Client-side >16 MiB request is rejected BEFORE writing to the socket, so
    // the persistent stream remains synchronized and reusable.
    let oversized = vec![0xAAu8; 16 * 1024 * 1024 + 1];
    assert!(matches!(
        session.execute(
            RemoteTaskId::new(402),
            RemoteTaskOperation::EchoBytes(oversized),
        ),
        Err(crate::TransportError::Full)
    ));
    assert!(!session.is_closed());

    // Subsequent large SumU64 RPC succeeds on the exact same session.
    let values: Vec<u64> = (1..=512).collect();
    let sum_res = session
        .execute(RemoteTaskId::new(403), RemoteTaskOperation::SumU64(values))
        .unwrap();
    assert_eq!(sum_res.output, RemoteTaskOutput::U64(512 * 513 / 2));

    // Clean early close after 2 completed RPCs.
    drop(session);
    let stats = server_thread.join().unwrap();
    assert_eq!(stats.accepted, 2);
    assert_eq!(stats.completed, 2);
}

#[test]
fn remote_task_session_poisons_on_oversized_and_truncated_server_frames() {
    use std::io::Write;

    // Case 1: Server declares >16 MiB length prefix followed by trailing bytes.
    // The client must reject with `Full`, poison the session, and fail any
    // follow-up call immediately with `Closed` instead of reading stale bytes.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let server_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: listener.local_addr().unwrap().port(),
        service: "moirai-session-oversized".to_string(),
    };
    let server_thread = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let mut rx = Vec::new();
        assert!(crate::read_network_frame_into(&mut stream, &mut rx).unwrap());
        let bad_len = (16u64 * 1024 * 1024 + 64).to_le_bytes();
        stream.write_all(&bad_len).unwrap();
        stream.write_all(&[0xDEu8; 32]).unwrap();
    });

    let mut session = RemoteTaskClient::new(server_address, ephemeral_reply_address())
        .connect_session()
        .unwrap();
    assert!(matches!(
        session.execute(
            RemoteTaskId::new(501),
            RemoteTaskOperation::SumU64(vec![1, 2]),
        ),
        Err(crate::TransportError::Full)
    ));
    assert!(session.is_closed());
    assert!(matches!(
        session.execute(
            RemoteTaskId::new(502),
            RemoteTaskOperation::SumU64(vec![3, 4]),
        ),
        Err(crate::TransportError::Closed)
    ));
    server_thread.join().unwrap();

    // Case 2: Server truncates mid-length-prefix and mid-body on persistent session.
    for chunk in [vec![0x20u8, 0x00, 0x00], {
        let mut body_trunc = 64u64.to_le_bytes().to_vec();
        body_trunc.extend_from_slice(&[0x11u8; 8]);
        body_trunc
    }] {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let server_address = RemoteAddress {
            host: "127.0.0.1".to_string(),
            port: listener.local_addr().unwrap().port(),
            service: "moirai-session-trunc".to_string(),
        };
        let server_thread = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut rx = Vec::new();
            assert!(crate::read_network_frame_into(&mut stream, &mut rx).unwrap());
            stream.write_all(&chunk).unwrap();
        });

        let mut session = RemoteTaskClient::new(server_address, ephemeral_reply_address())
            .connect_session()
            .unwrap();
        assert!(matches!(
            session.execute(
                RemoteTaskId::new(503),
                RemoteTaskOperation::SumU64(vec![7, 8]),
            ),
            Err(crate::TransportError::Closed)
        ));
        assert!(session.is_closed());
        server_thread.join().unwrap();
    }
}

#[test]
fn remote_task_session_rejects_nonzero_callback_reply_port() {
    let client = RemoteTaskClient::new(
        RemoteAddress {
            host: "127.0.0.1".to_string(),
            port: 9999,
            service: "moirai-test".to_string(),
        },
        RemoteAddress {
            host: "127.0.0.1".to_string(),
            port: 8888,
            service: "moirai-reply".to_string(),
        },
    );
    assert!(matches!(
        client.connect_session(),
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

fn ephemeral_reply_address() -> RemoteAddress {
    RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: 0,
        service: "moirai-remote-task".to_string(),
    }
}

#[test]
fn bounded_remote_task_server_serve_sessions_reuses_streams_across_concurrent_clients() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(2),
        RemoteTaskWorkerCount::new(2),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    // 4 clients x 16 RPCs = 64 total requests served by 2 workers (queue cap 2),
    // exercising both multi-frame keep-alive reuse and worker rollover on clean EOF.
    let clients = 4usize;
    let per_client = 16usize;
    let total = clients * per_client;
    let server_thread = std::thread::spawn(move || {
        server
            .serve_sessions(RemoteTaskRequestLimit::new(total))
            .unwrap()
    });

    let mut handles = Vec::with_capacity(clients);
    for client_id in 0..clients {
        let addr = server_address.clone();
        handles.push(std::thread::spawn(move || {
            let mut session = RemoteTaskClient::new(addr, ephemeral_reply_address())
                .connect_session()
                .unwrap();
            for step in 0..per_client {
                let id = (client_id * 100 + step) as u64;
                if step % 2 == 0 {
                    let res = session
                        .execute(
                            RemoteTaskId::new(id),
                            RemoteTaskOperation::SumU64(vec![id, 10, 20]),
                        )
                        .unwrap();
                    assert_eq!(res.output, RemoteTaskOutput::U64(id + 30));
                } else {
                    let payload = format!("bounded-session-{client_id}-{step}").into_bytes();
                    let res = session
                        .execute(
                            RemoteTaskId::new(id),
                            RemoteTaskOperation::EchoBytes(payload.clone()),
                        )
                        .unwrap();
                    assert_eq!(res.output, RemoteTaskOutput::Bytes(payload));
                }
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }
    let stats = server_thread.join().unwrap();
    assert_eq!(stats.accepted, total);
    assert_eq!(stats.completed, total);
}

#[test]
fn bounded_remote_task_server_serve_sessions_wakes_idle_keepalive_peer_immediately_at_limit() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(2),
        RemoteTaskWorkerCount::new(2),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || {
        server
            .serve_sessions(RemoteTaskRequestLimit::new(4))
            .unwrap()
    });

    // Client A connects and holds an idle keep-alive session open (0 RPCs sent).
    let mut idle_session = RemoteTaskClient::new(server_address.clone(), ephemeral_reply_address())
        .connect_session()
        .unwrap();

    // Client B executes all 4 budgeted RPCs over one persistent stream.
    let mut active_session = RemoteTaskClient::new(server_address, ephemeral_reply_address())
        .connect_session()
        .unwrap();
    for i in 0..4u64 {
        let res = active_session
            .execute(
                RemoteTaskId::new(700 + i),
                RemoteTaskOperation::SumU64(vec![i, 100]),
            )
            .unwrap();
        assert_eq!(res.output, RemoteTaskOutput::U64(100 + i));
    }

    // Server must shut down immediately without waiting for `idle_session` to
    // close or hitting the 30-second socket read timeout.
    let started = std::time::Instant::now();
    let stats = server_thread.join().unwrap();
    let elapsed = started.elapsed();

    assert_eq!(stats.accepted, 4);
    assert_eq!(stats.completed, 4);
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "serve_sessions waited {elapsed:?} for an idle keep-alive peer"
    );

    // Subsequent execution on the idle peer immediately sees `Closed`.
    assert!(matches!(
        idle_session.execute(RemoteTaskId::new(799), RemoteTaskOperation::SumU64(vec![1]),),
        Err(crate::TransportError::Closed)
    ));
}

#[test]
fn bounded_remote_task_server_serve_sessions_repeatedly_wakes_idle_keepalive_peers_at_limit() {
    for round in 0..24u64 {
        let server = BoundedRemoteTaskServer::new(
            ephemeral_reply_address(),
            RemoteTaskQueueCapacity::new(2),
            RemoteTaskWorkerCount::new(2),
        )
        .bind()
        .unwrap();
        let server_address = server.local_address().clone();
        let server_thread = std::thread::spawn(move || {
            server
                .serve_sessions(RemoteTaskRequestLimit::new(2))
                .unwrap()
        });

        let _idle_session =
            RemoteTaskClient::new(server_address.clone(), ephemeral_reply_address())
                .connect_session()
                .unwrap();

        let mut active_session = RemoteTaskClient::new(server_address, ephemeral_reply_address())
            .connect_session()
            .unwrap();
        for i in 0..2u64 {
            let res = active_session
                .execute(
                    RemoteTaskId::new(900 + round * 4 + i),
                    RemoteTaskOperation::SumU64(vec![round, i]),
                )
                .unwrap();
            assert_eq!(res.output, RemoteTaskOutput::U64(round + i));
        }

        let started = std::time::Instant::now();
        let stats = server_thread.join().unwrap();
        let elapsed = started.elapsed();

        assert_eq!(stats.accepted, 2);
        assert_eq!(stats.completed, 2);
        assert!(
            elapsed < std::time::Duration::from_secs(1),
            "round {round}: serve_sessions waited {elapsed:?} for an idle keep-alive peer"
        );
    }
}

#[test]
fn bounded_remote_task_server_serve_sessions_unwinds_immediately_on_worker_exhaustion() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread =
        std::thread::spawn(move || server.serve_sessions(RemoteTaskRequestLimit::new(8)));

    // Empty probe connection closes cleanly without consuming budget or failing.
    let probe = crate::connect_network_stream(&server_address).unwrap();
    drop(probe);

    // Malformed frame kills the sole worker; accept loop must wake immediately.
    let mut bad = crate::connect_network_stream(&server_address).unwrap();
    crate::write_network_frame_to_stream(&mut bad, &[0xFF, 0x00, 0xAA]).unwrap();
    assert!(matches!(
        crate::read_network_frame_from_stream(&mut bad),
        Err(crate::TransportError::Closed)
    ));

    let started = std::time::Instant::now();
    let result = server_thread.join().unwrap();
    let elapsed = started.elapsed();

    assert!(matches!(result, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "serve_sessions waited {elapsed:?} after all workers exited"
    );
}

#[test]
fn bounded_remote_task_server_serve_sessions_zero_limit_returns_immediately() {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    )
    .bind()
    .unwrap();
    let started = std::time::Instant::now();
    let stats = server
        .serve_sessions(RemoteTaskRequestLimit::new(0))
        .unwrap();
    assert_eq!(stats.accepted, 0);
    assert_eq!(stats.completed, 0);
    assert!(started.elapsed() < std::time::Duration::from_secs(1));

    let unbound = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    );
    let started = std::time::Instant::now();
    let stats = unbound
        .serve_sessions(RemoteTaskRequestLimit::new(0))
        .unwrap();
    assert_eq!(stats.accepted, 0);
    assert_eq!(stats.completed, 0);
    assert!(started.elapsed() < std::time::Duration::from_secs(1));
}

#[test]
fn bounded_remote_task_server_serve_sessions_unwinds_immediately_when_last_ticket_fails_in_multi_worker_pool()
 {
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(2),
        RemoteTaskWorkerCount::new(2),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread =
        std::thread::spawn(move || server.serve_sessions(RemoteTaskRequestLimit::new(1)));

    // Client A parks Worker 1 in `SLOT_READING` with an idle keep-alive stream.
    let mut idle_session = RemoteTaskClient::new(server_address.clone(), ephemeral_reply_address())
        .connect_session()
        .unwrap();

    // Client B sends a malformed archive to Worker 0, which claims `prev_budget == 1`
    // and then fails inside `view_archive`. Both Worker 1 and the accept loop must
    // unwind immediately rather than hanging until `NETWORK_IO_TIMEOUT` (30s).
    let mut bad = crate::connect_network_stream(&server_address).unwrap();
    crate::write_network_frame_to_stream(&mut bad, &[0xFF, 0x00, 0xAA]).unwrap();
    assert!(matches!(
        crate::read_network_frame_from_stream(&mut bad),
        Err(crate::TransportError::Closed)
    ));

    let started = std::time::Instant::now();
    let result = server_thread.join().unwrap();
    let elapsed = started.elapsed();

    assert!(matches!(result, Err(crate::TransportError::Closed)));
    assert!(
        elapsed < std::time::Duration::from_secs(1),
        "serve_sessions hung for {elapsed:?} after a worker failed on the last ticket"
    );
    assert!(matches!(
        idle_session.execute(RemoteTaskId::new(801), RemoteTaskOperation::SumU64(vec![1]),),
        Err(crate::TransportError::Closed)
    ));
}

#[test]
fn bounded_remote_task_server_serve_sessions_unwinds_cleanly_when_accept_blocked_on_full_queue() {
    // worker_count = 1, queue_capacity = 1, limit = 1:
    // Client 1 occupies the sole worker, Client 2 fills the 1-slot sync_channel,
    // Client 3 blocks the accept loop inside `sender.send(stream)`. When Client 1
    // finishes the budgeted RPC, worker shutdown disconnects the queue so the
    // accept loop exits cleanly with `Ok(stats(1, 1))` instead of failing or hanging.
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(1),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread =
        std::thread::spawn(move || server.serve_sessions(RemoteTaskRequestLimit::new(1)));

    let mut client1 = RemoteTaskClient::new(server_address.clone(), ephemeral_reply_address())
        .connect_session()
        .unwrap();
    let _client2 = crate::connect_network_stream(&server_address).unwrap();
    let _client3 = crate::connect_network_stream(&server_address).unwrap();
    let _client4 = crate::connect_network_stream(&server_address).unwrap();
    // Give the accept loop a brief moment to saturate `sync_channel` and park in `sender.send`.
    std::thread::sleep(std::time::Duration::from_millis(10));

    let res = client1
        .execute(
            RemoteTaskId::new(810),
            RemoteTaskOperation::SumU64(vec![11, 22, 33]),
        )
        .unwrap();
    assert_eq!(res.output, RemoteTaskOutput::U64(66));

    let started = std::time::Instant::now();
    let stats = server_thread.join().unwrap().unwrap();
    assert_eq!(stats.accepted, 1);
    assert_eq!(stats.completed, 1);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(1),
        "serve_sessions took {:?} to unwind saturated accept queue",
        started.elapsed()
    );
}

#[test]
fn bounded_remote_task_server_serve_sessions_preserves_full_error_and_supports_callback_reply() {
    use std::io::Write;

    // 1. Oversized declared length must surface `TransportError::Full` (not masked as `Closed`).
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(1),
        RemoteTaskWorkerCount::new(2),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread =
        std::thread::spawn(move || server.serve_sessions(RemoteTaskRequestLimit::new(2)));

    let mut oversized = crate::connect_network_stream(&server_address).unwrap();
    let bad_len = (16u64 * 1024 * 1024 + 1).to_le_bytes();
    oversized.write_all(&bad_len).unwrap();

    let started = std::time::Instant::now();
    let result = server_thread.join().unwrap();
    assert!(
        matches!(result, Err(crate::TransportError::Full)),
        "expected TransportError::Full, got {result:?}"
    );
    assert!(started.elapsed() < std::time::Duration::from_secs(1));

    // 2. Explicit nonzero `reply_to` callback port works over `serve_sessions`.
    let server = BoundedRemoteTaskServer::new(
        ephemeral_reply_address(),
        RemoteTaskQueueCapacity::new(2),
        RemoteTaskWorkerCount::new(2),
    )
    .bind()
    .unwrap();
    let server_address = server.local_address().clone();
    let server_thread = std::thread::spawn(move || {
        server
            .serve_sessions(RemoteTaskRequestLimit::new(1))
            .unwrap()
    });

    let reply_listener = crate::NetworkTransport {}
        .listen(&ephemeral_reply_address())
        .unwrap();
    let reply_addr = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: reply_listener.local_port().unwrap(),
        service: "moirai-callback-reply".to_string(),
    };
    let client = RemoteTaskClient::new(server_address, reply_addr);
    let reply_thread = std::thread::spawn(move || reply_listener.recv().unwrap());
    let mut stream = crate::connect_network_stream(&client.server).unwrap();
    let envelope = RemoteTaskEnvelope {
        task_id: RemoteTaskId::new(820),
        operation: RemoteTaskOperation::SumU64(vec![19, 23]),
        reply_to: client.reply_to.clone(),
    };
    crate::write_network_frame_to_stream(&mut stream, &envelope.archive_bytes().unwrap()).unwrap();
    let reply_bytes = reply_thread.join().unwrap();
    let result = RemoteTaskResult::view_archive(&reply_bytes).unwrap();
    assert_eq!(result.task_id, RemoteTaskId::new(820));
    assert_eq!(result.output, super::RemoteTaskOutputView::U64(42));

    let stats = server_thread.join().unwrap();
    assert_eq!(stats.accepted, 1);
    assert_eq!(stats.completed, 1);
}
