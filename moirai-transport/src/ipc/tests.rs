use super::*;
use std::sync::atomic::AtomicUsize;
use std::sync::mpsc::sync_channel;
use std::time::Duration;

#[test]
fn ipc_transport_round_trips_through_shared_memory() {
    let ipc = IpcTransport::new();
    let addr = Address::Local("/moirai_ipc_transport_roundtrip".to_string());

    ipc.send(&addr, b"hello ipc".to_vec()).expect("send");
    ipc.send(&addr, b"second".to_vec()).expect("send");

    // FIFO delivery across the shared-memory ring.
    assert_eq!(ipc.recv(&addr).expect("recv"), b"hello ipc");
    assert_eq!(ipc.recv(&addr).expect("recv"), b"second");
    assert_eq!(ipc.recv(&addr), Err(TransportError::Empty));
}

#[test]
fn ipc_transport_attaches_across_separate_handles() {
    // Two independent transports (as two processes would) sharing one segment:
    // the first creates it, the second attaches.
    let sender = IpcTransport::new();
    let receiver = IpcTransport::new();
    let addr = Address::Local("/moirai_ipc_transport_attach".to_string());

    sender.send(&addr, b"cross-handle".to_vec()).expect("send");
    assert_eq!(receiver.recv(&addr).expect("recv"), b"cross-handle");
}

#[test]
fn ipc_transport_rejects_oversized_and_non_local() {
    let ipc = IpcTransport::new();
    let addr = Address::Local("/moirai_ipc_transport_oversized".to_string());

    let too_big = vec![0u8; IPC_FRAME_DATA + 1];
    assert_eq!(ipc.send(&addr, too_big), Err(TransportError::Full));

    let remote = Address::Remote(crate::RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: 1,
        service: "x".to_string(),
    });
    assert_eq!(ipc.send(&remote, vec![1]), Err(TransportError::Closed));
    assert!(!ipc.supports(&remote));
    assert!(ipc.supports(&addr));
}

#[test]
fn attach_fails_fast_on_permission_denied() {
    use moirai_core::ipc::IpcError;

    let open_calls = AtomicUsize::new(0);
    let create_calls = AtomicUsize::new(0);
    let result = attach::attach_with(
        || {
            open_calls.fetch_add(1, Ordering::Relaxed);
            Err(IpcError::PermissionDenied)
        },
        || {
            create_calls.fetch_add(1, Ordering::Relaxed);
            Err(IpcError::AlreadyExists)
        },
    );
    assert!(matches!(result, Err(TransportError::Closed)));
    assert_eq!(open_calls.load(Ordering::Relaxed), 1);
    assert_eq!(create_calls.load(Ordering::Relaxed), 0);
}

#[cfg(unix)]
#[test]
fn send_fails_immediately_on_insecure_segment_permissions() {
    let name = format!("/moirai_ipc_perm_denied_{}", std::process::id());
    let _owner = SharedQueue::<IpcFrame>::create_with_mode(&name, IPC_QUEUE_CAPACITY, 0o644)
        .expect("create world-readable test segment");
    let ipc = IpcTransport::new();
    assert_eq!(
        ipc.send(&Address::Local(name), b"blocked".to_vec()),
        Err(TransportError::Closed)
    );
    assert_eq!(ipc.segment_count(), 0);
}

#[test]
fn send_and_recv_proceed_while_unrelated_attach_is_blocked() {
    let ipc = Arc::new(IpcTransport::new());
    let existing_name = format!("/moirai_ipc_unblocked_{}", std::process::id());
    let existing = Address::Local(existing_name);
    ipc.send(&existing, b"warm".to_vec()).expect("seed");

    let (entered_tx, entered_rx) = sync_channel(1);
    let (release_tx, release_rx) = sync_channel(1);
    let ipc_attach = Arc::clone(&ipc);
    let attacher = std::thread::spawn(move || {
        ipc_attach.segment_handle_with("/moirai_ipc_blocked_attach", |_| {
            entered_tx.send(()).expect("signal attach entered");
            release_rx.recv().expect("wait for release");
            Err(TransportError::Closed)
        })
    });

    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("attach must start");
    assert_eq!(ipc.recv(&existing).expect("unblocked recv"), b"warm");
    ipc.send(&existing, b"still-live".to_vec())
        .expect("unblocked send");
    assert_eq!(ipc.recv(&existing).expect("second recv"), b"still-live");

    release_tx.send(()).expect("release attach");
    assert!(matches!(
        attacher.join().expect("attacher"),
        Err(TransportError::Closed)
    ));
}

#[test]
fn close_clear_and_bounded_lru_retention_manage_segments() {
    let pid = std::process::id();
    let ipc = IpcTransport::with_max_segments(2);
    let name_a = format!("/moirai_ipc_lru_a_{pid}");
    let name_b = format!("/moirai_ipc_lru_b_{pid}");
    let name_c = format!("/moirai_ipc_lru_c_{pid}");

    ipc.send(&Address::Local(name_a.clone()), b"a".to_vec())
        .expect("send a");
    ipc.send(&Address::Local(name_b.clone()), b"b".to_vec())
        .expect("send b");
    assert_eq!(ipc.segment_count(), 2);

    // Touch A so B becomes least-recently-used.
    assert_eq!(
        ipc.recv(&Address::Local(name_a.clone())).expect("recv a"),
        b"a"
    );
    ipc.send(&Address::Local(name_c.clone()), b"c".to_vec())
        .expect("send c");
    assert_eq!(ipc.segment_count(), 2);
    assert!(ipc.close_segment(&name_a));
    assert!(!ipc.close_segment(&name_b), "B should have been evicted");
    assert_eq!(ipc.segment_count(), 1);

    ipc.clear_segments();
    assert_eq!(ipc.segment_count(), 0);
}
