#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use super::{
    ProcessEndpoint, RouteAddressBook, RouteNamespace, RouteService, RoutedArchivedReceiver,
    RoutedProcessTaskClient, RoutedRemoteTaskClient,
};
use crate::route::{RoutedArchivedSender, ServerEndpoint};
use crate::{
    Address, RemoteAddress,
    process::{ProcessDropPolicy, ProcessOutcome, ProcessSpec, ProcessWaitPolicy},
    remote_task::{RemoteTaskId, RemoteTaskOperation, RemoteTaskOutput, RemoteTaskServer},
};
use moirai_core::Priority;
use moirai_executor::schedule::{
    AcceleratorCounts, AcceleratorRoutePolicy, AsyncLanesPerProcess, AsyncTask, HybridRoutePolicy,
    HybridRouter, ProcessCount, RouteTopology, SchedulerRoute, ServerCount, ServerId,
    ServerRoutePolicy, SyncTask, ThreadRoutePolicy, WorkerCount,
};
use std::{sync::Arc, time::Duration};

fn topology(servers: usize) -> RouteTopology {
    RouteTopology::new(
        WorkerCount::new(4),
        ProcessCount::new(3),
        AsyncLanesPerProcess::new(2),
        ServerCount::new(servers),
    )
}

fn address_book() -> RouteAddressBook {
    address_book_for_port(9700)
}

fn address_book_for_port(port: u16) -> RouteAddressBook {
    RouteAddressBook::new(
        RouteNamespace::new("scheduler-route"),
        vec![ServerEndpoint::new(
            ServerId::new(0),
            "127.0.0.1",
            port,
            RouteService::new("moirai-route"),
        )],
    )
}

fn ephemeral_remote_address() -> RemoteAddress {
    RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: 0,
        service: "moirai-route".to_string(),
    }
}

fn process_route_sequence(
    router: &HybridRouter<HybridRoutePolicy>,
) -> (usize, moirai_executor::schedule::ProcessId) {
    (0..64)
        .find_map(
            |sequence| match router.select::<AsyncTask>(Priority::High, sequence) {
                SchedulerRoute::Process(route) => Some((sequence, route.process)),
                SchedulerRoute::Thread(_)
                | SchedulerRoute::Server(_)
                | SchedulerRoute::Accelerator(_) => None,
            },
        )
        .expect("test topology must produce a process route")
}

#[test]
fn routed_archived_sender_roundtrips_local_thread_route() {
    let transport = Arc::new(crate::TransportManager::new());
    let router = HybridRouter::<ThreadRoutePolicy>::new(topology(0));
    let sender =
        RoutedArchivedSender::<ThreadRoutePolicy>::new(Arc::clone(&transport), address_book());
    let receiver = RoutedArchivedReceiver::<ThreadRoutePolicy>::new(transport, address_book());
    let value = String::from("route-owned archive bytes");

    let route = sender
        .send_selected::<AsyncTask, str>(&router, Priority::Normal, 7, value.as_str())
        .unwrap();
    let message = receiver.recv_route::<String>(route).unwrap();

    assert_eq!(message.get().unwrap(), value.as_str());
}

#[test]
fn accelerator_route_archives_owned_device_payload_bytes() {
    let router = HybridRouter::<AcceleratorRoutePolicy>::new(
        topology(0).with_accelerators(AcceleratorCounts::new(1, 1, 1, 1)),
    );
    let route = router.select::<SyncTask>(Priority::Normal, 6);
    let value = String::from("device-owned archive bytes");

    let bytes = super::archive_route_payload(route, &value).unwrap();

    assert!(matches!(route, SchedulerRoute::Accelerator(_)));
    assert_eq!(bytes[..4], 26u32.to_le_bytes());
    assert_eq!(&bytes[4..], value.as_bytes());
}

#[test]
fn accelerator_route_resolution_preserves_identity() {
    let router = HybridRouter::<AcceleratorRoutePolicy>::new(
        topology(0).with_accelerators(AcceleratorCounts::new(1, 1, 1, 1)),
    );
    let route = (0..64)
        .map(|sequence| router.select::<SyncTask>(Priority::Normal, sequence))
        .find(|route| matches!(route, SchedulerRoute::Accelerator(_)))
        .expect("accelerator topology must produce an accelerator route");
    let resolution = address_book().resolve(route);

    assert_eq!(resolution.route(), route);
    assert_eq!(
        resolution.accelerator(),
        match route {
            SchedulerRoute::Accelerator(route) => Some(route),
            SchedulerRoute::Thread(_) | SchedulerRoute::Process(_) | SchedulerRoute::Server(_) => {
                None
            }
        }
    );
    match resolution.address() {
        Address::Local(address) => {
            assert!(address.contains("/process/"));
            assert!(address.contains("/thread/"));
        }
        Address::Remote(_) => panic!("accelerator route must retain a local transport address"),
    }
}

#[test]
fn accelerator_route_sender_returns_identity_with_transport_address() {
    let router = HybridRouter::<AcceleratorRoutePolicy>::new(
        topology(0).with_accelerators(AcceleratorCounts::new(1, 1, 1, 1)),
    );
    let route = (0..64)
        .map(|sequence| router.select::<SyncTask>(Priority::Normal, sequence))
        .find(|route| matches!(route, SchedulerRoute::Accelerator(_)))
        .expect("accelerator topology must produce an accelerator route");
    let sender = RoutedArchivedSender::<AcceleratorRoutePolicy>::new(
        Arc::new(crate::TransportManager::new()),
        address_book(),
    );

    let resolution = sender
        .send_route(route, "device-bound archive bytes")
        .unwrap();

    assert_eq!(resolution.route(), route);
    assert_eq!(
        resolution.accelerator(),
        match route {
            SchedulerRoute::Accelerator(route) => Some(route),
            SchedulerRoute::Thread(_) | SchedulerRoute::Process(_) | SchedulerRoute::Server(_) => {
                None
            }
        }
    );
    assert!(matches!(resolution.address(), Address::Local(_)));
}

#[test]
fn async_process_route_resolves_to_async_lane_address() {
    let router = HybridRouter::<HybridRoutePolicy>::new(topology(0));
    let route = router.select::<AsyncTask>(Priority::High, 5);
    let resolution = address_book().resolve(route);

    match resolution.address() {
        Address::Local(address) => {
            assert!(address.contains("/process/"));
            assert!(address.contains("/thread/"));
            assert!(address.contains("/async-lane/"));
        }
        Address::Remote(_) => panic!("process route must resolve locally without servers"),
    }
}

#[test]
fn server_route_resolves_to_remote_endpoint_without_sending() {
    let router = HybridRouter::<ServerRoutePolicy>::new(topology(1));
    let route = (0..64)
        .map(|sequence| router.select::<AsyncTask>(Priority::Critical, sequence))
        .find(|route| matches!(route, SchedulerRoute::Server(_)))
        .expect("test topology must produce a server route");
    let resolution = address_book().resolve(route);

    match resolution.address() {
        Address::Remote(remote) => {
            assert_eq!(remote.host, "127.0.0.1");
            assert_eq!(remote.port, 9700);
            assert_eq!(remote.service, "moirai-route");
        }
        Address::Local(_) => panic!("known server route must resolve remotely"),
    }
}

#[test]
fn routed_remote_task_client_executes_selected_server_route() {
    let server = RemoteTaskServer::new(ephemeral_remote_address())
        .bind()
        .unwrap();
    let server_address = server.local_address().clone();
    let reply_address = ephemeral_remote_address();
    let address_book = address_book_for_port(server_address.port);
    let router = HybridRouter::<ServerRoutePolicy>::new(topology(1));
    let sequence = (0..64)
        .find(|sequence| {
            matches!(
                router.select::<AsyncTask>(Priority::Critical, *sequence),
                SchedulerRoute::Server(_)
            )
        })
        .expect("test topology must produce a server route");
    let server_thread = std::thread::spawn(move || server.serve_one().unwrap());
    let client = RoutedRemoteTaskClient::<ServerRoutePolicy>::new(address_book, reply_address);
    let task_id = RemoteTaskId::new(41);

    let (route, result) = client
        .execute_selected::<AsyncTask>(
            &router,
            Priority::Critical,
            sequence,
            task_id,
            RemoteTaskOperation::SumU64(vec![21, 34, 55]),
        )
        .unwrap();

    assert!(matches!(route, SchedulerRoute::Server(_)));
    assert_eq!(server_thread.join().unwrap(), task_id);
    assert_eq!(result.output, RemoteTaskOutput::U64(110));
}

#[test]
fn routed_process_task_client_executes_selected_process_route() {
    let server_address = ephemeral_remote_address();
    let reply_address = ephemeral_remote_address();
    let router = HybridRouter::<HybridRoutePolicy>::new(topology(0));
    let (sequence, process) = process_route_sequence(&router);
    let task_id = RemoteTaskId::new(53);
    let spec = ProcessSpec::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "route::tests::process_route_child_serves_one_remote_task",
            "--nocapture",
        ])
        .env("MOIRAI_PROCESS_TASK_PORT", "0")
        .env("MOIRAI_PROCESS_TASK_ID", task_id.get().to_string());
    let endpoint = ProcessEndpoint::new(process, spec, server_address);
    let client = RoutedProcessTaskClient::<HybridRoutePolicy>::new(
        vec![endpoint],
        reply_address,
        ProcessDropPolicy::TerminateOnDrop,
        ProcessWaitPolicy::new(1_000, Duration::from_millis(1)),
    );

    let (route, output) = client
        .execute_selected::<AsyncTask>(
            &router,
            Priority::High,
            sequence,
            task_id,
            RemoteTaskOperation::SumU64(vec![89, 144, 233]),
        )
        .unwrap();

    assert!(matches!(route, SchedulerRoute::Process(_)));
    assert_ne!(output.process_id.get(), 0);
    assert_eq!(output.result.task_id, task_id);
    assert_eq!(output.result.output, RemoteTaskOutput::U64(466));
    assert_eq!(output.status.outcome, ProcessOutcome::Succeeded);
    assert_eq!(output.status.code, Some(0));
}

#[test]
fn routed_process_task_client_fails_fast_when_child_exits_before_announcing_port() {
    let server_address = ephemeral_remote_address();
    let reply_address = ephemeral_remote_address();
    let router = HybridRouter::<HybridRoutePolicy>::new(topology(0));
    let (sequence, process) = process_route_sequence(&router);
    // Invoke the test binary with `--list` so it exits immediately with code 0
    // without binding or announcing any port.
    let spec = ProcessSpec::new(std::env::current_exe().unwrap()).args(["--list"]);
    let endpoint = ProcessEndpoint::new(process, spec, server_address);
    let client = RoutedProcessTaskClient::<HybridRoutePolicy>::new(
        vec![endpoint],
        reply_address,
        ProcessDropPolicy::TerminateOnDrop,
        ProcessWaitPolicy::new(1_000, Duration::from_millis(1)),
    );

    let started = std::time::Instant::now();
    let result = client.execute_selected::<AsyncTask>(
        &router,
        Priority::High,
        sequence,
        RemoteTaskId::new(54),
        RemoteTaskOperation::SumU64(vec![1, 2]),
    );
    let elapsed = started.elapsed();

    assert!(matches!(
        result,
        Err(super::RoutedProcessTaskError::Transport(
            crate::TransportError::Closed
        ))
    ));
    assert!(
        elapsed < Duration::from_secs(2),
        "parent waited {elapsed:?} instead of failing immediately after child exit"
    );
}

#[test]
fn routed_process_task_client_supports_ephemeral_child_with_explicit_callback_port() {
    let server_address = ephemeral_remote_address();
    // Pick an available explicit callback port via a temporary probe listener
    // so we test the `endpoint.task_server.port == 0` + `reply_to.port != 0`
    // combination end-to-end.
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let reply_port = probe.local_addr().unwrap().port();
    drop(probe);
    let reply_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: reply_port,
        service: "moirai-route-callback".to_string(),
    };
    let router = HybridRouter::<HybridRoutePolicy>::new(topology(0));
    let (sequence, process) = process_route_sequence(&router);
    let task_id = RemoteTaskId::new(55);
    let spec = ProcessSpec::new(std::env::current_exe().unwrap())
        .args([
            "--ignored",
            "--exact",
            "route::tests::process_route_child_serves_one_remote_task",
            "--nocapture",
        ])
        .env("MOIRAI_PROCESS_TASK_PORT", "0")
        .env("MOIRAI_PROCESS_TASK_ID", task_id.get().to_string());
    let endpoint = ProcessEndpoint::new(process, spec, server_address);
    let client = RoutedProcessTaskClient::<HybridRoutePolicy>::new(
        vec![endpoint],
        reply_address,
        ProcessDropPolicy::TerminateOnDrop,
        ProcessWaitPolicy::new(1_000, Duration::from_millis(1)),
    );

    let (route, output) = client
        .execute_selected::<AsyncTask>(
            &router,
            Priority::High,
            sequence,
            task_id,
            RemoteTaskOperation::SumU64(vec![100, 200, 300]),
        )
        .unwrap();

    assert!(matches!(route, SchedulerRoute::Process(_)));
    assert_eq!(output.result.task_id, task_id);
    assert_eq!(output.result.output, RemoteTaskOutput::U64(600));
    assert_eq!(output.status.outcome, ProcessOutcome::Succeeded);
    assert_eq!(output.status.code, Some(0));
}

#[test]
fn routed_process_task_client_fails_fast_when_child_exits_after_connect_on_callback_port() {
    let server_address = ephemeral_remote_address();
    let probe = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let reply_port = probe.local_addr().unwrap().port();
    drop(probe);
    let reply_address = RemoteAddress {
        host: "127.0.0.1".to_string(),
        port: reply_port,
        service: "moirai-route-callback-drop".to_string(),
    };
    let router = HybridRouter::<HybridRoutePolicy>::new(topology(0));
    let (sequence, process) = process_route_sequence(&router);
    let spec = ProcessSpec::new(std::env::current_exe().unwrap()).args([
        "--ignored",
        "--exact",
        "route::tests::process_route_child_connects_then_exits_without_callback_reply",
        "--nocapture",
    ]);
    let endpoint = ProcessEndpoint::new(process, spec, server_address);
    let client = RoutedProcessTaskClient::<HybridRoutePolicy>::new(
        vec![endpoint],
        reply_address,
        ProcessDropPolicy::TerminateOnDrop,
        ProcessWaitPolicy::new(1_000, Duration::from_millis(1)),
    );

    let started = std::time::Instant::now();
    let result = client.execute_selected::<AsyncTask>(
        &router,
        Priority::High,
        sequence,
        RemoteTaskId::new(56),
        RemoteTaskOperation::SumU64(vec![1, 2]),
    );
    let elapsed = started.elapsed();

    assert!(matches!(
        result,
        Err(super::RoutedProcessTaskError::Transport(
            crate::TransportError::Closed
        ))
    ));
    assert!(
        elapsed < Duration::from_secs(2),
        "parent waited {elapsed:?} on callback listener after child exited"
    );
}

#[test]
#[ignore]
fn process_route_child_connects_then_exits_without_callback_reply() {
    let ready_addr = std::env::var(crate::remote_task::PROCESS_READY_ADDR_ENV)
        .expect("ready addr must be provided");
    let mut stream = std::net::TcpStream::connect(ready_addr).expect("connect to parent");
    let _request = crate::read_network_frame_from_stream(&mut stream).expect("read request");
    // Exit immediately without dialing the explicit callback `reply_to` port.
}

#[test]
#[ignore]
fn process_route_child_serves_one_remote_task() {
    let port = std::env::var("MOIRAI_PROCESS_TASK_PORT")
        .expect("process task port must be provided")
        .parse::<u16>()
        .expect("process task port must be a u16");
    let expected_task = std::env::var("MOIRAI_PROCESS_TASK_ID")
        .expect("process task id must be provided")
        .parse::<u64>()
        .expect("process task id must be a u64");
    let server = RemoteTaskServer::new(RemoteAddress {
        host: "127.0.0.1".to_string(),
        port,
        service: "moirai-process".to_string(),
    });

    assert_eq!(
        server.serve_one().unwrap(),
        RemoteTaskId::new(expected_task)
    );
}
