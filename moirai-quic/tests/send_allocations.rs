//! Allocation contract for the framed send path.
//!
//! This binary installs a per-thread counting allocator, so it stays isolated
//! from the ordinary QUIC test harness. `block_on` polls on the calling
//! thread, and Quinn copies application bytes into its send buffer inside
//! that poll, so the calling thread's count is exactly the send path's cost.
//! Packetisation, acknowledgement and retransmission run in the connection
//! driver on executor threads and are excluded.
//!
//! One transport cost does land on the calling thread and depends on timing:
//! Quinn keeps each stream's unacknowledged chunks in a queue that it shrinks
//! to nothing once acknowledgements drain it, so the next write reallocates
//! the queue only if the driver has already processed the peer's ACKs, and an
//! owned send's two chunks can also grow the queue from four segments to
//! eight. The contracts below therefore pin Moirai's own allocation exactly
//! and allow at most one such queue allocation, never a payload-sized one.
#![cfg(any(unix, windows))]

use mnemosyne::counting::{AllocationSizes, SizeRecordingAllocator, measure_sizes_with_threshold};
use moirai_executor::HybridExecutor;
use moirai_quic::{Identity, QuicConfig, QuicEndpoint, QuicStream, rustls};
use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};
use std::alloc::System;
use std::sync::Arc;
use std::time::Duration;

/// Allocations at least this size hold payload bytes; smaller ones are
/// prefixes, queue nodes, wakers and reference-count headers.
const LARGE_BYTES: usize = 4096;

#[global_allocator]
static ALLOCATOR: SizeRecordingAllocator<System> = SizeRecordingAllocator::new(System);

fn measure<T>(operation: impl FnOnce() -> T) -> (T, AllocationSizes) {
    measure_sizes_with_threshold(LARGE_BYTES, operation)
}

/// One queued chunk handle in Quinn's send buffer: a `bytes::Bytes`, four
/// machine words.
const SEGMENT: usize = 4 * std::mem::size_of::<usize>();

/// Quinn's unacknowledged-chunk queue at the `VecDeque` minimum of four
/// segments. Single-chunk sends can only ever reallocate to this.
const QUEUE_MINIMUM: &[usize] = &[4 * SEGMENT];

/// The minimum or one doubling of it: an owned send queues two chunks, so
/// its write can also grow a four-segment queue to eight.
const QUEUE_GROWTH: &[usize] = &[4 * SEGMENT, 8 * SEGMENT];

/// A send whose only Moirai allocation is one exact `frame`-byte buffer,
/// with at most one reallocation of the transport's segment queue to one of
/// `queue` sizes.
fn assert_frame_cost(delta: &AllocationSizes, frame: usize, queue: &[usize]) {
    assert!(delta.allocations <= 2, "{delta:?}");
    let sizes = delta.sizes();
    assert_eq!(sizes.len(), delta.allocations, "{delta:?}");
    assert_eq!(
        sizes.iter().sum::<usize>(),
        delta.requested_bytes,
        "{delta:?}"
    );
    let frames = sizes.iter().filter(|&&size| size == frame).count();
    assert_eq!(frames, 1, "exactly one frame allocation: {delta:?}");
    assert!(
        sizes
            .iter()
            .filter(|&&size| size != frame)
            .all(|size| queue.contains(size)),
        "only the transport's segment queue may also allocate: {delta:?}"
    );
    assert_eq!(
        delta.large_allocations,
        usize::from(frame >= LARGE_BYTES),
        "{delta:?}"
    );
}

const FRAME: u32 = 65_536;
/// Messages per stream; their frames together fit one stream window.
const MESSAGES: usize = 3;
const PAYLOAD: usize = 20_000;
const STREAMS: u32 = 4;
const ALPN: &[u8] = b"moirai-test/1";

fn executor() -> Arc<HybridExecutor> {
    Arc::new(
        moirai_executor::ExecutorBuilder::new()
            .worker_threads(2)
            .async_threads(1)
            .build()
            .expect("Moirai executor"),
    )
}

fn endpoints(executor: &Arc<HybridExecutor>) -> (QuicEndpoint, QuicEndpoint) {
    let certificates =
        CertificateDer::pem_slice_iter(include_bytes!("../../tests/fixtures/localhost-cert.pem"))
            .collect::<Result<Vec<_>, _>>()
            .expect("published certificate fixture");
    let mut roots = rustls::RootCertStore::empty();
    roots
        .add(certificates.last().expect("fixture root").clone())
        .expect("trusted root");
    let key =
        PrivateKeyDer::from_pem_slice(include_bytes!("../../tests/fixtures/localhost-key.pem"))
            .expect("published fixture key");
    let config = QuicConfig::new(
        ALPN,
        FRAME,
        STREAMS,
        1,
        65_536,
        Duration::from_secs(5),
        Duration::from_secs(10),
    )
    .expect("finite QUIC config");
    let server = QuicEndpoint::server(
        Arc::clone(executor),
        "127.0.0.1:0".parse().expect("loopback"),
        Identity::new(certificates, key),
        None,
        config.clone(),
    )
    .expect("server endpoint");
    let client = QuicEndpoint::client(
        Arc::clone(executor),
        "127.0.0.1:0".parse().expect("loopback"),
        roots,
        None,
        config,
    )
    .expect("client endpoint");
    (server, client)
}

/// Send `payload` `MESSAGES` times through `send` on one stream whose
/// flow-control credit admits every message, measure the last send alone, and
/// verify the peer receives exactly those bytes in order.
fn measure_steady_send(
    payload: &[u8],
    mut send: impl AsyncFnMut(&mut QuicStream) -> Result<(), moirai_quic::QuicError>,
) -> AllocationSizes {
    let executor = executor();
    let (server, client) = endpoints(&executor);
    let address = server.local_addr().expect("bound server address");
    let (accepted, connected) = moirai_executor::block_on(futures::future::join(
        server.accept(),
        client.connect(address, "localhost"),
    ));
    let (accepted, connected) = (
        accepted.expect("server handshake"),
        connected.expect("client handshake"),
    );
    let mut stream = moirai_executor::block_on(connected.open_stream()).expect("open stream");
    for _ in 1..MESSAGES {
        moirai_executor::block_on(send(&mut stream)).expect("warm-up send");
    }
    let ((), delta) = measure(|| {
        moirai_executor::block_on(send(&mut stream)).expect("measured send");
    });
    stream.finish().expect("finish");
    let mut peer = moirai_executor::block_on(accepted.accept_stream()).expect("accept stream");
    let mut received = Vec::new();
    for _ in 0..MESSAGES {
        assert!(
            moirai_executor::block_on(peer.recv_message_into(&mut received))
                .expect("framed receive")
        );
        assert_eq!(received, payload);
    }
    assert!(
        moirai_executor::block_on(peer.recv_message())
            .expect("clean EOF")
            .is_none()
    );
    delta
}

fn payload(length: usize) -> Vec<u8> {
    (0..length)
        .map(|index| u8::try_from(index % 251).expect("modular byte"))
        .collect()
}

#[test]
fn borrowed_send_copies_each_payload_byte_once_into_one_allocation() {
    let payload = payload(PAYLOAD);
    let delta = measure_steady_send(&payload, async |stream| stream.send_message(&payload).await);
    // One exact frame: prefix and payload, with no separate prefix chunk.
    assert_frame_cost(&delta, PAYLOAD + 4, QUEUE_MINIMUM);
}

#[test]
fn empty_send_allocates_only_its_prefix_frame() {
    let delta = measure_steady_send(&[], async |stream| stream.send_message(&[]).await);
    assert_frame_cost(&delta, 4, QUEUE_MINIMUM);
}

#[test]
fn owned_send_copies_no_payload_byte() {
    let payload = payload(PAYLOAD);
    // Owned buffers are prepared outside the measured window.
    let mut owned = vec![payload.clone(); MESSAGES];
    let delta = measure_steady_send(&payload, async |stream| {
        let bytes = owned.pop().expect("one owned buffer per message");
        stream.send_message_owned(bytes).await
    });
    // Only the four-byte prefix; the payload buffer moves in uncopied.
    assert_frame_cost(&delta, 4, QUEUE_GROWTH);
}

/// Frame-sized messages on a one-frame stream window: every send after the
/// first waits for the reader and is admitted in several partial writes.
fn measure_stalled_sends(messages: usize) -> AllocationSizes {
    use moirai_core::executor::TaskSpawner;
    let executor = executor();
    let (server, client) = endpoints(&executor);
    let address = server.local_addr().expect("bound server address");
    let (accepted, connected) = moirai_executor::block_on(futures::future::join(
        server.accept(),
        client.connect(address, "localhost"),
    ));
    let (accepted, connected) = (
        accepted.expect("server handshake"),
        connected.expect("client handshake"),
    );
    let frame = payload(usize::try_from(FRAME).expect("frame fits in usize"));
    let expected = frame.clone();
    // The reader runs on executor threads, outside the measured thread.
    let reader = executor
        .spawn_async(async move {
            let mut stream = accepted.accept_stream().await.expect("accept stream");
            let mut received = Vec::new();
            let mut count = 0;
            while stream
                .recv_message_into(&mut received)
                .await
                .expect("framed receive")
            {
                assert_eq!(received, expected);
                count += 1;
            }
            count
        })
        .expect("reader task");
    let mut stream = moirai_executor::block_on(connected.open_stream()).expect("open stream");
    let ((), delta) = measure(|| {
        moirai_executor::block_on(async {
            for _ in 0..messages {
                stream.send_message(&frame).await.expect("stalled send");
            }
        });
    });
    moirai_executor::block_on(stream.finish_and_wait()).expect("acknowledged FIN");
    assert_eq!(
        reader.join().expect("attached").expect("completed"),
        messages
    );
    delta
}

#[test]
fn stalled_send_allocates_once_per_frame_however_credit_arrives() {
    const MESSAGES: usize = 8;
    let delta = measure_stalled_sends(MESSAGES);
    // One payload buffer per frame, never one per partial write. The small
    // remainder is reference-count headers, wakers and timer registrations
    // of the stalled polls, which vary with how credit arrives.
    assert_eq!(delta.large_allocations, MESSAGES, "{delta:?}");
    let frames = MESSAGES * (usize::try_from(FRAME).expect("frame fits in usize") + 4);
    assert!(
        delta.requested_bytes >= frames && delta.requested_bytes <= frames + 4096,
        "{delta:?}"
    );
}
