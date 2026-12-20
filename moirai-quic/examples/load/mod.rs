//! Shared load algorithm; direction is a runtime role.
//!
//! The role only selects connect/accept and who sends first. Passing it as a
//! value keeps one copy of each async state machine instead of one per role.

mod material;
mod metrics;
mod observation;
pub(super) mod recovery;

pub(super) use material::endpoint;
pub(super) use metrics::report;
use moirai_quic::{CongestionPolicy, QuicEndpoint, QuicStream};
use std::io;
use std::net::SocketAddr;
use std::time::{Duration, Instant};

// Condition 1: CLI diagnostics erase distinct TLS, transport and codec errors;
// successful message processing has no error allocation or virtual dispatch.
pub(super) type ProbeResult<T> = Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
pub(super) struct Plan {
    pub(super) streams: u32,
    pub(super) messages: u32,
    pub(super) bytes: u32,
    pub(super) payload_bytes: u64,
    pub(super) policy: CongestionPolicy,
    /// Whole-pair deadline (ADR 0095). The recovery driver passes the same
    /// value it enforces from outside, so neither side cuts the other short.
    pub(super) pair_deadline: Duration,
}

/// Pair deadline when the caller names none: ADR 0075's original 60 s.
pub(super) const PAIR_DEADLINE: Duration = Duration::from_secs(60);
/// Largest accepted pair deadline; far above any recorded bound (ADR 0095).
const MAX_PAIR_DEADLINE_SECONDS: u64 = 3_600;

impl Plan {
    pub(super) fn new(streams: u32, messages: u32, bytes: u32) -> ProbeResult<Self> {
        let payload_bytes = u64::from(streams)
            .checked_mul(u64::from(messages))
            .and_then(|count| count.checked_mul(u64::from(bytes)))
            .filter(|_| streams > 0 && messages > 0 && bytes >= 16)
            .ok_or_else(|| {
                invalid("positive counts, a sequence header and finite byte count are required")
            })?;
        Ok(Self {
            streams,
            messages,
            bytes,
            payload_bytes,
            policy: CongestionPolicy::default(),
            pair_deadline: PAIR_DEADLINE,
        })
    }

    /// Apply the optional `[POLICY] [PAIR_DEADLINE_SECONDS]` arguments.
    ///
    /// An absent policy selects the crate default (BBR). `bbr-experimental`
    /// is the label archived recovery experiments pass; it selects the same
    /// controller and reports as `bbr`.
    pub(super) fn with_options(
        mut self,
        policy: Option<&str>,
        deadline_seconds: Option<&str>,
    ) -> ProbeResult<Self> {
        self.policy = match policy {
            None => CongestionPolicy::default(),
            Some("bbr" | "bbr-experimental") => CongestionPolicy::Bbr,
            Some("cubic") => CongestionPolicy::Cubic,
            Some("newreno") => CongestionPolicy::NewReno,
            Some(_) => return Err(input("unknown congestion policy").into()),
        };
        if let Some(seconds) = deadline_seconds {
            let seconds = seconds
                .parse::<u64>()
                .ok()
                .filter(|seconds| (1..=MAX_PAIR_DEADLINE_SECONDS).contains(seconds))
                .ok_or_else(|| input("pair deadline must be 1..=3600 whole seconds"))?;
            self.pair_deadline = Duration::from_secs(seconds);
        }
        Ok(self)
    }
}

/// Report label of a policy; the inverse of [`Plan::with_options`].
pub(super) const fn policy_label(policy: CongestionPolicy) -> &'static str {
    match policy {
        CongestionPolicy::Bbr => "bbr",
        CongestionPolicy::Cubic => "cubic",
        CongestionPolicy::NewReno => "newreno",
    }
}

/// Zero-based index of the nearest-rank `percent` sample among `len` sorted
/// samples, or `None` when there are none. The quotient/remainder form never
/// multiplies the whole length by 100.
pub(super) fn nearest_rank_index(len: usize, percent: usize) -> Option<usize> {
    (len / 100 * percent + (len % 100 * percent).div_ceil(100)).checked_sub(1)
}

pub(super) struct Exchange {
    pub(super) connection_setup_ns: u64,
    pub(super) elapsed_ns: u64,
    pub(super) samples: Vec<u64>,
}

pub(super) async fn run(
    responder: bool,
    endpoint: &QuicEndpoint,
    peer: SocketAddr,
    plan: Plan,
    started: Instant,
) -> ProbeResult<Exchange> {
    let connection = if responder {
        endpoint.accept().await?
    } else {
        endpoint.connect(peer, "localhost").await?
    };
    material::authorize(&connection)?;
    let connection_setup_ns = nanos(started)?;
    tracing::info!(
        phase = "authenticated",
        connection_setup_ns,
        "load probe phase"
    );
    let exchanged = Instant::now();
    // The one sample store is sized for every echo up front, so neither the
    // exchange nor the final report grows or copies it.
    let progress = observation::Progress::new(
        exchanged,
        usize::try_from(u64::from(plan.streams) * u64::from(plan.messages))?,
    )?;
    {
        let mut sessions = Vec::new();
        sessions.try_reserve_exact(usize::try_from(plan.streams)?)?;
        for _ in 0..plan.streams {
            let stream = if responder {
                connection.accept_stream().await?
            } else {
                connection.open_stream().await?
            };
            sessions.push(session(responder, stream, plan, &progress));
        }
        tracing::info!(
            phase = "exchange",
            elapsed_ns = nanos(started)?,
            "load probe phase"
        );
        let exchange = futures::future::try_join_all(sessions);
        let observe = progress.observe(&connection);
        futures::pin_mut!(exchange, observe);
        match futures::future::select(exchange, observe).await {
            futures::future::Either::Left((result, _)) => result?,
            futures::future::Either::Right((never, _)) => match never {},
        };
    }
    let elapsed_ns = nanos(exchanged)?;
    tracing::info!(
        phase = "complete",
        elapsed_ns = nanos(started)?,
        "load probe phase"
    );
    Ok(Exchange {
        connection_setup_ns,
        elapsed_ns,
        samples: progress.into_samples(),
    })
}

async fn session(
    responder: bool,
    mut stream: QuicStream,
    plan: Plan,
    progress: &observation::Progress,
) -> ProbeResult<()> {
    let ordinal = stream.id() / 4;
    // RFC 9000 stream IDs reserve the low two bits for initiator/direction.
    if stream.id() & 0b11 != 0 || ordinal >= u64::from(plan.streams) {
        return Err(invalid("stream is outside the client's admitted bidirectional domain").into());
    }
    let mut expected = Vec::new();
    expected.try_reserve_exact(usize::try_from(plan.bytes)?)?;
    expected.resize(usize::try_from(plan.bytes)?, 0);
    // One receive buffer per stream: steady-state echoes allocate nothing.
    let mut received = Vec::new();
    received.try_reserve_exact(usize::try_from(plan.bytes)?)?;
    for sequence in 0..plan.messages {
        fill_message(&mut expected, ordinal, u64::from(sequence));
        let started = Instant::now();
        // Each send copies the message once into the single buffer that the
        // transport keeps until acknowledgement.
        if !responder {
            stream.send_message(&expected).await?;
        }
        if !stream.recv_message_into(&mut received).await? {
            return Err(invalid("message precedes peer FIN").into());
        }
        if received != expected {
            return Err(invalid(
                "received stream/sequence/payload differs from the complete expected bytes",
            )
            .into());
        }
        if responder {
            stream.send_message(&received).await?;
        }
        progress.completed(nanos(started)?);
    }
    if !responder {
        stream.finish()?;
    }
    if stream.recv_message_into(&mut received).await? {
        return Err(invalid("peer sends bytes beyond the declared message count").into());
    }
    stream.finish_and_wait().await?;
    Ok(())
}

/// The header makes every (stream, sequence) unique. Body arithmetic is byte
/// arithmetic modulo 256, with a full-period increment coprime to 256.
fn fill_message(bytes: &mut [u8], ordinal: u64, sequence: u64) {
    let mut byte = ordinal.to_le_bytes()[0]
        .wrapping_mul(17)
        .wrapping_add(sequence.to_le_bytes()[0].wrapping_mul(31));
    for value in bytes.iter_mut() {
        byte = byte.wrapping_add(37);
        *value = byte;
    }
    bytes[..8].copy_from_slice(&ordinal.to_be_bytes());
    bytes[8..16].copy_from_slice(&sequence.to_be_bytes());
}

fn nanos(started: Instant) -> ProbeResult<u64> {
    Ok(u64::try_from(started.elapsed().as_nanos())?)
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

fn input(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
