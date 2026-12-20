//! Integer measurements retain the source counts and rounding law.

use super::{Exchange, Plan, ProbeResult, invalid};
use serde::Serialize;

#[derive(Serialize)]
pub(crate) struct Report {
    schema: u8,
    responder: bool,
    congestion_policy: &'static str,
    streams: u32,
    messages_per_stream: u32,
    frame_bytes: u32,
    verified_payload_bytes_per_direction: u64,
    connection_setup_ns: u64,
    exchange_ns: u64,
    goodput_bits_per_second: u128,
    p50_ns: u64,
    p95_ns: u64,
    samples_ns: Vec<u64>,
}

pub(crate) fn report(responder: bool, plan: Plan, mut result: Exchange) -> ProbeResult<Report> {
    let count = u64::from(plan.streams) * u64::from(plan.messages);
    if u64::try_from(result.samples.len())? != count || result.elapsed_ns == 0 {
        return Err(
            invalid("sample count or elapsed duration violates the exchange contract").into(),
        );
    }
    result.samples.sort_unstable();
    // Widening is required: a u64 byte count times 8*10^9 fits in u128;
    // the exact integer quotient defines the documented rate's rounding.
    let goodput_bits_per_second =
        u128::from(plan.payload_bytes) * 8 * 1_000_000_000 / u128::from(result.elapsed_ns);
    Ok(Report {
        schema: 1,
        responder,
        congestion_policy: super::policy_label(plan.policy),
        streams: plan.streams,
        messages_per_stream: plan.messages,
        frame_bytes: plan.bytes,
        verified_payload_bytes_per_direction: plan.payload_bytes,
        connection_setup_ns: result.connection_setup_ns,
        exchange_ns: result.elapsed_ns,
        goodput_bits_per_second,
        p50_ns: percentile(&result.samples, 50),
        p95_ns: percentile(&result.samples, 95),
        samples_ns: result.samples,
    })
}

fn percentile(sorted: &[u64], percent: usize) -> u64 {
    let rank = super::nearest_rank_index(sorted.len(), percent)
        .expect("a report always holds at least one sample");
    sorted[rank]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn report_preserves_exact_count_rate_and_nearest_rank_samples() {
        let subscriber = tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish();
        let _trace = tracing::subscriber::set_default(subscriber);
        let arrange = tracing::info_span!("arrange").entered();
        let plan = Plan::new(4, 5, 24).expect("four streams, five complete headers");
        let samples: Vec<_> = (0..20).rev().map(|index| 3 * index + 2).collect();
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let measured = report(
            false,
            plan,
            Exchange {
                connection_setup_ns: 19,
                elapsed_ns: 100_000_000,
                samples,
            },
        )
        .expect("computed report");
        drop(act);
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(measured.verified_payload_bytes_per_direction, 480);
        assert_eq!(measured.goodput_bits_per_second, 38_400);
        assert_eq!(measured.p50_ns, 29);
        assert_eq!(measured.p95_ns, 56);
        assert_eq!(
            measured.samples_ns,
            (0..20).map(|index| 3 * index + 2).collect::<Vec<_>>()
        );
        assert_eq!(percentile(&[37], 50), 37);
        assert_eq!(percentile(&[37], 95), 37);
        for (streams, messages, bytes) in [
            (0, 5, 24),
            (4, 0, 24),
            (4, 5, 15),
            (u32::MAX, u32::MAX, u32::MAX),
        ] {
            assert_eq!(
                Plan::new(streams, messages, bytes)
                    .err()
                    .expect("rejected plan")
                    .downcast_ref::<std::io::Error>()
                    .expect("plan error")
                    .kind(),
                std::io::ErrorKind::InvalidData
            );
        }
    }

    #[test]
    fn options_select_the_default_policy_labels_and_bounded_pair_deadline() {
        use moirai_quic::CongestionPolicy;
        use std::time::Duration;
        let subscriber = tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish();
        let _trace = tracing::subscriber::set_default(subscriber);
        let arrange = tracing::info_span!("arrange").entered();
        let plan = Plan::new(16, 128, 65_560).expect("recovery workload");
        drop(arrange);
        let act = tracing::info_span!("act").entered();
        let defaulted = plan.with_options(None, None).expect("defaults");
        let selected: Vec<_> = ["bbr", "bbr-experimental", "cubic", "newreno"]
            .into_iter()
            .map(|label| {
                plan.with_options(Some(label), Some("110"))
                    .expect("known label")
            })
            .collect();
        drop(act);
        let _assert = tracing::info_span!("assert").entered();
        assert_eq!(defaulted.policy, CongestionPolicy::Bbr);
        assert_eq!(defaulted.pair_deadline, super::super::PAIR_DEADLINE);
        assert_eq!(super::super::PAIR_DEADLINE, Duration::from_secs(60));
        assert_eq!(
            selected
                .iter()
                .map(|plan| super::super::policy_label(plan.policy))
                .collect::<Vec<_>>(),
            ["bbr", "bbr", "cubic", "newreno"]
        );
        assert!(
            selected
                .iter()
                .all(|plan| plan.pair_deadline == Duration::from_secs(110))
        );
        for (policy, deadline) in [
            (Some("bbr-unknown"), None),
            (Some("bbr"), Some("0")),
            (Some("bbr"), Some("3601")),
            (Some("bbr"), Some("60.5")),
            (Some("bbr"), Some("-1")),
        ] {
            assert_eq!(
                plan.with_options(policy, deadline)
                    .err()
                    .expect("rejected option")
                    .downcast_ref::<std::io::Error>()
                    .expect("option error")
                    .kind(),
                std::io::ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            plan.with_options(None, Some("3600"))
                .expect("upper bound")
                .pair_deadline,
            Duration::from_secs(3_600)
        );
    }
}
