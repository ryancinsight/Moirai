use std::sync::Arc;

/// Bounded selection of the pinned protocol engine's congestion controllers.
///
/// Selection occurs once at endpoint construction. All policies retain the
/// same authentication, admission, framing, flow-control and deadline contracts.
///
/// BBR is the default (ADR 0095). Under 1% random loss it is the only stock
/// controller that completes the recovery workload (16 streams x 128 echoes x
/// 65,560 bytes) within the 60 s pair deadline. Loss-based controllers settle
/// near 12-15 datagrams of window at that loss rate: about 0.85 MB/s per
/// direction when single datagrams are lost, and about 1.4 MB/s when whole
/// send bursts are dropped as in CI, both short of the 2.238 MB/s the
/// deadline needs; see
/// `moirai-quic/measurements/recovery/2026-12-19/README.md`. CUBIC and NewReno
/// stay selectable for peers or paths where loss-based control is preferred.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CongestionPolicy {
    /// Quinn's BBR controller and configuration (the default).
    ///
    /// Upstream quinn still labels this implementation experimental. BBR does
    /// not treat random loss as congestion, which is why it keeps its rate
    /// under loss; the same property lets it take more than its share against
    /// loss-based flows on a shared bottleneck and can grow standing queues.
    /// Moirai's competing-flow evidence records that tradeoff (ADR 0079/0095).
    #[default]
    Bbr,
    /// Quinn's stock CUBIC controller and configuration.
    Cubic,
    /// Quinn's stock NewReno controller and configuration.
    NewReno,
}

impl CongestionPolicy {
    // Condition 1: Quinn owns the erased controller-factory ABI. Selection
    // happens at construction; Moirai adds no per-packet virtual dispatch.
    pub(super) fn factory(self) -> Arc<dyn quinn::congestion::ControllerFactory + Send + Sync> {
        match self {
            Self::Bbr => Arc::new(quinn::congestion::BbrConfig::default()),
            Self::Cubic => Arc::new(quinn::congestion::CubicConfig::default()),
            Self::NewReno => Arc::new(quinn::congestion::NewRenoConfig::default()),
        }
    }
}
