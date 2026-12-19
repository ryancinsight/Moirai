//! Low-frequency recovery and value-verified progress observations.

use moirai_quic::QuicConnection;
use std::collections::TryReserveError;
use std::convert::Infallible;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(super) struct Progress {
    started: Instant,
    completed: Mutex<Vec<u64>>,
}

impl Progress {
    /// Reserve exactly `capacity` samples, one per planned echo.
    pub(super) fn new(started: Instant, capacity: usize) -> Result<Self, TryReserveError> {
        let mut completed = Vec::new();
        completed.try_reserve_exact(capacity)?;
        Ok(Self {
            started,
            completed: Mutex::new(completed),
        })
    }

    pub(super) fn completed(&self, elapsed: u64) {
        self.lock().push(elapsed);
    }

    /// Every verified echo's cycle time, in completion order.
    pub(super) fn into_samples(self) -> Vec<u64> {
        self.completed
            .into_inner()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Vec<u64>> {
        self.completed
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(super) async fn observe(&self, connection: &QuicConnection) -> Infallible {
        // One scratch copy, reused every snapshot. Selection is linear and
        // leaves the shared samples in completion order for the report.
        let mut scratch = Vec::with_capacity(self.lock().capacity());
        loop {
            moirai_async::timer::sleep(Duration::from_secs(1)).await;
            let metrics = connection.metrics();
            scratch.clear();
            scratch.extend_from_slice(&self.lock());
            let p95 = nearest_rank(&mut scratch, 95);
            tracing::info!(
                observed_unix_ns = SystemTime::now().duration_since(UNIX_EPOCH).expect("probe clock follows epoch").as_nanos(),
                exchange_elapsed_ns = self.started.elapsed().as_nanos(),
                completed_messages = scratch.len(),
                completed_cycle_p95_ns = ?p95,
                sent_bytes = metrics.sent_bytes,
                received_bytes = metrics.received_bytes,
                lost_packets = metrics.lost_packets,
                congestion_events = metrics.congestion_events,
                congestion_window_bytes = metrics.congestion_window_bytes,
                round_trip_ns = metrics.round_trip_time.as_nanos(),
                path_mtu = metrics.path_mtu,
                "verified progress and recovery snapshot"
            );
        }
    }
}

/// Nearest-rank percentile, selecting in place; `None` before any sample.
fn nearest_rank(samples: &mut [u64], percent: usize) -> Option<u64> {
    let rank = (samples.len() * percent).div_ceil(100).checked_sub(1)?;
    Some(*samples.select_nth_unstable(rank).1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selected_percentile_equals_sorted_nearest_rank() {
        assert_eq!(nearest_rank(&mut [], 95), None);
        for length in [1_usize, 2, 19, 20, 21, 100, 2048] {
            let mut samples: Vec<u64> = (0..length as u64)
                .map(|index| (index * 7919) % 2053)
                .collect();
            let mut sorted = samples.clone();
            sorted.sort_unstable();
            let expected = sorted[(length * 95).div_ceil(100) - 1];
            assert_eq!(
                nearest_rank(&mut samples, 95),
                Some(expected),
                "{length} samples"
            );
        }
    }

    #[test]
    fn progress_keeps_its_reserved_store_through_every_sample() {
        let progress = Progress::new(Instant::now(), 64).expect("reserve samples");
        let address = progress.lock().as_ptr();
        for sample in 0..64 {
            progress.completed(sample);
        }
        assert_eq!(progress.lock().as_ptr(), address);
        assert_eq!(progress.into_samples(), (0..64).collect::<Vec<_>>());
    }
}
