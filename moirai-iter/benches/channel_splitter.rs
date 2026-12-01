//! Paired comparison bench for `ChannelSplitter::process` staging.
//!
//! ARCH-008: the splitter's per-channel staging buffers are one contiguous
//! row-major store plus a length table. This bench pins the public behavior
//! (routing + batching) so the before/after medians compare the same work.

use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};
use moirai_iter::channel_fusion::{ChannelFusionExt, FusableChannel, SplitStrategy};
use std::sync::{Arc, Mutex};

/// Collecting channel so every staged batch is really moved and stored.
struct Sink {
    items: Arc<Mutex<Vec<u64>>>,
}

impl FusableChannel<u64> for Sink {
    fn send_batch(&self, items: Vec<u64>) -> Result<(), Vec<u64>> {
        self.items
            .lock()
            .expect("bench sink is never poisoned")
            .extend(items);
        Ok(())
    }

    fn recv_batch(&self, _max_items: usize) -> Vec<u64> {
        Vec::new()
    }

    fn is_closed(&self) -> bool {
        false
    }
}

fn expected_sum(items: usize) -> u64 {
    let count = u64::try_from(items).expect("bench item count fits in u64");
    count.saturating_sub(1).wrapping_mul(count) / 2
}

/// Route `items` values through `channels` sinks and return the grand total
/// received, so the bench asserts routing instead of timing dead code.
fn run_split(strategy: SplitStrategy, channels: usize, items: usize) -> u64 {
    let items_u64 = u64::try_from(items).expect("bench item count fits in u64");
    let channels_u64 = u64::try_from(channels).expect("bench channel count fits in u64");
    let stores: Vec<Arc<Mutex<Vec<u64>>>> = (0..channels)
        .map(|_| Arc::new(Mutex::new(Vec::new())))
        .collect();
    let mut splitter = (0..items_u64).split_channels(strategy);
    for store in &stores {
        splitter = splitter.add_channel(Sink {
            items: Arc::clone(store),
        });
    }
    splitter
        .process()
        .expect("splitter should deliver every batch");

    let total: u64 = stores
        .iter()
        .map(|store| {
            store
                .lock()
                .expect("bench sink is never poisoned")
                .iter()
                .copied()
                .sum::<u64>()
        })
        .sum();
    let per_channel = expected_sum(items);
    let expected = match strategy {
        SplitStrategy::Broadcast => per_channel.wrapping_mul(channels_u64),
        SplitStrategy::RoundRobin | SplitStrategy::LoadBalanced => per_channel,
    };
    assert_eq!(total, expected);
    total
}

fn bench_splitter(c: &mut Criterion) {
    let mut group = c.benchmark_group("channel_splitter_process");
    for channels in [1_usize, 4] {
        group.throughput(Throughput::Elements(4096));
        for (name, strategy) in [
            ("round_robin", SplitStrategy::RoundRobin),
            ("broadcast", SplitStrategy::Broadcast),
            ("load_balanced", SplitStrategy::LoadBalanced),
        ] {
            group.bench_with_input(
                BenchmarkId::new(name, channels),
                &channels,
                |bench, &channels| {
                    bench.iter(|| black_box(run_split(strategy, channels, 4096)));
                },
            );
        }
    }
    group.finish();
}

criterion_group!(benches, bench_splitter);
criterion_main!(benches);
