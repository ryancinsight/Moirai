//! Channel splitter, merger, and fusion behavior, through the public API.
//!
//! These tests lived as unit tests inside `channel_fusion.rs` until the file
//! crossed the 500-line ratchet; the integration location keeps the production
//! module under budget without dropping any coverage.

use moirai_iter::channel_fusion::{
    ChannelFusionExt, ChannelMerger, FusableChannel, MergeStrategy, SplitStrategy,
};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

struct TestChannel<T> {
    items: Arc<Mutex<Vec<T>>>,
}

impl<T> TestChannel<T> {
    fn from_items(items: Vec<T>) -> Self {
        Self {
            items: Arc::new(Mutex::new(items)),
        }
    }
}

impl<T: Send> FusableChannel<T> for TestChannel<T> {
    fn send_batch(&self, items: Vec<T>) -> Result<(), Vec<T>> {
        self.items
            .lock()
            .expect("test channel lock is never poisoned")
            .extend(items);
        Ok(())
    }

    fn recv_batch(&self, max_items: usize) -> Vec<T> {
        let mut items = self
            .items
            .lock()
            .expect("test channel lock is never poisoned");
        let n = max_items.min(items.len());
        items.drain(..n).collect()
    }

    fn is_closed(&self) -> bool {
        false
    }
}

#[test]
fn test_channel_fusion() {
    let data = vec![1, 2, 3, 4, 5];
    let channel = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let items_ref = channel.items.clone();

    data.into_iter()
        .fuse_channel(channel, 2)
        .process()
        .expect("test channel should deliver every batch");

    let result = items_ref
        .lock()
        .expect("test channel lock is never poisoned");
    assert_eq!(*result, vec![1, 2, 3, 4, 5]);
}

#[test]
fn test_channel_splitter() {
    let data = vec![1, 2, 3, 4, 5, 6];
    let channel1 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let channel2 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };

    let items1 = channel1.items.clone();
    let items2 = channel2.items.clone();

    data.into_iter()
        .split_channels(SplitStrategy::RoundRobin)
        .add_channel(channel1)
        .add_channel(channel2)
        .process()
        .expect("test channel should deliver every batch");

    assert_eq!(
        *items1.lock().expect("test channel lock is never poisoned"),
        vec![1, 3, 5]
    );
    assert_eq!(
        *items2.lock().expect("test channel lock is never poisoned"),
        vec![2, 4, 6]
    );
}

#[test]
fn test_channel_merger_fair_merge_uses_fifo_order() {
    let channel1 = TestChannel::from_items(vec![1, 3]);
    let channel2 = TestChannel::from_items(vec![2, 4]);

    let merged = ChannelMerger::new(MergeStrategy::FairMerge)
        .add_channel(channel1)
        .add_channel(channel2)
        .collect::<Vec<_>>();

    assert_eq!(merged, vec![1, 2, 3, 4]);
}

#[test]
fn test_channel_splitter_flushes_full_batches_before_remainder() {
    let channel1 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let channel2 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let items1 = channel1.items.clone();
    let items2 = channel2.items.clone();

    (0..130)
        .split_channels(SplitStrategy::RoundRobin)
        .add_channel(channel1)
        .add_channel(channel2)
        .process()
        .expect("test channel should deliver every batch");

    let evens: Vec<i32> = (0..130).filter(|v| v % 2 == 0).collect();
    let odds: Vec<i32> = (0..130).filter(|v| v % 2 != 0).collect();
    assert_eq!(
        *items1.lock().expect("test channel lock is never poisoned"),
        evens
    );
    assert_eq!(
        *items2.lock().expect("test channel lock is never poisoned"),
        odds
    );
}

/// Channel that rejects every batch, exercising the splitter's early
/// return with staged items still owned by the contiguous store.
struct RejectingChannel;

impl FusableChannel<DropCounted> for RejectingChannel {
    fn send_batch(&self, items: Vec<DropCounted>) -> Result<(), Vec<DropCounted>> {
        Err(items)
    }

    fn recv_batch(&self, _max_items: usize) -> Vec<DropCounted> {
        Vec::new()
    }

    fn is_closed(&self) -> bool {
        false
    }
}

#[derive(Clone)]
struct DropCounted {
    drops: Arc<AtomicUsize>,
}

impl Drop for DropCounted {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

#[test]
fn test_channel_splitter_failed_flush_drops_every_item_once() {
    let drops = Arc::new(AtomicUsize::new(0));
    let items = (0..200).map(|_| DropCounted {
        drops: Arc::clone(&drops),
    });

    let result = items
        .split_channels(SplitStrategy::RoundRobin)
        .add_channel(RejectingChannel)
        .process();

    let error = result.expect_err("rejected batch must surface as an error");
    assert_eq!(error.kind(), std::io::ErrorKind::BrokenPipe);
    // Exactly one full batch (64) was staged and flushed; the iterator
    // never yields the remaining 136, so each materialized item drops once.
    assert_eq!(drops.load(Ordering::SeqCst), 64);
}

#[test]
fn test_channel_splitter_load_balanced_covers_every_item_once() {
    let channel1 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let channel2 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let items1 = channel1.items.clone();
    let items2 = channel2.items.clone();

    (0..200)
        .split_channels(SplitStrategy::LoadBalanced)
        .add_channel(channel1)
        .add_channel(channel2)
        .process()
        .expect("test channel should deliver every batch");

    let mut combined: Vec<i32> = items1
        .lock()
        .expect("test channel lock is never poisoned")
        .iter()
        .chain(
            items2
                .lock()
                .expect("test channel lock is never poisoned")
                .iter(),
        )
        .copied()
        .collect();
    combined.sort_unstable();
    assert_eq!(combined, (0..200).collect::<Vec<_>>());
}

#[test]
fn test_channel_splitter_broadcast_clones_to_every_channel() {
    let data = vec![1, 2, 3];
    let channel1 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let channel2 = TestChannel {
        items: Arc::new(Mutex::new(Vec::new())),
    };
    let items1 = channel1.items.clone();
    let items2 = channel2.items.clone();

    data.into_iter()
        .split_channels(SplitStrategy::Broadcast)
        .add_channel(channel1)
        .add_channel(channel2)
        .process()
        .expect("test channel should deliver every batch");

    assert_eq!(
        *items1.lock().expect("test channel lock is never poisoned"),
        vec![1, 2, 3]
    );
    assert_eq!(
        *items2.lock().expect("test channel lock is never poisoned"),
        vec![1, 2, 3]
    );
}
