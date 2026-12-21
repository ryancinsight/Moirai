//! Integration tests for `moirai_iter::channel_fusion` (#799).

use moirai_iter::channel_fusion::{
    ChannelFusionExt, ChannelMerger, FusableChannel, MergeStrategy, SplitStrategy, TryNext,
};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

struct TestChannel<T> {
    items: Arc<Mutex<Vec<T>>>,
    closed: Arc<AtomicBool>,
    empty_polls: Arc<AtomicUsize>,
}

impl<T> Clone for TestChannel<T> {
    fn clone(&self) -> Self {
        Self {
            items: self.items.clone(),
            closed: self.closed.clone(),
            empty_polls: self.empty_polls.clone(),
        }
    }
}

impl<T> TestChannel<T> {
    fn open(items: Vec<T>) -> Self {
        Self {
            items: Arc::new(Mutex::new(items)),
            closed: Arc::new(AtomicBool::new(false)),
            empty_polls: Arc::new(AtomicUsize::new(0)),
        }
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
    }

    fn snapshot(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.items.lock().expect("items lock poisoned").clone()
    }
}

impl<T: Send> FusableChannel<T> for TestChannel<T> {
    fn send_batch(&self, items: Vec<T>) -> Result<(), Vec<T>> {
        self.items
            .lock()
            .expect("items lock poisoned")
            .extend(items);
        Ok(())
    }

    fn recv_batch(&self, max_items: usize) -> Vec<T> {
        let mut items = self.items.lock().expect("items lock poisoned");
        if items.is_empty() {
            self.empty_polls.fetch_add(1, Ordering::Release);
            return Vec::new();
        }
        let n = max_items.min(items.len());
        items.drain(..n).collect()
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    fn pending_len(&self) -> usize {
        self.items.lock().expect("items lock poisoned").len()
    }
}

#[test]
fn channel_merger_waits_for_close_and_stays_fused() {
    let ch = TestChannel::open(Vec::new());
    let tx = ch.clone();
    let consumer = std::thread::spawn(move || {
        let mut merger = ChannelMerger::new(MergeStrategy::FairMerge).add_channel(ch);
        let out: Vec<_> = merger.by_ref().collect();
        assert_eq!(merger.next(), None);
        assert_eq!(merger.try_next(), TryNext::Closed);
        out
    });
    while tx.empty_polls.load(Ordering::Acquire) < 2 {
        std::thread::yield_now();
    }
    tx.send_batch(vec![10, 11])
        .expect("send_batch on open channel must succeed");
    tx.close();
    assert_eq!(consumer.join().expect("consumer panicked"), vec![10, 11]);
}

#[test]
fn channel_merger_try_next_distinguishes_empty_and_closed() {
    let ch = TestChannel::open(vec![7]);
    let tx = ch.clone();
    let mut merger = ChannelMerger::new(MergeStrategy::FairMerge).add_channel(ch);
    assert_eq!(merger.try_next(), TryNext::Item(7));
    assert_eq!(merger.try_next(), TryNext::Empty);
    tx.send_batch(vec![8])
        .expect("send_batch on open channel must succeed");
    tx.close();
    assert_eq!(merger.try_next(), TryNext::Item(8));
    assert_eq!(merger.try_next(), TryNext::Closed);
    assert_eq!(merger.try_next(), TryNext::Closed);
}

#[test]
fn channel_merger_priority_preempts_vs_first_available_batching() {
    let (hi, lo) = (
        TestChannel::open(vec![1]),
        TestChannel::open(vec![10, 11, 12]),
    );
    let (hi_tx, lo_tx) = (hi.clone(), lo.clone());
    let mut priority = ChannelMerger::new(MergeStrategy::Priority)
        .add_channel(hi)
        .add_channel(lo);
    assert_eq!(priority.try_next(), TryNext::Item(1));
    assert_eq!(priority.try_next(), TryNext::Item(10));
    hi_tx.send_batch(vec![2]).expect("send_batch must succeed");
    assert_eq!(priority.try_next(), TryNext::Item(2));
    hi_tx.close();
    lo_tx.close();
    assert_eq!(priority.collect::<Vec<_>>(), vec![11, 12]);

    let (fa_hi, fa_lo) = (
        TestChannel::open(Vec::new()),
        TestChannel::open(vec![10, 11, 12]),
    );
    let (fa_hi_tx, fa_lo_tx) = (fa_hi.clone(), fa_lo.clone());
    let mut first_avail = ChannelMerger::new(MergeStrategy::FirstAvailable)
        .add_channel(fa_hi)
        .add_channel(fa_lo);
    assert_eq!(first_avail.try_next(), TryNext::Item(10));
    fa_hi_tx
        .send_batch(vec![2])
        .expect("send_batch must succeed");
    assert_eq!(first_avail.try_next(), TryNext::Item(11));
    assert_eq!(first_avail.try_next(), TryNext::Item(12));
    fa_hi_tx.close();
    fa_lo_tx.close();
    assert_eq!(first_avail.collect::<Vec<_>>(), vec![2]);
}

#[test]
fn channel_splitter_load_balanced_uses_pending_len() {
    let (busy, idle) = (
        TestChannel::open(vec![0, 0, 0]),
        TestChannel::open(Vec::new()),
    );
    let (busy_ref, idle_ref) = (busy.clone(), idle.clone());
    vec![9, 10]
        .into_iter()
        .split_channels(SplitStrategy::LoadBalanced)
        .add_channel(busy)
        .add_channel(idle)
        .process()
        .expect("load-balanced split must succeed");
    assert_eq!(busy_ref.snapshot(), vec![0, 0, 0]);
    assert_eq!(idle_ref.snapshot(), vec![9, 10]);
}
