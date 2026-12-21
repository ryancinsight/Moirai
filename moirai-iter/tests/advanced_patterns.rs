//! Integration tests for `moirai_iter::advanced_patterns` and cache chunking (#800).

use moirai_core::channel::ChannelError;
use moirai_iter::advanced_patterns::{
    CacheAwareIterator, cache_aware_iter, producer_consumer_channel,
};
use moirai_iter::cache::{CACHE_CHUNK_SIZE, WindowIterator};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

#[test]
fn cache_aware_iterator_handles_elements_wider_than_cache_line() {
    let data = vec![[1_u8; 65], [2_u8; 65], [3_u8; 65], [4_u8; 65]];
    assert_eq!(
        cache_aware_iter(data.clone()).process_chunks(<[_]>::len),
        vec![1, 1, 1, 1]
    );
    assert_eq!(
        cache_aware_iter(data.clone()).map_with_prefetch(|row| row[0]),
        vec![1, 2, 3, 4]
    );
    let mut iter = CacheAwareIterator::new(data);
    assert_eq!(
        iter.by_ref().map(|row| row[0]).collect::<Vec<_>>(),
        vec![1, 2, 3, 4]
    );
    assert_eq!(iter.next(), None);
}

#[test]
fn cache_aware_prefetch_works_for_multi_item_chunks_and_zsts() {
    let mapped = cache_aware_iter((0_u32..40).collect()).map_with_prefetch(|x| x * 2);
    assert_eq!(mapped, (0_u32..40).map(|x| x * 2).collect::<Vec<_>>());
    assert_eq!(
        cache_aware_iter(vec![(); 5]).process_chunks(<[_]>::len),
        vec![5]
    );
}

#[test]
fn window_iterator_for_cache_handles_oversized_elements() {
    let data = vec![[7_u8; CACHE_CHUNK_SIZE + 1]; 3];
    let sizes: Vec<_> = WindowIterator::for_cache(&data).map(<[_]>::len).collect();
    assert_eq!(sizes, vec![1, 1, 1]);
}

#[test]
fn streaming_iterator_try_next_distinguishes_empty_and_closed() {
    let (tx, mut iter) = producer_consumer_channel::<u32>(8)
        .expect("channel creation must succeed")
        .split();
    assert_eq!(iter.try_next(), Err(ChannelError::Empty));
    tx.send(1).expect("send on open channel must succeed");
    assert_eq!(iter.try_next(), Ok(1));
    assert_eq!(iter.try_next(), Err(ChannelError::Empty));
    tx.send(2).expect("send on open channel must succeed");
    drop(tx);
    assert_eq!(iter.try_next(), Ok(2));
    assert_eq!(iter.try_next(), Err(ChannelError::Closed));
    assert_eq!(iter.try_next(), Err(ChannelError::Closed));
}

#[test]
fn streaming_iterator_waits_for_sender_drop_and_stays_fused() {
    let (tx, mut iter) = producer_consumer_channel::<u32>(8)
        .expect("channel creation must succeed")
        .split();
    let saw_empty = Arc::new(AtomicBool::new(false));
    let saw_empty_producer = Arc::clone(&saw_empty);

    let consumer = std::thread::spawn(move || {
        assert_eq!(iter.try_next(), Err(ChannelError::Empty));
        saw_empty.store(true, Ordering::Release);
        let out: Vec<_> = iter.by_ref().collect();
        assert_eq!(iter.next(), None);
        assert_eq!(iter.try_next(), Err(ChannelError::Closed));
        out
    });

    while !saw_empty_producer.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    tx.send(10).expect("send must succeed");
    tx.send(20).expect("send must succeed");
    drop(tx);

    assert_eq!(consumer.join().expect("consumer panicked"), vec![10, 20]);
}
