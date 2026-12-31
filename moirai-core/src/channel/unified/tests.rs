#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use super::*;
use crate::channel::config::ChannelConfig;
use crate::channel::error::ChannelError;

#[test]
fn test_unified_channel_basic() {
    let (sender, receiver) = unified_channel::<i32>(16).unwrap();

    // Test basic send/receive
    sender.send(42).unwrap();
    assert_eq!(receiver.recv().unwrap(), 42);

    // Test try operations
    assert!(sender.try_send(100).is_ok());
    assert_eq!(receiver.try_recv().unwrap(), 100);
}

#[test]
fn test_unified_channel_batch() {
    let config = ChannelConfig {
        capacity: 64,
        enable_batching: true,
        batch_size: 10,
        ..Default::default()
    };

    let (sender, receiver) = unified_channel_with_config::<i32>(config).unwrap();

    // Test batch send
    let messages = vec![1, 2, 3, 4, 5];
    let sent = sender.send_batch(messages).unwrap();
    assert_eq!(sent, 5);

    // Test batch receive
    let received = receiver.recv_batch(10);
    assert_eq!(received, vec![1, 2, 3, 4, 5]);
}

#[test]
fn test_unified_channel_stats() {
    let (sender, receiver) = unified_channel::<i32>(16).unwrap();

    // Send some messages
    for i in 0..5 {
        sender.send(i).unwrap();
    }

    // Receive some messages
    for _ in 0..3 {
        receiver.recv().unwrap();
    }

    let stats = receiver.stats();
    assert_eq!(stats.messages_sent, 5);
    assert_eq!(stats.messages_received, 3);
    assert_eq!(stats.current_length, 2);
}

#[test]
fn test_unified_channel_close() {
    let (sender, receiver) = unified_channel::<i32>(16).unwrap();

    // Send a message
    sender.send(42).unwrap();

    // Close the channel
    receiver.channel.close();

    // Channel should still allow receiving existing messages
    assert_eq!(receiver.recv().unwrap(), 42);
    assert!(receiver.recv().is_err());
}

#[test]
fn test_unified_channel_adaptive_overflow_fifo() {
    // The ring is now the canonical bounded queue, whose capacity is the
    // configured one exactly (ADR-0016). The channel it replaced sized its own
    // copy, which wasted a slot and made a capacity of 2 hold only 1, so the
    // counts below are one higher than before the swap: 2 in the ring plus the
    // pool's 4.
    let config = ChannelConfig {
        capacity: 2,
        enable_pooling: true,
        max_pool_size: 4,
        ..Default::default()
    };

    let (sender, receiver) = unified_channel_with_config::<i32>(config).unwrap();

    // Push 6 items (2 go to ring buffer, 4 go to overflow queue)
    for i in 1..=6 {
        sender.send(i).unwrap();
    }

    // Attempting to push 7th item should fail (both full)
    assert!(sender.send(7).is_err());

    // Verify FIFO ordering of all 6 items
    for expected in 1..=6 {
        assert_eq!(receiver.recv().unwrap(), expected);
    }

    // Now empty
    assert!(receiver.recv().is_err());
}

#[test]
fn try_send_returns_value_on_full_send_consumes() {
    // Ring capacity 1, no overflow pool: the channel holds exactly one item.
    let config = ChannelConfig {
        capacity: 1,
        enable_pooling: false,
        max_pool_size: 0,
        ..Default::default()
    };
    let (sender, receiver) = unified_channel_with_config::<i32>(config).unwrap();

    sender.send(1).unwrap();

    // `try_send` hands the rejected value back so the caller can retry it.
    let err = sender.try_send(2).expect_err("channel is full");
    assert_eq!(err, (2, ChannelError::Full));

    // `send` surfaces the same failure but consumes the value (documented).
    assert_eq!(sender.send(3), Err(ChannelError::Full));

    // The one buffered item is still intact and retrievable.
    assert_eq!(receiver.recv().unwrap(), 1);
    assert!(receiver.recv().is_err());
}

#[test]
fn dropping_last_sender_closes_channel_while_keeping_buffered_items() {
    let (sender, receiver) = unified_channel::<i32>(8).unwrap();
    let clone = sender.clone();
    sender.send(10).unwrap();
    drop(sender);
    assert!(!receiver.is_closed());
    clone.send(20).unwrap();
    drop(clone);
    assert!(receiver.is_closed());
    assert_eq!(receiver.recv(), Ok(10));
    assert_eq!(receiver.recv(), Ok(20));
    assert_eq!(receiver.recv(), Err(ChannelError::Closed));
}

#[test]
fn dropping_last_receiver_closes_channel_and_rejects_sends() {
    let (sender, receiver) = unified_channel::<i32>(8).unwrap();
    let clone = receiver.clone();
    sender.send(1).unwrap();
    drop(receiver);
    assert!(!sender.is_closed());
    sender.send(2).unwrap();
    drop(clone);
    assert!(sender.is_closed());
    assert_eq!(sender.send(3), Err(ChannelError::Closed));
    assert_eq!(sender.try_send(4), Err((4, ChannelError::Closed)));
}

#[test]
fn concurrent_send_and_sender_drop_drains_all_published_items_before_closed() {
    const COUNT: usize = 2_000;
    for _ in 0..8 {
        let (sender, receiver) = unified_channel::<usize>(16).unwrap();
        let producer = std::thread::spawn(move || {
            for i in 0..COUNT {
                loop {
                    match sender.try_send(i) {
                        Ok(()) => break,
                        Err((_, ChannelError::Full)) => std::thread::yield_now(),
                        Err((_, err)) => panic!("unexpected send error: {err:?}"),
                    }
                }
            }
            drop(sender);
        });

        let mut received = Vec::with_capacity(COUNT);
        loop {
            match receiver.recv() {
                Ok(v) => received.push(v),
                Err(ChannelError::Empty) => std::thread::yield_now(),
                Err(ChannelError::Closed) => break,
                Err(err) => panic!("unexpected recv error: {err:?}"),
            }
        }
        producer.join().unwrap();
        assert_eq!(received.len(), COUNT);
        assert!(received.iter().copied().eq(0..COUNT));
    }
}

#[test]
fn multi_producer_ring_and_overflow_preserves_strict_per_producer_fifo_order() {
    const PRODUCERS: usize = 4;
    const PER_PRODUCER: usize = 1_000;

    for _ in 0..4 {
        // Tiny ring capacity (2) + generous overflow forces constant ring <-> overflow
        // transitions under multi-producer contention.
        let config = ChannelConfig {
            capacity: 2,
            enable_pooling: true,
            max_pool_size: 256,
            ..Default::default()
        };
        let (sender, receiver) = unified_channel_with_config::<(usize, usize)>(config).unwrap();

        let mut handles = Vec::with_capacity(PRODUCERS);
        for producer_id in 0..PRODUCERS {
            let tx = sender.clone();
            handles.push(std::thread::spawn(move || {
                for seq in 0..PER_PRODUCER {
                    loop {
                        match tx.try_send((producer_id, seq)) {
                            Ok(()) => break,
                            Err((_, ChannelError::Full)) => std::thread::yield_now(),
                            Err((_, err)) => panic!("unexpected send error: {err:?}"),
                        }
                    }
                }
            }));
        }
        drop(sender);

        let mut next_expected = [0usize; PRODUCERS];
        let mut total = 0usize;
        loop {
            match receiver.recv() {
                Ok((producer_id, seq)) => {
                    assert_eq!(
                        seq, next_expected[producer_id],
                        "FIFO violation for producer {producer_id}: expected {}, got {seq}",
                        next_expected[producer_id]
                    );
                    next_expected[producer_id] += 1;
                    total += 1;
                }
                Err(ChannelError::Empty) => std::thread::yield_now(),
                Err(ChannelError::Closed) => break,
                Err(err) => panic!("unexpected recv error: {err:?}"),
            }
        }

        for handle in handles {
            handle.join().unwrap();
        }
        assert_eq!(total, PRODUCERS * PER_PRODUCER);
        assert_eq!(next_expected, [PER_PRODUCER; PRODUCERS]);
    }
}

#[test]
fn cross_producer_happens_before_overflow_never_overtaken_by_fast_path() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    // Producer A sends 1 (fills ring of cap 1), then sends 2 (into overflow),
    // then signals Producer B via an atomic Release/Acquire handoff. Consumer
    // concurrently pops 1 right as Producer B calls send(3). Strict linearizable
    // FIFO requires 2 to be observed before 3 in every iteration.
    for _ in 0..500 {
        let config = ChannelConfig {
            capacity: 1,
            enable_pooling: true,
            max_pool_size: 4,
            ..Default::default()
        };
        let (tx, rx) = unified_channel_with_config::<usize>(config).unwrap();
        let stage = Arc::new(AtomicUsize::new(0));

        let tx_a = tx.clone();
        let stage_a = Arc::clone(&stage);
        let prod_a = std::thread::spawn(move || {
            tx_a.send(1).unwrap();
            tx_a.send(2).unwrap();
            stage_a.store(1, Ordering::Release);
        });

        let tx_b = tx;
        let stage_b = Arc::clone(&stage);
        let prod_b = std::thread::spawn(move || {
            while stage_b.load(Ordering::Acquire) == 0 {
                std::hint::spin_loop();
            }
            tx_b.send(3).unwrap();
        });

        let mut received = Vec::with_capacity(3);
        loop {
            match rx.recv() {
                Ok(v) => received.push(v),
                Err(ChannelError::Empty) => std::thread::yield_now(),
                Err(ChannelError::Closed) => break,
                Err(err) => panic!("unexpected recv error: {err:?}"),
            }
        }
        prod_a.join().unwrap();
        prod_b.join().unwrap();
        assert_eq!(received, vec![1, 2, 3]);
    }
}

#[test]
fn dropping_last_receiver_immediately_reclaims_ring_and_overflow_payloads() {
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    let drops = Arc::new(AtomicUsize::new(0));
    struct DropCounter(Arc<AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    let config = ChannelConfig {
        capacity: 2,
        enable_pooling: true,
        max_pool_size: 4,
        ..Default::default()
    };
    let (tx, rx1) = unified_channel_with_config(config).unwrap();
    let rx2 = rx1.clone();
    // Fill both ring (2) and overflow (3) = 5 items.
    for _ in 0..5 {
        tx.send(DropCounter(Arc::clone(&drops))).unwrap();
    }

    drop(rx1);
    assert_eq!(drops.load(Ordering::Relaxed), 0);

    // Dropping final receiver while `tx` remains alive must reclaim all 5 items immediately.
    drop(rx2);
    assert_eq!(drops.load(Ordering::Relaxed), 5);
    assert!(tx.is_closed());
    assert!(matches!(
        tx.try_send(DropCounter(Arc::clone(&drops))),
        Err((_, ChannelError::Closed))
    ));
    // Returned rejected value drops at end of match expression.
    assert_eq!(drops.load(Ordering::Relaxed), 6);
    drop(tx);
}

#[test]
fn mpmc_ring_and_overflow_delivers_every_item_exactly_once_with_concurrent_close() {
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    const PRODUCERS: usize = 4;
    const CONSUMERS: usize = 4;
    const PER_PRODUCER: usize = 500;

    let config = ChannelConfig {
        capacity: 2,
        enable_pooling: true,
        max_pool_size: 64,
        ..Default::default()
    };
    let (tx, rx) = unified_channel_with_config::<(usize, usize)>(config).unwrap();
    let total_sent = Arc::new(AtomicUsize::new(0));
    let seen = Arc::new(Mutex::new(Vec::<(usize, usize)>::with_capacity(
        PRODUCERS * PER_PRODUCER,
    )));

    let mut prod_handles = Vec::with_capacity(PRODUCERS);
    for pid in 0..PRODUCERS {
        let tx = tx.clone();
        let total_sent = Arc::clone(&total_sent);
        prod_handles.push(std::thread::spawn(move || {
            for seq in 0..PER_PRODUCER {
                loop {
                    match tx.try_send((pid, seq)) {
                        Ok(()) => {
                            total_sent.fetch_add(1, Ordering::Relaxed);
                            break;
                        }
                        Err((_, ChannelError::Full)) => std::thread::yield_now(),
                        Err((_, ChannelError::Closed)) => return,
                        Err((_, err)) => panic!("unexpected send error: {err:?}"),
                    }
                }
            }
        }));
    }
    drop(tx);

    let mut cons_handles = Vec::with_capacity(CONSUMERS);
    for _ in 0..CONSUMERS {
        let rx = rx.clone();
        let seen = Arc::clone(&seen);
        cons_handles.push(std::thread::spawn(move || {
            let mut local = Vec::new();
            loop {
                match rx.recv() {
                    Ok(item) => local.push(item),
                    Err(ChannelError::Empty) => std::thread::yield_now(),
                    Err(ChannelError::Closed) => break,
                    Err(err) => panic!("unexpected recv error: {err:?}"),
                }
            }
            seen.lock().unwrap().extend(local);
        }));
    }
    drop(rx);

    for h in prod_handles {
        h.join().unwrap();
    }
    for h in cons_handles {
        h.join().unwrap();
    }

    let mut items = seen.lock().unwrap().clone();
    items.sort_unstable();
    items.dedup();
    assert_eq!(items.len(), PRODUCERS * PER_PRODUCER);
    assert_eq!(total_sent.load(Ordering::Relaxed), PRODUCERS * PER_PRODUCER);
}
