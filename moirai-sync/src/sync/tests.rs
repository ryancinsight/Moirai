#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

use std::hint;
use std::sync::Arc;
use std::thread;

use moirai_core::pool::LockFreeStack;

use super::concurrent_hash_map::ConcurrentHashMap;
use super::futex_mutex::FutexMutex;
use super::spin_lock::SpinLock;
use super::wait_group::WaitGroup;

const TEST_THREAD_COUNT: usize = 10;
const OPERATIONS_PER_THREAD: usize = 100;
const TEST_ELEMENT_COUNT: usize = 1000;

#[test]
fn test_wait_group() {
    use std::sync::Barrier;

    let wg = Arc::new(WaitGroup::new());
    let mut handles = vec![];
    let start = Arc::new(Barrier::new(4));
    let release = Arc::new(Barrier::new(4));

    wg.add(3);

    for _ in 0..3 {
        let wg = wg.clone();
        let start = Arc::clone(&start);
        let release = Arc::clone(&release);
        handles.push(thread::spawn(move || {
            start.wait();
            release.wait();
            wg.done();
        }));
    }

    start.wait();
    let waiter = {
        let wg = Arc::clone(&wg);
        thread::spawn(move || wg.wait())
    };
    release.wait();
    waiter.join().unwrap();

    for handle in handles {
        handle.join().unwrap();
    }
}

#[test]
fn test_wait_group_misuse_panic_does_not_poison_future_calls() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let wg = WaitGroup::new();

    // Misuse: `done()` on a zero counter panics inside the method while the
    // internal `Mutex` guard is still live, which poisons it. A caller that
    // catches this one bad `done()` must still be able to use the WaitGroup
    // afterwards.
    let misuse = catch_unwind(AssertUnwindSafe(|| wg.done()));
    assert!(misuse.is_err(), "done() on a zero counter must panic");

    match catch_unwind(AssertUnwindSafe(|| {
        wg.add(1);
        wg.done();
        wg.wait();
        let _ = format!("{wg:?}");
    })) {
        Ok(()) => {}
        Err(payload) => {
            let msg = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_else(|| "<non-string panic payload>".to_string());
            panic!(
                "WaitGroup must stay usable after a caught misuse panic, \
                 but a later add/done/wait/Debug panicked: {msg}"
            );
        }
    }
}

#[test]
fn test_wait_group_zero_fast_path_overflow_and_reuse_stress() {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let wg = WaitGroup::new();
    // `add(0)` is a no-op and `wait()` returns immediately on zero counter.
    wg.add(0);
    wg.wait();

    // Overflow check must panic without corrupting counter.
    wg.add(u64::MAX);
    assert!(catch_unwind(AssertUnwindSafe(|| wg.add(1))).is_err());

    // Multi-round concurrent reuse stress testing atomic fast paths and condvar handoff.
    let shared_wg = Arc::new(WaitGroup::new());
    let observed = Arc::new(AtomicUsize::new(0));
    const ROUNDS: usize = 64;
    const WORKERS: usize = 4;

    for round in 0..ROUNDS {
        shared_wg.add(WORKERS as u64);
        let mut handles = Vec::with_capacity(WORKERS);
        for _ in 0..WORKERS {
            let wg = Arc::clone(&shared_wg);
            let observed = Arc::clone(&observed);
            handles.push(thread::spawn(move || {
                observed.fetch_add(1, Ordering::Relaxed);
                wg.done();
            }));
        }
        shared_wg.wait();
        assert_eq!(observed.load(Ordering::Relaxed), (round + 1) * WORKERS);
        for h in handles {
            h.join().unwrap();
        }
    }
}

#[test]
fn test_futex_mutex() {
    let mutex = Arc::new(FutexMutex::new(0));
    let mut handles = vec![];

    for _ in 0..TEST_THREAD_COUNT {
        let mutex = mutex.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..OPERATIONS_PER_THREAD {
                let mut guard = mutex.lock();
                *guard += 1;
            }
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    assert_eq!(*mutex.lock(), 1000);
}

#[test]
fn test_futex_mutex_blocking_path_no_lost_wakeup() {
    // Regression for the non-Linux fallback lost-wakeup: `unlock` checked the
    // `waiters` count with a StoreLoad-reorderable load relative to releasing
    // `locked`, so a waiter registering concurrently could be skipped and left
    // parked on the condvar forever. To exercise the *blocking* path (not the
    // adaptive spin), each critical section holds the lock long enough that
    // contending threads exhaust their spin budget and must block. If a wakeup
    // is lost, a thread never reacquires and the test hangs into the nextest
    // timeout. The exact final count also proves no update was lost.
    const THREADS: usize = 16;
    const ITERS: usize = 200;

    let mutex = Arc::new(FutexMutex::new(0u64));
    let mut handles = vec![];
    for _ in 0..THREADS {
        let mutex = mutex.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..ITERS {
                let mut guard = mutex.lock();
                let prev = *guard;
                // Spin briefly while holding the lock to force other threads
                // past the spin budget and onto the blocking/condvar path.
                for _ in 0..256 {
                    hint::spin_loop();
                }
                *guard = prev + 1;
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    assert_eq!(*mutex.lock(), (THREADS * ITERS) as u64);
}

#[test]
fn test_futex_mutex_try_lock() {
    let mutex = FutexMutex::new(42);

    // Uncontended try_lock should succeed
    {
        let guard = mutex
            .try_lock()
            .expect("an uncontended try_lock must succeed");
        assert_eq!(*guard, 42);
    }

    // Contended try_lock should return None
    {
        let _guard = mutex.lock();
        let try_guard = mutex.try_lock();
        assert!(try_guard.is_none());
    }
}

#[test]
fn test_lock_free_stack() {
    let stack = Arc::new(LockFreeStack::new());
    let mut handles = vec![];

    // Push from multiple threads
    for i in 0..10 {
        let stack = stack.clone();
        handles.push(thread::spawn(move || {
            // Capacity is the default 1024; these 10 pushes always succeed.
            stack
                .push(i)
                .expect("push into a non-full stack must succeed");
        }));
    }

    for handle in handles {
        handle.join().unwrap();
    }

    // Pop all items
    let mut items = vec![];
    while let Some(item) = stack.pop() {
        items.push(item);
    }

    items.sort();
    assert_eq!(items, (0..10).collect::<Vec<_>>());
}

#[test]
fn test_concurrent_hashmap() {
    let map = ConcurrentHashMap::new();

    // Insert some values
    assert!(map.insert("key1", 100).unwrap().is_none());
    assert!(map.insert("key2", 200).unwrap().is_none());

    // Test retrieval
    assert_eq!(map.get(&"key1").unwrap(), Some(100));
    assert_eq!(map.get(&"key2").unwrap(), Some(200));
    assert_eq!(map.get(&"key3").unwrap(), None);

    // Test removal
    assert_eq!(map.remove(&"key1").unwrap(), Some(100));
    assert_eq!(map.get(&"key1").unwrap(), None);
}

#[test]
fn test_concurrent_hashmap_segment_distribution() {
    use std::collections::HashSet;

    // Create a map with 16 segments
    let map = ConcurrentHashMap::<i32, i32>::with_segments(16);

    // Track which segments are used
    let mut segments_used = HashSet::new();

    // Insert many keys and track segment distribution
    for i in 0..TEST_ELEMENT_COUNT {
        let key = i as i32;
        map.insert(key, key).unwrap();
        let segment_idx = map.segment_index(&key);
        segments_used.insert(segment_idx);
    }

    // With proper distribution, we should use most segments
    // With 1000 keys across 16 segments, we expect to use all segments
    assert!(
        segments_used.len() >= 14,
        "Poor segment distribution: only {} of 16 segments used",
        segments_used.len()
    );

    // Verify all keys can be retrieved
    for i in 0..TEST_ELEMENT_COUNT {
        let key = i as i32;
        assert_eq!(map.get(&key).unwrap(), Some(key));
    }
}

#[test]
fn test_spinlock_basic_functionality() {
    let lock = SpinLock::new(0);

    // Test basic lock/unlock
    {
        let mut guard = lock.lock();
        *guard = 42;
    }

    // Test that value was updated
    {
        let guard = lock.lock();
        assert_eq!(*guard, 42);
    }
}

#[test]
fn test_spinlock_try_lock() {
    let lock = SpinLock::new(0);

    // Should be able to try_lock on unlocked
    let guard1 = lock
        .try_lock()
        .expect("an unlocked SpinLock must yield a guard");
    assert_eq!(*guard1, 0);

    // Should fail to try_lock when locked
    let guard2 = lock.try_lock();
    assert!(guard2.is_none());

    // Should succeed after first guard is dropped
    drop(guard1);
    let guard3 = lock
        .try_lock()
        .expect("the lock must be reacquirable after the first guard drops");
    assert_eq!(*guard3, 0);
}

#[test]
fn test_spinlock_contention() {
    let lock = Arc::new(SpinLock::new(0));
    let mut handles = vec![];

    // Spawn threads that increment a counter
    for _ in 0..TEST_THREAD_COUNT {
        let lock = lock.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..OPERATIONS_PER_THREAD {
                let mut guard = lock.lock();
                *guard += 1;
                // Hold the lock briefly to create contention
                for _ in 0..10 {
                    hint::spin_loop();
                }
            }
        }));
    }

    // Wait for all threads to complete
    for handle in handles {
        handle.join().unwrap();
    }

    // Verify final count
    let guard = lock.lock();
    assert_eq!(*guard, TEST_THREAD_COUNT * OPERATIONS_PER_THREAD);
}

#[test]
fn test_spinlock_drop_behavior() {
    let lock = SpinLock::new(vec![1, 2, 3]);

    // Test that guard properly derefs
    {
        let guard = lock.lock();
        assert_eq!(guard.len(), 3);
        assert_eq!(guard[0], 1);
    }

    // Test that guard properly derefs mutably
    {
        let mut guard = lock.lock();
        guard.push(4);
        assert_eq!(guard.len(), 4);
    }

    // Verify changes persisted
    {
        let guard = lock.lock();
        assert_eq!(*guard, vec![1, 2, 3, 4]);
    }
}

#[test]
fn test_spinlock_send_sync() {
    // Test that SpinLock implements Send + Sync
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<SpinLock<i32>>();

    // Test that we can move SpinLock across threads
    let lock = SpinLock::new(42);
    let handle = thread::spawn(move || {
        let guard = lock.lock();
        *guard
    });

    assert_eq!(handle.join().unwrap(), 42);
}

#[test]
fn test_spinlock_spin_only_backoff_and_zst_size() {
    use super::spin_lock::{AdaptiveBackoff, SpinOnlyBackoff};
    use std::mem::size_of;

    assert_eq!(size_of::<AdaptiveBackoff>(), 0);
    assert_eq!(size_of::<SpinOnlyBackoff>(), 0);
    assert_eq!(
        size_of::<SpinLock<u64, AdaptiveBackoff>>(),
        size_of::<SpinLock<u64, SpinOnlyBackoff>>()
    );

    let lock = Arc::new(SpinLock::<usize, SpinOnlyBackoff>::with_backoff(0));
    {
        let mut guard = lock.lock();
        *guard = 1;
    }
    assert_eq!(*lock.lock(), 1);

    let mut handles = Vec::new();
    for _ in 0..TEST_THREAD_COUNT {
        let lock = lock.clone();
        handles.push(thread::spawn(move || {
            for _ in 0..OPERATIONS_PER_THREAD {
                let mut guard = lock.lock();
                *guard += 1;
            }
        }));
    }
    for handle in handles {
        handle.join().unwrap();
    }
    assert_eq!(*lock.lock(), 1 + TEST_THREAD_COUNT * OPERATIONS_PER_THREAD);
}

use super::resource_pool::{ShardedResourcePool, SizeBounded};

struct TestResource {
    id: usize,
    size: u64,
}

impl SizeBounded for TestResource {
    fn size(&self) -> u64 {
        self.size
    }
}

struct ReentrantResource {
    id: usize,
    size: u64,
    size_calls: Arc<std::sync::atomic::AtomicUsize>,
    recycle_on_drop: Option<std::sync::Weak<ShardedResourcePool<Self>>>,
    completed_drops: Arc<std::sync::atomic::AtomicUsize>,
}

impl SizeBounded for ReentrantResource {
    fn size(&self) -> u64 {
        let previous = self
            .size_calls
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        assert_eq!(previous, 0, "size is queried only at admission");
        self.size
    }
}

impl Drop for ReentrantResource {
    fn drop(&mut self) {
        let Some(pool) = self
            .recycle_on_drop
            .as_ref()
            .and_then(std::sync::Weak::upgrade)
        else {
            return;
        };
        pool.recycle(Self {
            id: self.id + 100,
            size: self.size,
            size_calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            recycle_on_drop: None,
            completed_drops: Arc::clone(&self.completed_drops),
        });
        self.completed_drops
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }
}

#[test]
fn test_sharded_resource_pool_basic() {
    let pool = ShardedResourcePool::<TestResource>::from_bytes(16, 1024);

    // Recycle some elements
    pool.recycle(TestResource { id: 1, size: 100 });
    pool.recycle(TestResource { id: 2, size: 100 });

    // Since we are on the same thread, we should pop the same shard in LIFO order (id: 2 first)
    let res1 = pool.take_at_least_bytes(100).expect("should find resource");
    assert_eq!(res1.id, 2);

    let res2 = pool.take_at_least_bytes(100).expect("should find resource");
    assert_eq!(res2.id, 1);

    // Binned matching: requesting size 50 should return any resource of size >= 50
    pool.recycle(TestResource { id: 3, size: 128 });
    let res3 = pool
        .take_at_least_bytes(50)
        .expect("should match bin >= 50");
    assert_eq!(res3.size, 128);
}

#[test]
fn test_sharded_resource_pool_typed_byte_budget() {
    use moirai_core::bytes::{ByteSizeError, MAX_BYTES, byte_size};

    let pool =
        ShardedResourcePool::<TestResource>::with_byte_budget(16, byte_size(1024)).expect("bytes");
    assert_eq!(pool.byte_budget(), Ok(byte_size(1024)));
    pool.recycle(TestResource { id: 1, size: 100 });
    assert_eq!(
        pool.take_at_least_bytes(100).map(|resource| resource.id),
        Some(1)
    );

    pool.recycle(TestResource { id: 2, size: 200 });
    assert_eq!(
        pool.take_at_least_size(byte_size(150))
            .map(|resource| resource.map(|resource| resource.id)),
        Ok(Some(2))
    );
    // One and a half bytes is not a minimum size.
    let partial = moirai_core::bytes::ByteSize::from_base(byte_size(1).into_base() + 4);
    assert!(matches!(
        pool.take_at_least_size(partial),
        Err(ByteSizeError::NotWholeBytes)
    ));
    assert_eq!(
        TestResource { id: 3, size: 64 }.byte_size(),
        Ok(byte_size(64))
    );
    assert_eq!(
        TestResource {
            id: 4,
            size: MAX_BYTES + 1
        }
        .byte_size(),
        Err(ByteSizeError::TooLarge)
    );

    let unbounded = ShardedResourcePool::<TestResource>::from_bytes(16, u64::MAX);
    assert_eq!(unbounded.byte_budget(), Err(ByteSizeError::TooLarge));
    assert!(
        ShardedResourcePool::<TestResource>::from_bytes(16, MAX_BYTES)
            .byte_budget()
            .is_ok()
    );
}

#[test]
fn test_sharded_resource_pool_zero_count_retains_nothing() {
    let pool = ShardedResourcePool::<TestResource>::from_bytes(0, 1024);

    pool.recycle(TestResource { id: 1, size: 1 });

    assert_eq!(
        pool.take_at_least_bytes(1).map(|resource| resource.id),
        None
    );

    let minimal_pool = ShardedResourcePool::<TestResource>::from_bytes(1, 1);
    minimal_pool.recycle(TestResource { id: 2, size: 1 });
    assert_eq!(
        minimal_pool
            .take_at_least_bytes(1)
            .map(|resource| resource.id),
        Some(2)
    );
    assert_eq!(
        minimal_pool
            .take_at_least_bytes(1)
            .map(|resource| resource.id),
        None
    );
}

#[test]
fn test_sharded_resource_pool_caches_size_before_locked_storage() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let pool = Arc::new(ShardedResourcePool::<ReentrantResource>::from_bytes(
        1, 1024,
    ));
    let first_size_calls = Arc::new(AtomicUsize::new(0));
    let second_size_calls = Arc::new(AtomicUsize::new(0));
    let completed_drops = Arc::new(AtomicUsize::new(0));

    pool.recycle(ReentrantResource {
        id: 1,
        size: 64,
        size_calls: Arc::clone(&first_size_calls),
        recycle_on_drop: Some(Arc::downgrade(&pool)),
        completed_drops: Arc::clone(&completed_drops),
    });
    pool.recycle(ReentrantResource {
        id: 2,
        size: 64,
        size_calls: Arc::clone(&second_size_calls),
        recycle_on_drop: None,
        completed_drops: Arc::clone(&completed_drops),
    });

    assert_eq!(first_size_calls.load(Ordering::SeqCst), 1);
    assert_eq!(second_size_calls.load(Ordering::SeqCst), 1);
    assert_eq!(completed_drops.load(Ordering::SeqCst), 1);
    // The nested recycle completes while the outer admission is between locks.
    assert_eq!(
        pool.take_at_least_bytes(64).map(|resource| resource.id),
        Some(101)
    );
    assert_eq!(
        pool.take_at_least_bytes(64).map(|resource| resource.id),
        None
    );
}

#[test]
fn test_sharded_resource_pool_full_range_size_class() {
    let pool = ShardedResourcePool::<TestResource>::from_bytes(1, u64::MAX);

    pool.recycle(TestResource {
        id: 1,
        size: u64::MAX,
    });

    assert_eq!(
        pool.take_at_least_bytes(u64::MAX)
            .map(|resource| resource.id),
        Some(1)
    );
    assert_eq!(
        pool.take_at_least_bytes(u64::MAX)
            .map(|resource| resource.id),
        None
    );

    let bounded_pool = ShardedResourcePool::<TestResource>::from_bytes(1, 1024);
    assert_eq!(
        bounded_pool
            .take_at_least_bytes(u64::MAX)
            .map(|resource| resource.id),
        None
    );
}

#[test]
fn test_sharded_resource_pool_steals_from_other_shards() {
    let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(16, 1024));

    // Thread 1 recycles an item
    let pool_clone = pool.clone();
    let handle1 = thread::spawn(move || {
        pool_clone.recycle(TestResource { id: 42, size: 256 });
    });
    handle1.join().unwrap();

    // Thread 2 pops the item (forcing a cross-shard steal)
    let pool_clone = pool.clone();
    let handle2 = thread::spawn(move || {
        let res = pool_clone
            .take_at_least_bytes(256)
            .expect("should steal resource");
        assert_eq!(res.id, 42);
    });
    handle2.join().unwrap();
}

#[test]
fn test_sharded_resource_pool_fifo_eviction() {
    // Max buffers = 4 per pool, which maps to (4/4).max(1) = 1 max buffer per shard.
    // Max bytes = 1000 per pool, which maps to 250 max bytes per shard.
    let pool = ShardedResourcePool::<TestResource>::from_bytes(4, 1000);

    // Recycle elements onto local shard. Since shard limit is 1, each new recycle will evict the previous one.
    pool.recycle(TestResource { id: 1, size: 100 });
    pool.recycle(TestResource { id: 2, size: 100 });

    // The first element (id: 1) should be evicted, leaving only id: 2
    let res = pool.take_at_least_bytes(100).expect("should find resource");
    assert_eq!(res.id, 2);
    assert!(pool.take_at_least_bytes(100).is_none());
}

#[test]
fn test_concurrent_hashmap_get_or_insert_with() {
    let map = Arc::new(ConcurrentHashMap::<String, i32>::new());
    let mut handles = vec![];

    for i in 0..10 {
        let map = map.clone();
        handles.push(thread::spawn(move || {
            let val = map
                .get_or_insert_with("shared_key".to_string(), || i)
                .unwrap();
            // All threads should resolve to the same value (the first thread that gets write lock)
            assert!((0..10).contains(&val));
            val
        }));
    }

    let mut values = vec![];
    for handle in handles {
        values.push(handle.join().unwrap());
    }

    // Verify all threads got the exact same value
    let first = values[0];
    assert!(values.iter().all(|&v| v == first));
}

#[test]
fn test_sharded_resource_pool_vecdeque_fifo() {
    // Max buffers = 8, which means 2 max buffers per shard
    let pool = ShardedResourcePool::<TestResource>::from_bytes(8, 1000);

    // Recycle three resources. With max buffer limit of 2, the first should be evicted.
    pool.recycle(TestResource { id: 1, size: 100 });
    pool.recycle(TestResource { id: 2, size: 100 });
    pool.recycle(TestResource { id: 3, size: 100 });

    // Resource 1 should be evicted (FIFO eviction order for oldest)
    // The remaining should be id: 3 and id: 2, retrieved in LIFO order (3 first, then 2)
    let res1 = pool.take_at_least_bytes(100).expect("should retrieve");
    assert_eq!(res1.id, 3);

    let res2 = pool.take_at_least_bytes(100).expect("should retrieve");
    assert_eq!(res2.id, 2);

    assert!(pool.take_at_least_bytes(100).is_none());
}

#[test]
fn test_sharded_resource_pool_recycle_enforces_byte_budget() {
    // 4 shards: per-shard byte cap = 1000/4 = 250, buffer cap = 100/4 = 25.
    // All recycles on this thread land in one shard, so the byte cap binds: at
    // most two 100-byte items (200 <= 250; a third would be 300 > 250).
    let pool = ShardedResourcePool::<TestResource>::from_bytes(100, 1000);
    for id in 0..10 {
        pool.recycle(TestResource { id, size: 100 });
    }

    let mut total_bytes = 0;
    let mut count = 0;
    while let Some(item) = pool.take_at_least_bytes(1) {
        total_bytes += item.size();
        count += 1;
    }
    assert!(
        total_bytes <= 250,
        "retained bytes {total_bytes} exceeds the per-shard byte budget of 250"
    );
    assert!(
        count <= 2,
        "retained count {count} exceeds the byte-derived bound of 2"
    );
}

#[test]
fn test_sharded_resource_pool_concurrent_recycle_respects_total_cap() {
    // Aggregate cap = 4 shards * (16 / 4) = 16 buffers; the byte cap is large so
    // the buffer cap binds. Reserve-before-insert recycle must keep each shard
    // within its cap under concurrent recycle+take, and the counter arithmetic
    // must never underflow (which would panic under `overflow-checks`). A persisted
    // overshoot or underflow is the regression this guards.
    const MAX_BUFFERS: usize = 16;
    let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(
        MAX_BUFFERS,
        1 << 20,
    ));

    let mut handles = Vec::new();
    for t in 0..8 {
        let pool = Arc::clone(&pool);
        handles.push(thread::spawn(move || {
            for i in 0..2000 {
                pool.recycle(TestResource {
                    id: t * 100_000 + i,
                    size: 64,
                });
                if i % 3 == 0 {
                    let _ = pool.take_at_least_bytes(1);
                }
            }
        }));
    }
    for handle in handles {
        handle.join().expect("recycle worker must not panic");
    }

    let mut retained = 0;
    while pool.take_at_least_bytes(1).is_some() {
        retained += 1;
    }
    assert!(
        retained <= MAX_BUFFERS,
        "retained {retained} exceeds the aggregate cap of {MAX_BUFFERS}"
    );
}

#[test]
fn test_sharded_resource_pool_cross_bin_admission_stays_bounded() {
    use std::sync::{Barrier, mpsc::sync_channel};

    fn run_case(max_buffers: usize, max_bytes: u64) -> Vec<TestResource> {
        let (recycle_entered_tx, recycle_entered_rx) = sync_channel(0);
        let (clear_started_tx, _clear_started_rx) = sync_channel(0);
        let (second_done_tx, second_done_rx) = sync_channel(0);
        let release = Arc::new(Barrier::new(2));
        let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(
            max_buffers,
            max_bytes,
        ));
        let _hook =
            pool.install_test_hook(recycle_entered_tx, clear_started_tx, Arc::clone(&release));

        let first_pool = Arc::clone(&pool);
        let first = thread::spawn(move || {
            first_pool.recycle_on_shard(TestResource { id: 1, size: 64 }, 0);
        });
        recycle_entered_rx
            .recv()
            .expect("first recycle reaches its reserved publication bin");

        let second_pool = Arc::clone(&pool);
        let second = thread::spawn(move || {
            second_pool.recycle_on_shard(TestResource { id: 2, size: 128 }, 0);
            second_done_tx
                .send(())
                .expect("second recycle completion receiver remains active");
        });
        second_done_rx
            .recv()
            .expect("contended cross-bin admission completes without blocking");

        release.wait();
        first.join().expect("first recycler must not panic");
        second.join().expect("second recycler must not panic");
        drop(_hook);

        let mut retained = Vec::new();
        while let Some(resource) = pool.take_at_least_bytes(1) {
            retained.push(resource);
        }
        retained
    }

    // One active shard has a one-item count quota.
    let count_bounded = run_case(1, 1024);
    assert_eq!(count_bounded.len(), 1);
    assert_eq!(count_bounded[0].id, 1);
    assert_eq!(count_bounded.iter().map(SizeBounded::size).sum::<u64>(), 64);

    // Shard zero receives two item slots and a 128-byte quota, so the second
    // item is rejected by bytes while the first publication bin is locked.
    let byte_bounded = run_case(5, 512);
    assert_eq!(byte_bounded.len(), 1);
    assert_eq!(byte_bounded.iter().map(SizeBounded::size).sum::<u64>(), 64);
    assert_eq!(byte_bounded[0].id, 1);
}

#[test]
fn test_sharded_resource_pool_clear_serializes_reservation_and_insertion() {
    use std::sync::{Barrier, mpsc::sync_channel};

    let (recycle_entered_tx, recycle_entered_rx) = sync_channel(0);
    let (clear_started_tx, clear_started_rx) = sync_channel(0);
    let (clear_done_tx, clear_done_rx) = sync_channel(0);
    let release = Arc::new(Barrier::new(2));
    let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(16, 1024));
    let _hook = pool.install_test_hook(recycle_entered_tx, clear_started_tx, Arc::clone(&release));

    let recycle_pool = Arc::clone(&pool);
    let recycler = thread::spawn(move || {
        recycle_pool.recycle(TestResource { id: 7, size: 100 });
    });
    recycle_entered_rx
        .recv()
        .expect("recycle must reach the reservation/insertion boundary");

    let clear_pool = Arc::clone(&pool);
    let clearer = thread::spawn(move || {
        clear_pool.clear();
        clear_done_tx
            .send(())
            .expect("clear completion receiver remains active");
    });
    clear_started_rx
        .recv()
        .expect("clear must enter before waiting on the target bin");
    assert!(
        clear_done_rx.try_recv().is_err(),
        "clear must not complete while recycle owns the target bin"
    );

    release.wait();
    recycler.join().expect("recycle worker must not panic");
    clear_done_rx
        .recv()
        .expect("clear must complete after recycle publishes its item");
    clearer.join().expect("clear worker must not panic");

    assert!(
        pool.take_at_least_bytes(100).is_none(),
        "clear must remove the item published at the interleaving boundary"
    );

    drop(_hook);
    pool.recycle(TestResource { id: 8, size: 100 });
    assert_eq!(
        pool.take_at_least_bytes(100).map(|resource| resource.id),
        Some(8)
    );
    assert!(pool.take_at_least_bytes(100).is_none());
}

#[test]
fn test_sharded_resource_pool_retries_reservation_when_drained_before_eviction() {
    use std::sync::{Barrier, mpsc::sync_channel};

    // Single active shard with capacity for 1 buffer (1024 bytes).
    let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(1, 1024));
    // Fill bin for size 1024 (different bin from size 64 so `take_at_least_bytes(1024)`
    // does not contend on bin(64)'s lock while recycle holds it).
    pool.recycle_on_shard(TestResource { id: 1, size: 1024 }, 0);

    let (failed_tx, failed_rx) = sync_channel(0);
    let release = Arc::new(Barrier::new(2));
    let _hook = pool.install_failed_reservation_hook(failed_tx, Arc::clone(&release));

    let recycle_pool = Arc::clone(&pool);
    let recycler = thread::spawn(move || {
        recycle_pool.recycle_on_shard(TestResource { id: 2, size: 64 }, 0);
    });

    // Wait until recycle fails its initial `try_reserve` while shard is full.
    failed_rx
        .recv()
        .expect("recycle must fail initial reservation while shard is full");

    // Drain the shard completely before recycle loads `retained_count` (`remaining_evictions == 0`).
    let drained = pool
        .take_at_least_bytes(1024)
        .expect("existing 1024-byte buffer must be available");
    assert_eq!(drained.id, 1);

    release.wait();
    recycler.join().expect("recycler must not panic");

    // Because the shard became empty, recycle must have retried reservation and retained id=2
    // rather than discarding it on `remaining_evictions == 0`.
    let retained = pool
        .take_at_least_bytes(64)
        .expect("recycled item must be retained after concurrent drain");
    assert_eq!(retained.id, 2);
}

#[test]
fn test_sharded_resource_pool_clear_serializes_take_and_release() {
    use std::sync::{Barrier, mpsc::sync_channel};

    // Exercises exact-bin and larger-bin local pops, cross-shard steals, and
    // `take_in_range` so every pop path linearizes `shard.release` under the bin lock.
    for (recycle_size, take_size, use_second_shard_steal, use_range_take) in [
        (100u64, 100u64, false, false),
        (256u64, 64u64, false, false),
        (100u64, 100u64, true, false),
        (256u64, 64u64, true, false),
        (256u64, 64u64, false, true),
        (256u64, 64u64, true, true),
    ] {
        let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(16, 1024));
        if use_second_shard_steal {
            pool.recycle_on_shard(
                TestResource {
                    id: 1,
                    size: recycle_size,
                },
                0,
            );
            pool.recycle_on_shard(
                TestResource {
                    id: 2,
                    size: recycle_size,
                },
                1,
            );
            // Pop local shard's item first so only a foreign shard holds an item.
            let _local = pool
                .take_at_least_bytes(take_size)
                .expect("local or stolen seed must exist");
        } else {
            pool.recycle(TestResource {
                id: 7,
                size: recycle_size,
            });
        }

        let (take_entered_tx, take_entered_rx) = sync_channel(0);
        let (clear_started_tx, clear_started_rx) = sync_channel(0);
        let (clear_done_tx, clear_done_rx) = sync_channel(0);
        let release = Arc::new(Barrier::new(2));
        let _hook =
            pool.install_take_test_hook(take_entered_tx, clear_started_tx, Arc::clone(&release));

        let take_pool = Arc::clone(&pool);
        let taker = thread::spawn(move || {
            if use_range_take {
                take_pool.take_in_range(take_size, recycle_size)
            } else {
                take_pool.take_at_least_bytes(take_size)
            }
        });
        take_entered_rx
            .recv()
            .expect("take must reach the pop/release boundary");

        let clear_pool = Arc::clone(&pool);
        let clearer = thread::spawn(move || {
            clear_pool.clear();
            clear_done_tx
                .send(())
                .expect("clear completion receiver remains active");
        });
        clear_started_rx
            .recv()
            .expect("clear must enter before waiting on the popped bin");
        assert!(
            clear_done_rx.try_recv().is_err(),
            "clear must not reset counters before take finishes shard.release()"
        );

        release.wait();
        let taken = taker.join().expect("taker worker must not panic");
        assert!(taken.is_some(), "take must return the popped resource");
        clear_done_rx
            .recv()
            .expect("clear must complete after take releases the bin guard");
        clearer.join().expect("clear worker must not panic");
        drop(_hook);

        // If `release()` ran after `clear()` zeroed the counters, `retained_count`
        // and `retained_bytes` would wrap to `usize::MAX` / `u64::MAX - size + 1`
        // and every subsequent `recycle()` into that shard would silently fail.
        for shard_idx in 0..4 {
            pool.recycle_on_shard(
                TestResource {
                    id: 100 + shard_idx,
                    size: recycle_size,
                },
                shard_idx,
            );
        }
        let mut recovered = 0usize;
        while pool.take_at_least_bytes(take_size).is_some() {
            recovered += 1;
        }
        assert_eq!(
            recovered, 4,
            "every shard must remain usable after concurrent take and clear \
             (recycle_size={recycle_size}, take_size={take_size}, steal={use_second_shard_steal}, range={use_range_take})"
        );
    }
}

#[test]
fn test_sharded_resource_pool_clear_serializes_recycle_with_evictions() {
    use std::sync::{Barrier, mpsc::sync_channel};

    let (recycle_entered_tx, recycle_entered_rx) = sync_channel(0);
    let (clear_started_tx, clear_started_rx) = sync_channel(0);
    let (clear_done_tx, clear_done_rx) = sync_channel(0);
    let release = Arc::new(Barrier::new(2));
    let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(16, 1024));
    let _hook = pool.install_test_hook(recycle_entered_tx, clear_started_tx, Arc::clone(&release));

    let recycle_pool = Arc::clone(&pool);
    let recycler = thread::spawn(move || {
        let mut evicted = Vec::new();
        recycle_pool.recycle_with_evictions(TestResource { id: 9, size: 100 }, |item| {
            evicted.push(item.id);
        });
        evicted
    });
    recycle_entered_rx
        .recv()
        .expect("recycle_with_evictions must hit the reservation/insertion hook");

    let clear_pool = Arc::clone(&pool);
    let clearer = thread::spawn(move || {
        clear_pool.clear();
        clear_done_tx
            .send(())
            .expect("clear completion receiver remains active");
    });
    clear_started_rx
        .recv()
        .expect("clear must wait on the locked target bin");
    assert!(clear_done_rx.try_recv().is_err());

    release.wait();
    let evicted = recycler.join().expect("recycler must not panic");
    assert_eq!(evicted, Vec::<usize>::new());
    clear_done_rx.recv().expect("clear must finish");
    clearer.join().expect("clearer must not panic");
    assert!(pool.is_empty());
}

#[test]
fn test_sharded_resource_pool_recycle_with_evictions_retries_after_drain() {
    use std::sync::{Barrier, mpsc::sync_channel};

    let pool = Arc::new(ShardedResourcePool::<TestResource>::from_bytes(1, 1024));
    pool.recycle_on_shard(TestResource { id: 1, size: 1024 }, 0);

    let (failed_tx, failed_rx) = sync_channel(0);
    let release = Arc::new(Barrier::new(2));
    let _hook = pool.install_failed_reservation_hook(failed_tx, Arc::clone(&release));

    let recycle_pool = Arc::clone(&pool);
    let recycler = thread::spawn(move || {
        let mut evicted = Vec::new();
        recycle_pool.recycle_with_evictions(TestResource { id: 2, size: 64 }, |item| {
            evicted.push(item.id);
        });
        evicted
    });

    failed_rx
        .recv()
        .expect("recycle_with_evictions must hit the failed-reservation hook");
    let drained = pool.take_at_least_bytes(1024).expect("seed exists");
    assert_eq!(drained.id, 1);

    release.wait();
    let evicted = recycler.join().expect("recycler must not panic");
    assert_eq!(evicted, Vec::<usize>::new());
    assert_eq!(
        pool.take_at_least_bytes(64).map(|r| r.id),
        Some(2),
        "retried recycle_with_evictions must retain item instead of evicting"
    );
}
