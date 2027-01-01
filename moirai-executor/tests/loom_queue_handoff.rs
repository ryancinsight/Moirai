//! loom model of the injector handoff between single and batched thieves.
//!
//! `WorkerQueues::steal_one` and `WorkerQueueOwner::steal_batch` both claim
//! jobs from the target injector. The batch path claims its first job, drains
//! more jobs into the thief's private queues, and only then decrements the
//! target's advisory `len` by the whole batch. A single thief can therefore
//! observe the target between the first dequeue and that deferred decrement.
//!
//! This model keeps the production operation boundaries and orderings while
//! replacing the unsafe bounded MPMC storage with a mutex-backed linearizable
//! injector. The storage abstraction is deliberately narrower than the
//! production queue: the property under test is the interaction between a
//! successful claim and the deferred `len` update. Each model run asserts that
//! every published job is claimed exactly once and that the advisory count
//! returns to zero. The production queue's slot protocol is covered separately
//! by its own queue tests; this model does not claim to prove that storage.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo nextest run --locked -p moirai-executor
//! --test loom_queue_handoff --release`

#![cfg(loom)]
#![allow(
    clippy::unwrap_used,
    reason = "loom model lock and thread failures are test assertions"
)]

use std::collections::VecDeque;

use loom::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use loom::sync::{Arc, Mutex};
use loom::thread;

const JOBS: usize = 3;
const BATCH_LIMIT: usize = 2;

/// Linearizable injector abstraction used by this ordering model.
struct Injector {
    jobs: Mutex<VecDeque<usize>>,
    queued: AtomicUsize,
    marks: [AtomicU8; JOBS],
}

impl Injector {
    fn new() -> Self {
        Self {
            jobs: Mutex::new((0..JOBS).collect()),
            queued: AtomicUsize::new(JOBS),
            marks: std::array::from_fn(|_| AtomicU8::new(0)),
        }
    }

    /// Mirrors the successful `try_dequeue` claim; the queue lock only stands
    /// in for the production MPMC queue's linearization point.
    fn try_dequeue(&self) -> Option<usize> {
        self.jobs.lock().unwrap().pop_front()
    }

    /// Record a claim before the consumer's deferred accounting update.
    fn record_claim(&self, id: usize) {
        let previous = self.marks[id].fetch_add(1, Ordering::Relaxed);
        assert_eq!(previous, 0, "job claimed more than once: {id}");
    }

    fn queued(&self) -> usize {
        self.queued.load(Ordering::Relaxed)
    }
}

/// Single-item thief, matching `WorkerQueues::steal_one`'s injector path.
fn steal_one(injector: &Injector) {
    if injector.queued.load(Ordering::Relaxed) == 0 {
        return;
    }

    if let Some(id) = injector.try_dequeue() {
        injector.record_claim(id);
        // The decrement follows the successful dequeue, as in production.
        injector.queued.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Batched thief, matching `WorkerQueueOwner::steal_batch`'s injector path.
fn steal_batch(injector: &Injector) {
    if injector.queued.load(Ordering::Relaxed) == 0 {
        return;
    }

    let Some(first) = injector.try_dequeue() else {
        return;
    };
    injector.record_claim(first);

    let mut retained = 0;
    while retained < BATCH_LIMIT - 1 {
        let Some(id) = injector.try_dequeue() else {
            break;
        };
        injector.record_claim(id);
        retained += 1;
        // The real implementation pushes this job into the thief's private
        // local queue. It remains claimed, while target accounting is deferred.
    }

    // Keep the handoff window explicit: another consumer may claim a job before
    // this deferred decrement, exactly as it may between production dequeues.
    thread::yield_now();
    injector.queued.fetch_sub(retained + 1, Ordering::Relaxed);
}

#[test]
fn mixed_single_and_batch_handoff_conserves_jobs() {
    loom::model(|| {
        let injector = Arc::new(Injector::new());

        let batch_injector = Arc::clone(&injector);
        let batch = thread::spawn(move || steal_batch(&batch_injector));

        let single_injector = Arc::clone(&injector);
        let single = thread::spawn(move || steal_one(&single_injector));

        batch.join().unwrap();
        single.join().unwrap();

        for (id, mark) in injector.marks.iter().enumerate() {
            assert_eq!(
                mark.load(Ordering::Relaxed),
                1,
                "published job was not claimed exactly once: {id}"
            );
        }
        assert_eq!(injector.queued(), 0, "deferred accounting must settle");
        assert!(injector.jobs.lock().unwrap().is_empty());
    });
}

/// Models `WorkerQueueOwner::pop_local` + `local_active_planes` against a
/// concurrent thief using the production `ChaseLevDeque` (loom-instrumented).
///
/// Mirrors the exact `clear_active_plane` guard in `worker.rs`: when `pop()`
/// returns `None`, the owner clears its active-plane bit only when
/// `deque.is_empty()` is true. Every published job must be claimed exactly
/// once and never stranded behind a cleared active-plane mask.
#[test]
fn active_plane_mask_and_chase_lev_pop_never_strand_jobs() {
    use moirai_scheduler::{ChaseLevDeque, DequeCapacity, StealResult};

    loom::model(|| {
        const PLANE_BIT: u8 = 1u8 << 1;
        let mut deque = ChaseLevDeque::<usize>::new(DequeCapacity::minimum());
        let stealer = deque.stealer();
        let shared_active = Arc::new(AtomicU8::new(0));
        let marks: Arc<[AtomicU8; 2]> = Arc::new([AtomicU8::new(0), AtomicU8::new(0)]);

        // Owner seeds 2 jobs and publishes the active-plane bit (`Release`).
        deque.push(0);
        let mut local_active = PLANE_BIT;
        shared_active.store(local_active, Ordering::Release);
        deque.push(1);

        let thief_active = Arc::clone(&shared_active);
        let thief_marks = Arc::clone(&marks);
        let thief = thread::spawn(move || {
            if (thief_active.load(Ordering::Acquire) & PLANE_BIT) != 0 {
                if let StealResult::Success(id) = stealer.steal() {
                    let prev = thief_marks[id].fetch_add(1, Ordering::Relaxed);
                    assert_eq!(prev, 0, "job {id} stolen twice");
                }
            }
        });

        // Owner drains using the exact `active_planes` + `is_empty()` guard.
        for _ in 0..3 {
            if (local_active & PLANE_BIT) != 0 {
                if let Some(id) = deque.pop() {
                    let prev = marks[id].fetch_add(1, Ordering::Relaxed);
                    assert_eq!(prev, 0, "job {id} popped twice");
                } else if deque.is_empty() {
                    local_active &= !PLANE_BIT;
                    shared_active.store(local_active, Ordering::Release);
                }
            }
        }

        thief.join().unwrap();

        // Quiescent sweep via `local_active` alone: if a job remained while the
        // owner erroneously cleared its bit, this loop cannot see it and the
        // conservation assertion below fails.
        while (local_active & PLANE_BIT) != 0 {
            if let Some(id) = deque.pop() {
                let prev = marks[id].fetch_add(1, Ordering::Relaxed);
                assert_eq!(prev, 0, "job {id} popped twice in quiescent sweep");
            } else if deque.is_empty() {
                local_active &= !PLANE_BIT;
                shared_active.store(local_active, Ordering::Release);
            }
        }

        for (id, mark) in marks.iter().enumerate() {
            assert_eq!(
                mark.load(Ordering::Relaxed),
                1,
                "job {id} was stranded or duplicated"
            );
        }
        assert_eq!(shared_active.load(Ordering::Acquire), 0);
    });
}

/// Models `WorkerQueueOwner::steal_batch`'s credit-before-publish ordering on
/// `self.shared.len` + `self.shared.local_active_planes`.
///
/// The thief credits `len` BEFORE pushing stolen jobs and setting
/// `local_active_planes`, so a second thief stealing from the first thief's
/// newly active plane can never underflow `len` past zero.
#[test]
fn steal_batch_credit_before_publish_never_underflows_len() {
    use moirai_scheduler::{ChaseLevDeque, DequeCapacity, StealResult};

    loom::model(|| {
        const PLANE_BIT: u8 = 1u8 << 1;
        let mut owner_deque = ChaseLevDeque::<usize>::new(DequeCapacity::minimum());
        let stealer = owner_deque.stealer();
        // Start with len = 1 (representing one pre-existing injector job).
        let len = Arc::new(AtomicUsize::new(1));
        let active_planes = Arc::new(AtomicU8::new(0));

        let thief_len = Arc::clone(&len);
        let thief_active = Arc::clone(&active_planes);
        let thief = thread::spawn(move || {
            let observed = thief_len.load(Ordering::Relaxed);
            assert!(
                observed <= 3,
                "len underflowed or exceeded bound before steal: {observed}"
            );
            if observed == 0 {
                return 0usize;
            }
            if (thief_active.load(Ordering::Acquire) & PLANE_BIT) != 0 {
                if let StealResult::Success(_id) = stealer.steal() {
                    let prev = thief_len.fetch_sub(1, Ordering::Relaxed);
                    assert!(prev >= 1, "steal_one underflowed len from {prev}");
                    return 1;
                }
            }
            0
        });

        // Credit BEFORE publishing to deque + active_planes.
        len.fetch_add(2, Ordering::Relaxed);
        owner_deque.push(10);
        active_planes.store(PLANE_BIT, Ordering::Release);
        owner_deque.push(11);

        let stolen = thief.join().unwrap();
        let mut popped = 0;
        while owner_deque.pop().is_some() {
            let prev = len.fetch_sub(1, Ordering::Relaxed);
            assert!(prev >= 1, "owner pop underflowed len from {prev}");
            popped += 1;
        }
        assert_eq!(stolen + popped, 2);
        assert_eq!(len.load(Ordering::Relaxed), 1);
    });
}
