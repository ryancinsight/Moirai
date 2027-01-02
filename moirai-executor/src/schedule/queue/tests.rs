//! Queue behaviour: priority order, steal retry policy, and plane capacities.

#![allow(clippy::unwrap_used, reason = "test scope")]

use core::mem::size_of;
use std::{
    cell::Cell,
    sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
    thread,
};

use super::steal::{STEAL_SPINS_BEFORE_YIELD, steal_after_contention_with};
use super::worker::WorkerQueues;
use crate::schedule::job::ScheduledJob;
use moirai_core::Priority;
use moirai_scheduler::{DequeCapacity, StealResult};

const TEST_INJECTOR_CAPACITY: usize = 8;

#[test]
fn steal_contention_spins_yields_and_preserves_victim_priority() {
    let attempts = Cell::new(0usize);
    let spins = Cell::new(0usize);
    let yields = Cell::new(0usize);
    let retries = 2 * (STEAL_SPINS_BEFORE_YIELD + 1);

    let result = steal_after_contention_with(
        || {
            let attempt = attempts.get();
            attempts.set(attempt + 1);
            if attempt < retries {
                StealResult::Retry
            } else {
                StealResult::Success(7usize)
            }
        },
        || spins.set(spins.get() + 1),
        || yields.set(yields.get() + 1),
    );

    assert_eq!(result, Some(7));
    assert_eq!(attempts.get(), retries + 1);
    assert_eq!(spins.get(), 2 * STEAL_SPINS_BEFORE_YIELD);
    assert_eq!(yields.get(), 2);
}

fn local_capacity(requested: usize) -> DequeCapacity<ScheduledJob> {
    DequeCapacity::try_from(requested).expect("test capacity must be representable")
}

#[test]
fn injector_payload_uses_seventeen_machine_words() {
    type InjectorPayload = (Priority, ScheduledJob);
    let expected_payload_bytes = 17 * size_of::<usize>();

    assert_eq!(size_of::<InjectorPayload>(), expected_payload_bytes);
    assert_eq!(size_of::<Option<InjectorPayload>>(), expected_payload_bytes);
}

#[test]
fn worker_queue_pops_highest_priority_first() {
    let observed = Arc::new(Mutex::new(Vec::new()));
    let (mut owner, queues) = WorkerQueues::new(TEST_INJECTOR_CAPACITY, local_capacity(256));

    for (priority, value) in [(Priority::Low, 1), (Priority::Critical, 2)] {
        let observed = Arc::clone(&observed);
        let () = queues
            .try_push_external(
                priority,
                ScheduledJob::new(move |_| {
                    observed.lock().unwrap().push(value);
                }),
            )
            .map_or((), |_| panic!("test queue has capacity"));
    }

    owner.pop_local().unwrap().execute(0);
    owner.pop_local().unwrap().execute(0);

    assert_eq!(*observed.lock().unwrap(), vec![2, 1]);
    assert_eq!(queues.len(), 0);
}

#[test]
fn injector_uses_configured_capacity() {
    let (_owner, queues) = WorkerQueues::new(TEST_INJECTOR_CAPACITY, local_capacity(256));
    assert_eq!(queues.injector_capacity(), TEST_INJECTOR_CAPACITY);
}

#[test]
fn local_queues_use_the_normalized_initial_capacity() {
    let (_owner, queues) = WorkerQueues::new(TEST_INJECTOR_CAPACITY, local_capacity(17));

    assert_eq!(
        queues.local_queue_capacities()[Priority::default().index()],
        32
    );
}

#[test]
fn only_the_default_priority_plane_carries_the_configured_capacity() {
    // Retained local storage is `priority levels x capacity`, but a
    // consumer that never sets a priority uses one plane. The other three
    // start at the minimum and grow on push, so an unused plane costs
    // 2,048 bytes rather than 16,384 at the 128-slot default.
    let (_owner, queues) = WorkerQueues::new(TEST_INJECTOR_CAPACITY, local_capacity(128));
    let capacities = queues.local_queue_capacities();
    let minimum = DequeCapacity::<ScheduledJob>::minimum().get();

    for (plane, capacity) in capacities.iter().copied().enumerate() {
        if plane == Priority::default().index() {
            assert_eq!(capacity, 128, "default plane keeps the configured capacity");
        } else {
            assert_eq!(capacity, minimum, "plane {plane} starts at the minimum");
        }
    }
    assert!(
        minimum < 128,
        "the minimum must actually be smaller, or this policy saves nothing"
    );
}

#[test]
fn a_non_default_plane_grows_past_its_minimum_initial_capacity() {
    // The saving is only sound because the deque grows on the owner's
    // push. Drive a minimum-capacity plane well past its initial slots
    // through the injector and require every job back.
    let minimum = DequeCapacity::<ScheduledJob>::minimum().get();
    let count = minimum * 4;
    let observed = Arc::new(Mutex::new(Vec::new()));
    let (mut owner, queues) = WorkerQueues::new(count * 2, local_capacity(128));

    for value in 0..count {
        let sink = Arc::clone(&observed);
        let () = queues
            .try_push_external(
                Priority::Critical,
                ScheduledJob::new(move |_| sink.lock().unwrap().push(value)),
            )
            .map_or((), |_| panic!("injector sized for the whole burst"));
    }

    let mut drained = 0;
    while let Some(job) = owner.pop_local() {
        job.execute(0);
        drained += 1;
    }

    assert_eq!(
        drained, count,
        "every job queued past the minimum initial capacity ran"
    );
    let mut values = observed.lock().unwrap().clone();
    values.sort_unstable();
    assert_eq!(values, (0..count).collect::<Vec<_>>());
}

#[test]
fn a_drained_plane_returns_to_its_base_capacity_after_a_burst() {
    let minimum = DequeCapacity::<ScheduledJob>::minimum().get();
    let count = minimum * 16;
    let (mut owner, queues) = WorkerQueues::new(count * 2, local_capacity(128));

    for _ in 0..count {
        let () = queues
            .try_push_external(Priority::Critical, ScheduledJob::new(|_| {}))
            .map_or((), |_| panic!("injector sized for the whole burst"));
    }
    while let Some(job) = owner.pop_local() {
        job.execute(0);
    }
    let critical = Priority::Critical.index();
    assert!(
        queues.local_queue_capacities()[critical] >= count,
        "the burst grew the plane past its base"
    );

    owner.shrink_drained_planes();

    let capacities = queues.local_queue_capacities();
    for (plane, capacity) in capacities.iter().copied().enumerate() {
        let base = if plane == Priority::default().index() {
            128
        } else {
            minimum
        };
        assert_eq!(capacity, base, "plane {plane} returns to its base size");
    }
}

#[test]
fn a_plane_holding_work_keeps_its_grown_capacity() {
    let minimum = DequeCapacity::<ScheduledJob>::minimum().get();
    let count = minimum * 16;
    let (mut owner, queues) = WorkerQueues::new(count * 2, local_capacity(128));

    for _ in 0..count {
        let () = queues
            .try_push_external(Priority::Critical, ScheduledJob::new(|_| {}))
            .map_or((), |_| panic!("injector sized for the whole burst"));
    }
    // One pop moves the whole injector burst onto the plane and runs one job.
    owner.pop_local().expect("burst is queued").execute(0);
    let grown = queues.local_queue_capacities()[Priority::Critical.index()];
    assert!(grown > minimum);

    owner.shrink_drained_planes();

    assert_eq!(
        queues.local_queue_capacities()[Priority::Critical.index()],
        grown
    );
    let mut remaining = 0;
    while let Some(job) = owner.pop_local() {
        job.execute(0);
        remaining += 1;
    }
    assert_eq!(remaining, count - 1, "no queued job was lost by the shrink");
}

#[test]
fn injector_round_trips_through_external_push() {
    // The reduced-capacity injector still enqueues and drains: an external
    // push lands in the injector and pops out via pop_local's drain path.
    let observed = Arc::new(Mutex::new(Vec::new()));
    let (mut owner, queues) = WorkerQueues::new(TEST_INJECTOR_CAPACITY, local_capacity(256));

    for (priority, value) in [(Priority::Normal, 7), (Priority::Critical, 9)] {
        let observed = Arc::clone(&observed);
        let () = queues
            .try_push_external(
                priority,
                ScheduledJob::new(move |_| {
                    observed.lock().unwrap().push(value);
                }),
            )
            .map_or((), |_| panic!("test queue has capacity"));
    }

    // Critical drains ahead of Normal once moved into the local queues.
    owner.pop_local().unwrap().execute(0);
    owner.pop_local().unwrap().execute(0);

    assert_eq!(*observed.lock().unwrap(), vec![9, 7]);
    assert_eq!(queues.len(), 0);
}

#[test]
fn full_injector_returns_and_drops_rejected_job_once() {
    let (_owner, queues) = WorkerQueues::new(TEST_INJECTOR_CAPACITY, local_capacity(256));
    for _ in 0..TEST_INJECTOR_CAPACITY {
        let () = queues
            .try_push_external(Priority::Normal, ScheduledJob::new(|_| {}))
            .map_or((), |_| panic!("capacity-sized admission must succeed"));
    }

    let capture = Arc::new(());
    let rejected_capture = Arc::clone(&capture);
    let rejected = queues
        .try_push_external(
            Priority::Normal,
            ScheduledJob::new(move |_| drop(rejected_capture)),
        )
        .expect("one job beyond capacity must be rejected");

    assert_eq!(queues.len(), TEST_INJECTOR_CAPACITY);
    assert_eq!(Arc::strong_count(&capture), 2);
    drop(rejected);
    assert_eq!(Arc::strong_count(&capture), 1);
}

/// Mixed single-item and batched thieves must consume the injector exactly once.
///
/// `WorkerQueues::steal_batch` removes several target items before publishing
/// its deferred target-length decrement, then moves all but one into the
/// thief's private queues. A concurrent `steal_one` therefore exercises both
/// consumers against the same target and the target's advisory `len` update.
/// The producer starts with the thieves and publishes the remainder while they
/// are stealing, so the test also covers the MPMC injector admission path.
#[test]
fn mixed_batch_and_single_steals_execute_every_job_once() {
    const ITEMS: usize = 128;
    const THIEVES: usize = 4;
    const ROUNDS: usize = 16;
    const MAX_IDLE_ROUNDS: usize = ITEMS * 64;
    const INITIAL_ITEMS: usize = ITEMS / 4;

    for _ in 0..ROUNDS {
        let marks = Arc::new((0..ITEMS).map(|_| AtomicU8::new(0)).collect::<Vec<_>>());
        let completed = Arc::new(AtomicUsize::new(0));
        let duplicates = Arc::new(AtomicUsize::new(0));
        let (_target_owner, target) = WorkerQueues::new(ITEMS * 2, local_capacity(16));

        for id in 0..INITIAL_ITEMS {
            let marks = Arc::clone(&marks);
            let completed = Arc::clone(&completed);
            let duplicates = Arc::clone(&duplicates);
            let () = target
                .try_push_external(
                    Priority::Normal,
                    ScheduledJob::new(move |_| {
                        let previous = marks[id].fetch_add(1, Ordering::Relaxed);
                        if previous != 0 {
                            duplicates.fetch_add(1, Ordering::Relaxed);
                        }
                        completed.fetch_add(1, Ordering::Relaxed);
                    }),
                )
                .map_or((), |_| {
                    panic!("test injector must admit the prepared workload")
                });
        }

        let start = Arc::new(Barrier::new(THIEVES + 1));
        let producer_done = Arc::new(AtomicU8::new(0));
        let mut handles = Vec::with_capacity(THIEVES);

        let producer_target = Arc::clone(&target);
        let producer_start = Arc::clone(&start);
        let producer_marks = Arc::clone(&marks);
        let producer_completed = Arc::clone(&completed);
        let producer_duplicates = Arc::clone(&duplicates);
        let producer_done_flag = Arc::clone(&producer_done);
        let producer = thread::spawn(move || {
            producer_start.wait();
            for id in INITIAL_ITEMS..ITEMS {
                let marks = Arc::clone(&producer_marks);
                let completed = Arc::clone(&producer_completed);
                let duplicates = Arc::clone(&producer_duplicates);
                let () = producer_target
                    .try_push_external(
                        Priority::Normal,
                        ScheduledJob::new(move |_| {
                            let previous = marks[id].fetch_add(1, Ordering::Relaxed);
                            if previous != 0 {
                                duplicates.fetch_add(1, Ordering::Relaxed);
                            }
                            completed.fetch_add(1, Ordering::Relaxed);
                        }),
                    )
                    .map_or((), |_| {
                        panic!("test injector must admit the producer workload")
                    });
                thread::yield_now();
            }
            producer_done_flag.store(1, Ordering::Release);
        });

        for thief_id in 0..THIEVES {
            let target = Arc::clone(&target);
            let start = Arc::clone(&start);
            let completed = Arc::clone(&completed);
            let producer_done = Arc::clone(&producer_done);
            handles.push(thread::spawn(move || {
                let (mut owner, _) = WorkerQueues::new(ITEMS * 2, local_capacity(16));
                start.wait();
                let mut idle_rounds = 0;

                loop {
                    let mut progressed = false;

                    while let Some(job) = owner.pop_local() {
                        assert!(job.execute(thief_id));
                        progressed = true;
                    }

                    if completed.load(Ordering::Relaxed) >= ITEMS
                        && producer_done.load(Ordering::Acquire) != 0
                    {
                        break;
                    }

                    if thief_id < 2 {
                        if let Some(job) = owner.steal_batch(&target) {
                            assert!(job.execute(thief_id));
                            progressed = true;
                        }
                    } else if let Some(job) = target.steal_one() {
                        assert!(job.execute(thief_id));
                        progressed = true;
                    }

                    if progressed {
                        idle_rounds = 0;
                    } else {
                        idle_rounds += 1;
                        if producer_done.load(Ordering::Acquire) != 0
                            && idle_rounds >= MAX_IDLE_ROUNDS
                        {
                            break;
                        }
                        thread::yield_now();
                    }
                }
            }));
        }

        producer.join().expect("queue producer must terminate");
        for handle in handles {
            handle.join().expect("queue thief must terminate");
        }

        assert_eq!(completed.load(Ordering::Relaxed), ITEMS);
        assert_eq!(duplicates.load(Ordering::Relaxed), 0);
        for mark in marks.iter() {
            assert_eq!(mark.load(Ordering::Relaxed), 1);
        }
        assert_eq!(target.len(), 0);
    }
}

#[test]
fn active_priority_plane_mask_tracks_populated_planes_and_clears_on_drain() {
    let (mut owner, shared) = WorkerQueues::new(16, local_capacity(16));
    assert_eq!(shared.local_active_planes(), 0);

    // Push Low, Normal, Critical into injector; first pop_local returns Critical
    // and spills Low + Normal onto their local planes.
    let order = Arc::new(std::sync::Mutex::new(Vec::new()));
    let make_job = |tag: &'static str| {
        let order = Arc::clone(&order);
        ScheduledJob::new(move |_| {
            order.lock().expect("order lock").push(tag);
        })
    };
    assert!(
        shared
            .try_push_external(Priority::Low, make_job("low"))
            .is_none()
    );
    assert!(
        shared
            .try_push_external(Priority::Normal, make_job("normal"))
            .is_none()
    );
    assert!(
        shared
            .try_push_external(Priority::Critical, make_job("critical"))
            .is_none()
    );

    // Before drain, no local planes are active yet (jobs are in injector).
    assert_eq!(shared.local_active_planes(), 0);
    owner.pop_local().expect("critical job").execute(0);
    let expected_mask = (1u8 << Priority::Low.index()) | (1u8 << Priority::Normal.index());
    assert_eq!(shared.local_active_planes(), expected_mask);

    // Next pop_local takes Normal, then Low. After draining Normal and moving
    // down to Low, Normal's active bit must be cleared.
    owner.pop_local().expect("normal job").execute(0);
    owner.pop_local().expect("low job").execute(0);
    assert_eq!(
        shared.local_active_planes() & (1u8 << Priority::Normal.index()),
        0
    );
    assert!(owner.pop_local().is_none());
    assert_eq!(
        *order.lock().expect("order lock"),
        vec!["critical", "normal", "low"]
    );
}

#[test]
fn owner_pop_and_concurrent_thieves_never_strand_jobs_in_local_planes() {
    const ITEMS: usize = 256;
    const THIEVES: usize = 4;
    const ROUNDS: usize = 24;

    for _ in 0..ROUNDS {
        let completed = Arc::new(AtomicUsize::new(0));
        let (mut target_owner, target) = WorkerQueues::new(ITEMS * 2, local_capacity(32));

        // Seed the injector so the owner spills items into its local priority
        // planes on the very first `pop_local`, then contends with thieves on
        // the same Chase-Lev deques.
        for i in 0..ITEMS {
            let completed = Arc::clone(&completed);
            let priority = if i % 8 == 0 {
                Priority::High
            } else {
                Priority::Normal
            };
            assert!(
                target
                    .try_push_external(
                        priority,
                        ScheduledJob::new(move |_| {
                            completed.fetch_add(1, Ordering::Relaxed);
                        }),
                    )
                    .is_none()
            );
        }

        let start = Arc::new(Barrier::new(THIEVES + 1));
        let mut handles = Vec::with_capacity(THIEVES);
        for thief_id in 0..THIEVES {
            let target = Arc::clone(&target);
            let start = Arc::clone(&start);
            let completed = Arc::clone(&completed);
            handles.push(thread::spawn(move || {
                let (mut thief_owner, _) = WorkerQueues::new(ITEMS * 2, local_capacity(32));
                start.wait();
                while completed.load(Ordering::Relaxed) < ITEMS {
                    if let Some(job) = thief_owner.pop_local() {
                        assert!(job.execute(thief_id + 1));
                        continue;
                    }
                    let stolen = if thief_id % 2 == 0 {
                        thief_owner.steal_batch(&target)
                    } else {
                        target.steal_one()
                    };
                    if let Some(job) = stolen {
                        assert!(job.execute(thief_id + 1));
                    } else {
                        thread::yield_now();
                    }
                }
            }));
        }

        start.wait();
        while completed.load(Ordering::Relaxed) < ITEMS {
            if let Some(job) = target_owner.pop_local() {
                assert!(job.execute(0));
            } else {
                thread::yield_now();
            }
        }
        for handle in handles {
            handle.join().expect("thief must terminate");
        }
        assert_eq!(completed.load(Ordering::Relaxed), ITEMS);
        assert_eq!(target.len(), 0);
        // Drain one final time at quiescence so active_planes reflects empty state.
        assert!(target_owner.pop_local().is_none());
    }
}

#[test]
fn try_push_external_full_injector_rolls_back_len() {
    let (mut owner, queues) = WorkerQueues::new(4, local_capacity(16));
    let cap = queues.injector_capacity();
    for _ in 0..cap {
        assert!(
            queues
                .try_push_external(Priority::Normal, ScheduledJob::new(|_| {}))
                .is_none()
        );
    }
    assert_eq!(queues.len(), cap);
    // Repeated rejected pushes must roll back `len` cleanly without drift.
    for _ in 0..8 {
        assert!(
            queues
                .try_push_external(Priority::Normal, ScheduledJob::new(|_| {}))
                .is_some()
        );
        assert_eq!(queues.len(), cap);
    }
    let mut drained = 0usize;
    while let Some(job) = owner.pop_local() {
        job.execute(0);
        drained += 1;
    }
    assert_eq!(drained, cap);
    assert_eq!(queues.len(), 0);
}

#[test]
fn try_push_external_concurrent_never_underflows_len() {
    const TOTAL_ITEMS: usize = 2_000;
    let (mut owner, queues) = WorkerQueues::new(16, local_capacity(32));
    let completed = Arc::new(AtomicUsize::new(0));
    let done_pushing = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let start = Arc::new(Barrier::new(3));

    let producer = {
        let queues = Arc::clone(&queues);
        let completed = Arc::clone(&completed);
        let done_pushing = Arc::clone(&done_pushing);
        let start = Arc::clone(&start);
        thread::spawn(move || {
            start.wait();
            let mut pushed = 0usize;
            while pushed < TOTAL_ITEMS {
                let completed = Arc::clone(&completed);
                let job = ScheduledJob::new(move |_| {
                    completed.fetch_add(1, Ordering::Relaxed);
                });
                if queues.try_push_external(Priority::Normal, job).is_none() {
                    pushed += 1;
                } else {
                    thread::yield_now();
                }
                let observed = queues.len();
                assert!(
                    observed <= TOTAL_ITEMS,
                    "len wrapped or drifted above total items: {observed}"
                );
            }
            done_pushing.store(true, Ordering::Release);
        })
    };

    let thief = {
        let queues = Arc::clone(&queues);
        let done_pushing = Arc::clone(&done_pushing);
        let start = Arc::clone(&start);
        thread::spawn(move || {
            start.wait();
            loop {
                let observed = queues.len();
                assert!(
                    observed <= TOTAL_ITEMS,
                    "thief observed wrapped len: {observed}"
                );
                if let Some(job) = queues.steal_one() {
                    job.execute(1);
                } else if done_pushing.load(Ordering::Acquire) && queues.is_empty() {
                    break;
                } else {
                    thread::yield_now();
                }
            }
        })
    };

    start.wait();
    loop {
        let observed = queues.len();
        assert!(
            observed <= TOTAL_ITEMS,
            "owner observed wrapped len: {observed}"
        );
        if let Some(job) = owner.pop_local() {
            job.execute(0);
        } else if done_pushing.load(Ordering::Acquire) && queues.is_empty() {
            break;
        } else {
            thread::yield_now();
        }
    }

    producer.join().expect("producer finished");
    thief.join().expect("thief finished");
    while let Some(job) = owner.pop_local() {
        job.execute(0);
    }
    assert_eq!(completed.load(Ordering::Relaxed), TOTAL_ITEMS);
    assert_eq!(queues.len(), 0);
}
