//! A shut-down executor must not lose data-parallel work.
//!
//! Before the dispatch bridge, every operator unwrapped the executor's refusal
//! with `expect`, so a call that raced process teardown panicked instead of
//! finishing. These tests drive the bridge against a local executor that has
//! already shut down, which makes every fan-out take the refusal arm.

use std::sync::atomic::{AtomicUsize, Ordering};

use moirai_core::error::{ExecutorError, TaskError};
use moirai_core::executor::ExecutorConfig;
use moirai_executor::{HybridExecutor, SyncTask};

use super::{indexed_on, map_reduce_on};
use crate::ops::scope::scope_on;
use crate::{Parallel, try_for_each_with, try_map_reduce_with};

fn shut_down_executor() -> HybridExecutor {
    let mut executor = HybridExecutor::new(ExecutorConfig {
        worker_threads: 2,
        ..ExecutorConfig::default()
    })
    .expect("build a local executor");
    executor.shutdown().expect("shut the local executor down");
    assert_eq!(
        executor.for_each_indexed::<SyncTask, _>(4, |_| {}),
        Err(ExecutorError::ShuttingDown),
        "precondition: the executor must refuse fan-out, or the tests below never \
         reach the fallback"
    );
    executor
}

#[test]
fn refused_fan_out_visits_every_index_once_on_the_caller() {
    let executor = shut_down_executor();
    let visits: Vec<AtomicUsize> = (0..1_000).map(|_| AtomicUsize::new(0)).collect();
    let caller = std::thread::current().id();

    indexed_on(&executor, visits.len(), |index| {
        assert_eq!(std::thread::current().id(), caller);
        visits[index].fetch_add(1, Ordering::Relaxed);
    })
    .expect("a refused fan-out runs on the caller");

    assert!(visits.iter().all(|seen| seen.load(Ordering::Relaxed) == 1));
}

#[test]
fn refused_fan_out_reports_a_panic_as_the_scheduler_does() {
    let executor = shut_down_executor();
    let result = indexed_on(&executor, 8, |index| assert_ne!(index, 5, "task failed"));
    assert_eq!(result, Err(ExecutorError::SpawnFailed(TaskError::Panicked)));
}

#[test]
fn refused_reduction_folds_every_index_on_the_caller() {
    let executor = shut_down_executor();
    let sum = map_reduce_on(&executor, 1_000, 0_u64, |index| index as u64, |a, b| a + b)
        .expect("a refused reduction runs on the caller");
    assert_eq!(sum, 999 * 1_000 / 2);
}

#[test]
fn refused_reduction_keeps_a_non_trivial_identity() {
    let executor = shut_down_executor();
    // The executor consumes the identity it refuses; the fallback seeds from
    // its own copy, so an identity with content survives the refusal.
    let joined = map_reduce_on(
        &executor,
        3,
        String::from(">"),
        |index| index.to_string(),
        |mut a, b| {
            a.push_str(&b);
            a
        },
    )
    .expect("a refused reduction runs on the caller");
    assert_eq!(joined, ">012");
}

#[test]
fn refused_scope_runs_the_body_and_every_task_on_the_caller() {
    let executor = shut_down_executor();
    let ran = AtomicUsize::new(0);

    let answer = scope_on(&executor, |scope| {
        for _ in 0..16 {
            scope.spawn(|| {
                ran.fetch_add(1, Ordering::Relaxed);
            });
        }
        42
    })
    .expect("a refused scope runs on the caller");

    assert_eq!(answer, 42);
    assert_eq!(ran.load(Ordering::Relaxed), 16);
}

#[test]
fn refused_scope_runs_the_tasks_after_a_panic_and_reports_it() {
    let executor = shut_down_executor();
    let ran = AtomicUsize::new(0);

    let result = scope_on(&executor, |scope| {
        scope.spawn(|| panic!("task failed"));
        scope.spawn(|| {
            ran.fetch_add(1, Ordering::Relaxed);
        });
    });

    assert_eq!(result, Err(ExecutorError::SpawnFailed(TaskError::Panicked)));
    assert_eq!(ran.load(Ordering::Relaxed), 1, "a later task still runs");
}

#[test]
fn fallible_operators_report_a_scheduled_panic() {
    let data: Vec<u32> = (0..4_096).collect();
    assert_eq!(
        try_for_each_with::<Parallel, _, _>(&data, |&value| assert_ne!(value, 4_000)),
        Err(ExecutorError::SpawnFailed(TaskError::Panicked))
    );
    assert_eq!(
        try_map_reduce_with::<Parallel, _, _, _, _>(
            &data,
            0_u64,
            |&value| u64::from(value),
            |a, b| a + b
        ),
        Ok(4_095 * 4_096 / 2)
    );
}

#[test]
#[should_panic(expected = "moirai global executor: for_each_with")]
fn panicking_operators_name_themselves() {
    let data: Vec<u32> = (0..4_096).collect();
    crate::for_each_with::<Parallel, _, _>(&data, |&value| assert_ne!(value, 4_000));
}

#[test]
fn refused_scope_runs_tasks_after_the_body_as_a_scheduled_scope_does() {
    let executor = shut_down_executor();
    let body_done = std::sync::atomic::AtomicBool::new(false);

    scope_on(&executor, |scope| {
        scope.spawn(|| {
            assert!(
                body_done.load(Ordering::Relaxed),
                "task ran before the body finished"
            )
        });
        body_done.store(true, Ordering::Relaxed);
    })
    .expect("a refused scope runs on the caller");
}

#[test]
fn refused_scope_runs_its_tasks_before_propagating_a_body_panic() {
    let executor = shut_down_executor();
    let ran = AtomicUsize::new(0);

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = scope_on(&executor, |scope| {
            scope.spawn(|| {
                ran.fetch_add(1, Ordering::Relaxed);
            });
            panic!("body failed");
        });
    }));

    assert!(unwound.is_err(), "the body's panic propagates");
    assert_eq!(ran.load(Ordering::Relaxed), 1, "the spawned task still ran");
}

fn live_executor() -> HybridExecutor {
    HybridExecutor::new(ExecutorConfig {
        worker_threads: 2,
        ..ExecutorConfig::default()
    })
    .expect("build a local executor")
}

#[test]
fn scheduled_scope_reports_a_task_panic_after_running_the_body_once() {
    let executor = live_executor();
    let bodies = AtomicUsize::new(0);
    let tasks = AtomicUsize::new(0);

    let result = scope_on(&executor, |scope| {
        bodies.fetch_add(1, Ordering::Relaxed);
        scope.spawn(|| panic!("task failed"));
        scope.spawn(|| {
            tasks.fetch_add(1, Ordering::Relaxed);
        });
    });

    assert_eq!(result, Err(ExecutorError::SpawnFailed(TaskError::Panicked)));
    assert_eq!(
        bodies.load(Ordering::Relaxed),
        1,
        "the body ran exactly once"
    );
    assert_eq!(tasks.load(Ordering::Relaxed), 1, "the other task still ran");
}

#[test]
fn scheduled_scope_propagates_a_body_panic_without_the_caller_fallback() {
    let executor = live_executor();
    let bodies = AtomicUsize::new(0);
    let tasks = AtomicUsize::new(0);

    let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = scope_on(&executor, |scope| {
            bodies.fetch_add(1, Ordering::Relaxed);
            scope.spawn(|| {
                tasks.fetch_add(1, Ordering::Relaxed);
            });
            panic!("body failed");
        });
    }));

    assert!(unwound.is_err(), "the body's panic propagates");
    assert_eq!(bodies.load(Ordering::Relaxed), 1, "the body was not rerun");
    assert_eq!(
        tasks.load(Ordering::Relaxed),
        1,
        "the spawned task still ran"
    );
}
