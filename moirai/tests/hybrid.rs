//! Hybrid execution: parallel data-parallel work and async tasks composing on
//! the **one** unified scheduler (`moirai::global()` wraps the same executor
//! that `moirai-parallel` schedules on), within a single process.

#![cfg(all(feature = "parallel", feature = "async"))]

use moirai::ParallelSlice;

async fn identity_async(x: u64) -> u64 {
    x
}

/// A parallel worker drives async work on the same runtime — "asynchronous
/// threads within a parallel process".
#[test]
fn parallel_workers_drive_async_on_unified_runtime() {
    let data: Vec<u64> = (0..8_192).collect(); // above the adaptive threshold => parallel
    let out = data.par().map_collect(|&x| {
        // async work, driven on the shared unified scheduler from inside the
        // parallel worker task
        moirai::global().block_on(async move { identity_async(x).await.wrapping_mul(2) })
    });
    let expected: Vec<u64> = data.iter().map(|&x| x.wrapping_mul(2)).collect();
    assert_eq!(out, expected);
}

/// The other direction: an async context launches parallel compute on the same
/// runtime and gets the result back.
#[test]
fn async_context_runs_parallel_compute_on_same_runtime() {
    let total = moirai::global().block_on(async {
        let data: Vec<u64> = (0..100_000).collect();
        data.par().map_reduce(0u64, |&x| x, |a, b| a + b)
    });
    assert_eq!(total, (0..100_000u64).sum::<u64>());
}

#[test]
fn one_worker_awaits_its_child() {
    let runtime = moirai::Moirai::builder()
        .worker_threads(1)
        .build()
        .expect("test runtime builds");
    let parent_runtime = runtime.clone();
    let parent = runtime.spawn_async(async move {
        let child = parent_runtime.spawn_async(async { 37_usize });
        child.await
    });
    assert_eq!(runtime.block_on(parent), Some(Ok(Some(Ok(37)))));
    runtime.shutdown();
}

/// A child that panics surfaces as the typed task error to the parent that
/// awaits it, and the parent keeps running.
#[test]
fn awaited_child_panic_surfaces_as_task_error() {
    let runtime = moirai::Moirai::builder()
        .worker_threads(1)
        .build()
        .expect("test runtime builds");
    let parent_runtime = runtime.clone();
    let parent = runtime.spawn_async(async move {
        let child = parent_runtime.spawn_async(async {
            panic!("child task failure");
            #[allow(unreachable_code)]
            0_usize
        });
        child.await
    });
    assert_eq!(
        runtime.block_on(parent),
        Some(Ok(Some(Err(moirai::TaskError::Panicked))))
    );
    runtime.shutdown();
}

/// Dropping a child handle detaches it: the child still runs to completion.
#[test]
fn dropped_child_handle_detaches_without_cancelling() {
    let runtime = moirai::Moirai::builder()
        .worker_threads(1)
        .build()
        .expect("test runtime builds");
    let (ran_tx, ran_rx) = std::sync::mpsc::channel();
    let child = runtime.spawn_async(async move {
        ran_tx.send(3_usize).expect("invariant: the test receives");
        3_usize
    });
    drop(child);
    assert_eq!(
        ran_rx.recv_timeout(std::time::Duration::from_secs(10)),
        Ok(3),
        "a detached child still runs"
    );
    runtime.shutdown();
}
