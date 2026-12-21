//! Spawn work-stealing tasks and collect results.
//!
//! [`Moirai`] is a hybrid async+parallel runtime built on a work-stealing
//! scheduler.  This example creates a runtime, spawns independent compute
//! tasks, and demonstrates that results arrive in any order because the
//! work-stealing scheduler assigns tasks to idle workers dynamically.  It then
//! awaits a handle from async code and cancels a parked async task.

extern crate moirai;

use moirai::prelude::TaskManager;
use moirai::{Moirai, Priority, TaskError};

fn main() {
    let runtime = Moirai::new().expect("failed to create Moirai runtime");

    // Spawn three independent compute tasks.  The scheduler may run them on
    // any available worker thread.
    let h1 = runtime.spawn_fn(|| (0_u64..1_000).sum::<u64>());
    let h2 = runtime.spawn_fn(|| (0_u64..1_000).map(|n| n * n).sum::<u64>());
    let h3 = runtime.spawn_fn(|| (1_u64..=10).product::<u64>());

    let sum = h1.join().expect("join").expect("task");
    let sumsq = h2.join().expect("join").expect("task");
    let fact = h3.join().expect("join").expect("task");

    println!("sum(0..1000)    = {sum}"); // 499500
    println!("sumsq(0..1000)  = {sumsq}"); // 332833500
    println!("10!             = {fact}"); // 3628800

    assert_eq!(sum, 499_500);
    assert_eq!(sumsq, 332_833_500);
    assert_eq!(fact, 3_628_800);

    // Priority hint: high-priority tasks are scheduled before normal tasks
    // when the ready queue is non-empty.
    let high = runtime.spawn_fn_with_priority(|| 1_u32, Priority::High);
    let low = runtime.spawn_fn_with_priority(|| 0_u32, Priority::Low);

    let h = high.join().expect("join").expect("task");
    let l = low.join().expect("join").expect("task");
    println!("high={h}, low={l}");
    assert_eq!(h, 1);
    assert_eq!(l, 0);

    // A `TaskHandle` is also a future.  Awaiting it yields the same
    // `Option<Result<T, TaskError>>` that `join` returns; inside an async
    // task it suspends the parent instead of blocking its worker.
    let awaited = runtime.block_on(async {
        let child = runtime.spawn_async(async { 6_u64 * 7 });
        child.await
    });
    println!("awaited child   = {awaited:?}");
    assert_eq!(awaited, Some(Ok(42)));

    // Dropping a handle does not cancel its task; cancel by id instead.  A
    // parked async task is dropped at its next poll boundary.
    let parked = runtime.spawn_async(core::future::pending::<u64>());
    runtime
        .cancel_task(parked.id())
        .expect("task id is known to the runtime");
    let cancelled = parked.join();
    println!("cancelled task  = {cancelled:?}");
    assert_eq!(cancelled, Some(Err(TaskError::Cancelled)));

    println!("all task-spawning assertions passed");
}
