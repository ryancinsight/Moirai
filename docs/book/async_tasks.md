# Async Tasks

Moirai's async layer lets you spawn `async` blocks and `Future`s alongside
CPU-bound parallel work, sharing the same worker pool.

## Spawning Async Tasks

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use moirai::{Moirai, TaskError};

let runtime = Moirai::new()?;
let result = runtime.block_on(async {
    let handle = runtime.spawn_async(async { 42usize });
    handle.await
});
assert_eq!(result, Some(Ok::<usize, TaskError>(42)));
# Ok(())
# }
```

`spawn_async` accepts any `Future + Send + 'static` whose output is
`Send + 'static`, and returns a `TaskHandle<T>`. (`spawn` takes a `Task`
definition, not a future.) Spawning after shutdown has started panics.

## `TaskHandle<T>`

`TaskHandle<T>` is a future. It resolves to `Option<Result<T, TaskError>>`,
the same value blocking `join` returns. `None` means the handle is detached or
an earlier poll already returned the result. A `TaskError` reports that:

- the task panicked (`Panicked`), including a panic in the future's destructor;
- the task was cancelled (`Cancelled`) by `cancel_task` or by runtime shutdown.

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
# use moirai::{Moirai, TaskError};
# let runtime = Moirai::new()?;
# let handle = runtime.spawn_async(async { 42usize });
# runtime.block_on(async {
match handle.await {
    Some(Ok(value)) => println!("result: {value}"),
    Some(Err(TaskError::Panicked)) => eprintln!("task panicked"),
    Some(Err(TaskError::Cancelled)) => eprintln!("task cancelled"),
    Some(Err(error)) => eprintln!("task failed: {error}"),
    None => eprintln!("result detached or already taken"),
}
# });
# Ok(())
# }
```

Dropping the handle does not cancel the task. See
[Task Handles](task_handles.md) for cancellation and deadline waits.

## Ownership, Cancellation, and Shutdown

The runtime keeps each handle-bearing async task alive from spawn until it
settles, even while it is parked and no event source holds its waker. So a
parked task is never dropped or reported `Cancelled` unless someone asked for
it.

- `cancel_task(id)` wakes the task; it is dropped at its next poll boundary and
  its handle resolves to `Some(Err(TaskError::Cancelled))`. A poll that is
  already returning a value may complete first.
- `shutdown()`, `shutdown_timeout(duration)`, and dropping the last runtime
  clone cancel every parked async task the same way, then drain the remaining
  work. If you need parked work to finish, finish it or await it before
  shutting down.
- A future that never wakes and is never cancelled stays alive until the
  runtime shuts down. The process-global runtime never shuts down, so on it
  such a future lives for the process.

When a task settles, its result is published before anyone waiting on it is
woken, so a `wait_for_task` waiter can always collect the result from the
handle. A panic in a waiter is contained and does not replace the task's
result. A panic in the future's destructor is contained too, but the handle
then reports `TaskError::Panicked`, even for a future that had returned a
value (ADR 0084).

## `TaskId` and `TaskContext`

Each spawned task receives a `TaskId(u64)` that uniquely identifies it within
the runtime lifetime; `handle.id()` returns it. `TaskContext` carries the id,
the task's `Priority`, and an optional name.

## Task Chaining

A closure task built with `TaskBuilder` can be chained before it is spawned:

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use moirai::{Moirai, TaskBuilder};

let runtime = Moirai::new()?;
let doubled = TaskBuilder::new().build(|| 21).then(|x| x * 2);
assert_eq!(runtime.spawn(doubled).join(), Some(Ok(42)));
# Ok(())
# }
```

`then` and `map` are methods on the built closure task. The `TaskExt` trait
adds `map` and `with_context` to any `Task`. None of them operate on a spawned
`TaskHandle`.
