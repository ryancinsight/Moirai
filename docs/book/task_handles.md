# Task Handles

A `TaskHandle<T>` is the result token for a spawned Moirai task. Every
`Moirai::spawn*` method except `spawn_detached` returns one.

## Collecting a Result

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use moirai::{Moirai, TaskError};

let runtime = Moirai::new()?;

// Blocking join parks the calling thread.
let blocking = runtime.spawn_fn(|| 21usize);
let joined: Option<Result<usize, TaskError>> = blocking.join();
assert_eq!(joined, Some(Ok(21)));

// Awaiting suspends the calling async task instead.
let asynchronous = runtime.spawn_async(async { 42usize });
let awaited: Option<Result<usize, TaskError>> = runtime.block_on(asynchronous);
assert_eq!(awaited, Some(Ok(42)));
# Ok(())
# }
```

`TaskHandle<T>` implements `Future` with
`Output = Option<Result<T, TaskError>>`, the same value `join()` returns:

- `Some(Ok(value))`: the task finished.
- `Some(Err(error))`: the task failed. A panic, including a panic in the
  future's destructor, is `TaskError::Panicked`; a cancelled task is
  `TaskError::Cancelled`.
- `None`: the handle is detached, or an earlier poll already returned the
  result.

Use `join()` from synchronous code and `.await` inside async tasks. Awaiting
does not block the worker, so an async parent can await a child that needs the
same worker. After a pending poll you may still call `join()`.

`is_finished()` reports whether the result has been published, without taking
it.

Dropping a handle gives up the result and releases any registered waker. It
does not cancel the task.

## `TaskStatus`

`TaskManager::task_status(id)` returns one of:

| Variant | Description |
|---------|-------------|
| `Queued` | Queued, not yet started |
| `Running` | Started; an async task stays `Running` while parked between polls |
| `Completed` | Finished; the handle resolves to the task's output (including an `Err` value the closure returned) |
| `Cancelled` | Cancelled on request, or discarded before it finished (for example at shutdown); the handle resolves to `TaskError::Cancelled` |
| `Failed` | The handle resolves to another `TaskError`: a panic in the body or in a capture's or async future's destructor, or async resource exhaustion |

A task reaches exactly one of the last three states, and a failure is
published together with the completion, so a task is never reported
`Completed` and later `Failed`.

## Task Cancellation

`Moirai` implements `TaskManager`, which the prelude re-exports. Cancel by task
id; a handle has no cancel method.

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use moirai::prelude::TaskManager;
use moirai::{Moirai, TaskError};

let runtime = Moirai::new()?;
let handle = runtime.spawn_async(core::future::pending::<usize>());
runtime.cancel_task(handle.id())?;
assert_eq!(runtime.block_on(handle), Some(Err(TaskError::Cancelled)));
# Ok(())
# }
```

Cancellation is cooperative:

- Queued work skips its body.
- An async task is dropped at its next poll boundary. The executor wakes it, so
  this works even when its event source never fires. A poll that is already
  returning a value may complete first.
- Running synchronous and blocking closures are not interrupted; they finish.
- Cancelling a task that already settled returns `Ok(())` and keeps its
  outcome. An unknown id returns an error.

## Waiting with a Deadline

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use std::time::Duration;

use moirai::prelude::TaskManager;
use moirai::{ExecutorError, Moirai, TaskError};

let runtime = Moirai::new()?;
let handle = runtime.spawn_async(core::future::pending::<usize>());
let id = handle.id();

let waited = runtime.block_on(runtime.wait_for_task(id, Some(Duration::from_millis(20))));
assert!(matches!(waited, Err(ExecutorError::SpawnFailed(TaskError::Timeout))));

// The timeout ended only the wait; the task is still live.
runtime.cancel_task(id)?;
assert_eq!(handle.join(), Some(Err(TaskError::Cancelled)));
# Ok(())
# }
```

`wait_for_task(id, timeout)` returns a future that resolves once the task
succeeds, fails, or is cancelled. It does not consume the handle; collect the
result from the handle afterwards.

- With `Some(duration)` the wait wakes at the deadline and returns
  `Err(ExecutorError::SpawnFailed(TaskError::Timeout))`. It does not depend on
  another wake to notice the deadline.
- A timeout ends only the wait. The task keeps running; call `cancel_task` to
  stop it.
- If completion is already visible when the wait is polled, completion wins
  over a deadline that expires at the same moment.
- `None` waits without a timer.
- An unknown id returns
  `Err(ExecutorError::SpawnFailed(TaskError::InvalidOperation))`.

## `TaskExt` Combinators

`TaskExt` works on task definitions before they are spawned, not on a
`TaskHandle`.

| Combinator | Description |
|-----------|-------------|
| `map(f)` | Transform the output type |
| `with_context(context)` | Replace the task's `TaskContext` |
