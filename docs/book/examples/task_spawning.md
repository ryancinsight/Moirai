# Example: Task Spawning

**Crate**: `moirai`
**Source**: `moirai/examples/book_task_spawning.rs`

Create a `Moirai` runtime, spawn three independent compute tasks, join their
results, demonstrate the `Priority` hint, await a handle from async code, and
cancel a parked async task.

## Source

```rust,edition2024
{{#include ../../../moirai/examples/book_task_spawning.rs}}
```

## Output

```text
sum(0..1000)    = 499500
sumsq(0..1000)  = 332833500
10!             = 3628800
high=1, low=0
awaited child   = Some(Ok(42))
cancelled task  = Some(Err(Cancelled))
all task-spawning assertions passed
```

## What to notice

- `Moirai::new()` creates the runtime with one worker thread per logical CPU.
  No pool size is passed; the scheduler detects hardware parallelism.

- `spawn_fn(|| ...)` schedules the closure as a task and immediately returns a
  `TaskHandle<R>`.  The task may begin executing before `join` is called.

- `handle.join()` blocks the calling thread until the task completes.  It
  returns `Some(Ok(value))` on success and `Some(Err(...))` on failure, such as
  `TaskError::Panicked` or `TaskError::Cancelled`.  It returns `None` only if
  the handle is detached or an earlier poll already took the result.

- `spawn_fn_with_priority(|| ..., Priority::High)` hints to the scheduler that
  this task should run before lower-priority tasks when the ready queue is
  non-empty.  Priority is a hint, not a guarantee.

- A `TaskHandle` is a future.  `child.await` inside `block_on` yields the same
  `Option<Result<T, TaskError>>` as `join`.  Inside an async task, awaiting
  suspends the parent instead of blocking the worker it runs on.

- Dropping a handle does not cancel its task.  `cancel_task(handle.id())`,
  from the `TaskManager` trait in the prelude, does.  A parked async task is
  dropped at its next poll boundary even if nothing else wakes it, and its
  handle resolves to `Some(Err(TaskError::Cancelled))`.
