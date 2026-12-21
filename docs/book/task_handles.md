# Task Handles

A `TaskHandle<T>` is the ownership token for a spawned Moirai task.

## Joining a Handle

```rust,ignore
// Synchronous join (blocks the calling thread)
let result: Option<Result<T, TaskError>> = handle.join();

// Async await (suspends the calling async task)
let result: Result<T, TaskError> = handle.await;
```

`join()` returns `None` when the task was cancelled.

## `TaskStatus`

| Variant | Description |
|---------|-------------|
| `Queued` | Queued, not yet started |
| `Running` | Currently executing on a worker |
| `Completed` | Finished; the handle resolves to the task's output (including an `Err` value the closure returned) |
| `Cancelled` | Cancelled on request, or discarded before it finished (for example at shutdown); the handle resolves to `TaskError::Cancelled` |
| `Failed` | The handle resolves to another `TaskError`: a panic in the body or in a capture's or async future's destructor, or async resource exhaustion |

A task reaches exactly one of the last three states, and a failure is
published together with the completion, so a task is never reported
`Completed` and later `Failed`.

## Task Cancellation

```rust,ignore
handle.cancel();  // request cancellation; non-blocking
```

Cancellation is best-effort: a running task finishes before stopping.

## `TaskExt` Combinators

| Combinator | Description |
|-----------|-------------|
| `map(f)` | Transform the output type |
| `then(f)` | Chain a dependent closure |
| `inspect(f)` | Side-effect on the result |
