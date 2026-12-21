# Runtime

Moirai is Atlas's hybrid concurrency runtime. It weaves together asynchronous
task scheduling and parallel work-stealing into a single unified executor.

## Building the Runtime

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use moirai::Moirai;

let runtime = Moirai::builder()
    .worker_threads(4)
    .build()?;
# drop(runtime);
# Ok(())
# }
```

`Moirai::builder()` returns a `MoiraiBuilder` that accepts:

- `worker_threads(n)` — number of CPU-bound worker threads (defaults to logical core count)
- `async_threads(n)` — configured async execution width
- `max_global_queue_size(n)` — aggregate bound for external worker admission
- `local_queue_initial_capacity(n)` — initial slots in each resizable local priority queue (128 by default)
- `thread_name_prefix(s)` — prefix for thread names in diagnostics

The local queue setting controls retained initial storage, not backpressure.
Each worker owns four priority queues that grow when full; the global queue
setting remains the bounded external-admission policy.

`Moirai` is a cloneable handle to one runtime. Dropping the last clone shuts
the runtime down, as `shutdown()` does.

## Execution Contexts

Moirai supports three execution contexts:

| Context | API | Use Case |
|---------|-----|---------|
| CPU-bound parallel | `spawn` / `spawn_with_priority` (a `Task`), `spawn_fn_with_priority` | Physics kernels, matrix ops, image processing |
| Async tasks | `spawn_async` (a `Future`) | I/O, network, file, coordinated workflows |
| Blocking | `spawn_blocking`, `spawn_fn` | Synchronous I/O or FFI that must not block async workers |

`spawn_fn` currently uses the same blocking lane as `spawn_blocking`. Each call
returns a [`TaskHandle`](task_handles.md); `spawn_detached` returns none.

## Graceful Shutdown

```rust,edition2024
# extern crate moirai;
# fn main() -> Result<(), Box<dyn std::error::Error>> {
use moirai::{Moirai, TaskError};

let runtime = Moirai::new()?;
let parked = runtime.spawn_async(core::future::pending::<usize>());
runtime.shutdown();
assert!(runtime.is_shutting_down());
assert_eq!(parked.join(), Some(Err(TaskError::Cancelled)));
# Ok(())
# }
```

`shutdown()` stops new work, cancels live async tasks at their next poll
boundary (including tasks parked on an event that never fires), drains queued
work, and joins the workers. Each cancelled handle resolves to
`Some(Err(TaskError::Cancelled))`. Running synchronous and blocking closures
are not preempted and finish before the call returns.

`shutdown_timeout(duration)` does the same but bounds how long the caller
waits. If the deadline passes, the drain continues on a helper thread, and
dropping the runtime joins it. It does not make non-yielding work preemptible.

Both calls are no-ops on the process-global runtime returned by
`moirai::global()`, so shared helpers stay usable.

## Performance Characteristics

- Task scheduling overhead: < 1 µs per task
- Work-stealing load balancing across all worker threads
- Cache-separated scheduler counters and queue indices
- Zero-copy task passing where possible
