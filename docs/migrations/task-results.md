# Task result state migration

The workspace compatibility boundary is 0.12.0 under
[ADR 0087](../adr/0087-task-lifecycle-release.md).

`moirai_utils::result_cell::StateWord` no longer requires
`get_mut(&mut self) -> &mut u8`. Remove that method from external
implementations. The existing `load`, `store`, `compare_exchange`, and
`pending` requirements are unchanged; `load` must observe the same atomic cell
used by the other operations.

`ResultCell` now uses `load(Ordering::Relaxed)` during destruction to classify
the final state. Implementors do not add an exclusive snapshot method or cache
the state. The load occurs only after ownership becomes exclusive and does not
replace the release/acquire edges used for concurrent result publication and
consumption.

The inherent `AtomicU8::get_mut` and `CacheAligned::get_mut` APIs are unaffected.
[ADR 0085](../adr/0085-result-state-access.md) records the access decision.

## Awaitable task handles (additive, 1.0.0-rc.2)

`moirai_core::TaskHandle<T>` now implements `Future` with
`Output = Option<Result<T, TaskError>>`, the same value blocking `join`
returns. `None` means the handle is detached or a borrowed await already took
the result. Async code awaits dependent work instead of blocking its worker with
`join`, which also lets a parent await a child that needs the same sole worker.
A pending poll followed by `join` is supported; the thread replaces the waker.

Dropping a handle releases its registered waiter but does not cancel the task.
A waiter the producer already claimed for notification is still woken once.
`moirai_async::AsyncHandle` releases its waker on drop the same way.

`ResultCell` gains two unsafe consumer operations. `take_waiter` returns the
parked waiter without waking it and permits later registration; `None` means no
waiter was parked or the producer already owns notification. It publishes the
emptied cell before returning, so the waiter's destructor may re-enter the cell.
`register_owned` is the by-value form of `register` for a caller that already
built a fresh waiter. Both must be serialized with every other registration and
removal on the cell, as `register` already requires. Nothing existing changes.

## Async task ownership and settlement (behavior change, 1.0.0-rc.2)

[ADR 0084](../adr/0084-async-task-ownership.md) records these changes.

- The executor keeps each handle-bearing async task alive until it settles. A
  parked future that stored no waker is no longer dropped and reported
  `Cancelled` on its own; it stays `Running` until it completes, is cancelled,
  or the runtime shuts down.
- `shutdown()`, `shutdown_timeout(duration)`, and executor drop cancel parked
  async tasks at a poll boundary, so their handles resolve to
  `Some(Err(TaskError::Cancelled))` instead of staying unresolved. Code that
  shut down while expecting parked work to finish must finish or await that
  work first. Running synchronous and blocking closures still finish.
- `Moirai` implements `TaskManager` (re-exported from `moirai::prelude`), so
  `cancel_task(handle.id())`, `task_status`, `task_stats`, and `wait_for_task`
  work on the facade.
- A task's result is published before its `wait_for_task` waiters wake, so a
  woken waiter can collect it from the handle. A panic in a waiter no longer
  replaces the result. A panic in the future's destructor is contained and
  reports `TaskError::Panicked`, even after the future returned a value.

## Deadline waits (behavior change, 1.0.0-rc.2)

`wait_for_task(id, Some(duration))` now wakes at the deadline and returns
`Err(ExecutorError::SpawnFailed(TaskError::Timeout))` even if nothing else
polls it; before, the deadline was checked only when something else woke the
wait. The timeout still ends only the wait and leaves the task running. A timer
that cannot be armed returns
`Err(ExecutorError::SpawnFailed(TaskError::ExecutionFailed(TaskErrorKind::Io)))`.
[ADR 0086](../adr/0086-task-wait-deadlines.md) records the decision.
