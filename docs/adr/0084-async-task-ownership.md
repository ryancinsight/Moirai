# ADR 0084: Async task ownership and settlement

Status: Accepted

## Context

An idle future may have no queued poll job. Its event source may never wake it
again, so queue draining alone cannot settle its result during cancellation or
shutdown. The hybrid executor tracked live async tasks only weakly: cancelling
one woke it if something else still held a waker, but shutdown did not touch
it, and a future that stored no waker was destroyed as soon as its poll job
returned, reporting `Cancelled` before anyone asked. Settlement also ran
lifecycle waiters before publishing the result, so a `wait_for_task` waiter
could not collect it, and a panicking waiter or future destructor left the
handle with `Cancelled` from the dropped sender, or unresolved, instead of the
real outcome.

## Decision

Keep a live task table in the hybrid executor. It retains every handle-bearing
future, as its own type-erased `Waker`, from admission until settlement has
finished; the task holds only a weak table reference, so the table never keeps
itself alive. Detached futures have no handle or id to cancel by and stay
untracked. No second cancellation flag is introduced: the registry flag stays
the one source of truth.

Cancellation publishes the registry flag before waking the task through the
table. Only the poll owner reads the lifecycle cell and drops the future, at a
poll boundary. A poll already returning a value may win the cancellation race.
Running synchronous and blocking closures continue to completion because they
cannot be safely preempted.

Shutdown closes table admission and snapshots live entries under the table
mutex. It releases that mutex before publishing cancellation and waking each
task, then drains and joins the scheduler. Each concurrent shutdown caller can
settle the same live tasks; only settlement removes entries. Each wake is
contained, so one panicking callback cannot skip cancellation of the remaining
tasks. A spawn racing shutdown either registers before the table closes or
receives `ShuttingDown`. A rejected first admission releases its entry and
drops the unpolled future; a shutdown wake through the snapshot only follows a
published cancellation, so the future is never polled. Executor destruction
uses the same shutdown path.

Timed shutdown performs cancellation and scheduler drain in its helper, so
completion callbacks run by cancellation cannot hold the caller. Setup time
counts against the caller budget. Non-yielding work remains nonpreemptible, so
only the explicit timed call has a caller deadline.

Settlement has one order for every task kind. The future is dropped under an
unwind guard, the phase closes, and the lifecycle token becomes a notification
receipt. Metrics are recorded, the result handle is published, and only then
does the receipt run registry waiters, so a woken waiter can always collect the
result. Both channels are attempted before either panic propagates. Caught
panic payloads and displaced results are destroyed after both, through the
scheduler panic boundary. The table entry is removed last, and a contained
callback panic resumes to the scheduler boundary after that. A future
destructor panic reports `TaskError::Panicked`.

Synchronous, blocking, and detached jobs share the same publication and
notification functions. A cancelled closure's captures are destroyed under an
unwind guard before cancellation is published or notified. A capture
destructor panic reports `Panicked`; the lifecycle still records that the body
never ran.

The runtime implements the existing `TaskManager` trait so applications can
cancel and observe tasks through the `Moirai` facade. Blocking `join` retains
its existing result contract. Task-wait timeout does not cancel its task.

Only result publication is generic over the output type. Notification, payload
disposal, panic resumption, the table, and the shutdown sweep are non-generic.

## Alternatives

Weak-only tracking cannot own a pending future that stores no waker; it is
destroyed and reported cancelled without a request. Dropping futures directly
from the cancellation thread can race an active poll and violate pinning and
exclusive access. A second cancellation flag duplicates registry state and lets
task status and execution disagree. A publication-panic counter on
`ExecutorMetrics` would add a field to an exhaustive public struct, which waits
for 0.15.0.

## Consequences

Task registration and removal acquire the table mutex; polling and ordinary
wake dispatch do not. The table has one entry per outstanding handle-bearing
future. A handle-bearing future that is never woken is retained until it is
cancelled or the executor shuts down; the process-global runtime does not shut
down, so such a future lives for the process. A future that retains a runtime
clone requires explicit shutdown to break that application-owned cycle.

## Verification

Executor tests retain an external waker through shutdown and executor drop,
assert `Cancelled`, and count exactly one future drop. A future that saves no
waker stays `Running` until cancelled or shut down. Two concurrent shutdowns
settle the same parked tasks once. A test holds a completion callback open and
observes the table still retaining the task. Waiter tests check the result is
published when the waiter runs, for async, blocking, and cancelled tasks, and
that a panicking waiter cannot displace it. Destructor tests cover a panic
after `Ready`, on cancellation, and during shutdown. Capture tests check that
unrun captures drop before publication and that their panic reports
`Panicked`. A saturated-queue test holds a cancellation callback on the
shutdown helper while `shutdown_timeout` returns within its bound. Runtime
tests cancel and shut down parked work through the `Moirai` facade. Each of
these failed on main before the fix. They are deterministic regression cases,
not an exhaustive interleaving proof. The table adds no atomic of its own; the
async-state loom model gains a published cancel flag and checks that a
cancelling table wake racing a refused first admission and its revert to idle
never polls the future and settles it at most once.

The work was first drafted in October on the held
`rescue/moirai-moirai-618-task-lifecycle` branch and recovered onto main under
#791 for 1.0.0-rc.2. The recovery is additive: the branch's
`publication_panics`/`waiter_panics` metric fields and its created phase are
not carried over.

## Overturning evidence

A race that permits concurrent future access, an unresolved cancelled handle,
or an outstanding handle-bearing task after shutdown requires revisiting
ownership transfer.
