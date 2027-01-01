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

The hybrid executor retains every handle-bearing future, as one strong
reference, from admission until settlement has finished. The reference lives in
a retention cell beside the task's registry slot rather than in a shared table
(see Implementation notes). Detached futures have no handle or id to cancel by
and stay untracked. No second cancellation flag is introduced: the registry flag stays
the one source of truth.

Cancellation publishes the registry flag before waking the task through its
retention. Only the poll owner reads the lifecycle cell and drops the future, at a
poll boundary. A poll already returning a value may win the cancellation race.
Running synchronous and blocking closures continue to completion because they
cannot be safely preempted.

Shutdown closes retention admission and snapshots a waker for every live
task, holding no lock while it publishes cancellation and wakes each task, then
drains and joins the scheduler. Each concurrent shutdown caller can settle the
same live tasks; only settlement releases a retention. Each wake is
contained, so one panicking callback cannot skip cancellation of the remaining
tasks. A spawn racing shutdown has three outcomes: it registers before
admission closes and the sweep settles it; it receives `ShuttingDown`; or it
publishes its retention just as admission closes, returns `Ok`, and cancels
its own task before the first admission, so the handle resolves `Cancelled`
without a poll. A rejected first admission releases its retention and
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
scheduler panic boundary. The retention is released last, and a contained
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
disposal, panic resumption, the retention cells, and the shutdown sweep are
non-generic; each future state type contributes one three-entry function
table.

## Alternatives

Weak-only tracking cannot own a pending future that stores no waker; it is
destroyed and reported cancelled without a request. Dropping futures directly
from the cancellation thread can race an active poll and violate pinning and
exclusive access. A second cancellation flag duplicates registry state and lets
task status and execution disagree. A publication-panic counter on
`ExecutorMetrics` would add a field to an exhaustive public struct, which waits
for 0.17.0 (the Growable types minor; renumbered after 0.15.0 shipped as provider alignment).

## Consequences

Retention publication and release are one atomic store and one exchange on the
task's own cell; no spawn, completion, poll, or ordinary wake takes a lock for
retention. A block that admitted a retained task carries one word per slot
until it retires, and a block retires only after every retention in it is
released. A handle-bearing future that is never woken is retained until it is
cancelled or the executor shuts down; the process-global runtime does not shut
down, so such a future lives for the process. A future that retains a runtime
clone requires explicit shutdown to break that application-owned cycle.

## Verification

Executor tests retain an external waker through shutdown and executor drop,
assert `Cancelled`, and count exactly one future drop. A future that saves no
waker stays `Running` until cancelled or shut down. Two concurrent shutdowns
settle the same parked tasks once. A test holds a completion callback open and
observes the executor still retaining the task. Waiter tests check the result is
published when the waiter runs, for async, blocking, and cancelled tasks, and
that a panicking waiter cannot displace it. Destructor tests cover a panic
after `Ready`, on cancellation, and during shutdown. Capture tests check that
unrun captures drop before publication and that their panic reports
`Panicked`. A saturated-queue test holds a cancellation callback on the
shutdown helper while `shutdown_timeout` returns within its bound. Runtime
tests cancel and shut down parked work through the `Moirai` facade. Each of
these failed on main before the fix. They are deterministic regression cases,
not an exhaustive interleaving proof. The async-state loom model gains a
published cancel flag and checks that a cancelling retention wake racing a
refused first admission and its revert to idle never polls the future and
settles it at most once. `loom_async_retention` checks the retention handoffs
listed under Implementation notes, and a threaded executor test races spawn,
cancellation, and two shutdowns, asserting every admitted task settles
cancelled exactly once and a refused spawn is never polled.

The work was first drafted in October on the held
`rescue/moirai-moirai-618-task-lifecycle` branch and recovered onto main under
#791 for 0.14.0. The recovery is additive: the branch's
`publication_panics`/`waiter_panics` metric fields and its created phase are
not carried over.

## Implementation notes

The first implementation (#891, kept by #929) held retentions in one
executor-wide `Mutex<HashMap<u64, Waker>>`. Every handle-bearing spawn and
every completion took that lock, hashed with SipHash, and bumped the
reference count of one shared table `Arc`; the map never shrank. The
2026-12 revision moves retention into the registry:

- Each registry block allocates, on its first retained task, one cell word
  per slot beside its task states (`registry/retained.rs`). The cell holds a
  thin pointer to a header field in the future state; the header names the
  state type's function table (take a reference, release one, mint a waker),
  so the cell protocol and the sweep compile once. The retention is one
  strong reference owned by the cell, which replaces the table entry and the
  weak back link; the future state keeps the cell address and one `held`
  flag, no larger than the old link.
- A reader (`cancel_task`, the shutdown sweep) sets the cell's lock bit only
  while it takes a reference count for a new waker, then wakes with no lock
  held. Release elects one remover through `held`, waits out the lock bit,
  and clears the cell with one exchange, its last access. The reference is
  dropped afterwards, outside any lock.
- A block retires only after it reads each slot's token flag as released and
  then its cell as empty, so a block never retires under a remover.
- Each id owns its slot's cell and ids are issued once, so a release can never
  clear another task's retention, as the old table's monotonic ids ensured.
- Admission closing is one flag. Publication stores the cell, issues a
  sequentially consistent fence, and reads the flag; shutdown stores the
  flag, issues a fence, and scans the cells. Either the spawn sees the close
  or the sweep sees the cell. A spawn that sees the close after publishing
  publishes its own cancellation before first admission, so it linearizes
  before the close and settles cancelled without a poll, as a swept task
  would; a spawn that sees it before publishing retains nothing and receives
  `ShuttingDown`.
- `cancel_task` requests cancellation and mints the waker from one registry
  lookup. Shutdown's scan is proportional to resident blocks that ever held a
  retained task.

A sharded table (mutex per shard, a fast integer hasher, shrinking capacity)
was rejected: it keeps a lock and a hash insert on every spawn and completion,
a separate allocation that must be grown and shrunk, and the shared weak link,
where the registry slot each task already owns removes all three.

## Overturning evidence

A race that permits concurrent future access, an unresolved cancelled handle,
or an outstanding handle-bearing task after shutdown requires revisiting
ownership transfer.
