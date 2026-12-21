# ADR 0086: Task-wait deadlines

Status: Accepted

## Context

A deadline checked only when a completion waiter is polled does not cause an
event-driven executor to poll it again. Waiting on a task that never completes
therefore requires an independent timer notification.

## Decision

Each task wait with a timeout owns one PAL timer, constructed once and polled with the
completion waiter. The PAL already sits below the executor, avoiding an executor
dependency on the higher-level async crate. Timer failures become typed task
errors. Untimed waits allocate no timer. Dropping the wait cancels its timer and
releases its registered waker.

Completion visible at a poll wins a simultaneous timeout observation. A timeout
ends only the wait; it does not cancel the task. A separate cancellation request
controls task execution.

A timed wait registers one entry on the PAL's shared timer driver: one
process-wide deadline heap served by a single worker thread (backlog item
`MOI-PAL-TIMER-FANOUT-001`). The worker sleeps until the earliest deadline,
and a new entry wakes it only when it becomes that earliest deadline.
Cancelling an entry releases its waker before the drop returns, unless the
worker is already firing it, in which case the worker wakes and drops it once.
Waker destruction and notification happen after releasing internal mutexes.
Completion also clears a borrowed timer's waker.

## Alternatives

Polling the clock without registering a wake strands idle consumers. Importing
the async timer into the executor creates a dependency cycle. Copying that
timer's heap implementation creates two owners of the same protocol.

## Consequences

Every pending timed wait shares the one driver thread, so timed waits add no
thread per wait. The worker starts on the first pending poll of any PAL timer;
waits that complete before their first pending poll, and untimed waits,
register nothing. A completed wait drops its timer at once, so its heap entry
is cancelled instead of staying until the deadline, and cancelled entries are
compacted before their deadlines.

## Verification

Executor tests assert a positive deadline's wake and typed timeout, completion
before expiry, and the existing zero and unknown-task outcomes. PAL tests retain
real pending/wake/ready coverage and assert cancellation and waker release.

## Overturning evidence

A missed deadline notification, early completion after a spurious wake, retained
waker after completion, or timer resource exhaustion invalidates the relevant
contract. A shared service requires explicit fallible initialization and one
upstream owner before replacing the per-timer provider.
