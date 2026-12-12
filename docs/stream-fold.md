# Incremental stream reduction

[Issue 819](https://github.com/ryancinsight/Moirai/issues/819) needs bounded
admission and an incremental sink. A numerical client also needs a direct
path without a scheduler, heap or standard library. Keep domain state and
equations in the client. Moirai owns ordered consumption and scheduling.

The no_std moirai-stream leaf takes a concrete state and mutable transition.
Run it over an iterator or consume a pinned futures-core stream. Before
item k the state is exactly the left fold of the first k successful items.
Only success advances that prefix. An error ends consumption immediately.
The async driver awaits each transition before polling the source again.
After an explicit number of successes it yields and self-wakes so an
always-ready source cannot monopolize one poll. The transition may also
borrow the state across an await. Dropping the driver drops its owned
source and in-flight transition. There is no rollback of external effects.

Use moirai-iter for bounded stages. Local futures use the existing retained
slots and can borrow, suspend, and complete out of order without detached
tasks. Delivery order is a type choice. For temporal reductions use input
order, never completion order. A slow head can delay an ordered error.
The limit bounds admitted work, including completed but undelivered items.
Cancellation drops these futures. It cannot undo external work already
submitted independently by the caller.

A Vec-based consumer requires storage proportional to the entire input.
A scheduler dependency on the portable path breaks the deployment boundary.
The existing AsyncIterator requires into_vec and its replacement remains
the separate breaking decision in ADR 0018. This additive API consumes a
Stream directly. The feature leaves that trait and its implementations intact.

## Scoped execution

A scoped stage owns at most K results or admitted jobs for limit K.
Dispatch and flush before the next pull, then join before delivery.
Blocking stages first return one item, staggering equal-width windows
so computation can overlap the next reads when K exceeds one. Reuse the
output deque. In ordered mode each swap places an index in its final
slot, so at most K swaps restore input order. Completion mode follows
publication order. An application error stops delivery in the chosen order.
Jobs already admitted to that window can finish. A panic propagates after
the join. Synchronous pulls must progress independently of the sink.

A blocking worker cannot service its queue while it joins. Nested scopes
on that same scheduler execute on the caller, including compute children
that might themselves join blocking work. A thread-local lane index and a
pool-specific thread identity check identify this case in constant time.

## Verification

Run the moirai-stream tests for prefix equivalence, pending steps, failure
and cancellation. Run moirai-iter's stream_stage tests for bounded pulls,
borrows, ordering, overlap and nested progress. Use nextest process isolation
for parallel_terminal_allocations, which counts warm allocations across
65,536 items. These counts cover the fold drivers, excluding stage storage,
scheduler setup and allocations made by user code.
