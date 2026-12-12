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
for parallel_terminal_allocations. Both fold drivers run entirely on the
caller, including the cooperative polls inside block_on. Count allocations
on that thread after warmup across 65,536 items with an allocation-free
step. A barrier test distinguishes a simultaneous background allocation
from a caller allocation. Worker-backed terminals retain process-wide
allocation and byte counts.

## Indexed pipeline

For a chain of synchronous stages use `pipeline::source`. Keep the source
and terminal on the caller and submit short scoped jobs to the existing
blocking and compute lanes. Derive one credit per admitted item and
reserve its completion slot before submission. A stage with capacity K
and worker limit W has at most K outstanding items, at most min(W,K)
running or queued jobs, and never blocks a worker while publishing.
A downstream stage can request another item only with a credit free.
When its own window is full, let upstream stages fill their remaining
credits. A window barrier would delay a fast successor behind unrelated
work. A blocking channel send could strand the last worker in a full pool.

Every item receives one source index. Ordered slots retire the oldest
index, even when it finishes last. Unordered slots retire by publication
order with that same index. Each serial mutable closure has at most one
caller. Multiple workers require a shared closure. Order of user side
effects inside parallel work remains unspecified.

Stop before another pull, dispatch or delivery on observing cancellation.
Report the first observed application failure with its original index.
Cancel on unwind and join all work before returning or resuming a panic.
Synchronous source pulls and active closures must return or cooperate
with cancellation. There is no preemption of arbitrary blocking code.

### Operating the graph

With the runtime's `iter` feature, call
`moirai::pipeline::source(inputs).workers(readers).stage(BlockingTask, read_limit, read).workers(processors).stage(SyncTask, compute_limit, process).ordered().try_for_each(write)`.
All limits are nonzero. The sink accepts one (index, output) pair.
Omit workers for a serial FnMut stage. Use `on(&pool)` to select a pool
and `with_cancellation(&token)` to expose the shared stop signal.
An idle compute worker periodically services queued work using the
scope drain interval. External coordinators sleep until publication.
A retained completion permit prevents a lost wake between polling and
sleep. A late failure still cancels the chain while an older job runs.
Already delivered sink effects persist. A callback panic takes precedence
over a concurrent application error.

For K credits, ordered slots cover [head, head + outstanding). Publishing
index i sets slot i − head. Removing the head shifts the deque origin and
increments head together. Unordered jobs consume a credit on dispatch and
exchange it for one queued output on publication. The coordinator returns
a credit only when transferring to the next stage or sink. Each original
index occupies at most one stage, independent of stream length. A sink may
itself retain its outputs. Storage internal to callbacks is caller-defined.

The existing advanced_patterns builders still accept vectors and materialize
intermediate batches. Their parallel terminals run the last batch through
this engine. For an entirely lazy chain, start with pipeline::source.
Filters can return discarded values to the supplied pool before the first
consuming map. That map owns its inputs, ending the typed recycling scope.

### Pipeline regressions

Run `cargo nextest run --locked -p moirai-iter -p moirai-runtime --test pipeline`.
A cross-lane handshake requires overlap even with one slot per stage.
An ordered three-slot test stalls the head until the third input arrives
with only two active workers. The unordered case requires the sink to
receive a successor before releasing the head. A one-worker parent must
service a late cancellation job. Source and sink panics check that all
outstanding values drop. The facade compares both orders with an expanded
polynomial under varied capacities. A 700-slice synthetic raster uses
512 × 512 unsigned samples per slice. For width W and slice i, column
values i + j give a sum W²i + W²(W − 1)/2. The test limits outstanding
slices to seven and checks every sum. It does not measure codec throughput.
