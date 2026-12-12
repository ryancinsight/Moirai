# ADR 0093: Indexed scoped pipelines

Status: Accepted

## Context

[Issue 819](https://github.com/ryancinsight/Moirai/issues/819) requires
overlap, bounded memory, source indices, worker limits and cancellation.
The [incremental fold](0092-incremental-stream-fold.md) consumes a sequence.
Joining a whole window at each boundary delays available results and
cannot overlap adjacent single-slot stages.

## Decision

The terminal caller drives a typed chain on one hybrid executor, with one
scope per work class. Reserve each job's completion slot before admission.
Use a bounded queue per stage, placing ordered outputs directly in the
reserved slots. A separate channel followed by a reorder buffer would
need an additional credit protocol to bound the two together. Long-lived
workers blocking on adjacent queues could starve a small pool.

Use one mutable mapper for a serial stage and a shared mapper for a
worker group. Propagate source indices end to end. Preserve existing
vector input and output types for batch clients and route their parallel
terminals through the same engine. Suspended futures retain their separate
polling contract under ADR 0092.

## Consequences

At most the sum of stage capacities is admitted ahead of the sink.
An ordered slow head retains its credit. A failed callback requests
cancellation immediately, independent of the order of successful outputs.
A nested compute caller services scheduler work while waiting. In-flight
callbacks must eventually return. The caller joins both scopes before
returning an error or resuming a panic.

The [design and tests](../stream-fold.md#indexed-pipeline) cover the
credit invariant, nested progress, independent limits and panic paths.
