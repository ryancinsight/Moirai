# ADR 0094: Stream stage execution and cancellation

Status: Accepted

## Context

[ADR 0092](0092-incremental-stream-fold.md) supports borrowed local futures
and scoped jobs. The concurrent stream extensions dispatch owned futures
to the hybrid scheduler. Dropping a consumer previously discarded its
receivers while suspended jobs could wait indefinitely.

## Decision

Add a policy to the existing Stage builder. Specialize one fallible mapping
operation on the policy and the existing order parameter. Keep iterator and
Stream outputs native to their consumers. Reuse scoped windows and pinned
future slots. A single dynamic execution enum would impose the worker
lifetime requirements on local work. Separate pools would duplicate
admission and shutdown logic.

Let receiver closure wake a suspended producer through the same one-shot
channel as its result. Reserve no second cancellation channel. Poll the
owned future in place. Deliver a worker panic in its chosen order and
retire the stream before propagating it. A blocking join inside drop
could deadlock the worker responsible for the next poll.

## Consequences

Dropping an asynchronous worker stream requests cancellation. A poll
already executing can finish. Side effects are irreversible and worker
cleanup may occur after drop returns. The old extension keeps its inline
path at width one. The explicit Scheduled policy always submits to a worker.
The portable fold, [indexed pipeline](0093-indexed-scoped-pipelines.md)
and proposed AsyncIterator migration remain independent.

See the [stage contracts and tests](../stream-fold.md#stage-policies).
