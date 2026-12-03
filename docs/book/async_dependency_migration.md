# Async and diagnostics dependency migration

Moirai owns the executor, scheduling policy, channels, async I/O traits and
bounded concurrent stream execution. The Atlas stack can share those
implementations while retaining protocol interoperability at crate boundaries.

| Capability | Owner and migration |
| --- | --- |
| Future, polling and task wakeup types | Use `core::future::Future`, `core::task` and `core::pin`. Use Moirai's parking executor for synchronous boundaries and its scheduler for asynchronous work. |
| Bounded ordered and unordered stream work | `moirai-iter` owns both retained buffers. Both modes share a sequential path at limits zero and one, with the source and one in-flight future in a single pinned allocation. Distributed items use the hybrid executor’s detached async spawn and hand back results through `moirai-utils::oneshot`, which also backs `moirai-async`'s existing one-shot API. Public streams use `futures-core::Stream` so existing implementations and callers compose without adapters. The remaining Futures utilities supply combinators and the parent wake slot. |
| Async I/O and external integrations | Use `moirai-async` I/O traits internally. Keep the `futures-io` adapter at the `futures-rustls` boundary until a Moirai-native TLS stream passes handshake, backpressure and shutdown tests. Browser and QUIC providers have their own runtime compatibility requirements. |
| Structured events and spans | Moirai owns timer event fields and delivery for native readers. Keep the tracing bridge for QUIC recovery and integrations that consume the existing target and fields. An Atlas-wide event interface needs evidence from another subsystem before extracting it. General spans, async context propagation, filtering and subscriber layering are separate contracts. |
| Metrics | `moirai-metrics` owns counters, gauges, histograms and Prometheus export. Event consumers may aggregate typed events into these metrics. |

## Running the timer subscription

Use `moirai_async::timer::diagnostics::subscribe` with a nonzero capacity.
The driver publishes typed wake events and waker panic observations. Drain the
subscription with `try_recv` and check `dropped_events` when complete capture
matters. Only one reader may hold a subscription at a time. When the queue
fills the driver drops the new observation and continues waking timers.

The default `tracing-compat` feature also emits to existing tracing subscribers.
If the dependency disables default features, explicitly enable `tracing-compat`
where those diagnostics matter. The QUIC load probe recognizes the
`moirai_async::timer::driver` target and the `lateness_ns` field.

## Atlas adoption order

1. Migrate Atlas-owned runtime code and production callers that use only
   `block_on`, standard polling primitives or Moirai's existing stream operations.
   The reviewed `hephaestus-wgpu` paths use the Futures executor for adapter,
   device and error-scope waits, plus a single-poll allocation error probe.
   Migrate those together and qualify native WGPU readiness and error
   translation. The reviewed CFDrs manifests declare Futures in `cfd-core`
   and the `cfd-math` GPU feature. Confirm the optional GPU graph before
   removing these declarations. Keep the independent executor in comparison
   benchmarks.
2. Keep the shared one-shot's cancellation and cross-thread wake checks.
   Qualify wake replacement and the bounded stream storage before removing
   the remaining parent wake-slot dependency.
3. Introduce typed events at the next producer with a bounded delivery
   requirement. Consider Hermes SIMD dispatch and the already typed WebView
   observations. Verify existing subscriber fields during the transition.
4. Audit the remaining tracing and Futures graph by feature and target.
   Moirai PAL, QUIC and TLS, and Atlas applications such as CFDrs, Kwavers,
   Metis and RITK have external consumers or integration boundaries. Validate
   those before removing adapters. Prove each removed edge with a clean
   production Cargo graph and rerun the relevant app or protocol tests.

For registry releases, publish the `moirai-utils` build containing the shared
channel before releasing `moirai-async` and `moirai-iter`. Verify both packages
resolve the exported one-shot module from a fresh registry consumer.
