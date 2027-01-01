# moirai-executor

[![crates.io](https://img.shields.io/crates/v/moirai-executor.svg)](https://crates.io/crates/moirai-executor)
[![docs.rs](https://docs.rs/moirai-executor/badge.svg)](https://docs.rs/moirai-executor)

The hybrid executor for the [Moirai](https://github.com/ryancinsight/Moirai)
concurrency library. Synchronous, asynchronous, and blocking work run on one
unified scheduler facade: sync and async-ready jobs use the compute
work-stealing pool, while potentially blocking work uses a lazily initialized,
bounded lane isolated from that pool.

- Static work-class routing through zero-sized markers.
- Per-worker Chase-Lev deques indexed by `moirai_core::Priority::index`.
- `SchedulerScope` for completion-only borrowing of non-`'static` data.

Ordered map initializes the final vector in place. One byte per chunk
records ownership until all writers join. Up to one cache line of flags
stays inline. Larger tables use Core’s aligned allocator, backed by
Mnemosyne under Core’s default features. Disabling Executor defaults
alone leaves the Core dependency defaults enabled.

Indexed reductions use the same fixed scratch owner. A word-aligned table
of at most one cache line stays inline. Larger or more strictly aligned
tables use a single region with space for alignment padding. Each queued
job borrows one initialized slot so a large seed never enlarges the job.
Only the admitted worker or the caller on refusal may take that seed.
After draining the scope, the caller combines results in index order.
An empty slot owns nothing on panic. Remaining values drop before release.
The allocation contract tests check both paths with a noncommutative fold.

```toml
[dependencies]
moirai-executor = "0.15"
```

```rust
// Moirai-owned synchronous wait primitive: bridges a future into a sync
// boundary without constructing the process-wide scheduler.
let value = moirai_executor::block_on(async { 21 * 2 });
assert_eq!(value, 42);
```

Applications that call `melinoe::sync::partition_*` directly should initialize
the bridge during startup so the first partition uses the Moirai pool:

```rust
moirai_executor::initialize();
```

The operation is idempotent and refreshes the process-global registration after
Melinoe's test or lifecycle reset hook.

Most users depend on the [`moirai-runtime`](https://crates.io/crates/moirai-runtime)
facade instead.

Full documentation: <https://docs.rs/moirai-executor>

## License

Licensed under either of [Apache-2.0](../LICENSE-APACHE) or
[MIT](../LICENSE-MIT) at your option.
