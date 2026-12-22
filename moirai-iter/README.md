# moirai-iter

[![crates.io](https://img.shields.io/crates/v/moirai-iter.svg)](https://crates.io/crates/moirai-iter)
[![docs.rs](https://docs.rs/moirai-iter/badge.svg)](https://docs.rs/moirai-iter)

Iterator combinators for the [Moirai](https://github.com/ryancinsight/Moirai)
concurrency library. One iterator type abstracts over three execution contexts:

- **Parallel** — CPU-bound work across worker threads with work stealing.
- **Async** — I/O-bound work through async/await.
- **Hybrid** — mixed workloads, the default for `moirai_iter`.

The incremental stream API on main exposes `stream::Fold` for direct or
cooperative reduction and `stream::Stage` for bounded execution. Choose
`Stage::ordered` for time-dependent inputs. Use `map` on a Stage for local
futures or `scoped` for borrowed CPU and blocking jobs.

For fallible item work, call `stage.with(policy).try_map(source, work)`.
Use Inline or Scoped(SyncTask) on iterators and Local or Scheduled on
streams. Scheduled polls owned futures on workers and requests cancellation
on drop. The first delivered error retires the stage. See the
[policy table](https://github.com/ryancinsight/Moirai/blob/main/docs/stream-fold.md#stage-policies).

Use `pipeline::source` for overlapping indexed stages. Call `workers`
before a parallel stage, choose `ordered` or `unordered`, and consume
with `try_for_each`. The [design](https://github.com/ryancinsight/Moirai/blob/main/docs/stream-fold.md#indexed-pipeline)
describes cancellation, progress and storage bounds.

`map` and `filter` are synchronous adapters; `collect`, `reduce`, and `for_each`
are `async` and must be awaited. Async-closure variants (`map_async`,
`filter_async`, `for_each_async`) take a future-returning closure.

```toml
[dependencies]
moirai-iter = "0.14"
```

```rust
use moirai_iter::{moirai_iter, moirai_iter_parallel};

async fn example(data: Vec<u64>) {
    // Hybrid context.
    moirai_iter(data.clone())
        .map(|x| x * x)
        .filter(|&x| x > 10)
        .for_each(|x| println!("{x}"))
        .await;

    // Parallel context.
    let squares: Vec<u64> = moirai_iter_parallel(data).map(|x| x * x).collect().await;
    println!("{squares:?}");
}
```

Also exports the Rayon-style `ParallelIterator` / `IndexedParallelIterator`
surface, `par_range` / `async_range`, and the `ExecutionContext` /
`ExecutionStrategy` types.

## Standalone nested workload

The bounded `nested_stress` example runs the nested parallel workload outside
the libtest harness, which keeps the process shape available for diagnostics:

```text
cargo run --locked --release -p moirai-iter --example nested_stress -- 300
```

The argument is the pass count (default 300, maximum 20,000). Each pass checks
all 1,025 outer results against the 1,025-element inner reduction.

Full documentation: <https://docs.rs/moirai-iter>

## License

Licensed under either of [Apache-2.0](../LICENSE-APACHE) or
[MIT](../LICENSE-MIT) at your option.
