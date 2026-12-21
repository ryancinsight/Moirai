# ADR 0018: Streaming AsyncIterator (poll_next) to remove into_vec block_on

Status: Accepted (2026-12-21, #801)

- Change class: [arch]

- `AsyncIterator`'s `into_vec()` materialize-then-process shape forces
  `AsyncMap`/`AsyncFilter` (and their parallel variants) to `block_on` the
  per-item async closure inside the synchronous `into_vec()`. The fix is a
  streaming trait (`fn poll_next(self: Pin<&mut Self>, cx) -> Poll<Option<Item>>`
  or `async fn next(&mut self)`), so adapters await natively and the terminals
  (already cooperative) drive a real stream. Breaking change: every
  `AsyncIterator` impl and caller updates in the same coordinated unit;
  the already-landed cooperative terminals are forward-compatible with it.

## Outcome

`AsyncIterator::poll_next` replaced `into_vec`. Adapters pull lazily and poll
user futures in place; terminals store the in-flight future inline (no
per-item allocation); `par_map`/`par_filter`/`par_for_each` feed the retained
slot executors from a lazy stream bridge. `AsyncMap`, `AsyncFilter`,
`AsyncForEach`, `AsyncFold` and `AsyncReduce` gained a `Fut` type parameter.

