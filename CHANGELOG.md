# Changelog

All notable changes to the Moirai concurrency library will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.16.0] - 2027-01-02 (Deprecations)

The first breaking theme after the 0.15 provider release (see
`docs/roadmap-1.0.md`). Each crate it changes takes its own next minor.

### Released

- 0.16.0: `moirai-core`, `moirai-pal`, `moirai-scheduler`,
  `moirai-executor`, `moirai-transport`, `moirai-async`, `moirai-iter`,
  `moirai-parallel`, `moirai-tls`, `moirai-http` and `moirai-runtime`.
- `moirai-sync` 0.15.0 and `moirai-quic` 0.14.0, on the same Core 0.16
  provider line.
- Compatible patches `moirai-utils` 0.14.1 and `moirai-gpu` 0.14.1, which the
  0.16.0 crates require. Their notes are in each crate's own CHANGELOG.md, as
  are the Sync 0.15.0 notes.
- `moirai-core` 0.16.0 and `moirai-scheduler` 0.16.0 also carry the
  unpublished 0.15.2 to 0.15.4 patch notes below.
- `moirai-async-macros` 0.14.0. Its only change moves `syn` to the 3 line,
  which takes a minor before 1.0; its API is unchanged.
- Not republished: `moirai-stream` 0.12.0 and `moirai-metrics` 0.14.1
  (unchanged), and `moirai-crypto`. Published `moirai-crypto` 0.13.0 uses the
  Dalek X25519 adapter, while main carries the Moirai-owned X25519 ladder
  whose release qualification is still open (backlog, #744). TLS and HTTP
  0.16.0 keep requiring `moirai-crypto` 0.13, whose public API is unchanged,
  so they build against the published crate.

### Changed

- #1089 raises the minimum to Mnemosyne Memory 0.17.1 and Memory Core
  0.9.2. Both locks select Memory 0.17.2, Memory Core 0.9.3 and Arena
  0.14.3. GPU 0.14.1 carries the Memory Core requirement.

### Migration from 0.15

- Update direct dependencies on Core, PAL, Scheduler, Executor, Async,
  Parallel, Iter, Transport, TLS, HTTP and Runtime to 0.16.0, Sync to
  0.15.0 and QUIC to 0.14.0. Utils 0.14.1 and GPU 0.14.1 are compatible
  patches that Cargo selects on their existing 0.14 lines. Older consumers
  can resolve a second Core 0.15 whose types do not interchange with Core
  0.16. Check the full feature and platform graph with
  `cargo tree --target all --all-features -d`.
- `moirai_core::memory::MapOutput` and `MapOutputChunks` are gone from
  `moirai-core`; they were hidden and deprecated since 0.14.0. Collect ordered
  parallel output with `HybridExecutor::map_collect_chunks_or_inline`, which
  owns the exactly-once write contract.
- Move every raw byte budget to its typed `moirai_core::bytes::ByteSize`
  sibling from 0.14.10 (roadmap 0.16.0; removal in 0.17.0). Build sizes with
  `byte_size`/`try_byte_size` and read them with `byte_count`/`byte_count_u64`.
  Typed getters return `Result`, since a raw count can exceed `MAX_BYTES`;
  typed setters and constructors reject partial or oversized sizes. A
  `usize::MAX`/`u64::MAX` "no limit" has no typed form; pass `MAX_BYTES`
  (about 2 EiB) for an effectively unbounded budget.

### Breaking

- `moirai-core`: removes the hidden, deprecated `memory::MapOutput` and
  `memory::MapOutputChunks`. The executor's ordered collector, their only
  user, now keeps them as a private module (`moirai-executor`'s
  `hybrid::map_output`), so the collector's behaviour and tests are
  unchanged.
- `moirai-core`: `ipc::SharedQueue` now keeps two-lap head and tail cursors in
  shared memory instead of wrapped indices, which fixes a full-versus-empty
  ambiguity at wraparound (#1090). A 0.15 process and a 0.16 process must not
  attach to the same named queue; the header has no layout version yet
  (#1111).

### Fixed

- `moirai-core`: Chase-Lev steal loads `top` with Acquire, and broadcast
  reclamation tracks the slowest receiver (#1090).
- `moirai-sync`: resource pool takes release under the bin lock,
  `take_in_range` skips a contended bin instead of ending the scan, and
  `BoundedConcurrentCache` caps its segment count to the capacity (#1097).

### Added

- Typed constructors and writers for the types #1065 found with no typed way
  to build them, so every raw byte form deprecated here has a typed path
  before 0.17.0 removes it:
  - `moirai-async`: `TcpServerStats::from_data`, `UdpSocketStats::from_data`,
    `ConnectionInfo::from_data` and `FileStats::from_data`, beside
    `ConnectionStats::from_data`; `ServerStats::record_received`/
    `record_sent` and `UdpStats::record_received`/`record_sent`, typed writes
    to the atomic counters. Each rejects a partial byte with
    `ByteSizeError::NotWholeBytes`; a rejected write records nothing.
  - `moirai-pal`: `UdpBufferSizes::from_sizes`.
  - `moirai-http`: `ServerConfig::new_sized` and `WebSocketConfig::new_sized`.
  - `moirai-iter`: `PerformanceMetrics::new`.

### Deprecated

- `moirai-core`: `SharedMemory::create`, `open` and (Unix) `create_with_mode`
  for `create_sized`, `open_sized` and `create_with_mode_sized`.
- `moirai-http`: the `ServerConfig` fields `max_header_bytes`,
  `max_body_bytes` and `max_response_bytes` for `max_header_size`/
  `with_max_header_size`, `max_body_size`/`with_max_body_size` and
  `max_response_size`/`with_max_response_size`; the `WebSocketConfig` fields
  `max_header_bytes` and `max_message_bytes` for `max_header_size`/
  `with_max_header_size` and `max_message_size`/`with_max_message_size`;
  `HttpClient::set_max_response_bytes` for `set_max_response_size`;
  `codec::read_response` for `codec::read_response_within`;
  `ServerConfig::new` and `WebSocketConfig::new` for `ServerConfig::new_sized`
  and `WebSocketConfig::new_sized`.
- `moirai-pal`: `UdpBufferConfig::with_receive`, `with_send`, `receive` and
  `send` for `with_receive_size`, `with_send_size`, `receive_size` and
  `send_size`; the `UdpBufferSizes` fields and getters `receive`/`send` for
  `receive_size`/`send_size`; `WebSocketLimits::new` and `max_message_bytes`
  for `with_message_size` and `max_message_size`; (wasm32)
  `DroppedFile::size_bytes` and `DroppedFileAccess::size_bytes` for `size`,
  `WebFile::size` for `byte_size`, `WebLocation::parameter` for
  `parameter_within`.
- `moirai-sync`: `ShardedResourcePool::new` and `take_at_least` for
  `with_byte_budget` and `take_at_least_size`.
- `moirai-async`: `bytes_received`/`bytes_sent` getters on `ServerStats` and
  `UdpStats`, and getters plus fields on `TcpServerStats`, `UdpSocketStats`
  and `ConnectionInfo`, for `data_received`/`data_sent`; `bytes_read`/
  `bytes_written` getters and fields on `ConnectionStats` and `FileStats` for
  `data_read`/`data_written`; `ConnectionStats::new` for `from_data`;
  `ConnectionPool::record_io` for `record_data`.
- `moirai-parallel`: `units_per_task` for `units_per_task_of`.
- `moirai-iter`: the `PerformanceMetrics::memory_used_bytes` field for
  `PerformanceMetrics::new` and `memory_used`.

Left raw, with no typed sibling: the `UdpBufferConfig` fields (QUIC still
builds them until #831), `SizeBounded::size` (the implementor hook under
`byte_size`), `pub const` limits and the `unit_bytes` kernel arguments. The
`ServerStats`/`UdpStats` atomic counters stay public and undeprecated: they
now have typed writers (`record_received`/`record_sent`) and readers
(`data_received`/`data_sent`), and the streams add to them through inline
crate-private raw helpers, so deprecating the fields is left for the 0.17.0
removal.

## moirai-transport — Unreleased

- [patch] Let remote task servers bind before they serve (#1127).
  `RemoteTaskServer::bind(&self)` returns a `BoundRemoteTaskServer` that
  owns the listener; `local_address()` reports the bound address, with port
  `0` read back as the OS-assigned port, and `serve_one(self)` serves one
  request on that listener, so a client started before the serving call
  waits in the backlog instead of racing the bind and failing with `Closed`.
  `RemoteTaskServer::serve_listener` serves one request from a
  `NetworkListener` already bound with `NetworkTransport::listen`.
  `BoundedRemoteTaskServer::bind(&self)` returns a
  `BoundBoundedRemoteTaskServer` with `local_address()` and
  `serve(self, limit)`, and `BoundedRemoteTaskServer::serve_listener` runs the
  bounded queue and workers on a `TcpListener` the caller bound.
  `RemoteTaskServer::serve_one(&self)` and `BoundedRemoteTaskServer::serve`
  keep their signatures and bind when called, now through `bind()`. The
  additions are additive and the wire format is unchanged. The crate's tests
  and the `process_server_routed_execution` benchmark bind in-process servers
  on port `0` first and publish `local_address()`; reply endpoints use port
  `0`, and only child-process servers still take a probed port.

## moirai-crypto — Unreleased

Held back from the 0.16.0 cohort until the Moirai-owned X25519 ladder is
qualified (backlog, #744); ships as 0.14.0 then.

### Changed

- [minor] Move the TLS 1.3 AEAD suites to `aes-gcm` 0.11 and
  `chacha20poly1305` 0.11 (RustCrypto `aead` 0.6). Records are sealed and
  opened through `AeadInOut` over the same buffer, and nonce and tag slices
  are borrowed as typed arrays without copying. The handshake test still
  round-trips all three suites.
- [minor] Move the system randomness source to `getrandom` 0.4
  (`getrandom::fill`).

## Workspace — Unreleased

- [patch] Take `proptest` 1.12 (rand 0.10), and the matching `getrandom` 0.4
  `wasm_js` dev-dependency for `moirai-pal`'s browser tests, so the
  workspace no longer builds `getrandom` 0.3. `getrandom` 0.2 remains only
  through `ring` and the benchmarks' `rand` 0.8.

## Benchmarks — Unreleased

- [patch] Take `criterion` 0.8 across the workspace's benchmark suites, and
  use `std::hint::black_box` in place of the deprecated
  `criterion::black_box`. Drop the benchmarks' unused `rand` 0.8
  dev-dependency and its `num_cpus` dependency (now
  `std::thread::available_parallelism`), and the workspace's unused
  `quickcheck`/`quickcheck_macros` entries. The benchmarks crate takes
  criterion from the workspace requirement.

## moirai-python — Unreleased

- [patch] Build the bindings on PyO3 0.30.1. The binding code needed no
  change. Build with maturin 1.17.3, and add CPython 3.14 to the release
  wheels and the package classifiers.

## moirai-tls 0.16.0 — 2027-01-02

- [patch] The crate docs and README now say the raw `rustls` re-exports move
  behind the `rustls-compat` feature in 0.21.0, as the roadmap has it, not
  0.15.0.

## moirai-core 0.15.4 — not published; ships in moirai-core 0.16.0

### Fixed

- [patch] Exercise shared-memory access checks on Darwin using explicit
  creation modes and a real queue in an isolated test process (#1055).

## moirai-core 0.15.3 — not published; ships in moirai-core 0.16.0

### Fixed

- [patch] Restore hosted no-default Core tests for both allocator choices
  and check handle identity with and without result storage (#1054).

## moirai-async-macros 0.14.0 — 2027-01-02

### Changed

- [minor] Parse with `syn` 3 (3.0.15) instead of `syn` 2. The macro's input
  rules and expansion are unchanged; `syn` is a private build dependency of
  the proc macro, so callers see no API change (roadmap 0.16.0, latest
  dependencies).

## CI — Unreleased

- [patch] Isolate package verification by pull request while preserving
  publication concurrency and the empty automatic cohort (#1062).

## moirai-scheduler 0.15.2 — not published; ships in moirai-scheduler 0.16.0

### Fixed

- [patch] Route Chase-Lev state arrays through the same allocator as task
  slots. Default builds now report both regions through Mnemosyne hooks.
  Verify growth across signed index wrap (#1041, #1042).

## moirai-core 0.15.2 — not published; ships in moirai-core 0.16.0

### Changed

- Allocate fixed pool slots with Core's cache-aligned allocator. Default
  builds use Mnemosyne for LockFreeStack, GlobalPool and MemoryPool (#1052).

## moirai-http 0.15.0, moirai-tls 0.15.0, moirai-quic 0.13.0 — Unreleased

### Breaking

- `moirai-http` 0.15.0 and `moirai-tls` 0.15.0 use the Core and Async
  0.15 provider line. HTTP's typed byte budgets, TLS stream aliases and
  Async I/O traits must use that same provider identity. Upgrade direct
  Core/Async dependencies together; HTTP also requires TLS 0.15.
- `moirai-quic` 0.13.0 uses the Core, Async and PAL 0.15 provider line.
  Update executor `TaskSpawner`, `ExecutorError`, and PAL UDP buffer
  types together. The congestion-controller default and independent
  recovery qualification are unchanged.

These versions replace the unpublished 0.14.1 HTTP/TLS and 0.12.1 QUIC
manifest bumps. Other Round 6 packages retain their compatible patch versions.

## [0.15.0] - Moirai providers and moirai-gpu 0.14.0

### Migration

- Upgrade `moirai-core`, `moirai-pal`, `moirai-async`, `moirai-scheduler`,
  `moirai-executor`, `moirai-transport`, `moirai-iter` and `moirai-parallel` together to
  `0.15` wherever used. An older scheduler can pull in a second core and
  memory provider. Cargo treats these pre-1.0 minor lines as incompatible.
- Iterator moves from the published 0.13 line directly to 0.15 to match
  Core and Executor. The 0.14 migration notes below describe the intervening
  changes to `AsyncIterator`, execution errors and iterator adapters.
- Use `moirai-gpu` 0.14 for the typed SRAM planner. This release covers the
  packages above. The runtime facade and QUIC have separate release gates.

### Changed

- In `moirai_gpu::TilePlanInput`, wrap the per-tile demand in `TileBytes::new`
  and the per-core capacity in `SramCapacityBytes::new`. Use
  `SramCapacityBytes::UNKNOWN` for missing readings. Both types are
  re-exported from `mnemosyne-memory-core` 0.9.
- This workspace now uses `mnemosyne-memory` 0.17 and `aequitas` 0.14.4.
  Callers exchanging `Frequency` or `Information` with this revision should
  use the same Aequitas line. Published Moirai 0.14.0 core and async packages
  use Aequitas 0.12.

### moirai-parallel 0.15.0

### Fixed

- Policies choose parallel execution only on targets that can start threads. On
  `wasm32-unknown-unknown` every operation that `Adaptive`, `Parallel` or a
  caller's own policy sent to the pool panicked with `ThreadPoolCreationFailed`,
  which for the default policy means any slice of 1,024 elements or more. Those
  operations now run in line there. `scope` and `moirai-iter` still need threads.
  `wasm32-wasip1-threads` also runs in line on a stable compiler, which cannot
  tell it from `wasm32-wasip1`.

### moirai-executor 0.15.0

### Changed

- The final completion of a scope or indexed region signals the
  shared condition variable only when the scope's owner has parked on it. Std's
  Linux `notify_all` is a system call even with no waiter, and it ran while the
  scheduler's wait lock was held; with two workers it was made about 1.8 times
  per region.

## moirai-metrics 0.14.1

### Breaking from published 0.13.0

- Metric registration and Prometheus export now reject colliding or reserved
  names; the infallible entry points panic rather than accepting duplicate
  families. Migrate to the new `try_counter`, `try_gauge`, `try_histogram`
  and `try_export` APIs for recoverable errors (#773).
- The incompatible 0.14 line is required despite the patch suffix:
  0.14.0 was never published. Both 0.13.0 and 0.14.1 have no Cargo features.

### Changed

- Registered metric lookups use one shared read lock and allocate nothing.
  The crate no longer has normal dependencies on Core or Utils.

## [0.14.0] - Unreleased

### Migration from 0.13

- Dependencies: move every cohort crate to `0.14` (`moirai-runtime`,
  `moirai-core`, `moirai-executor`, `moirai-scheduler`, `moirai-transport`,
  `moirai-sync`, `moirai-async`, `moirai-pal`, `moirai-iter`,
  `moirai-parallel`, `moirai-metrics`, `moirai-gpu`, `moirai-utils`,
  `moirai-tls`, `moirai-http`), and `moirai-async-macros` and `moirai-crypto`
  to `0.13`.
- aequitas: move your own `aequitas` dependency to `0.12`. `RateLimiter::new`
  takes an aequitas `0.12` `Frequency`, and `moirai_core::bytes` re-exports the
  aequitas `0.12` `Information` and `Byte` types.
- Cargo features: drop `mnemosyne-memory`, `encryption`, `compression`, `local`
  and the subcrate `parallel` features from your feature lists (they did
  nothing); use the `mnemosyne` feature where you want Mnemosyne.
- `moirai_utils::{simd, SimdScalar, SimdReal, has_native_vector_path,
  SimdCounter, global_simd_counter}` are gone: use `moirai_iter::simd_iter` or
  a dedicated SIMD crate.
- Executor config: delete uses of `PreemptionConfig`, `MemoryConfig`,
  `SMALL_POOL_SIZE`/`MEDIUM_POOL_SIZE`/`LARGE_POOL_SIZE`,
  `ExecutorConfig::{preemption, memory}` and
  `ExecutorBuilder::{preemption_config, memory_config}`; none of them was read.
- `moirai_iter` execution contexts return `Result<_, ExecutionError>` instead of
  `Result<_, Box<dyn Error + Send + Sync>>`; `ExecutionError` is
  `#[non_exhaustive]`, so match `Err` with a wildcard arm.
- `AsyncIterator`: replace `.into_vec()` with `.collect::<Vec<_>>().await`;
  implement `poll_next` for custom sources; `collect` targets need
  `FromIterator`; types that name `AsyncMap`, `AsyncFilter`, `AsyncForEach`,
  `AsyncFold` or `AsyncReduce` gain a `Fut` parameter, and `ParAsyncMap`/
  `ParAsyncFilter` closures are named through `ParMapFn`/`ParFilterFn`.
- `moirai_iter::windows::WindowsMut` is removed: iterate by index or use
  `chunks_mut` for non-overlapping windows.
- `ExternalLinks::new` rejects non-canonical HTTPS URLs: pass the canonical
  WHATWG form (lowercase scheme and host, no default `:443`, a `/` path, no dot
  segments).
- `moirai-crypto`: move to `0.13`. Peers presenting RSA keys under 2048 bits
  now fail verification, and a certificate configured with a key it does not
  belong to now fails at setup instead of at the peer.
- `#[moirai_async::main]` goes only on `async fn main()` with no arguments,
  parameters or generics.
- `moirai-metrics`: `PrometheusExporter::export` and `counter`/`gauge`/
  `histogram` panic on colliding or reserved names; use `try_export` and
  `try_counter`/`try_gauge`/`try_histogram` to get an error instead.
- `moirai_core::memory::MapOutput` is deprecated: a build with `-D warnings`
  that names it fails. Use `HybridExecutor::map_collect_chunks_or_inline`.
- `moirai-pal` in the browser rejects a file larger than
  `Number.MAX_SAFE_INTEGER` bytes instead of reporting an inexact size.
- Log filters on the timer driver target `moirai_pal::timer::driver` instead of
  `moirai_async::timer::driver`.

### Breaking

- `moirai-crypto` `0.13.0` (minor): the provider now refuses inputs that
  `0.12.1` accepted. RSA signature verification rejects moduli under 2048
  bits, and because signing keys report their public key, rustls's
  `with_single_cert` and `with_client_auth_cert` fail with `KeyMismatch` for a
  certificate that does not belong to its key.
- `moirai-async-macros` `0.13.0` (minor): `#[moirai_async::main]` now rejects,
  at compile time, attribute arguments, a non-`async` function, a function not
  named `main`, and a `main` with parameters or generic parameters; `0.12.0`
  accepted these silently. It now keeps `main`'s return type (`Result`,
  `ExitCode` or any `Termination`) and moves the body into the executor.
- The workspace moves to aequitas 0.12.0, the first release with the `Byte`
  unit and exact integer construction. `moirai-async`'s `RateLimiter::new`
  takes the aequitas 0.12 `Frequency`, so its callers move to aequitas 0.12
  too.
- **0.14.3 roadmap step**: `moirai_iter` execution contexts (`ExecutionContext`,
  `ParallelContext`, `AsyncContext`, `HybridContext`) return
  `Result<_, ExecutionError>` instead of `Result<_, Box<dyn Error + Send + Sync>>`.
  None of them can fail today, so `ExecutionError` has no variants (the
  `Result` is the size of its value and needs no allocation). It is
  `#[non_exhaustive]`, so match `Err` with a wildcard arm. The
  `MoiraiIterator` combinators no longer carry `expect` calls for errors that
  cannot occur.

- **#801** (ADR 0018 accepted): `AsyncIterator` is poll-driven.
  `into_vec` is replaced by the required
  `poll_next(self: Pin<&mut Self>, cx) -> Poll<Option<Item>>`, with
  provided `size_hint` and `next`. Adapters pull lazily and poll user futures
  in place, so no adapter calls `block_on` inside `poll` (a pipeline driven in
  `join!` beside the future that completes its items no longer deadlocks),
  terminals run no user code until first polled, and `take`/`skip` stop
  pulling once satisfied. `AsyncMap`, `AsyncFilter`, `AsyncForEach`,
  `AsyncFold` and `AsyncReduce` gain a `Fut` type parameter and store the
  in-flight future inline instead of boxing one per item; closures may be
  `FnMut` and no longer need `Sync`, `Unpin` or `'static` futures. `collect`
  targets need `FromIterator` (as `Iterator::collect` does) instead of
  `Default + Extend`, which lets a `Vec` target take the buffer without a copy.
  `ParAsyncMap`/`ParAsyncFilter` name their closure through the new
  `ParMapFn`/`ParFilterFn` traits. Migration: replace `.into_vec()` with
  `.collect::<Vec<_>>().await`, and implement `poll_next` for custom sources.

- **#780**: Removed unused placeholder executor config surface (`PreemptionConfig`,
  `MemoryConfig`, `SMALL_POOL_SIZE`, `MEDIUM_POOL_SIZE`, `LARGE_POOL_SIZE`,
  `ExecutorConfig::{preemption, memory}`, and
  `ExecutorBuilder::{preemption_config, memory_config}`), which defaulted to
  enabled without being read anywhere in the workspace.
- **#777**: `ExternalLinks::new` now rejects non-canonical WHATWG HTTPS URLs
  (uppercase scheme/host, default `:443`, zero, or leading-zero ports, missing
  `/` path, dot segments, unescaped `'` in queries, percent-encoded hosts, and
  non-canonical IPv4/IPv6 literals) instead of admitting entries that can never
  byte-match WebKit's `absoluteString`.
- **#796**: Removed unused placeholder `moirai_iter::windows::WindowsMut`
  (overlapping mutable slices cannot soundly implement `Iterator`).
- Removed phantom no-op Cargo features (`mnemosyne-memory`, `encryption`,
  `compression`, `local`, and subcrate `parallel = []`) that gated zero `cfg`
  sites across workspace crates; use `mnemosyne` directly where optional
  Mnemosyne integration exists.
- Removed `moirai_utils::{simd, SimdScalar, SimdReal, has_native_vector_path, SimdCounter, global_simd_counter}` and the `simd_benchmarks` target (Wave R4, superseded by dedicated SIMD crates; iterator SIMD remains in `moirai-iter::simd_iter`).

### Added

- `moirai-runtime`: re-exports `TaskStatus` and `TaskStats` from
  `moirai-core`, and `TaskManager` (already in `moirai::prelude`) at the crate
  root. `Moirai` implements `TaskManager`, so
  `runtime.task_status(id)` and the status it returns can be named without a
  direct `moirai-core` dependency.
- **0.14.12 roadmap step (#848 step 1)**: `moirai_pal::event_wait`, the
  presentation-free seam a GUI event loop uses to make Moirai work progress
  (ADR 0096). `EventWait` is a thread-bound wait that ends on a wake or, on
  Windows, on input in the thread's message queue
  (`MsgWaitForMultipleObjectsEx` with `QS_ALLINPUT` beside an auto-reset
  event), with an optional deadline; it returns `WaitOutcome::Woken`,
  `OsInput` or `TimedOut`. `WakeHandle` (and the `Waker` from it) ends the
  wait from any thread, so reactor readiness, timer deadlines and channel
  wakes all reach the GUI thread. `WakeHandle::from_target` wraps a foreign
  loop's wake primitive (winit's `EventLoopProxy`, an AppKit run-loop
  source) through the `WakeTarget` trait. `NativeWindow::wait_events` and
  the WebView2 pump now wait through the seam; their bounds and results are
  unchanged.
- `moirai-executor`: `HybridExecutor::spawn_compute(priority, locality_hint,
  func)` spawns a closure on the compute workers and returns its handle,
  without the `Task` wrapper and task context that `spawn` needs.
- **0.14.11 roadmap step (TLS and HTTP)**: Moirai-owned newtypes for every
  `rustls`, `rustls-pki-types` and `futures-rustls` type on the
  `moirai-tls` and `moirai-http` public API. Each wraps the raw type and
  converts both ways (`from_rustls`/`into_rustls` and `From`), so existing
  code keeps working and new code need not name `rustls`. The raw
  re-exports (`moirai_tls::rustls`, `ServerName`, the `TlsStream` alias)
  are unchanged and move behind a `rustls-compat` feature in 0.21.0. No
  existing signature changed; every new item has a doctest.
  - `moirai-tls`: `TlsServerName` (DNS names, IP literals and bracketed
    IPv6), `TlsCertificate` and `TlsPrivateKey` (DER or PEM; the key's
    `Debug` prints no key material), `TlsRootStore` (empty or the Mozilla
    roots), `TlsClientConfig` and `TlsServerConfig` (Moirai provider, safe
    default protocol versions, ALPN), `TlsClientStream` over the
    `TlsStream` alias, and a typed `TlsError` with `TlsErrorKind` that
    converts into `io::Error`. Moirai-typed forms beside the raw ones:
    `TlsConnector::handshake` (beside `connect`),
    `TlsConnector::from_client_config` and `From<TlsClientConfig>`
    (beside `from_config`), and `TlsClientConfig::with_roots` (beside
    `client_config_with_roots`). New server side: `TlsAcceptor` and
    `TlsServerStream`, so a server and a client can be built from Moirai
    types alone.
  - `moirai-http`: `Conn::from_tls`, `Conn::into_tls`, `Conn::is_tls` and
    `From<TlsClientStream<TcpStream>>` for `Conn`, the Moirai-typed forms of
    the `Conn::Tls` variant. HTTPS connections now parse host names through
    `TlsServerName`.
  - Loopback tests build the server and client configs from Moirai types
    only (`moirai-tls/tests/moirai_types.rs`,
    `moirai-http/tests/https_moirai_types.rs`). QUIC's public `rustls`
    uses are not covered yet.
  - `TlsClientConfig::with_alpn_protocols` and
    `TlsServerConfig::with_alpn_protocols` return `Result` and reject, with
    the new `TlsErrorKind::InvalidAlpnProtocol`, an empty protocol name, a
    name over 255 bytes, or a list whose encoding (each name plus its length
    byte) exceeds 65,535 bytes. `rustls` does not check these: an empty name
    panics its encoder in debug builds and an oversized one corrupts the
    `ClientHello`.
  - `TlsPrivateKey` wipes its key bytes on drop (and is `ZeroizeOnDrop`),
    including every clone; `into_rustls` hands them over unwiped.
    `from_der` wipes a rejected buffer, and `from_pem` wipes decoded
    sections that are not the key. The base64 scratch buffer inside
    `rustls-pki-types`' PEM reader is outside Moirai's reach. `moirai-tls`
    now depends on `zeroize` 1.
  - `TlsClientStream::peer_certificates` and
    `TlsServerStream::peer_certificates` return the peer's chain as
    `TlsCertificate` copies, without `into_rustls`.
  - Lockfile: `rustls` 0.23.46 → 0.23.47; `rustls-pki-types` 1.15.1 →
    1.16.0, which strips a trailing dot from DNS server names and rejects a
    name whose final label is a hex number; `rustls-webpki` 0.103.16 →
    0.103.17, which adds SCT parsing.
  - `Conn::connect`'s error for an invalid host name now reads
    "invalid TLS server name: invalid dns name" (previously
    "invalid dns name").
- **0.14.5 roadmap step**: constructors, builders and getters for the
  public config and stats structs, so 0.16.0 can make their fields private
  and mark them `#[non_exhaustive]` without stranding callers. Fields and
  existing `new()` functions are unchanged; every new builder or constructor
  has a doctest.
  - `moirai-core`: getters on `ExecutorConfig`, and `ExecutorBuilder::config`
    and `into_config` so the existing builder can produce one; `with_*`
    setters and getters on `CleanupConfig` and `ChannelConfig`; getters on
    `ChannelStatistics`; `TaskStats::new` with `with_start_time`,
    `with_completion_time` and `with_elapsed`, plus getters;
    `ExecutorStats::new` and getters (`metrics` feature).
    `TaskBuilder::from_id` and `TaskBuilder::from_context` build a task
    without the placeholder `TaskId(0)` that `new()` uses. The new
    `platform::TickInstant`, available with and without `std`, is a tick
    with `from_ticks`/`ticks` for a caller-supplied clock reading; the
    `no_std` `platform::Instant` is now an alias of it, so code that
    supplies its own clock compiles the same when another crate enables
    `moirai-core/std`.
  - `moirai-executor`: read accessors on `ExecutorMetrics` and
    `ExecutorMetrics::snapshot`, returning the new `ExecutorMetricsSnapshot`;
    `RetentionPolicy::new` and getters; getters on `ScheduleMetrics`,
    `RouteSummary` and `TaskMetadata`. The executor builds `TaskStats` and
    `ExecutorStats` through the new constructors.
  - `moirai-async`: `with_*` setters and getters on `TcpServerConfig`;
    getters and `snapshot` on the atomic `ServerStats` and `UdpStats`
    (`TcpListener::stats` and `UdpSocket::stats` use them);
    `ConnectionStats::new`; getters on `ConnectionInfo`, `ConnectionStats`,
    `TcpServerStats`, `UdpSocketStats`, `ExecutorStats` and `FileStats`.
  - `moirai-http`: `ServerConfig::with_max_connections`,
    `with_max_header_count` and `with_request_timeout`, and
    `WebSocketConfig::with_max_header_count`, `with_handshake_timeout` and
    `with_frame_timeout`, with matching getters, beside the existing typed
    byte-size setters.
  - `moirai-transport`: `RemoteTaskServerStats::new` and getters.
  - `moirai-pal`: `with_*` setters and getters on `UdpBufferConfig`,
    `UdpConfig` and `FileOpenOptions`; getters on `UdpBufferSizes` and
    `ReactorMetrics`.
- `moirai-runtime`: `Moirai` implements `TaskManager` (`cancel_task`,
  `task_status`, `wait_for_task`, `task_stats`), delegating to its executor,
  and the prelude re-exports `TaskManager` (ADR 0084, recovered from the held
  `rescue/moirai-moirai-618-task-lifecycle` branch, #791).
- `moirai-core`: `TaskHandle<T>` implements `Future` with
  `Output = Option<Result<T, TaskError>>`, the value `join` returns. An async
  parent awaits its children instead of blocking its worker, so a parent on a
  one-worker runtime can await a child that needs that worker. A pending poll
  may be followed by `join`. After an await takes the result, `is_finished`
  stays true and polling again or `join` returns `None` (ADR 0083, recovered
  from the held `codex/task-lifecycle` branch, #791).
- `moirai-utils`: `ResultCell::take_waiter` takes a parked waiter back without
  waking it, and `ResultCell::register_owned` registers a waiter by value so a
  caller that built a fresh one does not clone it twice. Both are `unsafe`
  consumer operations under the same contract as `register`. The cell's waiter
  machine now compiles once per waiter type instead of once per result type.
- Typed byte budgets (aequitas#223). `moirai_core::bytes` adds `ByteSize`,
  aequitas `Information` stored as an exact integer bit count, with
  `byte_size`/`try_byte_size` and `byte_count`/`byte_count_u64`. Every public
  byte budget now has a typed form beside its raw count: `ServerConfig` and
  `WebSocketConfig` `max_*_size` getters and `with_max_*_size` setters,
  `HttpClient::set_max_response_size`/`max_response_size`,
  `codec::read_response_within`,
  `ShardedResourcePool::with_byte_budget`/`byte_budget`,
  `PerformanceMetrics::memory_used`, `units_per_task_of` and
  `unit_task_size`, `WebSocketLimits::with_message_size`/`max_message_size`,
  `WebLocation::parameter_within`, `WebFile::byte_size` and `DroppedFile::size`.
  Getters return `Result`, since a raw `usize::MAX` "no limit" is above
  `MAX_BYTES` on 64-bit targets. The raw forms stay undeprecated until
  0.15.0, so a downstream `-D warnings` build does not break on a patch
  update.
- Typed byte budgets, audit completion (roadmap 0.14.10). The remaining
  public byte counts outside QUIC gain `ByteSize` forms beside the raw ones:
  - `moirai-pal`: `UdpBufferConfig::with_receive_size`/`with_send_size`, which
    take `Option<ByteSize>` so `None` clears a request back to the kernel
    default (the raw `NonZeroUsize` setters cannot), and reject zero, partial
    or oversized sizes with `InvalidInput`; `UdpBufferConfig::receive_size`/
    `send_size` and `UdpBufferSizes::receive_size`/`send_size` getters.
  - `moirai-core`: `SharedMemory::create_sized`, `open_sized` and (Unix)
    `create_with_mode_sized`, rejecting an unusable size as
    `IpcError::InvalidArgument`.
  - `moirai-sync`: `ShardedResourcePool::take_at_least_size` and a provided
    `SizeBounded::byte_size`.
  - `moirai-async`: `data_received`/`data_sent` on `ServerStats`,
    `TcpServerStats`, `UdpStats`, `UdpSocketStats` and `ConnectionInfo`;
    `data_read`/`data_written` on `ConnectionStats` and `FileStats`;
    `ConnectionStats::from_data` and `ConnectionPool::record_data`.
  Getters return `Result`, since a raw counter or request can exceed
  `MAX_BYTES`. Left raw on purpose: element counts, I/O transfer counts
  (`read`/`write` return values, `Payload::len`), `pub const` limits, the
  `moirai-parallel` `unit_bytes` kernel arguments (`units_per_task_of` is their
  typed planning entry), `moirai-utils` (below `moirai-core`), and the
  presentation surface leaving in #848 (WebView bridge, canvas, Win32).
- `moirai-executor`: `HybridExecutor::map_collect_chunks_or_inline` collects
  ordered parallel output straight into one allocation, running each chunk
  closure exactly once. `moirai-parallel` (`map_collect_*`,
  `par_partition_map*`) and the `moirai-iter` borrowed and zero-copy parallel
  maps use it in place of the hidden `moirai_core::memory::MapOutput`, which is
  now deprecated and leaves the public surface in 0.15.0.
- `moirai-executor`: `ExecutorBuilder::try_build` returns
  `Result<HybridExecutor, ExecutorError>`; `build` keeps its boxed error and
  now forwards to it. `ExecutorBuilder::new` reads the cached
  `logical_parallelism` instead of probing the CPU topology on every call.
  Admission no longer generates its class-independent parts (the blocking
  lane and the compute-worker queue) once per work class.
- **#914** `moirai-executor`: `for_each_indexed_or_inline` and
  `map_reduce_indexed_or_inline` on `ThreadScheduler`, `HybridExecutor`, the
  `DataParallel` seam (provided methods) and the `moirai` runtime. They run the
  work on the calling thread when the scheduler is shutting down instead of
  returning `ShuttingDown`, so a synchronous caller needs no fallback of its
  own. `moirai-parallel`, the `moirai-iter` parallel paths and the Melinoe
  driver use them, which removes their per-site fallbacks and the identity
  clone `moirai-parallel` kept for one.
- `moirai-parallel`: fallible `try_` forms of the element-wise, reduction,
  collect and scope operators (`try_for_each_with`, `try_for_each_mut_with`,
  `try_enumerate_with`, `try_enumerate_mut_with`, `try_for_each_index_with`,
  `try_map_reduce_with`, `try_fold_reduce_with`, `try_reduce_index_with`,
  `try_map_collect_with`, `try_map_collect_index_with`,
  `try_map_collect_mut_with`, `try_scope`), and of the chunk, unit-task and
  Melinoe partition operators (`try_for_each_chunk_*`, `try_for_each_unit_task_*`,
  `try_par_partition_*`; the multi-buffer form returns the new
  `TryChunkBuffersError`). They return the executor's error,
  chiefly `SpawnFailed(Panicked)` for a panicking closure, where the plain
  forms panic; the plain forms now say so under `# Panics`.

### Changed

- Versions: the cohort publishes as `0.14.0` (crates.io had `0.13.0`, or
  `0.12.1` for `moirai-runtime` and `moirai-utils` and `0.12.0` for
  `moirai-tls` and `moirai-http`). `moirai-async-macros` moves to `0.13.0`
  (breaking, above). `moirai-crypto` moves to `0.13.0` (breaking, above;
  also adds `base64_decode_array`, SHA-512 RSA verifiers, provider-owned ECDSA
  verification, SEC1 key parsing and a Moirai-owned X25519; its public rustls
  `0.23` dependency is unchanged). `moirai-stream` stays `0.12.0`: its
  sources are unchanged since that release. `moirai-quic` is released
  separately (see its section below).
- `moirai-executor`: scheduled jobs compile only the storage branch each job
  type takes (inline or boxed), and a caught panic payload is dropped by one
  shared function instead of one copy per job. The `basic_usage` example
  drops from 25,553 to 23,121 LLVM lines and `book_task_spawning` from
  21,243 to 19,103 (release, LTO off); spawn timings are unchanged.
- Docs: the book's task-handle, async-task, and runtime chapters, the task
  spawning example, the `moirai-runtime` README, and the task-results migration
  guide describe the current contracts: awaiting a `TaskHandle` yields the same
  `Option<Result<T, TaskError>>` as `join`, cancellation goes through
  `TaskManager::cancel_task`, deadline waits end only the wait, and shutdown
  cancels parked async tasks. Examples that named a nonexistent
  `TaskHandle::cancel`, `TaskError::RuntimeShutdown`, `TaskStatus::Pending`, or
  `then`/`inspect` combinators on `TaskExt` are removed, and the book snippets
  now compile under `mdbook test`.
- `moirai-executor` (performance): handle-bearing `spawn_async` and its
  completion no longer take a process-wide lock. The executor retained each
  live async task in one `Mutex<HashMap<u64, Waker>>` (SipHash, never shrunk,
  plus a shared weak link bumped on every spawn and completion); it now
  publishes the retention, one strong reference, in a word beside the task's
  registry slot with one store, and settlement releases it with one exchange.
  `cancel_task` reaches it through its existing registry lookup, and shutdown
  walks the resident blocks. A block allocates these words only once it holds
  a retained task and retires only after they are released. ADR 0084's
  semantics are unchanged: retention until settlement, the shutdown sweep,
  cancellation wakes, no waker or destructor under a lock, and settlement
  releasing retention last. The new `async_spawn_producers` benchmark
  (4 workers, 2,048 ready tasks per producer, three interleaved runs, median)
  moves from 366 to 419 K tasks/s with one producer, 528 to 685 K with four,
  and 625 to 835 K with eight; the run ranges do not overlap. Each async
  task's state grows by 8 bytes, the type-erased header the retention word
  points to; detached tasks carry it too. A new
  `loom_async_retention` model checks the admission, release, and block
  retirement handoffs (ADR 0084, implementation notes).
- `moirai-executor`, `moirai-runtime`: shutdown, `shutdown_timeout` and
  executor drop now cancel async tasks that are still parked, so their
  handles resolve to `TaskError::Cancelled` instead of staying unresolved.
  A graceful shutdown that waits for parked work to finish must finish or
  cancel that work before shutting down (ADR 0084).
- `moirai-pal`: pending native `Timer`s share one process-wide deadline heap
  served by a single worker thread, started on the first pending poll,
  instead of spawning one detached thread per timer (256 pending timers held
  256 threads, now 1). A worker spawn failure is the `io::Error` that
  `Timer::poll` returns, and the next poll retries. Dropping a pending timer
  releases its waker before `drop` returns (unless the driver is already
  firing it, in which case the driver wakes and drops it once), a new timer
  wakes the worker only when it becomes the earliest deadline, and
  cancelled entries are
  compacted before their deadlines. `Timer::until`, `Timer::reset`,
  `Timer::reset_at`, `MAX_TIMER_DURATION`, `clamped_deadline` and the
  `timer::diagnostics` subscription are new public items
  (MOI-PAL-TIMER-FANOUT-001).
- `moirai-async`: `Delay` (and so `Timeout`, `Interval` and `RateLimiter`)
  is built on `moirai_pal::timer::Timer`; the async crate no longer owns a
  second timer driver. `timer::diagnostics` and `timer::MAX_TIMER_DURATION`
  are re-exports from `moirai-pal`. The driver's tracing events now use the
  target `moirai_pal::timer::driver` instead of `moirai_async::timer::driver`,
  and are emitted whether or not `moirai-async`'s `tracing-compat` feature
  is enabled, since `moirai-pal` always depends on `tracing`.
- `moirai-parallel`: `scope` and `try_scope` keep only a small adapter per
  body. Lane selection, the shutdown fallback and the caller-lane drain take
  the body as one `dyn` call and are generated once, so each distinct body
  costs about 170 LLVM lines instead of about 460, with timings unchanged.
- `moirai-executor`: the indexed fan-out, the indexed map/reduce and the
  scheduler scope keep only their per-item loop generic. Their chunk
  orchestration takes that loop as one `dyn` call per chunk, so it is
  generated once per work class (and result type) instead of once per
  closure. A probe binary using the common `moirai-parallel` and `moirai-iter`
  operators drops from 54,687 to 37,132 LLVM lines and from 1,173,504 to
  1,069,784 bytes, with no measured slowdown.
- `moirai-iter`: the execution contexts, `ParallelIter::reduce` and the
  parallel iterator's split drive keep only their per-item loops generic.
  `ParallelContext`'s chunk fan-out, `AsyncContext`'s blocking-lane batches,
  the per-chunk reduce and the two-branch join take the caller's work as one
  `dyn` call per chunk or branch, so they are generated once per item and
  result type, or once in all, instead of once per closure. The owned map,
  filter and reduce loops are shared by all three contexts and by the inline
  and chunked paths. A probe binary that drives the three contexts, the
  `MoiraiIterator` facade, `ParallelIter` and four `ParallelIterator`
  pipelines with several closure and item types drops from 141,792 to 88,379
  LLVM lines (85,266 from 132,100 in release) and from 1,392,544 to 1,332,288
  bytes; `moirai-iter`'s own library grows from 11,588 to 14,597 lines for the
  shared orchestration. Allocation counts are unchanged. On a 4-core Linux
  host the `execution_context_comparison`, `iter_ops_parallel_comparison` and
  `parallel_iterator_regression` Moirai rows move by -16% to +5%, within
  run-to-run noise, and a 100,000-item `ParallelContext` and `AsyncContext`
  map, filter and reduce stay within their run ranges. Panic propagation is
  unchanged and now has tests for the chunked filter and reduce, the per-chunk
  reduce, the split drive and a panicking async batch.
- `moirai-iter`: the rest of the parallel iterator's split drive and of the
  context chunking is generated once per item or result type instead of once
  per pipeline or type pair. Each split half is a claim-once branch behind one
  `dyn` call, so the lock that lets the shutdown fallback reclaim the left
  half now lives in the non-generic join, and the owned vector split is keyed
  by the element type. `ParallelContext` and `AsyncContext` share one chunk
  runner keyed by the item type and one set of result slots keyed by the
  result type; `AsyncContext`'s blocking-lane batches drop their per-batch
  `Mutex`. `ParallelIter::reduce` clones the identity on each lane and finds
  its chunk by index, so it no longer builds an identity vector or a chunk
  list: n clones and two allocations fewer per call. A panicking identity
  `Clone` now surfaces as the fan-out's partial-execution panic, as a
  panicking reducer already did. A release probe binary with 43 parallel
  iterator pipelines over four item types and ranges, nine `ParallelContext`
  and six `AsyncContext` calls, and seven `ParallelIter` map and reduce calls
  drops from 113,616 to 84,054 LLVM lines (130,541 to 91,259 in debug) and
  from 958,295 to 890,171 bytes of text; `moirai-iter`'s own library goes
  from 19,318 to 19,433. The split drive of a map-and-reduce pipeline goes from 696 to 322
  lines, the probe's `Mutex` code from 10,955 to 210, an `AsyncContext` type
  pair from about 500 lines to a 10-line wrapper over shared helpers, and a
  `ParallelIter::reduce` item type from 269 to 182. Allocation counts do not
  increase, and new allocation-ceiling tests pin the split drive, both
  contexts and `ParallelIter::reduce`. On a 4-core Linux host, four
  interleaved rounds of the `parallel_iterator_regression`,
  `execution_context_comparison` and `iter_ops_parallel_comparison` Moirai
  rows move by a median of +0.6%, with every row inside run-to-run noise
  (rows whose code did not change move by up to 7%). Paired 100,000-item runs
  of the contexts (40 rounds) move by +0.7% to +2.1%, and split drives at
  2,048 items (30 rounds) by +2.0% to +4.2%, with the new build faster in 12
  to 19 of the rounds, so neither direction is significant. Order and
  early-exit behaviour are unchanged; panic propagation is unchanged except
  for the identity-`Clone` panic noted above.
- `moirai-iter` (performance, #909): the lazy `AsyncIterator` (#908) closes
  its ready-pipeline gap. A user future that is ready on its first poll is
  written, polled and dropped in place without the adapter marking a slot in
  flight (an `Option<Fut>` set, poll and clear became one write and poll).
  The crate's sources, `map`, `filter`, `take`, `skip`, `enumerate` and `zip`
  push ready items through a crate-internal drain loop, so `collect`,
  `fold` and `for_each` keep the cursor and counts in registers instead of
  re-checking every adapter per item; a pending future still stops the
  drain where `poll_next` would. `collect` writes into the source vector in
  place, as `std` does, when the chain is `into_async_iter()` behind those
  one-in, at-most-one-out adapters and the output has the source item's
  layout; the result reuses the source allocation. `par_map`, `par_filter` and
  the retained ordered buffer now forward `size_hint`, so a second parallel
  stage and the final `collect` presize, and the retained ready-bit scan
  walks whole words. No adapter blocks in `poll`, nothing runs before the
  first poll, and nothing allocates per item. `async_iterator_comparison`
  Moirai rows (4-core Linux VM, criterion medians over three or four runs,
  before and after): ready pipeline 119.5 to 35.8 µs (the pre-#908 eager
  code measures about 35.5 µs on the same host; most of the gap was the
  second 256 KiB output buffer, which glibc returned to the OS and
  page-faulted back on every iteration), take/skip 41.8 to 17.6 µs,
  enumerate/zip 122.0 to 96.4 µs, bounded yield 1,701.7 to 1,458.0 µs.
  Callgrind instructions per item, input clone included: ready 29.5 to 21.5,
  take/skip 20.9 to 14.8, enumerate/zip 54.0 to 46.0, bounded yield 1,576
  to 1,079. `AsyncVecIter` now owns the vector's allocation and a read
  cursor directly so the in-place path can reuse it; its destructor lives on
  a type-erased inner buffer, which keeps `std::vec::IntoIter`'s dropck
  behaviour (an iterator of `&T` may outlive the borrowed data) at the cost
  of one word (`size_of::<vec::IntoIter<T>>()` plus one pointer). In-place
  `collect` shrinks its result when over half of the source capacity is
  unused, as the copying `collect` did, so a short `take`/`skip` window does
  not hold the whole source allocation.
- `moirai-core`'s `MpmcChannel` compiles its element-type-free half once.
  The mutex (now guarding a non-generic control block), both condvars, the
  close flag and the waiter counts moved into non-generic `MpmcLock` /
  `MpmcWaiters`, driven through an `MpmcSignals` view: handle clone/drop and
  close fan-out, the bounded park rounds (register, fence, retry, park) and
  the unbounded wait loop take the element operation as a `&mut dyn FnMut`
  attempt or `&dyn Fn` predicate and are emitted once in `moirai-core`; the
  ring push/pop, the deque push/pop and the spin loops stay per `T`. The
  unbounded deque now sits beside the mutex in an `UnsafeCell` reached only
  through a guard-carrying `Locked` view, laid out (`repr(C)`) on the mutex
  word's cache line. A probe instantiating eight element types: per-`T`
  LLVM lines naming the MPMC channel 2,134 to 1,202, whole-probe marginal
  per `T` 3,646 to 2,722 (plus 729 lines once in `moirai-core`). Uncontended
  bounded `try_send`+`try_recv` 22.4 to 19.8 ns and `send`+`recv` 26.3 to
  22.5 ns (the notifier's fence-and-load is now inlined; its lock-and-signal
  tail is cold); unbounded paths unchanged within noise. The unbounded path's
  never-taken capacity wait was dropped (`new` routes every capacity to the
  ring). No public API change.
- `moirai-executor` (code size): closure spawns (`spawn_fn`, `spawn_compute`,
  `spawn_blocking`, `spawn_detached`, and `Task` spawns) settle through one
  non-generic routine that runs, discards, and publishes each closure through
  a small per-closure table; publication compiles once per output type.
  Before, each closure type compiled its own settlement, cancellation, and
  publication. LLVM lines (release, LTO off) per spawned closure type in the
  new `spawn_monomorphization_probe` example: 813 to 650; the probe drops from
  70,588 to 66,975 lines and `book_task_spawning` from 17,561 to 16,832.
  Settlement makes two indirect calls per task; spawn-join, blocking, and
  1,000-task spawn timings stay within run-to-run noise (median of five
  alternating runs: `moirai_spawn_join_ready` 16.2 to 13.7 µs,
  `hybrid_spawn_blocking_ready` 27.3 to 29.6 µs, `moirai_spawn_blocking_ready`
  27.7 to 27.2 µs).
- `moirai-executor` (code size): `spawn_async` and `spawn_async_detached`
  compile only the future state's allocation per future type. Registration,
  retention publication, the shutdown-race cancellation, the first poll's
  admission, and releasing a refused task's retention run once for every
  future type through the task's type-erased retention table. LLVM lines
  (release, LTO off) per spawned future type in
  `spawn_monomorphization_probe`: 2,244 to 2,038; the probe drops from 66,975
  to 63,765 lines and `book_task_spawning` from 16,832 to 16,526. Spawn
  timings stay within run-to-run noise (median of four alternating runs:
  `moirai_spawn_async_ready` 13.7 to 14.6 µs, `moirai_spawn_async_wake_once`
  16.1 to 15.2 µs; best 2,000-task `spawn_async` batch 710 to 743 ns per
  task).
- `moirai-executor` (code size): every async poll job is now one job type.
  The queued job owns a type-erased strong reference to its task and reaches
  the task's poll through a `poll` entry in the task's retention table, so
  the scheduler's job storage, execution, and drop code compile once instead
  of once per future type. Each poll cycle makes two indirect calls (taking
  the job's reference and polling). LLVM lines
  (release, LTO off) per spawned future type in
  `spawn_monomorphization_probe`: 2,038 to 1,620; the probe drops from 63,765
  to 57,496 lines and `book_task_spawning` from 16,526 to 16,109. Median of
  four alternating runs: `moirai_spawn_async_ready` 15.4 to 11.3 µs,
  `moirai_spawn_async_wake_once` 15.0 to 13.0 µs, 1,000-task
  `async_tasks/moirai_async` 2.26 to 2.06 ms (within run-to-run noise).
- `moirai-executor` (code size): an async task's state splits into a header
  that does not depend on the future type (phase word, lifecycle token,
  metrics, retention, scheduler handle) and the future, its result sender,
  and its type-erased table. Phase transitions, wake and enqueue bookkeeping,
  lifecycle consumption, and retention release are header methods compiled
  once per scheduler; a refused wake settles its task through a new
  `complete` table entry. Only the poll loop, dropping the future, and
  publishing its output compile per future. The state stays 104 bytes for a
  ready `u64` future (an earlier layout of the split grew it to 112 bytes and
  tripled batched `spawn_async` cost). LLVM lines (release, LTO off) per
  spawned future type in `spawn_monomorphization_probe`: 1,620 to 1,245; the
  probe drops from 57,496 to 51,938 lines and `book_task_spawning` from
  16,109 to 15,841. Best 2,000-task `spawn_async` batch over six alternating
  runs: 930 to 930 ns per task; `moirai_spawn_async_ready` median 13.7 to
  13.0 µs.
- `moirai-utils` (code size): the `oneshot` channel's waker machine
  (registration, waker clearing, unlock, the lock CAS, the peer-waker take and
  the value-free sender drop) is a set of free functions over the state word
  and waker slots, with the half's bit roles as const parameters, instead of
  `Channel<T>` methods. It is generated once per half rather than once per
  payload type, and the channel layout is unchanged. A probe instantiating
  five payload types drops from about 1,290 to about 760 oneshot LLVM lines per
  type (6,473 to 4,873 in all, release without LTO); paired criterion runs of
  send/try-recv, register/send/poll, poll-closed/drop-receiver and
  register/drop-sender (before vs after, six, two, two and two rounds) read
  40.1 vs 40.6 ns, 71.3 vs 71.7 ns, 62.1 vs 59.8 ns and 58.4 vs 58.0 ns.
- `moirai-core` (code size): `TaskHandle`'s blocking wait (the spin, the
  thread registration and the park loop) and its waker registration run
  through one value-free view of the result cell, so they are generated once
  instead of once per output type; `join` and `poll` keep one result take
  each. The completion protocol and its orderings are unchanged: the wait
  returns on the `Acquire` completion load and the take is the same
  `READY -> TAKEN` transition. A probe instantiating five output types drops
  from about 580 to about 465 handle LLVM lines per type, and
  `book_task_spawning` by 238 lines (release without LTO). Paired
  criterion runs (before vs after, three rounds) read 39.7 vs 38.0 ns for a
  ready join, 52.3 vs 49.0 ns for send-then-join, 69.0 vs 64.0 ns for
  poll/send/poll and 55.0 vs 54.3 ns for poll-then-drop; the
  `result_handle_diagnostics` direct ready and send-then-join rows read
  37.7 vs 36.7 ns and 47.3 vs 47.7 ns.
- The 15-crate core/runtime/network cohort (`moirai-core`,
  `moirai-executor`, `moirai-scheduler`, `moirai-transport`, `moirai-sync`,
  `moirai-async`, `moirai-pal`, `moirai-iter`, `moirai-parallel`,
  `moirai-metrics`, `moirai-gpu`, `moirai-runtime`, `moirai-utils`,
  `moirai-tls`, `moirai-http`) publishes as `0.14.0`. Main carried the
  `1.0.0-rc.1` label for a while, but it was never published; this release
  relabels it (see `docs/roadmap-1.0.md`).
- **Wave R5 (Modularity & Test Hygiene, `#879`–`#882`)**:
  - Guarded live warmup calls behind `--list` in
    `benchmarks/benches/process_server_routed_execution.rs` (`#879`).
  - Extracted inline test modules from `moirai-async/src/executor/core.rs`,
    `moirai-async/src/sync/mpsc.rs`, and `moirai-iter/src/parallel/sorting.rs`
    into sibling `tests.rs` files (`#880`).
  - Vertically split `moirai-parallel/src/ops.rs` (`ops/scope.rs`),
    `moirai-executor/src/registry/state.rs` (`registry/waker_slot.rs`), and
    `moirai-iter/src/windows.rs` (`windows/chunks.rs`) (`#881`).
  - Vertically split `moirai-iter/src/parallel/sources.rs`
    (`sources/borrowed.rs`) and `moirai-iter/src/parallel/consumers.rs`
    (`consumers/terminals.rs`), bringing every splittable production file in
    the workspace to `<= 500` LOC (`#882`).
- Updated `benchmarks/tests/benchmark_contracts/artifact_contracts.rs` with
  prerelease-aware SemVer 2.0.0 comparison (`semver_triple` / `semver_accepts`).
- **Wave R4-4a (ZST backoff & `no_std` utils, `#874`)**: parameterized
  `SpinLock` / `SpinLockGuard` with a ZST `BackoffPolicy` (`AdaptiveBackoff`
  default + `SpinOnlyBackoff`) via `PhantomData<fn() -> B>` and fixed
  `moirai-utils` `--no-default-features --all-targets` (`cache.rs` `.addr()`,
  stack array in `memory.rs`, `std`-gated `AtomicBool` in `queue/tests.rs`).
- **Wave R4-4b (wait-free `oneshot` & Loom model, `#875`–`#877`)**: replaced
  the `Mutex`-backed `oneshot` state with a wait-free single-`AtomicU8` state
  machine (`Channel<u32>` = `40 B`, `Arc<Channel<u64>>` = `64 B`,
  `UnlockGuard` unwind safety) and added the 5-scenario Loom exhaustive model
  in `moirai-async/tests/loom_oneshot.rs`.
- `moirai-utils`, `moirai-http`, and `moirai-tls` (last published at
  `0.12.x`) take the cohort version and publish as `0.14.0` (minor, breaking).
- **Wave R1 (Safety & Dependency Hygiene, `#836`–`#850`)**: restored
  `moirai-core` `no_std` compilation, pruned 13 dead non-optional workspace
  dependencies, hardened `SlabAllocator`, `LockFreeStack`, and `broadcast`,
  cleared all production `MOIRAI-UNWRAP-1` and crate-level `#![allow]`
  suppressions, and reached `scripts/safety_ratchet.py` baseline `0/0`.
- **Wave R2 (Compiler Gates, Loom & PR Miri, `#851`–`#853`)**: enabled
  `unsafe_op_in_unsafe_fn = "deny"` and CI `clippy::undocumented_unsafe_blocks`,
  fixed `StackNode<T: Send>` and `LockFreeQueue::drop` wraparound +
  `needs_drop::<T>()`, added `loom_async_future_state` CI coverage, and added
  the PR-gated `miri-pr` (`stacked-borrows`) job to `verdict.needs`.
- **Wave R3 (Zero-Alloc & Cache-Line Compaction, `#854`–`#863`)**: consolidated
  `BroadcastChannel` to a single `Arc`, added 3-state atomic `Mutex` fast path
  with `WaitQueue::pending` drain fix and Loom model, eliminated boxed futures
  in `File::poll_admission` (`BlockingPool::workers_ready`), switched
  `moirai-metrics` to `RwLock` with zero-alloc `get_or_create` hits, isolated
  `MpmcChannel` waiter atomics across 4 sectors, compacted `ScheduledJob` to a
  single `&'static JobVTable` with `120B` SBO, replaced `BTreeMap` `WaitQueue`
  with a generational O(1) slot slab, shrunk `ErasedTaskFuture` to `16B` with
  eager drop on `Ready`, and compacted `Arc<AsyncTask>` into one `64B` cache
  line while dropping spawn `Arc` clone and `Instant::now()`.
- `moirai-utils` moves with the workspace cohort (it was briefly labelled
  `0.12.2` on main, never published) and publishes as `0.14.0`.

### Fixed

- `moirai-crypto`: the provider's key loader parses SEC1 (`BEGIN EC PRIVATE
  KEY`) P-256 and P-384 keys. It passed the SEC1 DER to the raw-scalar
  parser, so every SEC1 key was rejected as unsupported; PKCS#8 keys were
  unaffected.
- `moirai-crypto`: the provider's signing keys (ECDSA P-256/P-384 and RSA)
  report their `SubjectPublicKeyInfo` through `SigningKey::public_key`, encoded
  once when the key loads. rustls's `CertifiedKey::keys_match` now checks the
  certificate against the key instead of reporting the match as unknown, so
  `with_single_cert` and `with_client_auth_cert` now fail with
  `Error::InconsistentKeys(KeyMismatch)` for a certificate that does not
  belong to its key, where they used to accept it. Raw-public-key (RFC 7250)
  setups can use the provider's keys.
- `moirai-runtime`: `Moirai::spawn_fn` (and the global `spawn_fn`) runs its
  closure on the work-stealing compute workers, as its documentation and the
  book always said, instead of on the blocking lane used by `spawn_blocking`.
  A ready spawn-and-join measures about 11.8 µs against 24.1 µs on the
  blocking lane. Closures that block on I/O or on another task's `join`
  belong in `spawn_blocking`; the channel examples now use it for their
  producers and consumers. `spawn_fn_with_priority` takes the same direct
  path instead of wrapping the closure in a `Task`.
- `moirai-executor`: `task_status` and `task_stats` report
  `TaskStatus::Failed` for a task whose handle resolves to an error other than
  `Cancelled`: a panic in a sync, blocking, or async body, in a closure's
  captures or an async future's destructor (also after a cancel request or
  before the first poll), or async resource exhaustion. Such tasks used to
  report `Completed` (or `Cancelled`). The task registry records the failure
  in a per-task outcome byte, which replaces the old cancelled flag, before it
  publishes completion, so a task is never seen `Completed` and later `Failed`.
  `TaskMetadata::cancelled` is now false for a cancelled task whose captures
  or future destructor panicked, since that task reports `Failed`. `Failed` now matches the
  executor's `tasks_failed` metric; a closure that returns an `Err` value
  still reports `Completed`.
- `moirai-executor`: shutdown, `shutdown_timeout`, and executor drop cancel
  live async tasks at their poll boundaries before draining. A task parked on
  an event that never fires, or one whose future stored no waker, used to
  leave its handle unresolved after shutdown. The executor now retains each
  handle-bearing future between polls, so a future that stores no waker is no
  longer destroyed and reported `Cancelled` before anyone cancelled it.
  `shutdown_timeout` runs that cancellation on its helper thread and counts
  setup time against the caller's bound (ADR 0084, recovered from the held
  `rescue/moirai-moirai-618-task-lifecycle` branch, #791).
- `moirai-executor`: the shutdown sweep publishes the cancel request of
  every live async task before it wakes any of them. A task woken early used
  to settle, and run its completion, while later tasks of the same sweep
  still looked live (recovered from the held
  `rescue/moirai-moirai-618-task-lifecycle` branch, #791).
- `moirai-executor`: every task publishes its result before running
  `wait_for_task` waiters, so a woken waiter can collect it; a waiter used to
  run first and could not even `join` the handle. A panicking waiter no longer
  replaces the result with `Cancelled`, and a future whose destructor panics,
  after `Ready` or on cancellation, reports `TaskError::Panicked` instead of
  `Cancelled` or an unresolved handle. A cancelled closure's captures are
  dropped before cancellation is published; a capture destructor panic reports
  `Panicked` (ADR 0084, #791).
- `moirai-core`, `moirai-async`: dropping a `TaskHandle` or `AsyncHandle`
  that was polled releases its waker. The result cell used to keep it, and with
  it the awaiting task, until the producer completed, then woke it for nothing.
  Dropping still does not cancel the task, and a waker the producer has already
  claimed is woken once (recovered from the held
  `rescue/moirai-moirai-618-task-lifecycle` branch, #791).
- `moirai-executor`: a panicking idle hook no longer kills its worker with
  accepted work still queued. The worker closes admission, so the scheduler
  stops accepting work (`ShuttingDown`), drains the jobs already queued, then
  resumes the hook's panic (recovered from the held
  `fix/idle-hook-drain` branch, #791).
- `moirai-executor`: `wait_for_task` with a timeout now wakes at its
  deadline. It used to check the deadline only when something polled it, so
  a wait on a task that never completed never timed out. A timeout owns one
  PAL timer, dropped as soon as the task completes; completion still wins a
  simultaneous timeout, and a
  timeout ends only the wait (ADR 0086, recovered from the held
  `codex/task-deadlines` branch, #791).
- `moirai-pal`: a browser file size above `Number.MAX_SAFE_INTEGER` is
  rejected, since the browser can no longer report it exactly.
- `ThreadScheduler::join` no longer returns while work is still queued. Its
  quiescence check read the pending and active counters one at a time, so a
  running job that admitted a child and then finished could pass between the
  reads and leave `join` returning with the child unrun. The check now
  brackets those reads with the completion count and treats any job finishing
  in between as activity. A loom model (`loom_join_snapshot`) covers the
  interleaving; this was the occasional `lifo_slot_budget_prevents_starvation_of_external_job`
  failure in CI.

- `ThreadScheduler::join` no longer waits forever after an admission is rolled
  back. When a submission was refused (shutdown or a full queue), its
  `pending` count dropped back to 0 without signalling, so a joiner that had
  seen the brief 1 and parked on an otherwise idle scheduler never woke. The
  rollback now signals quiescence like a finishing job does.
- The `registry-diagnostics` and `result-diagnostics` benchmark probes are no
  longer `#[doc(hidden)]`. They are documented, like the
  `scheduler-diagnostics` probes, as unstable feature-gated hooks outside
  semver.
- `moirai-iter`: `AsyncContext::execute_iter` is no longer a sequential stub.
  It maps `batch_size` batches on the global executor's blocking lane, at
  most `max_concurrent` at a time, in input order, so I/O-bound closures
  overlap without occupying compute workers. A single batch still runs on the
  caller. `HybridContext`'s `Async` arm keeps running small CPU-bound inputs on
  the caller, without the per-batch allocation it used to make.
- **#914** `moirai-executor`: a scope whose scheduler starts shutting down
  after the body ran now runs the refused jobs on the calling thread, as it
  already did for a full admission queue. It used to drop them and report
  `ShuttingDown` for a body that could not be repeated. The Melinoe parallel
  driver no longer panics when it races executor shutdown.
- `moirai-parallel`: every data-parallel operator, and `scope`, now runs its
  work on the calling thread when the global executor is shutting down, as
  `join_with` already did, instead of panicking through `expect`. The executor
  only reports that refusal before any item ran, so nothing runs twice; errors
  raised after work started are still reported.
- **#779**: The `ipc_layout` fuzz target now covers the full `usize` range,
  counts placed at the multiplication-overflow boundary, and alignments up to
  twice the header alignment. It checks every result against a 128-bit oracle,
  so both overflow branches and the over-alignment rejection are reachable.
  Unit tests pin each rejection branch of `layout_total`. The std-only
  `memory_ordering_edge_tests` (assertions that could not fail, and a bound on
  a store-buffering outcome the memory model allows) are removed. A loom model
  of `LockFreeQueue`'s sequence protocol (`moirai-utils/tests/loom_mpmc_queue.rs`)
  runs in the loom CI job; relaxing its publish, sequence-load or reopen
  ordering fails the model.
- **#766**: `moirai_http::codec::read_response` reads past interim `1xx`
  responses (except `101`) to the final response without materializing their
  fields, bounded by 32 interim heads and the response byte budget. It parses
  `Connection` as a token list (any `close` ends reuse), reuses HTTP/1.0
  connections only with `keep-alive`, and requires `Content-Length` to be
  `1*DIGIT` with equal repeated values. It frames by chunks only when
  `chunked` is the final transfer coding, and stops reuse after
  `Transfer-Encoding` with any `Content-Length`, after `Transfer-Encoding` on
  HTTP/1.0, after `101`, or when bytes past
  the response were already read. A pooled connection never carries a later
  message's bytes.

- **#800**: Added `UnifiedSender::close` and last-sender close-on-drop on
  `UnifiedChannel`, extracted shared ZST-safe `cache::elements_per_bytes` (fixing
  `CacheAwareIterator` `T > 64 B` and `WindowIterator::for_cache`
  `T > CACHE_CHUNK_SIZE` panics), added `StreamingIterator::try_next`, post-close
  drain, backoff waiting, and `FusedIterator`, removed dead `current_chunk` from
  `CacheAwareIterator`, and wired real `prefetch_read_data` hints in
  `CacheAwareIterator::{map_with_prefetch, next}`.
- **#799**: Made `ChannelMerger` honor `FusableChannel::is_closed` with a
  post-close drain pass, added non-blocking `ChannelMerger::try_next -> TryNext`,
  implemented `FusedIterator`, separated `MergeStrategy::Priority` (always
  preempts from index 0 with `recv_batch(1)`) from `FirstAvailable` (rotating
  `recv_batch(64)`), added defaulted `FusableChannel::pending_len` so
  `SplitStrategy::LoadBalanced` accounts for queued depth, and avoided the
  final clone in `SplitStrategy::Broadcast`.
- **#798**: Dispatched `MoiraiIterator::filter`, `ExecutionContext::execute_reduce`,
  and `MoiraiIterator::reduce_parallel` through `ParallelContext` and
  `HybridContext` using chunked index-ordered `owned_chunks` execution (preserving
  non-commutative associativity and `NonClone` items without `Arc` wrapping),
  recording hybrid samples via a shared `record_sample` helper, and clarifying
  `MoiraiIterator::reduce` as sequential.
- **#797**: Fixed `HybridConfig` threshold/adaptation docs, normalized
  `PerformanceHistory` observations to per-item nanoseconds with EWMA
  (`adaptation_factor` clamped to `[0.01, 1.0]`, default `0.1` if non-finite)
  and bounded trimming, explored unmeasured strategies plus every 16th decision
  with 5% hysteresis, prevented midpoint overflow, and recovered poisoned
  history locks in `HybridContext::execute_iter`.
- **#796**: Delegated
  `moirai_iter::windows::{Windows, Chunks, ChunksMut, ChunksExact, ChunksExactMut}`
  to `core::slice` via `#[repr(transparent)]` wrappers (fixing `next_back`,
  exhausted `last()`, drifting `remainder()`, and `nth(usize::MAX)` overflow;
  adding `FusedIterator` and removing spurious `T: Clone` bounds).
- **#773**: `moirai-metrics` now validates Prometheus exported-name uniqueness
  (sanitized keys, cross-kind names, synthetic histogram suffixes, and
  `moirai_snapshot_timestamp_seconds`) under a single registry lock, adds
  fallible `try_counter`/`try_gauge`/`try_histogram` and
  `PrometheusExporter::try_export`, tightens `PrometheusExporter::export` and
  `counter`/`gauge`/`histogram` to panic on colliding/reserved names instead of
  emitting duplicate families, and preserves zero-allocation lookup hits.
- `moirai-quic`: QUIC admission uses atomic `try_update`; ordering and
  overflow behavior are unchanged.
- Archived QUIC measurements are verified against the lockfile they were
  measured with (a snapshot beside them), so a later workspace lock change no
  longer fails the recovery evidence tests. Live recovery runs continue to use
  the workspace lockfile.

### Deferred / Pre-1.0.0 Notes

- Pre-existing open PRs remain untouched for independent review/rebase:
  `#868`, `#833`, `#831` (QUIC), `#812`, `#813` (ECDSA crypto), `#789` (PAL
  shared reactor readiness), and `#760`, `#758` (HTTP perf).
- `moirai-quic` (`0.12.0`, released separately), `moirai-crypto` (`0.13.0`),
  `moirai-webview` (`0.12.0`), `moirai-stream` (`0.12.0`), and
  `moirai-async-macros` (`0.13.0`) keep their own versions outside the
  `0.14.0` cohort, pending those PRs and native hardware qualification.
- External blockers for final `1.0.0`:
  - `themis` (`0.11.x`), `melinoe` (`0.10.x`), and `mnemosyne` (`1.0.0`)
    crates.io publication (`mnemosyne-core = "0.4.0"` and
    `mnemosyne = "0.12.0"` stay pinned until published).
  - Native Windows WebView2 and Apple WKWebView hardware sign-off receipts.
  - `.github/workflows/rust-release.yml` keeps `cohort-json: '{}'` at rest
    until release publication is authorized.

## moirai-quic — Unreleased

### Added

- `QuicStream::recv_message_into` reads one framed message into a caller-owned
  buffer. It reuses that buffer's length and capacity, so equal-sized messages
  need no allocation and no zero-fill. `recv_message` is now a wrapper over it
  with unchanged behaviour. Errors and EOF leave the buffer empty. The
  `quic_load` probe keeps one buffer per stream. Over its 16 x 128 x 65,560-byte
  workload, that removes 4,096 receive allocations and 268 MB of zero-fill.
- `QuicStream::send_message_owned` sends a caller-owned `Vec<u8>`. The
  transport keeps that buffer until acknowledgement, so no payload byte is
  copied and only the four-byte prefix is allocated. Framing, admission,
  deadline and abort behaviour match `send_message`.

### Changed

- `send_message` copies the prefix and payload once into one exact-size frame
  and hands it to quinn as an owned chunk. Before, quinn allocated one buffer
  for the prefix and one for each accepted payload write. A steady-state
  20,000-byte send now makes 1 allocation of 20,004 bytes on the calling
  thread, down from 3 allocations of 20,260 bytes. The bytes copied are the
  same, and loopback throughput is unchanged within run-to-run noise. Eight
  64 KiB sends that stall on a one-frame stream window now make exactly 8
  payload allocations, down from 17-20, and 28-34 allocations in all, down
  from 37-48. While a send waits for credit, its whole frame (at most B+4
  bytes per stalled stream) is held at once rather than copied piecemeal. A
  new allocation-counting test binary holds these counts.
- Connection admission no longer copies the negotiated ALPN into a new
  `Arc<[u8]>`. It is checked byte for byte against the configured protocol,
  so every connection and stream now shares the endpoint's allocation. This
  saves one allocation per accepted or connected connection.
- The `quic_load` probe keeps one exact-size sample store. Before, it kept one
  per-stream sample `Vec` and a growing progress `Vec`, and the report
  collected a third. The per-second progress snapshot no longer clones and
  sorts every sample: it copies into one reused scratch buffer and selects
  the p95 in linear time. The probe's role (server or client) is now a runtime
  value rather than a const generic, so each async state machine is compiled
  once. That trims the release example's text by 18 KB (2,984,228 to
  2,966,020 bytes). Reports are unchanged.

## [0.13.0] - Unreleased

### Changed

- [breaking] Wall-clock durations and instants are `std::time` values, and
  permit rates are `aequitas` 0.11.0 `Frequency`. Byte budgets stay integers
  until [aequitas#223](https://github.com/ryancinsight/aequitas/issues/223).
  The crates below move to 0.13.0. Inherited workspace members that did not
  change their API stay on their 0.12 patch.

#### moirai-sync and moirai-transport 0.13.0

- Resolve Mnemosyne Memory 0.12 and Memory Core 0.4 together with registry
  Melinoe 0.10.2 and Themis Topology 0.11.6 to avoid mixed backend traits.
- Align the registry dependency graph with moirai-core 0.13.0 so consumers
  share the same scheduler, executor and PAL types.
- Use atomic `try_update` for retained buffer budgets, PAL
  waiter IDs and timers, and the core IPC test sequence. Loom 0.7.2 keeps
  its own timer method. Ordering and overflow behavior are unchanged.

#### moirai-core 0.13.0

- `PreemptionConfig::time_slice_us` and `min_execution_time_us` (`u64`
  microseconds) are `time_slice` and `min_execution_time`
  (`core::time::Duration`). Defaults remain 10 ms and 1 ms.
- With the `metrics` feature, `ExecutorStats::avg_execution_time_ns` is
  `avg_execution_time: Duration`.
- `TaskStats::cpu_time_ns` is `elapsed: Duration`, the wall interval between
  start and completion (zero when either instant is absent).

#### moirai-scheduler 0.13.0

- `AdaptiveBackoff::new(base_delay_ns, max_delay_ns)` is
  `new(BaseDelay, MaxDelay)`. `BaseDelay::from_nanos` and
  `MaxDelay::from_nanos` build those bounds. Swapping the two arguments does
  not compile. The live delay is an `AtomicU64` of nanoseconds, so a delay
  above `u32::MAX` nanoseconds is not truncated on 32-bit targets. The
  exponential cap and yield band are unchanged.

#### moirai-executor 0.13.0

- `ExecutorMetrics::total_execution_time` is an `AtomicDuration`. `load`
  returns a `Duration` whose nanosecond count matches the previous `AtomicU64`.
- `last_updated_after_ns` is `last_updated_offset: AtomicOriginOffset`.
  `last_updated()` still returns the same `Instant`.

#### moirai-async 0.13.0

- `ExecutorStats::total_execution_time_ns` is `total_execution_time: Duration`.
- `RateLimiter::new` takes `aequitas::Frequency<f64>` (hertz). An integral
  rate in `0..=u32::MAX` keeps the previous period `1s / permits` and the
  same bucket size. Callers add `aequitas` 0.11.0 and pass
  `Frequency::from_unit::<Hertz>(n as f64)`.

#### moirai-iter 0.13.0

- `PerformanceMetrics::execution_time_ns` is `execution_time: Duration`.
  `throughput_per_sec` returns the same `f64` as `items * 1e9 / nanos`.

#### moirai-pal 0.13.0

- `ReactorMetrics::avg_event_time_ns` is `avg_event_time: AtomicDuration`.
- On `wasm32`, `WebAnimationFrame` resolves to `AnimationTimestamp` (a
  `DOMHighResTimeStamp` point). `millis_since_origin` recovers the browser
  `f64`. `since` returns a `Duration`.

#### moirai-gpu and moirai-parallel 0.13.0

- moirai-gpu re-exports `KernelResourceBudget` from Mnemosyne Memory Core
  0.4 instead of 0.3.
- moirai-parallel runs on moirai-executor's global pool, which callers set
  up with `moirai_executor::initialize`; on executor 0.13 that is a
  different pool from the one moirai-runtime 0.12 users start.
- Their registry 0.12.0 archives still name the 0.12 providers, so a
  runtime built from them carried two `MemoryBackend` traits.

#### moirai-metrics 0.13.0 and moirai-runtime 0.13.0

- `MetricsSnapshot::timestamp` is `SystemTime`. The Prometheus gauge
  `moirai_snapshot_timestamp_seconds` is still whole Unix seconds, and the
  default snapshot is the Unix epoch (exported as 0). `moirai-runtime`
  re-exports the changed core types.

## moirai-core 0.12.1, moirai-scheduler 0.12.1, moirai-executor 0.12.1, and moirai-runtime 0.12.1 — Unreleased

### Changed

- [patch] Require mnemosyne-memory 0.11.0 through the canonical Mnemosyne Git
  source. Its tip moved to 0.11.0, so a fresh resolution of the 0.10
  requirement failed for every crate that takes Moirai from Git. The 0.11
  breaking changes (Eunomia 0.13 scratch types, Arena 0.8 segment-pool
  identity) do not reach Moirai: the `eunomia` feature stays off and the
  allocator calls remain private, so no source changes. The public GPU budget
  stays on mnemosyne-memory-core 0.3. `moirai-async`'s dev-dependency follows
  in its unreleased 0.12.1. The workspace and fuzz locks move to the
  Mnemosyne, Themis and Melinoe Git tips.

## moirai-sync 0.12.0 — Unreleased

### Fixed

- [patch] `WaitGroup::add`, `done`, `wait`, and its `Debug` impl recover a
  poisoned `Mutex` after a misuse panic (an extra `done()` or a counter
  overflow). The counter is left unchanged, and later calls keep working,
  matching the rest of the workspace.

## moirai-utils 0.12.1 and moirai-iter 0.12.1 — Unreleased

### Added

- [patch] Version the additions that main already carries: `moirai_utils::oneshot`
  (which `moirai-async` 0.12.1 now re-exports) and `moirai_iter::pipeline`
  (which `moirai-runtime`'s default `iter` feature re-exports). Both were
  merged without a version bump, so `moirai-async` 0.12.1 and
  `moirai-runtime` 0.12.1 could not build against utils and iter 0.12.0
  from crates.io. cargo-semver-checks finds no breaking change in either.
  The workspace requirements move to `^0.12.1`, and so do the core, executor
  and scheduler requirements: iter 0.12.1 calls executor 0.12.1's
  `SchedulerScope::cooperate` and `HybridExecutor::spawn_async_detached`, so a
  published `^0.12.0` would have let it resolve against an executor without them.

### Fixed

- [patch] `AtomicCounter::compare_and_swap` uses the strong
  `compare_exchange`. The weak form can report a failed swap when the stored
  value already equals `current`, and this method does not retry.

## moirai-pal 0.12.2 — Unreleased

### Fixed

- [patch] Use executable icon group 1 on Win32 captions and Alt+Tab
  before the first frame of native and WebView2 windows.

## moirai-http 0.12.6 — Unreleased

### Changed

- [patch] Carry validated HTTP URLs across redirect hops. Borrow the request
  target and origin identity from the URI, validate each destination once,
  and omit fragments before composing the next HTTP target.
- [patch] Borrow unchanged redirect headers and reuse the filtered buffer
  across hops. Process Connection options once before forwarding.

## moirai-http 0.12.5 — Unreleased

### Changed

- [patch] Move parsed origins into the HTTP idle pool and recycle one small
  bucket allocation across drained origins. Borrow the default-port Host value
  and reuse it across the existing stale-connection retry path.

## moirai-http 0.12.4 — Unreleased

### Changed

- [patch] Size the server response head and validate the total wire budget
  before allocating. Encode status and length directly into one header buffer.
- [patch] Share HTTP field formatting and validation. Check response framing
  names case-insensitively without allocating a lowercase copy.

## moirai-http 0.12.3 — Unreleased

### Changed

- [patch] Decode fixed-length and chunked responses into the output buffer
  through bounded reads. Reclaim consumed framing storage and reuse the
  receive buffer for larger EOF-delimited bodies.
- [patch] Read chunk metadata in place and compare response header names
  without allocating lowercase copies during lookup.
- [patch] Share vectored writes across HTTP requests, server responses, and
  WebSocket frames. WebSocket sends borrow their payload and use inline
  storage for frame headers and control payloads. Receive drops prefetched
  upgrade storage once its last byte is consumed.
- [patch] Server requests reuse their prefetched body and share incremental,
  bounded reads with the response decoder. Request headers scan only new
  bytes across fragments and look up names without a temporary allocation.

### Fixed

- [patch] Accept EOF-delimited bodies at the exact response wire-byte limit.
  Headers, chunk delimiters and trailers count against the same limit.

## moirai-async 0.12.1, moirai-tls 0.12.2, and moirai-http 0.12.2 — Unreleased

### Added

- [patch] Moirai async writers can drain borrowed slices with
  `write_all_vectored`, including partial writes across slice boundaries.

### Changed

- [patch] The optional `futures-io-compat` feature in `moirai-async` owns the
  transparent, generic I/O adapters used by TLS. TLS re-exports the existing
  adapter names. Both directions forward vectored writes and buffered reads.
- [patch] HTTP/1.1 uploads send the serialized header and borrowed body
  separately, eliminating the body-sized request buffer and intermediate
  header string allocations.

## moirai-crypto 0.12.2, moirai-tls 0.12.1, and moirai-http 0.12.1 — Unreleased

### Fixed

- [patch] Clear RUSTSEC-2026-0620 from the workspace dependency graph by
  implementing TLS X25519 in `moirai-crypto` using Fiat Crypto field arithmetic
  and removing the unused Ed25519 dependency. The provider still negotiates
  X25519 with existing TLS peers.
- [patch] Refresh the workspace and fuzz lockfiles to use `pin-project-lite`
  0.2.19 after 0.2.17 and 0.2.18 were yanked.
- [patch] Retain partial blocks across short and empty updates to streaming
  SHA-1.

### Changed

- [patch] Reduce X25519 ladder work at the fixed scalar bits and reuse swap
  storage. Keep P-256 public points inline and borrow the RSA key during signing.
- [patch] Use a 16-word SHA-1 schedule, reserve the exact Base64 output length,
  and stream the WebSocket upgrade digest without a concatenation buffer.
- [patch] Use the generated Curve25519 field operations directly and share
  the public and peer point inversion on the server. Verify borrowed RSA
  signatures and drop the temporary server-side key exchange box.
- [patch] Share the SHA-2, HMAC, and HKDF versions used by the signature stack,
  with runtime SHA-2 hardware dispatch. Reuse the zero-input TLS key schedule
  and compute Finished HMAC on the stack.
- [patch] Build a default TLS configuration on first connection and share the
  verifier, trust roots and crypto provider. Independent connectors own separate
  session caches.

### Added

- Decode canonical Base64 into a fixed-size array without allocating.
  WebSocket upgrade validation uses the exact 16-byte decoder.

## moirai-pal 0.12.1 — 2026-12-11

### Added

- [patch] Native TCP supports vectored writes through the existing readiness
  registration. Portable window events and accessibility types are available
  to native consumers without the Windows WebView feature.
- [patch] The [registry archive](https://crates.io/crates/moirai-pal/0.12.1)
  matches the [release revision](https://github.com/ryancinsight/Moirai/releases/tag/crate-moirai-pal-v0.12.1).
  See the [package verification](gap_audit.md#pal-0121-registry-verification).

## moirai-crypto 0.12.1 — 2026-11-22

### Fixed

- [patch] Use RustCrypto RSA 0.10 for TLS signing and verification and remove the exception for RUSTSEC-2023-0071. Existing PKCS#1 and PKCS#8 keys and signature schemes remain supported.
- The [registry archive](https://crates.io/crates/moirai-crypto/0.12.1) has SHA-256 `8076eda92c6a7303c6044db7fbb6cb2206d7390dac5c3becf5d73960be9444f5` and was built from [the security fix](https://github.com/ryancinsight/Moirai/commit/f83eb68635c6d948ab4750cb4a10e8c7eb353a24).

## [0.12.0] - Unreleased

### Changed

- [breaking] Remove the required `StateWord::get_mut` method. Result-cell
  destruction classifies the final state through the existing atomic load; all
  concurrent publication and consumption orderings remain unchanged. See the
  [migration guide](docs/migrations/task-results.md).

## [0.11.4] - Unreleased

### Changed

- [patch] The filesystem tests of `moirai-async` and `moirai-pal` own their
  temporary files and directories through a guard that removes them when the
  test ends, including when an assertion fails mid-body. No public contract
  changes; the version moves because these files are part of the published
  0.11.3 packages.

## [0.11.3] - Unreleased

### Changed

- [patch] Name the ordering edges of the blocking test hooks and the fs write
  cap: both relax to Relaxed with their happens-before derivations documented
  inline, and the scheduler shutdown swap is documented as the SeqCst producer
  half of the parking handshake.

## [0.11.2] - Unreleased

### Fixed

- [patch] Type the Windows clipboard's operating-system failures: Win32-facility
  HRESULTs convert through their embedded operating-system error code, so a
  clipboard another application holds open reports `PermissionDenied` instead of
  an unclassified error, at every conversion site. The clipboard read test admits
  the typed contention outcome it witnesses on a shared host.

## [0.11.1] - Unreleased

### Fixed

- [patch] Clear RUSTSEC-2026-0387 (crypto-bigint timing variability) by moving
  moirai-crypto onto the p256/p384/elliptic-curve 0.14 chain, adapting the
  ECDH and ECDSA seams to the 0.14 API (Generate trait, sec1 point encoding,
  ecdsa 0.17's DER signatures), and clear RUSTSEC-2026-0386 (tokio AsyncFd
  I/O soundness) by advancing tokio to 1.54.1.

## [0.11.0] - Unreleased

### Added

- [patch] Add a separately built, checksum-verified read-only recovery observer
  for per-space ACK/CRYPTO, actual flight, flow credit and timer state (ADR 0082).
  Preserve canonical transport/locks and the original CUBIC promotion gate.
  Validate all 81 corrected local policy pairs and retain the rejected off-timer
  PTO-selector capture. The complete Linux state study retains 105/108 CUBIC/
  NewReno, 108/108 BBR and all 30 competing experiments; the unchanged pristine
  CUBIC job independently reproduces 105/108 at the same source tree.
- [patch] Retain a real maximum-workload handshake-loss experiment and isolated
  recovery candidate: 17/27 baseline versus 27/27 candidate complete exchanges,
  plus 23 native candidate contract tests. Correlate all six Linux early failures
  with queued Handshake CRYPTO and Data-only PTOs. Keep the patch experimental,
  the canonical dependency unchanged and the original promotion gate enforced.

- [patch] Archive and independently audit the complete October 14 recovery trace
  study and independent original CUBIC gate. Preserve 105/108 CUBIC/NewReno,
  108/108 experimental BBR and all competing outcomes; distinguish early
  server-handshake failures from established congestion/pacing/flow-credit
  pressure. Repeat the complete study on security-patched [this commit](https://github.com/ryancinsight/Moirai/commit/140d60cf43e152b816ccd8d4ff5ac12a0e53dfdf): six early
  server-handshake failures and 15 shared-queue pair deadlines remain. Retain
  unsuccessful/canceled inputs and keep promotion blocked.
- [patch] Add opt-in load-probe aggregation of pinned Quinn recovery/PTO events,
  handshake/admission/exchange phases and actual shared timer-driver wake
  lateness (ADR 0080). Drain server diagnostics concurrently with client work;
  retain the full original workloads, deadlines and CUBIC promotion gate.
- [patch] Forward only the public trace opt-in inside owned Linux namespaces;
  an authenticated two-peer preflight rejects missing child observations before
  full measurement. Retain the unsuccessful environment-filtered study.
- [minor] Bounded stock congestion-policy selection retains CUBIC as default;
  NewReno and explicitly experimental BBR permit matched measurements through
  the same authenticated transport. ADR 0079 preserves the original full-matrix
  promotion gate and adds shared-queue evidence collection without changing
  deadlines, flow-control windows, socket buffers or security contracts.
- [patch] Archive unsuccessful stock-policy experiments and correct measured
  observer/namespace-cleanup races. Verify kernel process absence before
  accepting a raced kill; retain real cleanup errors. Log originating probe
  failures before endpoint drain without emitting successful partial reports.
- [patch] Complete a fresh original-domain comparison after collector correction:
  CUBIC and NewReno each verify 105/108 pairs; experimental BBR verifies 108/108.
  Archive all matched fairness/latency/queue evidence and unsuccessful earlier
  experiments. BBR's mixed-policy tradeoff does not justify a default change;
  the original CUBIC promotion gate and MOI-QUIC-RECOVERY-001 remain open.

- [minor] PAL-owned applied UDP buffer/broadcast/multicast configuration and
  effective kernel queue readback, shared by async UDP and QUIC. QUIC queue
  requests leave TLS, stream windows and finite deadlines intact (ADR 0081).

- [patch] Preserve the complete 108-pair controlled CI matrix and independent
  verification: 105 exact-byte successes, three maximum-frame/16-stream loss
  deadlines and zero kernel UDP errors. Keep the measured recovery limit and
  failed performance gate explicit; diagnostic/full artifacts have distinct names.
- [minor] Passive connection metrics expose wire, recovery, congestion-window,
  path-RTT and MTU observations without exposing Quinn types. Controlled probes
  retain verified progress, namespace UDP/socket counters and every failure;
  diagnostics can select one declared case while normal CI retains all 108 pairs.
- [patch] Native load probe and Linux/Windows transport gates validate mutual TLS,
  complete bytes and acknowledged FIN; isolated kernel profiles retain exact
  RTT/goodput samples, loss counters and source/runner provenance.

- `WebSocketPeerClosed` carries a validated close code/reason as an I/O cause;
  native session dispatch identifies clean closure without comparing diagnostics.
- `moirai-quic` 0.1.0: TLS 1.3 native QUIC with explicit trust roots, optional
  mutual TLS, validated ALPN, reliable multiplexed streams, bounded connection,
  stream/handshake/frame admission and finite operation deadlines (ADR 0075).
- Native facade `quic` module in default and minimal builds; no QUIC feature
  flag exists. `Moirai` implements the fallible core
  `TaskSpawner` trait so protocol drivers share the application's scheduler.
- PAL shared cancellable UDP readiness, native socket adoption and batched I/O
  pollers; the timer's maximum admitted duration is authoritative for protocols.

### Changed

- [minor] Reconcile current main 0.9.2 and classify the pending QUIC additions
  and pre-1.0 UDP migration under workspace 0.10.0; moirai-quic remains 0.1.0.
  Preserve main's accepted ADR 0078 and number the applied UDP decision 0081.
- Quinn owns recovery/congestion and delegates task, timer and socket driving to
  Moirai. Its Tokio synchronization primitives introduce no Tokio runtime;
  QUIC's upstream rustls/Retry bridge links ring native code statically.
- Writable readiness remains cached until actual backpressure, avoiding one
  register/cancel cycle per packet. Shared notification retirement occurs under
  the registration lock so late subscribers cannot be stranded.

### Breaking

- [major] The pre-1.0 UDP configuration moves from the async crate to PAL.
  Replace `moirai_async::net::types::UdpConfig` imports with
  `moirai_async::net::UdpConfig`; use `buffers.receive`/`buffers.send` with
  `NonZeroUsize` and an explicit multicast group/interface instead of the
  former ignored `buffer_size` and boolean. Native clients update the same
  change; no compatibility facade retains the old type owner (ADR 0081).

- Replace `UdpConfig.buffer_size` with independent `buffers.receive` and
  `buffers.send` requests using `NonZeroUsize`. Replace the ignored multicast
  boolean with an explicit `MulticastConfig` group/interface variant. Import
  the PAL-owned configuration from `moirai_async::net`, rather than its former
  `types` module. Absent buffer requests now explicitly retain kernel defaults.

- Unix/Windows facade builds require ring's C/assembly build tools, including
  `--no-default-features`. Remove `--features quic` from draft-increment commands;
  QUIC and TLS validation remain part of the native transport contract.

### Fixed

- [patch] Require Rustls 0.23.46 in the shared TLS dependency and standalone
  QUIC provider after RUSTSEC-2026-0346/0347/0348/0349. Preserve caller trust,
  TLS/ALPN, early-data policy and public vocabulary; refresh both locks and
  repeat native/security/full-matrix validation without advisory suppressions.
  All applicable non-performance CI jobs pass; the independent original CUBIC
  gate still fails the same three deadlines. Preserve preceding-stack evidence.
- [patch] Resolve the independent fuzz lock with the timer driver's regular
  tracing dependency edge; preserve every package identity and strict locked
  resolution. Diagnostic tests retain full span trees on failure.
- [patch] Compile shared WebView limits only for opted-in Windows WebView2,
  browser consumers or portable tests. Default/minimal Windows transport
  builds retain strict diagnostics without unused optional-provider state.
- [patch] The embedded benchmark source inventory includes both socket-test
  leaves after the TCP/UDP split; loopback, readiness, backpressure and
  cancellation assertions retain their full computed-value requirements.
- Partial framing aborts on cancellation, failure and deadline. FIN
  acknowledgement completes queued output before connection teardown.
- Spawner rejection retains its original error across Quinn's infallible runtime
  ABI; message/handshake allocation respects caller budgets.
## [0.10.0] - Unreleased

### Added

- [minor] `moirai-pal`: bounded Windows text clipboard provider.

## [0.9.3] - Unreleased

### Changed

- [patch] Accept Mnemosyne-memory 0.10 through the canonical Git source.
  Allocator calls remain private and their Rust implementation is unchanged;
  the public GPU budget remains on mnemosyne-memory-core 0.3. All workspace
  versions and internal requirements advance together. No scheduling, bridge,
  feature or test implementation changes. The API gate compares all 16 library
  surfaces against each exact locked base/head graph and participates in the
  verification verdict. Proc-macro-only targets remain compiled by the full gate.
- [patch] Require patched rustls 0.23.46 and refresh the workspace/fuzz locks
  for [RUSTSEC-2026-0346](https://rustsec.org/advisories/RUSTSEC-2026-0346.html),
  [0347](https://rustsec.org/advisories/RUSTSEC-2026-0347.html),
  [0348](https://rustsec.org/advisories/RUSTSEC-2026-0348.html) and
  [0349](https://rustsec.org/advisories/RUSTSEC-2026-0349.html). No advisory
  exception is added. Other registry records retain the base graph.

## [0.9.2] - Unreleased

### Fixed

- [patch] Check the actual WebView2 object's callable methods instead of
  requiring this realm's DOM `EventTarget` prototype identity. Cache the real
  receiver and methods; retain exact listener ownership through successful
  removal, including compensation after a registration exception. Missing,
  noncallable and throwing operations preserve member context. No supported
  public signature or message limit changes, and no JavaScript bridge is added.

Fourteen actual Chrome contracts pass, including seven new real-object checks.
Strict WASM and Windows diagnostics and the original Rust/WASM producer pass.
The [installed Windows fixture](https://github.com/ryancinsight/Moirai/actions/runs/38539086879/job/115769121797)
passes real bidirectional Unicode/identity values, inclusive payload bounds,
close/remount, and actual profile cleanup in 8.155 seconds. Its document owns a
packaged SVG icon; missing resources and browser errors still reject acceptance.
Metis adoption and native consumer journeys remain separate requirements.

## [0.9.1] - Unreleased

### Fixed

- [patch] An explicitly selected private verification diagnostic observes native
  WebView2 resource MIME/status, lifecycle/process errors, CDP exceptions/logs
  and bounded selected DOM status without evaluating JavaScript. Registration
  and enable completions share the original navigation deadline; callback
  teardown and incomplete requests remain observable. This adds no supported
  public API and leaves ordinary application observation disabled.

The protected provider run passes 31 Windows policy/frame cases and six
installed-runtime fixtures, including selected native DOM and owned shutdown.
The subsequent consumer trace identifies the nominal bridge cast rejection;
this instrumentation diagnoses that failure without repairing it.

## [0.9.0] - Unreleased

### Added

- [minor] `wasm::WebViewBridge` and its owned message listener post/receive actual
  WebView2 JSON under the existing shared native/browser message limits.
  Explicit listener close and counted failed-cleanup guards preserve callback
  lifetime when the browser refuses teardown.
- [minor] `wasm::WebPermissions` supplies real geolocation, camera, microphone
  and notification requests with typed native outcomes, finite deadlines,
  one unsettled slot per kind/document and owned media leases. Snapshots retain
  cancelled settlement guards and zero-or-two geolocation dispatchers; late
  media acquisition stops every track when publication has been cancelled.
- [minor] DOM listener explicit close and actual active/retained counts expose
  failed teardown ownership. `wasm::WebNumber::decimal` uses the native
  ECMAScript formatter; `WebViewBridge::operation_wait_limit` exposes the shared
  30-second provider bound.
- [minor] `ProcessSpec::working_directory` owns an absolute child directory
  validated before process resources are created, with native OS failures
  retained and no process-global directory mutation.
- [minor] `WebViewConfig::with_user_data_folder` admits a fresh caller-owned
  local profile, checks the runtime's effective directory and waits for the
  actual normal browser-process exit during close. Directory cleanup remains
  caller-owned (ADR 0077).

### Fixed

- [patch] Native WebView2 permission callbacks mark DENY decisions as nonsaved, so a
  fresh profile can produce independent repeated-request denial evidence.
- [patch] Closed window and WebView polling drain the actual final destruction
  event without dispatching through a destroyed HWND. The native callback domain
  moves to its own leaf; the window owner remains below 500 lines.

Real Windows page/permission/profile-exit acceptance and consented positive
grant/late-acquisition cleanup remain pending; static compilation does not
establish those runtime outcomes.

## [0.8.3] - Unreleased

### Fixed

- WebView2 capture admission uses the exact decoded Base64 length, including
  terminal padding, before allocation. Valid captures of exactly 64 MiB remain
  admitted; excess decoded bytes, invalid alphabet, padding and terminal bits
  remain errors.
- The `webview2` production feature enables its optional PNG decoder instead
  of relying on a development dependency to validate captured frame bytes.

## [0.8.2] - Unreleased

### Added

- `moirai-webview` 0.2.0 validates host-owned exact HTTPS destinations from
  `MoiraiExternalLinks` bundle metadata and hands admitted popup links to the
  operating system browser. AppKit and UIKit share the same bounded Rust
  policy; remote content never replaces the packaged frame (ADR 0074).

### Fixed

- Interpret bodyless Fetch statuses before payload admission. A 304's
  representation Content-Length does not consume received-body budget;
  absent body streams also return exact empty bytes. Actual payload bounds,
  deadline, redirect and cancellation contracts remain unchanged (ADR 0072).

## [0.8.1] - Unreleased

### Fixed

- Bind the remote task reply listener before dispatching work. A fast reply
  cannot race listener creation; an occupied reply endpoint dispatches no work
  (ADR 0071). Message and connection budgets remain unchanged.
- Decode actual stream read dictionaries by validating the object, completion
  flag and byte chunk. Web IDL dictionaries have no class constructor;
  instanceof rejects every real Fetch result and prevents the Rust HTTP page
  from completing its readiness probe.

## [0.8.0] - Unreleased

### Added

- Bounded browser `WebHttp` Fetch, GET/POST methods and complete response bytes;
  request/body budgets, redirect suppression, omitted credentials and one deadline.
  Dropping a request aborts Fetch and cancels/releases its owned stream reader.
- Owned document listeners and read-only `WebLocation`, element ancestor,
  attribute and text observations let Metis move browser policy into Rust.

### Changed

- File slices and HTTP bodies share one statically dispatched stream reader;
  filled-slice and complete-response termination retain their distinct contracts.
- Browser DOM acquisition, events and page observations live in leaf modules
  below 500 lines; public names remain unchanged.

### Fixed

- Borrowing scheduler scopes share the scheduler's wait primitive, eliminating
  Darwin's two lazy native allocations per indexed fan-out. Pending predicates
  and completion lifetimes remain independent; existing zero-allocation and
  computed-value contracts retain their workload and thresholds (ADR 0070).
- Shared-memory verification uses unique PID/sequence names within Darwin's
  31-byte POSIX limit. Real exact-limit reads and excess-name errors are checked
  without changing queue capacities, payloads or concurrency assertions.
- Python bindings use PyO3 0.29's build-mode selection: Cargo tests link the
  interpreter, while maturin sets `PYO3_BUILD_EXTENSION_MODULE` and supplies
  extension linker arguments. An unconditional legacy feature suppresses the
  interpreter link even for the workspace test executable on macOS.
- Browser-local reactor ownership uses `Rc`; native reactor ownership retains
  `Arc`. WASM/native warning-denying PAL checks pass.
- WebGPU device construction follows the state declaration order.

## [Unreleased]

### Added

- [minor] Select inline, scoped, local or scheduled execution with
  `Stage::with` and `try_map`. Expose the stream module through the runtime
  iter feature and add sender closure notification to moirai-utils.
- [minor] Share allocation-free iterator and asynchronous folds in moirai-stream.
  Compose borrowed futures and scoped jobs with bounded moirai-iter stages.
- [minor] Add indexed pipelines with scoped blocking and compute stages,
  independent worker and capacity limits, ordered or completion delivery,
  cancellation and caller-thread sinks. Nested workers can cooperate while
  waiting on a caller-owned completion.

### Fixed

- [patch] Run nested scoped work on the joining blocking worker to prevent
  same-pool circular waits through blocking or compute children.
- [patch] Cancel pending distributed stream work on consumer drop.
  An active poll may finish. Dropping the stream no longer leaves a
  suspended item waiting indefinitely for an external event.
- [patch] Measure caller-only fold allocations independently of concurrent
  test harness activity. Retain process-wide counts for worker-backed paths.
- [patch] Run parallel map and filter batch terminals on scoped workers.
  Reuse single-job registration storage and return rejected filter values
  to the caller's pool before any consuming map.

### Changed

- Moirai's async iterator adapters use its executor and retained stream buffers.
  The iterator API continues to accept and return the ecosystem's `Stream`
  trait. The `moirai-async` crate uses Futures only for tests.

### Added

- The shared timer driver exposes a bounded subscription for typed wake and
  panic events. The default `tracing-compat` feature preserves existing timer
  tracing outputs. Enable it explicitly when disabling default features if a
  tracing subscriber consumes those events.


- Independent `moirai-webview` 0.1.0 crate: one packaged resource policy and
  WKWebView implementation with AppKit/UIKit lifecycle adapters (ADR 0068).
  Resource tests inspect real bytes, MIME, traversal, symlink escape, real
  sockets/FIFOs and inclusive limits. Metadata and descriptor checks reject
  special files; Unix nonblocking/no-follow open flags preserve that boundary.
- Apple CI compiles macOS, device and simulator ABIs, runs real resource and
  contained-process tests within 60 seconds, and checks the browser PAL.
- Resource reads and native navigation use the same origin policy, including
  non-Apple library builds with warning-denying diagnostics.

## [moirai-webview 0.1.2] - Unreleased

### Fixed

- Install Rust-owned AppKit application, Edit and Window menus. Command-Q
  now invokes native termination while the WebView holds focus; Close,
  Minimize, Zoom and full-screen actions use the native responder chain.
  Standard window style flags and page authority remain unchanged (ADR 0073).
- Emit structured native window lifecycle events with actual geometry, state
  and standard-button properties, excluding page content.

## [moirai-webview 0.1.1] - Unreleased

### Fixed

- Packaged Apple resources return `NSHTTPURLResponse` status 200 with exact
  `Content-Type` and `Content-Length` headers. A plain `NSURLResponse` exposes
  Fetch status zero, which wasm-bindgen 0.2.129 rejects before application
  initialization. AppKit and UIKit share the corrected response constructor.
- Native Foundation regressions check status, MIME, URL and exact lengths for
  HTML, JavaScript, WASM, empty files and the inclusive resource bound;
  unrepresentable signed lengths fail before response delivery.

## [0.7.2] - Unreleased

### Fixed

- Unix single-instance reception reads complete messages after peer shutdown.
  A monotonic message deadline and nonblocking reads avoid Darwin's rejection
  of socket timeout changes on a closed peer; truncation and stalls remain errors.
- Native receive-cancellation verification drives actual readiness when a
  replacement future is pending, then checks the exact payload and retirement
  of both registrations instead of assuming synchronous datagram delivery.
- macOS contained-process cleanup checks live group membership after Darwin's
  zombie-only `killpg` EPERM. Exited status remains stable; denied live members
  and incomplete kernel queries remain errors. Real leader/descendant fixtures
  exercise the cleanup law.
- Targets without native descriptors reject a cancellation owner instead of
  discarding ownership in waker registration; WASM builds emit no unused-owner
  diagnostic.

## [0.7.0] - 2026-10-04

### Changed

- Release the workspace as 0.7.0 on the mnemosyne-memory 0.9.0 requirement.
  Mnemosyne published 0.9.0 and its git default branch moved with it, so any
  fresh resolution of `moirai-core`'s `mnemosyne-memory ^0.8` requirement
  against the git source fails — breaking `cargo update` in the release gate
  and in every downstream placeholder build (leto's Crates.io Release). The
  requirements move to the 0.9 line; `mnemosyne-memory-core` stays on 0.3.0.

### Breaking

- The optional Mnemosyne integration now requires mnemosyne-memory 0.9.0;
  consumers must update their dependency graph to the 0.9 provider line.

## Historical workspace releases

- [[0.6.1] - 2026-10-02](docs/changelog/0.6.1/index.md)
- [[0.5.0] - 2026-08-11](docs/changelog/0.5.0/index.md)
- [[0.6.0] - 2026-09-07](docs/changelog/0.6.0/index.md)
- [[0.4.0] - 2026-07-17](docs/changelog/0.4.0/index.md)
- [[0.3.1] - 2026-07-15](docs/changelog/0.3.1/index.md)
- [[0.3.0] - 2026-07-15](docs/changelog/0.3.0/index.md)
- [[0.2.0] - 2026-05-24](docs/changelog/0.2.0/index.md)
- [[0.1.0] - 2024-09-04](docs/changelog/0.1.0/index.md)
