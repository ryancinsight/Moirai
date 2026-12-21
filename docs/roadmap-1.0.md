# Moirai path to 1.0.0

Audited 2026-12-21 at `c6bb8b0` (main, workspace `1.0.0-rc.1`). This file
is the plan of record for reaching a stable 1.0.0. It schedules the API
freeze, the remaining correctness work and the publication sequence. The
evidence sprints in [the release checklist](checklist.md#v100-release-checklist)
and [milestone ladder](../backlog/milestones.md) stay the qualification gates;
this plan says which release point each gate belongs to.

## Where Moirai stands

| Fact | Value |
| --- | --- |
| crates.io | 11 crates at `0.13.0` (core, executor, scheduler, transport, sync, async, pal, iter, parallel, metrics, gpu). Runtime facade `0.12.1`, utils `0.12.1`, tls/http/quic/stream/async-macros `0.12.0`, crypto `0.12.1`. |
| main manifests | 15 crates and the facade at `1.0.0-rc.1` (#883, 2026-12-20), not published. QUIC, stream, async-macros, webview and python stay `0.12.0`, crypto `0.12.2`. |
| Changelog | `0.14.0`, `0.15.0` and `1.0.0-rc.1` sections were never published. `1.0.0-rc.2` already holds three breaking changes (#780, #777, #796) and many fixes. |
| Publication | `rust-release.yml` keeps `cohort-json: '{}'`, so merges to main publish nothing. A release is a reviewed PR that arms the cohort, or `crate-<pkg>-v<ver>` release tags. |
| CI on main | Green, including Miri PR gate, Loom models, native QUIC on Linux and Windows, WebView2 and Apple host jobs. |
| Open PRs | #906 (iter, fixes #800), #896 (QUIC BBR default, ADR 0095), #833 (QUIC admission and replay evidence), #831 (QUIC byte budgets note), drafts #812/#813 (ECDSA, #810), #789 (shared reactor readiness, #787), #758/#760 (HTTP perf). |
| Open issues | #848 (window/WebView move to Métis), #810, #801, #800, #791, #787, #781, #779, #766. |

Because every dependent crate of QUIC and the facade is now `1.0.0-rc.1` on
main, **nothing on main can be published until the RC cohort itself is
published**. A QUIC `0.13.0` or Runtime `0.14.0` release from main would need
`moirai-async`, `moirai-core` and `moirai-pal` `1.0.0-rc.1` on crates.io
first.

## What blocks a stable API

These items would each force a 2.0 if they shipped in 1.0 unchanged.

1. **Enums and structs that cannot grow.** About 14 of 69 public enums are
   `#[non_exhaustive]`. Error enums (`ExecutorError`, `SchedulerError`,
   `TaskError`, `TaskErrorKind`, `ChannelError`, `IpcError`, `ProcessError`,
   `PipelineError`, `StageError`, `BroadcastError`, `WatchError`,
   `MetricNameError`), event enums (`WindowEvent`, `WebViewHostEvent`,
   `ConnectionState`) and strategy enums are open. Config and stats structs
   have all-public fields (`ExecutorConfig`, `CleanupConfig`, `ChannelConfig`,
   `TcpServerConfig`, `ServerConfig`, `WebSocketConfig`, `*Stats`), and
   `ExecutorMetrics`/`ServerStats` expose their atomics.
2. **Untyped errors.** `String` payloads in `ExecutorError::ResourceExhausted`
   and `PerformanceAnomaly` and `SchedulerError::SystemFailure` (the
   queue-full path formats a `String` on every rejection);
   `Box<dyn Error>` from `HybridExecutorBuilder::build` (not `Send + Sync`)
   and from every `moirai-iter` execution context.
3. **Raw unit integers (#781).** Durations and rates as `*_us`, `*_ns`,
   `permits_per_second`; byte budgets as `max_*_bytes` (23 `TODO(aequitas#223)`
   sites). Byte budgets need the `Byte` unit and integer construction in
   aequitas#223 first.
4. **Public ties to 0.x crates.**
   - First-party Moirai crates still on `0.12`: `moirai-stream` (re-exported
     by `moirai-iter`), `moirai-async-macros` (re-exported `main`),
     `moirai-quic` (facade `pub use moirai_quic as quic`, unconditional on
     Unix and Windows).
   - Third-party 0.x: `rustls 0.23` and `futures-rustls 0.26` types in
     `moirai-tls`, `moirai-quic` and `moirai-http::conn::Conn`.
   - Atlas providers: `aequitas 0.11` (`RateLimiter::new`), `melinoe 0.10`
     (`moirai_parallel::melinoe_ext`, default facade feature),
     `themis-topology 0.11` and `mnemosyne-memory-core 0.4` (`moirai-gpu`).
5. **Presentation code that is leaving.** ADR 0077 and #848 move Win32
   windows, WebView2, dialogs, clipboard, accessibility, browser DOM/canvas
   and `moirai-webview` to Métis. Freezing them in 1.0 would freeze APIs that
   are scheduled for deletion.
6. **Placeholders in public paths.** The `no_std` `Instant` counter,
   `TaskBuilder::new`'s `TaskId(0)`, `AsyncContext::execute`/`execute_iter`
   (synchronous stubs), `#[doc(hidden)] pub` items used across crates
   (`MapOutput`, `MapOutputChunks`, `diagnostic_*`), and public functions
   that panic on executor errors (`moirai_parallel` `par_*`,
   `moirai-iter` facade map/filter/reduce, `advanced_patterns::batch`).

## Release points

Prereleases cannot carry patch numbers, so the work before 1.0.0 is numbered
as steps inside each candidate. Each step is one reviewed PR, judged by a
subagent for overlap and monomorphization, and merged when green. Patch
numbers resume at 1.0.1.

### 1.0.0-rc.2: API freeze (unpublished until approved)

| Step | Crates | Work | Exit |
| --- | --- | --- | --- |
| rc.2-1 | workspace | This roadmap. | Merged. |
| rc.2-2 | core | `#[non_exhaustive]` on core error, task and channel enums; config and stats structs get private fields or `#[non_exhaustive]` plus builders/constructors; `TaskBuilder` without dummy id; `no_std` `Instant` documented as a monotonic tick, not nanoseconds, or replaced by a caller-supplied clock. | `cargo semver-checks` reports only the intended breaks; doctests for every builder. |
| rc.2-3 | core, executor, scheduler | Typed errors: `ResourceExhausted { resource, limit }`-style payloads with no `String`; queue-full path allocation-free; `HybridExecutorBuilder::build -> Result<_, ExecutorError>`; outline the `C`-independent part of `admit_job`. | Allocation count of a rejected admission is 0 in a test; bench shows no regression on `spawn`. |
| rc.2-4 | async, sync, metrics | `#[non_exhaustive]` on `BroadcastError`, `WatchError`, `MetricNameError`, `MetricKind`; stats as snapshot structs instead of public atomics. | semver-checks diff reviewed; Loom models unchanged and passing. |
| rc.2-5 | iter, parallel | Concrete `ExecutionError` replacing `Box<dyn Error>`; fallible `try_*` variants beside panicking `par_*` and facade terminals (panicking forms documented under `# Panics`); real `AsyncContext` on the runtime; `#[non_exhaustive]` strategy and pipeline enums. Coordinate with the open #801/#906 owner first. | Serial-oracle tests for each new `try_*`; no new boxing per item. |
| rc.2-6 | transport, pal, http, tls | `#[non_exhaustive]` on `ProcessError`, `RoutedProcessTaskError`, `ConnectionState`, `ProcessDropPolicy`, `MulticastConfig`, config structs; `Origin` and `Event`/`FdInfo` fields private. | semver-checks diff reviewed. |
| rc.2-7 | core, async, iter, scheduler, metrics | #781 durations and rates: `Duration` for durations, `aequitas::Frequency` for rates, `SystemTime`-style instant for `MetricsSnapshot::timestamp`; move to aequitas `0.12`. | Every listed field in #781 typed; #771-class test (rate vs count) passes. |
| rc.2-8 | aequitas (provider), then http, sync, quic, parallel, pal | Root fix in aequitas#223 (`Byte` unit, integer construction), publish aequitas, then type the 23 byte-budget sites. | No `TODO(aequitas#223)` left. |
| rc.2-9 | stream, async-macros | Promote `moirai-stream` and `moirai-async-macros` into the RC cohort (they are re-exported by RC crates). | Both at the cohort version; package checks pass. |
| rc.2-10 | tls, quic, http | Wrap rustls/futures-rustls types in Moirai-owned newtypes on the stable surface; keep the raw re-exports behind an opt-in `rustls-compat` feature outside the stability guarantee. | No rustls type in a default-feature public signature. |
| rc.2-11 | parallel, gpu, facade | Atlas 0.x providers: keep `melinoe_ext` and the themis/mnemosyne-core GPU planner APIs, but behind non-default features until those providers reach 1.0; track their 1.0 in Atlas. Mnemosyne moves to its RC in lockstep with the sibling Mnemosyne task. | Default features expose no 0.x provider type except aequitas (decided in rc.2-7). |
| rc.2-12 | quic, facade | Land #833 and #896 (owned by the Atlas release task), then promote `moirai-quic` into the cohort. Until then the facade's `quic` re-export moves behind a `quic` feature so the facade does not freeze QUIC's 0.x API. | QUIC recovery workflow green with BBR default and bounded CUBIC/NewReno deadlines. |
| rc.2-13 | pal, webview, facade | #848 step 1: the event-wait seam Métis needs (no presentation types). Steps 2–4 move Win32/WebView2/dialogs/clipboard/accessibility, `moirai-webview` and browser DOM/canvas into Métis, owned by the "Untangle rendering" Atlas task. | Métis builds on the seam; no presentation types left in `moirai-pal` default features. |
| rc.2-14 | core, executor, iter | Replace cross-crate `#[doc(hidden)] pub` items (`MapOutput`, `MapOutputChunks`, `diagnostic_*`) with a documented stable API or a `pub(crate)` path through a shared internal module. | `cargo doc` shows no hidden item that another workspace crate needs. |
| rc.2-15 | http | #766: 1xx interim responses, `Connection` token list, HTTP/1.0 keep-alive. | Regression tests for each. |
| rc.2-16 | tests, fuzz | #779: make the `ipc_layout` fuzz target reach its overflow branches; replace vacuous ordering assertions. | Coverage of the overflow branches shown. |
| rc.2-17 | pal | #787 via draft #789 (shared reactor readiness); #810 via drafts #812/#813 (ECDSA). Finish the existing drafts rather than opening competing PRs. | Issues closed by those PRs. |
| rc.2-18 | executor, iter, core | Monomorphization: non-generic chunk orchestration for `for_each_indexed`/`map_reduce_indexed` (43 call sites); per-item `ItemFuture` boxing in `async_iter` consumers replaced by pinned `Fut`; `Group` without one `Box` per task; `FunctionCoroutine<F>` generic. | Binary-size and bench deltas recorded; no regression in `benchmark_contracts`. |
| rc.2-19 | workspace | Latest published dependency versions everywhere; `cargo semver-checks` against `0.13.0` for every crate; changelog sections `0.14.0`/`0.15.0`/`rc.1`/`rc.2` merged into one migration guide in `docs/migrations/`. | Migration guide covers every break since `0.13.0`. |
| rc.2-20 | release | Arm `cohort-json` for the rc.2 cohort after Mnemosyne's RC is on crates.io. **Publishing waits for Ryan's yes.** | Fresh-registry consumer build of every cohort crate. |

### 1.0.0-rc.3: consumer adoption (fixes only)

| Step | Work | Exit |
| --- | --- | --- |
| rc.3-1 | Move tyche, Métis, Gaia, Coeus, Apollo, Hephaestus and Consus from Moirai `0.13` to the RC; fix breakage at the root in Moirai. | Every consumer's CI green on the RC. |
| rc.3-2 | Close Atlas handoffs F04/F05 and sprints v0.4.0, v0.7.1, v0.9.3, v0.9.4 in [the handoff inventory](atlas-v1-handoffs.md). | Linked evidence. |
| rc.3-3 | Run the open evidence sprints in the checklist that are not hardware-bound (v0.12.x, v0.13.x, v0.15.x). | Checklist boxes linked. |
| rc.3-4 | Publish rc.3 if any fix landed. **Waits for Ryan's yes.** | Fresh-registry consumers. |

### 1.0.0

Promote the last RC unchanged once rc.3 is quiet. **Publishing waits for
Ryan's yes.**

### 1.0.x: hardware and distribution evidence

| Patch | Work |
| --- | --- |
| 1.0.1 | NUMA two-pass stealing on a multi-socket host (MOI-NUMA-STEAL-BENCH-001). |
| 1.0.2 | Native Windows and Apple host receipts that need owner hardware, for whatever remains in Moirai after the Métis move. |
| 1.0.3 | PyPI trusted publication and the wheel matrix (MOI-REL-060), `moirai-python` aligned to the facade. |
| 1.0.4 | Continuing QUIC throughput, memory and allocation work from the Atlas release task, released as compatible patches. |

## External gates

- **Mnemosyne RC** (sibling task): Moirai's scheduler, core and executor
  depend on `mnemosyne-memory`; its RC publishes before Moirai rc.2.
- **aequitas#223**: byte units for rc.2-8.
- **Métis**: receives the presentation code in rc.2-13.
- **tyche**: moves from Moirai `0.13` to the RC in rc.3-1.
- **Owner-only**: GitHub release tags and approval for every RC and 1.0.0
  publication; hardware receipts in 1.0.2.
