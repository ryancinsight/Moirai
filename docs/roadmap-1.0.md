# Moirai path to 1.0.0

Audited 2026-12-21 at `c6bb8b0`, refreshed at `83acd15` (main, workspace `1.0.0-rc.1`). This file
is the plan of record for reaching a stable 1.0.0. It schedules the API
freeze, the remaining correctness work and the publication sequence. The
evidence sprints in [the release checklist](checklist.md#v100-release-checklist)
and [milestone ladder](../backlog/milestones.md) stay the qualification gates;
this plan says which release point each gate belongs to.

## Where Moirai stands

| Fact | Value |
| --- | --- |
| crates.io | 11 crates at `0.13.0` (core, executor, scheduler, transport, sync, async, pal, iter, parallel, metrics, gpu). Runtime facade `0.12.1`, utils `0.12.1`, tls/http/quic/stream/async-macros `0.12.0`, crypto `0.12.1`. |
| main manifests | 14 crates and the facade at `1.0.0-rc.1` (#883, 2026-12-20), not published. QUIC, stream, async-macros, webview and python stay `0.12.0`, crypto `0.12.2`. |
| Changelog | `0.14.0`, `0.15.0` and `1.0.0-rc.1` sections were never published. `1.0.0-rc.2` already holds three breaking changes (#780, #777, #796) and many fixes. |
| Publication | `rust-release.yml` keeps `cohort-json: '{}'`, so merges to main publish nothing. A release is a reviewed PR that arms the cohort, or `crate-<pkg>-v<ver>` release tags. |
| CI on main | Green, including Miri PR gate, Loom models, native QUIC on Linux and Windows, WebView2 and Apple host jobs. |
| Open PRs | #896 (QUIC BBR default, ADR 0095), #833 (QUIC admission and replay evidence), #831 (QUIC byte budgets note), drafts #812/#813 (ECDSA, #810), #789 (shared reactor readiness, #787), #758/#760 (HTTP perf). |
| Open issues | #848 (window/WebView move to Métis), #810, #801, #791, #787, #781, #779, #766. |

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
     The same rule applies to aequitas: a 1.0 Moirai that exposes aequitas
     types by default needs aequitas 1.0 first (see External gates).
5. **Presentation code that is leaving.** #848 moves Win32
   windows, WebView2, dialogs, clipboard, accessibility, browser DOM/canvas
   and `moirai-webview` to Métis and supersedes ADRs 0049, 0052, 0055, 0061,
   0063 and 0068. Freezing them in 1.0 would freeze APIs that are scheduled
   for deletion.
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
| rc.2-2 | workspace | #791: recover or retire the six held branches (task lifecycle and deadlines among them) before the freeze; retarget or close the HTTP perf drafts #758 and #760, which still name 0.12.8. | Each ref has a linked PR or retirement proof. |
| rc.2-3 | core | `#[non_exhaustive]` on core error, task and channel enums; config and stats structs get private fields or `#[non_exhaustive]` plus builders/constructors; `TaskBuilder` without dummy id; `no_std` `Instant` documented as a monotonic tick, not nanoseconds, or replaced by a caller-supplied clock. | `cargo semver-checks` reports only the intended breaks; doctests for every builder. |
| rc.2-4 | core, executor, scheduler | Typed errors: `ResourceExhausted { resource, limit }`-style payloads with no `String`; queue-full path allocation-free; `HybridExecutorBuilder::build -> Result<_, ExecutorError>`; outline the `C`-independent part of `admit_job`. | Allocation count of a rejected admission is 0 in a test; bench shows no regression on `spawn`. |
| rc.2-5 | async, sync, metrics | `#[non_exhaustive]` on `BroadcastError`, `WatchError`, `MetricNameError`, `MetricKind`; stats as snapshot structs instead of public atomics. | semver-checks diff reviewed; Loom models unchanged and passing. |
| rc.2-6 | iter | #801: `async_iter` `map`/`filter`/`par_map` stop nesting `block_on` inside `poll`, consumers stop running every future at construction, `take`/`skip` become lazy. Replaces the per-item `ItemFuture` box with a pinned `Fut`. | Deadlock regression test under `join!`; no allocation per item. |
| rc.2-7 | iter, parallel | Concrete `ExecutionError` replacing `Box<dyn Error>`; fallible `try_*` variants beside panicking `par_*` and facade terminals (panicking forms documented under `# Panics`); real `AsyncContext` on the runtime; `#[non_exhaustive]` strategy and pipeline enums. | Serial-oracle tests for each new `try_*`. |
| rc.2-8 | transport, pal, http, tls | `#[non_exhaustive]` on `ProcessError`, `RoutedProcessTaskError`, `ConnectionState`, `ProcessDropPolicy`, `MulticastConfig`, config structs; `Origin` and `Event`/`FdInfo` fields private. | semver-checks diff reviewed. |
| rc.2-9 | core, async, iter, scheduler, metrics | #781 durations and rates: `Duration` for durations, `aequitas::Frequency` for rates, `SystemTime`-style instant for `MetricsSnapshot::timestamp`; move to aequitas `0.12`. | Every listed field in #781 typed; #771-class test (rate vs count) passes. |
| rc.2-10 | aequitas (provider), then http, sync, iter, parallel, pal, webview, quic | Root fix in aequitas#223 (`Byte` unit, integer construction), publish aequitas, then type the 23 byte-budget sites and the QUIC sites from #831. | No `TODO(aequitas#223)` left. |
| rc.2-11 | stream, async-macros, crypto | Promote `moirai-stream` and `moirai-async-macros` into the RC cohort (they are re-exported by RC crates); publish `moirai-crypto` 0.12.2 or its successor with the cohort, after #812/#813, because tls and http need it and crates.io has 0.12.1. | All three resolve from crates.io in a fresh consumer. |
| rc.2-12 | tls, quic, http | Wrap rustls/futures-rustls types in Moirai-owned newtypes on the stable surface; keep the raw re-exports behind an opt-in `rustls-compat` feature outside the stability guarantee. | No rustls type in a default-feature public signature. |
| rc.2-13 | parallel, gpu, facade | Atlas 0.x providers: keep `melinoe_ext` and the themis/mnemosyne-core GPU planner APIs, but behind non-default features until those providers reach 1.0; Mnemosyne moves to its RC in lockstep with the sibling Mnemosyne task. | Default features expose no 0.x provider type other than aequitas, which has its own gate. |
| rc.2-14 | quic, facade | Land #833, #896 and #831 (owned by the Atlas release task), then promote `moirai-quic` into the cohort. Until then the facade's `quic` re-export moves behind a `quic` feature so the facade does not freeze QUIC's 0.x API. | QUIC recovery workflow green with BBR default and bounded CUBIC/NewReno deadlines. |
| rc.2-15 | pal, crypto | #787 via draft #789 (shared reactor readiness); #810 via drafts #812/#813 (ECDSA). Finish the existing drafts rather than opening competing PRs. #848 asks to start after #789 and #833, so this comes before rc.2-16. | Issues closed by those PRs. |
| rc.2-16 | pal, webview, facade | #848 step 1: the event-wait seam Métis needs (no presentation types). Steps 2–4 move Win32/WebView2/dialogs/clipboard/accessibility, `moirai-webview` and browser DOM/canvas into Métis, owned by the "Untangle rendering" Atlas task. | Métis builds on the seam; no presentation types left in `moirai-pal`; completion of the move gates rc.2-21. |
| rc.2-17 | core, executor, iter | Replace cross-crate `#[doc(hidden)] pub` items (`MapOutput`, `MapOutputChunks`, `diagnostic_*`) with a documented stable API or a `pub(crate)` path through a shared internal module. | `cargo doc` shows no hidden item that another workspace crate needs. |
| rc.2-18 | http, tests, fuzz | #766: 1xx interim responses, `Connection` token list, HTTP/1.0 keep-alive. #779: make the `ipc_layout` fuzz target reach its overflow branches and replace vacuous ordering assertions. | Regression tests for each; overflow branches covered. |
| rc.2-19 | executor, iter, core, scheduler | Monomorphization: start from a `cargo llvm-lines` pass over the facade and benches, then fix the largest. Known targets: chunk orchestration in `for_each_indexed`/`map_reduce_indexed` (one copy per scheduler class and closure pair), `admit_job<C>`, `Group` with one `Box` per task, `FunctionCoroutine<F>` generic. | llvm-lines, binary-size and bench deltas recorded; no regression in `benchmark_contracts`. |
| rc.2-20 | workspace | Latest published dependency versions everywhere; `cargo semver-checks` against `0.13.0` for every crate; changelog sections `0.14.0`/`0.15.0`/`rc.1`/`rc.2` merged into one migration guide in `docs/migrations/`. | Migration guide covers every break since `0.13.0`. |
| rc.2-21 | release | Arm `cohort-json` for the rc.2 cohort after Mnemosyne's RC is on crates.io and the Métis move is complete. **Publishing waits for Ryan's yes.** | Fresh-registry consumer build of every cohort crate. |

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
- **aequitas#223**: byte units for rc.2-10.
- **aequitas 1.0**: Moirai's default API exposes `aequitas::Frequency`
  (rc.2-9) and byte units (rc.2-10). Root fix: take aequitas to 1.0 before
  Moirai 1.0.0. If that is not ready, the stable surface also gets std
  forms (`Duration` periods with a burst count, plain byte counts) and the
  aequitas forms move behind an `aequitas` feature until aequitas 1.0.
- **Métis**: receives the presentation code in rc.2-16.
- **tyche**: moves from Moirai `0.13` to the RC in rc.3-1.
- **Owner-only**: GitHub release tags and approval for every RC and 1.0.0
  publication; hardware receipts in 1.0.2.
