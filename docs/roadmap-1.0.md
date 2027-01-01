# Moirai path to 1.0.0

Audited 2026-12-21 at `c6bb8b0`, refreshed at `83acd15` (main, workspace `1.0.0-rc.1`). This file
is the plan of record for reaching a stable 1.0.0. It schedules the API
freeze, the remaining correctness work and the publication sequence. The
evidence sprints in [the release checklist](checklist.md#v100-release-checklist)
and [milestone ladder](../backlog/milestones.md) stay the qualification gates;
this plan says which release point each gate belongs to.

## Where Moirai stands

As of Jan 1, 2027.

| Fact | Value |
| --- | --- |
| crates.io | `0.15.1`: core, pal, async, scheduler, executor, transport, iter, parallel. `0.15.0`: runtime facade, tls, http. `0.14.x`: sync `0.14.1`, metrics `0.14.1`, utils `0.14.0`, gpu `0.14.0`. `0.13.0`: QUIC, crypto, async-macros. `0.12.0`: stream. |
| main manifests | Per-crate versions, at or one patch past crates.io (executor `0.15.2`, sync `0.14.2`, utils `0.14.1` carry unpublished patches). |
| Changelog | `0.14.0` (the folded rc/0.15 sections, with its migration section), then `0.15.0` (provider alignment) and per-crate entries. |
| Publication | `rust-release.yml` keeps `cohort-json: '{}'` at rest; each release is a reviewed PR that arms and then disarms a named cohort. |
| CI on main | Green. |

**Version line.** `1.0.0-rc.1` was never published, so main was relabelled
`0.14.0` (#955) rather than yanked. The additive `0.14.x` patches added the
stable forms. `0.14.0` and then `0.15.x` are published; `0.15.0` moved the
provider line rather than taking a theme (see below). The breaking themes
now arrive one per minor, `0.16.0` through `0.22.0`, so each release has one
migration section and consumers move between them in small steps rather than
in one jump. Mnemosyne follows the same pattern (Mnemosyne #396), and its RC
comes before Moirai's.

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
   `permits_per_second`; byte budgets as `max_*_bytes`. aequitas 0.12.0
   shipped #223 (`Byte` and exact integer construction), and 0.14.10 adds a
   typed `ByteSize` form beside each budget; the raw forms are deprecated
   in 0.16.0 and removed in 0.17.0.
4. **Public ties to 0.x crates.**
   - First-party Moirai crates off the provider line: `moirai-stream` `0.12`
     (re-exported by `moirai-iter`), `moirai-async-macros` `0.13` (re-exported
     `main`), `moirai-quic` `0.13` (facade `pub use moirai_quic as quic`,
     unconditional on Unix and Windows).
   - Third-party 0.x: `rustls 0.23` and `futures-rustls 0.26` types in
     `moirai-tls`, `moirai-quic` and `moirai-http::conn::Conn`.
   - Atlas providers: `aequitas 0.14.4` since 0.15.0 (`RateLimiter::new`,
     and `moirai_core::bytes` re-exports `Information` and `Byte`), `melinoe 0.10`
     (`moirai_parallel::melinoe_ext`, default facade feature),
     `themis-topology 0.11` and `mnemosyne-memory-core 0.9` (`moirai-gpu`).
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

Each patch is one reviewed PR (or a short stack), judged by a subagent for
overlap and monomorphization, and merged when green. `0.x` releases follow
the normal merge rule. Beta, RC and 1.0.0 publish only on Ryan's yes.

### 0.14.0: publish main's backlog

| Version | Crates | Work | Exit |
| --- | --- | --- | --- |
| 0.14.0 | workspace | This roadmap, then relabel the `1.0.0-rc.1` cohort to `0.14.0`, fold the unpublished `0.14.0`/`0.15.0`/`rc.1`/`rc.2` changelog sections into one `0.14.0` entry with a migration section, bump `moirai-stream`/`moirai-async-macros`/`moirai-crypto` where their sources changed, move to aequitas `0.12` (breaking, its types are public), arm `cohort-json` with QUIC `0.13.0` in the cohort (the facade depends on QUIC unconditionally), and set each README's dependency line to the version it publishes as (they still name `0.1` to `0.6`). Publication waits for #833 and #896, as already decided for the QUIC release. `moirai-runtime` can only be verified for packaging once QUIC `0.13.0` packages with it: its QUIC dependency still names `0.12.0`, so verification resolves the published QUIC `0.12.0` and its `0.12` graph, where `mnemosyne-arena 0.8.0` fails to compile. | Fresh-registry consumer builds every published crate; `cargo semver-checks` against each crate's last published version (`0.13.0`, or `0.12.x` for runtime, utils, tls, http, quic, crypto, stream, async-macros) shows only the listed breaks. |

### 0.14.x: add the stable forms (additive)

Breaking work that merges before 0.14.0 is published rides in 0.14.0; its
row says so.

| Version | Crates | Work | Exit |
| --- | --- | --- | --- |
| 0.14.1 | workspace | #791: recover or retire the six held branches (task lifecycle and deadlines among them); retarget or close the HTTP perf drafts #758 and #760, which still name 0.12.8. Evidence-only unless a branch is recovered; a recovered branch that changes public API goes to the minor that owns its theme (0.17.0 to 0.22.0). Recovered so far (additive): the idle-hook drain, task-wait deadlines, awaitable task handles with waiter release on drop (ADR 0083), and async task ownership and settlement: shutdown cancels parked async work, results publish before waiters, and destructor and waiter panics are contained (ADR 0084). The shutdown sweep now cancels every task before waking any. Each held ref's outcome is in [#791 held refs](#791-held-refs). Held for 0.17.0: the `ExecutorMetrics` `publication_panics` and `waiter_panics` counters, which add fields to an exhaustive public struct. | Each ref has a linked PR or retirement proof. |
| 0.14.2 | iter | Moved into 0.14.0: #801 landed before 0.14.0 was published, so its breaking parts ride in that release. `AsyncIterator` is poll-driven (ADR 0018), adapters are lazy and never `block_on` inside `poll`, `take`/`skip` stop pulling, and terminals store the in-flight future inline. | Done (#801 regression tests). |
| 0.14.3 | iter, parallel | Typed `ExecutionError` for the `moirai-iter` execution contexts (no `Box<dyn Error>`; landed before 0.14.0, so it rides in 0.14.0). In `moirai-parallel`, fallible `try_*` variants beside the panicking `par_*` functions and a sequential fallback when the executor is shutting down, matching `join_with`; real `AsyncContext` on the runtime behind the existing synchronous `execute`/`execute_iter` signatures. Done: #912, #913, #915 (executor `_or_inline` fan-out, scope flush), #916, and the `AsyncContext` blocking-lane batches. | Serial-oracle tests for each `try_*`. |
| 0.14.4 | core, async, iter, scheduler, metrics | Done before this roadmap: #830 moved the #781 durations to `Duration`/`Instant` and the rate limiter to `aequitas::Frequency`. Byte budgets remain for 0.14.10. | #781 stays open for bytes only. |
| 0.14.5 | core, executor, async, http, transport, pal | Constructors and builders for every public config and stats struct, so 0.17.0 can make fields private and add `#[non_exhaustive]` without stranding callers; a new `TaskBuilder` constructor without the dummy id; `no_std` `Instant` documented as a tick, with a caller-supplied clock through a new constructor. Existing fields and `new()` stay unchanged. Done: `with_*` setters or the crate's existing builder, constructors for structs other crates build, getters everywhere, and snapshots for the atomic metrics (`ExecutorMetricsSnapshot`, `ServerStats`/`UdpStats::snapshot`); the structs are listed in the 0.14.0 changelog. Structs whose fields are already private (`WebSocketLimits`, `ProcessWaitPolicy`, `WindowConfig`, `WebViewConfig`) needed nothing. | Doctest per builder. |
| 0.14.6 | executor, scheduler | `ExecutorBuilder::try_build -> Result<_, ExecutorError>`; outline the `C`-independent part of `admit_job`. The allocation-free queue-full error needs a new payload, so it waits for 0.18.0. Done in #918. | Doctest for `try_build`; no `spawn` regression. |
| 0.14.7 | core, executor, iter | Documented replacements for cross-crate `#[doc(hidden)] pub` items (`MapOutput`, `MapOutputChunks`, `diagnostic_*`). `MapOutput`: `HybridExecutor::map_collect_chunks_or_inline` replaces it in every consumer, and the hidden type is deprecated, moving into the executor in 0.16.0. `diagnostic_*`: documented as unstable feature-gated benchmark probes outside semver, like the scheduler probes; no longer hidden. The `cfg(fuzzing)` IPC layout hooks stay hidden, since only the separate fuzz workspace builds them. | No workspace crate needs a hidden item. |
| 0.14.8 | http, tests, fuzz | #766: 1xx interim responses, `Connection` token list, HTTP/1.0 keep-alive. #779: `ipc_layout` fuzz reaches its overflow branches; vacuous ordering assertions replaced. | Regression tests; overflow branches covered. |
| 0.14.9 | pal, crypto | #787 via #789 (merged); #810 via #812 and #943 (merged; #943 replaced draft #813). #787 is still open on GitHub after #789 merged. | Issues closed by those PRs. |
| 0.14.10 | aequitas (provider), then core, async, http, sync, iter, parallel, pal | Root fix aequitas#223 shipped in aequitas 0.12.0 (`Byte`, exact `Quantity<u64>`/`Quantity<usize>` construction). That is an aequitas minor, so the bump rides in 0.14.0 while 0.14.0 is unpublished. `moirai_core::bytes::ByteSize` plus a typed form beside every public byte budget (webview excepted, as it leaves in 0.22.0; QUIC follows #831 with the Atlas release task). Raw forms are deprecated in 0.16.0 rather than here, so a downstream `-D warnings` build does not break on a patch. Audit complete outside QUIC: #924 plus the follow-up covering `UdpBufferConfig`/`UdpBufferSizes`, `SharedMemory`, `ShardedResourcePool::take_at_least`/`SizeBounded` and the `moirai-async` byte counters. Left for QUIC (#831/#896): `QuicConfig::new`'s `max_frame_bytes` and the `QuicConfig`/`QuicStream` `max_frame_bytes` getters, and the `ConnectionMetrics` fields `sent_bytes`, `received_bytes`, `congestion_window_bytes` and `path_mtu`. | Every byte budget has a typed form. |
| 0.14.11 | tls, quic, http | Moirai-owned newtypes for the rustls/futures-rustls types on the public surface; raw re-exports stay, to move behind `rustls-compat` in 0.21.0. Done for tls and http: `TlsServerName`, `TlsCertificate`, `TlsPrivateKey`, `TlsRootStore`, `TlsClientConfig`, `TlsServerConfig`, `TlsClientStream`, `TlsServerStream`, `TlsAcceptor` and `TlsError`, with `TlsConnector::handshake`/`from_client_config` and `Conn::from_tls`/`into_tls` beside the raw forms. QUIC remains (the `rustls` re-export, `RootCertStore` in `QuicEndpoint::client`/`server`, `Identity::new`, `QuicConnection::peer_certificates`, `QuicError::Tls`), after #896 and #831. | Every public rustls use has a newtype path. |
| 0.14.12 | pal | #848 step 1: the event-wait seam Métis needs (no presentation types), after #789 and #833 as #848 asks. Done (ADR 0096): `moirai_pal::event_wait` with `EventWait` (thread-bound wait on a wake or, on Windows, the thread's message queue, with an optional deadline), `WakeHandle`/`Waker` to end it from any thread, and `WakeTarget` for loops Moirai does not own (winit, AppKit, the browser). `NativeWindow::wait_events` and the WebView2 pump use it. Linux, macOS and browser loops integrate through `WakeTarget`; no timer deadline is exported, because the timer and reactor drivers wake the waker themselves. | Métis builds on the seam. |
| 0.14.13 | executor, iter, scheduler | Monomorphization from a `cargo llvm-lines` pass, internal only (plus one documented panic-payload change: a panicking identity `Clone` in `ParallelIter::reduce` surfaces as the fan-out's partial-execution panic). Known target: chunk orchestration in `for_each_indexed`/`map_reduce_indexed` (one copy per scheduler class and closure pair) moved into a non-generic inner function. Done for `for_each_indexed`, `map_reduce_indexed` and `ThreadScheduler::scope` (54,687 to 37,132 LLVM lines on a probe binary), for `moirai_parallel::scope` (about 460 to 170 lines per body), and for the `moirai-iter` execution contexts, `ParallelIter::reduce` and the parallel iterator split drive (141,792 to 88,379 lines on an iter probe binary, timings within noise). A second pass moves the rest of the split drive behind one `dyn` branch with the lock in the non-generic join, keys context chunking by item type and result slots by result type, and drops `ParallelIter::reduce`'s identity and chunk-list vectors (113,616 to 84,054 release lines on a pipeline probe; split drive per pipeline 696 to 322; timings within noise). Scheduled jobs: only the taken storage branch is compiled per job type and panic payloads drop in one shared function (`basic_usage` 25,553 to 23,121 lines). Measure with `CARGO_PROFILE_RELEASE_LTO=off`: thin LTO hides most of the output from `cargo llvm-lines`. Per-type spawn and channel paths: async future state, spawn registration and closure spawn settlement share one erased path per output type (#945; the async state is pinned at 104 bytes); oneshot waker functions and the task-handle wait are value-free (#944); the MPMC channel's lock, waiters and signals are non-generic (#948, 2,134 to 1,202 lines per item type, bounded send and receive faster). Left as is: the async mpsc control part, whose erased form measured 2.5% slower on polled send and receive, and a spin-free result-slot wait, which added 6 to 12 ns per completion. | llvm-lines, size and bench deltas; no `benchmark_contracts` regression. |

QUIC runs beside this line: #833, #896 and #831 (owned by the Atlas release
task) land, then QUIC `0.13.0` publishes with the `0.14` cohort it needs.
Its throughput, memory and allocation work continues as QUIC patches.

#### #791 held refs

Every commit on the six held refs was compared with main (112 unique
commits; the `codex/*` commits also sit on the rescue branch).

| Ref | Outcome |
| --- | --- |
| `fix/idle-hook-drain` | On main (#925). Retire. |
| `codex/task-deadlines` | Wait deadlines on main (#926); the sleeper-exit test is superseded on main (#656). Retire. |
| `fix/pal-webview-limits-gate` | `webview_limits` gating and typed clipboard refusals are on main; the `0.10.1` advisory bump is obsolete. Retire. |
| `codex/result-wake` | Awaitable handles and waiter release on main (#928); the `StateWord` split is superseded. Left: the result-cell waiter state machine (`b9dcf909`, `885c5474`), additive but an unsafe rewrite on top of main's `take_waiter`. |
| `codex/task-lifecycle` | Result awaiting and nested results on main (#928, #929). Left: the same result-cell items. |
| `rescue/moirai-moirai-618-task-lifecycle` | Settlement and retention on main (#929, #930); cancel-before-wake recovered in #937. Breaking: owned completion waiters and shared shutdown ownership (the rescue branch's ADR 0089 and 0090) in 0.20.0, typed executor errors and fallible `Timer::new`/`sleep` in 0.18.0, the `ExecutorMetrics` panic counters in 0.17.0. Owner's call: the QUIC diagnosis scripts and workflows (about 24 commits). Stale: the dependency floors, which 0.16.0 replaces with current versions. Do not recover from merge `7f08015c`, which drops `KNOWN_DEADLINE_LIMITS`. |

### 0.15.0: provider alignment (shipped)

Published Dec 31 to Jan 1 outside this plan's theme order. It moved the
provider line (core, pal, async, scheduler, executor, transport, iter and
parallel to `0.15`, with `moirai-gpu 0.14`, `mnemosyne-memory 0.17` and
`aequitas 0.14.4`), then tls and http `0.15.0`, QUIC `0.13.0` and the
runtime facade `0.15.0`. Its migration section is the changelog's `0.15.0`
entry. It took none of the themes below, so each moves up one minor: the
Deprecations theme planned as 0.15.0 is now 0.16.0, and the last theme is
0.22.0.

Versions are now per crate. A theme's minor is the runtime facade's line;
each crate the theme changes takes its own next minor (for example sync,
metrics, utils and gpu are still on `0.14`), and crates it leaves alone take
no bump.

### 0.16.0 to 0.22.0: breaking changes, one theme per minor

Each minor carries one theme and its migration section. A `.1` patch after
each moves tyche, Métis and Gaia onto it; Coeus, Apollo, Hephaestus and
Consus move in that patch only when the minor changes crates they use, and
all seven move in 0.22.1. Anything a consumer hits is fixed at the root here.
Exit for every row: the semver-checks diff equals that release's migration
section, and the consumers moved in its `.1` build on it.

| Version | Theme | Work |
| --- | --- | --- |
| 0.16.0 | Deprecations | Remove the hidden `MapOutput` types deprecated in 0.14.7 (#1061: they now live privately in the executor's ordered collector); deprecate the raw byte-budget forms beside their typed `ByteSize` forms (0.14.10; #1064, with the structs that still lack typed constructors in #1065); latest versions of the dependencies 0.15.0 did not move, replacing the stale floors (syn 3 #1066; aes-gcm and chacha20poly1305 0.11, getrandom 0.4 and proptest 1.12 #1069; criterion 0.8 #1070; PyO3 0.30 #1071). Two stay behind: `windows` 0.101 waits for `webview2-com` and `accesskit_windows` to move (#1072), and rustls past 0.23.47 waits for `moirai-quic` to stop using rustls' deprecated ring provider (#1073, with the QUIC release work). `moirai-stream` and `moirai-async-macros` depend on no other Moirai crate, so they had no provider line to join. |
| 0.17.0 | Growable types | Remove the raw byte-budget forms; `#[non_exhaustive]` on public error, event, config and strategy enums and structs (about 55 of 69 enums today lack it); private fields on config, stats and snapshot structs (builders and getters exist since 0.14.5), with `ExecutorMetrics` and `ServerStats` exposing values instead of atomics; the `publication_panics` and `waiter_panics` counters join `ExecutorMetrics`. |
| 0.18.0 | Typed errors: execution | `String` and `Box<dyn Error>` payloads in moirai-core, moirai-executor, moirai-scheduler and moirai-pal become typed errors, including the allocation-free queue-full error and the typed executor errors from the held rescue branch; fallible `Timer::new` and `sleep`. |
| 0.19.0 | Typed errors: I/O | The same for moirai-http, moirai-transport, moirai-tls, moirai-iter and moirai-sync. |
| 0.20.0 | Task ownership | Owned completion waiters and shared shutdown ownership (the rescue branch's ADR 0089 and 0090, to be renumbered, since main's 0089 and 0090 cover other decisions), recovered onto main's settlement and retention code. |
| 0.21.0 | Features and generics | `rustls-compat` and the facade's `quic` re-export behind opt-in features; `melinoe_ext` and the themis/mnemosyne-core GPU planner behind non-default features; `Group` and `FunctionCoroutine` generic over their closure instead of boxing. |
| 0.22.0 | Presentation move | #848 steps 2–4: remove the window, WebView and canvas code once Métis has taken it. |

Mnemosyne is not a theme: Moirai already moved to `mnemosyne-memory 0.17` in
0.15.0, and later Mnemosyne minors land in the next Moirai minor, as with
any other dependency.

### 0.22.x: evidence (additive)

| Version | Work |
| --- | --- |
| 0.22.1 | Move all seven consumers to 0.22; fix anything they hit at the root here. |
| 0.22.2 | Close Atlas handoffs F04/F05 and Atlas sprints v0.4.0, v0.7.1, v0.9.3 and v0.9.4 in [the handoff inventory](atlas-v1-handoffs.md). |
| 0.22.3 | Run the non-hardware evidence sprints in [the checklist](checklist.md#sprint-exits) (its v0.12.x, v0.13.x and v0.15.x checklist sprints, which are not these release numbers). |
| 0.22.4 | Latest dependency versions everywhere; public API inventory against the freeze; docs and examples pass on the Rust floor. |

### 1.0.0-beta.1, 1.0.0-rc.1, 1.0.0

Each waits for Ryan's yes. Beta freezes the API once 0.22.x is quiet and
the aequitas gate below is met; the RC follows Mnemosyne's RC; 1.0.0
promotes the last RC unchanged.

### 1.0.x: hardware and distribution evidence

| Version | Work |
| --- | --- |
| 1.0.1 | NUMA two-pass stealing on a multi-socket host (MOI-NUMA-STEAL-BENCH-001). |
| 1.0.2 | Native Windows and Apple host receipts that need owner hardware, for whatever stays in Moirai after the Métis move. |
| 1.0.3 | PyPI trusted publication and the wheel matrix (MOI-REL-060), `moirai-python` aligned to the facade. |
| 1.0.4 | Continuing QUIC throughput, memory and allocation work, released as compatible patches. |

## External gates

- **Mnemosyne** (sibling task, Mnemosyne #396): Moirai is on `mnemosyne-memory 0.17` since 0.15.0
  and takes later Mnemosyne minors in its next minor; Mnemosyne's RC publishes before Moirai's.
- **aequitas#223**: byte units for 0.14.10.
- **aequitas 1.0**: Moirai's default API exposes `aequitas::Frequency`
  (0.14.4) and byte units (0.14.10). Root fix: take aequitas to 1.0 before
  the Moirai beta. If that is not ready, the stable surface also gets std
  forms (`Duration` periods with a burst count, plain byte counts) and the
  aequitas forms move behind an `aequitas` feature in 0.21.0 until aequitas 1.0.
- **Métis**: gets the event-wait seam in 0.14.12 and the presentation code in 0.22.0.
- **tyche**: moves from Moirai `0.13` to `0.14`, then to `0.15`, then to each of `0.16` through `0.22` in its `.1` patch, then to the RC.
- **Owner-only**: GitHub release tags and approval for the beta, every RC and 1.0.0
  publication; hardware receipts in 1.0.2.
