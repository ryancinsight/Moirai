# Milestone ladder ([ADR 0088](../docs/adr/0088-release-scope-1-0.md))

<a id="M-core-execution"></a>

**M-core-execution** (0.12.0) needs: (none) — unified scheduler and parallel execution.

The 0.12 patch sprints finish the evidence on fetched default-branch commits.

- exit: Run `cargo run -p moirai-runtime --example basic_usage --locked --all-features`,
  then the same command for `book_task_spawning` and `book_parallel_reduce`.
- exit: Run `cargo nextest run -p moirai-tests --locked --all-features`.
- standing: Check exactly-once execution, task disposal, join, cancellation and shutdown
  against the lifecycle fixtures. Close open correctness items affecting this
  surface.

<a id="M-async-io-transport"></a>

**M-async-io-transport** (0.13.0) needs: M-core-execution — bounded native async I/O and transport.

Patches qualify each supported backend and the native QUIC recovery domain.

- exit: Run `cargo nextest run --locked --all-features -p moirai-async -p moirai-iter -p moirai-parallel -p moirai-transport -p moirai-quic`.
- exit: Run the [native QUIC workflow](../.github/workflows/quic-transport.yml) for
  the Linux/Windows native paths and the full controlled Linux CUBIC gate.
- standing: Check errors, timeouts, cancellation, resource bounds and exact payload
  bytes. Close open correctness items affecting the supported transport surface.

<a id="M-1.0"></a>

**M-1.0** (1.0.0) needs: M-async-io-transport — stable unified execution.

Publish the stable unified execution surface after the core and transport
exits, the 0.14 platform/distribution sprints, the 0.15 API sprints and the
release candidates. The [release checklist](../docs/checklist.md#v100-release-checklist)
defines the evidence and publication sequence.
The [1.0 roadmap](../docs/roadmap-1.0.md) schedules the API freeze, the
release candidates and the 1.0.x patches.

- standing: Pass the workspace quality, documentation, SemVer and package gates.
  Close open correctness items affecting the supported release.

## Release baseline

The package inventory was audited at [aae9ba6f](https://github.com/ryancinsight/Moirai/tree/aae9ba6f0e8279a288df04d7958ee53578cb40eb).
The execution sprint uses [5a38c1ba](https://github.com/ryancinsight/Moirai/tree/5a38c1bac7e857a4bd4de356a8a8f752be13ebe3)
as its merged source baseline. The [Atlas handoff inventory](../docs/atlas-v1-handoffs.md)
retains versions and features at the audited pin.
Cargo inventory has 22 workspace members and a standalone fuzz workspace.
The Rust support floor is 1.95. The repository pins build toolchain 1.97.0.

- The [Runtime 0.12.0 release](https://github.com/ryancinsight/Moirai/releases/tag/crate-moirai-runtime-v0.12.0)
  and cached index establish the public baseline. Some 0.12.0 packages have
  different source commits. Record the source and checksum per archive.
- The [Crypto 0.12.1 release](https://crates.io/crates/moirai-crypto/0.12.1)
  already shipped. Keep its release receipt and prove that downstream locks
  select the patched provider.
- At the audited pin, the cached index confirmed 18 of the 19 exact Rust release versions. Confirm
  `moirai-webview` availability from a fresh index before deciding its
  release version and cohort. [PyPI lists Python 0.7.1](https://pypi.org/project/moirai-python/#history)
  as the latest wheel release. The binding manifest inherits 0.12.0. Compare
  the installed 0.7.1 API and wheel matrix before the next wheel promotion.
- QUIC 0.12.0 is indexed. The [recovery board](../backlog.md#MOI-QUIC-RECOVERY-001)
  records 105/108 CUBIC and NewReno outcomes and 108/108 experimental BBR.
  The original CUBIC gate, established-stream limits and mixed-policy fairness
  still govern promotion. Historical lock provenance and current proof have
  separate checks.

## Release sprints

The release train picks up at the published Runtime 0.12.0 baseline.
Earlier version lines are release history. See the [changelog](../CHANGELOG.md)
and [published releases](https://github.com/ryancinsight/Moirai/releases).

Each planned minor has a `.0` capability sprint followed by consecutive
`.1`–`.9` sprints. Add `.10`, `.11`, and further numbered sprints when
compatible work or release-blocking evidence needs another slot. File each
carryover with its owning crate, predecessor, failed or missing acceptance test,
and the next check. Close the line after its required exits pass. A change to
the supported scope needs an explicit decision and a matching checklist update.

These numbers schedule work. An evidence-only sprint may close against the
existing version. Assign a publishable package version at release time under
[the repository's release workflow](../CONTRIBUTING.md#releases). Keep a
separate record of actual package releases, including the independent Crypto
0.12.1 receipt. Public additions and reviewed pre-1.0 breaks belong at a minor
boundary. If the final planned line still needs a public change after its
`.0` sprint, insert a minor with the same `.0`–`.9+` cadence before beta.
Use numbered beta and RC builds for subsequent candidate fixes.

Work proceeds in version order for release qualification. Independent evidence
can be gathered earlier. Native QUIC qualification depends on the self-contained
archives, current-lock provenance and the recovery checks. The Metis downstream
sprint depends on the qualified Windows and Apple rows it consumes. Freeze
depends on the independent consumer and package rehearsals.

Each row has a matching [exit checklist](../docs/checklist.md#sprint-exits).
Linked board items retain their status and detailed acceptance. The
[source and packaging audit](../gap_audit.md#v1-source-review) records the
reviewed findings and the evidence still required.

### v0.12.x Execution correctness and package integrity

| Target | Work and owners | Acceptance |
| --- | --- | --- |
| **v0.12.0** | Published Runtime baseline. Inventory the workspace, wheels, features and first-party dependency identities. | Record exact per-package source and archive receipts, the Rust floor, and the separate Crypto 0.12.1 release. |
| **v0.12.1** | Remove tracked core dumps from Runtime and the test harness. [Core dump item](../backlog.md#MOI-RUNTIME-CORE-DUMP-001). | A content scan finds no tracked ELF core artifacts, Runtime's clean Cargo package inventory has no core file, and the guard fails against a staged negative control. |
| **v0.12.2** | Make QUIC, Runtime, Crypto and TLS package tests self-contained. [Fixture and README item](../backlog.md#MOI-QUIC-PACKAGE-FIXTURES-001). | Compile all targets from each unpacked candidate archive, confirm fixtures match reviewed originals, and verify packaged README links, archive sizes and registry dependency resolution. |
| **v0.12.3** | Qualify Executor/Core/Utils task and result ownership. [Unsafe obligations](../backlog.md#ISSUE-005). | Exercise cancellation before and during poll, wake during poll, panic, abandoned handles and rejected admission through production state transitions and the public runtime. Observe one future disposal, at most one result publication and zero registered work after quiescence. |
| **v0.12.4** | Qualify Scheduler and Executor queue handoff, resize and shutdown admission. | Exercise actual deque owner/thief handoff and growth/shrink using numbered payloads. Verify each appears exactly once and no reclaimed storage is reused while held. Identify production index and storage edges outside today's steal-gate model and cover them directly or with a reviewed bounded proof. |
| **v0.12.5** | Qualify Core/Sync channel closure and supported-target slab semantics. [Notifier measurement](../backlog.md#MOI-MPMC-NOTIFY-FENCE-COST-2026-09-24) and [Shared backoff](../backlog.md#MOI-SPIN-BACKOFF-CONSOLIDATION-2026-09-30). | Verify drain/close, full rejection and multi-waiter handoff. Resolve 32-bit slab support from a target-specific proof or supported-target decision. A fence change also needs the two-producer model, 1,000 multiset runs and isolated-core A/B evidence. |
| **v0.12.6** | Verify canonical resolver and provider compatibility across Core, Executor, Scheduler, Utils and the standalone fuzz harness. | Check root and standalone fuzz locks outside the Atlas overlay. Assert the intended Melinoe identity and Mnemosyne/Themis boundaries. Exercise the Melinoe partition bridge and independent registry-only result handling at Rust 1.95. |
| **v0.12.7** | Qualify ordered output and allocation reuse in Iter/Parallel and shared result delivery in Utils/Async. See [retained stream qualification](#retained-stream-qualification). | Compare serial and parallel results on empty, odd-tail, fallible and cancelled cases. Verify partially initialized output drops once, reusable buffers retain their backing storage where promised, exhausted streams release storage, and Apollo chunked mutation touches each element once. |
| **v0.12.8** | Establish Runtime latency and memory baselines and resolve the ordered-stream polling regression. [Registry](../backlog.md#MOI-SPAWN-GLOBAL-MUTEX-REVIEW-001), [Result handoff](../backlog.md#ISSUE-010), [Fork/join](../backlog.md#MOI-FORK-JOIN-LATENCY-2026-09-10), [Parked pool](../backlog.md#MOI-PARKED-POOL-FIRST-REGION-2026-09-17) and [NUMA](../backlog.md#MOI-NUMA-STEAL-BENCH-001). | Separate producer/result transfer from worker wake using hot controls and 0.1/1/10 ms idle gaps. Record p90 for fork/join, p50/p95/p99, allocations, retained bytes and idle CPU. Compare the ordered and unordered stream controls on the same host. A NUMA performance claim requires the multi-socket oracle. |
| **v0.12.9** | Close the core execution milestone and confirm repository gates. [Coverage](../backlog.md#ISSUE-004), [PR metadata](../backlog.md#MOI-PR-METADATA-GATE-001), [Judge rollout](../backlog.md#MOI-JUDGE-STATUS-WORKFLOW-001) and [Board ordering](../backlog.md#MOI-BOARD-PRIORITY-ORDER-001). | Run all three facade examples and the full integration suite with real loopback binds. Record coverage and remaining reachable safety gaps. Check actual enforcement of the required contexts and record any owner action for settings. |

**v0.12.10+** continues this line if its `.9` exit requires additional compatible work or evidence.

#### Retained stream qualification

On the merged baseline, [#747](https://github.com/ryancinsight/Moirai/pull/747)
owns the shared one-shot channel, the inline stream path at limits zero and
one, and detached scheduling for higher limits. [#752](https://github.com/ryancinsight/Moirai/pull/752)
covers cancellation before the first receive poll. [#753](https://github.com/ryancinsight/Moirai/pull/753)
adds shared statically dispatched buffer admission and releases storage when
the stream first returns `None`. The last two changes need merged-source
and consumer evidence for the sprint exit.

- **v0.12.7** — Replay ordered output, cancellation before and after a receive
  poll, stale slot wakers, and source exhaustion with the stream held alive.
  Measure live heap before admission, at peak occupancy, after `None`, and
  after drop. Include a stale-waker case. The local 128-slot probe in #753
  retained 16 bytes after `None`, down from 6,272 bytes unordered and
  7,296 bytes ordered, with no escaped slot waker.
- **v0.12.8** — Archive paired polling and scheduled-throughput runs with exact
  and unknown source lengths, ready and self-waking futures, and limits
  1, 8, 32, and 128. Keep revision, feature set, toolchain, host and run
  order with the samples. At limit 32, the local unknown-length polling
  probe in #753 measured 13–14% lower time unordered and 3–4% higher time
  ordered. Compare registration timing and ordered output bookkeeping
  independently before choosing an optimization. Preserve the
  merged ownership and cancellation contracts.

### v0.13.x Native async I/O and transport

| Target | Work and owners | Acceptance |
| --- | --- | --- |
| **v0.13.0** | Deliver reviewed native async API additions. Qualify the merged Async futures-I/O adapters and TLS migration alongside seek, select, IPv6 and graceful shutdown. [Adapter ownership](../backlog.md#MOI-FUTURES-IO-COMPAT-001), [Seek](../backlog.md#MOI-ASYNC-SEEK-001) and [Local runtime API](../backlog.md#MOI-TOKIO-PARITY-STAGE-B1). Define the production QUIC dependency disposition under [Native graph](../backlog.md#MOI-QUIC-NATIVE-GRAPH-001). | Verify exact duplex/vectored bytes and EOF, seek completion with a replacement waker, selected branch and losing-branch cleanup, IPv6 loopback and bounded drain. Keep direct Tokio compatibility opt-in and prove migration for any affected TLS wrapper path. |
| **v0.13.1** | Qualify Unix readiness. Reconcile the edge-triggered proposal with the current ADR 0014 contract. [Reactor item](../backlog.md#MOI-NATIVE-REACTOR-001). | Run Linux epoll and Apple kqueue with read/write interest changes, register-after-WouldBlock, waiter replacement, hangup and descriptor reuse. The intended task wakes and no registration remains after drop. |
| **v0.13.2** | Compare Windows WSAPoll and the ADR 0067 AFD completion slice on real Windows. | Replay connect, generation churn, cancellation, close and terminal errors. Check pin/registration/cleanup and idle polling cost. Move any public reactor alias break to a minor with migration. |
| **v0.13.3** | Bound native PAL timer workers and verify filesystem test cleanup. [Timer fanout](../backlog.md#MOI-PAL-TIMER-FANOUT-001) and [FS guards](../backlog.md#MOI-FS-TEST-GUARD-REMOVAL-001). | Increase timer fanout while thread count stays constant. Verify deadlines, replaced wakers and cancellation cleanup. Defeating test-guard deletion fails the owning suite. |
| **v0.13.4** | Qualify Transport IPC, contained processes and native loopback. [I/O comparison](../backlog.md#MOI-ASYNC-IO-COMPARISON-001). | Round-trip exact bytes under saturation, routed-reply ownership, disconnect and timeout. Assert buffer ownership, process/descendant and registration cleanup. Compare native and opt-in compat on identical fixtures. |
| **v0.13.5** | Qualify Crypto, TLS and bounded HTTP/1.1 over native Async I/O. | Resolve patched Crypto in a clean registry graph. Verify six RSA schemes, trust/name rejection, truncated/oversized bodies, deadlines and connection cleanup. Replay TLS and HTTP outside the checkout. |
| **v0.13.6** | Restore current-lock QUIC provenance. [Canonical lock item](../backlog.md#MOI-QUIC-EVIDENCE-LOCK-001). | Generate current evidence against the exact root and diagnostic locks. Preserve original artifacts, reproduce rejection against the wrong lock, and make a lock-only change trigger the relevant workflow. |
| **v0.13.7** | Verify historical QUIC archives against immutable evidence. Depends on v0.13.6. [Historical audit](../backlog.md#MOI-QUIC-HISTORICAL-AUDIT-001). | Verify real archives at recorded Git commits. Reject moving refs, substituted or mutated inputs and historical evidence presented as current. Exercise the replay in CI with sufficient history. |
| **v0.13.8** | Investigate QUIC handshake and established-stream recovery separately. [Recovery item](../backlog.md#MOI-QUIC-RECOVERY-001). | Compare identical seeded profiles and shared-queue flows. Record handshake PTO/CRYPTO progress, established flow credit, congestion and deadlines, queue and buffer bounds, fairness and unsuccessful runs. Route incompatible corrections through a minor. |
| **v0.13.9** | Promote the native QUIC contract and close the transport milestone. [QUIC promotion](../backlog.md#MOI-QUIC-PROMOTION-001). | Verify real Linux/Windows default and minimal QUIC, ordered bytes, cancellation and bounded drain. Require a clean seeded CUBIC report with 108/108 verified pairs, including the original 1% loss, 16-stream, 65,560-byte case and zero known-limit entries. |

**v0.13.10+** continues this line if its `.9` exit requires additional compatible work or evidence.

### v0.14.x Browser and native host qualification

| Target | Work and owners | Acceptance |
| --- | --- | --- |
| **v0.14.0** | Deliver the declared WASM surface in Async/PAL. [Browser turns](../backlog.md#MOI-WASM-COOPERATIVE-EXECUTOR-001), [Promise ownership](../backlog.md#MOI-WASM-PROMISE-FUTURE-001) and [Fetch](../backlog.md#MOI-WASM-NETWORK-FACADE-001). | Prove bounded browser yielding, completion/rejection, waker replacement, typed admission limits and callback release on drop in a real engine. Review the public errors and build the declared WASM feature set. |
| **v0.14.1** | Expand the lifecycle proof to Chromium, Firefox and WebKit. [Engine traces](../backlog.md#MOI-WASM-HEADLESS-TRACE-001). | Apply the same value oracle to cooperative turns, timer/event wake, document cleanup and stop/remount. Confirm the 16 ms turn budget and progress through a macro-task yield on the declared hosts. |
| **v0.14.2** | Qualify Fetch and bridge limits across supported browser providers. | Verify exact body bytes at zero and the configured maximum, typed overflow, bodyless status, redirect rejection, abort cleanup and stale replies after remount. Verify native net workers are absent from the WASM graph. |
| **v0.14.3** | Resolve bounded browser file access in Safari. [Safari chooser item](../backlog.md#MOI-WASM-DOM-FILE-SAFARI-2026-09-14). | Exercise a real user-selected fixture. Verify exact bytes or the typed provider failure, stream cleanup and the supported capability. Preserve the 1 MiB per-read bound. |
| **v0.14.4** | Complete Windows PAL and installed WebView2 diagnostics. [Windows matrix](../backlog.md#MOI-PAL-WINDOWS-CI-001), [Wait spans](../backlog.md#MOI-WEBVIEW-WAIT-SPAN-TESTS-001) and [Test subscriber ownership](../backlog.md#MOI-PAL-TEST-SUBSCRIBER-001). | Execute the dialog/window inventory, pointer capture/re-entry and bridge tests. Confirm missing-runtime/profile error classification, each required wait span and the wait bound. Prove an intentionally failing control is caught. |
| **v0.14.5** | Close the Windows WebView2 preview flake. [Preview timeout item](../backlog.md#MOI-WEBVIEW-PREVIEW-CAPTURE-TIMEOUT-2026-09-24). | Run 30 full parallel runs in each of the two feature sets. All six tests avoid timeouts and the 30 s SLOW mark with original deadlines. Preserve slowest-wait events. |
| **v0.14.6** | Qualify the packaged Metis Windows provider. [Rust page provider](../backlog.md#MOI-WEBVIEW-RUST-PROVIDER-ACCEPTANCE-2026-10-13). | Verify real Rust/WASM handoff, malformed reply recovery, capture and shortcuts, permission denial, closed-peer handling, stale callback exclusion, BrowserProcessExited and profile cleanup. |
| **v0.14.7** | Qualify Apple WKWebView hosts and resource packaging. [Apple host item](../backlog.md#MOI-APPLE-HOST-EVIDENCE-001). | Check exact packaged bytes/MIME, traversal and bounds, native geometry, commands, scene reconnect and runtime shutdown. Record macOS, iOS simulator and provisioned iPhone/iPad outcomes separately. |
| **v0.14.8** | Resolve browser grant and worker capability claims. [Consented grants](../backlog.md#MOI-BROWSER-PERMISSION-POSITIVE-2026-10-13) and [Web Workers](../backlog.md#MOI-WASM-WORKERS-001). | Observe permission grants on a consented fixture, then verify deadline/drop and late track/watch cleanup. A new Worker API needs a named consumer and a minor with bounded resources and typed unsupported outcomes. |
| **v0.14.9** | Rehearse standalone WebView distribution and installed Python wheels. [Rust publisher](../backlog.md#MOI-REL-061) and [Python publisher](../backlog.md#MOI-REL-060). | Verify WebView's current index status and host metadata. Check CPython 3.10–3.13 wheel installs on Linux/Windows/macOS and classify changes against PyPI 0.7.1. Assert imports, exact metadata, invalid inputs, has-work, join and repeated shutdown. |

**v0.14.10+** continues this line if its `.9` exit requires additional compatible work or evidence.

### v0.15.x API stabilization and release rehearsal

| Target | Work and owners | Acceptance |
| --- | --- | --- |
| **v0.15.0** | Land the last planned public changes and migrations across direct crates, facade, features, errors and provider types. Resolve incompatible carryovers from previous lines, including any native QUIC engine boundary change. [Native graph](../backlog.md#MOI-QUIC-NATIVE-GRAPH-001). | Every compatibility change has old/new API evidence and a migrating caller. Build stated feature bundles at the Rust floor and settle the support inventory before freeze. |
| **v0.15.1** | Verify feature and target graphs from clean public manifests. | Resolve native minimal/default, full and optional bundles, WASM and the declared Core no-std target. Normal runtime dependency graphs omit Tokio unless opted in. Verify provider source identity and documented import names. Repeat the full transport qualification after an engine change. |
| **v0.15.2** | Qualify direct public Rust crate compatibility and Async proc macros. | Diff APIs against published baselines. Compile macro entry points externally with valid, invalid and hygiene fixtures. Check diagnosed breaking changes against their approved migrations. |
| **v0.15.3** | Qualify Apollo provider adoption and typed parallel work placement. | Run both Runtime-side Apollo contracts and an actual Apollo consumer. Assert whole-unit exactly-once work, correct order, reusable backing allocation and retained-owner cleanup. Match the tested provider pin. |
| **v0.15.4** | Qualify Metis and the shared RITK provider lock. | Replay Metis process/network/host paths on the candidate. In RITK verify applicable Runtime/Crypto lock resolution and exercise an installed startup/shutdown or I/O smoke. |
| **v0.15.5** | Qualify Consus's store-agnostic HTTP/TLS integration. | Run an actual caller against the candidate. Assert authenticated exchange, exact bounded body bytes, deadlines and cancel/connection cleanup. Consus owns its object-storage protocol and rollout. |
| **v0.15.6** | Close measured performance, allocation and device-planning contracts. | Compare on the same host and fixtures with value checks. Record hot/idle/contended tails, allocations and retention, Metrics on/off cost and GPU occupancy/launch-shape limits. Remove unmeasured speed claims from release docs. |
| **v0.15.7** | Close safety and coverage obligations for supported APIs. | Inventory current unsafe invariants, replay production concurrency tests and supported Miri or platform substitutes, and exercise standalone HTTP and IPC fuzz targets. Resolve remaining supported-surface correctness findings. |
| **v0.15.8** | Rehearse Rust/Python release sequencing and run the shipped docs. | Compute a dependency-first graph from normalized package metadata. Verify staged registry-only installs, unpacked package tests, wheel dry-run evidence and docs at declared features. Record how to resume partial publication without replacing published versions. |
| **v0.15.9** | Close the final planned pre-1.0 line and prepare beta approval. | Replay execution, transport and claimed platform gates at the candidate SHA. Each crate has a stable surface, exact evidence and release disposition. Resolve promoted known limits and review freeze readiness. |

**v0.15.10+** continues this line if its `.9` exit requires additional compatible work or evidence.

### v1.0.0 Qualification and release

| Target | Work and owners | Acceptance |
| --- | --- | --- |
| **v1.0.0-beta.1** | Freeze supported APIs, features, platforms and distribution cohorts. | Record normalized snapshots and migration diffs, release graph and independent consumers at the beta SHA. Publish prereleases only through approved registry identities. |
| **v1.0.0-rc.1** | Rehearse the exact release candidate after beta defects close. | Repeat native/browser/wheel matrices, full QUIC proof, consumer scenarios, supply-chain verification and package rehearsals. Material changes require a new numbered RC. |
| **v1.0.0** | Publish the authorized stable cohort in dependency order. | Repeat applicable checks on the stable tag and archives. Confirm public index and wheel receipts and verify independent fresh installs. Close the board after exact released versions resolve. |

## Crate work

The Cargo manifests own versions. Crates in the Rust cohort qualify in
dependency order computed from their normalized Cargo metadata at each release.
Use the [release checklist](../docs/checklist.md#cohort-and-publication) to
track individual artifacts, including exceptions such as Crypto 0.12.1.
Harnesses qualify with the versions they test.

| Cargo package | Primary work → closeout | Owning code and release evidence |
| --- | --- | --- |
| `moirai-utils` | v0.12.3, v0.12.5 → v0.15.7 | [Result cell](../moirai-utils/src/result_cell.rs) and queue ownership. Check one disposal and correct reuse under contention. Preserve per-site spin budgets and supported minimal features. |
| `moirai-core` | v0.12.3, v0.12.5, v0.12.6 → v0.15.7 | [Task/channel types](../moirai-core/src/lib.rs) and supported slab paths. Check result publication, waiter closure, typed rejection, first-party type identities and documented target support. |
| `moirai-executor` | v0.12.3–v0.12.4, v0.12.8 → v0.15.7 | [Async state](../moirai-executor/src/hybrid/async_state/future_state.rs), scheduler scope and [Melinoe bridge tests](../moirai-executor/tests/melinoe_registration.rs). Verify result/panic/cancel outcomes and idle drain. |
| `moirai-scheduler` | v0.12.4, v0.12.8 → v0.15.7 | [Chase–Lev deque](../moirai-scheduler/src/deque/chase_lev.rs). Verify owner/thief, resize, idle wake and priority placement. Require a physical multi-socket run for promotion of a NUMA result. |
| `moirai-sync` | v0.12.5 → v0.15.2 | [Resource pool](../moirai-sync/src/sync/resource_pool.rs), wait group and synchronization. Confirm typed admission, wake/release under contention and minimal-feature behavior. |
| `moirai-async` | v0.13.0–v0.13.4, v0.14.0–v0.14.2 → v0.15.2 | [I/O traits](../moirai-async/src/io/traits.rs), [file seek](../moirai-async/src/fs/file.rs) and timer/bridge entry points. Reproduce exact bytes, new waker and directed cancellation through the published adapters. |
| `moirai-async-macros` | v0.13.0 → v0.15.2 | [Entry-point expansion](../moirai-async-macros/src/lib.rs). External compile and run fixture checks dependency paths, valid entry point and invalid-input diagnostic. |
| `moirai-pal` | v0.13.1–v0.13.4, v0.14.1–v0.14.8 → v0.15.7 | [Platform selection](../moirai-pal/src/lib.rs), polling, timer and WebView2/WASM FFI. Preserve handle/waker ownership and verify selected OS paths at runtime. |
| `moirai-transport` | v0.13.4 → v0.15.5 | [Route ownership](../moirai-transport/src/route.rs), local/IPC/TCP and contained process contracts. Verify bytes, admitted capacity, deadlines, route rejection and cleanup on Linux/macOS/Windows where claimed. |
| `moirai-crypto` | v0.12.2, v0.13.5 → v0.15.4 | [RSA suite](../moirai-crypto/tests/rsa_signatures.rs). Retain its independent 0.12.1 receipt, replay on a clean registry dependency and confirm downstream locks. |
| `moirai-tls` | v0.12.2, v0.13.0, v0.13.5 → v0.15.5 | [Handshake tests](../moirai-tls/tests/handshake.rs) and shared I/O wrapper migration. Verify trust rejection, name mismatch and cleanup under cancellation from a registry consumer. |
| `moirai-http` | v0.13.5 → v0.15.5 | [Client](../moirai-http/tests/http_client.rs) and [server](../moirai-http/tests/http_server.rs) contracts. Verify bounded body policy, exact returned values and connection cleanup. |
| `moirai-quic` | v0.12.2, v0.13.6–v0.13.9 → v0.15.1 | [Loss fixtures](../moirai-quic/src/tests/loss.rs), engine provenance and [runtime boundary](../moirai-quic/src/runtime.rs). Close exact bytes, bounds and full matrix on the final dependency graph. |
| `moirai-webview` | v0.14.7, v0.14.9 → v0.15.8 | [Resource root](../moirai-webview/src/resource.rs), navigation and native AppKit/UIKit. Prove packaged bytes and MIME, support disposition, observed scene/app lifecycle and standalone archive identity. |
| `moirai-iter` | v0.12.7 → v0.15.3 | [Ordered storage fixture](../moirai-iter/src/stream/slots/tests/ordered_storage.rs), fallible and cancelled completion, and reusable backing allocation against serial oracles. |
| `moirai-parallel` | v0.12.7 → v0.15.3 | [Whole-unit partition tests](../moirai-parallel/src/ops/unit_tasks/tests/single.rs), scoped join and typed placement. Exercise documented Rayon-style operations and actual Apollo adoption. |
| `moirai-metrics` | v0.12.8 → v0.15.6 | [Collector](../moirai-metrics/src/collector.rs), snapshots and exporters. Check counters against executed events and measure overhead with Metrics disabled and enabled. |
| `moirai-gpu` | v0.15.0 → v0.15.6 | [Occupancy](../moirai-gpu/src/occupancy.rs) and launch geometry under declared bounds. Use deterministic CPU-side oracles for the planner and keep actual device-queue claims with the provider. |
| `moirai-runtime` | v0.12.1, v0.12.9, v0.13.9 → v0.15.9 | [Facade exports](../moirai/src/lib.rs) and external imports. Verify defaults/minimal, optional compat and provider graphs separately with shipped examples and registry consumers. |
| `moirai-python` | v0.14.9 → v0.15.8 | [PyO3 lifecycle](../moirai-python/src/ffi/mod.rs) and [wheel tests](../moirai-python/tests/test_moirai_binding.py). Verify construction and error mapping, join/shutdown and installed metadata against PyPI. |
| `moirai-tests` | v0.12.1, v0.12.9 → v0.15.9 | Unpublished integration harness. Exercise all native cases, including two TCP tests that require loopback binds. Record test counts and skipped/blocked prerequisites. |
| `moirai-benchmarks` | v0.12.8 → v0.15.6 | Unpublished same-workload controls and release-version contract. Keep correctness checks, phase timing, allocation counts and retained memory with raw evidence. |
| `moirai-fuzz` | v0.12.6 → v0.15.7 | [Standalone workspace](../fuzz/Cargo.toml) with its own lock. Replay HTTP response and IPC layout targets and record corpus, toolchain and lock identity. |

### Baseline publish order

The table shows the layers derived from locked Cargo metadata at the reviewed
commit. It includes target-specific and optional internal normal/build edges.
Recompute from the candidate's normalized archives before publishing. Validate
dev dependencies separately during unpacked-archive tests and check all external
registry providers before starting the release.

| Layer | Crates.io candidates |
| --- | --- |
| 0 | `moirai-async-macros`, `moirai-crypto`, `moirai-gpu`, `moirai-utils`, `moirai-webview` (distribution decision pending) |
| 1 | `moirai-core` |
| 2 | `moirai-metrics`, `moirai-pal`, `moirai-scheduler`, `moirai-sync` |
| 3 | `moirai-executor` |
| 4 | `moirai-parallel`, `moirai-transport` |
| 5 | `moirai-async` |
| 6 | `moirai-iter`, `moirai-quic`, `moirai-tls` |
| 7 | `moirai-http`, `moirai-runtime` |

Python's wheel release follows verification of its Runtime input. The tests,
benchmark and fuzz packages stay unpublished.

Equipment or external evidence controls the scope of several work items. Track
[isolated-core notifier measurement](../backlog.md#MOI-MPMC-NOTIFY-FENCE-COST-2026-09-24),
[multi-socket NUMA](../backlog.md#MOI-NUMA-STEAL-BENCH-001),
[Safari chooser behavior](../backlog.md#MOI-WASM-DOM-FILE-SAFARI-2026-09-14),
[Web Workers](../backlog.md#MOI-WASM-WORKERS-001) and
[consented device grants](../backlog.md#MOI-BROWSER-PERMISSION-POSITIVE-2026-10-13)
against their existing triggers. Resolve support decisions before beta. A
missing host, incomplete matrix or benchmark uncertainty leaves its claim open.
