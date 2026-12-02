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

- standing: Pass the workspace quality, documentation, SemVer and package gates.
  Close open correctness items affecting the supported release.

## Release baseline

Reviewed default branch [aae9ba6f](https://github.com/ryancinsight/Moirai/tree/aae9ba6f0e8279a288df04d7958ee53578cb40eb).
Cargo inventory has 22 workspace members and a standalone fuzz workspace.
The Rust support floor is 1.95. The repository pins build toolchain 1.97.0.

- The [Runtime 0.12.0 release](https://github.com/ryancinsight/Moirai/releases/tag/crate-moirai-runtime-v0.12.0)
  and cached index establish the public baseline. Some 0.12.0 packages have
  different source commits. Record the source and checksum per archive.
- The [Crypto 0.12.1 release](https://crates.io/crates/moirai-crypto/0.12.1)
  already shipped. Keep its release receipt and prove that downstream locks
  select the patched provider.
- The cached index confirms 18 of the 19 exact Rust release versions. Confirm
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

Read these in dependency order. The version labels are targets for the workspace
release train. A patch changes compatible behavior, dependencies or packaging.
A patch sprint that only produces evidence may close without a release. A minor
adds capability or carries an explicitly reviewed pre-1.0 compatibility change.
Document any such change with a migration and verify actual consumers. Allocate
additional patch numbers consecutively when needed. Once beta starts, use
numbered prereleases for fixes until the stable contract passes. See
[CONTRIBUTING.md](../CONTRIBUTING.md#releases) for the repository release workflow.

| Target | Deliverable | Acceptance and dependencies |
| --- | --- | --- |
| **v0.12.1** | Reproduce the published runtime and qualify core lifecycle. Fix compatible regressions in task/result/waker ownership, cancellation and shutdown. Audit the root and fuzz lock identities, capture the version/feature/target inventory, and check package inputs for tracked core dumps. | A fresh registry consumer verifies Runtime and the patched Crypto dependency where applicable. Join returns its documented result during panic, cancellation and shutdown races. Each future/result drops once, workers quiesce, and the packaged file inventory passes the [core-dump check](../backlog.md#MOI-RUNTIME-CORE-DUMP-001). Record [coverage](../backlog.md#ISSUE-004) and [unsafe obligations](../backlog.md#ISSUE-005). |
| **v0.12.2** | Close core interleaving gaps and rehearse archive replays. Review the sharded registry and record a fork/join, spawn/join, and ordered map/reduce baseline. Repair the release metadata gate and verify the required judge context through its own rollout if authorized. | Production-backed or explicitly bounded models exercise deque claim, poll/cancel/complete, and result publication with stress replays. [M-core-execution](#M-core-execution) passes. [Registry review](../backlog.md#MOI-SPAWN-GLOBAL-MUTEX-REVIEW-001), [package fixtures](../backlog.md#MOI-QUIC-PACKAGE-FIXTURES-001), [judge](../backlog.md#MOI-JUDGE-STATUS-WORKFLOW-001), [PR metadata](../backlog.md#MOI-PR-METADATA-GATE-001). |
| **v0.13.0** | Deliver the bounded native runtime surface. Move futures-I/O trait adapters into async and migrate TLS to that shared boundary. Reconcile the Unix readiness contract with ADR 0014 and review ADR 0067 before promoting Windows completion. Deliver the supported slice of async seek, select, IPv6 and graceful shutdown. | Native and compatibility paths transfer identical bytes with the right waker across EOF, cancellation, and vectored I/O. Minimal/default builds exercise listener, file and process boundaries. Opt-in compatibility gets a separate build. [Reactor](../backlog.md#MOI-NATIVE-REACTOR-001), [I/O ownership](../backlog.md#MOI-FUTURES-IO-COMPAT-001), [seek](../backlog.md#MOI-ASYNC-SEEK-001), [local-runtime parity](../backlog.md#MOI-TOKIO-PARITY-STAGE-B1). |
| **v0.13.1** | Harden PAL timers, reactor registration and transport backpressure. Verify HTTP/1.1 and TLS contracts, fixture packaging, and source/registry dependency alignment. | Real Linux, Windows and macOS tests cover documented paths. Timer workers stay bounded under fanout with waker replacement and cancellation. Verify TLS negotiation/rejection and bounded HTTP bodies, deadlines and cleanup. [Timer fanout](../backlog.md#MOI-PAL-TIMER-FANOUT-001), [I/O comparison](../backlog.md#MOI-ASYNC-IO-COMPARISON-001), [package fixtures](../backlog.md#MOI-QUIC-PACKAGE-FIXTURES-001). |
| **v0.13.2** | Replay and qualify the native QUIC promotion gate. Recover canonical-lock evidence, and track handshake recovery and established-stream throughput separately. | Full original CUBIC domain passes on the candidate graph with exact bytes, including the 16-stream, 128-message maximum-frame loss rows and original deadlines. Retain mixed-policy results, fairness, buffers, cancellation and shutdown. A recovery-policy change requiring new public behavior moves to a minor. [Recovery](../backlog.md#MOI-QUIC-RECOVERY-001), [promotion](../backlog.md#MOI-QUIC-PROMOTION-001), [lock provenance](../backlog.md#MOI-QUIC-EVIDENCE-LOCK-001), [historical audit](../backlog.md#MOI-QUIC-HISTORICAL-AUDIT-001). |
| **v0.14.0** | Qualify the bounded WASM surface and the WebView package boundary. Finish cooperative turns, Promise ownership and browser Fetch for the declared engine matrix. | Chromium, Firefox and WebKit traces verify progress, deadlines, typed rejections and callback release. Match WebView package metadata to its Apple host contract. Any new worker surface needs a named consumer and its own ownership and capability proof. [Cooperative executor](../backlog.md#MOI-WASM-COOPERATIVE-EXECUTOR-001), [Promise](../backlog.md#MOI-WASM-PROMISE-FUTURE-001), [Fetch](../backlog.md#MOI-WASM-NETWORK-FACADE-001), [engine traces](../backlog.md#MOI-WASM-HEADLESS-TRACE-001). |
| **v0.14.1** | Qualify installed WebView2 and claimed Apple hosts. Fix compatible lifecycle and isolation defects in PAL and WebView, and attach a real Metis consumer run. | Windows passes 30 full parallel runs **per feature set** with zero timeouts and no result beyond 30 s in the six specified tests. Record installed runtime, wait spans, input, captured bytes, denial, exit, remount and resource counts. Record real WKWebView checks separately for macOS, simulator and provisioned devices. [Windows preview](../backlog.md#MOI-WEBVIEW-PREVIEW-CAPTURE-TIMEOUT-2026-09-24), [Windows matrix](../backlog.md#MOI-PAL-WINDOWS-CI-001), [wait spans](../backlog.md#MOI-WEBVIEW-WAIT-SPAN-TESTS-001), [Rust provider](../backlog.md#MOI-WEBVIEW-RUST-PROVIDER-ACCEPTANCE-2026-10-13), [Apple evidence](../backlog.md#MOI-APPLE-HOST-EVIDENCE-001). |
| **v0.14.2** | Rehearse package-specific releases and Python wheels. Reconcile WebView distribution and qualify the PyO3 lifecycle wrapper. | Verify effective trusted publishers, normalize and unpack crates, then run clean registry consumers at the Rust floor. Install CPython 3.10–3.13 wheels across the committed Linux, Windows and macOS matrix. Assert exact metadata, worker counts, join, repeated shutdown and invalid construction outcomes where documented. [crates.io](../backlog.md#MOI-REL-061), [PyPI](../backlog.md#MOI-REL-060). |
| **v0.15.0** | Final pre-1.0 API changes and migration. Review facade exports alongside public leaf APIs, errors, feature forwarding, proc macros, target and provider support. Establish the supported API inventory and publish migration examples. | Registry-only applications compile at the support floor under the declared feature matrix. Exercise Apollo's provider contract, Metis process/network/host paths, and Consus's store-agnostic HTTP/TLS consumption. Match the candidate consumer revision, command and output to each claimed contract. |
| **v0.15.1** | Close API, performance, documentation and support-matrix evidence on the final pre-1.0 release line. | Evidence compares pre/post on the same host and fixtures. Preserve results, p50/p95/p99, allocations, retained bytes and cleanup. Resolve regressions against the recorded budget before freeze. All claimed native, browser and distribution rows have evidence or an owner-approved scope decision. |
| **v1.0.0-beta.1** | Freeze the stable API, features, platforms and distribution cohorts. | Record normalized public API and feature snapshots, migration diffs from the published line, release graph, and independent provider/consumer proofs. Publish prerelease packages through approved registry identities. |
| **v1.0.0-rc.1** | Rehearse the exact release candidate. | Repeat the beta gates, supported host and consumer runs, original QUIC evidence, packaging, docs and supply-chain verification. Produce the exact per-package release order and checksums. If code, relevant inputs or features change, qualify the next numbered RC. |
| **v1.0.0** | Publish the authorized stable cohort in dependency order. | Repeat applicable gates on the stable tag and normalized archives. Verify public index and wheel receipts, then run fresh installs and downstream smoke tests. Close the backlog after the receipts link to the exact published versions. |

## Crate work

The Cargo manifests own versions. Crates in the Rust cohort qualify in
dependency order computed from their normalized Cargo metadata at each release.
Use the [release checklist](../docs/checklist.md#cohort-and-publication) to
track individual artifacts, including exceptions such as Crypto 0.12.1.
Harnesses qualify with the versions they test.

| Cargo package | First sprint → final pre-freeze checkpoint | Crate-specific exit |
| --- | --- | --- |
| `moirai-utils` | 0.12.1 → 0.15.1 | Queue/result-cell ordering and exactly-once drop under contention. Any shared backoff preserves per-site spin budgets. Verify the advertised minimal feature surface. |
| `moirai-core` | 0.12.1 → 0.15.0 | Task/result/channel ownership, typed failures, supported-target slab generation disposition, and Melinoe/Mnemosyne provider identity. Publish migration for any public trait changes. |
| `moirai-executor` | 0.12.1 → 0.15.1 | Spawn/join, poll/cancel/complete, panic and shutdown races quiesce and drop results exactly once. Capture task registry and wake-up cost distributions. |
| `moirai-scheduler` | 0.12.2 → 0.15.1 | Exactly-once work stealing across resize, idle wake-up, and priority routing. Verify any NUMA performance claim on a multi-socket host. |
| `moirai-sync` | 0.12.2 → 0.15.0 | Exercise admission, handoff, cancellation and closure with contended channels and resource pools. Preserve feature-minimal contracts. |
| `moirai-async` | 0.13.0 → 0.15.0 | Test native and opt-in trait adapters, seek waker replacement, documented I/O cancellation outcomes, and pooled work drain. Exercise minimal and documented compat features separately. |
| `moirai-async-macros` | 0.13.0 → 0.15.0 | Compile and run macro entry points in an external Runtime crate. Verify supported input, invalid diagnostics, hygiene and expansion dependency paths. |
| `moirai-pal` | 0.13.0 → 0.15.0 | Verify the OS-specific completion and timer paths, process cleanup, WASM provider lifetimes, and installed WebView2 runtime behavior across claimed targets. |
| `moirai-transport` | 0.13.0 → 0.15.0 | Local and IPC exact bytes, ownership, route errors, queue admission and close semantics. Assert resource bounds and visible feature contracts. |
| `moirai-crypto` | 0.12.1 → 0.15.0 | Preserve patched provider behavior, independent TLS consumer proof and signature/key compatibility at the floor. Audit the normalized dependency graph. |
| `moirai-tls` | 0.13.1 → 0.15.0 | Authenticate valid peers, reject incorrect trust/identity, and drain adapters on cancellation. Replay from an unpacked archive with canonical fixtures. |
| `moirai-http` | 0.13.1 → 0.15.0 | Bounded HTTP/1.1 request, response, and connection behavior with exact bytes, typed malformed/oversize errors and deadline/cleanup in a registry consumer. |
| `moirai-quic` | 0.13.2 → 0.15.1 | Real UDP, authenticated streams, exact data, bounded send buffers, canceled work and original loss/fairness evidence. Verify normalized archive size and fixture completeness. |
| `moirai-webview` | 0.14.0 → 0.15.1 | Apple packaged resources and native lifecycle. Verify bytes, MIME, bounds, navigation and shutdown on hosts claimed by the package, plus standalone distribution metadata. |
| `moirai-iter` | 0.12.2 → 0.15.1 | Ordered output, fallible/canceled work, empty and odd tails and reusable allocation behavior match serial oracles. |
| `moirai-parallel` | 0.12.2 → 0.15.1 | Verify scoped tasks, map/reduce, panic cleanup and exact ordering/cardinality against the documented Rayon-style subset. |
| `moirai-metrics` | 0.12.2 → 0.15.1 | Snapshot and counter semantics, metrics-off feature build, and measured hot-path overhead under the same workload. |
| `moirai-gpu` | 0.15.0 → 0.15.1 | Validate occupancy and launch shape boundaries against declared dimensions and resource limits. Keep device queue ownership with the relevant Atlas provider. |
| `moirai-runtime` | 0.12.1 → 0.15.1 | Verify root reexports, documented feature bundles and facade behavior in isolated consumers. Verify the native minimal/default QUIC and WASM selections separately. |
| `moirai-python` | 0.14.2 → 0.15.1 | Verify the PyO3 lifecycle facade, platform wheels, matching Cargo-derived version and installed import. Publish through PyPI only. |
| `moirai-tests`, `moirai-benchmarks`, `moirai-fuzz` | 0.12.1 → 0.15.1 | Track integration coverage, same-run benchmarks and standalone fuzz lock/corpus evidence. Keep these unpublished and replay relevant targets on each candidate. |

Equipment or external evidence controls the scope of several work items. Track
[isolated-core notifier measurement](../backlog.md#MOI-MPMC-NOTIFY-FENCE-COST-2026-09-24),
[multi-socket NUMA](../backlog.md#MOI-NUMA-STEAL-BENCH-001),
[Safari chooser behavior](../backlog.md#MOI-WASM-DOM-FILE-SAFARI-2026-09-14),
[Web Workers](../backlog.md#MOI-WASM-WORKERS-001) and
[consented device grants](../backlog.md#MOI-BROWSER-PERMISSION-POSITIVE-2026-10-13)
against their existing triggers. Resolve support decisions before beta. A
missing host, incomplete matrix or benchmark uncertainty leaves its claim open.
