# Release version contract

**Target Version**: 0.16.0 for Core, PAL, Scheduler, Executor, Async,
Transport, Parallel, Iterator, TLS, HTTP and Runtime. Sync takes 0.15.0
and QUIC 0.14.0. Utils 0.14.1 and GPU 0.14.1 are compatible patches the
0.16.0 manifests require. The 0.16.0 release PR selects exactly these 15
packages in the automatic publication cohort; restore the empty selector
after the registry receipts.

## #1089 provider update [minor]

- [x] [patch] Require Memory 0.17.1 and Memory Core 0.9.2; both locks resolve Memory 0.17.2, Memory Core 0.9.3 and Arena 0.14.3.
- [x] [minor] Move every normal consumer of Core 0.16 to a compatible dependency series, including optional and platform-specific edges.
- [ ] [minor] Verify the packaged graph and a clean crates.io consumer before closing the migration.
- [x] [minor] Publish the armed 0.16.0 cohort and disarm the selector (all 16 on crates.io 2027-01-02).
- [ ] [patch] Create the GitHub releases the tag step missed after an API error: moirai-parallel-v0.16.0 (tag exists), moirai-tls-v0.16.0, moirai-http-v0.16.0, moirai-runtime-v0.16.0, moirai-quic-v0.14.0 and moirai-gpu-v0.14.1, by re-running the failed Publish pending versions job of the release run for 8c2aa570.

The benchmark-contract test checks that the current target above matches the
workspace manifest and changelog. The [backlog](../backlog.md) owns active work.
This checklist records the evidence needed to close a release checkpoint.
The [Atlas handoffs](atlas-v1-handoffs.md) record downstream release evidence.

### Core 0.15.4 [patch]

- [x] [patch] Verify exact modes, public admission and cleanup under four inherited masks (#1055).
- [ ] [patch] Confirm hosted macOS and Linux coverage and the published archive.

### Core 0.15.3 [patch]

- [x] [patch] Exercise no-default, no-std marker and Mnemosyne-only configurations (#1054).
- [ ] [patch] Verify hosted CI and packaged feature tests after integration.

### Core 0.15.2 [patch]

- [x] [patch] Verify allocation ownership and remote unwind and segment alignment for fixed pool slots (#1052).
- [ ] [patch] Verify hosted checks and published Core consumption.

### Package verification [patch]

- [x] [patch] Check distinct PR keys and stable release keys (#1062).
- [x] [patch] Verify hosted package receipts for overlapping PRs #1046 and #1049.

### Scheduler 0.15.2 [patch]

- [x] [patch] Count both ring regions through growth, shrink and cross-thread final release. Check signed wrap with an observed capacity change.
- [ ] [patch] Verify hosted models and run the allocation regression against the published Scheduler archive once authorized.

### Component checks

- [x] [patch] Cross-check the PAL 0.12.2 Windows icon path and tests for x64 MSVC.
- [ ] [patch] Run the unbranded HWND test and the Métis branded reopen scenario on Windows before releasing PAL 0.12.2.

- [x] [minor] Verify [streaming](stream-fold.md) with prefix, boundedness,
  cancellation, worker overlap, nested progress and allocation tests.
- [x] [patch] Distinguish caller-only fold allocations from concurrent
  allocations and retain process-wide worker accounting.
- [x] [minor] Verify [indexed pipelines](stream-fold.md#indexed-pipeline) with
  stalled heads, single-worker cancellation, panic joins, per-stage bounds
  and full synthetic raster checks through the public graph.
- [x] [minor] Verify [stage policies](stream-fold.md#stage-policies) in both
  orders, including close during poll, a parked sibling and panic delivery.
- [ ] [minor] Publish the updated moirai-utils with sender closure notification
  before the dependent moirai-iter and runtime cohort.
- [ ] [minor] Publish moirai-stream before the first moirai-iter release that depends on it.

- [x] [minor] Integrate current main's 0.9.2 WebView fixes; classify pending native QUIC additions and the documented pre-1.0 UDP migration under workspace 0.10.0.
- [patch] The private allocator edge accepts Mnemosyne-memory 0.10; public
  mnemosyne-memory-core 0.3 budget types and all Rust implementations remain unchanged.
- [patch] `moirai-http 0.12.1` requires `moirai-crypto 0.12.2` for its
  allocation-free WebSocket key validation and streaming SHA-1, and
  `moirai-tls 0.12.1` for the shared default verifier.
- [x] [patch] Verify the [PAL 0.12.1 release](../gap_audit.md#pal-0121-registry-verification) at the Rust 1.95 floor and on 1.97.
- [ ] [patch] Following PAL 0.12.1, qualify vectored uploads with
  `moirai-async 0.12.1`, `moirai-tls 0.12.2`, and `moirai-http 0.12.2`.
  TLS enables `futures-io-compat` in Async and retains its adapter exports.
  HTTP also requires `moirai-crypto 0.12.2`.
- [patch] `moirai-http 0.12.3` reuses response ingress storage and keeps the
  vectored transport dependency floors. Check fixed-length, chunked, and
  EOF-delimited responses at and above the configured wire-byte limit.
- [patch] The same HTTP release shares vectored writes among requests,
  responses, and WebSocket frames. Check wire lengths, partial writes,
  control frames, and HEAD response body suppression.
- [patch] Server ingress shares bounded body-window reads with the response
  decoder. Check fragmented uploads, premature EOF, prefetched byte bounds,
  and request-head delimiters split across reads.
- [patch] `moirai-http 0.12.4` preflights server response size and writes
  the head into one allocation. Verify exact wire bytes at the inclusive
  limit, one-byte-over rejection, and HEAD response body suppression.
- [patch] `moirai-http 0.12.5` moves owned origin keys and recycles one
  small idle-pool allocation. Verify LIFO order, expiry, per-origin limits,
  default and non-default Host values, and stale-connection retries.
- [patch] `moirai-http 0.12.6` keeps one validated URI per redirect hop.
  Verify relative and absolute targets, default-port equivalence, fragment
  removal, method changes, and header filtering across origins.
- [patch] The same release borrows unchanged redirect fields and reuses a
  filtered buffer. Verify repeated Connection fields, preservation of field
  order, and removal of credentials and body headers across successive hops.

- [x] [patch] Fourteen real Chrome contracts, strict WASM/Windows compilation, and 1,310 native workspace tests.
- [x] [patch] Checked native method admission, registration compensation and exact callback lifetime.
- [x] [patch] Compiled Rust/WASM installed-WebView2 roundtrip, payload bounds, close/remount and profile cleanup ([actual Windows run](https://github.com/ryancinsight/Moirai/actions/runs/38539086879/job/115769121797)).

## Apple local increment (historical)

- [x] [patch] Darwin terminal leader cleanup; real descendant and status oracles.
- [x] [patch] Descriptor-free cancellation-owner rejection; WASM diagnostics.
- [x] [minor] moirai-webview 0.1.0 resource and native lifecycle implementation.
- [x] [patch] Real-file byte/MIME, traversal, symlink, socket/FIFO and inclusive-bound tests.
- [x] [patch] Apple ABI, resource, process and browser-PAL CI coverage.
- [x] [patch] Closed-peer instance messages, exact payload bounds and live-stall deadlines.
- [x] [patch] Exact capture-byte admission and production Windows PNG wiring; full computed boundary, production compilation and warning-denying checks pass.
- [ ] [patch] Continuous installed WebView2 preview acceptance on the new Windows CI job.
- [ ] [minor] Native input, lifecycle and device evidence from the active backlog.
- [ ] [minor] Provider publication and consumer standalone locks before release.

## v1.0.0 release checklist

Use the [sprint backlog and crate-specific exits](../backlog/milestones.md#release-sprints).
For each checked box, link the Git SHA, package versions, host/target, toolchain,
features, command or workflow run, and evidence artifact. Capture the lock digest
for evidence tied to dependencies. Record execution, publication and consumer
adoption separately. Evidence-only patch sprints can close against the existing
version.

### Sprint exits

Check each sprint after its linked acceptance criteria are met and the
evidence below is recorded. Record failure and blocked outcomes in the
owning backlog item, including the exact command and host.

#### v0.12.x Execution correctness and package integrity

- [ ] **v0.12.0** — Link the baseline commit, Runtime and Crypto receipts, cached index coverage, PyPI version and WebView distribution gap.
- [ ] **v0.12.1** — Attach before/after tracked-file and package inventories plus the guard's negative result.
- [ ] **v0.12.2** — Attach the four archive inventories, fixture checksums, unpacked compilation results and registry source identities.
- [ ] **v0.12.3** — Attach the lifecycle review, production regression results, interleaving coverage and exact drop/result counts.
- [ ] **v0.12.4** — Attach model coverage boundaries, resize/handoff results and fixed-workload stress counts.
- [ ] **v0.12.5** — Link queue models, stress runs, per-target slab disposition and any measured backoff or notifier change.
- [ ] **v0.12.6** — Record lock digests, provider source identities, partition bridge results and external consumer graph.
- [ ] **v0.12.7** — Link serial-oracle results, the two Runtime-side Apollo contracts, and [stream exhaustion and one-shot cancellation evidence](../backlog/milestones.md#retained-stream-qualification) from the merged source.
- [ ] **v0.12.8** — Attach paired raw data, host conditions, workload parameters, the ordered unknown-length latency result, and the registry/NUMA decisions or blockers.
- [ ] **v0.12.9** — Link the fetched-default milestone report, integration outcomes, gate evidence and open-item dispositions.
- [ ] **v0.12.10+ if opened** — Add a checkbox for each additional numbered sprint. Link the unmet oracle, action and exact re-run.

[Acceptance criteria](../backlog/milestones.md#v012x-execution-correctness-and-package-integrity).

#### v0.13.x Native async I/O and transport

- [ ] **v0.13.0** — Attach API diff and migration, native and opt-in consumer results at the Rust floor, and the QUIC graph decision.
- [ ] **v0.13.1** — Attach native readiness traces and the reviewed Unix readiness contract.
- [ ] **v0.13.2** — Attach per-backend native results, allocation/idle counters and the public compatibility disposition.
- [ ] **v0.13.3** — Attach worker/registration counts, cancellation tests and the filesystem guard negative control.
- [ ] **v0.13.4** — Link native transport and process runs, cleanup counts and paired loopback rows.
- [ ] **v0.13.5** — Attach archive and graph receipts with RSA, TLS and HTTP outcomes.
- [ ] **v0.13.6** — Attach both lock digests, provenance suite output and the hosted lock-only trigger proof.
- [ ] **v0.13.7** — Attach immutable revision inputs and positive/negative historical replay results.
- [ ] **v0.13.8** — Attach paired process reports, supported engine decision and outstanding handshake/transfer limits.
- [ ] **v0.13.9** — Attach the complete profile report, native host receipts and the downstream transport scenario and lock.
- [ ] **v0.13.10+ if opened** — Add a checkbox for each additional numbered sprint. Link the unmet oracle, action and exact re-run.

[Acceptance criteria](../backlog/milestones.md#v013x-native-async-io-and-transport).

#### v0.14.x Browser and native host qualification

- [ ] **v0.14.0** — Attach the public browser contract, target build and initial engine timing/lifetime trace.
- [ ] **v0.14.1** — Record each engine build, fixture, SHA, values, turn trace and teardown callback baseline.
- [ ] **v0.14.2** — Attach per-provider body, error, abort and callback results.
- [ ] **v0.14.3** — Attach the real chooser outcome and cleanup trace or a recorded host limitation and scope decision.
- [ ] **v0.14.4** — Attach SDK/runtime versions, nonempty selection results, captured spans and the negative test output.
- [ ] **v0.14.5** — Attach 60 run records with feature set, six-test durations, timeout results and slowest waits.
- [ ] **v0.14.6** — Link the pinned Metis/Moirai revisions, native events, exact bridge outputs and resource counts.
- [ ] **v0.14.7** — Attach each target's execution or compile evidence and record unsupported platform claims.
- [ ] **v0.14.8** — Attach real grant outcomes and close counts, plus the supported Worker capability decision.
- [ ] **v0.14.9** — Attach registry and publisher evidence, WebView disposition and the fresh installed-wheel matrix.
- [ ] **v0.14.10+ if opened** — Add a checkbox for each additional numbered sprint. Link the unmet oracle, action and exact re-run.

[Acceptance criteria](../backlog/milestones.md#v014x-browser-and-native-host-qualification).

#### v0.15.x API stabilization and release rehearsal

- [ ] **v0.15.0** — Attach export/feature inventories, SemVer classification, migration examples and floor proof.
- [ ] **v0.15.1** — Attach target/feature commands, resolved graphs and unsupported target dispositions.
- [ ] **v0.15.2** — Attach SemVer reports, macro outputs, error cases and per-package verdicts.
- [ ] **v0.15.3** — Attach the Apollo revision, provider graph and value/allocation results.
- [ ] **v0.15.4** — Attach both consumer revisions, resolved provider identities and native scenario outcomes.
- [ ] **v0.15.5** — Attach the Consus revision, clean consumer graph and byte/deadline/cleanup results.
- [ ] **v0.15.6** — Attach paired raw data, predeclared budgets and uncertainty, metrics toggle and GPU boundary results.
- [ ] **v0.15.7** — Attach per-crate safety coverage, model/sanitizer or Miri proof, fuzz receipts and open-risk dispositions.
- [ ] **v0.15.8** — Attach a release-order export, per-package/archive and wheel results, and runnable docs evidence.
- [ ] **v0.15.9** — Attach the per-crate exit ledger, approved scope, remaining blockers and proposed freeze cohort.
- [ ] **v0.15.10+ if opened** — Add a checkbox for each additional numbered sprint. Link the unmet oracle, action and exact re-run.

[Acceptance criteria](../backlog/milestones.md#v015x-api-stabilization-and-release-rehearsal).

#### v1.0.0 Qualification and release

- [ ] **v1.0.0-beta.1** — Link the approved stable-surface inventory and exact beta package/consumer receipts.
- [ ] **v1.0.0-rc.1** — Attach SHA, locks, archive inventory and checksums, host/consumer reports and the dependency-ordered release plan.
- [ ] **v1.0.0** — Link stable tags, immutable package/wheel receipts, consumer results and closure decision.

[Acceptance criteria](../backlog/milestones.md#v100-qualification-and-release).

### Candidate verification

- [ ] Pass `cargo fmt --all -- --check`, `cargo clippy --locked --workspace --all-features --all-targets -- -D warnings`, and `cargo nextest run --locked --workspace --all-features`.
- [ ] Run the separate locked doctest, public/private Rustdoc with warnings denied, benchmark-smoke and Rust 1.95 support-floor jobs. Verify version sync against the existing benchmark contract.
- [ ] Check default, minimal and supported feature bundles on applicable hosts. Check native QUIC in default and minimal Runtime builds and WASM without default features. Use the documented optional Tokio adapter only in its opt-in compatibility coverage.
- [ ] Record production-backed or bounded concurrency evidence, targeted fuzz results and the [repository's unsafe-code coverage](../CONTRIBUTING.md#unsafe-code). File failures against the owning crate with an exact reproducer.
- [ ] Compare results and performance on identical inputs and hosts. Record sample sizes, p50/p95/p99, allocations and retained bytes, and the budget or uncertainty for each compared row.
- [ ] Review SemVer per public library. Review the proc-macro surface through expansion and compile fixtures. Check the committed [CI SemVer inventory](../.github/workflows/rust-ci.yml) against the approved WebView disposition and other release candidates.

### Cohort and publication

- [ ] **Inventory** — Map every [workspace member](../Cargo.toml) to its crate-specific exit and stable disposition. Keep `moirai-tests`, `moirai-benchmarks` and `moirai-fuzz` unpublished. Track `moirai-python` through PyPI and `moirai-webview` through its approved distribution path.
- [ ] **Rust archives** — Compute the dependency order from normalized metadata and verify Git, path and registry identities before tagging. Run the existing [release dry run](../.github/workflows/rust-release.yml) and the unpacked-archive tests for the touched packages. Install the facade and direct leaf consumers using registry dependencies.
- [ ] **Python wheels** — Verify the [wheel workflow](../.github/workflows/python-release.yml) and trusted publisher before release. Install the attested wheels into fresh environments and verify exact metadata, imports and lifecycle outcomes.
- [ ] **Consumers** — Capture clean Runtime and TLS consumers and the Apollo, Metis and Consus scenarios from the sprint backlog. Recheck the relevant RITK/Metis provider locks when Crypto changes. Record provider revision, resolved graph and observable result for each.
- [ ] **Stable receipts** — Record the fetched tag SHA, sparse-index checksums and PyPI file identities for the released cohort. Confirm that all published versions install from their registries, update the changelog and migration docs for those versions, and link the receipts from the backlog.
