# Release version contract

The benchmark-contract test checks that the current target below matches the
workspace manifest and changelog. The [backlog](../backlog.md) owns active work.
This checklist records the evidence needed to close a release checkpoint.

**Target Version**: 0.12.0 workspace, including moirai-quic and moirai-webview

- [x] [minor] Integrate current main's 0.9.2 WebView fixes; classify pending native QUIC additions and the documented pre-1.0 UDP migration under workspace 0.10.0.
- [patch] The private allocator edge accepts Mnemosyne-memory 0.10; public
  mnemosyne-memory-core 0.3 budget types and all Rust implementations remain unchanged.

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

#### v0.12.1

- [ ] Match the published Runtime/Crypto receipts, root and fuzz resolver identities, and the package file inventory.
- [ ] Reproduce cancellation, join and shutdown, recording exact drop counts and worker quiescence.
- [ ] Record coverage and unsafe-code inventory at the reviewed SHA.

#### v0.12.2

- [ ] Exercise core milestone commands, production interleaving tests and stress replays.
- [ ] Capture paired execution and parallel baselines with allocations and retained bytes.
- [ ] Record unpacked-package results and release metadata gate evidence.

#### v0.13.0

- [ ] Record the accepted Windows and Unix reactor contracts or the scoped supported backend.
- [ ] Verify native I/O, async seek, select, IPv6, shutdown and opt-in adapters against exact values and wake/cancel oracles.

#### v0.13.1

- [ ] Record native timer fanout resource counts, wake/replacement/cancel traces, and file/process cleanup.
- [ ] Attach independent TLS and HTTP/1.1 bounded I/O runs with resolved provider versions.

#### v0.13.2

- [ ] Retain the untouched full Linux CUBIC gate and mixed-policy outputs, including failures.
- [ ] Attach exact-candidate Linux/Windows transport evidence and record historical vs current lock provenance.
- [ ] Close the transport milestone.

#### v0.14.0

- [ ] Attach Chromium, Firefox and WebKit traces for bounded executor work, Fetch and Promise lifetimes.
- [ ] Record per-host capability outcomes and the WebView distribution decision.

#### v0.14.1

- [ ] Attach installed WebView2 results for 30 full parallel runs in each feature set with the six test oracles.
- [ ] Attach actual WKWebView and Metis runs and identify physical-device, simulator and desktop outcomes. Use owner-approved scope for any unsupported host claim.

#### v0.14.2

- [ ] Record version-tag and normalized archive replays plus fresh-index WebView verification.
- [ ] Attach trusted-publisher preflight and installed PyO3 wheel results for the declared CPython/OS matrix.

#### v0.15.0

- [ ] Review public crate and facade inventories, SemVer classification, target/feature support, proc-macro fixture and migrations.
- [ ] Run the named consumer scenarios pinned to the candidate provider.

#### v0.15.1

- [ ] Close performance comparisons, docs, concurrency, and support-matrix rows.
- [ ] Record a disposition for every open risk or blocked feature affecting stable scope.

#### v1.0.0-beta.1

- [ ] Date and link the freeze inventory, package graph, migration and compatibility baselines.
- [ ] Attach preflight and consumer evidence for the frozen contracts.

#### v1.0.0-rc.1

- [ ] Execute all applicable gates against the exact RC.
- [ ] Retain SHA, lock, archive inventory, checksums, native/browser/wheel runs, and downstream results. Re-run on a new RC after material changes.

#### v1.0.0

- [ ] Review authorization and tag-to-commit identity.
- [ ] Publish approved archives, verify registry and provenance receipts, and run fresh consumer installs.
- [ ] Close the board with exact release links after promotion.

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
