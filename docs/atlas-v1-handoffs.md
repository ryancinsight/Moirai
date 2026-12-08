# Moirai Atlas v1 release handoffs

Atlas audited [`aae9ba6f`](https://github.com/ryancinsight/moirai/commit/aae9ba6f0e8279a288df04d7958ee53578cb40eb) on 2026-12-02. The Moirai default branch matched the audited gitlink at that point. The [local release sprints](../backlog/milestones.md#release-sprints) sequence 0.12.x execution, 0.13.x transport, 0.14.x host qualification, and 0.15.x stabilization. Use the exact package artifacts selected by that plan for Atlas qualification.

[Atlas provider and consumer contracts](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/README.md#provider-changes-and-consumer-acceptance) · [Atlas patch sprint checklist](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md) · [Full crate dependency inventory](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/dependencies.tsv)

## Dependency backlog

- Incoming gates **F03**. Inspect the actual dependency version, source and activated feature before changing a product path.
- Outgoing gates **F04, F05**. Publish or otherwise qualify WebView identity separately. Replay Metis hosted IPC and lifecycle, Consus I/O, Coeus execution and the selected Apollo/Hephaestus/Kwavers paths.
- For the [v0.12.7 stream handoff](../backlog/milestones.md#retained-stream-qualification), publish the `moirai-utils` provider containing the shared one-shot API before its `moirai-async` and `moirai-iter` consumers. Verify their normalized dependencies from fresh registry consumers and run the executor and cancellation paths before advancing an Atlas pin.

## Release checklist

- [ ] Select the next local patch or an existing artifact for evidence-only work. Record the source, resolved crate graph and acceptance target for runtime cancellation, async/parallel/sync, transport and native host packages.
- [ ] Close the required incoming gates for the selected crate and run the normal product path. Record native target/device, independent oracle and clean consumer evidence where required.
- [ ] Close the named outgoing handoffs. Record the reviewed artifact or Git revision, consumer lock, enabled feature and acceptance output. Repeat when a dependency or support claim changes.
- [ ] Close the next local minor gate with the compatible provider adoption and publish rehearsal where applicable. Record an individual row for each additional patch sprint and use the local release ledger for the package version.
- [ ] At beta freeze the supported crate, file, binding or application contracts. At RC rerun required consumer and platform paths against the exact release artifacts. Promote the stable line when its local and Atlas handoff exits pass.

## Atlas sprint checkpoints

Use these integration sprint numbers when recording cross-repo evidence. Add the actual local package version, exact revision and target in the same record. The member’s release ladder determines which local patch or minor carries each change.

| Atlas sprint | Deliverable or consumer proof |
| --- | --- |
| [v0.1.2](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v01x--establish-the-scope-exact-baseline-and-owners) | Check Atlas pin vs local release branch and record any source or manifest drift. |
| [v0.2.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Themis topology fallback, affinity and deterministic failure behavior (F03). |
| [v0.2.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Melinoe branded disjoint partitions and the declared atomic target floor (F03). |
| [v0.2.5](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Prove Mnemosyne alignment, ownership, reclamation and failure rollback under its real callers (F03). |
| [v0.2.6](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v02x--freeze-the-first-provider-contracts) | Qualify Hermes scaled CSR ISA dispatch with independent CPU reference and fallback (F03). |
| [v0.4.0](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Select the Moirai runtime/parallel/sync and host/transport cohorts (F04/F05). |
| [v0.4.8](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v04x--qualify-runtime-data-and-tensor-adoption) | Qualify Moirai WebView artifact and Metis host event/IPC adoption on actual targets (F05/F17). |
| [v0.7.1](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v07x--qualify-cross-product-interoperability-and-distribution) | Dry-run the exact publishable package closure or rebuild the declared Git source from an external checkout. |
| [v0.9.3](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Compare the supported public API and file compatibility against the local release baseline. |
| [v0.9.4](https://github.com/ryancinsight/atlas/blob/a126c0e81cb5838f98be61808035f0dcd23b8423/docs/coordination/v1-release/sprints.md#v09x--prepare-stable-candidates-and-the-graph-freeze) | Install the declared artifacts independently and retain consumer feature, version and source evidence. |

## Crates at the audited pin

| Package | Version | Publication setting | Local required dependencies |
| --- | --- | --- | --- |
| [`moirai-async`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-async/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-async-macros`, `moirai-core`, `moirai-executor`, `moirai-pal`, `moirai-transport`, `moirai-utils` |
| [`moirai-async-macros`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-async-macros/Cargo.toml) | 0.12.0 | publish permitted by manifest | — |
| [`moirai-benchmarks`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/benchmarks/Cargo.toml) | 0.2.0 | publish=false | `moirai-async`, `moirai-core`, `moirai-executor`, `moirai-iter`, `moirai-metrics`, `moirai-runtime`, `moirai-scheduler`, `moirai-sync`, `moirai-transport`, `moirai-utils` |
| [`moirai-core`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-core/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-utils` |
| [`moirai-crypto`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-crypto/Cargo.toml) | 0.12.1 | publish permitted by manifest | — |
| [`moirai-executor`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-executor/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-pal`, `moirai-scheduler`, `moirai-utils` |
| [`moirai-fuzz`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/fuzz/Cargo.toml) | 0.0.0 | publish=false | `moirai-async`, `moirai-core`, `moirai-executor`, `moirai-http` |
| [`moirai-gpu`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-gpu/Cargo.toml) | 0.12.0 | publish permitted by manifest | — |
| [`moirai-http`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-http/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-async`, `moirai-crypto`, `moirai-tls` |
| [`moirai-iter`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-iter/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-executor`, `moirai-scheduler`, `moirai-utils` |
| [`moirai-metrics`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-metrics/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-utils` |
| [`moirai-pal`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-pal/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core` |
| [`moirai-parallel`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-parallel/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-executor` |
| [`moirai-python`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-python/Cargo.toml) | 0.12.0 | publish=false | `moirai-runtime` |
| [`moirai-quic`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-quic/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-async`, `moirai-core`, `moirai-pal` |
| [`moirai-runtime`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-executor`, `moirai-quic`, `moirai-scheduler`, `moirai-sync`, `moirai-transport`, `moirai-utils` |
| [`moirai-scheduler`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-scheduler/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-utils` |
| [`moirai-sync`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-sync/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-utils` |
| [`moirai-tests`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/tests/Cargo.toml) | 0.12.0 | publish=false | `moirai-runtime`, `moirai-utils` |
| [`moirai-tls`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-tls/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-async`, `moirai-crypto` |
| [`moirai-transport`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-transport/Cargo.toml) | 0.12.0 | publish permitted by manifest | `moirai-core`, `moirai-scheduler`, `moirai-utils` |
| [`moirai-utils`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-utils/Cargo.toml) | 0.12.0 | publish permitted by manifest | — |
| [`moirai-webview`](https://github.com/ryancinsight/moirai/blob/aae9ba6f0e8279a288df04d7958ee53578cb40eb/moirai-webview/Cargo.toml) | 0.12.0 | publish permitted by manifest | — |
