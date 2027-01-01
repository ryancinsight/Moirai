# Moirai gap audit

## Indexed unwind [patch]

Miri detected a worker write racing scratch destruction on 7638849b
when a caller panic payload panicked on drop. The admission-only handler
missed this exit. The guard now outlives every admission and drops before
borrowed state. Both public indexed paths pass the same Miri regression
with a synchronized peer and exact completion masks (#1079). Job panic
disposal and failed joins retain the caught payload through process abort.
Dropping it before abort could itself unwind.

## Indexed reductions [patch]

At 36cff7ec eight warmed small reductions allocate eight host tables.
One wide and one small call allocate four host objects. With shared
scratch, the small series allocates nothing and the pair uses one
Mnemosyne region with zero retained bytes. The two-worker test checks
ordered affine composition at 0 and 1. A separate nine-item test verifies
cleanup after a worker or final combine panics and subsequent scheduler reuse.
One of 120 fresh processes recorded an additional host allocation.
Synchronizing all three lanes before measurement passed 600 fresh processes
without changing the allocation limits. Attribution remains unconfirmed.
Hosted and published-consumer verification remain open for #1078.

## Idle hook storage [patch]

On macOS, first use of the empty registry allocated 64 bytes in the
pthread mutex initializer. The warmed fan-out test also observed one or
two intermittent allocations. Their precise provenance remains unconfirmed.
The cold-path regression measures snapshots and each concurrent registration
through Mnemosyne counters (#1077). The fan-out budget stays zero.

## Ordered map length errors [patch]

At 9a324a06 both short and long iterators invoked the panic hook on
scheduled and shutdown paths under the workspace release profile. The
collector now leaves failed chunks unpublished, joins peers and returns
the existing error after cleanup (#1076). A panic inside user code still
requires unwinding for recovery.

## Ordered map completion [patch]

At 80f0d49a, the public map with one more chunk than a cache line holds
registered no direct Mnemosyne allocation. End indices duplicated the
partition geometry in a host vector. Executor 0.15.3 uses inline flags
through one line and one Core region above it (#1074). Each writer
publishes a single byte after fully initializing its range. The result
retains the original Vec allocator. Recheck the published consumer.

## Core 0.15.4 — POSIX ownership tests [patch]

On macOS at bedbc950 both permissive-mode fixtures stopped at fchmod
before calling the open APIs. A dedicated integration binary serializes
creation under a temporary mask, restores it on scope exit and observes
the actual permissions with fstat. The production queue constructor
supplies the header and mapping lifetime. The test no longer writes a
guessed field offset. Every creator owns unlink on unwind and normal
completion checks that the name disappeared.

All four cases pass with inherited masks 000, 022, 077 and 777.
The default suite passes 156 tests and std without the provider passes
155. Hosted Linux and macOS results remain pending. No production
permission or mapping logic changed.

## Core 0.15.3 — Hosted no-default coverage [patch]

At b46cc46e the no-default suite failed compilation with 47 unit and
three channel property errors. Unit tests now import the hosted runtime
without changing library feature selection. The channel target requires
the same std capability as its public module. Six blocking-result cases
match their APIs. The standard build runs all nine cases.

A public test checks detached IDs including upper bits and both endpoints.
Without std, both constructors preserve the ID and a handle for a 128-byte
output occupies exactly the ID size. The native minimal and no-std marker
suites each pass 42 tests. Mnemosyne alone passes 43 including the hook
test. This checks host execution of a no_std library. Bare-metal execution
is outside this evidence. Core 0.15.4 addresses the two macOS fixtures (#1055).

## Package verification concurrency [patch] — #1062

On 2fdd8032, PRs #1056, #1057 and #1058 shared the same group. Both
initial #1058 runs were cancelled before package jobs executed. Disabling
cancellation of running jobs still permits replacement of pending jobs.
The revised expression groups PRs by number. Local Actions expression
evaluation distinguishes all three PRs, repeats the same key for #1058
and preserves the push, schedule, release tag and dispatch package keys.
This CI change does not alter any Rust package version or release selector.

Both overlapping workflows completed package verification on 02074d9d descendants.
See runs [53140796549](https://github.com/ryancinsight/Moirai/actions/runs/53140796549)
and [53141557524](https://github.com/ryancinsight/Moirai/actions/runs/53141557524).

## Chase-Lev buffer ownership [patch]

At fa4107fb the new public deque test observed only two Mnemosyne frees
after shrink reclaimed two generations. Slot storage used Mnemosyne but
the atomic states used a boxed slice. With the default provider, each
nonempty generation now has one allocation of each kind. Three generations
and a zero-sized task ring require seven matched allocations and frees.
The final stealer can release its generation on a different thread.

Run `cargo nextest run --locked -p moirai-scheduler --test deque_storage`.
The trace omits wall-clock timestamps so the same hook assertions run under
`cargo +nightly miri test --locked -p moirai-scheduler --test deque_storage`
with isolation enabled.
The signed-wrap regression now fills the actual ring. A request for four
slots yields sixteen, so six items never tested growth. The sender and
stealer check exact remaining values after the ring doubles.

Scope covers the two backing regions. The shared endpoint, boxed descriptor
and retired-pointer list still use the process allocator. Minimal builds
and Loom use the process allocator for both regions. Keep #1041 open for
the other ownership paths.

## Scheduler benchmark contract [patch]

The scheduler integration suite at 2a7ffafa passed while the separate
benchmark contract still required the old slot pointer (#1045). Its source
inventory now embeds the gate and both storage leaves and checks both
Mnemosyne operations. All 71 benchmark contracts pass with
`cargo nextest run --locked -p moirai-benchmarks --test benchmark_contracts`.

## Core 0.15.2 — Fixed pool ownership [patch]

On fc999087 three nonempty public pools registered zero provider allocations.
A separate System counter observed three host allocations (324 bytes) for
17 usize stack slots, one unit memory slot and three usize global slots.
The new owner uses Core's compile-time allocator selection. Repeating the
same probe measured zero host calls on construction and through 10,000
push/pop and recycle cycles. Independent hooks matched three distinct
regions to three releases including an over-aligned stack dropped during
remote unwind. Empty stacks allocate nothing. Zero-sized payloads still
require next indices. Both new integration tests pass Miri.

Review of 15824aa0 exposed rejection above the provider segment alignment.
A 4 MiB aligned payload reproduced the panic. The owner now retains the base
and computes the interior aligned start for these payloads only. The byte
region reserves at most one alignment interval minus one cache line extra.
Native tests and Miri cover 2 MiB and 4 MiB. Track the upstream shared
storage requirement in [Mnemosyne #472](https://github.com/ryancinsight/Mnemosyne/issues/472).

A raw slice pointer initially removed by-value UnwindSafe. The private owner
now uses PhantomData for node ownership and stores a byte pointer. The remote test moves
the stack through catch_unwind and all 223 applicable SemVer checks pass.
Review also caught an unintended Unpin bound from PhantomData. Compile-time
checks cover all three owners with a PhantomPinned payload. Moving a handle
preserves every slot address. This change preserves the list protocol. Generation recurrence is #1053.

Core passes 153 of 155 default tests on macOS. The same two IPC fixtures
fail on the unchanged base (#1055). The no-default library builds, while
test compilation fails on both revisions (#1054). Hosted and published
verification remain open.

## Win32 application icon [patch]

At `c910832b`, creating an HWND never supplied a caption or Alt+Tab icon.
The provider now retains two private icon handles independently of the tray.
The Windows MSVC Clippy run covers PAL with WebView2 and all test targets.
All 146 no-default-feature PAL library tests pass on macOS. The Windows
WebView2 workflow selects the unbranded and handle lifetime tests by exact
name with zero matches treated as failure. It also runs placement regressions.
Review identified premature handle release on a failed DestroyWindow.
The HWND now owns both handles through default WM_NCDESTROY processing.
Windows execution remains open. Check an unbranded window, then the Métis
icon-bearing executable before first display and after reopen. Monitor
changes after startup rely on Windows scaling.

## Stream stage policies [minor]

On 49c08b39, two suspended worker futures outlived their dropped stream.
The closure regression timed out without external input. The new one-shot
registration wakes a pending producer, even if close races its first poll.
A review regression also caught an out-of-order panic. The typed async
driver now retires sibling slots before resuming the panic at delivery.

All four policies matched an expanded polynomial over 128 generated
inputs in both orders. Nine policy and allocation cases passed 100
consecutive runs. The [execution contract](docs/stream-fold.md#stage-policies)
allows an active poll to finish. Task retention after a nonreturning poll
and effects already submitted to external systems remain outside that
contract. Keep the AsyncIterator migration under ADR 0018.

## Incremental streaming [minor]

The portable fold shares its transition across iterator and Stream inputs.
The [bounded stage design](docs/stream-fold.md) covers delivery, progress
and memory limits. A one-worker blocking → compute → blocking scope timed
out before the nested caller fix. A signal handshake exposed serialized
equal-width stages before staggering. Both are regressions in stream_stage.
[Indexed pipelines](docs/stream-fold.md#indexed-pipeline) implement the
remaining [#819](https://github.com/ryancinsight/Moirai/issues/819)
controls. A single compute worker previously waited indefinitely for
a cancellation queued to itself. It now services late admissions. The
pipeline tests also verify that both batch terminals dispatch to workers
and rejected filter items return to the original typed pool.
On Linux the warm cooperative fold reported four process allocations.
A barrier regression reproduced cross-thread contamination (two calls
for one on the caller). Both the regression and the 65,536-item fold
passed 100 repetitions with caller accounting. All 15 allocation tests
passed locally, including the two opt-in attribution runs.

All 14 pipeline tests passed 30 consecutive runs, including 128 seeded graphs
in each delivery mode per run. The initial full macOS run passed 1,492
tests with nine skipped. Two IPC ownership fixtures failed during setup
on both fc4facab and the pipeline branch. The fixtures are unchanged.
The synthetic 700-slice run bounds admission at seven items. Actual
DICOM loading belongs to downstream qualification. Channel exhaustion
and cache adapters remain separate [#800](https://github.com/ryancinsight/Moirai/issues/800) work.

## PAL 0.12.1 registry verification

The [dry run](https://github.com/ryancinsight/Moirai/actions/runs/48916563331)
and [publication](https://github.com/ryancinsight/Moirai/actions/runs/48916784489)
use `2bb509c30f803ed660b62a037b128c62ecf1a515`. The tag and packaged
VCS record match. All 232 files in the downloaded archive match the local
locked package byte for byte. The sparse index and consumer lock agree on
SHA-256 `2e73a234a46a914da516ca0fa07744ae1f281b6a07853f01a0197c2722c98e1f`.

All 146 PAL tests passed locally. The patch comparison with 0.12.0 passed
223 applicable checks and skipped 30. An external consumer resolved only
registry dependencies on Rust 1.95 with default features off, then used
the same lock on Rust 1.97 with defaults. Both runs verified modifier bits
and rejection of an invalid accessibility node ID. This release covers PAL
alone. The Async, TLS and HTTP dependency order remains in the checklist.

## Incremental release baseline

Reviewed [moirai-runtime 0.12.0](moirai/Cargo.toml) at [c24b7ad3e2c1](https://github.com/ryancinsight/moirai/tree/c24b7ad3e2c1a91918e7fb620c87be1947f67530). The exact version appears in the [registry](https://crates.io/crates/moirai-runtime/0.12.0).

The current [release sprints](backlog/milestones.md#release-sprints) schedule task
lifecycle and packaging first. Native QUIC qualification builds on the
[loss fixtures](moirai-quic/src/tests/loss.rs) and the original controlled gate.

This register contains unresolved risks with no active implementation. A risk
moves to [backlog.md](backlog.md) when its re-open trigger fires.

## v1 source review

The review below used [default commit aae9ba6f](https://github.com/ryancinsight/Moirai/tree/aae9ba6f0e8279a288df04d7958ee53578cb40eb).
The [release sprints](backlog/milestones.md#release-sprints) assign each
finding to a version and retain the difference between a source observation
and evidence needed for release.

The later [merged execution baseline](https://github.com/ryancinsight/Moirai/tree/5a38c1bac7e857a4bd4de356a8a8f752be13ebe3)
includes native timeout pin projection, typed timer events and the shared
stream result channel. The [retained stream qualification](backlog/milestones.md#retained-stream-qualification)
tracks the candidate measurements and their remaining release checks.

| Boundary | Reviewed evidence | Release implication |
| --- | --- | --- |
| Archive contents | Git tracks ELF core files under `moirai/core` (64,999,424 bytes) and `tests/core` (46,981,120 bytes). Offline `cargo package --list` lists `core` in the current Runtime candidate. The same command lists zero PEM fixtures in the four reading packages. | Remove the current package input at v0.12.1 and verify four unpacked archives at v0.12.2. Registry receipts for previously published packages are separate evidence. |
| Lifecycle and deque models | [Executor completion](moirai-executor/src/hybrid/async_state/completion.rs) relies on exclusive POLLING/QUEUED ownership of the future/result cells. [Deque storage](moirai-scheduler/src/deque/chase_lev/storage.rs) uses standard atomics while its [gate](moirai-scheduler/src/deque/chase_lev/gate.rs) has interleaving-model coverage. | At v0.12.3–v0.12.4, exercise production ownership transitions and document modeled versus unmodeled edges. |
| Target-dependent storage | [Slab packing](moirai-core/src/pool/slab.rs) uses a 16-bit generation on 32-bit targets. The wrap risk remains a derived finding in [the slab audit](#MOI-GAP-SLAB-GENERATION-32BIT-001). | The v0.12.5 release evidence must establish the supported target behavior or record its scope disposition. A hosted 64-bit test alone cannot close the 32-bit row. |
| Native I/O contracts | [PAL timer](moirai-pal/src/timer.rs) starts a sleeper for a pending timer. [Async's driver](moirai-async/src/timer/driver.rs) owns a shared heap. [Runtime-selected Windows PAL](moirai-pal/src/lib.rs) still selects WSAPoll. [TLS](moirai-tls/src/lib.rs) owns both futures-I/O wrappers. | v0.13.0–v0.13.5 separate the public adapter boundary from measured backend, worker and resource cleanup. Unix readiness needs reconciliation with [ADR 0014](docs/adr/0014-reactor-bound-async-i-o-and-readiness-integration.md). |
| Native dependency graph | `cargo tree -e normal -i tokio` resolves Runtime → QUIC → Quinn → Tokio in default and minimal native configurations. [The adapter](moirai-quic/src/runtime.rs) already gives Moirai scheduling, timer and UDP ownership. | Resolve the [transitive edge](backlog.md#MOI-QUIC-NATIVE-GRAPH-001) before the stable dependency freeze. Re-run QUIC promotion gates on the final graph. |
| QUIC evidence | The local [QUIC script suite](.github/workflows/quic-recovery.yml) ran 27 tests and reproduced one assertion failure and two errors. The archived canonical lock digest is sha256-c9b6224a, while `Cargo.lock` hashes to sha256-5c7f38aa at 4c2fb710 and to sha256-a827399f at f6870bdf. The [profile runner](scripts/quic_profiles.py) can exit successfully with report status `passed_with_known_limits`. | v0.13.6–v0.13.9 require current-lock replay, a separate immutable historical replay and the full exact-byte 108-pair report with zero known-limits entries. |
| Host evidence | The installed [Windows WebView2 workflow](.github/workflows/windows-webview.yml) exercises the bridge and capture. The [browser workflow](.github/workflows/wasm-browser.yml) currently runs Chrome. The [Apple workflow](.github/workflows/apple-host.yml) runs resource/process tests and compiles Apple ABIs. Local macOS WebView library tests passed 19 cases. The special-file case stopped at a sandbox-denied Unix socket bind during setup. | v0.14 assigns separate proof for other engines, Windows preview reliability, and real Apple host/device behavior. Compile evidence and blocked runs retain their scope. |
| Public provider boundary | The minimal native facade compiled at Rust 1.95, and both [Runtime-side Apollo contracts](moirai/tests/apollo_provider_contract.rs) passed on macOS. | v0.15 verifies the feature/target matrix and runs the actual pinned downstream consumers. Those two tests establish the provider fixtures, while adoption still requires an Apollo run. |

## RSA provider distribution — 2026-11-22 [patch]

The [moirai-crypto 0.12.1](https://crates.io/crates/moirai-crypto/0.12.1) archive matches the sparse-index checksum and release commit. A fresh registry-only Rust 1.95 consumer passed the TLS handshake and RSA signature contracts. Earlier 0.12.0 consumers retain the affected RSA dependency until they refresh their locks. [Metis #589](https://github.com/ryancinsight/metis/pull/589) and [RITK #1107](https://github.com/ryancinsight/ritk/pull/1107) own that change in the viewer graph.

## Native QUIC transport — 2026-10-13 [minor]

ADR 0082 adds a separate read-only diagnostic engine build for per-space
ACK/CRYPTO, actual flight, credit and timer observations. The original transport,
locks and CUBIC gate remain unchanged. All 81 corrected local original-domain
policy pairs validate bytes and state invariants. The preceding observer calls
the PTO selector without timer/flight preconditions; retain that unsuccessful
capture and reject its selected-space claims. The corrected full Linux matched study completes at [this commit](https://github.com/ryancinsight/Moirai/commit/03dcc4a31d7f793e4cb1cb7d96ff74f47033946c): CUBIC/NewReno
105/108, BBR 108/108; independent pristine CUBIC remains 105/108 at the same
tree. All six shards and every engine-state invariant pass independent audit. Instrumented measurements do not certify pristine-engine
performance or establish a causal correction by themselves.

The completed Linux competing shards narrow the early failures to queued
Handshake CRYPTO starvation: 634 client bytes remain queued outside flight,
Data PTOs repeat and the server consumes only 2246/2880 handshake bytes. A
separate real maximum-workload datagram-loss experiment completes 17/27 baseline
and 27/27 candidate cases; the isolated candidate passes all 23 native QUIC
contract tests. The candidate preserves queued CRYPTO PTO eligibility and client
handshake confirmation. It is not adopted: full candidate Linux competing/rate/
latency/queue evidence and a supported reviewed production dependency remain
required, and established-session congestion throughput remains unresolved.

The completed supply-chain job at [this commit](https://github.com/ryancinsight/Moirai/commit/733afc9fcce3b70b4ceef512914e83f6e6142841) reports four Rustls 0.23.45
advisories. The shared dependency and standalone QUIC boundary require released
Rustls 0.23.46; both canonical locks change only Rustls's external identity.
At patched [this commit](https://github.com/ryancinsight/Moirai/commit/140d60cf43e152b816ccd8d4ff5ac12a0e53dfdf), all 23 local QUIC/trace checks, strict transport diagnostics,
223 patch-level API checks and 1,341 workspace tests pass (nine existing ignored
probes). Every applicable non-performance CI job passes, including Linux/Windows,
workspace, supply-chain and lockfile integrity. The unchanged executor retention
test emits one process-output leak diagnostic in the workspace run; its focused
rerun passes without that diagnostic. No heap-leak inference follows.

The patched October 14 study at [this commit](https://github.com/ryancinsight/Moirai/commit/140d60cf43e152b816ccd8d4ff5ac12a0e53dfdf) repeats the full original domain per
policy and all 30 competing experiments with actual peer traces and verified
preflights: CUBIC/NewReno 105/108, experimental BBR 108/108. Independent
uninstrumented CUBIC CI reproduces the same three deadlines. Controlled-loss and
competing UDP-error deltas are zero. One successful unshaped NewReno case records
three client receive-buffer drops (overlapping InErrors/RcvbufErrors), which does
not establish socket exhaustion in the loss failures. Six early competing
failures retain unestablished server handshakes while clients transition from a
Handshake-space PTO to repeated Data-space PTOs; largest observed server driver
lateness is 85,146 ns. Fifteen other competing pairs reach the pair deadline.
Established failures show congestion, pacing and stream-flow-credit notifications;
counts do not resolve wall-time costs. BBR's mixed-policy sampled Jain indices
0.557124–0.581728, larger queues and sampled 10,313,912-byte congestion window
prevent default adoption. Preceding [this commit](https://github.com/ryancinsight/Moirai/commit/733afc9fcce3b70b4ceef512914e83f6e6142841) records a 133,608,526-byte window;
a window is neither allocated memory nor actual flight. Upstream PR 2798 remains
open/unmerged, and internal BBR mode/target state is unobserved. Pending CRYPTO,
ACK, flight and flow-credit timelines remain the next evidence requirement.
All preceding, unsuccessful and canceled inputs are retained; no acceptance
cases are spliced. The separate fuzz-lock defect is a missing tracing dependency
edge; offline resolution repairs only that edge and both locks resolve under
--locked. The original performance gate remains failed.

Current-main integration retains 2b189f0a's WebView bridge/startup fixes and
version 0.9.2 history. The pending additive QUIC/native surface and documented
pre-1.0 UDP migration target workspace 0.10.0. ADR 0081 replaces the PR-only
UDP decision number because main now owns ADR 0078. The main merge preserves
external package identities and adds tracing-serde 0.2.0; the subsequent security correction changes only Rustls to 0.23.46.

ADR 0080 adds opt-in protocol-event, phase and timer-driver wake observations
for the next complete matched study. Initial local ready-poll instrumentation
records no timer readiness: pinned Quinn checks monotonic time before polling
its async timer. That diagnostic path is rejected; actual shared-driver wake
lateness includes QUIC, operation and observation timers and excludes subsequent
protocol scheduling. It cannot establish pacing duration or complete flight
history. Concurrent server-output draining prevents diagnostic pipe pressure.
The first Linux trace study at [this commit](https://github.com/ryancinsight/Moirai/commit/d946459c30f405c5c6ee904a633019b25d8167b8) exposes sudo environment filtering:
controller opt-in metadata is true but both child traces are absent. Independent
auditing rejects that diagnostic evidence. Explicit namespace-local forwarding
of the single public switch and a real two-peer trace preflight close collection;
the complete corrected study above supplies the required actual observations.

ADR 0079 defines matched stock CUBIC, NewReno and experimental-BBR evaluation.
Policy selection preserves the original CUBIC default and all security/resource
contracts. The independent original 108-pair promotion job remains unchanged.
The first comparison records 105/108 CUBIC, 104/108 NewReno and 107/108
experimental-BBR complete reports; two failures come from collector cleanup
and obscure those pair outcomes. They remain failed experiments. All three
maximum loss cases fail under CUBIC/NewReno and complete under experimental
BBR, whose mixed-policy sampled fairness and larger queues prevent default
selection. The collector joins its observer before namespace cleanup and checks
actual absence after a raced kill. The fresh complete study at [this commit](https://github.com/ryancinsight/Moirai/commit/8e9dd137e7cbf37c643b67b724c4f1a945bb6021) records
CUBIC 105/108, NewReno 105/108 and experimental BBR 108/108, with no collector
errors and zero UDP-error deltas in every matrix/competing role. BBR's large
loss median is 74.241825 Mbit/s and 181.234076 ms client RTT p95; mixed-policy
sampled Jain indices 0.569–0.598 and larger queues prevent default adoption.
Four early competing failures retain server accept/handshake-deadline origins;
the underlying recovery cause remains unproved. In the preceding study, one unshaped CUBIC pair
records two receive-buffer drops and still verifies all bytes; controlled loss
failures retain zero error deltas. No root-cause closure follows from that
unshaped observation. Both complete studies and all failures remain archived.
The recovery gap and protected promotion gate remain open.

Fresh Linux native validation passes at [this commit](https://github.com/ryancinsight/Moirai/commit/03d640b890af232616a9dc85ffbddc38b3d8d4f8). The fresh Windows QUIC job
fails six unused-WebView diagnostics because the shared-limits module compiles
without its optional WebView2 consumer. Installed MSVC cross-compilation
reproduces the same failure. The corrected module predicate is
`(Windows && WebView2) || Browser || Test`; default Windows diagnostics pass
without suppression. Default, minimal and WebView2-enabled Windows PAL
cross-compilation and strict browser PAL diagnostics pass. The complete native
workspace still passes 1,329 tests with its nine existing ignored probes.
Actual Windows WebView2/capture execution passes at [this commit](https://github.com/ryancinsight/Moirai/commit/03d640b890af232616a9dc85ffbddc38b3d8d4f8); the final native
QUIC runtime must still pass at the corrected revision.

Current-main integration uses 7828f5df and preserves PR 617 capture admission
and PNG validation plus PR 619 page mechanisms. The transport/evidence audit
compares 47 paths with the previous PR head; all match, allowing only the UDP
ADR comment renumbering. Of 64 main code paths, 63 retain exact bytes and the
private PAL module gate follows its actual optional consumers. The socket-test split
requires its two leaf fixtures in the embedded benchmark inventory; the
unmodified contract fails without them and the complete corrected workspace
passes 1,329 tests (nine existing ignored probes). The native integration suite
passes 397 tests with no skips; minimal authenticated facade exchange passes.
Both canonical locks resolve and preserve every external dependency identity.
Current-main API comparison passes 979 of 980 applicable checks and reports the
existing async UDP type-owner migration. CHANGELOG.md records the pre-1.0 break;
this is not a backward-compatibility pass. Comparison with the previous QUIC
head passes all 980 applicable checks across five native surfaces. Local
validation runs on macOS; fresh
Windows/Linux runtime and protected default-branch promotion remain gates.
Historical platform and controlled-profile evidence below retains its source
revisions and does not certify the reconciled tree.

ADR 0081 closes ignored UDP configuration: positive, native-range-checked
receive/send requests apply through PAL, typed multicast joins the specified
group/interface, and readback reports kernel queue values. The original ignored
buffer regression fails with a 786,896-byte effective queue instead of the
requested 4,096 bytes; the corrected implementation matches a separate native
reference. All 338 transport/async tests and strict diagnostics pass locally,
including exact IPv4/IPv6 unicast, empty datagrams, IPv4 multicast, native option
failure cleanup and configured authenticated QUIC with acknowledged FIN. IPv6
multicast covers group/family validation and real invalid-interface failure;
positive IPv6 multicast delivery remains unmeasured. Queue sizes do not change
protocol windows or deadlines and supply no evidence to close the recovery limit.

Moirai 0.10.0 includes moirai-quic 0.1.0 in every native facade build, without
a QUIC feature flag. The default suite passes 187 tests; the minimal facade
completes authenticated frame exchange and acknowledged teardown. Browser
facade compilation excludes native QUIC. CI checks both native modes. The provider owns
Moirai task/timer/PAL driving around Quinn, TLS 1.3 trust and ALPN, bounded
connections/streams/handshakes/framing and terminal cancellation. Reliable binary
sessions multiplex over UDP; HTTP/3/WebTransport mapping remains outside this
slice. Quinn uses Tokio sync primitives without its runtime and links ring's
native code. Shared readiness retires notifications under the registration lock;
legacy UDP allocates no fan-out state until the shared poller API is used.

All 187 HTTP/PAL/facade/QUIC tests pass against the canonical Git lock without path
patches; native warning-denying Clippy and changed-source formatting pass.
Native loopback checks cover full byte domains, finite loss and pathological
perpetual loss, certificate/name/ALPN/mutual-TLS rejection, truncation, resource
limits, stopped spawners, FIN acknowledgement and sibling isolation. The earlier
readiness implementation deadlocks under the new late-subscriber regression;
the corrected transition passes. Compatibility runs 892 applicable checks with
the stricter patch override against 0.8.2. Metis passes 176 real backend/IPC/core
tests and native workspace checks against the published Git provider with no
path patches. The two-process mutual-TLS CLI passes on IPv4 and IPv6. Canonical provider promotion and
controlled-profile collection remain active gates. Both hosted Linux and Windows
pass strict diagnostics, 193 socket/HTTP/facade/load tests and the minimal native
session at published revision 54568557. The [Linux workspace gate](https://github.com/ryancinsight/Moirai/actions/runs/38459278652)
passes 1,301 tests (nine existing ignored probes) and 702 minimal-feature tests.
The reconciled provider also passes all 27
full-domain local process-pair probes. No wide-area performance or
migration result is inferred from loopback correctness.

Controlled CI measures all 108 process pairs at one source tree: 105 validate
exact bytes; all three maximum-frame 16-stream loss cases exceed 60 seconds.
All three diagnostic repetitions reproduce that limit with continuing verified
progress and zero namespace UDP errors. Recovery snapshots identify contracting
CUBIC windows. [Archived evidence](moirai-quic/measurements/controlled/2026-10-13/README.md)
retains source, queues, samples and both peer traces; the active recovery-policy
evaluation belongs to MOI-QUIC-RECOVERY-001 in backlog.md. No deadline or workload
adjustment establishes a pass.
## Mnemosyne 0.10 source-cohort boundary — 2026-10-15 [patch]

Moirai main `2b189f0a` requires allocator facade 0.9 while the reviewed Eunomia
0.10 cohort advances that facade to 0.10. The allocator is private to core,
scheduler and executor implementations; the public GPU budget comes from
unchanged mnemosyne-memory-core 0.3. The proposed 0.9.3 graph changes provider requirements and verification.
All Rust implementation/test bytes match the base. Hosted policy also finds
rustls 0.23.45 advisories 0346–0349; require patched 0.23.46 in both source
locks, preserving other registry records and adding no exception.
Mnemosyne PR #237 is merged at default `b7e0e1e3` and allocator 0.10 is
published. The lock uses that integrated source; native/API/package and
fresh-consumer gates establish their own acceptance boundaries. Re-open if API
comparison finds an observable change, a provider acquires two identities, or source/package gates fail.

## Native bridge verification boundary — 2026-10-14 [patch]

The private startup observer is verified by its protected provider run. In
[Metis run 38531378051](https://github.com/ryancinsight/metis/actions/runs/38531378051),
all five resources return 200 with correct MIME types, Runtime/Log activation
and current navigation complete, and selected native DOM retains the handled
error `WebView2 bridge is not an EventTarget`. The exact nominal cast is the
rejected operation; no injected script supplies that evidence.

The [checked native contract](moirai-pal/src/wasm/webview/design.md) now
passes its [installed Rust/WASM regression](https://github.com/ryancinsight/Moirai/actions/runs/38539086879/job/115769121797)
in 8.155 seconds: bidirectional computed Unicode/string values, inclusive byte
bounds, exact callback retirement/remount, and actual profile destruction.
All five declared resources load successfully; error rejection stays enabled.
Consumer Ready/Submit/Stop, ordinary unselected startup, all four native denials
and positive permission cleanup remain separate runtime requirements.

## Rust page provider acceptance — 2026-10-13 [minor]

Actual PR 619 Windows CI reports native permission origin separately from the
full page-message URL. Two same-document geolocation calls yield one native
DENY and two browser errors; they do not prove independent callback evidence.
The repaired fixture navigates to a second packaged document after real first
settlement under the same profile/origin/controller, retaining the two actual
DENY/two error requirement. Actual Windows
[job 115537873626](https://github.com/ryancinsight/Moirai/actions/runs/38467480001/job/115537873626)
passes at [reviewed source](https://github.com/ryancinsight/Moirai/commit/0d42510b50cec901852124ddbdcd0727632ebcb9), including actual browser exit and
caller-owned profile cleanup. Metis Rust page handoff/four-kind acceptance and
consented ordinary-browser positive cleanup remain pending.
That source passes 25 native policy/destruction tests and four actual capture
fixtures, including two 100-host cases. WebView2 is `153.0.4234.48`, SDK bindings
are `0.39.1`, and the repeated two-document fixture takes 7.410 seconds.

Workspace 0.9.0 implements the actual WebView2 browser bridge, explicit callback
teardown/counts, browser Number formatting, real permission requests and owned
child working directories. Fresh-profile native admission checks caller-owned
empty local storage, nonsaved DENY decisions and the actual browser exit before
caller cleanup. [ADR 0077](docs/adr/0077-rust-page-provider-ownership.md) owns
the selected contracts and its source-adjacent design records failure behavior.

Eleven portable permission state/identity tests pass, including all four busy
slots, cancelled guards, exact media ownership sums, deadline caps, stale
generations and the entire decimal-string identity domain. Strict WASM and
native PAL Clippy pass. Shared message/directory tests and Windows provider
diagnostics cover their own source boundaries; the installed repeated-denial
fixture is compiled but has no local Windows execution evidence.

The complete native PAL/transport suite passes 148 tests without skips. Seven
actual Chrome tests verify JSON, DOM callback and Number contracts without
ignored or filtered tests; they do not establish native chrome.webview handoff.
Locked Rustdoc comparisons pass 196 additive-API checks for each of native
transport, WASM PAL and Windows PAL. Actual final-destruction and nonsaved
repeated-denial fixtures are mandatory Windows runtime gates; the source-bound
actual Windows job above now passes the provider capture/repeated-denial/cleanup
scope. Consumer Rust bridge acceptance remains separate.

Actual native Rust-page handoff, four-kind
consumer acceptance and consented positive/late media cleanup remain open in
the two active acceptance items. Two geolocation dispatchers remain realm-owned
after the first request; up to four genuine settlement guards remain visible
after cancellation. A cleared watch may never callback, so its guard can remain
busy until document destruction. A failed DOM/bridge callback removal retains
its counted owner and prevents further admission. Neither portable tests nor
successful compilation establish native events, granted device cleanup or
complete provider-private allocation accounting.

## WebView2 capture boundary reconciliation — 2026-10-13 [patch]

Workspace 0.8.3 corrects the inclusive decoded-byte law from PR
[505](https://github.com/ryancinsight/Moirai/pull/505): `L = 3q - padding`.
The unchanged decoder fails three value tests; the correction passes all five,
including complete nonconstant payloads at 64 MiB minus two, minus one and
exactly 64 MiB, and rejects the first excess byte before output allocation.
The production `webview2` feature enables its PNG validator. Actual Windows
library compilation and warning-denying Windows Clippy pass without relying
on development dependency resolution. The portable/Apple provider suite passes
157 tests in 2.029 seconds; one existing runtime-dependent probe is skipped.
The full workspace passes 1,278 tests in 7.217 seconds with nine pre-existing
ignored probes, including the embedded release version contract.
Native Clippy, browser PAL compilation and warning-denying Rustdoc pass.
The new Windows job runs the existing installed preview tests; hosted runtime
results remain a merge gate. The 30-run parallel-host stability item remains
open. This byte law does not bound CDP response or decoder-private allocations.
[ADR 0076](docs/adr/0076-webview2-capture-byte-boundary.md) owns the proof.

## Apple external link evidence — 2026-10-13 [minor]

The starter's new-window logo has no native popup handler before
moirai-webview 0.2.0. The provider now owns exact HTTPS validation, signed
bundle authority and one OS handoff in WKUIDelegate, with no remote WebView.
Twenty policy/resource/Foundation tests and 196 compatibility checks pass.
The real native preview records one successful Metis link handoff. Metis PR
[501](https://github.com/ryancinsight/metis/pull/501) records canonical consumer
bundles and the user-authorized Safari destination check. Remaining physical
mobile and native lifecycle acceptance remain consumer gates. LinkActivated
does not prove event trust (ADR 0074).

## Stream dictionary regression — 2026-10-12 [patch]

The real Metis HTTP page fails at Fetch stream decoding because a Web IDL
read-result dictionary has no runtime class constructor. Workspace 0.8.1
checks object shape and validates completion/chunk fields instead of using
instanceof. The visible pre-fix readiness error is the red oracle; live
success, byte bounds, deadline and cancellation remain the consumer gate.

## Browser HTTP ownership — 2026-10-12 [minor]

The PAL supplies bounded Fetch and document observations in 0.8.0 so Metis can
remove its JavaScript protocol/authority duplicate. All 1,257 native workspace tests pass within 60 seconds, with nine pre-existing
ignored probes; the PAL passes native/WASM warning-denying checks. Live consumer Fetch, stream-bound, deadline and cancellation evidence remains
the active board gate.
The WASM public surface passes all 196 applicable cargo-semver-checks checks
against 0.7.2 using compiler-produced rustdoc JSON (the automatic generator
fails at Rust 1.97 WASM target probing). The provider does not bypass browser
CORS, CSP or native permission policy.

## Apple packaged Fetch status — 2026-10-12 [patch]

The native Metis Greet failure exposes a missing success status in the shared
WebView response. `NSURLResponse` delivers the WASM bytes, but wasm-bindgen
0.2.129 rejects its Fetch status zero. moirai-webview 0.1.1 returns an actual
`NSHTTPURLResponse` with status 200 and exact MIME/length headers. The regression
fails against the previous response; eight real resource/response tests pass
after correction. Native macOS normal, Unicode and empty-name greetings pass.
Remaining Apple lifecycle evidence stays in MOI-APPLE-HOST-EVIDENCE-001.

<a id="MOI-GAP-STRUCTURE-001"></a>
## MOI-GAP-STRUCTURE-001 — Historical module-size findings are stale
- risk: The 2024 assessment reported 18 modules above 400 lines, but later splits make that count unfit for current planning.
- evidence: The retired historical board carried ISSUE-003 without a current-revision census or a DoR-scoped target.
- re-open trigger: A fresh structural scan finds a file above 500 lines containing more than one operation family.

<a id="ISSUE-226"></a>
## ISSUE-226 — Lazy priority-plane allocation remains unproved
- risk: Lazy construction could remove the last retained queue-plane allocation but requires safe late stealer publication.
- evidence: The delivered per-plane capacity policy reduced measured retained bytes from 1,572,864 to 540,672 at 24 workers; the remaining proposal lacks its required Loom model.
- re-open trigger: A measured consumer retention budget justifies the remaining saving and funds the stealer-publication model plus paired benchmark.

<a id="ISSUE-132"></a>
## ISSUE-132 — Rayon compatibility is intentionally bounded
- risk: A future consumer may require indexed cardinality, collect/unzip targets, interleave/step, logical-output blocks, numeric or fallible terminals, positions/windows, serial-inner flattening, mutation, intersperse, equality-checked zip, partition mapping, or sorting outside the audited subset.
- evidence: Existing transforms, reducers, slicing, sorting, mutation, and fallible terminals have value and comparison coverage; full Rayon API parity is not claimed.
- re-open trigger: A named consumer requires a missing surface that can retain a dedicated Moirai boundary and same-run comparison.

<a id="MOI-GAP-HTTP2-001"></a>
## MOI-GAP-HTTP2-001 — HTTP/2 has no current consumer
- risk: A future consumer may require multiplexed HTTP/2 behavior beyond the bounded HTTP/1.1 transport.
- evidence: The runtime roadmap makes HTTP/2 conditional while select ergonomics, IPv6, and graceful shutdown remain active work in `MOI-TOKIO-PARITY-STAGE-B1`.
- re-open trigger: A named consumer supplies an HTTP/2 acceptance workflow and resource-bound contract.

<a id="MOI-GAP-GPU-COSCHEDULING-001"></a>
## MOI-GAP-GPU-COSCHEDULING-001 — Device queue co-scheduling is provider-dependent
- risk: Moirai exposes accelerator route and occupancy metadata but does not own persistent device queues or hardware scheduling.
- evidence: ADR 0041 (revised by Moirai PR 501) keeps Hephaestus out of Moirai's dependency graph; stream/queue consumption and persistent kernels remain provider work.
- re-open trigger: Hephaestus exposes a stable queue/persistent-kernel contract and a consumer supplies hardware acceptance evidence.

<a id="MOI-AUDIT-PM-007"></a>
## MOI-AUDIT-PM-007 — PM fact ownership needs a structural audit
- risk: The earlier dead-checkout audit could not determine mechanically whether each live PM fact has one owner.
- evidence: The finding was held for manual review without an item scope or sampled duplication evidence.
- re-open trigger: A fresh board/ADR/doc scan identifies a duplicated live fact and names both authoritative candidates.

<a id="MOI-ADAPTIVE-THRESHOLD-PREMISE-2026-08-31"></a>
## MOI-ADAPTIVE-THRESHOLD-PREMISE-2026-08-31 — Adaptive dispatch lacks a body-cost model
- risk: One element-count threshold cannot select correctly across cheap and compute-heavy bodies; changing it can trade one measured regime for an unmeasured consumer regression.
- evidence: Retained measurements place the one-multiply crossover at 4,096–8,192 elements, `sqrt` plus `ln_1p` at 512–1,024, and chained fused operations below 512.
- re-open trigger: A consumer supplies a representative body-cost distribution or a body-cost-aware policy is specified without per-element dispatch.

<a id="MOI-GAP-ROADMAP-001"></a>
## MOI-GAP-ROADMAP-001 — Historical readiness goals lack acceptance contracts
- risk: API stabilization, production readiness, platform expansion, extended examples, tooling integration, and continuous performance work are aspirations rather than executable items.
- evidence: The retired checklists named these topics without scope, dependencies, value oracles, or concrete next steps.
- re-open trigger: A named consumer or measured defect supplies a DoR-complete acceptance workflow for one topic.

<a id="MOI-GAP-CONSUS-TRANSPORT-001"></a>
## MOI-GAP-CONSUS-TRANSPORT-001 — Object-storage adoption remains consumer-owned
- risk: Consus has not recorded a current comparative MinIO/toxiproxy result or the eventual default flip away from its legacy Tokio/rusoto path in this repository.
- evidence: Atlas ADR 0045 owns the cross-repository decision; Moirai already supplies the store-agnostic TLS/HTTP transport and must not own S3 protocol work.
- re-open trigger: The Consus owner requests a Moirai transport correction exposed by its paired benchmark or contract tests.

<a id="MOI-GAP-SLAB-GENERATION-32BIT-001"></a>
## MOI-GAP-SLAB-GENERATION-32BIT-001 — Slab free-list generation is 16 bits on 32-bit targets
- risk: On wasm32-with-atomics, armv7, and i686 the packed free-list head keeps a 16-bit generation, so 65,536 successful CASes inside one thread's load-to-CAS window can reinstall an occupied slot as the free-list head (ABA); 64-bit targets need 2^32.
- evidence: Read of `moirai-core/src/pool/slab.rs` packing and the `insert`/`remove` CAS sites; the interleaving is derived, not reproduced.
- re-open trigger: A 32-bit target becomes a supported deployment for `SlabAllocator`, or a pause-hook test on `i686-unknown-linux-gnu` reproduces the reinstall; the remedy is a `u32` index plus `u32` generation in an `AtomicU64`, as `LockFreeStack` does.

<a id="MOI-GAP-CHASE-LEV-EXACTLY-ONCE-001"></a>
## MOI-GAP-CHASE-LEV-EXACTLY-ONCE-001 — One unreproduced exactly-once failure predates the slot-claim fix
- risk: `chase_lev_exactly_once_high_thief_contention` failed once on 2026-07-27 in a full workspace run under about 11 concurrent compiles, assertion text not captured; the test has no timing dependence, so the failure was a lost, duplicated, or out-of-range consume.
- evidence: Commit 12abfacbc5a7f0aa34a953c8983cb4abaa51c65a re-reads `bottom` after the steal claim, and `moirai-scheduler/tests/loom_chase_lev_slot_claim.rs` shows the fence-free pop without that re-read takes an item twice; about 75 reruns of the test family at 5-way concurrency and a full run on main did not reproduce the failure, so the link to that defect is unproven.
- re-open trigger: Any `chase_lev_exactly_once_*` failure; capture the assertion text first, which separates a duplicated consume from a lost one.

<a id="MOI-GAP-CHASE-LEV-LOOM-COVERAGE-001"></a>
## MOI-GAP-CHASE-LEV-LOOM-COVERAGE-001 — Loom checks the steal gate, not the deque's indices
- status: partially closed 2026-12-04 (ATLAS-MOIRAI-SEQCST-002 slice 1, Moirai PR #756): the deque family's atomics route through `deque/loom_interop.rs` (loom aliases under `cfg(loom)`, std otherwise), and `tests/loom_chase_lev_deque.rs` drives the public `ChaseLevDeque` — the CAS exactly-once handoff and the gate/reclaim RMWs are now enumerated on production code under `LOOM_MAX_PREEMPTIONS=3`. The slot cells stay an uninstrumented `UnsafeCell`, and the owner/thief `SeqCst` fences stay unwitnessed: a falsification probe with the owner's pop fence disabled passes, because in a single-thief scenario without slot reuse CAS atomicity alone decides the last-element race — the fences' load-bearing edges need retry-plus-reuse interleavings that exhaust the branch budget.
- risk: The slot cells and the fence protocol are checked only by the protocol copies in `tests/loom_chase_lev*.rs` and the stress tests, not by loom over production code. The gate's admission, backoff, and drain stay SeqCst because weaker orderings exhaust the gate model's branch budget.
- evidence: `moirai-scheduler/src/deque/chase_lev/inner.rs` and `storage.rs` previously imported `std::sync::atomic` unconditionally. Under Acquire admission or drain, or Relaxed backoff, `tests/loom_chase_lev_resize_gate.rs` exceeds loom's branch cap or the 60 s budget, while the SeqCst model closes in under 2 s. Relaxing the claim release fails three gate tests on an assertion; relaxing the guard exit passes all seven, so loom does not witness that edge. The public-deque model reproduces that finding on production code (fence-probe passes at preemption bound 3).
- re-open trigger: The slot cells become `loom::cell::UnsafeCell` under `cfg(loom)` and the exactly-once assertion moves onto slot reads, or a model shapes the retry-plus-reuse interleaving within the branch budget, or the gate model's retry path is restated so it closes under Acquire.

## Apple host evidence — 2026-10-11

`moirai-webview` 0.1.0 owns shared packaged resources and WebKit, with separate
AppKit/UIKit lifecycles. The 39 transport and six resource tests pass. A
Darwin zombie-only group cleanup fix preserves exited status and terminates
real contained descendants; it does not mask live-member permission failures.
Native macOS and iOS compilation, simulator launches and packaged WASM delivery
are separate from observed DOM/input behavior. The Mac lock prevents native UI evidence; device
signing, physical execution, permission suites and plugin capability closure
remain open under MOI-APPLE-HOST-EVIDENCE-001. No universal Apple sandbox claim
or completed mobile parity claim follows from these builds.

The iPad simulator also reports duplicate Apple accessibility classes from
WebCore/WebKit. Application resource delivery succeeds; the interactive
accessibility journey remains pending. No valid device-signing identity exists
on this Mac, and the physical iPhone reports unavailable.

<a id="MOI-GAP-ASYNC-STATE-LOOM-001"></a>
## MOI-GAP-ASYNC-STATE-LOOM-001 — The async task state machine has no loom model of the production code
- risk: Lifecycle, future, and result cells in `moirai-executor/src/hybrid/async_state/` are `UnsafeCell` accesses justified by the POLLING and QUEUED states excluding other accessors. Cancel, poll, and completion interleavings are argued in `// Safety:` comments but never model-checked against production code.
- evidence: `completion.rs` and `polling.rs` create `&mut` to the lifecycle, future-present, and result cells; `tests/loom_task_waiters.rs` and `tests/loom_queue_handoff.rs` model their own protocol copies, not `async_state`; cancellation appears only in `async_state/tests/shutdown.rs`, which runs without an interleaving model.
- re-open trigger: A loom model drives the production `AsyncFutureState` through poll, cancel, and completion racing on two threads and asserts exactly-once future drop and result publication.

<a id="MOI-GAP-UNSAFE-SAFETY-COMMENTS-001"></a>
## MOI-GAP-UNSAFE-SAFETY-COMMENTS-001 — Production `unsafe` blocks lack a checked SAFETY convention
- risk: The workspace does not deny `clippy::undocumented_unsafe_blocks`, so the `// SAFETY:` convention is prose only. A four-line lookback reports 108 of 488 production `unsafe` blocks without an adjacent SAFETY comment. That count is an overestimate, since many sites carry the comment two or three lines above a `let` that wraps the block.
- evidence: 53 of the 108 are in `moirai-pal`, mostly WebView2 and Win32 COM calls (`windows/webview/host/*.rs`, `windows/window/*.rs`) that repeat one invariant per call. `moirai-executor/src/hybrid/async_state/` writes `// Safety:` in lowercase, unlike the `// SAFETY:` convention. The `moirai-parallel` `Vec::from_raw_parts` sites rely on `MaybeUninit<R>` sharing `R`'s layout, and that argument is correct.
- re-open trigger: Per-crate `undocumented_unsafe_blocks = "deny"` lands, with the COM call sites consolidated behind one safe wrapper per interface and the `Safety:` spelling normalized.

## Rust browser HTTP consumer evidence — 2026-10-12

Metis PR [493](https://github.com/ryancinsight/metis/pull/493) merges at
`aa04a4a9fdbc3d2a6f502ade18e2cf1c58c5de73`, consuming Moirai 0.8.2
`6c7f39dff127f1accfc02ede4a5d59cb34ec9cc5`. The local in-app browser
verifies every response byte at lengths 0, 1 and 16,384; excess declared and
streamed payloads reject. Bodyless 204/205/304 preserve status and zero body
bytes, including a 304 representation length above the received-body budget.
Exact Unicode POST, no followed redirect, header/body deadlines and peer EOF
after Fetch-task drop pass. HTTP Stop releases four listeners; workbench
stop/remount restores 40 application listeners while its three shell handles
remain. Pending-reset isolation leaves the new mount unchanged.

The bounded HTTP consumer evidence item is complete. These observations do
not count provider-private allocations or establish cross-engine/hardware
equivalence; broader networking and permission acceptance remains open.

<a id="MOI-GAP-WEBVIEW2-BROWSER-FOLDER-ABORT-001"></a>
## MOI-GAP-WEBVIEW2-BROWSER-FOLDER-ABORT-001 — A missing WebView2 browser folder may abort the test binary
- risk: Reported residual of [PR 697](https://github.com/ryancinsight/Moirai/pull/697), not reproduced in this filing: with `WEBVIEW2_BROWSER_EXECUTABLE_FOLDER` naming a missing folder, the base WebView2 test binary aborts with 0xC0000409 after the first panics and reports no per-test failures. Moirai source does not read the variable; the WebView2 loader does.
- evidence: none retained in the repository; the PR text carries no record of the run. Impact if true: a misconfigured host reads as a crash, not as failing tests.
- re-open trigger: A run with the variable set to a missing folder reproduces the abort, then the host-creation path surfaces a typed error instead of panicking, or the claim is retracted.

<a id="MOI-GAP-JUDGE-MERGE-GATE-001"></a>
## MOI-GAP-JUDGE-MERGE-GATE-001 — A failed `judge` status does not block merge on `main`
- risk: [PR 700](https://github.com/ryancinsight/Moirai/pull/700) merged at 2026-11-17T19:06:17Z as `207bebe618c5ed7ce5e137d27cb0ce68ac505b28` (+3/-2, `backlog.md` only) with the `judge` commit status `failure` at its head `077c0a2e47ffbc4a3f43d43771cb8720a11c1e76`. The PR was merged with a failed judge status at its head; the missing check is a required `judge` context.
- evidence: `commits/077c0a2e.../statuses` holds one status, `judge` `failure` ("Acceptance bypass and wall-time summary error", 2026-11-17T03:22:08Z); check run 134291741833 `Verification result` is `success` at that head; `branches/main/protection` lists the required contexts `["Verification result"]`; `rules/branches/main` returns `[]`; no `.github` file mentions `judge`; PR 700 carried the `judge-required` label and was not a draft.
- re-open trigger: `judge` becomes a required status context on `main` (a repository merge-mechanics setting), or a later merge lands over a failed `judge` status.
