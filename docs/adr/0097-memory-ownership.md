# ADR 0097: Mnemosyne ownership for Core pools and Scheduler deques

Status: Proposed

- Change class: [arch]
- Related work: [ADR 0040](0040-first-party-memory-source-identity.md),
  [Moirai #1041](https://github.com/ryancinsight/Moirai/issues/1041),
  [Atlas #1050](https://github.com/ryancinsight/atlas/issues/1050)

## Problem

At fc999087 a consumer can disable Scheduler defaults and still pull in
Core's default allocator. The two crates then select different providers.
A process allocator installed by an application can conceal this split.
In addition, a representable nonempty array aligned above a segment can
fail allocation even though the same element count fits the index domain.

## Proposed decision

Select the memory provider at compile time by target capability. Keep
one resolved Mnemosyne source per package across the production graph.
Route hosted pool nodes, deque slots, atomic states and generation
descriptors through Mnemosyne Region. Store the endpoint count and inner
state in one Mnemosyne Shared allocation. Keep task lifetime, atomic
publication, index masking and reclamation in Moirai. Preserve independent
array layouts because their sum can overflow when each array fits.

For alignment A above segment alignment S, the distance from an S-aligned
base to the next A boundary is a multiple of S below A. The provider
checks the extra A − S bytes and retains the original base for release.
Reject unrepresentable layouts before publication. An empty or zero-sized
region still needs a suitably aligned address. Only the live generation
owns task destruction. Drop the initialized prefix of state cells on
unwind and release retired storage only after readers leave.

## Capability and migration

- Hosted production builds use the same owner with or without defaults.
  Treat a change to explicit opt-out semantics as breaking. Document the
  feature migration and coordinate all dependent manifests before release.
- Standalone Core must retain its ability to build without std. Require
  [Mnemosyne #474](https://github.com/ryancinsight/Mnemosyne/issues/474)
  before removing the current host path. Its platform allocator must
  release the original allocation through the matching backend.
- Loom tracks reference counts and atomic transitions using its own
  primitives. Keep provider TLS outside Scheduler models. Validate actual
  provider lifetime separately under Miri and native hooks.

Installing a global allocator in a library would take the application's
allocator choice away. Repeating padding and release logic inside Moirai
would duplicate the provider contract. Neither approach covers the
standalone target.

## Acceptance before adoption

Require published provider artifacts, a clean external consumer and an
audit of the resolved normal dependencies for each feature combination.
With distinct system counters and provider hooks, require zero host
allocations for pool and deque storage, balanced release after remote
drop, and no per-task allocation. Test failed layouts, nonempty 4 MiB
alignment, zero-sized tasks, unwind, growth, shrink, racing steals and
retirement. Exercise a target without std, both Miri borrowing models,
Loom, and compare throughput and memory against the same workload.

The [gap audit](../../gap_audit.md) records the local trial. This proposal
does not authorize a feature change or a provider release.
