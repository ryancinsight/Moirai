# ADR 0092: Incremental streaming folds and scoped stages

Status: Accepted

## Context

[Issue 819](https://github.com/ryancinsight/Moirai/issues/819) needs bounded
pipelines. A numerical consumer also needs a portable ordered reduction with
borrowed state and no scheduler. Collecting a sequence before reduction costs
linear memory and prevents termination on an infinite source.

## Decision

Expose one typed fold in a no_std leaf. Keep bounded execution in moirai-iter.
Use the existing retained futures for suspending work and scoped scheduler
jobs for blocking and CPU work. Select delivery order at compile time.
Preserve the existing AsyncIterator contract pending ADR 0018.

## Consequences

Each asynchronous transition has exclusive access to state until it finishes.
The explicit work budget provides cooperative yielding on ready sources.
Scoped jobs join before delivery and require independent upstream progress.
A blocking worker runs its nested scoped jobs locally to break circular waits.
The [design and verification notes](../stream-fold.md) cover failure semantics,
cancellation and ordering. The leaf must be available before publishing its
dependent. This decision authorizes no release.
