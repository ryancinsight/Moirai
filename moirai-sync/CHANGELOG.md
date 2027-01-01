# moirai-sync changelog

Earlier workspace release history remains in the [Moirai changelog](../CHANGELOG.md).

## 0.14.1 — Unreleased

### Changed

- Sharded resource pools use an occupied-bin bitset to skip empty size classes
  and cache-line-aligned accounting counters to reduce false sharing.
- Release the bin lock before updating reservation accounting on successful
  retrieval; preserve the existing capacity and item-size contracts.

The public Sync API and compatible Core 0.15 / Utils 0.14 dependency lines are
unchanged from the published 0.14.0 release.
