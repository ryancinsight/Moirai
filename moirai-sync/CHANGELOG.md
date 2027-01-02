# moirai-sync changelog

Earlier workspace release history remains in the [Moirai changelog](../CHANGELOG.md).

## 0.15.0 — 2027-01-02

### Breaking

- Sync 0.15.0 uses the Core 0.16 provider line. Its resource-pool byte
  budgets and errors carry Core 0.16 types, so upgrade direct Core and Sync
  dependencies together.

### Added

- `BoundedConcurrentCache` and `BoundedCacheStats`, a capacity-bounded
  segmented cache.
- `ConcurrentHashMap::clear`, `len`, `is_empty` and `retain`.
- `ShardedResourcePool::retained_bytes`, `retained_count`, `is_empty`,
  `take_in_range`, `take_in_size_range`, `recycle_with_evictions` and
  `drain`.

### Deprecated

- `ShardedResourcePool::new` and `take_at_least` for `with_byte_budget` and
  `take_at_least_size` (see the workspace 0.16.0 notes).

### Changed

- Sharded resource pools search occupied bins bitmask-first (#1093) and
  retry a reservation after a concurrent drain (#1094).

## 0.14.1 — Unreleased

### Changed

- Sharded resource pools use an occupied-bin bitset to skip empty size classes
  and cache-line-aligned accounting counters to reduce false sharing.
- Release the bin lock before updating reservation accounting on successful
  retrieval; preserve the existing capacity and item-size contracts.

The public Sync API and compatible Core 0.15 / Utils 0.14 dependency lines are
unchanged from the published 0.14.0 release.
