# moirai-utils changelog

Earlier workspace release history remains in the [Moirai changelog](../CHANGELOG.md).

## 0.14.1 — 2027-01-02

### Added

- `ResultCell::close` ends a cell without a value and wakes a parked waiter;
  `ResultCell::is_closed` reports it. `is_completed` now also reports a closed
  cell (#1016).

### Fixed

- `ResultCell::complete` takes the parked waiter before it publishes
  readiness, so the producer no longer touches the cell after the consumer
  can observe the result.
- `LockFreeQueue::len` loads `tail` with `Acquire`, so weakly ordered targets
  (ARM64) no longer pair a stale `head` with a newer `tail`. The enqueue fast
  path skips the redundant `head` check when the ring and capacity match.

The public Utils API is a superset of the published 0.14.0 release and it
still has no normal dependency on another Moirai crate.
