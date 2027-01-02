# moirai-gpu changelog

Earlier workspace release history remains in the [Moirai changelog](../CHANGELOG.md).

## 0.14.1 — 2027-01-02

### Added

- `LaunchShape3D` with `plan_launch_2d`, `plan_launch_3d` and
  `plan_launch_3d_clamped` for 2-D and 3-D grid planning.
- `plan_partition_into` writes a partition into a caller-owned vector;
  `plan_partition` keeps its signature and delegates to it.

### Changed

- The regulator tracks in-flight permits for the first devices in inline,
  cache-padded atomic counters, taking the map lock only for further
  devices.
- Requires Mnemosyne Memory Core 0.9.2 or later on the same 0.9 line as
  0.14.0 (#1089).

The public GPU API is a superset of the published 0.14.0 release.
