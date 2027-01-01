//! Closed-loop heterogeneous dispatch regulation and queue-permit accounting.
//!
//! Combines static device descriptors, memory-pressure shedding, launch-overhead
//! gating, low-power preference boosting, EWMA throughput feedback, failure
//! cooldown, and atomic per-device in-flight permits without depending on any
//! concrete accelerator backend crate (ADR 0041).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};

/// Memory-pressure level observed for a device's owning memory domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PressureLevel {
    /// Comfortably below soft limit.
    Normal,
    /// Approaching soft limit.
    Elevated,
    /// At or above soft limit, below hard limit.
    High,
    /// At or above hard limit (shed work elsewhere when possible).
    Critical,
}

/// High-level workload category for heterogeneous scheduling decisions.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WorkloadClass {
    /// General data-parallel compute.
    GeneralCompute = 0,
    /// Dense linear algebra.
    DenseLinearAlgebra = 1,
    /// Matrix multiplication / tensor contraction.
    TensorContraction = 2,
    /// Low-bit quantized inference.
    QuantizedInference = 3,
    /// Sparse linear algebra.
    SparseLinearAlgebra = 4,
    /// Spectral FFT/DCT transforms.
    SpectralFft = 5,
    /// Stencil / PDE simulation.
    StencilPde = 6,
    /// Static ahead-of-time compiled graph.
    GraphExecutable = 7,
}

/// Lightweight backend-neutral descriptor consumed by [`HeterogeneousRegulator`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceDescriptor {
    /// Baseline static throughput weight (`> 0` to participate).
    pub base_weight: u64,
    /// Relative launch-overhead rank (`0` = lowest, e.g. direct CPU).
    pub launch_overhead_rank: u8,
    /// Minimum work items below which launch overhead dominates.
    pub min_efficient_items: usize,
    /// Maximum concurrent in-flight dispatches allowed on this device.
    pub max_in_flight: usize,
    /// Whether the device is a low-power accelerator (iGPU, NPU, DSP).
    pub low_power: bool,
    /// Whether the device is currently eligible for the requested workload.
    pub eligible: bool,
    /// Current memory-pressure tier of the device's domain.
    pub pressure: PressureLevel,
}

/// Telemetry sample recorded after one dispatched shard completes or fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TelemetrySample {
    /// Index of the executed device in the pool.
    pub device_index: usize,
    /// Workload class executed.
    pub workload: WorkloadClass,
    /// Items processed (ignored on failure).
    pub items_processed: usize,
    /// Elapsed wall-clock duration in nanoseconds.
    pub elapsed_nanos: u64,
    /// Whether the dispatch failed.
    pub failed: bool,
}

/// Contiguous logical item slice assigned to a device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkSlice {
    /// Target device index.
    pub device_index: usize,
    /// Inclusive start item index.
    pub start: usize,
    /// Exclusive end item index.
    pub end: usize,
}

impl WorkSlice {
    /// Number of items covered by this slice.
    #[must_use]
    #[inline]
    pub const fn len(self) -> usize {
        self.end.saturating_sub(self.start)
    }

    /// Return `true` when the slice covers zero items.
    #[must_use]
    #[inline]
    pub const fn is_empty(self) -> bool {
        self.end <= self.start
    }
}

const INLINE_DEVICE_SLOTS: usize = 16;

#[repr(align(64))]
#[derive(Debug, Default)]
struct PaddedPermitCounter(AtomicUsize);

#[derive(Debug)]
enum PermitCounter {
    Inline {
        table: Arc<[PaddedPermitCounter; INLINE_DEVICE_SLOTS]>,
        index: usize,
    },
    Overflow(Arc<AtomicUsize>),
}

impl PermitCounter {
    #[inline]
    fn get(&self) -> &AtomicUsize {
        match self {
            Self::Inline { table, index } => &table[*index].0,
            Self::Overflow(counter) => counter,
        }
    }
}

/// RAII permit bounding concurrent in-flight dispatches to one device.
#[derive(Debug)]
pub struct InFlightPermit {
    counter: PermitCounter,
    released: bool,
}

impl InFlightPermit {
    /// Explicitly release the permit before scope exit.
    pub fn release(mut self) {
        if !self.released {
            self.released = true;
            self.counter.get().fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for InFlightPermit {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.counter.get().fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct EwmaState {
    items_per_sec: f64,
    samples: u64,
    consecutive_failures: u32,
}

/// Adaptive heterogeneous dispatch regulator with per-device in-flight permits.
#[derive(Debug)]
pub struct HeterogeneousRegulator {
    telemetry: RwLock<BTreeMap<(usize, u8), EwmaState>>,
    inline_in_flight: Arc<[PaddedPermitCounter; INLINE_DEVICE_SLOTS]>,
    in_flight: RwLock<BTreeMap<usize, Arc<AtomicUsize>>>,
}

impl Default for HeterogeneousRegulator {
    fn default() -> Self {
        Self {
            telemetry: RwLock::new(BTreeMap::new()),
            inline_in_flight: Arc::new(std::array::from_fn(|_| PaddedPermitCounter::default())),
            in_flight: RwLock::new(BTreeMap::new()),
        }
    }
}

impl HeterogeneousRegulator {
    /// Create a fresh regulator with empty telemetry and permit tables.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attempt to acquire an in-flight dispatch permit for `device_index`
    /// bounded by `max_in_flight`.
    ///
    /// Returns `None` when `max_in_flight == 0` or the device is already at
    /// capacity.
    #[must_use]
    pub fn try_acquire_permit(
        &self,
        device_index: usize,
        max_in_flight: usize,
    ) -> Option<InFlightPermit> {
        if max_in_flight == 0 {
            return None;
        }
        let counter = if device_index < INLINE_DEVICE_SLOTS {
            PermitCounter::Inline {
                table: Arc::clone(&self.inline_in_flight),
                index: device_index,
            }
        } else {
            let overflow = {
                let read = self
                    .in_flight
                    .read()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                read.get(&device_index).cloned()
            }
            .unwrap_or_else(|| {
                let mut write = self
                    .in_flight
                    .write()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                write
                    .entry(device_index)
                    .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
                    .clone()
            });
            PermitCounter::Overflow(overflow)
        };

        counter
            .get()
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur < max_in_flight).then_some(cur + 1)
            })
            .ok()?;
        Some(InFlightPermit {
            counter,
            released: false,
        })
    }

    /// Return the current number of active in-flight permits for `device_index`.
    #[must_use]
    pub fn in_flight_count(&self, device_index: usize) -> usize {
        if device_index < INLINE_DEVICE_SLOTS {
            return self.inline_in_flight[device_index]
                .0
                .load(Ordering::Acquire);
        }
        self.in_flight
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&device_index)
            .map_or(0, |counter| counter.load(Ordering::Acquire))
    }

    /// Record a shard execution telemetry sample for adaptive re-weighting.
    pub fn record_telemetry(&self, sample: TelemetrySample) {
        let mut map = self
            .telemetry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map
            .entry((sample.device_index, sample.workload as u8))
            .or_default();
        if sample.failed {
            entry.consecutive_failures = entry.consecutive_failures.saturating_add(1);
            return;
        }
        entry.consecutive_failures = 0;
        if sample.items_processed == 0 || sample.elapsed_nanos == 0 {
            return;
        }
        let throughput =
            (sample.items_processed as f64) * 1_000_000_000.0 / (sample.elapsed_nanos as f64);
        if entry.samples == 0 {
            entry.items_per_sec = throughput;
        } else {
            const ALPHA: f64 = 0.3;
            entry.items_per_sec = ALPHA * throughput + (1.0 - ALPHA) * entry.items_per_sec;
        }
        entry.samples = entry.samples.saturating_add(1);
    }

    /// Partition `0..total_items` across `devices` into caller-owned `out`
    /// (clearing `out` first), avoiding intermediate heap allocations when
    /// `devices.len() <= 16`.
    pub fn plan_partition_into(
        &self,
        devices: &[DeviceDescriptor],
        workload: WorkloadClass,
        total_items: usize,
        alignment: usize,
        prefer_low_power: bool,
        out: &mut Vec<WorkSlice>,
    ) {
        out.clear();
        if total_items == 0 || devices.is_empty() {
            return;
        }
        let mut eligible_stack = [0usize; INLINE_DEVICE_SLOTS];
        let mut eligible_heap = Vec::new();
        let eligible: &[usize] = if devices.len() <= INLINE_DEVICE_SLOTS {
            let mut count = 0usize;
            for (idx, d) in devices.iter().enumerate() {
                if d.eligible && d.base_weight > 0 && d.max_in_flight > 0 {
                    eligible_stack[count] = idx;
                    count += 1;
                }
            }
            &eligible_stack[..count]
        } else {
            eligible_heap.extend(devices.iter().enumerate().filter_map(|(idx, d)| {
                (d.eligible && d.base_weight > 0 && d.max_in_flight > 0).then_some(idx)
            }));
            &eligible_heap
        };
        if eligible.is_empty() {
            return;
        }

        let has_efficient = eligible.iter().any(|&i| {
            devices[i].pressure != PressureLevel::Critical
                && total_items >= devices[i].min_efficient_items
        });
        let mut participating_stack = [0usize; INLINE_DEVICE_SLOTS];
        let mut participating_heap = Vec::new();
        let participating: &[usize] = if eligible.len() <= INLINE_DEVICE_SLOTS {
            let mut count = 0usize;
            for &i in eligible {
                if devices[i].pressure != PressureLevel::Critical
                    && (!has_efficient || total_items >= devices[i].min_efficient_items)
                {
                    participating_stack[count] = i;
                    count += 1;
                }
            }
            &participating_stack[..count]
        } else {
            participating_heap.extend(eligible.iter().copied().filter(|&i| {
                devices[i].pressure != PressureLevel::Critical
                    && (!has_efficient || total_items >= devices[i].min_efficient_items)
            }));
            &participating_heap
        };

        let telemetry = self
            .telemetry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut sum_base = 0.0_f64;
        let mut sum_ewma = 0.0_f64;
        for &idx in participating {
            if let Some(state) = telemetry.get(&(idx, workload as u8))
                && state.samples > 0
                && state.items_per_sec.is_finite()
                && state.items_per_sec > 0.0
            {
                sum_base += devices[idx].base_weight as f64;
                sum_ewma += state.items_per_sec;
            }
        }
        let norm_rate = if sum_ewma > 0.0 {
            sum_base / sum_ewma
        } else {
            0.0
        };

        let mut weights_stack = [0_u64; INLINE_DEVICE_SLOTS];
        let mut weights_heap = Vec::new();
        let weights: &mut [u64] = if devices.len() <= INLINE_DEVICE_SLOTS {
            &mut weights_stack[..devices.len()]
        } else {
            weights_heap.resize(devices.len(), 0);
            &mut weights_heap
        };
        let mut any_nonzero = false;

        for &idx in participating {
            let desc = devices[idx];
            let pressure_factor = match desc.pressure {
                PressureLevel::Normal => 1.0,
                PressureLevel::Elevated => 0.75,
                PressureLevel::High => 0.35,
                PressureLevel::Critical => 0.0,
            };
            if pressure_factor == 0.0 {
                continue;
            }
            let mut factor = pressure_factor;
            if self.in_flight_count(idx) >= desc.max_in_flight {
                factor *= 0.25;
            }
            if prefer_low_power && desc.low_power {
                factor *= 2.0;
            }

            let weight = if let Some(state) = telemetry.get(&(idx, workload as u8)) {
                let shift = state.consecutive_failures.min(4);
                let penalty = 1.0 / f64::from(1_u32 << shift);
                if state.samples > 0
                    && state.items_per_sec.is_finite()
                    && state.items_per_sec > 0.0
                    && norm_rate > 0.0
                {
                    blend_ewma_weight(
                        desc.base_weight,
                        state.items_per_sec,
                        norm_rate,
                        factor * penalty,
                    )
                } else {
                    scale_weight(desc.base_weight, factor * penalty)
                }
            } else {
                scale_weight(desc.base_weight, factor)
            };
            if weight > 0 {
                weights[idx] = weight;
                any_nonzero = true;
            }
        }
        drop(telemetry);

        if !any_nonzero
            && let Some(idx) = eligible.iter().copied().min_by_key(|&i| {
                (
                    devices[i].pressure == PressureLevel::Critical,
                    devices[i].launch_overhead_rank,
                )
            })
        {
            weights[idx] = 1;
        }

        partition_range_into(total_items, weights, alignment.max(1), out);
    }

    /// Partition `0..total_items` across `devices` accounting for eligibility,
    /// launch overhead, memory pressure, low-power preference, EWMA throughput,
    /// and failure cooldown.
    #[must_use]
    pub fn plan_partition(
        &self,
        devices: &[DeviceDescriptor],
        workload: WorkloadClass,
        total_items: usize,
        alignment: usize,
        prefer_low_power: bool,
    ) -> Vec<WorkSlice> {
        let mut out = Vec::new();
        self.plan_partition_into(
            devices,
            workload,
            total_items,
            alignment,
            prefer_low_power,
            &mut out,
        );
        out
    }
}

fn scale_weight(base: u64, factor: f64) -> u64 {
    if !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    ((base as f64) * factor).round().max(1.0) as u64
}

fn blend_ewma_weight(base: u64, ewma: f64, norm_rate: f64, factor: f64) -> u64 {
    if !factor.is_finite() || factor <= 0.0 {
        return 0;
    }
    let blended = 0.5 * (base as f64) + 0.5 * (ewma * norm_rate);
    let scaled = (blended * factor).round();
    if !scaled.is_finite() || scaled <= 0.0 {
        return 1;
    }
    scaled.clamp(1.0, (u64::MAX / 2) as f64) as u64
}

#[cfg(test)]
fn partition_range(total_items: usize, weights: &[u64], alignment: usize) -> Vec<WorkSlice> {
    let mut out = Vec::new();
    partition_range_into(total_items, weights, alignment, &mut out);
    out
}

fn partition_range_into(
    total_items: usize,
    weights: &[u64],
    alignment: usize,
    out: &mut Vec<WorkSlice>,
) {
    out.clear();
    if total_items == 0 {
        return;
    }
    let mut active_stack = [(0usize, 0u128); INLINE_DEVICE_SLOTS];
    let mut active_heap = Vec::new();
    let active: &[(usize, u128)] = if weights.len() <= INLINE_DEVICE_SLOTS {
        let mut count = 0usize;
        for (idx, &w) in weights.iter().enumerate() {
            if w > 0 {
                active_stack[count] = (idx, u128::from(w));
                count += 1;
            }
        }
        &active_stack[..count]
    } else {
        active_heap.extend(
            weights
                .iter()
                .copied()
                .enumerate()
                .filter_map(|(idx, w)| (w > 0).then_some((idx, u128::from(w)))),
        );
        &active_heap
    };
    if active.is_empty() {
        return;
    }
    let best_device = || {
        active
            .iter()
            .copied()
            .reduce(|best, cur| if cur.1 > best.1 { cur } else { best })
            .unwrap_or(active[0])
            .0
    };
    if alignment > 1 && total_items <= alignment {
        out.push(WorkSlice {
            device_index: best_device(),
            start: 0,
            end: total_items,
        });
        return;
    }
    let total_weight: u128 = active.iter().map(|(_, w)| *w).sum();
    // Shift weights into <= 64 bits so `total * numer` fits in `u128`.
    let shift = (128 - total_weight.leading_zeros()).saturating_sub(64);
    let denom = (total_weight >> shift).max(1);
    let total = total_items as u128;
    out.reserve(active.len());
    let mut cursor = 0_usize;
    let mut cumulative = 0_u128;

    for (pos, &(device_index, weight)) in active.iter().enumerate() {
        cumulative += weight;
        if pos + 1 == active.len() {
            if cursor < total_items {
                let target = if cursor == 0 {
                    best_device()
                } else {
                    device_index
                };
                out.push(WorkSlice {
                    device_index: target,
                    start: cursor,
                    end: total_items,
                });
            }
            break;
        }
        let numer = (cumulative >> shift).min(denom);
        let raw = usize::try_from((total * numer) / denom).unwrap_or(total_items);
        let aligned = if alignment > 1 {
            (raw / alignment) * alignment
        } else {
            raw
        };
        let end = aligned.clamp(cursor, total_items);
        if end > cursor {
            out.push(WorkSlice {
                device_index,
                start: cursor,
                end,
            });
            cursor = end;
        }
        if cursor >= total_items {
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn device(weight: u64, overhead: u8, min_items: usize, low_power: bool) -> DeviceDescriptor {
        DeviceDescriptor {
            base_weight: weight,
            launch_overhead_rank: overhead,
            min_efficient_items: min_items,
            max_in_flight: 2,
            low_power,
            eligible: true,
            pressure: PressureLevel::Normal,
        }
    }

    #[test]
    fn permits_bound_concurrency_and_release_on_drop() {
        let reg = HeterogeneousRegulator::new();
        let p1 = reg.try_acquire_permit(0, 2).expect("first permit");
        let p2 = reg.try_acquire_permit(0, 2).expect("second permit");
        assert!(reg.try_acquire_permit(0, 2).is_none());
        p1.release();
        let p3 = reg.try_acquire_permit(0, 2).expect("reacquired permit");
        drop(p2);
        drop(p3);
        assert!(reg.try_acquire_permit(0, 2).is_some());
    }

    #[test]
    fn regulator_sheds_critical_devices_and_gates_tiny_work() {
        let reg = HeterogeneousRegulator::new();
        let mut devices = vec![
            device(200, 0, 1, true),
            device(1000, 2, 4096, false),
            device(450, 1, 1024, true),
        ];

        // Tiny job routes solely to CPU.
        let tiny = reg.plan_partition(&devices, WorkloadClass::GeneralCompute, 64, 16, false);
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny[0].device_index, 0);

        // Critical pressure sheds discrete GPU.
        devices[1].pressure = PressureLevel::Critical;
        let shed = reg.plan_partition(&devices, WorkloadClass::TensorContraction, 8192, 64, true);
        assert!(shed.iter().all(|s| s.device_index != 1));
        assert_eq!(shed.iter().map(|s| s.len()).sum::<usize>(), 8192);

        // Telemetry failure and recovery update without panicking.
        reg.record_telemetry(TelemetrySample {
            device_index: 2,
            workload: WorkloadClass::TensorContraction,
            items_processed: 0,
            elapsed_nanos: 0,
            failed: true,
        });
        reg.record_telemetry(TelemetrySample {
            device_index: 2,
            workload: WorkloadClass::TensorContraction,
            items_processed: 4096,
            elapsed_nanos: 1_000_000,
            failed: false,
        });
    }

    #[test]
    fn permits_reject_zero_cap_and_apply_backpressure() {
        let reg = HeterogeneousRegulator::new();
        assert!(reg.try_acquire_permit(0, 0).is_none());
        assert_eq!(reg.in_flight_count(0), 0);

        let devices = vec![device(1000, 1, 1, false), device(1000, 1, 1, false)];
        let baseline = reg.plan_partition(&devices, WorkloadClass::GeneralCompute, 1000, 1, false);
        assert_eq!(baseline[0].len(), 500);
        assert_eq!(baseline[1].len(), 500);

        let p1 = reg.try_acquire_permit(0, 2).expect("permit 1");
        let p2 = reg.try_acquire_permit(0, 2).expect("permit 2");
        assert_eq!(reg.in_flight_count(0), 2);
        let throttled = reg.plan_partition(&devices, WorkloadClass::GeneralCompute, 1000, 1, false);
        assert!(
            throttled[0].len() < throttled[1].len(),
            "saturated device should receive reduced share ({} vs {})",
            throttled[0].len(),
            throttled[1].len()
        );
        drop(p1);
        drop(p2);
        assert_eq!(reg.in_flight_count(0), 0);
    }

    #[test]
    fn high_throughput_ewma_preserves_normalized_ratios() {
        let reg = HeterogeneousRegulator::new();
        let devices = vec![device(1000, 1, 1, false), device(1000, 1, 1, false)];
        // 200M vs 50M items/sec (both far above the old 1M clamp).
        reg.record_telemetry(TelemetrySample {
            device_index: 0,
            workload: WorkloadClass::GeneralCompute,
            items_processed: 200_000,
            elapsed_nanos: 1_000_000,
            failed: false,
        });
        reg.record_telemetry(TelemetrySample {
            device_index: 1,
            workload: WorkloadClass::GeneralCompute,
            items_processed: 50_000,
            elapsed_nanos: 1_000_000,
            failed: false,
        });
        let slices = reg.plan_partition(&devices, WorkloadClass::GeneralCompute, 10_000, 1, false);
        assert_eq!(slices.len(), 2);
        // 50/50 blend of 1:1 base ([1000, 1000]) and 4:1 normalized EWMA
        // ([1600, 400]) yields [1300, 700] -> 6500 vs 3500.
        assert_eq!(slices[0].len(), 6500);
        assert_eq!(slices[1].len(), 3500);
    }

    #[test]
    fn huge_weights_do_not_overflow_partition_range() {
        let slices = partition_range(usize::MAX, &[u64::MAX, u64::MAX, u64::MAX], 1);
        assert_eq!(slices.len(), 3);
        assert_eq!(slices[0].start, 0);
        assert_eq!(slices[2].end, usize::MAX);
    }

    #[test]
    fn critical_pressure_low_threshold_sheds_to_healthy_device() {
        let reg = HeterogeneousRegulator::new();
        let mut cpu = device(100, 0, 1, false);
        cpu.pressure = PressureLevel::Critical;
        let gpu = device(1000, 2, 4096, false);
        let slices = reg.plan_partition(&[cpu, gpu], WorkloadClass::GeneralCompute, 512, 1, false);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].device_index, 1);
        assert_eq!(slices[0].len(), 512);
    }

    #[test]
    fn zero_max_in_flight_is_excluded_from_partition() {
        let reg = HeterogeneousRegulator::new();
        let mut capped = device(1000, 0, 1, false);
        capped.max_in_flight = 0;
        let healthy = device(1000, 1, 1, false);
        let slices = reg.plan_partition(
            &[capped, healthy],
            WorkloadClass::GeneralCompute,
            1000,
            1,
            false,
        );
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].device_index, 1);
        assert_eq!(slices[0].len(), 1000);
    }

    #[test]
    fn equal_to_alignment_routes_to_highest_weight_device() {
        let slices = partition_range(64, &[1000, 10], 64);
        assert_eq!(slices.len(), 1);
        assert_eq!(slices[0].device_index, 0);
        assert_eq!(slices[0].len(), 64);
    }

    #[test]
    fn ewma_normalization_excludes_shed_devices() {
        let reg = HeterogeneousRegulator::new();
        let cpu = device(200, 0, 1, false);
        let mut shed_dgpu = device(1000, 1, 1, false);
        shed_dgpu.pressure = PressureLevel::Critical;
        let igpu = device(400, 2, 1, false);
        reg.record_telemetry(TelemetrySample {
            device_index: 0,
            workload: WorkloadClass::GeneralCompute,
            items_processed: 10_000,
            elapsed_nanos: 1_000_000_000,
            failed: false,
        });
        reg.record_telemetry(TelemetrySample {
            device_index: 1,
            workload: WorkloadClass::GeneralCompute,
            items_processed: 10_000_000,
            elapsed_nanos: 1_000_000_000,
            failed: false,
        });
        reg.record_telemetry(TelemetrySample {
            device_index: 2,
            workload: WorkloadClass::GeneralCompute,
            items_processed: 100_000,
            elapsed_nanos: 1_000_000_000,
            failed: false,
        });
        let slices = reg.plan_partition(
            &[cpu, shed_dgpu, igpu],
            WorkloadClass::GeneralCompute,
            600,
            1,
            false,
        );
        assert_eq!(slices.len(), 2);
        // Participating norm_rate = 600 / 110_000 -> cpu ~127, igpu ~473.
        assert_eq!(slices[0].device_index, 0);
        assert_eq!(slices[0].len(), 127);
        assert_eq!(slices[1].device_index, 2);
        assert_eq!(slices[1].len(), 473);
    }

    #[test]
    fn overflow_device_permits_and_plan_partition_into_reuse() {
        let reg = HeterogeneousRegulator::new();
        // Exercise overflow permit map (device index >= 16).
        let p = reg.try_acquire_permit(20, 1).expect("overflow permit");
        assert_eq!(reg.in_flight_count(20), 1);
        assert!(reg.try_acquire_permit(20, 1).is_none());
        drop(p);
        assert_eq!(reg.in_flight_count(20), 0);

        let devices = vec![device(300, 0, 1, false), device(700, 1, 1, false)];
        let mut out = Vec::with_capacity(4);
        reg.plan_partition_into(
            &devices,
            WorkloadClass::GeneralCompute,
            1000,
            1,
            false,
            &mut out,
        );
        assert_eq!(
            out,
            reg.plan_partition(&devices, WorkloadClass::GeneralCompute, 1000, 1, false)
        );
    }
}
