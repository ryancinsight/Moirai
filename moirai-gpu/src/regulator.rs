//! Closed-loop heterogeneous dispatch regulation and queue-permit accounting.
//!
//! Combines static device descriptors, memory-pressure shedding, launch-overhead
//! gating, low-power preference boosting, EWMA throughput feedback, failure
//! cooldown, and atomic per-device in-flight permits without depending on any
//! concrete accelerator backend crate (ADR 0041).

use moirai_utils::{CacheAligned, DESTRUCTIVE_INTERFERENCE_SIZE};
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

const fn workload_code(workload: WorkloadClass) -> u8 {
    match workload {
        WorkloadClass::GeneralCompute => 0,
        WorkloadClass::DenseLinearAlgebra => 1,
        WorkloadClass::TensorContraction => 2,
        WorkloadClass::QuantizedInference => 3,
        WorkloadClass::SparseLinearAlgebra => 4,
        WorkloadClass::SpectralFft => 5,
        WorkloadClass::StencilPde => 6,
        WorkloadClass::GraphExecutable => 7,
    }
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

/// Zero-cost policy hook customizing weight adjustments during
/// [`HeterogeneousRegulator::plan_partition_with_policy_into`].
pub trait DispatchPolicy {
    /// Whether saturated devices (`in_flight >= max_in_flight`) receive the
    /// `0.25x` backpressure multiplier.
    fn apply_in_flight_backpressure(&self) -> bool {
        true
    }

    /// Per-device weight multiplier applied after pressure, backpressure, and
    /// low-power preference adjustments. Returning `<= 0.0` or a non-finite
    /// value excludes the device from the current partition pass.
    fn device_weight_multiplier(
        &self,
        _device_index: usize,
        _desc: &DeviceDescriptor,
        _prefer_low_power: bool,
        _has_efficient: bool,
        _min_overhead_rank: Option<u8>,
    ) -> f64 {
        1.0
    }

    /// Floor applied to every participating device's computed integer weight.
    fn min_participating_weight(&self) -> u64 {
        0
    }
}

/// Default zero-sized [`DispatchPolicy`] preserving baseline regulator scoring.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DefaultDispatchPolicy;

impl DispatchPolicy for DefaultDispatchPolicy {}

/// Configurable [`DispatchPolicy`] supporting latency sensitivity, low-power
/// discrete GPU penalization, and preferred-precision boosting for external
/// routers such as `hephaestus-core`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptivePolicy<'a> {
    /// Whether launch latency takes priority over peak batch throughput.
    pub latency_sensitive: bool,
    /// Multiplier applied to non-low-power discrete devices when
    /// `prefer_low_power` is requested.
    pub low_power_discrete_factor: f64,
    /// Per-device flags marking devices whose preferred precision covers the
    /// workload's required precision.
    pub preferred_precision_devices: &'a [bool],
    /// Multiplier applied to devices flagged in `preferred_precision_devices`.
    pub precision_boost: f64,
    /// Per-device flags marking discrete accelerators subject to
    /// `low_power_discrete_factor`.
    pub discrete_devices: &'a [bool],
    /// Whether saturated in-flight queues apply `0.25x` backpressure.
    pub apply_in_flight_backpressure: bool,
}

impl AdaptivePolicy<'_> {
    /// Construct an [`AdaptivePolicy`] with standard Hephaestus defaults.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            latency_sensitive: false,
            low_power_discrete_factor: 0.5,
            preferred_precision_devices: &[],
            precision_boost: 1.25,
            discrete_devices: &[],
            apply_in_flight_backpressure: true,
        }
    }
}

impl Default for AdaptivePolicy<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl DispatchPolicy for AdaptivePolicy<'_> {
    fn apply_in_flight_backpressure(&self) -> bool {
        self.apply_in_flight_backpressure
    }

    fn device_weight_multiplier(
        &self,
        device_index: usize,
        desc: &DeviceDescriptor,
        prefer_low_power: bool,
        has_efficient: bool,
        min_overhead_rank: Option<u8>,
    ) -> f64 {
        let mut mult = 1.0_f64;
        if self.latency_sensitive
            && let Some(best) = min_overhead_rank
            && desc.launch_overhead_rank > best
        {
            if !has_efficient {
                return 0.0;
            }
            let delta = desc.launch_overhead_rank.saturating_sub(best);
            mult /= 1.0 + f64::from(delta);
        }
        if prefer_low_power
            && !desc.low_power
            && self
                .discrete_devices
                .get(device_index)
                .copied()
                .unwrap_or(false)
        {
            mult *= self.low_power_discrete_factor;
        }
        if self
            .preferred_precision_devices
            .get(device_index)
            .copied()
            .unwrap_or(false)
        {
            mult *= self.precision_boost;
        }
        mult
    }

    fn min_participating_weight(&self) -> u64 {
        1
    }
}

const INLINE_DEVICE_SLOTS: usize = 16;

const _: () =
    assert!(core::mem::align_of::<CacheAligned<AtomicUsize>>() == DESTRUCTIVE_INTERFERENCE_SIZE);
const _: () = assert!(core::mem::size_of::<DefaultDispatchPolicy>() == 0);

/// Owned RAII permit bounding concurrent in-flight dispatches to one device.
#[derive(Debug)]
pub struct InFlightPermit {
    counter: Arc<CacheAligned<AtomicUsize>>,
    released: bool,
}

impl InFlightPermit {
    /// Explicitly release the permit before scope exit.
    pub fn release(mut self) {
        if !self.released {
            self.released = true;
            self.counter.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for InFlightPermit {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.counter.0.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

#[derive(Debug)]
enum BorrowedPermitBacking<'a> {
    Inline(&'a AtomicUsize),
    Overflow(Arc<CacheAligned<AtomicUsize>>),
}

impl BorrowedPermitBacking<'_> {
    #[inline]
    fn counter(&self) -> &AtomicUsize {
        match self {
            Self::Inline(counter) => counter,
            Self::Overflow(counter) => &counter.0,
        }
    }
}

/// Borrowed RAII permit bounding concurrent in-flight dispatches to one device
/// without `Arc` reference-count traffic on inline device slots (`< 16`).
#[derive(Debug)]
pub struct BorrowedInFlightPermit<'a> {
    backing: BorrowedPermitBacking<'a>,
    released: bool,
}

impl BorrowedInFlightPermit<'_> {
    /// Explicitly release the permit before scope exit.
    pub fn release(mut self) {
        if !self.released {
            self.released = true;
            self.backing.counter().fetch_sub(1, Ordering::AcqRel);
        }
    }
}

impl Drop for BorrowedInFlightPermit<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.released = true;
            self.backing.counter().fetch_sub(1, Ordering::AcqRel);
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
    inline_in_flight: [Arc<CacheAligned<AtomicUsize>>; INLINE_DEVICE_SLOTS],
    in_flight: RwLock<BTreeMap<usize, Arc<CacheAligned<AtomicUsize>>>>,
}

impl Default for HeterogeneousRegulator {
    fn default() -> Self {
        Self {
            telemetry: RwLock::new(BTreeMap::new()),
            inline_in_flight: std::array::from_fn(|_| Arc::new(CacheAligned(AtomicUsize::new(0)))),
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

    fn overflow_counter(&self, device_index: usize) -> Arc<CacheAligned<AtomicUsize>> {
        {
            let read = self
                .in_flight
                .read()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(counter) = read.get(&device_index) {
                return Arc::clone(counter);
            }
        }
        let mut write = self
            .in_flight
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Arc::clone(
            write
                .entry(device_index)
                .or_insert_with(|| Arc::new(CacheAligned(AtomicUsize::new(0)))),
        )
    }

    /// Attempt to acquire an owned in-flight dispatch permit for `device_index`
    /// bounded by `max_in_flight`.
    ///
    /// Returns `None` when `max_in_flight == 0` or the device is already at
    /// capacity. For inline device slots (`< 16`), `Arc::clone` runs only after
    /// the permit CAS succeeds.
    #[must_use]
    pub fn try_acquire_permit(
        &self,
        device_index: usize,
        max_in_flight: usize,
    ) -> Option<InFlightPermit> {
        if max_in_flight == 0 {
            return None;
        }
        if device_index < INLINE_DEVICE_SLOTS {
            let slot = &self.inline_in_flight[device_index];
            slot.0
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    (cur < max_in_flight).then_some(cur + 1)
                })
                .ok()?;
            return Some(InFlightPermit {
                counter: Arc::clone(slot),
                released: false,
            });
        }

        let counter = self.overflow_counter(device_index);
        counter
            .0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur < max_in_flight).then_some(cur + 1)
            })
            .ok()?;
        Some(InFlightPermit {
            counter,
            released: false,
        })
    }

    /// Attempt to acquire a borrowed in-flight dispatch permit for
    /// `device_index` bounded by `max_in_flight`.
    ///
    /// Inline device slots (`< 16`) avoid all `Arc` reference-count traffic.
    /// Returns `None` when `max_in_flight == 0` or the device is already at
    /// capacity.
    #[must_use]
    pub fn try_acquire_permit_borrowed(
        &self,
        device_index: usize,
        max_in_flight: usize,
    ) -> Option<BorrowedInFlightPermit<'_>> {
        if max_in_flight == 0 {
            return None;
        }
        if device_index < INLINE_DEVICE_SLOTS {
            let counter = &self.inline_in_flight[device_index].0;
            counter
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                    (cur < max_in_flight).then_some(cur + 1)
                })
                .ok()?;
            return Some(BorrowedInFlightPermit {
                backing: BorrowedPermitBacking::Inline(counter),
                released: false,
            });
        }

        let counter = self.overflow_counter(device_index);
        counter
            .0
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |cur| {
                (cur < max_in_flight).then_some(cur + 1)
            })
            .ok()?;
        Some(BorrowedInFlightPermit {
            backing: BorrowedPermitBacking::Overflow(counter),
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
            .map_or(0, |counter| counter.0.load(Ordering::Acquire))
    }

    /// Return the combined EWMA throughput and failure-cooldown multiplier
    /// for `(device_index, workload)` so external routers can share live
    /// telemetry state without duplication.
    ///
    /// Returns `1.0` when no telemetry exists for the pair. Failure cooldown
    /// halves the multiplier per consecutive failure down to `1 / 16`.
    #[must_use]
    pub fn effective_weight_multiplier(&self, device_index: usize, workload: WorkloadClass) -> f64 {
        let code = workload_code(workload);
        let guard = self
            .telemetry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(state) = guard.get(&(device_index, code)) else {
            return 1.0;
        };
        let shift = state.consecutive_failures.min(4);
        let penalty = 1.0 / f64::from(1_u32 << shift);
        if state.samples == 0 || !state.items_per_sec.is_finite() || state.items_per_sec <= 0.0 {
            return penalty;
        }
        let mut sum = 0.0_f64;
        let mut count = 0_u32;
        for (&(_, entry_code), entry) in guard.iter() {
            if entry_code == code
                && entry.samples > 0
                && entry.items_per_sec.is_finite()
                && entry.items_per_sec > 0.0
            {
                sum += entry.items_per_sec;
                count = count.saturating_add(1);
            }
        }
        if count == 0 || sum <= 0.0 {
            return penalty;
        }
        let mean = sum / f64::from(count);
        let ratio = (state.items_per_sec / mean).clamp(0.25, 4.0);
        (0.5 + 0.5 * ratio) * penalty
    }

    /// Record a shard execution telemetry sample for adaptive re-weighting.
    pub fn record_telemetry(&self, sample: TelemetrySample) {
        let mut map = self
            .telemetry
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map
            .entry((sample.device_index, workload_code(sample.workload)))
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
    /// using a monomorphized [`DispatchPolicy`], clearing `out` first and
    /// avoiding intermediate heap allocations when `devices.len() <= 16`.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_partition_with_policy_into<P: DispatchPolicy>(
        &self,
        devices: &[DeviceDescriptor],
        workload: WorkloadClass,
        total_items: usize,
        alignment: usize,
        prefer_low_power: bool,
        policy: &P,
        out: &mut Vec<WorkSlice>,
    ) {
        out.clear();
        if total_items == 0 || devices.is_empty() {
            return;
        }
        let code = workload_code(workload);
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
        let min_overhead_rank = participating
            .iter()
            .map(|&i| devices[i].launch_overhead_rank)
            .min();

        let telemetry = self
            .telemetry
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

        let mut sum_base = 0.0_f64;
        let mut sum_ewma = 0.0_f64;
        for &idx in participating {
            if let Some(state) = telemetry.get(&(idx, code))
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
            if policy.apply_in_flight_backpressure()
                && self.in_flight_count(idx) >= desc.max_in_flight
            {
                factor *= 0.25;
            }
            if prefer_low_power && desc.low_power {
                factor *= 2.0;
            }
            let policy_mult = policy.device_weight_multiplier(
                idx,
                &desc,
                prefer_low_power,
                has_efficient,
                min_overhead_rank,
            );
            if !policy_mult.is_finite() || policy_mult <= 0.0 {
                continue;
            }
            factor *= policy_mult;

            let weight = if let Some(state) = telemetry.get(&(idx, code)) {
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
            }
            .max(policy.min_participating_weight());
            if weight > 0 {
                weights[idx] = weight;
                any_nonzero = true;
            }
        }
        drop(telemetry);

        if !any_nonzero
            && let Some(idx) = eligible
                .iter()
                .copied()
                .min_by_key(|&i| (devices[i].pressure, devices[i].launch_overhead_rank))
        {
            weights[idx] = 1;
        }

        partition_range_into(total_items, weights, alignment.max(1), out);
    }

    /// Partition `0..total_items` across `devices` using a monomorphized
    /// [`DispatchPolicy`].
    #[must_use]
    pub fn plan_partition_with_policy<P: DispatchPolicy>(
        &self,
        devices: &[DeviceDescriptor],
        workload: WorkloadClass,
        total_items: usize,
        alignment: usize,
        prefer_low_power: bool,
        policy: &P,
    ) -> Vec<WorkSlice> {
        let mut out = Vec::new();
        self.plan_partition_with_policy_into(
            devices,
            workload,
            total_items,
            alignment,
            prefer_low_power,
            policy,
            &mut out,
        );
        out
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
        self.plan_partition_with_policy_into(
            devices,
            workload,
            total_items,
            alignment,
            prefer_low_power,
            &DefaultDispatchPolicy,
            out,
        );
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
mod tests;
