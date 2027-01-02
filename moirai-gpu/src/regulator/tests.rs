use super::*;
use std::sync::atomic::AtomicUsize;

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
fn cache_aligned_permit_counter_matches_destructive_interference_size() {
    assert_eq!(
        core::mem::align_of::<CacheAligned<AtomicUsize>>(),
        DESTRUCTIVE_INTERFERENCE_SIZE
    );
    assert_eq!(core::mem::size_of::<DefaultDispatchPolicy>(), 0);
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
fn borrowed_permits_cover_inline_and_overflow_slots() {
    let reg = HeterogeneousRegulator::new();
    assert!(reg.try_acquire_permit_borrowed(0, 0).is_none());

    let p1 = reg
        .try_acquire_permit_borrowed(1, 2)
        .expect("inline borrowed 1");
    let p2 = reg
        .try_acquire_permit_borrowed(1, 2)
        .expect("inline borrowed 2");
    assert_eq!(reg.in_flight_count(1), 2);
    assert!(reg.try_acquire_permit_borrowed(1, 2).is_none());
    p1.release();
    assert_eq!(reg.in_flight_count(1), 1);
    drop(p2);
    assert_eq!(reg.in_flight_count(1), 0);

    let o1 = reg
        .try_acquire_permit_borrowed(19, 1)
        .expect("overflow borrowed");
    assert_eq!(reg.in_flight_count(19), 1);
    assert!(reg.try_acquire_permit_borrowed(19, 1).is_none());
    o1.release();
    assert_eq!(reg.in_flight_count(19), 0);
}

#[test]
fn concurrent_permits_across_distinct_devices_respect_bounds() {
    let reg = Arc::new(HeterogeneousRegulator::new());
    let max_per_device = 3usize;
    let peak: [AtomicUsize; 4] = std::array::from_fn(|_| AtomicUsize::new(0));

    std::thread::scope(|scope| {
        for (dev, peak_ref) in peak.iter().enumerate() {
            let reg = Arc::clone(&reg);
            for tid in 0..4 {
                let reg = Arc::clone(&reg);
                scope.spawn(move || {
                    for iter in 0..200 {
                        if (tid + iter) % 2 == 0 {
                            if let Some(permit) = reg.try_acquire_permit(dev, max_per_device) {
                                let cur = reg.in_flight_count(dev);
                                assert!(cur <= max_per_device);
                                peak_ref.fetch_max(cur, Ordering::Relaxed);
                                std::thread::yield_now();
                                if iter % 3 == 0 {
                                    permit.release();
                                }
                            }
                        } else if let Some(permit) =
                            reg.try_acquire_permit_borrowed(dev, max_per_device)
                        {
                            let cur = reg.in_flight_count(dev);
                            assert!(cur <= max_per_device);
                            peak_ref.fetch_max(cur, Ordering::Relaxed);
                            std::thread::yield_now();
                            if iter % 3 == 0 {
                                permit.release();
                            }
                        }
                    }
                });
            }
        }
    });

    for (dev, p) in peak.iter().enumerate() {
        assert_eq!(reg.in_flight_count(dev), 0);
        assert!(p.load(Ordering::Relaxed) >= 1);
    }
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
fn adaptive_policy_matches_hephaestus_weight_adjustments() {
    let reg = HeterogeneousRegulator::new();
    // Device 0: low-power CPU/iGPU (overhead 0). Device 1: discrete GPU (overhead 2).
    let devices = vec![device(1000, 0, 1, true), device(1000, 2, 1, false)];
    let discrete = [false, true];
    let preferred = [false, true];

    // Saturated in-flight backpressure can be toggled via AdaptivePolicy.
    let p1 = reg.try_acquire_permit_borrowed(0, 2).expect("p1");
    let p2 = reg.try_acquire_permit_borrowed(0, 2).expect("p2");
    let no_bp = AdaptivePolicy {
        apply_in_flight_backpressure: false,
        ..AdaptivePolicy::new()
    };
    let even = reg.plan_partition_with_policy(
        &devices,
        WorkloadClass::GeneralCompute,
        1000,
        1,
        false,
        &no_bp,
    );
    assert_eq!(even[0].len(), 500);
    assert_eq!(even[1].len(), 500);

    let with_bp = AdaptivePolicy::new();
    let throttled = reg.plan_partition_with_policy(
        &devices,
        WorkloadClass::GeneralCompute,
        1000,
        1,
        false,
        &with_bp,
    );
    assert_eq!(throttled[0].len(), 200);
    assert_eq!(throttled[1].len(), 800);
    drop(p1);
    drop(p2);

    // prefer_low_power: low-power gets 2.0x (2000), discrete gets 0.5x (500) -> 4:1 (800 vs 200).
    let low_power_policy = AdaptivePolicy {
        discrete_devices: &discrete,
        ..AdaptivePolicy::new()
    };
    let lp = reg.plan_partition_with_policy(
        &devices,
        WorkloadClass::GeneralCompute,
        1000,
        1,
        true,
        &low_power_policy,
    );
    assert_eq!(lp[0].len(), 800);
    assert_eq!(lp[1].len(), 200);

    // preferred_precision_devices: device 1 gets 1.25x (1250 vs 1000 -> 444 vs 556).
    let prec_policy = AdaptivePolicy {
        preferred_precision_devices: &preferred,
        ..AdaptivePolicy::new()
    };
    let prec = reg.plan_partition_with_policy(
        &devices,
        WorkloadClass::GeneralCompute,
        1000,
        1,
        false,
        &prec_policy,
    );
    assert_eq!(prec[0].len(), 444);
    assert_eq!(prec[1].len(), 556);

    // latency_sensitive with has_efficient == true: delta = 2 -> divide by (1 + 2) = 3 -> 1000 vs 333 -> 750 vs 250.
    let latency_policy = AdaptivePolicy {
        latency_sensitive: true,
        ..AdaptivePolicy::new()
    };
    let lat = reg.plan_partition_with_policy(
        &devices,
        WorkloadClass::GeneralCompute,
        1000,
        1,
        false,
        &latency_policy,
    );
    assert_eq!(lat[0].len(), 750);
    assert_eq!(lat[1].len(), 250);

    // latency_sensitive with has_efficient == false: high-overhead device is excluded (returns 0.0).
    let big_min = vec![device(1000, 0, 5000, true), device(1000, 2, 5000, false)];
    let lat_fallback = reg.plan_partition_with_policy(
        &big_min,
        WorkloadClass::GeneralCompute,
        1000,
        1,
        false,
        &latency_policy,
    );
    assert_eq!(lat_fallback.len(), 1);
    assert_eq!(lat_fallback[0].device_index, 0);
    assert_eq!(lat_fallback[0].len(), 1000);
}

#[test]
fn effective_weight_multiplier_tracks_ewma_clamp_and_failure_cooldown() {
    let reg = HeterogeneousRegulator::new();
    assert!(
        (reg.effective_weight_multiplier(0, WorkloadClass::GeneralCompute) - 1.0).abs() < 1e-12
    );

    // Device 0: 100 items/s; device 1: 1000 items/s -> mean = 550.
    // Device 0 ratio = 100/550 = 0.1818 -> clamped to 0.25 -> 0.5 + 0.125 = 0.625.
    reg.record_telemetry(TelemetrySample {
        device_index: 0,
        workload: WorkloadClass::GeneralCompute,
        items_processed: 100,
        elapsed_nanos: 1_000_000_000,
        failed: false,
    });
    reg.record_telemetry(TelemetrySample {
        device_index: 1,
        workload: WorkloadClass::GeneralCompute,
        items_processed: 1000,
        elapsed_nanos: 1_000_000_000,
        failed: false,
    });
    let m0 = reg.effective_weight_multiplier(0, WorkloadClass::GeneralCompute);
    assert!((m0 - 0.625).abs() < 1e-9, "got {m0}");

    // Push mean up with extreme device 2 to trigger 4.0 upper clamp check on device 2.
    reg.record_telemetry(TelemetrySample {
        device_index: 2,
        workload: WorkloadClass::GeneralCompute,
        items_processed: 100_000,
        elapsed_nanos: 1_000_000_000,
        failed: false,
    });
    // Record many slow devices so device 2 ratio exceeds 4.0.
    for dev in 3..12 {
        reg.record_telemetry(TelemetrySample {
            device_index: dev,
            workload: WorkloadClass::GeneralCompute,
            items_processed: 10,
            elapsed_nanos: 1_000_000_000,
            failed: false,
        });
    }
    let m2 = reg.effective_weight_multiplier(2, WorkloadClass::GeneralCompute);
    assert!((m2 - 2.5).abs() < 1e-9, "expected clamped 2.5, got {m2}");

    // Failure cooldown halves down to 1/16 and saturates there.
    let reg_fail = HeterogeneousRegulator::new();
    for expected in [0.5, 0.25, 0.125, 0.0625, 0.0625] {
        reg_fail.record_telemetry(TelemetrySample {
            device_index: 0,
            workload: WorkloadClass::TensorContraction,
            items_processed: 0,
            elapsed_nanos: 0,
            failed: true,
        });
        let m = reg_fail.effective_weight_multiplier(0, WorkloadClass::TensorContraction);
        assert!((m - expected).abs() < 1e-12, "expected {expected}, got {m}");
    }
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
