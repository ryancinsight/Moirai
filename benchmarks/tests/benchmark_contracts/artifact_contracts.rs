#[test]
fn current_performance_artifacts_do_not_report_non_executable_estimates() {
    for relative in [
        "../docs/performance_results.md",
        "../CHANGELOG.md",
        "benches/industry_comparison.rs",
        "benches/thread_schedule_comparison.rs",
        "benches/public_result_handle_comparison.rs",
        "benches/transport_archive_comparison.rs",
        "benches/channel_matrix.rs",
        "benches/example_pattern_comparison.rs",
        "benches/iterator_adapter_comparison.rs",
        "benches/parallel_iterator_regression.rs",
        "benches/process_server_scheduler_routing.rs",
        "benches/async_iterator_comparison.rs",
        "benches/sorting_comparison.rs",
        "benches/async_fs_comparison.rs",
        "benches/async_udp_comparison.rs",
        "benches/async_tcp_comparison.rs",
        "benches/async_tcp_backpressure_comparison.rs",
        "benches/async_tcp_readiness_comparison.rs",
        "benches/async_tcp_cancel_safety_comparison.rs",
        "benches/async_io_compat_comparison.rs",
    ] {
        let content = read_benchmark(relative);
        let lowered = content.to_lowercase();
        let stale_estimate_label = ["simu", "lated"].concat();
        let stale_estimate_noun = ["simu", "lation"].concat();
        assert!(
            !lowered.contains(&stale_estimate_label) && !lowered.contains(&stale_estimate_noun),
            "{relative} must not contain non-executable benchmark claims"
        );
    }
}

#[test]
fn competitive_comparison_benchmarks_exclude_non_equivalent_diagnostic_rows() {
    let industry = read_benchmark("benches/industry_comparison.rs");
    let scheduler = read_benchmark("benches/thread_schedule_comparison.rs");

    for prohibited in [
        concat!("BenchmarkId::new(\"moirai_", "sync\""),
        concat!("bench_function(\"moirai_", "sync\""),
        concat!("BenchmarkId::new(\"moirai_", "indexed\","),
        concat!("bench_function(\"moirai_", "indexed\""),
        concat!("moirai_", "async_ready"),
        concat!("industry_", "cpu_fanout"),
        "std_thread",
    ] {
        assert!(
            !industry.contains(prohibited),
            "industry comparison must not include non-equivalent diagnostic row {prohibited}"
        );
        assert!(
            !scheduler.contains(prohibited),
            "scheduler comparison must not include non-equivalent diagnostic row {prohibited}"
        );
    }
}

#[test]
fn competitive_benchmarks_keep_value_assertions() {
    let industry = read_benchmark("benches/industry_comparison.rs");
    let scheduler = read_benchmark("benches/thread_schedule_comparison.rs");
    let channel = read_benchmark("benches/channel_matrix.rs");

    for required in [
        "verify_ready_sum",
        "verify_cpu_work_sum",
        "rayon_into_par_iter",
        "tokio_spawn",
        "moirai_scope",
        "moirai_indexed_reduce",
    ] {
        assert!(
            industry.contains(required),
            "industry comparison must contain {required}"
        );
    }

    assert!(
        scheduler.contains("verify_ready_sum")
            && scheduler.contains("moirai_scope")
            && scheduler.contains("indexed_reduce_schedule")
            && scheduler.contains("mixed_unified_schedule")
            && scheduler.contains("verify_mixed_sum")
            && scheduler.contains("moirai_unified_mixed")
            && scheduler.contains("tokio_rayon_mixed")
            && scheduler.contains("real_application_mixed_workload")
            && scheduler.contains("verify_real_app_sum")
            && scheduler.contains("expected_real_app_sum")
            && scheduler.contains("moirai_real_app_pipeline")
            && scheduler.contains("tokio_rayon_real_app_pipeline")
            && scheduler.contains("spsc::<usize>(capacity)")
            && scheduler.contains("tokio::sync::mpsc::channel::<usize>(capacity)")
            && scheduler.contains("standalone_deque_reclaim_policy")
            && scheduler.contains("moirai_deferred_reclaim")
            && scheduler.contains("moirai_shared_epoch_reclaim")
            && scheduler.contains("moirai_deque_deferred_reclaim_sum")
            && scheduler.contains("moirai_deque_shared_epoch_reclaim_sum"),
        "scheduler comparison must retain value assertions for scoped, indexed, mixed unified, real-app mixed, channel, and deque reclaim work"
    );

    assert!(
        channel.contains("verify_sum")
            && channel.contains("bounded_channel_matrix")
            && channel.contains("tokio_mpsc")
            && channel.contains("moirai_mpmc")
            && channel.contains("mpsc::channel::<usize>(capacity)")
            && channel.contains("mpmc::<usize>(capacity)"),
        "channel comparison must retain value assertions and bounded Tokio/Moirai channel paths"
    );
}

#[test]
fn dispatch_floor_instrument_pins_work_and_values() {
    let source = read_benchmark("benches/thread_schedule_comparison/dispatch_floor.rs");

    for required in [
        "WORKER_THREADS: usize = 4",
        "PRIMITIVE_COUNTS",
        "CROSSOVER_COUNTS",
        "for_each_indexed",
        "map_reduce_indexed",
        "one_multiply",
        "square_root_plus_log_one_plus",
        "chained_fused_multiply_add",
        "black_box(index)",
        "assert_reduction_matches",
        "visits.load(Ordering::Relaxed) == 1",
    ] {
        assert!(
            source.contains(required),
            "dispatch-floor instrument must retain {required}"
        );
    }
}

#[test]
fn criterion_benchmarks_are_executable_and_bounded() {
    let manifest = read_benchmark("Cargo.toml");

    for name in [
        "industry_comparison",
        "thread_schedule_comparison",
        "performance_benchmarks",
        "moirai_benchmarks",
        "public_result_handle_comparison",
        "example_pattern_comparison",
        "channel_matrix",
        "transport_archive_comparison",
        "result_handle_diagnostics",
        "iterator_adapter_comparison",
        "parallel_iterator_regression",
        "process_server_scheduler_routing",
        "async_iterator_comparison",
        "sorting_comparison",
        "async_fs_comparison",
        "async_udp_comparison",
        "async_tcp_comparison",
        "async_tcp_backpressure_comparison",
        "async_tcp_readiness_comparison",
        "async_tcp_cancel_safety_comparison",
        "async_io_compat_comparison",
    ] {
        let section = format!("name = \"{name}\"");
        assert!(
            manifest.contains(&section),
            "benchmark manifest must include {name}"
        );
    }

    let harness_false_count = manifest.matches("harness = false").count();
    assert!(
        harness_false_count >= 5,
        "criterion benchmark targets must disable the default bench harness"
    );

    for relative in [
        "benches/industry_comparison.rs",
        "benches/thread_schedule_comparison.rs",
        "benches/performance_benchmarks.rs",
        "benches/moirai_benchmarks.rs",
        "benches/public_result_handle_comparison.rs",
        "benches/example_pattern_comparison.rs",
        "benches/channel_matrix.rs",
        "benches/transport_archive_comparison.rs",
        "benches/result_handle_diagnostics.rs",
        "benches/iterator_adapter_comparison.rs",
        "benches/parallel_iterator_regression.rs",
        "benches/process_server_scheduler_routing.rs",
        "benches/async_iterator_comparison.rs",
        "benches/sorting_comparison.rs",
        "benches/async_fs_comparison.rs",
        "benches/async_udp_comparison.rs",
        "benches/async_tcp_comparison.rs",
        "benches/async_tcp_backpressure_comparison.rs",
        "benches/async_tcp_readiness_comparison.rs",
        "benches/async_tcp_cancel_safety_comparison.rs",
        "benches/async_io_compat_comparison.rs",
    ] {
        let source = read_benchmark(relative);
        assert!(
            source.contains("time_model::criterion()"),
            "{relative} must take its Criterion sampling and measurement windows from the shared time model"
        );
    }

    let time_model = read_benchmark("benches/common/time_model.rs");
    for required in ["sample_size", "measurement_time", "warm_up_time", "without_plots"] {
        assert!(
            time_model.contains(required),
            "the shared time model must bound sampling and disable plots: missing {required}"
        );
    }
}

#[test]
fn result_handle_diagnostics_requires_registry_diagnostics() {
    let manifest = read_benchmark("Cargo.toml");
    let target = concat!(
        "[[bench]]\n",
        "name = \"result_handle_diagnostics\"\n",
        "harness = false\n",
        "required-features = [\"registry-diagnostics\"]",
    );

    assert!(
        manifest.contains(target),
        "result_handle_diagnostics must require its registry diagnostic API"
    );
}

#[test]
fn version_artifacts_are_synchronized_for_current_target() {
    let manifest = read_benchmark("../Cargo.toml");
    let checklist = read_benchmark("../docs/checklist.md");
    let changelog = read_benchmark("../CHANGELOG.md");

    // The contract is that these artifacts agree, not that they say any
    // particular number. Pinning last release's literal made the *next*
    // release fail this test rather than the desynchronization it exists to
    // catch: 0.5.0 -> 0.6.0 moved the manifests, and this reported "must
    // retain ... 0.5.0" instead of naming the artifacts left behind.
    let workspace_version = manifest
        .split("[workspace.package]")
        .nth(1)
        .and_then(|section| section.lines().find(|line| line.starts_with("version = ")))
        .and_then(|line| line.split('"').nth(1))
        .expect("workspace manifest must declare [workspace.package] version")
        .to_string();

    // Members may carry their own patch versions (core 0.12.1 under a 0.12.0
    // workspace), so a path requirement agrees when it accepts the member's
    // version and stays in the workspace's compatible series: a workspace move
    // to 0.13 that leaves a `0.12` requirement behind still fails here, and so
    // does a requirement newer than the member it names.
    let workspace_series = caret_series(&workspace_version);
    for crate_name in ["moirai-core", "moirai-executor", "moirai-iter"] {
        let prefix = format!("{crate_name} = {{ path = \"{crate_name}\", version = \"");
        let requirement = manifest
            .lines()
            .find_map(|line| line.strip_prefix(prefix.as_str()))
            .and_then(|rest| rest.split('"').next())
            .unwrap_or_else(|| panic!("workspace must declare {prefix}<version>\" }}"));
        let member_manifest = read_benchmark(&format!("../{crate_name}/Cargo.toml"));
        let member_version = member_manifest
            .lines()
            .find_map(|line| line.strip_prefix("version = \""))
            .and_then(|rest| rest.split('"').next())
            .map_or_else(|| workspace_version.clone(), str::to_string);
        assert_eq!(
            caret_series(requirement),
            workspace_series,
            "{crate_name} path requirement {requirement} must stay in the workspace's \
             {workspace_version} compatible series"
        );
        assert_eq!(
            caret_series(&member_version),
            workspace_series,
            "{crate_name} {member_version} must stay in the workspace's \
             {workspace_version} compatible series"
        );
        assert!(
            semver_accepts(requirement, &member_version),
            "{crate_name} path requirement {requirement} must accept its member version {member_version}"
        );
    }

    let expected_checklist = format!("**Target Version**: {workspace_version}");
    assert!(
        checklist.contains(&expected_checklist),
        "checklist target version must match the workspace version {workspace_version}"
    );
    let expected_section = format!("## [{workspace_version}]");
    assert!(
        changelog.contains(&expected_section),
        "changelog must carry a {expected_section} section for the released workspace version"
    );
}

#[test]
fn result_handle_diagnostics_separates_slot_and_scheduler_costs() {
    let source = read_result_handle_diagnostics();

    for required in [
        "direct_ready_result_slot",
        "direct_send_then_join_result_slot",
        "direct_cross_thread_result_slot",
        "direct_result_slot_ready_take",
        "direct_result_slot_spin_miss",
        "direct_result_slot_register_waiter",
        "direct_result_slot_complete_waiting",
        "direct_oversized_capture_read_one",
        "direct_oversized_captured_sum",
        "direct_boxed_oversized_capture_allocate_drop",
        "direct_boxed_oversized_capture_execute",
        "moirai_spawn_join_ready",
        "moirai_peer_spawn_join_ready",
        "moirai_spawn_join_captured_ready",
        "moirai_spawn_join_oversized_captured_ready",
        "moirai_peer_spawn_join_oversized_captured_ready",
        "moirai_spawn_join_oversized_capture_read_one",
        "moirai_spawn_blocking_ready",
        "moirai_spawn_blocking_oversized_captured_ready",
        "moirai_spawn_async_ready",
        "moirai_spawn_async_wake_once",
        "direct_async_idle_to_queued_state_claim",
        "direct_async_polling_to_notified_state_claim",
        "direct_async_notified_to_polling_state_claim",
        "direct_async_polling_to_idle_state_release",
        "direct_async_waker_from_arc",
        "direct_async_wake_by_ref_polling_notification",
        "direct_async_completed_state_store",
        "direct_async_future_present_drop_flag",
        "direct_async_lifecycle_complete",
        "direct_async_sender_cell_take_send_join",
        "direct_async_ready_completion_components",
        "hybrid_spawn_blocking_ready",
        "hybrid_peer_spawn_blocking_ready",
        "arc_hybrid_spawn_blocking_ready",
        "hybrid_spawn_blocking_captured_ready",
        "hybrid_spawn_blocking_oversized_captured_ready",
        "hybrid_peer_spawn_blocking_oversized_captured_ready",
        "arc_hybrid_spawn_blocking_oversized_captured_ready",
        "hybrid_spawn_blocking_oversized_capture_read_one",
        "moirai_spawn_join_ready_with_quiescent_barrier",
        "direct_scheduler_submit_join",
        "direct_scheduler_submission_queue_publication",
        "direct_scheduler_worker_execute_ready_job",
        "direct_scheduler_worker_local_dequeue_execute",
        "direct_scheduler_max_inline_job_construct_drop",
        "direct_scheduler_max_inline_job_construct_execute",
        "direct_scheduler_oversized_job_construct_drop",
        "direct_scheduler_oversized_job_construct_execute",
        "direct_scheduler_max_inline_queue_push_pop_execute",
        "direct_scheduler_oversized_queue_push_pop_execute",
        "direct_scheduler_worker_local_max_inline_dequeue_execute",
        "direct_scheduler_worker_local_oversized_dequeue_execute",
        "direct_scheduler_join_fast_spin_quiescent",
        "direct_scheduler_join_fast_spin_pending",
        "direct_scheduler_empty_wake_decision",
        "direct_scheduler_contended_wake_decision",
        "direct_scheduler_saturated_wake_decision",
        "direct_spawn_metrics_before_scheduler_submission",
        "direct_spawn_metrics_after_scheduler_submission",
        "direct_scheduler_ready_atomic_join",
        "direct_scheduler_max_inline_atomic_join",
        "direct_scheduler_oversized_atomic_join",
        "direct_scheduler_worker_start_signal",
        "direct_scheduler_worker_start_then_result_slot",
        "direct_scheduler_result_slot",
        "direct_scheduler_boxed_ready_result_slot",
        "direct_scheduler_captured_result_slot",
        "direct_scheduler_max_inline_captured_result_slot",
        "direct_scheduler_oversized_captured_result_slot",
        "direct_scheduler_oversized_capture_read_one_result_slot",
        "direct_scheduler_oversized_result_slot_with_quiescent_barrier",
        "direct_scheduler_result_slot_with_metrics_tail",
        "direct_scheduler_oversized_result_slot_with_metrics_tail",
        "direct_scheduler_lifecycle_before_send_result_slot",
        "direct_scheduler_lifecycle_elapsed_only_result_slot",
        "direct_scheduler_lifecycle_atomic_only_result_slot",
        "direct_scheduler_lifecycle_start_instant_result_slot",
        "direct_scheduler_lifecycle_cached_clock_result_slot",
        "direct_scheduler_lifecycle_qpc_result_slot",
        "direct_scheduler_lifecycle_duration_only_result_slot",
        "direct_scheduler_lifecycle_after_send_result_slot",
        "direct_scheduler_oversized_lifecycle_before_send_result_slot",
        "direct_scheduler_oversized_lifecycle_elapsed_only_result_slot",
        "direct_scheduler_oversized_lifecycle_atomic_only_result_slot",
        "direct_scheduler_oversized_lifecycle_start_instant_result_slot",
        "direct_scheduler_oversized_lifecycle_cached_clock_result_slot",
        "direct_scheduler_oversized_lifecycle_qpc_result_slot",
        "direct_scheduler_oversized_lifecycle_duration_only_result_slot",
        "direct_scheduler_oversized_lifecycle_after_send_result_slot",
        "ElapsedOnlyLifecycle",
        "AtomicOnlyLifecycle",
        "StartInstantLifecycle",
        "CachedClockLifecycle",
        "CachedLifecycleClockGuard",
        "QpcLifecycle",
        "DurationOnlyLifecycle",
        "direct_scheduler_tail_after_send_result_slot",
        "direct_scheduler_tail_after_send_with_quiescent_barrier",
        "direct_scheduler_pinned_oversized_captured_result_slot",
        "direct_scheduler_pinned_oversized_capture_read_one_result_slot",
        "direct_scheduler_affinity_oversized_captured_result_slot",
        "BLOCKING_NORMAL_WORKER",
        "direct_scheduler_result_slot_with_quiescent_barrier",
        "direct_task_id_allocate",
        "direct_metrics_record_task_spawned",
        "direct_metrics_record_task_completed",
        "direct_public_wrapper_without_metrics",
        "direct_public_wrapper_components",
        "direct_public_token_wrapper_components",
        "direct_public_token_wrapper_after_send_components",
        "direct_public_wrapper_oversized_captured_components",
        "direct_public_wrapper_oversized_capture_read_one_components",
        "direct_scheduled_public_token_wrapper_components",
        "direct_scheduled_public_registry_token_wrapper_components",
        "direct_scheduled_public_registry_token_wrapper_after_send_quiescent",
        "direct_scheduled_public_registry_token_wrapper_local_metrics_quiescent",
        "direct_scheduled_public_token_wrapper_without_metrics",
        "direct_scheduled_public_registry_token_wrapper_without_metrics",
        "direct_scheduled_public_token_wrapper_without_catch",
        "direct_scheduled_public_token_wrapper_atomic_result",
        "direct_scheduled_public_token_wrapper_without_lifecycle",
        "direct_scheduled_public_token_wrapper_oversized_components",
        "direct_scheduled_public_token_wrapper_oversized_storage_only",
        "direct_scheduled_public_token_wrapper_oversized_read_one_components",
        "direct_scheduled_public_token_wrapper_oversized_without_metrics",
        "direct_registry_lifecycle",
        "direct_registry_token_lifecycle",
        "registry_shared_acquire_only",
        "registry_block_lookup",
        "registry_slot_initialize",
        "registry_lifecycle_timestamp_publication",
        "registry_elapsed_nanos_since_origin",
        "registry_start_release_publication",
        "registry_completion_release_publication",
        "registry_duration_offset_math",
        "registry_task_state_construct",
        "registry_mark_started_existing_slot",
        "registry_mark_completed_existing_slot",
        "diagnostic_block_lookup",
        "diagnostic_slot_initialize",
        "diagnostic_lifecycle_timestamp_publication",
        "diagnostic_task_state_construct",
        "diagnostic_mark_started",
        "diagnostic_mark_completed_since",
        "shared_registry_register",
        "oversized_capture_read_one",
        "oversized_capture_sum",
        "boxed_ready_value",
        "max_inline_capture_sum",
        "MAX_INLINE_CAPTURE_WORDS",
        "ExecutorMetrics::new",
        "record_task_spawned",
        "record_task_completed",
        "catch_unwind(AssertUnwindSafe",
        "CAPTURE_WORDS",
        "OVERSIZED_CAPTURE_WORDS",
        "TaskHandle::ready",
        "TaskHandle::new_pending",
        "HybridExecutor::new",
        "ExecutorConfig",
        ".spawn_blocking",
        "TaskRegistry::new",
        "ThreadScheduler::new",
        "schedule::<BlockingTask",
        "thread::spawn",
        "Moirai::builder",
        ".spawn_fn",
        ".join()",
        "verify_ready_value",
        "verify_captured_ready_value",
        "verify_oversized_captured_ready_value",
        "time_model::criterion()",
    ] {
        assert!(
            source.contains(required),
            "result-handle diagnostic benchmark must contain {required}"
        );
    }
}

/// Split a version string into `(core, prerelease)` after stripping optional `+build`.
fn split_version(version: &str) -> (&str, Option<&str>) {
    let without_build = version.split_once('+').map_or(version, |(head, _)| head);
    without_build
        .split_once('-')
        .map_or((without_build, None), |(core, pre)| (core, Some(pre)))
}

/// `major.minor.patch` of a plain version, prerelease, or caret requirement.
fn semver_triple(version: &str) -> (u64, u64, u64) {
    let (core, _) = split_version(version);
    let mut parts = core.split('.').map(|part| {
        part.parse::<u64>()
            .unwrap_or_else(|_| panic!("{version} must start with a major.minor.patch version"))
    });
    let mut next = || parts.next().unwrap_or(0);
    (next(), next(), next())
}

/// Compare dot-separated SemVer 2.0.0 prerelease identifiers.
fn cmp_prerelease(left: &str, right: &str) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let mut l_ids = left.split('.');
    let mut r_ids = right.split('.');
    loop {
        match (l_ids.next(), r_ids.next()) {
            (Some(l), Some(r)) => {
                let ord = match (l.parse::<u64>(), r.parse::<u64>()) {
                    (Ok(ln), Ok(rn)) => ln.cmp(&rn),
                    (Ok(_), Err(_)) => Ordering::Less,
                    (Err(_), Ok(_)) => Ordering::Greater,
                    (Err(_), Err(_)) => l.cmp(r),
                };
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
        }
    }
}

/// Whether `requirement <= member` under SemVer 2.0.0 precedence rules.
fn semver_accepts(requirement: &str, member: &str) -> bool {
    use std::cmp::Ordering;
    match semver_triple(requirement).cmp(&semver_triple(member)) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => match (split_version(requirement).1, split_version(member).1) {
            (_, None) => true,
            (None, Some(_)) => false,
            (Some(req_pre), Some(mem_pre)) => cmp_prerelease(req_pre, mem_pre) != Ordering::Greater,
        },
    }
}

/// The leading components that a caret requirement holds fixed: the major
/// version from 1.0, and `0.minor` before it.
fn caret_series(version: &str) -> (u64, u64) {
    let (major, minor, _) = semver_triple(version);
    if major == 0 { (0, minor) } else { (major, 0) }
}
