#[test]
fn scheduler_submission_diagnostics_stay_static_and_value_checked() {
    let runtime_source = read_benchmark("../moirai-executor/src/schedule/runtime/mod.rs");
    let diagnostics_source = read_benchmark("benches/result_handle_diagnostics/scheduler_paths.rs");
    let row_source =
        read_benchmark("benches/result_handle_diagnostics/scheduler_submission_diagnostics.rs");
    let benchmark_source = read_benchmark("benches/result_handle_diagnostics/benchmark.rs");
    let module_source = read_benchmark("benches/result_handle_diagnostics/mod.rs");
    let support_source = read_benchmark("tests/benchmark_contracts/support.rs");

    for required in [
        "pub trait DiagnosticWakeDecision: diagnostic_wake::Sealed + Send + Sync + 'static",
        "pub struct EmptyWakeDecision;",
        "pub struct ContendedWakeDecision;",
        "pub struct SaturatedWakeDecision;",
        "trait ContendedWakePolicy",
        "struct BoundedContendedWake;",
        "impl ContendedWakePolicy for BoundedContendedWake",
        "const WAKE_LIMIT: usize = 2;",
        "impl DiagnosticWakeDecision for EmptyWakeDecision",
        "impl DiagnosticWakeDecision for ContendedWakeDecision",
        "impl DiagnosticWakeDecision for SaturatedWakeDecision",
        "fn wake_contended_workers<P>(",
        "P: ContendedWakePolicy",
        "wake_contended_workers::<BoundedContendedWake>(",
        "fn diagnostic_publish_work_available(",
        "pub fn diagnostic_submission_queue_publication<C>(",
        "C: WorkClass",
        "AtomicUsize::new(0)",
        "self.select_worker_for_state::<C>(",
        "pending_tasks.fetch_add(1, Ordering::Release)",
        ".try_push_external(priority, ScheduledJob::new(|_| {}))",
        ".map_or((), |_| panic!(\"diagnostic queue has capacity\"))",
        "job.execute(worker_index)",
        "pub fn diagnostic_wake_decision<P>(&self, worker_index: usize) -> usize",
        "P: DiagnosticWakeDecision",
        "diagnostic_publish_work_available(",
        "self.inner.as_ref()",
        "P::previous_pending(worker_count)",
    ] {
        assert!(
            runtime_source.contains(required),
            "scheduler submission diagnostic must retain static production primitives through {required}"
        );
    }

    for required in [
        "fn direct_scheduler_submission_queue_publication(scheduler: &ThreadScheduler) -> usize",
        "fn direct_scheduler_empty_wake_decision(scheduler: &ThreadScheduler) -> usize",
        "fn direct_scheduler_contended_wake_decision(scheduler: &ThreadScheduler) -> usize",
        "fn direct_scheduler_saturated_wake_decision(scheduler: &ThreadScheduler) -> usize",
        "fn direct_spawn_metrics_before_scheduler_submission(",
        "fn direct_spawn_metrics_after_scheduler_submission(",
        "assert_eq!(observed, 2)",
        "assert_eq!(after, before + 1)",
        "verify_ready_value(result)",
    ] {
        assert!(
            diagnostics_source.contains(required),
            "scheduler submission diagnostic row must retain value checking through {required}"
        );
    }

    for required in [
        "direct_scheduler_submission_queue_publication",
        "direct_scheduler_empty_wake_decision",
        "direct_scheduler_contended_wake_decision",
        "direct_scheduler_saturated_wake_decision",
        "direct_spawn_metrics_before_scheduler_submission",
        "direct_spawn_metrics_after_scheduler_submission",
    ] {
        assert!(
            row_source.contains(required),
            "scheduler submission benchmark registration must include {required}"
        );
    }

    assert!(
        benchmark_source
            .contains("benchmark_scheduler_submission_diagnostics(&mut group, &scheduler)"),
        "result-handle diagnostics must register scheduler submission rows"
    );
    assert!(
        module_source.contains("include!(\"scheduler_submission_diagnostics.rs\");"),
        "result-handle diagnostics module must include the submission leaf"
    );
    assert!(
        support_source
            .contains("benches/result_handle_diagnostics/scheduler_submission_diagnostics.rs"),
        "benchmark contract support must read the submission diagnostics leaf"
    );

    for source in [runtime_source, diagnostics_source, row_source] {
        for prohibited in ["dyn WorkClass", "Box<dyn WorkClass"] {
            assert!(
                !source.contains(prohibited),
                "scheduler submission diagnostics must not use runtime work-class dispatch through {prohibited}"
            );
        }
    }
}

#[test]
fn public_scheduler_task_surface_uses_scheduled_task_erasure() {
    let core_lib = read_benchmark("../moirai-core/src/lib.rs");
    let task_source = read_benchmark("../moirai-core/src/task.rs");
    let scheduler_source = read_benchmark("../moirai-scheduler/src/lib.rs");
    let numa_source = read_benchmark("../moirai-scheduler/src/numa.rs");
    let audit = read_benchmark("../docs/rayon_tokio_gap_audit.md");

    // The dead passive `moirai-core` `Scheduler` trait and its `ScheduledTask`
    // were removed: the live erased-task type is the executor's `ScheduledJob`
    // (its inline, no-boxing erasure is guarded in `source_contracts.rs`), and
    // the canonical scheduler abstraction is the executor's `WorkScheduler`
    // seam. `moirai-core` retains only `SchedulerId`.
    for required in [
        "pub use scheduler::SchedulerId;",
        "Priority, Task, TaskBuilder, TaskContext, TaskExt, TaskFuture, TaskHandle, TaskId",
    ] {
        assert!(
            core_lib.contains(required),
            "core lib re-export surface must retain {required}"
        );
    }

    for required in [
        "impl<T> Task for Box<T>",
        "T: Task",
        "fn execute(self) -> Self::Output",
        "(*self).execute()",
    ] {
        assert!(
            task_source.contains(required),
            "typed Box<T> task forwarding must remain static through {required}"
        );
    }

    for required in [
        "slots: Region<UnsafeCell<MaybeUninit<T>>>",
        "states: States",
        "region: Region<AtomicIsize>",
        "ptr: NonNull<T>",
        "use moirai_core::memory::{alloc_raw, dealloc_raw};",
        "alloc_raw(layout)",
        "dealloc_raw(self.ptr.as_ptr().cast(), layout)",
        "unsafe fn write(&self, index: isize, item: T)",
        "unsafe fn read(&self, index: isize) -> T",
        "unsafe fn copy_slot_to(&self, target: &Self, index: isize)",
        "retired_arrays: Mutex<Vec<*mut Array<T>>>",
        "pub trait DequeReclaimPolicy: reclaim_policy::Sealed + Copy + Default",
        "type State: DequeReclaimState;",
        "pub trait DequeReclaimState: Default + Send + Sync",
        "pub struct DeferredState;",
        "pub struct DeferredReclaim;",
        "type State = DeferredState;",
        "pub struct SharedEpochReclaim;",
        "type State = SharedEpochState;",
        "active_accesses: AtomicUsize",
        "let _guard = self.reclaim.enter();",
        "impl DequeReclaimPolicy for DeferredReclaim",
        "pub struct ChaseLevStealer<T, P = DeferredReclaim>",
        "not_sync: PhantomData<Cell<()>>",
        "pub fn push(&mut self, item: T)",
        "pub fn steal_batch(&self) -> StealResult<StolenBatch<T>>",
        "pub fn try_reclaim_shared(&self, _policy: SharedEpochReclaim) -> bool",
        "if !self.reclaim.can_reclaim_shared()",
        "drop(array.read(index));",
        "chase_lev_deque_resizes_without_per_item_heap_nodes",
        "chase_lev_deque_defers_retired_arrays_until_final_endpoint_drop",
        "chase_lev_deque_reclamation_policies_are_static",
        "chase_lev_deque_shared_epoch_reclaim_waits_for_active_access",
        "chase_lev_deque_drops_each_inline_item_once",
    ] {
        assert!(
            scheduler_source.contains(required),
            "moirai-scheduler work-stealing deque surface must retain {required}"
        );
    }

    let allocator = read_benchmark("../moirai-core/src/memory/allocator.rs");
    for required in [
        "mnemosyne::Mnemosyne.alloc(layout)",
        "mnemosyne::Mnemosyne.dealloc(ptr, layout)",
        "host_alloc::alloc(layout)",
        "host_alloc::dealloc(ptr, layout)",
    ] {
        assert!(
            allocator.contains(required),
            "Core must retain matching deque allocation and release through {required}"
        );
    }

    // moirai-scheduler intentionally provides no scheduler of its own: the
    // canonical runtime scheduler is moirai-executor's ThreadScheduler. Guard
    // that the removed WorkStealingScheduler / NumaAwareScheduler do not creep
    // back in, and that numa module exposes only topology/backoff primitives.
    assert!(
        numa_source.contains("pub use backoff::AdaptiveBackoff;"),
        "numa module must retain the AdaptiveBackoff primitive"
    );
    // The topology mirror went with them (ADR-037): themis is the one
    // authority for node distance and cache levels.
    for removed in [
        "struct WorkStealingScheduler",
        "struct WorkStealingCoordinator",
        "struct NumaAwareScheduler",
        "struct CpuTopology",
        "struct NumaNode",
        "struct CacheLevel",
    ] {
        assert!(
            !scheduler_source.contains(removed) && !numa_source.contains(removed),
            "consolidated scheduler crate must not reintroduce {removed}"
        );
    }

    for source in [&task_source, &scheduler_source, &numa_source] {
        for prohibited in [
            "BoxedTask",
            "Box<dyn BoxedTask",
            "Box<dyn Scheduler",
            "dyn Scheduler",
            "TaskSlot",
            "Pin<Box<dyn Future",
            "data: Box<[AtomicPtr<T>]>",
            "fn get(&self, index: isize) -> *mut T",
            "fn put(&self, index: isize, item: *mut T)",
            "let item_ptr = Box::into_raw(Box::new(item))",
            "Box::from_raw(item_ptr)",
            "pub unsafe fn reclaim_memory(&self)",
            "pub fn reclaim_memory",
            "steal_batch_with",
            "unsafe impl<T, P> Sync for ChaseLevDeque",
            "QuiescentReclaim",
            "retired_head:",
            "free_blocks:",
            "crossbeam_epoch",
            "BlockBasedDeque",
            "BlockBasedStealer",
        ] {
            assert!(
                !source.contains(prohibited),
                "public scheduler task path must not reintroduce {prohibited}"
            );
        }
    }

    for required in [
        "Public scheduler task dispatch is concrete",
        "ScheduledJob",
        "ThreadScheduler",
    ] {
        assert!(
            audit.contains(required),
            "Rayon/Tokio gap audit must track scheduler task erasure through {required}"
        );
    }
}

#[test]
fn process_server_scheduler_routing_uses_static_route_policy() {
    let class_source = read_benchmark("../moirai-executor/src/schedule/class/mod.rs");
    let schedule_source = read_benchmark("../moirai-executor/src/schedule/mod.rs");
    let route_mod_source = read_benchmark("../moirai-executor/src/schedule/route/mod.rs");
    let route_policy_source = read_benchmark("../moirai-executor/src/schedule/route/policy.rs");
    let route_ids_source = read_benchmark("../moirai-executor/src/schedule/route/ids.rs");
    let route_topology_source =
        read_benchmark("../moirai-executor/src/schedule/route/topology.rs");
    let route_decision_source =
        read_benchmark("../moirai-executor/src/schedule/route/decision.rs");
    let route_summary_source = read_benchmark("../moirai-executor/src/schedule/route/summary.rs");
    let route_router_source = read_benchmark("../moirai-executor/src/schedule/route/router.rs");
    let route_tests_source = read_benchmark("../moirai-executor/src/schedule/route/tests.rs");
    let route_source = [
        route_mod_source.as_str(),
        route_policy_source.as_str(),
        route_ids_source.as_str(),
        route_topology_source.as_str(),
        route_decision_source.as_str(),
        route_summary_source.as_str(),
        route_router_source.as_str(),
        route_tests_source.as_str(),
    ]
    .join("\n");
    let benchmark_source = read_benchmark("benches/process_server_scheduler_routing.rs");
    let manifest = read_benchmark("Cargo.toml");
    let audit = read_benchmark("../docs/rayon_tokio_gap_audit.md");

    for required in [
        "const USES_ASYNC_LANE: bool;",
        "const USES_ASYNC_LANE: bool = true;",
        "const USES_ASYNC_LANE: bool = false;",
    ] {
        assert!(
            class_source.contains(required),
            "work-class route contract must retain {required}"
        );
    }

    for required in [
        "pub mod route;",
        "HybridRouter",
        "HybridRoutePolicy",
        "ServerRoutePolicy",
        "ThreadRoutePolicy",
        "AcceleratorRoutePolicy",
        "RouteTopology",
        "SchedulerRoute",
        "AsyncLaneId",
        "AcceleratorKind",
        "AcceleratorCounts",
    ] {
        assert!(
            schedule_source.contains(required),
            "scheduler facade must retain route export {required}"
        );
    }

    for required in [
        "pub trait RoutePolicy: route_policy::Sealed + Copy + Default + Send + Sync + 'static",
        "pub struct HybridRouter<P: RoutePolicy>",
        "PhantomData<P>",
        "pub struct ThreadRoutePolicy;",
        "pub struct HybridRoutePolicy;",
        "pub struct ServerRoutePolicy;",
        "pub struct AcceleratorRoutePolicy;",
        "const ENABLE_ACCELERATOR_ROUTES: bool;",
        "const ACCELERATOR_PERIOD: usize;",
        "pub struct RouteTopology",
        "pub enum SchedulerRoute",
        "pub struct ProcessRoute",
        "pub struct ServerRoute",
        "pub struct AsyncLaneId",
        "pub struct AcceleratorId",
        "pub enum AcceleratorKind",
        "pub struct AcceleratorCounts",
        "pub struct AcceleratorRoute",
        "SchedulerRoute::Accelerator",
        "with_accelerators",
        "C::USES_ASYNC_LANE",
        "pub fn summarize<C: WorkClass>",
        "route_policies_are_zero_sized",
        "accelerator_policy_routes_metadata_across_device_kinds",
        "async_accelerator_metadata_retains_async_lane",
        "core::mem::size_of::<HybridRoutePolicy>()",
        "core::mem::size_of::<AcceleratorRoutePolicy>()",
    ] {
        assert!(
            route_source.contains(required),
            "route topology implementation must retain {required}"
        );
    }

    for required in [
        "mod decision;",
        "mod ids;",
        "mod policy;",
        "mod router;",
        "mod summary;",
        "mod topology;",
        "pub use router::HybridRouter;",
    ] {
        assert!(
            route_mod_source.contains(required),
            "route module hierarchy must retain {required}"
        );
    }

    for required in [
        "scheduler_route_thread_process_server_summary",
        "scheduler_route_async_process_lanes",
        "scheduler_route_accelerator_metadata_summary",
        "scheduler_route_policy_overhead",
        "assert_eq!(observed, expected)",
        "expected_summary::<C, P>",
        "HybridRouter::<HybridRoutePolicy>",
        "HybridRouter::<ServerRoutePolicy>",
        "HybridRouter::<AcceleratorRoutePolicy>",
        "AcceleratorCounts::new",
        "sync_accelerator_metadata",
        "async_accelerator_metadata",
        "time_model::criterion()",
    ] {
        assert!(
            benchmark_source.contains(required),
            "process/server scheduler routing benchmark must retain {required}"
        );
    }

    assert!(
        manifest.contains("name = \"process_server_scheduler_routing\""),
        "benchmark manifest must register process_server_scheduler_routing"
    );

    for required in [
        "Process/server route topology",
        "Accelerator route metadata",
        "process_server_scheduler_routing",
        "HybridRouter",
        "AcceleratorRoutePolicy",
        "arbitrary-closure rejection at the transport capability boundary",
        "allocator-region handoff for owned payload bytes",
        "routed execution benchmark coverage",
    ] {
        assert!(
            audit.contains(required),
            "Rayon/Tokio gap audit must track process/server routing through {required}"
        );
    }

    for source in [route_source, benchmark_source] {
        for prohibited in [
            "dyn RoutePolicy",
            "Box<dyn RoutePolicy",
            "Command::new",
            "TcpStream",
            "tokio::spawn",
        ] {
            assert!(
                !source.contains(prohibited),
                "route benchmark must not fake execution or use dynamic policy dispatch through {prohibited}"
            );
        }
    }
}
