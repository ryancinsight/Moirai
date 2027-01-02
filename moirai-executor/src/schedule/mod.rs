//! Unified executor scheduling.
//!
//! The scheduler in this module is the single dispatch facade for synchronous,
//! blocking, and asynchronous jobs. Sync and async-ready work use the compute
//! worker queues; blocking work uses a bounded lane owned by the same facade.
//! Workload shape is selected by zero-sized marker types so call sites keep
//! static dispatch while heterogeneous jobs are stored at the executor
//! boundary.

pub mod class;
pub mod job;
pub mod numa_dispatch;
pub mod queue;
pub mod reduce;
pub mod route;
pub mod runtime;
pub mod seam;
pub mod wake;

pub use class::{AsyncTask, BlockingTask, SyncTask, WorkClass};
pub use numa_dispatch::ScopedAffinityGuard;
pub use route::{
    AcceleratorCounts, AcceleratorId, AcceleratorKind, AcceleratorRoute, AcceleratorRoutePolicy,
    AsyncLaneId, AsyncLanesPerProcess, HybridRoutePolicy, HybridRouter, ProcessCount, ProcessId,
    ProcessRoute, RoutePolicy, RouteSummary, RouteTopology, SchedulerRoute, ServerCount, ServerId,
    ServerRoute, ServerRoutePolicy, ThreadId, ThreadRoute, ThreadRoutePolicy, WorkerCount,
};
#[cfg(feature = "scheduler-diagnostics")]
pub use runtime::{
    ContendedWakeDecision, DiagnosticWakeDecision, EmptyWakeDecision, SaturatedWakeDecision,
};
pub use runtime::{
    IdleHook, IdleHookGuard, IdleHookRegistrationError, MAX_IDLE_HOOKS, ScheduleMetrics,
    SchedulerScope, ThreadScheduler,
};
pub use runtime::{
    register_idle_hook, register_idle_hook_once, register_idle_hook_scoped, run_idle_hooks,
};
pub use seam::{DataParallel, SchedulerControl, WorkScheduler, WorkSubmit};
