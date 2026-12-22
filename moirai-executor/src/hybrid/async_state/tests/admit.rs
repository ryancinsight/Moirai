//! Type-erased admission of a spawned task through `AsyncTasks::admit`.

use std::{
    future::{Ready, ready},
    sync::{Arc, atomic::Ordering},
};

use moirai_core::{
    error::{ExecutorError, TaskError},
    task::{TaskHandle, TaskId},
};

use super::super::{AsyncFutureState, AsyncTasks};
use super::fixtures::GatedInjector;
use crate::{metrics::ExecutorMetrics, registry::TaskRegistry};

type ReadyState =
    AsyncFutureState<Arc<GatedInjector>, Ready<i32>, crate::registry::SchedulerStateLease>;

/// Build a retained task resolving to `output` and admit it.
fn admit_retained(
    registry: &TaskRegistry,
    tasks: &AsyncTasks,
    metrics: &Arc<ExecutorMetrics>,
    injector: &Arc<GatedInjector>,
    output: i32,
) -> (
    Arc<ReadyState>,
    TaskHandle<i32>,
    moirai_core::error::ExecutorResult<()>,
) {
    // SAFETY: every caller drops the returned state, and lets the injector
    // drop its queued poll, before `registry` goes out of scope.
    let (id, lifecycle, cell) = unsafe { registry.register_next_retained_task() };
    let (handle, sender) = TaskHandle::new_pending(TaskId(id));
    // SAFETY: `cell` was registered with `lifecycle`, and `registry` outlives
    // the state, as above.
    let state = unsafe {
        AsyncFutureState::with_retention(
            Arc::clone(injector),
            ready(output),
            lifecycle,
            Some(sender),
            Arc::clone(metrics),
            Some(cell),
        )
    };
    // SAFETY: `state` is live, never admitted, and registry task `id`.
    let admitted =
        unsafe { tasks.admit(registry, metrics, id, AsyncFutureState::admission(&state)) };
    (state, handle, admitted)
}

#[test]
fn admit_retains_the_task_and_schedules_its_first_poll() {
    let registry = TaskRegistry::new();
    let tasks = AsyncTasks::new();
    let metrics = Arc::new(ExecutorMetrics::new());
    let injector = GatedInjector::new();
    let (state, handle, admitted) = admit_retained(&registry, &tasks, &metrics, &injector, 3);
    admitted.unwrap();
    assert_eq!(metrics.tasks_spawned(), 1);
    // The caller, the retention, and the queued poll each hold a reference.
    assert_eq!(Arc::strong_count(&state), 3);
    injector.drain();
    assert_eq!(handle.join(), Some(Ok(3)));
    assert_eq!(
        Arc::strong_count(&state),
        1,
        "settlement releases the retention"
    );
}

#[test]
fn admit_releases_the_retention_when_the_first_poll_is_refused() {
    let registry = TaskRegistry::new();
    let tasks = AsyncTasks::new();
    let metrics = Arc::new(ExecutorMetrics::new());
    let injector = GatedInjector::new();
    injector.refuse_next.store(1, Ordering::SeqCst);
    let (state, handle, admitted) = admit_retained(&registry, &tasks, &metrics, &injector, 4);
    assert!(matches!(admitted, Err(ExecutorError::ResourceExhausted(_))));
    assert_eq!(metrics.tasks_spawned(), 0);
    assert_eq!(Arc::strong_count(&state), 1, "the retention is released");
    drop(state);
    assert_eq!(handle.join(), Some(Err(TaskError::Cancelled)));
}

#[test]
fn admit_refuses_a_task_once_shutdown_closed_admission() {
    let registry = TaskRegistry::new();
    let tasks = AsyncTasks::new();
    assert!(tasks.close_and_snapshot(&registry).is_empty());
    let metrics = Arc::new(ExecutorMetrics::new());
    let injector = GatedInjector::new();
    let (state, handle, admitted) = admit_retained(&registry, &tasks, &metrics, &injector, 5);
    assert!(matches!(admitted, Err(ExecutorError::ShuttingDown)));
    assert_eq!(Arc::strong_count(&state), 1, "nothing is retained");
    drop(state);
    assert_eq!(handle.join(), Some(Err(TaskError::Cancelled)));
}

/// The header split keeps the scheduler-backed async task state at 104 bytes;
/// a layout that grew it to 112 tripled batched spawn cost.
#[test]
#[cfg(target_pointer_width = "64")]
fn scheduler_backed_async_state_stays_104_bytes() {
    type State = AsyncFutureState<
        Arc<crate::schedule::runtime::ThreadScheduler>,
        Ready<u64>,
        crate::registry::SchedulerStateLease,
    >;
    assert_eq!(core::mem::size_of::<State>(), 104);
}
