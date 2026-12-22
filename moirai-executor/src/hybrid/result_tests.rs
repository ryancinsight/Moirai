#![cfg_attr(test, allow(clippy::unwrap_used, reason = "test scope"))]

//! Settlement of scheduled closures through `run_spawned`, without a
//! scheduler, so the type-erased path runs under Miri.

use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

use moirai_core::{
    error::TaskError,
    executor::TaskStatus,
    task::{TaskHandle, TaskId},
};

use super::result::{Spawned, run_spawned};
use crate::{metrics::ExecutorMetrics, registry::TaskRegistry};

/// Register one task, optionally cancel it, and settle `func` on worker 0.
fn settle<R, F>(
    registry: &TaskRegistry,
    metrics: &ExecutorMetrics,
    cancel: bool,
    func: F,
) -> (u64, Option<Result<R, TaskError>>)
where
    F: FnOnce() -> R,
{
    // SAFETY: the token is consumed by `run_spawned` before `registry`, which
    // the caller borrows for this whole call, can be dropped.
    let (id, lifecycle) = unsafe { registry.register_next_scheduled_task() };
    if cancel {
        registry.request_cancel(id);
    }
    let (handle, sender) = TaskHandle::new_pending(TaskId::new(id));
    run_spawned(lifecycle, 0, &mut Spawned::new(func, Some(sender)), metrics);
    (id, handle.join())
}

#[test]
fn run_spawned_publishes_the_value_and_completes() {
    let registry = TaskRegistry::new();
    let metrics = ExecutorMetrics::new();
    let (id, result) = settle(&registry, &metrics, false, || 7_u32);
    assert_eq!(result, Some(Ok(7)));
    assert_eq!(registry.status(id), Some(TaskStatus::Completed));
    assert_eq!(metrics.tasks_completed(), 1);
}

#[test]
fn run_spawned_contains_a_body_panic_and_reports_failed() {
    let registry = TaskRegistry::new();
    let metrics = ExecutorMetrics::new();
    let (id, result) = settle(&registry, &metrics, false, || -> u32 {
        std::panic::panic_any("body panic")
    });
    assert_eq!(result, Some(Err(TaskError::Panicked)));
    assert_eq!(registry.status(id), Some(TaskStatus::Failed));
    assert_eq!(metrics.tasks_failed(), 1);
}

/// A capture that records, when destroyed, whether its task already
/// published a terminal status, and optionally panics.
struct Capture {
    registry: Arc<TaskRegistry>,
    id: Arc<std::sync::OnceLock<u64>>,
    settled_before_drop: Arc<AtomicBool>,
    panic: bool,
}

impl Drop for Capture {
    fn drop(&mut self) {
        let id = *self.id.get().unwrap();
        let settled = !matches!(
            self.registry.status(id),
            Some(TaskStatus::Queued | TaskStatus::Running)
        );
        self.settled_before_drop.store(settled, Ordering::SeqCst);
        if self.panic {
            std::panic::panic_any("capture destructor panic");
        }
    }
}

fn cancel_with_capture(panic: bool) -> (Option<Result<u32, TaskError>>, TaskStatus, bool, u64) {
    let registry = Arc::new(TaskRegistry::new());
    let metrics = ExecutorMetrics::new();
    let id = Arc::new(std::sync::OnceLock::new());
    let settled_before_drop = Arc::new(AtomicBool::new(true));
    let capture = Capture {
        registry: Arc::clone(&registry),
        id: Arc::clone(&id),
        settled_before_drop: Arc::clone(&settled_before_drop),
        panic,
    };
    // SAFETY: as in `settle`; `registry` outlives the token.
    let (task_id, lifecycle) = unsafe { registry.register_next_scheduled_task() };
    id.set(task_id).unwrap();
    registry.request_cancel(task_id);
    let (handle, sender) = TaskHandle::new_pending(TaskId::new(task_id));
    let settlement = catch_unwind(AssertUnwindSafe(|| {
        run_spawned(
            lifecycle,
            0,
            &mut Spawned::new(
                move || {
                    let _capture = &capture;
                    1_u32
                },
                Some(sender),
            ),
            &metrics,
        );
    }));
    assert!(settlement.is_ok(), "a destructor panic is contained");
    let counter = if panic {
        metrics.tasks_failed()
    } else {
        metrics.tasks_cancelled()
    };
    (
        handle.join(),
        registry.status(task_id).unwrap(),
        settled_before_drop.load(Ordering::SeqCst),
        counter,
    )
}

#[test]
fn run_spawned_drops_unrun_captures_before_publishing_cancellation() {
    let (result, status, settled_before_drop, cancelled) = cancel_with_capture(false);
    assert_eq!(result, Some(Err(TaskError::Cancelled)));
    assert_eq!(status, TaskStatus::Cancelled);
    assert!(!settled_before_drop, "captures drop before settlement");
    assert_eq!(cancelled, 1);
}

#[test]
fn run_spawned_reports_a_panicking_unrun_capture_as_panicked() {
    let (result, status, settled_before_drop, failed) = cancel_with_capture(true);
    assert_eq!(result, Some(Err(TaskError::Panicked)));
    assert_eq!(status, TaskStatus::Failed);
    assert!(!settled_before_drop, "captures drop before settlement");
    assert_eq!(failed, 1);
}
