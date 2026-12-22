use std::sync::Arc;

use moirai_core::{
    Priority,
    error::ExecutorResult,
    task::{TaskHandle, TaskId},
};

use super::super::AsyncFutureState;
use crate::metrics::ExecutorMetrics;
use crate::registry::TaskRegistry;
use crate::schedule::{WorkClass, WorkSubmit};

impl WorkSubmit for Arc<TaskRegistry> {
    fn schedule<C, F>(
        &self,
        _priority: Priority,
        _locality_hint: Option<usize>,
        task: F,
    ) -> ExecutorResult<()>
    where
        C: WorkClass,
        F: FnOnce(usize) + Send + 'static,
    {
        task(0);
        Ok(())
    }
}

#[test]
fn scheduled_lifecycle_retires_before_its_registry_owner() {
    let registry = Arc::new(TaskRegistry::new());
    // SAFETY: the async state owns the only remaining registry Arc
    // through its scheduler field, which is declared after lifecycle.
    let (task_id, lifecycle) = unsafe { registry.register_next_scheduled_task() };
    let registry_owner = Arc::downgrade(&registry);
    let (_handle, result_sender) = TaskHandle::<()>::new_pending(TaskId(task_id));
    let state = AsyncFutureState::new(
        Arc::clone(&registry),
        std::future::pending::<()>(),
        lifecycle,
        Some(result_sender),
        Arc::new(ExecutorMetrics::new()),
    );

    drop(registry);
    assert!(registry_owner.upgrade().is_some());
    drop(state);
    assert!(registry_owner.upgrade().is_none());
}

/// A pending future whose destructor panics.
struct PanicOnDrop;

impl std::future::Future for PanicOnDrop {
    type Output = ();

    fn poll(self: std::pin::Pin<&mut Self>, _: &mut std::task::Context<'_>) -> std::task::Poll<()> {
        std::task::Poll::Pending
    }
}

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        std::panic::panic_any("future destructor panic");
    }
}

#[test]
fn unsettled_lifecycle_retires_when_the_final_future_drop_unwinds() {
    let registry = Arc::new(TaskRegistry::new());
    let (task_id, lifecycle) = registry.register_next_task();
    let (handle, result_sender) = TaskHandle::<()>::new_pending(TaskId(task_id));
    let state = AsyncFutureState::new(
        Arc::clone(&registry),
        PanicOnDrop,
        lifecycle,
        Some(result_sender),
        Arc::new(ExecutorMetrics::new()),
    );

    let dropped = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || drop(state)));
    assert!(dropped.is_err(), "the future's destructor panic propagates");
    assert_eq!(
        registry.status(task_id),
        Some(moirai_core::executor::TaskStatus::Cancelled)
    );
    assert_eq!(
        handle.join(),
        Some(Err(moirai_core::error::TaskError::Cancelled))
    );
}
