//! Terminal result publication shared by every spawn path.
//!
//! Settlement order is fixed for synchronous, blocking, detached, and async
//! tasks alike: record metrics, publish the result handle, then run the
//! lifecycle notification that registry waiters (`wait_for_task`) observe.
//! A waiter woken by that notification can therefore always collect the
//! result. Both channels are attempted before a panic from either reaches the
//! caller, and caught panic payloads are destroyed only after both settle.
//!
//! Only result publication is generic over the output type; notification,
//! payload disposal, and panic resumption are shared non-generic code.

use std::{
    any::Any,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
};

use moirai_core::{error::TaskError, task::TaskResultSender};

use crate::{
    metrics::ExecutorMetrics,
    registry::{SchedulerStateLease, TaskCompletion, TaskLifecycleToken},
    schedule::job::run_caught,
};

// `catch_unwind` erases the compile-time-unknown panic payload at this cold
// boundary; the hot completion paths stay monomorphized.
pub(super) type PanicPayload = Box<dyn Any + Send>;

/// How a scheduled closure ended.
pub(super) enum TaskEnd<T> {
    /// The body ran: its value, or the payload of its panic.
    Completed(std::thread::Result<T>),
    /// Cancellation was honored before the body ran.
    Cancelled,
}

/// Settle a closure that cancellation kept from running.
///
/// Its captures are destroyed under an unwind guard before the lifecycle
/// publishes its outcome, so a waiter never observes the task settled while
/// the captures are still alive. A capture destructor panic reports
/// `TaskError::Panicked` and the lifecycle records the task failed; either
/// way it records that the body never ran.
pub(super) fn cancel_task_result<F, T>(
    func: F,
    sender: Option<TaskResultSender<T>>,
    metrics: &ExecutorMetrics,
    lifecycle: TaskLifecycleToken<SchedulerStateLease>,
) {
    let destruction_panic = catch_unwind(AssertUnwindSafe(move || drop(func))).err();
    let completion = lifecycle.settle_unstarted(destruction_panic.is_some());
    let end = match destruction_panic {
        None => TaskEnd::Cancelled,
        Some(payload) => TaskEnd::Completed(Err(payload)),
    };
    send_task_result(end, sender, metrics, completion);
}

/// Record, publish, and notify the end of a scheduled closure.
///
/// A panic raised while publishing or notifying resumes only after both
/// channels have settled and the body's own panic payload has been dropped.
pub(super) fn send_task_result<T>(
    end: TaskEnd<T>,
    sender: Option<TaskResultSender<T>>,
    metrics: &ExecutorMetrics,
    completion: TaskCompletion,
) {
    let (result, panic_payload) = match end {
        TaskEnd::Completed(Ok(value)) => {
            metrics.record_task_completed(completion.duration());
            (Ok(value), None)
        }
        TaskEnd::Completed(Err(payload)) => {
            metrics.record_task_failed();
            (Err(TaskError::Panicked), Some(payload))
        }
        TaskEnd::Cancelled => {
            // Record before publishing so a joiner observes the counter as
            // soon as the handle resolves.
            metrics.record_task_cancelled();
            (Err(TaskError::Cancelled), None)
        }
    };
    let callback_panic = publish_result(sender, result, Some(completion));
    if let Some(payload) = panic_payload {
        drop_payload(payload);
    }
    resume_callback(callback_panic);
}

/// Publish `result` to its handle, then run the lifecycle notification.
///
/// Returns the first panic raised by either channel after both were
/// attempted. Destroying an uncollected result counts as publication.
#[inline]
pub(super) fn publish_result<T>(
    sender: Option<TaskResultSender<T>>,
    result: Result<T, TaskError>,
    completion: Option<TaskCompletion>,
) -> Option<PanicPayload> {
    let publication = catch_unwind(AssertUnwindSafe(move || match sender {
        Some(sender) => sender.send(result),
        None => drop(result),
    }))
    .err();
    notify_published(publication, completion)
}

/// Run the deferred lifecycle notification after the result is published.
fn notify_published(
    publication: Option<PanicPayload>,
    completion: Option<TaskCompletion>,
) -> Option<PanicPayload> {
    let notification = completion.and_then(|completion| {
        catch_unwind(AssertUnwindSafe(move || {
            completion.notify();
        }))
        .err()
    });
    match (publication, notification) {
        (None, None) => None,
        (Some(payload), None) | (None, Some(payload)) => Some(payload),
        (Some(first), Some(second)) => {
            drop_payload(second);
            Some(first)
        }
    }
}

/// Destroy a value retained past settlement, outside any active unwind.
///
/// The primary outcome is already published. The scheduler panic boundary
/// contains a destructor panic and aborts if its payload panics as well.
#[inline]
pub(super) fn drop_after_settlement<T>(value: T) {
    let _ = run_caught(move || drop(value));
}

/// [`drop_after_settlement`] for a caught panic payload.
pub(super) fn drop_payload(payload: PanicPayload) {
    drop_after_settlement(payload);
}

/// Resume a contained callback panic once settlement is complete.
pub(super) fn resume_callback(panic: Option<PanicPayload>) {
    if let Some(payload) = panic {
        resume_unwind(payload);
    }
}
