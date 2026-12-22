//! Terminal result publication shared by every spawn path.
//!
//! Settlement order is fixed for synchronous, blocking, detached, and async
//! tasks alike: record metrics, publish the result handle, then run the
//! lifecycle notification that registry waiters (`wait_for_task`) observe.
//! A waiter woken by that notification can therefore always collect the
//! result. Both channels are attempted before a panic from either reaches the
//! caller, and caught panic payloads are destroyed only after both settle.
//!
//! Only handing a value to its handle is generic over the output type;
//! settlement, notification, payload disposal, and panic resumption are shared
//! non-generic code. A scheduled closure reaches settlement through the
//! [`SpawnedBody`] table, so each closure type compiles only that table's
//! three small functions and its job.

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

/// The outcome a scheduled closure publishes to its handle.
#[derive(Clone, Copy)]
pub(super) enum Outcome {
    /// The closure returned; its value is published.
    Completed,
    /// The closure, or the destruction of its captures, panicked.
    Panicked,
    /// Cancellation was honored before the closure ran.
    Cancelled,
}

/// A scheduled closure and the handle its result publishes to.
///
/// Settlement ([`run_spawned`]) drives every closure through this table, one
/// dynamic call to run or discard it and one to publish, so the lifecycle,
/// metrics, and panic handling compile once for every closure type.
pub(super) trait SpawnedBody {
    /// Run the closure and keep its value for publication.
    fn run(&mut self);
    /// Destroy the closure without running it.
    fn discard(&mut self);
    /// Publish `outcome` to the handle, or destroy a value nobody collects,
    /// returning a panic raised doing so.
    fn publish(&mut self, outcome: Outcome) -> Option<PanicPayload>;
}

/// A closure and the handle its value publishes to.
pub(super) struct Spawned<F, T> {
    func: Option<F>,
    output: SpawnedOutput<T>,
}

/// A closure's value once it ran, and the sender of its handle.
///
/// Publication touches only this half, so it compiles once per output type
/// rather than once per closure.
struct SpawnedOutput<T> {
    value: Option<T>,
    sender: Option<TaskResultSender<T>>,
}

impl<F, T> Spawned<F, T> {
    #[inline]
    pub(super) const fn new(func: F, sender: Option<TaskResultSender<T>>) -> Self {
        Self {
            func: Some(func),
            output: SpawnedOutput {
                value: None,
                sender,
            },
        }
    }
}

impl<F: FnOnce() -> T, T> SpawnedBody for Spawned<F, T> {
    #[inline]
    fn run(&mut self) {
        if let Some(func) = self.func.take() {
            self.output.value = Some(func());
        }
    }

    fn discard(&mut self) {
        drop(self.func.take());
    }

    #[inline]
    fn publish(&mut self, outcome: Outcome) -> Option<PanicPayload> {
        self.output.publish(outcome)
    }
}

impl<T> SpawnedOutput<T> {
    #[inline(never)]
    fn publish(&mut self, outcome: Outcome) -> Option<PanicPayload> {
        let result = match outcome {
            // `run` stored the value before settlement reported completion.
            Outcome::Completed => self.value.take().ok_or(TaskError::Panicked),
            Outcome::Panicked => Err(TaskError::Panicked),
            Outcome::Cancelled => Err(TaskError::Cancelled),
        };
        send_caught(self.sender.take(), result)
    }
}

/// Run a scheduled closure unless cancellation was requested while it was
/// queued, then record, publish, and notify its end.
///
/// A closure that runs has its panic contained; the lifecycle receipt carries
/// the execution time and notifies waiters only after the result is
/// published, and a panic, captures' destructors included, publishes the task
/// failed together with its completion.
///
/// A closure that cancellation kept from running has its captures destroyed
/// under an unwind guard before the lifecycle publishes its outcome, so a
/// waiter never observes the task settled while the captures are still alive.
/// A capture destructor panic reports `TaskError::Panicked` and the lifecycle
/// records the task failed; either way it records that the body never ran.
pub(super) fn run_spawned(
    lifecycle: TaskLifecycleToken<SchedulerStateLease>,
    worker_id: usize,
    body: &mut dyn SpawnedBody,
    metrics: &ExecutorMetrics,
) {
    match lifecycle.start_unless_cancelled(worker_id) {
        Ok(running) => {
            let panic = catch_unwind(AssertUnwindSafe(|| body.run())).err();
            let completion = running.finish(panic.is_some());
            let outcome = if panic.is_some() {
                metrics.record_task_failed();
                Outcome::Panicked
            } else {
                metrics.record_task_completed(completion.duration());
                Outcome::Completed
            };
            settle_spawned(body, outcome, panic, completion);
        }
        Err(lifecycle) => {
            let panic = catch_unwind(AssertUnwindSafe(|| body.discard())).err();
            let completion = lifecycle.settle_unstarted(panic.is_some());
            let outcome = if panic.is_some() {
                metrics.record_task_failed();
                Outcome::Panicked
            } else {
                // Record before publishing so a joiner observes the counter
                // as soon as the handle resolves.
                metrics.record_task_cancelled();
                Outcome::Cancelled
            };
            settle_spawned(body, outcome, panic, completion);
        }
    }
}

/// Publish and notify the recorded end of a scheduled closure.
///
/// A panic raised while publishing or notifying resumes only after both
/// channels have settled and the body's own panic payload has been dropped.
fn settle_spawned(
    body: &mut dyn SpawnedBody,
    outcome: Outcome,
    panic_payload: Option<PanicPayload>,
    completion: TaskCompletion,
) {
    let callback_panic = notify_published(body.publish(outcome), Some(completion));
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
    notify_published(send_caught(sender, result), completion)
}

/// Hand `result` to its handle, or destroy it when nobody collects it;
/// return a panic raised doing so.
fn send_caught<T>(
    sender: Option<TaskResultSender<T>>,
    result: Result<T, TaskError>,
) -> Option<PanicPayload> {
    catch_unwind(AssertUnwindSafe(move || match sender {
        Some(sender) => sender.send(result),
        None => drop(result),
    }))
    .err()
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
