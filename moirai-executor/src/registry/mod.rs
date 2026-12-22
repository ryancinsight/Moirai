//! Task registry for tracking and managing task lifecycle.

pub(crate) mod diagnostics;
mod directory;
mod fan_out;
#[allow(clippy::module_inception)]
pub(crate) mod registry;
mod retained;
#[cfg(test)]
mod retained_tests;
mod retention;
#[cfg(test)]
mod retention_tests;
pub(crate) mod state;
#[cfg(test)]
mod tests;
pub(crate) mod token;
#[cfg(test)]
mod token_tests;
#[cfg(test)]
mod waiter_tests;
mod waker_slot;

pub(crate) use registry::CancelOutcome;
pub use registry::TaskRegistry;
pub(crate) use retained::{OwnedTask, RetainHeader, RetainVTable, RetainedCell, RetainedTask};
pub use retention::RetentionPolicy;
pub(crate) use token::{
    OwnedStateLease, RunningTaskToken, SchedulerStateLease, StateLease, TaskCompletion,
    TaskLifecycleToken,
};
