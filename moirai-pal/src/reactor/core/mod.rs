//! The [`IoReactor`]: its type definitions, lifecycle, fd registration,
//! readiness dispatch, and waker registration, each in its own leaf module.

mod event_dispatch;
mod fd_registration;
mod lifecycle;
mod types;
mod waiters;
mod waker_registration;

pub(crate) use types::RegisteredFd;
pub use types::{FdInfo, FdKey, IoReactor};
#[cfg(any(unix, windows))]
pub(crate) use waiters::WaiterSet;
