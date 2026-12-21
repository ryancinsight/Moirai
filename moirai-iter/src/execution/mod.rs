//! Execution contexts for different iterator strategies.

pub mod async_ctx;
pub mod base;
mod error;
pub mod hybrid;
pub mod parallel;

#[cfg(test)]
mod tests;

pub use async_ctx::AsyncContext;
pub use base::{ExecutionBase, ExecutionContext};
pub use error::ExecutionError;
pub(crate) use error::infallible;
pub use hybrid::{ExecutionStrategy, HybridConfig, HybridContext, PerformanceHistory};
pub use parallel::ParallelContext;
