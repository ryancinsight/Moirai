//! Fallible streaming reductions in native or asynchronous contexts.
#![no_std]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

mod cooperative;
mod fold;
pub use cooperative::try_fold_async;
pub use fold::Fold;
