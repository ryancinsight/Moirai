//! Bounded, indexed pipelines on the existing Moirai scheduler.
//!
//! The caller pulls the source and runs the sink. A stage admits at most
//! its capacity, including unfinished work and completed outputs waiting for
//! delivery. Jobs borrow their inputs and join before the terminal returns.
//! Place blocking I/O inside a blocking stage. Iterator pulls and callbacks
//! must make independent progress or observe cancellation themselves.
//!
//! ```
//! use moirai_iter::pipeline::{source, BlockingTask, SyncTask};
//! use core::num::NonZeroUsize;
//! let two = NonZeroUsize::new(2).expect("positive");
//! let rows = ["21", "13", "34"];
//! let mut out = Vec::new();
//! source(&rows)
//!     .workers(two).stage(BlockingTask, two, |s| s.parse::<usize>())
//!     .workers(two).stage(SyncTask, two, |n| Ok(n * 2))
//!     .ordered()
//!     .try_for_each(|entry| { out.push(entry); Ok(()) })
//!     .expect("valid inputs");
//! assert_eq!(out, [(0,42), (1,26), (2,68)]);
//! ```
mod chain;
mod control;
mod drive;
mod node;
mod window;

pub use chain::{Pipeline, StageClass, Workers, source};
pub use control::{CancellationToken, PipelineError};
pub use moirai_executor::{BlockingTask, SyncTask};
