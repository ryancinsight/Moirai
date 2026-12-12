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
mod control;
mod drive;
mod node;
mod window;

pub use control::{CancellationToken, PipelineError};
use core::{cell::RefCell, num::NonZeroUsize};
use drive::Pump;
pub use moirai_executor::{BlockingTask, SyncTask};
use moirai_executor::{HybridExecutor, WorkClass, global};
use node::{Input, Node, Output, Parallel, Serial};
use std::sync::Mutex;

/// Synchronous pipeline placement. Use [crate::stream::Stage] for futures.
pub trait StageClass: WorkClass {}
impl StageClass for BlockingTask {}
impl StageClass for SyncTask {}

/// A lazy chain. The order policy applies to every stage, including
/// delivery into a stateful downstream closure.
#[must_use = "a pipeline does no work until consumed"]
pub struct Pipeline<'pool, P, const ORDERED: bool = true> {
    plan: P,
    token: Option<CancellationToken>,
    pool: Option<&'pool HybridExecutor>,
}

/// Index an input lazily from zero. The iterator itself stays on the caller.
pub fn source<I: IntoIterator>(input: I) -> Pipeline<'static, Input<I::IntoIter>> {
    Pipeline {
        plan: Input(RefCell::new(input.into_iter().enumerate().fuse())),
        token: None,
        pool: None,
    }
}

impl<'pool, P: Output, const ORDERED: bool> Pipeline<'pool, P, ORDERED> {
    /// Select an existing pool instead of the process-wide executor.
    pub fn on(self, pool: &HybridExecutor) -> Pipeline<'_, P, ORDERED> {
        Pipeline {
            plan: self.plan,
            token: self.token,
            pool: Some(pool),
        }
    }

    /// Share a stop signal across the source, stages and terminal.
    /// A stage or sink failure also cancels this token.
    pub fn with_cancellation(mut self, token: &CancellationToken) -> Self {
        self.token = Some(token.clone());
        self
    }

    fn order<const O: bool>(self) -> Pipeline<'pool, P, O> {
        Pipeline {
            plan: self.plan,
            token: self.token,
            pool: self.pool,
        }
    }
    /// Deliver in source order, reserving space for a stalled head.
    pub fn ordered(self) -> Pipeline<'pool, P, true> {
        self.order()
    }
    /// Deliver each stage in publication order with original source indices.
    pub fn unordered(self) -> Pipeline<'pool, P, false> {
        self.order()
    }

    /// Limit concurrency on the **next** stage. That stage accepts a
    /// shared closure. Use a pure mapper for scheduling-independent values.
    /// The number of active jobs also respects capacity and available lanes.
    pub fn workers(self, workers: NonZeroUsize) -> Workers<'pool, P, ORDERED> {
        Workers {
            pipeline: self,
            workers,
        }
    }

    /// Append a mutable stage with one active worker. Call [Self::workers]
    /// first to opt into concurrent invocation of a shared closure.
    /// A capacity bounds all inputs admitted but not yet forwarded.
    pub fn stage<C, F, U, E>(
        self,
        class: C,
        capacity: NonZeroUsize,
        work: F,
    ) -> Pipeline<'pool, Node<P, Serial<F>, C, U>, ORDERED>
    where
        C: StageClass,
        F: FnMut(P::Item) -> Result<U, E> + Send,
        U: Send,
        E: Send,
    {
        Pipeline {
            plan: Node::new(
                self.plan,
                Serial(Mutex::new(work)),
                class,
                capacity,
                NonZeroUsize::MIN,
            ),
            token: self.token,
            pool: self.pool,
        }
    }

    /// Run the chain and deliver indexed values on this thread.
    ///
    /// # Errors
    /// Returns the first observed application failure, scheduler failure or
    /// explicit cancellation. Already-running callbacks may finish.
    ///
    /// # Panics
    /// Resumes a callback panic on the caller after all jobs join.
    pub fn try_for_each<E: Send>(
        self,
        sink: impl FnMut((usize, P::Item)) -> Result<(), E>,
    ) -> Result<(), PipelineError<E>>
    where
        P: Pump<E>,
    {
        drive::run::<P, E, ORDERED>(
            self.pool.unwrap_or_else(|| global()),
            self.plan,
            self.token.unwrap_or_default(),
            sink,
        )
    }
}

/// A pipeline awaiting a parallel stage with an explicit job limit.
#[must_use = "append a stage to apply the worker limit"]
pub struct Workers<'pool, P, const ORDERED: bool> {
    pipeline: Pipeline<'pool, P, ORDERED>,
    workers: NonZeroUsize,
}

impl<'pool, P: Output, const ORDERED: bool> Workers<'pool, P, ORDERED> {
    /// Append a concurrent stage. Outputs retain the original source index.
    pub fn stage<C: StageClass, F, U: Send, E: Send>(
        self,
        class: C,
        capacity: NonZeroUsize,
        work: F,
    ) -> Pipeline<'pool, Node<P, Parallel<F>, C, U>, ORDERED>
    where
        F: Fn(P::Item) -> Result<U, E> + Sync,
    {
        Pipeline {
            plan: Node::new(
                self.pipeline.plan,
                Parallel(work),
                class,
                capacity,
                self.workers,
            ),
            token: self.pipeline.token,
            pool: self.pipeline.pool,
        }
    }
}
