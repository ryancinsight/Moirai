//! Placement and ordering are independent type parameters. Each policy
//! requires only the ownership and thread-safety its driver needs.
mod asynchronous;
mod iterator;
mod terminal;

use super::Stage;

/// Sequential iterator work on the caller. Only one item is ever active.
#[derive(Debug, Clone, Copy, Default)]
pub struct Inline;

/// Borrowing asynchronous work polled on the consumer.
#[derive(Debug, Clone, Copy, Default)]
pub struct Local;

/// Borrowing parallel work on a scheduler class such as SyncTask or BlockingTask.
#[derive(Debug, Clone, Copy, Default)]
pub struct Scoped<C>(pub C);

/// Owned asynchronous work on the worker pool, even with one credit.
#[derive(Debug, Clone, Copy, Default)]
pub struct Scheduled;

/// A bounded stage specialized for one execution policy.
#[derive(Debug, Clone, Copy)]
pub struct Plan<P, const ORDERED: bool> {
    stage: Stage<ORDERED>,
    policy: P,
}

impl<const ORDERED: bool> Stage<ORDERED> {
    /// Select [Inline], [Scoped], [Local] or [Scheduled] for fallible mapping.
    /// The first error in delivery order ends the stage. A slow earlier
    /// item can delay an ordered error. Use completion order for independent work.
    ///
    /// # Examples
    ///
    /// ```
    /// use moirai_iter::stream::{Scheduled, Stage};
    /// use futures::{stream,StreamExt};
    /// let stage=Stage::ordered(core::num::NonZeroUsize::new(2).expect("positive"));
    /// let mapped=stage.with(Scheduled).try_map(stream::iter([3,5]),|x|async move {
    ///     Ok::<_,()>(x*x)
    /// });
    /// let values=futures::executor::block_on(mapped.collect::<Vec<_>>());
    /// assert_eq!(values.into_iter().collect::<Result<Vec<_>,_>>().expect("squares"), [9,25]);
    /// ```
    #[inline]
    pub const fn with<P>(self, policy: P) -> Plan<P, ORDERED> {
        Plan {
            stage: self,
            policy,
        }
    }
}
