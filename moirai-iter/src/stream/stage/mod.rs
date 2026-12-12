//! Type-selected bounded execution over borrowed data.
mod policy;
pub use policy::{Inline, Local, Plan, Scheduled, Scoped};
mod scoped;
pub use scoped::StageError;

use super::{retained_buffered, retained_unordered};
use core::{future::Future, num::NonZeroUsize};
use futures_core::Stream;
use futures_util::{StreamExt, future::Either};

/// A bounded stage. Choose input order for a stateful fold or completion
/// order for independent work. Use `enumerate` before mapping when the
/// sink needs the original position in completion order.
///
/// # Examples
///
/// ```
/// use core::num::NonZeroUsize;
/// use moirai_iter::stream::{Stage,Fold};
/// let pair=NonZeroUsize::new(2).expect("positive");
/// let factors=[2,3,5];
/// let source=futures::stream::iter(factors.iter());
/// let results=Stage::ordered(pair).map(source,|&x|async move{x*x});
/// let sum=Fold::new(0,|s:&mut i32,x|{*s+=x;Ok::<_,()>(())});
/// assert_eq!(futures::executor::block_on(sum.consume(results,pair)),Ok(38));
/// ```
#[derive(Debug, Copy, Clone)]
pub struct Stage<const ORDERED: bool> {
    limit: NonZeroUsize,
}

impl Stage<true> {
    /// Preserve input order, counting completed results against the limit.
    pub const fn ordered(limit: NonZeroUsize) -> Self {
        Self::bounded(limit)
    }
}
impl Stage<false> {
    /// Emit as work completes, breaking simultaneous ties by delivery order.
    pub const fn completion(limit: NonZeroUsize) -> Self {
        Self::bounded(limit)
    }
}

impl<const ORDERED: bool> Stage<ORDERED> {
    pub(super) const fn bounded(limit: NonZeroUsize) -> Self {
        Self { limit }
    }

    /// Map borrowed futures concurrently on the polling task. Admission
    /// is lazy and at most `limit` inputs await delivery at each stage.
    /// Dropping the stream cancels all retained futures. No job is detached.
    /// A failure carried by an output is observed in the selected order.
    /// Use a fallible [fold](super::Fold) to stop at that output.
    #[inline]
    pub fn map<S, F, Fut>(self, source: S, work: F) -> impl Stream<Item = Fut::Output> + Unpin
    where
        S: Stream,
        F: FnMut(S::Item) -> Fut,
        Fut: Future,
    {
        let futures = source.map(work);
        if ORDERED {
            Either::Left(retained_buffered(futures, self.limit.get()))
        } else {
            Either::Right(retained_unordered(futures, self.limit.get()))
        }
    }
}
