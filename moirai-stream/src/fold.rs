//! State ownership independent of scheduling.
use crate::try_fold_async;
use core::num::NonZeroUsize;
use futures_core::Stream;

/// A left fold with one owned accumulator and a concrete mutable step.
///
/// The step can borrow data. Neither driver clones the state or stores
/// an item history. Operations run in delivery order, so a successful
/// prefix of length k gives exactly k state transitions.
///
/// # Examples
///
/// ```
/// use moirai_stream::Fold;
/// use core::num::NonZeroUsize;
/// let recipe = || Fold::new(0, |s: &mut i32, digit| {
///     *s = 10 * *s + digit;
///     Ok::<_, ()>(())
/// });
/// assert_eq!(recipe().run([3, 1, 4]), Ok(314));
/// let stream = futures::stream::iter([3, 1, 4]);
/// let future = recipe().consume(stream, NonZeroUsize::MIN);
/// assert_eq!(futures::executor::block_on(future), Ok(314));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Fold<State, Step> {
    state: State,
    step: Step,
}

impl<State, Step> Fold<State, Step> {
    /// Bind an initial state to a fallible step without touching a source.
    #[inline]
    pub const fn new(state: State, step: Step) -> Self {
        Self { state, step }
    }

    /// Apply the step sequentially with the iterator's native traversal.
    ///
    /// # Errors
    /// Return the first step failure without requesting another item.
    #[inline]
    pub fn run<I, E>(mut self, input: I) -> Result<State, E>
    where
        I: IntoIterator,
        Step: FnMut(&mut State, I::Item) -> Result<(), E>,
    {
        input
            .into_iter()
            .try_for_each(|item| (self.step)(&mut self.state, item))?;
        Ok(self.state)
    }

    /// Apply the same step to a possibly pinned, pending or infinite stream.
    /// Yield after each `budget` successful steps. Dropping the returned
    /// future drops the owned stream, accumulator and step.
    ///
    /// # Errors
    /// Return the first step failure without polling the source again.
    #[inline]
    pub async fn consume<S, E>(self, source: S, budget: NonZeroUsize) -> Result<State, E>
    where
        S: Stream,
        Step: FnMut(&mut State, S::Item) -> Result<(), E>,
    {
        let mut step = self.step;
        try_fold_async(
            source,
            self.state,
            budget,
            async |state: &mut State, item: S::Item| step(state, item),
        )
        .await
    }
}
