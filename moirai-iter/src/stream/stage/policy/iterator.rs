//! Iterator policies use the same failure boundary as streams.
use super::{Inline, Plan, Scoped, terminal::Through};
use crate::stream::StageError;
use moirai_executor::WorkClass;

impl<const ORDERED: bool> Plan<Inline, ORDERED> {
    /// Run a mutable mapper lazily, without allocating stage storage.
    #[inline]
    pub fn try_map<I, F, T, E>(
        self,
        source: I,
        mut work: F,
    ) -> impl Iterator<Item = Result<T, StageError<E>>>
    where
        I: IntoIterator,
        F: FnMut(I::Item) -> Result<T, E>,
    {
        Through(Some(
            source
                .into_iter()
                .map(move |x| work(x).map_err(StageError::Item)),
        ))
    }
}

impl<C: WorkClass, const ORDERED: bool> Plan<Scoped<C>, ORDERED> {
    /// Join each borrowed window on the selected worker class before delivery.
    ///
    /// # Panics
    /// A mapper panic resumes on the caller after the window joins.
    #[inline]
    pub fn try_map<I, F, T, E>(
        self,
        source: I,
        work: F,
    ) -> impl Iterator<Item = Result<T, StageError<E>>>
    where
        I: IntoIterator,
        I::Item: Send,
        F: Fn(I::Item) -> Result<T, E> + Sync,
        T: Send,
        E: Send,
    {
        Through(Some(self.stage.scoped(self.policy.0, source, work)))
    }
}
