//! Both asynchronous modes use the same pinned slots and delivery policy.
use super::{Local, Plan, Scheduled, terminal::Through};
use crate::stream::{StageError, spawn_on_scheduler};
use core::future::Future;
use futures_core::Stream;
use futures_util::{FutureExt, StreamExt};
use moirai_core::{ExecutorError, TaskError};
use std::panic::{AssertUnwindSafe, resume_unwind};

// Keep a caught panic in its slot just like any other terminal outcome.
// Do not resume inside slot polling: a later slot can finish before the head.
type Outcome<T, E> = Result<T, std::thread::Result<StageError<E>>>;

#[inline]
fn classify<T, E>(outcome: std::thread::Result<Result<T, E>>) -> Outcome<T, E> {
    outcome
        .map_err(Err)?
        .map_err(|error| Ok(StageError::Item(error)))
}

#[inline]
fn deliver<T, E>(
    items: impl Stream<Item = Outcome<T, E>> + Unpin,
) -> impl Stream<Item = Result<T, StageError<E>>> + Unpin {
    Through(Some(items))
        .map(|item| item.map_err(|failure| failure.unwrap_or_else(|panic| resume_unwind(panic))))
}

impl<const ORDERED: bool> Plan<Local, ORDERED> {
    /// Poll borrowed futures locally. Dropping the stream drops active futures.
    ///
    /// # Panics
    /// A future poll panic resumes at delivery after retiring the stream.
    #[inline]
    pub fn try_map<S, F, Fut, T, E>(
        self,
        source: S,
        mut work: F,
    ) -> impl Stream<Item = Result<T, StageError<E>>> + Unpin
    where
        S: Stream,
        F: FnMut(S::Item) -> Fut,
        Fut: Future<Output = Result<T, E>>,
    {
        deliver(self.stage.map(source, move |item| {
            AssertUnwindSafe(work(item)).catch_unwind().map(classify)
        }))
    }
}

impl<const ORDERED: bool> Plan<Scheduled, ORDERED> {
    /// Construct futures on the caller and poll them on scheduler workers.
    /// Dropping the stream requests cancellation of every queued or suspended
    /// item. A poll already in progress can finish. Cancellation never blocks
    /// the caller waiting for a worker.
    ///
    /// # Panics
    /// A future poll panic resumes at delivery. A panic constructing a
    /// future unwinds immediately. Both retire all remaining slots.
    #[inline]
    pub fn try_map<S, F, Fut, T, E>(
        self,
        source: S,
        mut work: F,
    ) -> impl Stream<Item = Result<T, StageError<E>>> + Unpin
    where
        S: Stream,
        F: FnMut(S::Item) -> Fut,
        Fut: Future<Output = Result<T, E>> + Send + 'static,
        T: Send + 'static,
        E: Send + 'static,
    {
        deliver(self.stage.map(source, move |x| {
            let (mut handle, admitted) =
                spawn_on_scheduler(AssertUnwindSafe(work(x)).catch_unwind());
            async move {
                admitted.map_err(|error| Ok(StageError::Executor(error)))?;
                let outcome = handle.rx.recv().await.map_err(|()| {
                    Ok(StageError::Executor(ExecutorError::SpawnFailed(
                        TaskError::Cancelled,
                    )))
                })?;
                classify(outcome)
            }
        }))
    }
}
