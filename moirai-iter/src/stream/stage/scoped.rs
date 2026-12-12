//! Bounded borrowing jobs on the unified Moirai scheduler.
use super::Stage;
use moirai_core::ExecutorError;
use moirai_executor::{WorkClass, global};
use std::{
    collections::VecDeque,
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::Mutex,
};

/// A stage failed to schedule or an application step failed.
#[derive(Debug)]
pub enum StageError<E> {
    /// The scheduler rejected this window.
    Executor(ExecutorError),
    /// First failure in the requested delivery order.
    Item(E),
}

impl<const ORDERED: bool> Stage<ORDERED> {
    /// Pull and dispatch one bounded window on demand. Flush each job
    /// before pulling again so upstream reading can overlap admitted work.
    /// The scheduler joins the whole window before any item is returned.
    /// No worker waits on a downstream consumer. The next window starts
    /// only after all current outputs have been consumed.
    ///
    /// A blocking stage yields its first item before filling full windows.
    /// This lets the downstream compute stage start as soon as the first
    /// read completes, even with equal stage capacities. Later synchronous
    /// pulls must progress independently of the sink. For a producer that
    /// can suspend while waiting for the sink, use [Stage::map].
    ///
    /// A failed output ends delivery. Up to `limit` jobs can already have
    /// run in its window. Dropping the iterator discards buffered outputs.
    /// Use `SyncTask` for CPU work and `BlockingTask` for blocking I/O.
    ///
    /// # Panics
    /// Propagates a mapper panic on the caller after the scope drains.
    ///
    /// # Examples
    ///
    /// ```
    /// use moirai_executor::SyncTask;
    /// use moirai_iter::stream::Stage;
    /// let size=core::num::NonZeroUsize::new(2).expect("positive");
    /// let data=[1,2,3];
    /// let mut items=Stage::ordered(size).scoped(SyncTask,&data,|&x|Ok::<_,()>(x*2));
    /// assert_eq!(items.next().expect("first").expect("success"),2);
    /// ```
    pub fn scoped<C, I, F, U, E>(
        self,
        _class: C,
        source: I,
        work: F,
    ) -> impl Iterator<Item = Result<U, StageError<E>>>
    where
        C: WorkClass,
        I: IntoIterator,
        I::Item: Send,
        F: Fn(I::Item) -> Result<U, E> + Sync,
        U: Send,
        E: Send,
    {
        let mut input = source.into_iter().fuse();
        let mut outputs = VecDeque::new();
        let mut done = false;
        // Stagger read and compute boundaries by one item. For capacities
        // above one the next read window overlaps the preceding computation.
        let mut width = if C::USES_BLOCKING_LANE {
            1
        } else {
            self.limit.get()
        };
        std::iter::from_fn(move || {
            if done {
                return None;
            }
            if outputs.is_empty() {
                let first = input.next()?;
                let batch = Mutex::new(core::mem::take(&mut outputs));
                // Only the caller advances the source. The lock covers a
                // single publication and is never held across user code.
                let publish = &batch;
                let apply = &work;
                let result = global().scope::<C, _>(|scope| {
                    let window = core::iter::once(first).chain(input.by_ref()).take(width);
                    for (index, item) in window.enumerate() {
                        scope.spawn(move |_| {
                            let value = catch_unwind(AssertUnwindSafe(|| apply(item)));
                            publish
                                .lock()
                                .expect("publication lock")
                                .push_back((index, value));
                        })?;
                        scope.flush()?;
                    }
                    Ok(())
                });
                width = self.limit.get();
                outputs = batch.into_inner().expect("joined window");
                // Never hide a panic behind an earlier application error
                // or an abandoned partial window.
                if let Some(at) = outputs.iter().position(|(_, item)| item.is_err()) {
                    done = true;
                    if let Some((_, Err(payload))) = outputs.remove(at) {
                        resume_unwind(payload);
                    }
                }
                if let Err(error) = result {
                    done = true;
                    return Some(Err(StageError::Executor(error)));
                }
                if ORDERED {
                    // Each joined job publishes exactly one unique index
                    // in 0..len. Every swap fixes at least one position.
                    for here in 0..outputs.len() {
                        while outputs[here].0 != here {
                            let dest = outputs[here].0;
                            outputs.swap(here, dest);
                        }
                    }
                }
            }
            let (_, result) = outputs.pop_front().expect("at least one joined output");
            let value = result.unwrap_or_else(|panic| resume_unwind(panic));
            done = value.is_err();
            Some(value.map_err(StageError::Item))
        })
    }
}
