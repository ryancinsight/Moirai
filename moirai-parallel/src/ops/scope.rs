//! Borrowing parallel scope over the unified scheduler.

use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use moirai_core::error::{ExecutorError, ExecutorResult, TaskError};
use moirai_executor::{HybridExecutor, SchedulerScope, SyncTask, global};

use super::dispatch::completed;

/// Borrowing scope for spawning parallel sub-tasks that may capture non-`'static`
/// references.
///
/// Created by [`scope`]. Each [`Scope::spawn`] call registers a job on the unified
/// scheduler; the scope blocks until every spawned job has completed before the
/// body closure returns, so borrowed data cannot escape the scope.
///
/// This is the Rayon-style `scope` shape, adapted to Moirai's unified hybrid
/// scheduler. Unlike [`join`](super::join), which forks exactly two branches, `scope` allows
/// an arbitrary number of sub-tasks to be spawned and joined within a single
/// region.
pub struct Scope<'scope, 'env: 'scope> {
    lane: Lane<'scope, 'env>,
}

/// A task held for the caller lane.
type CallerTask<'env> = Box<dyn FnOnce() + Send + 'env>;

/// Where a [`Scope`]'s tasks run.
enum Lane<'scope, 'env: 'scope> {
    /// On the unified scheduler.
    Scheduled(&'scope SchedulerScope<'env, SyncTask>),
    /// On the calling thread, because the executor refused the scope while
    /// shutting down. Tasks are held until the body returns and then run in
    /// spawn order, as a scheduled scope only starts them once it flushes, so a
    /// task never runs ahead of body code it may wait on.
    Caller {
        tasks: melinoe::GuardedCell<Vec<CallerTask<'env>>>,
        _scope: PhantomData<&'scope ()>,
    },
}

impl<'scope, 'env: 'scope> Scope<'scope, 'env> {
    /// Spawn a parallel sub-task within this scope.
    ///
    /// The task may borrow values that outlive the scope call. The scope waits
    /// for every spawned task before returning, so borrowed data cannot escape.
    /// A task the scheduler's admission queue turns away runs on the calling
    /// thread instead, so backpressure costs parallelism rather than the task.
    ///
    /// When the executor is shutting down the scope runs on the calling thread,
    /// and its tasks run there in spawn order once the body returns.
    #[inline]
    pub fn spawn<F>(&self, task: F)
    where
        F: FnOnce() + Send + 'env,
    {
        match &self.lane {
            Lane::Scheduled(inner) => {
                // Registration only buffers the job; admission, and any refusal,
                // happens when the scope flushes, and surfaces from `scope`.
                if let Err(error) = inner.spawn(move |_| task()) {
                    unreachable!("invariant: scoped registration cannot fail ({error})");
                }
            }
            Lane::Caller { tasks, .. } => tasks
                .enter(|queued| queued.push(Box::new(task)))
                .expect("invariant: caller scope tasks cannot re-enter"),
        }
    }
}

/// Create a borrowing scope for parallel sub-tasks.
///
/// Within the body closure, [`Scope::spawn`] registers jobs on the unified
/// scheduler. The scope blocks until every spawned job has completed before
/// returning, so tasks may borrow non-`'static` data from the enclosing
/// environment.
///
/// This is the Rayon-style `scope` shape, adapted to Moirai's unified hybrid
/// scheduler.
///
/// # Examples
///
/// ```
/// use moirai_parallel::scope;
///
/// let data: Vec<u64> = (0..1000).collect();
/// use std::sync::atomic::{AtomicU64, Ordering};
///
/// let sum = AtomicU64::new(0);
/// scope(|s| {
///     s.spawn(|| {
///         sum.fetch_add(data.iter().sum::<u64>(), Ordering::Relaxed);
///     });
///     s.spawn(|| {
///         sum.fetch_add(data.len() as u64, Ordering::Relaxed);
///     });
/// });
/// assert_eq!(sum.load(Ordering::Relaxed), data.iter().sum::<u64>() + 1000);
/// ```
///
/// A task cannot borrow a value local to the body, which is dropped before the
/// scheduler runs the buffered task:
///
/// ```compile_fail,E0597
/// moirai_parallel::scope(|s| {
///     let local = vec![7_u8; 8];
///     let borrowed = &local;
///     s.spawn(move || assert_eq!(borrowed[0], 7));
/// });
/// ```
///
/// # Panics
///
/// Panics if a spawned task panicked; [`try_scope`] reports that as an error.
/// A panic in `body` itself propagates once the spawned tasks finish.
#[inline]
pub fn scope<'env, F, R>(body: F) -> R
where
    F: for<'scope> FnOnce(&Scope<'scope, 'env>) -> R,
    R: Send,
{
    completed(try_scope(body), "moirai global executor: scope")
}

/// Create a borrowing scope for parallel sub-tasks, reporting task failures.
///
/// The fallible form of [`scope`]. A shutting-down executor runs the body and
/// every spawned task on the calling thread.
///
/// # Errors
///
/// Returns [`ExecutorError::SpawnFailed`] when a spawned task panicked, on any
/// lane. A shutdown that begins after the body ran does not fail the scope: the
/// executor runs the tasks it refuses on the calling thread.
#[inline]
pub fn try_scope<'env, F, R>(body: F) -> ExecutorResult<R>
where
    F: for<'scope> FnOnce(&Scope<'scope, 'env>) -> R,
    R: Send,
{
    scope_on(global(), body)
}

/// [`try_scope`] against a named executor, so tests can drive a shut-down one.
#[inline]
pub(crate) fn scope_on<'env, F, R>(executor: &'env HybridExecutor, body: F) -> ExecutorResult<R>
where
    F: for<'scope> FnOnce(&Scope<'scope, 'env>) -> R,
    R: Send,
{
    // Only this adapter is generated per body: the lane selection, refusal
    // handling and caller-lane drain below take it as one `dyn` call and are
    // generated once.
    let mut body = Some(body);
    let mut result = None;
    let mut run = |scope: &Scope<'_, 'env>| {
        let body = body.take().expect("invariant: the scope body runs once");
        result = Some(body(scope));
    };
    scope_erased(executor, &mut run)?;
    Ok(result.expect("invariant: a completed scope ran its body"))
}

/// Body of [`scope_on`], over the body erased to `dyn`. `run` is called at
/// most once, and exactly once when this returns `Ok`.
fn scope_erased<'env>(
    executor: &'env HybridExecutor,
    run: &mut dyn for<'scope> FnMut(&Scope<'scope, 'env>),
) -> ExecutorResult<()> {
    let mut ran = false;
    let scheduled = executor.scope::<SyncTask, _>(|inner| {
        let scope = Scope {
            lane: Lane::Scheduled(inner),
        };
        ran = true;
        run(&scope);
        ExecutorResult::Ok(())
    });
    match scheduled {
        Ok(()) => {
            debug_assert!(ran, "invariant: a completed scope ran its body");
            Ok(())
        }
        // The executor refuses a shutting-down scope before running the body,
        // so nothing has run yet and the whole scope can run here.
        Err(ExecutorError::ShuttingDown) if !ran => {
            let scope = Scope {
                lane: Lane::Caller {
                    tasks: melinoe::GuardedCell::new(Vec::new()),
                    _scope: PhantomData,
                },
            };
            // As a scheduled scope does, run the spawned tasks even when the
            // body panics, then propagate the body's panic.
            let result = catch_unwind(AssertUnwindSafe(|| run(&scope)));
            let Lane::Caller { tasks, .. } = scope.lane else {
                unreachable!("invariant: a caller scope stays on the caller");
            };
            let mut panicked = false;
            for task in tasks.into_inner() {
                panicked |= catch_unwind(AssertUnwindSafe(task)).is_err();
            }
            match result {
                Err(payload) => resume_unwind(payload),
                Ok(()) if panicked => Err(ExecutorError::SpawnFailed(TaskError::Panicked)),
                Ok(()) => Ok(()),
            }
        }
        Err(error) => Err(error),
    }
}
