//! One coordinator on the terminal caller, two nested borrowing scopes.
use super::{CancellationToken, PipelineError, control::Control, node::Output};
use moirai_executor::{BlockingTask, HybridExecutor, SchedulerScope, SyncTask};
use std::{
    panic::{AssertUnwindSafe, catch_unwind},
    task::Poll,
};

pub struct Run<'call, 'jobs, E> {
    pub blocking: &'call SchedulerScope<'jobs, BlockingTask>,
    pub compute: &'call SchedulerScope<'jobs, SyncTask>,
    pub control: &'jobs Control<E>,
}

pub trait Pump<E>: Output {
    /// Fill available credits recursively. With demand, also take one
    /// deliverable item, or report exhaustion after every producer drains.
    fn poll<'jobs, const ORDERED: bool>(
        &'jobs self,
        run: &Run<'_, 'jobs, E>,
        demand: bool,
    ) -> Poll<Option<(usize, Self::Item)>>;
}

pub fn run<P: Pump<E>, E: Send, const ORDERED: bool>(
    pool: &HybridExecutor,
    plan: P,
    token: CancellationToken,
    mut sink: impl FnMut((usize, P::Item)) -> Result<(), E>,
) -> Result<(), PipelineError<E>> {
    let control = Control::new(token);
    let result = pool.scope::<BlockingTask, _>(|blocking| {
        let inner = pool.scope::<SyncTask, _>(|compute| {
            let run = Run {
                blocking,
                compute,
                control: &control,
            };
            // Signal before either join even when source or sink unwinds.
            control.record(catch_unwind(AssertUnwindSafe(|| {
                while !control.token.is_cancelled() {
                    let item = plan.poll::<ORDERED>(&run, true);
                    if control.token.is_cancelled() {
                        break;
                    }
                    match item {
                        Poll::Ready(Some((index, value))) => {
                            if let Err(source) = sink((index, value)) {
                                control.fail(PipelineError::Item { index, source });
                            }
                        }
                        Poll::Ready(None) => break,
                        Poll::Pending => {
                            compute.cooperate(|interval| control.wait(interval));
                        }
                    }
                }
            })));
            Ok(())
        });
        if inner.is_err() {
            control.token.cancel();
        }
        inner
    });
    if let Err(error) = result {
        control.fail(PipelineError::Executor(error));
    }
    control.finish()
}
