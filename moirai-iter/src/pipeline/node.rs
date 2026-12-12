//! A heterogeneous chain. Only the coordinator traverses the graph.
use super::{
    PipelineError,
    control::Completion,
    drive::{Pump, Run},
    window::Window,
};
use moirai_executor::WorkClass;
use std::{
    cell::RefCell,
    iter::{Enumerate, Fuse},
    num::NonZeroUsize,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::Mutex,
    task::Poll,
};

pub trait Output {
    type Item;
}
pub struct Input<I>(pub RefCell<Fuse<Enumerate<I>>>);
impl<I: Iterator> Output for Input<I> {
    type Item = I::Item;
}
impl<I: Iterator, E> Pump<E> for Input<I> {
    fn poll<'jobs, const ORDERED: bool>(
        &'jobs self,
        run: &Run<'_, 'jobs, E>,
        demand: bool,
    ) -> Poll<Option<(usize, I::Item)>> {
        if demand && !run.control.token.is_cancelled() {
            Poll::Ready(self.0.borrow_mut().next())
        } else {
            Poll::Pending
        }
    }
}

pub struct Serial<F>(pub Mutex<F>);
pub struct Parallel<F>(pub F);

trait Apply<I, U, E>: Sync {
    fn apply(&self, input: I) -> Result<U, E>;
}
impl<I, U, E, F: FnMut(I) -> Result<U, E> + Send> Apply<I, U, E> for Serial<F> {
    #[inline]
    fn apply(&self, input: I) -> Result<U, E> {
        self.0.lock().expect("serial stage")(input)
    }
}
impl<I, U, E, F: Fn(I) -> Result<U, E> + Sync> Apply<I, U, E> for Parallel<F> {
    #[inline]
    fn apply(&self, input: I) -> Result<U, E> {
        (self.0)(input)
    }
}

pub struct Node<P, F, C, U> {
    upstream: P,
    work: F,
    _class: C,
    capacity: NonZeroUsize,
    workers: NonZeroUsize,
    queue: Mutex<Window<U>>,
}
impl<P, F, C, U> Node<P, F, C, U> {
    pub fn new(
        upstream: P,
        work: F,
        class: C,
        capacity: NonZeroUsize,
        workers: NonZeroUsize,
    ) -> Self {
        Self {
            upstream,
            work,
            _class: class,
            capacity,
            workers,
            queue: Mutex::new(Window::new()),
        }
    }
}

impl<P, F, C, U> Output for Node<P, F, C, U> {
    type Item = U;
}

impl<P, F, C, U, E> Pump<E> for Node<P, F, C, U>
where
    P: Pump<E>,
    P::Item: Send,
    U: Send,
    E: Send,
    F: Apply<P::Item, U, E>,
    C: WorkClass,
{
    fn poll<'jobs, const ORDERED: bool>(
        &'jobs self,
        run: &Run<'_, 'jobs, E>,
        demand: bool,
    ) -> Poll<Option<(usize, U)>> {
        let control = run.control;
        let mut exhausted = false;
        let queue = &self.queue;
        let work = &self.work;
        while !control.token.is_cancelled() {
            // Only the caller consumes credits. Publication cannot make an
            // observed free credit disappear while the upstream is polled.
            let available = queue
                .lock()
                .expect("window")
                .can_start::<ORDERED>(self.capacity.get(), self.workers.get());
            let item = self.upstream.poll::<ORDERED>(run, available);
            let (index, input) = match item {
                Poll::Ready(Some(item)) => item,
                Poll::Ready(None) => {
                    exhausted = true;
                    break;
                }
                Poll::Pending => break,
            };
            if control.token.is_cancelled() {
                break;
            }
            queue.lock().expect("window").reserve::<ORDERED>();
            let completion = Completion(Some(control));
            let job = move |_| {
                completion.publish(catch_unwind(AssertUnwindSafe(move || {
                    if control.token.is_cancelled() {
                        return;
                    }
                    match work.apply(input) {
                        Ok(value) => queue
                            .lock()
                            .expect("window")
                            .publish::<ORDERED>(index, value),
                        Err(source) => control.fail(PipelineError::Item { index, source }),
                    }
                })));
            };
            let admitted = if C::USES_BLOCKING_LANE {
                run.blocking.spawn(job).and_then(|()| run.blocking.flush())
            } else {
                run.compute.spawn(job).and_then(|()| run.compute.flush())
            };
            if let Err(error) = admitted {
                control.fail(PipelineError::Executor(error));
                break;
            }
        }
        if demand {
            let mut window = queue.lock().expect("window");
            if let Some(item) = window.take() {
                return Poll::Ready(Some(item));
            }
            if exhausted && window.outstanding::<ORDERED>() == 0 {
                return Poll::Ready(None);
            }
        }
        Poll::Pending
    }
}
