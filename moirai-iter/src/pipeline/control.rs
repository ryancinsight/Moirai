//! A coalescing notification and one shared failure record per invocation.
use moirai_core::ExecutorError;
use std::{
    panic::resume_unwind,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
};

/// A one-way stop signal. Clones observe the same cancellation.
#[derive(Debug, Clone, Default)]
pub struct CancellationToken(Arc<AtomicBool>);

impl CancellationToken {
    /// Create a live token.
    pub fn new() -> Self {
        Self::default()
    }
    /// Signal cancellation. This operation is idempotent.
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
    /// Has any participant requested cancellation?
    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
}

/// Terminal reasons after all admitted work has joined.
#[derive(Debug)]
pub enum PipelineError<E> {
    /// A callback failed at the indicated original source position.
    Item {
        /// Zero-based source position.
        index: usize,
        /// Application error from a stage or sink.
        source: E,
    },
    /// An explicit stop request.
    Cancelled,
    /// The scheduler could not admit or complete the work.
    Executor(ExecutorError),
}

pub struct Control<E> {
    pub token: CancellationToken,
    failure: Mutex<Option<PipelineError<E>>>,
    unwind: Mutex<std::thread::Result<()>>,
    ready: Mutex<bool>,
    signal: Condvar,
}

impl<E> Control<E> {
    pub fn new(token: CancellationToken) -> Self {
        Self {
            token,
            failure: Mutex::new(None),
            unwind: Mutex::new(Ok(())),
            ready: Mutex::new(false),
            signal: Condvar::new(),
        }
    }
    pub fn fail(&self, error: PipelineError<E>) {
        let mut first = self.failure.lock().expect("failure slot");
        if first.is_none() {
            *first = Some(error);
        }
        self.token.cancel();
    }
    pub fn record(&self, result: std::thread::Result<()>) {
        if result.is_err() {
            let mut first = self.unwind.lock().expect("panic slot");
            if first.is_ok() {
                *first = result;
            }
            self.token.cancel();
        }
    }
    // Persist the permit across the poll-to-wait gap. A single caller
    // drains every reachable queue, so concurrent signals may coalesce.
    fn notify(&self) {
        *self.ready.lock().expect("completion permit") = true;
        self.signal.notify_one();
    }
    pub fn wait(&self, interval: Option<std::time::Duration>) {
        let ready = self.ready.lock().expect("completion permit");
        let pending = |ready: &mut bool| !*ready && !self.token.is_cancelled();
        let mut ready = if let Some(bound) = interval {
            self.signal
                .wait_timeout_while(ready, bound, pending)
                .expect("worker completion wait")
                .0
        } else {
            self.signal
                .wait_while(ready, pending)
                .expect("caller completion wait")
        };
        *ready = false;
    }
    pub fn finish(self) -> Result<(), PipelineError<E>> {
        if let Err(payload) = self.unwind.into_inner().expect("panic slot") {
            resume_unwind(payload);
        }
        if let Some(error) = self.failure.into_inner().expect("failure slot") {
            return Err(error);
        }
        if self.token.is_cancelled() {
            return Err(PipelineError::Cancelled);
        }
        Ok(())
    }
}

// Scope teardown reports a discarded job, but the caller may still be
// waiting for that job's publication. Give each admitted closure an armed
// notification so a discard also wakes the coordinator before either join.
pub struct Completion<'a, E>(pub Option<&'a Control<E>>);
impl<E> Completion<'_, E> {
    pub fn publish(mut self, result: std::thread::Result<()>) {
        let control = self.0.take().expect("registered job");
        control.record(result);
        control.notify();
    }
}
impl<E> Drop for Completion<'_, E> {
    fn drop(&mut self) {
        if let Some(control) = self.0 {
            control.token.cancel();
            control.notify();
        }
    }
}
