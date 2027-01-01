//! Bounded pools of threads for work with no non-blocking interface.
//!
//! Hostname resolution (`getaddrinfo`) and file-system syscalls block the
//! calling thread on every platform this crate serves. Running them inside
//! `poll` would stall the executor and make the future uncancellable, so they
//! run on a [`BlockingPool`] instead: a fixed number of worker threads fed by a
//! bounded queue.
//!
//! A caller first awaits an [`Admission`], which it gets only while fewer than
//! workers + queue depth jobs are running or queued. Submission never spawns
//! past the bound and never blocks: excess callers wait asynchronously.
//! Workers start on the first admission. A spawn failure is reported only when
//! no worker runs at all, and the next admission retries the spawn.
//!
//! Dropping a [`Completion`] abandons its job. A queued [`Abandoned::Skip`]
//! job is then dropped without running. An [`Abandoned::Run`] job, whose side
//! effect must happen once submitted, runs regardless. A running job cannot be
//! interrupted and holds its worker until it returns. Either way the admission
//! slot returns to the pool when the worker is done with the job.
//!
//! In unwind builds, a panic inside a job fails only that job. That includes a
//! panic in a caller's waker, which the reply runs inline. The worker keeps
//! serving and the slot returns through the unwind. Under `panic = "abort"`,
//! which the workspace release profile sets, such a panic ends the process.
//!
//! # Worker lifetime
//!
//! A pool lives in a `static` (the file-system and resolver pools each own
//! one), and a `static` is never dropped, so nothing closes its queue and its workers
//! are detached threads that run for the rest of the process. That is the
//! design, not a leak: the pools are bounded (`workers_bound` threads, started
//! on first use) and there is no owner whose drop could join them. Under Miri
//! the detached workers fail a test run with "the main thread terminated
//! without waiting for all remaining threads"; `-Zmiri-ignore-leaks` disables
//! that check.

use std::future::Future;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll, ready};

use moirai_pal::thread::ThreadStartError;

use crate::sync::{Semaphore, SemaphoreAcquire, SemaphorePermit, oneshot};

#[cfg(test)]
pub(crate) mod job_lifecycle;
#[cfg(test)]
pub(crate) mod test_hooks;

/// What a worker does with a queued job whose [`Completion`] was dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Abandoned {
    /// Drop the job without running it: its only effect is its result.
    Skip,
    /// Run the job anyway: its side effect must happen once submitted.
    Run,
}

/// A type-erased job. One queue serves callers of every result type, which a
/// generic parameter cannot express (dyn exception: type erasure unknown at
/// compile time, off the hot path).
type Job = Box<dyn FnOnce() + Send>;

/// A fixed set of worker threads fed by a bounded queue.
pub(crate) struct BlockingPool {
    /// Thread-name stem, also the pool's name in errors.
    name: &'static str,
    workers_bound: usize,
    #[cfg(test)]
    admissions: usize,
    admission: Semaphore,
    jobs: SyncSender<Job>,
    queue: Arc<Mutex<Receiver<Job>>>,
    /// Set once `workers >= workers_bound` so steady-state `ensure_workers`
    /// avoids locking `self.workers`.
    workers_ready: AtomicBool,
    /// Workers started so far. A failed spawn is retried by the next
    /// admission, so one failure never disables the pool.
    workers: Mutex<usize>,
    #[cfg(test)]
    hooks: test_hooks::Hooks,
}

impl BlockingPool {
    /// A pool of at most `workers` threads, with `queue_depth` further
    /// admitted jobs waiting behind them.
    pub(crate) fn new(name: &'static str, workers: usize, queue_depth: usize) -> Self {
        let admissions = workers + queue_depth;
        // One slot per admission permit: an admitted job sits in the channel
        // until a worker dequeues it, so all of them may be there at once
        // before any worker wakes.
        let (jobs, queue) = mpsc::sync_channel(admissions);
        Self {
            name,
            workers_bound: workers,
            #[cfg(test)]
            admissions,
            admission: Semaphore::new(admissions),
            jobs,
            queue: Arc::new(Mutex::new(queue)),
            workers_ready: AtomicBool::new(false),
            workers: Mutex::new(0),
            #[cfg(test)]
            hooks: test_hooks::Hooks::new(),
        }
    }

    /// Return a concrete, `Unpin` future that waits for a slot, starting
    /// workers first if any are missing.
    ///
    /// # Errors
    /// Polling the returned [`AdmitFuture`] yields [`ThreadStartError`] when
    /// no worker is running and none can be started.
    pub(crate) fn admit(&'static self) -> AdmitFuture {
        AdmitFuture {
            pool: self,
            state: AdmitState::Init,
        }
    }

    /// Admit, submit `work`, and await its result.
    ///
    /// # Errors
    /// Returns the admission error, or an error when the job panicked.
    pub(crate) async fn run<T, F>(&'static self, abandoned: Abandoned, work: F) -> io::Result<T>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        self.admit().await?.submit(abandoned, work)?.await
    }

    #[inline]
    fn ensure_workers(&'static self) -> io::Result<()> {
        if self.workers_ready.load(Ordering::Acquire) {
            return Ok(());
        }
        self.ensure_workers_slow()
    }

    #[cold]
    #[inline(never)]
    fn ensure_workers_slow(&'static self) -> io::Result<()> {
        let mut workers = self.workers.lock().unwrap_or_else(PoisonError::into_inner);
        while *workers < self.workers_bound {
            let spawned = std::thread::Builder::new()
                .name(format!("{}-{}", self.name, *workers))
                .spawn(move || self.serve());
            match spawned {
                Ok(_) => *workers += 1,
                Err(source) if *workers == 0 => {
                    return Err(ThreadStartError::new(self.name, source).into());
                }
                Err(_) => break,
            }
        }
        if *workers >= self.workers_bound {
            self.workers_ready.store(true, Ordering::Release);
        }
        Ok(())
    }

    fn serve(&self) {
        loop {
            // Fast non-blocking check first so active bursts execute without
            // allocator maintenance overhead. When the queue is empty, drop the
            // queue lock and run throttled Mnemosyne quiescent maintenance
            // before parking inside `recv`.
            let next = {
                let guard = self.queue.lock().unwrap_or_else(PoisonError::into_inner);
                match guard.try_recv() {
                    Ok(job) => Ok(job),
                    Err(mpsc::TryRecvError::Disconnected) => Err(mpsc::RecvError),
                    Err(mpsc::TryRecvError::Empty) => {
                        drop(guard);
                        moirai_core::memory::quiescent_maintenance_throttled();
                        self.queue
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner)
                            .recv()
                    }
                }
            };
            let Ok(job) = next else {
                // The pool owns its sender for the process lifetime; a closed
                // channel means the process is tearing down.
                moirai_core::memory::flush_thread_allocator_stats();
                return;
            };
            // A panic in one job is contained here, so a worker never exits
            // and the pool never shrinks. The unwind drops the job's reply
            // sender, which fails that job, and its admission permit, which
            // returns to the pool. The panic hook has already reported it.
            let _contained = catch_unwind(AssertUnwindSafe(job));
            #[cfg(test)]
            self.hooks.disposed();
        }
    }
}

/// A claimed slot in a [`BlockingPool`], spent by [`Admission::submit`].
pub(crate) struct Admission {
    pool: &'static BlockingPool,
    permit: SemaphorePermit<'static>,
}

impl Admission {
    /// Queue `work` on a worker. The slot returns to the pool when the worker
    /// is done with the job.
    ///
    /// # Errors
    /// Returns an error when the queue is closed, which happens only while the
    /// process tears down.
    pub(crate) fn submit<T, F>(self, abandoned: Abandoned, work: F) -> io::Result<Completion<T>>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let Self { pool, permit } = self;
        let (reply, receiver) = oneshot::channel();
        let job: Job = Box::new(move || {
            if abandoned == Abandoned::Run || !reply.is_closed() {
                #[cfg(test)]
                let _running = pool.hooks.enter();
                let result = work();
                // `send` returns the result only when the completion was
                // dropped after the job started; that caller was its sole
                // consumer.
                drop(reply.send(result));
            }
            drop(permit);
        });
        #[cfg(test)]
        pool.hooks.submitted();
        let submitted = pool.jobs.try_send(job);
        #[cfg(test)]
        if submitted.is_err() {
            pool.hooks.cancel_submission();
        }
        match submitted {
            Ok(()) => Ok(Completion {
                pool: pool.name,
                receiver,
            }),
            Err(TrySendError::Full(_)) => unreachable!(
                "invariant: the channel holds one slot per admission permit, so an \
                 admitted job always finds a queue slot"
            ),
            Err(TrySendError::Disconnected(_)) => Err(io::Error::other(format!(
                "the {} queue closed before the job was submitted",
                pool.name
            ))),
        }
    }
}

/// The pending result of a submitted job.
pub(crate) struct Completion<T> {
    pool: &'static str,
    receiver: oneshot::Receiver<T>,
}

impl<T> Future for Completion<T> {
    type Output = io::Result<T>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let pool = self.pool;
        self.receiver.poll_recv(cx).map(|received| {
            received
                .map_err(|()| io::Error::other(format!("a {pool} job panicked before replying")))
        })
    }
}

#[cfg(test)]
impl BlockingPool {
    pub(crate) fn hooks(&self) -> &test_hooks::Hooks {
        &self.hooks
    }

    /// Admission slots, running plus queued.
    pub(crate) fn admissions(&self) -> usize {
        self.admissions
    }

    /// The configured worker bound.
    pub(crate) fn workers_bound(&self) -> usize {
        self.workers_bound
    }

    /// Worker threads started.
    pub(crate) fn workers(&self) -> usize {
        *self.workers.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Admission slots currently free.
    pub(crate) fn free_admissions(&self) -> usize {
        self.admission.available_permits()
    }
}

/// Concrete, `Unpin` future returned by [`BlockingPool::admit`].
///
/// Storing this inline avoids boxing a trait object on every admission wait.
pub(crate) struct AdmitFuture {
    pool: &'static BlockingPool,
    state: AdmitState,
}

enum AdmitState {
    Init,
    Acquiring(SemaphoreAcquire<'static>),
    Done,
}

impl Future for AdmitFuture {
    type Output = io::Result<Admission>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        loop {
            match &mut this.state {
                AdmitState::Init => {
                    if let Err(error) = this.pool.ensure_workers() {
                        this.state = AdmitState::Done;
                        return Poll::Ready(Err(error));
                    }
                    this.state = AdmitState::Acquiring(this.pool.admission.acquire());
                }
                AdmitState::Acquiring(acquire) => {
                    let permit = ready!(Pin::new(acquire).poll(cx));
                    this.state = AdmitState::Done;
                    return Poll::Ready(Ok(Admission {
                        pool: this.pool,
                        permit,
                    }));
                }
                AdmitState::Done => {
                    panic!("AdmitFuture polled after completion");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AdmitFuture, BlockingPool};
    use std::future::Future;
    use std::pin::Pin;
    use std::sync::LazyLock;
    use std::sync::atomic::Ordering;
    use std::task::{Context, Poll, Waker};

    const fn assert_send_sync_unpin<T: Send + Sync + Unpin>() {}

    #[test]
    fn admit_future_is_send_sync_unpin() {
        assert_send_sync_unpin::<AdmitFuture>();
    }

    #[test]
    fn dropping_unpolled_admit_future_starts_no_workers_or_permits() {
        static POOL: LazyLock<BlockingPool> =
            LazyLock::new(|| BlockingPool::new("test-init", 1, 2));
        let fut = POOL.admit();
        drop(fut);
        assert_eq!(POOL.workers(), 0);
        assert!(!POOL.workers_ready.load(Ordering::Acquire));
        assert_eq!(POOL.free_admissions(), POOL.admissions());
    }

    #[test]
    fn admit_sets_ready_and_handles_pending_drop_and_resume() {
        static POOL: LazyLock<BlockingPool> =
            LazyLock::new(|| BlockingPool::new("test-zero", 0, 1));
        assert!(!POOL.workers_ready.load(Ordering::Acquire));
        let waker = Waker::noop().clone();
        let mut cx = Context::from_waker(&waker);

        let mut first = POOL.admit();
        let Poll::Ready(Ok(admission1)) = Pin::new(&mut first).poll(&mut cx) else {
            panic!("zero-worker pool with 1 queue slot must admit immediately");
        };
        assert!(POOL.workers_ready.load(Ordering::Acquire));
        assert_eq!(POOL.workers(), 0);
        assert_eq!(POOL.free_admissions(), 0);

        let mut abandoned = POOL.admit();
        assert!(Pin::new(&mut abandoned).poll(&mut cx).is_pending());
        drop(abandoned);

        let mut waiter = POOL.admit();
        assert!(Pin::new(&mut waiter).poll(&mut cx).is_pending());
        drop(admission1);
        let Poll::Ready(Ok(admission2)) = Pin::new(&mut waiter).poll(&mut cx) else {
            panic!("releasing the held slot must grant the waiting AdmitFuture");
        };
        assert_eq!(POOL.free_admissions(), 0);
        drop(admission2);
        assert_eq!(POOL.free_admissions(), 1);
    }

    #[test]
    #[should_panic(expected = "AdmitFuture polled after completion")]
    fn polling_admit_future_after_completion_panics() {
        static POOL: LazyLock<BlockingPool> =
            LazyLock::new(|| BlockingPool::new("test-done", 0, 1));
        let waker = Waker::noop().clone();
        let mut cx = Context::from_waker(&waker);
        let mut fut = POOL.admit();
        let Poll::Ready(Ok(admission)) = Pin::new(&mut fut).poll(&mut cx) else {
            panic!("zero-worker pool with 1 queue slot must admit immediately");
        };
        drop(admission);
        let _ = Pin::new(&mut fut).poll(&mut cx);
    }
}
