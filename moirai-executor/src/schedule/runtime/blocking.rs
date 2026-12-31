//! Bounded worker lane for potentially blocking jobs.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    thread::{self, JoinHandle},
};

use moirai_core::{
    Priority,
    error::{ExecutorError, ExecutorResult},
};

use super::{
    super::job::ScheduledJob,
    types::SchedulerInner,
    worker::{execute_blocking_job, join_other_threads},
};

const PRIORITY_LEVELS: usize = 4;

/// Shared bounded MPMC queue drained by every blocking worker.
struct BlockingQueue {
    state: Mutex<BlockingQueueState>,
    wake: Condvar,
    /// Signalled as each lane thread finishes starting; see
    /// [`BlockingLane::start`].
    started: Condvar,
    capacity: usize,
}

struct BlockingQueueState {
    jobs: [VecDeque<ScheduledJob>; PRIORITY_LEVELS],
    length: usize,
    closed: bool,
    /// Lane threads that have finished starting.
    started_threads: usize,
}

/// Marks one lane thread as started when dropped; see
/// [`BlockingLane::start`].
struct StartedSignal<'a>(&'a BlockingQueue);

impl Drop for StartedSignal<'_> {
    fn drop(&mut self) {
        self.0.mark_started();
    }
}

impl BlockingQueue {
    fn new(capacity: usize, prealloc_capacity: usize) -> Self {
        let per_priority_capacity = prealloc_capacity.div_ceil(PRIORITY_LEVELS).max(1);
        Self {
            state: Mutex::new(BlockingQueueState {
                jobs: std::array::from_fn(|_| VecDeque::with_capacity(per_priority_capacity)),
                length: 0,
                closed: false,
                started_threads: 0,
            }),
            wake: Condvar::new(),
            started: Condvar::new(),
            capacity,
        }
    }

    fn try_push(
        &self,
        priority: Priority,
        job: &mut Option<ScheduledJob>,
        pending_tasks: &AtomicUsize,
    ) -> Result<(), BlockingAdmission> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if state.closed {
            return Err(BlockingAdmission::ShuttingDown);
        }
        if state.length == self.capacity {
            return Err(BlockingAdmission::Full);
        }

        // Publish pending before making the job visible to receivers. The
        // worker decrements this counter before invoking the closure.
        pending_tasks.fetch_add(1, Ordering::SeqCst);
        state.jobs[priority.index()].push_back(
            job.take()
                .expect("invariant: job is present before admission"),
        );
        state.length += 1;
        self.wake.notify_one();
        Ok(())
    }

    fn pop(&self) -> Option<ScheduledJob> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(job) = (0..PRIORITY_LEVELS)
            .rev()
            .find_map(|priority| state.jobs[priority].pop_front())
        {
            state.length -= 1;
            return Some(job);
        }
        if state.closed {
            return None;
        }
        // Queue is empty and this blocking worker is about to park on the
        // condvar. Drop the queue lock before running throttled Mnemosyne
        // quiescent maintenance so cross-thread frees and empty segments from
        // blocking I/O bursts are reclaimed without holding the queue mutex.
        drop(state);
        moirai_core::memory::quiescent_maintenance_throttled();

        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        loop {
            if let Some(job) = (0..PRIORITY_LEVELS)
                .rev()
                .find_map(|priority| state.jobs[priority].pop_front())
            {
                state.length -= 1;
                return Some(job);
            }
            if state.closed {
                return None;
            }
            state = self
                .wake
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    /// Record that one lane thread has finished starting.
    fn mark_started(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.started_threads += 1;
        self.started.notify_all();
    }

    /// Wait until `count` lane threads have finished starting.
    fn wait_started(&self, count: usize) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        while state.started_threads < count {
            state = self
                .started
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn close(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state.closed = true;
        self.wake.notify_all();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlockingAdmission {
    Full,
    ShuttingDown,
}

/// Dedicated bounded lane for [`BlockingTask`](crate::schedule::BlockingTask).
///
/// All blocking workers drain one shared priority queue so any idle worker
/// immediately picks up the next runnable blocking job, eliminating per-lane
/// head-of-line blocking and thread-local lane-0 pileups. The lock is off the
/// compute-worker hot path, and queue storage stays bounded by the aggregate
/// admission capacity.
///
/// Because the blocking worker count is fixed, submitting blocking jobs that
/// wait on other blocking jobs can still deadlock if every blocking worker is
/// simultaneously occupied by waiters.
pub(super) struct BlockingLane<const BLOCKING_QUEUE_CAPACITY: usize> {
    queue: Arc<BlockingQueue>,
    threads: Arc<[OnceLock<thread::Thread>]>,
    handles: Mutex<Vec<JoinHandle<()>>>,
}

impl<const BLOCKING_QUEUE_CAPACITY: usize> BlockingLane<BLOCKING_QUEUE_CAPACITY> {
    pub(super) fn new(worker_count: usize) -> Self {
        let workers = worker_count.max(1);
        let per_worker_capacity = BLOCKING_QUEUE_CAPACITY.max(1);
        let total_capacity = workers.saturating_mul(per_worker_capacity);
        let threads: Arc<[OnceLock<thread::Thread>]> =
            (0..workers).map(|_| OnceLock::new()).collect();
        Self {
            queue: Arc::new(BlockingQueue::new(total_capacity, per_worker_capacity)),
            threads,
            handles: Mutex::new(Vec::with_capacity(workers)),
        }
    }

    pub(super) fn start(
        &self,
        inner: Arc<SchedulerInner<BLOCKING_QUEUE_CAPACITY>>,
        thread_name_prefix: &str,
    ) -> ExecutorResult<()> {
        let mut handles = lock_mutex(&self.handles);
        for lane_id in 0..self.threads.len() {
            let queue = Arc::clone(&self.queue);
            let threads = Arc::clone(&self.threads);
            let inner = Arc::clone(&inner);
            let thread_name = format!("{thread_name_prefix}-blocking-{lane_id}");
            let handle = match thread::Builder::new().name(thread_name).spawn(move || {
                // Signal through a guard, so a panic before the signal
                // cannot leave `start` waiting forever.
                let started = StartedSignal(&queue);
                let _ = threads[lane_id].set(thread::current());
                current_blocking_lane::set(lane_id);
                drop(started);
                while let Some(job) = queue.pop() {
                    let worker_id = inner.workers.len() + lane_id;
                    execute_blocking_job(&inner, worker_id, job);
                }
                moirai_core::memory::flush_thread_allocator_stats();
                current_blocking_lane::clear();
            }) {
                Ok(handle) => handle,
                Err(_) => {
                    drop(handles);
                    self.shutdown();
                    return Err(ExecutorError::ThreadPoolCreationFailed);
                }
            };
            handles.push(handle);
        }
        // A spawned thread starts running only when the OS first schedules
        // it, and that start-up allocates (the standard library copies the
        // thread name for its stack-overflow handler) and sets the thread's
        // locals. Without this wait, a lane that no job reached yet finishes
        // starting at some arbitrary later point, inside whatever work runs
        // then. Waiting here keeps the whole start-up in the first blocking
        // submission, so later submissions pay only for their own jobs.
        // Each thread signals before it touches the queue's jobs, so this
        // wait depends on nothing but the OS starting the threads.
        self.queue.wait_started(handles.len());
        Ok(())
    }

    pub(super) fn submit(
        &self,
        priority: Priority,
        job: &mut Option<ScheduledJob>,
        pending_tasks: &AtomicUsize,
    ) -> ExecutorResult<()> {
        // `try_push` leaves a refused job in the slot rather than consuming it:
        // it never ran, and its owner may still run it.
        match self.queue.try_push(priority, job, pending_tasks) {
            Ok(()) => Ok(()),
            Err(BlockingAdmission::Full) => Err(ExecutorError::ResourceExhausted(
                "blocking lane admission queue is full".to_string(),
            )),
            Err(BlockingAdmission::ShuttingDown) => Err(ExecutorError::ShuttingDown),
        }
    }

    pub(super) fn shutdown(&self) {
        self.close();
        self.join();
    }

    pub(super) fn close(&self) {
        self.queue.close();
    }

    pub(super) fn join(&self) {
        let mut handles = std::mem::take(&mut *lock_mutex(&self.handles));
        join_other_threads(&mut handles);
    }

    /// Lane threads that have registered themselves, that is, finished
    /// starting.
    #[cfg(test)]
    pub(super) fn registered_threads(&self) -> usize {
        self.threads
            .iter()
            .filter(|thread| thread.get().is_some())
            .count()
    }

    pub(super) fn is_current_worker(&self) -> bool {
        // Lane numbers are local to each pool. Check thread identity
        // as well so a worker in another scheduler cannot impersonate us.
        current_blocking_lane::get()
            .and_then(|id| self.threads.get(id))
            .and_then(OnceLock::get)
            .is_some_and(|worker| worker.id() == thread::current().id())
    }
}

impl<const BLOCKING_QUEUE_CAPACITY: usize> Drop for BlockingLane<BLOCKING_QUEUE_CAPACITY> {
    fn drop(&mut self) {
        self.shutdown();
    }
}

melinoe::thread_cached! {
    /// Current blocking lane index, available only on blocking threads.
    mod current_blocking_lane: usize;
}

fn lock_mutex<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
