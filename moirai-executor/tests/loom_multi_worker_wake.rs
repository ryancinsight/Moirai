//! Loom exhaustive-interleaving model of multi-worker park/wake, work-stealing,
//! barrier-coupled jobs, and `join()` quiescence.
//!
//! Unlike `loom_wake_handshake.rs` (1 producer + 1 worker) and
//! `loom_join_quiescence.rs` (1 completing worker + 1 joiner), this model
//! exercises 2 concurrent workers (W0, W1) racing with a producer that submits
//! 2 barrier-coupled jobs (J1, J2) both targeting worker 0 — the worst-case
//! serial-affinity placement where W0 blocks on J1's 2-thread barrier and W1
//! MUST wake, steal J2 from W0's queue, execute J2 to release the barrier, and
//! complete cleanly so `join()` and `shutdown()` never deadlock.
//!
//! Run with:
//! `RUSTFLAGS="--cfg loom" cargo test -p moirai-executor --test loom_multi_worker_wake --release`

#![cfg(loom)]

use loom::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering, fence};
use loom::sync::{Arc, Condvar, Mutex};
use loom::thread;

/// Faithful model of `std::thread::park` / `Thread::unpark`'s binary sticky
/// permit token using Loom primitives so Loom detects any lost-wakeup deadlock.
struct Parker {
    token: Mutex<bool>,
    cv: Condvar,
}

impl Parker {
    fn new() -> Self {
        Self {
            token: Mutex::new(false),
            cv: Condvar::new(),
        }
    }

    fn unpark(&self) {
        let mut token = self.token.lock().unwrap();
        *token = true;
        self.cv.notify_one();
    }

    fn park(&self) {
        let mut token = self.token.lock().unwrap();
        while !*token {
            token = self.cv.wait(token).unwrap();
        }
        *token = false;
    }
}

/// 2-worker barrier modeled over Loom primitives so a stranded second worker
/// causes an immediate Loom deadlock failure rather than an unbounded spin.
struct TwoJobBarrier {
    arrived: Mutex<usize>,
    cv: Condvar,
}

impl TwoJobBarrier {
    fn new() -> Self {
        Self {
            arrived: Mutex::new(0),
            cv: Condvar::new(),
        }
    }

    fn wait(&self) {
        let mut count = self.arrived.lock().unwrap();
        *count += 1;
        if *count >= 2 {
            self.cv.notify_all();
        } else {
            while *count < 2 {
                count = self.cv.wait(count).unwrap();
            }
        }
    }
}

struct WorkerSlot {
    queue: Mutex<Vec<usize>>,
    parker: Parker,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            queue: Mutex::new(Vec::new()),
            parker: Parker::new(),
        }
    }

    /// Push `job_id` and publish `pending_tasks` together so the model has no
    /// spin-wait window while preserving the exact `SeqCst` Dekker handshake
    /// between `pending_tasks` and `idle_bitset`.
    fn push_and_publish(&self, job_id: usize, pending_tasks: &AtomicUsize) -> usize {
        let mut q = self.queue.lock().unwrap();
        let previous_pending = pending_tasks.fetch_add(1, Ordering::SeqCst);
        q.push(job_id);
        previous_pending
    }

    /// Pop/steal one job, transitioning `active_workers` and `pending_tasks`
    /// atomically with queue removal so another worker never spins on a
    /// half-popped count under Loom.
    fn pop_or_steal(
        &self,
        pending_tasks: &AtomicUsize,
        active_workers: &AtomicUsize,
    ) -> Option<usize> {
        let mut q = self.queue.lock().unwrap();
        let job = q.pop()?;
        active_workers.fetch_add(1, Ordering::Release);
        pending_tasks.fetch_sub(1, Ordering::Release);
        Some(job)
    }
}

struct MultiWorkerScheduler {
    workers: [WorkerSlot; 2],
    idle_bitset: AtomicU64,
    pending_tasks: AtomicUsize,
    active_workers: AtomicUsize,
    completed_tasks: AtomicU64,
    shutdown: AtomicBool,
    join_waiters: AtomicUsize,
    wait_lock: Mutex<()>,
    wait_signal: Condvar,
    barrier: TwoJobBarrier,
}

impl MultiWorkerScheduler {
    fn new() -> Self {
        Self {
            workers: [WorkerSlot::new(), WorkerSlot::new()],
            idle_bitset: AtomicU64::new(0),
            pending_tasks: AtomicUsize::new(0),
            active_workers: AtomicUsize::new(0),
            completed_tasks: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            join_waiters: AtomicUsize::new(0),
            wait_lock: Mutex::new(()),
            wait_signal: Condvar::new(),
            barrier: TwoJobBarrier::new(),
        }
    }

    fn set_idle(&self, worker_id: usize) {
        self.idle_bitset
            .fetch_or(1u64 << worker_id, Ordering::SeqCst);
    }

    fn clear_idle(&self, worker_id: usize) {
        self.idle_bitset
            .fetch_and(!(1u64 << worker_id), Ordering::SeqCst);
    }

    fn claim_one_idle(&self) -> Option<usize> {
        let mut idle = self.idle_bitset.load(Ordering::SeqCst);
        while idle != 0 {
            let bit = idle.trailing_zeros() as usize;
            if bit >= self.workers.len() {
                return None;
            }
            let mask = 1u64 << bit;
            match self.idle_bitset.compare_exchange(
                idle,
                idle & !mask,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return Some(bit),
                Err(actual) => idle = actual,
            }
        }
        None
    }

    fn wake_worker(&self, worker_id: usize) {
        self.workers[worker_id].parker.unpark();
    }

    /// Mirrors `ThreadScheduler::admit_to_worker` (core.rs).
    fn admit_to_worker(&self, worker_index: usize, job_id: usize) {
        let previous_pending =
            self.workers[worker_index].push_and_publish(job_id, &self.pending_tasks);
        fence(Ordering::SeqCst);

        if let Some(to_wake) = self.claim_one_idle() {
            self.wake_worker(to_wake);
        } else if previous_pending == 0 {
            self.wake_worker(worker_index);
        } else {
            let peer = (worker_index + previous_pending) % self.workers.len();
            self.wake_worker(worker_index);
            self.wake_worker(peer);
        }
    }

    fn next_job(&self, worker_id: usize) -> Option<usize> {
        self.workers[worker_id]
            .pop_or_steal(&self.pending_tasks, &self.active_workers)
            .or_else(|| {
                self.workers[1 - worker_id].pop_or_steal(&self.pending_tasks, &self.active_workers)
            })
    }

    fn is_quiescent(&self) -> bool {
        let epoch = self.completed_tasks.load(Ordering::SeqCst);
        self.pending_tasks.load(Ordering::SeqCst) == 0
            && self.active_workers.load(Ordering::SeqCst) == 0
            && self.completed_tasks.load(Ordering::SeqCst) == epoch
    }

    fn notify_quiescent(&self) {
        fence(Ordering::SeqCst);
        if self.join_waiters.load(Ordering::SeqCst) != 0 && self.is_quiescent() {
            let _guard = self.wait_lock.lock().unwrap();
            if self.is_quiescent() {
                self.wait_signal.notify_all();
            }
        }
    }

    fn execute_job(&self, _job_id: usize) {
        // Both jobs must run concurrently on distinct workers to pass this barrier.
        self.barrier.wait();

        self.completed_tasks.fetch_add(1, Ordering::SeqCst);
        if self.active_workers.fetch_sub(1, Ordering::SeqCst) == 1 {
            self.notify_quiescent();
        }
    }

    fn should_stop(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst) && self.pending_tasks.load(Ordering::SeqCst) == 0
    }

    fn wait_for_work(&self, worker_id: usize) {
        loop {
            self.set_idle(worker_id);
            fence(Ordering::SeqCst);
            if self.pending_tasks.load(Ordering::SeqCst) != 0
                || self.shutdown.load(Ordering::SeqCst)
            {
                break;
            }
            self.workers[worker_id].parker.park();
        }
        self.clear_idle(worker_id);
    }

    fn worker_loop(&self, worker_id: usize) {
        loop {
            if let Some(job_id) = self.next_job(worker_id) {
                self.execute_job(job_id);
                continue;
            }
            if self.should_stop() {
                break;
            }
            self.wait_for_work(worker_id);
        }
    }

    fn join(&self) {
        let mut guard = self.wait_lock.lock().unwrap();
        self.join_waiters.fetch_add(1, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        while !self.is_quiescent() {
            guard = self.wait_signal.wait(guard).unwrap();
        }
        self.join_waiters.fetch_sub(1, Ordering::AcqRel);
    }

    fn shutdown(&self) {
        self.shutdown.swap(true, Ordering::SeqCst);
        fence(Ordering::SeqCst);
        for id in 0..self.workers.len() {
            self.wake_worker(id);
        }
    }
}

#[test]
fn two_workers_two_barrier_coupled_jobs_and_join_never_deadlock() {
    let mut builder = loom::model::Builder::new();
    // Bound preemption depth to keep the 3-thread full-lifecycle exploration
    // exhaustive across critical interleavings while terminating in seconds.
    builder.preemption_bound = Some(2);
    builder.check(|| {
        let sched = Arc::new(MultiWorkerScheduler::new());

        let w0 = {
            let sched = Arc::clone(&sched);
            thread::spawn(move || sched.worker_loop(0))
        };
        let w1 = {
            let sched = Arc::clone(&sched);
            thread::spawn(move || sched.worker_loop(1))
        };

        // Submit two barrier-coupled jobs BOTH targeting worker 0 so one worker
        // must steal the sibling job while the other is blocked on the barrier.
        sched.admit_to_worker(0, 1);
        sched.admit_to_worker(0, 2);

        sched.join();
        assert_eq!(sched.completed_tasks.load(Ordering::SeqCst), 2);

        sched.shutdown();
        w0.join().unwrap();
        w1.join().unwrap();
    });
}
