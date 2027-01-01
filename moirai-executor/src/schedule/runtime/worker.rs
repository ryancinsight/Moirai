//! Worker loop and associated free functions for the thread scheduler runtime.

mod indexed;
mod wait;

use std::{
    panic::{AssertUnwindSafe, catch_unwind, resume_unwind},
    sync::{Mutex, MutexGuard},
    thread::{self, JoinHandle},
};

use super::super::job::{ScheduledJob, run_caught};
use super::super::queue::WorkerQueueOwner;

use super::idle_hooks::run_idle_hooks;
use super::scheduler::{close_admission, placement::WorkerPin};
#[cfg(feature = "scheduler-diagnostics")]
use super::types::ContendedWakePolicy;
use super::types::{SchedulerInner, WorkerState, set_current_worker_id};
pub(super) use indexed::{indexed_chunk_bounds, indexed_chunk_count, map_reduce_range};
#[cfg(test)]
pub(in crate::schedule::runtime) use wait::spin_for_work as spin_for_work_for_test;
use wait::{should_stop, spin_for_work, wait_for_work};

#[cfg(feature = "scheduler-diagnostics")]
use super::types::BoundedContendedWake;

pub(super) const WORKER_IDLE_SPIN_ATTEMPTS: usize = 256;
pub(super) const JOIN_FAST_SPIN_ATTEMPTS: usize = WORKER_IDLE_SPIN_ATTEMPTS;
pub(super) const MAX_LIFO_POLLS: u8 = 3;

/// Join every worker except the thread currently executing shutdown.
///
/// A runtime may lose its final external owner inside one of its own jobs. The
/// current worker cannot join itself; dropping that handle detaches it, while
/// its local scheduler `Arc` keeps runtime state alive until the job and worker
/// loop return.
pub(super) fn join_other_threads(handles: &mut Vec<JoinHandle<()>>) {
    let current = thread::current().id();
    while let Some(handle) = handles.pop() {
        if handle.thread().id() != current {
            match handle.join() {
                Ok(()) => {}
                Err(payload) => {
                    run_caught(move || drop(payload));
                }
            }
        }
    }
}

pub(super) fn worker_loop<const BLOCKING_QUEUE_CAPACITY: usize, const SPIN_LIMIT: usize>(
    inner: std::sync::Arc<SchedulerInner<BLOCKING_QUEUE_CAPACITY>>,
    worker_id: usize,
    mut owner: WorkerQueueOwner,
    pin: Option<WorkerPin>,
) {
    set_current_worker_id(Some(worker_id));
    let _ = inner.workers[worker_id].thread.set(thread::current());

    // A pinned worker publishes its binding outcome before doing any work and
    // never runs unbound: construction is waiting on this cell.
    if let Some(pin) = pin {
        let outcome = pin.bind();
        let refused = outcome.is_err();
        let _ = inner.workers[worker_id].placement.set(outcome);
        if refused {
            return;
        }
    }

    let mut lifo_polls = 0u8;
    loop {
        if let Some(job) = next_job(&inner, worker_id, &mut owner, &mut lifo_polls) {
            execute_job(&inner, worker_id, job);
            continue;
        }

        if should_stop(&inner) {
            break;
        }

        if spin_for_work::<BLOCKING_QUEUE_CAPACITY, SPIN_LIMIT>(&inner, worker_id) {
            continue;
        }

        // Run defragmentation sweeps only right before blocking in wait_for_work
        // to avoid latency overheads during active work stealing and spinning.
        run_idle_memory_maintenance();

        owner.shrink_drained_planes();

        // Consumer-registered idle hooks run at the same quiescent point: the
        // worker found no work and is about to block, so any thread-local
        // reclamation a hook performs costs nothing on the active path.
        if let Err(payload) = catch_unwind(AssertUnwindSafe(run_idle_hooks)) {
            close_admission(&inner);
            drain_after_idle_hook_failure(&inner, worker_id, &mut owner);
            resume_unwind(payload);
        }

        wait_for_work(&inner, worker_id);
    }
}

fn drain_after_idle_hook_failure<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
    owner: &mut WorkerQueueOwner,
) {
    // Admission is closed, so `should_stop` (shutdown published and nothing
    // queued) is the ordinary worker exit: its SeqCst handshake with
    // `admit_to_worker` rules out a job that was accepted but not yet counted.
    // Jobs still running on other workers or the blocking lane drain on their
    // own threads, and the shutdown joiner joins them, so this worker does not
    // wait for them.
    let mut lifo_polls = 0u8;
    while !should_stop(inner) {
        if let Some(job) = next_job(inner, worker_id, owner, &mut lifo_polls) {
            execute_job(inner, worker_id, job);
        } else {
            thread::yield_now();
        }
    }
}

#[cfg(feature = "mnemosyne")]
melinoe::thread_cached! {
    mod last_maintenance_time: std::time::Instant;
}

#[inline]
fn run_idle_memory_maintenance() {
    #[cfg(feature = "mnemosyne")]
    {
        use mnemosyne::{LocalAllocatorSelector, MemoryBackendWrapper};
        if <MemoryBackendWrapper as LocalAllocatorSelector<MemoryBackendWrapper>>::get_allocator_ptr_raw().is_null() {
            return;
        }

        let now = std::time::Instant::now();
        let should_run = if let Some(last) = last_maintenance_time::get() {
            if now.duration_since(last) >= std::time::Duration::from_millis(500) {
                last_maintenance_time::set(now);
                true
            } else {
                false
            }
        } else {
            last_maintenance_time::set(now);
            true
        };

        if should_run {
            let _ =
                <MemoryBackendWrapper as LocalAllocatorSelector<MemoryBackendWrapper>>::with_allocator(
                    // SAFETY: the selector hands this closure the allocator
                    // instance registered for this worker thread; the sweep
                    // requires exactly that exclusive per-thread allocator
                    // view for its duration.
                    |alloc| unsafe {
                        alloc.periodic_defragmentation_sweep();
                    },
                );
        }
    }
}

pub(super) fn next_job<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
    owner: &mut WorkerQueueOwner,
    lifo_polls: &mut u8,
) -> Option<ScheduledJob> {
    let local = &inner.workers[worker_id];
    if *lifo_polls < MAX_LIFO_POLLS
        && let Some(job) = local.lifo_slot.pop()
    {
        *lifo_polls += 1;
        return Some(job);
    }
    *lifo_polls = 0;
    owner
        .pop_local()
        .or_else(|| steal_job(inner, worker_id, owner))
        .or_else(|| {
            let job = local.lifo_slot.pop()?;
            *lifo_polls = 1;
            Some(job)
        })
}

/// Obtain runnable work using only shared top-side capabilities.
pub(super) fn next_shared_job<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
    lifo_polls: &mut u8,
) -> Option<ScheduledJob> {
    let local = &inner.workers[worker_id];
    if *lifo_polls < MAX_LIFO_POLLS
        && let Some(job) = local.lifo_slot.pop()
    {
        *lifo_polls += 1;
        return Some(job);
    }
    *lifo_polls = 0;
    local
        .queues
        .steal_one()
        .or_else(|| steal_shared_job(inner, worker_id))
        .or_else(|| {
            let job = local.lifo_slot.pop()?;
            *lifo_polls = 1;
            Some(job)
        })
}

fn steal_job<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
    owner: &mut WorkerQueueOwner,
) -> Option<ScheduledJob> {
    let worker_count = inner.workers.len();
    if worker_count <= 1 {
        return None;
    }
    let my_node = inner.worker_numa_nodes.get(worker_id).copied().flatten();

    // Two-pass NUMA-aware victim selection:
    //
    // Pass 1 (same-NUMA-node): prefer victims on the same NUMA node as the
    // thief.  Same-node steals access memory already in the local NUMA bank,
    // avoiding cross-socket NUMA traffic on multi-socket systems.  Skipped
    // when topology is unavailable (my_node == None) or only one node exists.
    //
    // Pass 2 (all workers): fall back to the full-ring randomised scan so
    // coverage and worst-case load balance are preserved — same as the
    // previous implementation.
    //
    // Both passes use xorshift64 randomisation (Blumofe–Leiserson) to spread
    // the first steal attempt and prevent thundering-herd CAS contention.
    if let Some(node) = my_node {
        let mut victim_index = next_steal_start() % worker_count;
        for _ in 0..worker_count {
            let idx = victim_index;
            victim_index += 1;
            if victim_index == worker_count {
                victim_index = 0;
            }
            if idx == worker_id {
                continue;
            }
            // Only try same-node victims in pass 1.
            if inner.worker_numa_nodes.get(idx).copied().flatten() != Some(node) {
                continue;
            }
            let victim = &inner.workers[idx];
            if let Some(job) = owner.steal_batch(&victim.queues) {
                return Some(job);
            }
            if let Some(job) = victim.lifo_slot.steal() {
                return Some(job);
            }
        }
    }

    // Pass 2: scan remaining workers from a fresh random origin, skipping self
    // and same-node victims already probed in Pass 1.
    let mut victim_index = next_steal_start() % worker_count;
    for _ in 0..worker_count {
        let idx = victim_index;
        victim_index += 1;
        if victim_index == worker_count {
            victim_index = 0;
        }
        if idx == worker_id {
            continue;
        }
        if my_node.is_some() && inner.worker_numa_nodes.get(idx).copied().flatten() == my_node {
            continue;
        }
        let victim = &inner.workers[idx];
        if let Some(job) = owner.steal_batch(&victim.queues) {
            return Some(job);
        }
        if let Some(job) = victim.lifo_slot.steal() {
            return Some(job);
        }
    }

    None
}

fn steal_shared_job<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
) -> Option<ScheduledJob> {
    let worker_count = inner.workers.len();
    if worker_count <= 1 {
        return None;
    }
    let mut victim_index = next_steal_start() % worker_count;
    for _ in 0..worker_count {
        let idx = victim_index;
        victim_index += 1;
        if victim_index == worker_count {
            victim_index = 0;
        }
        if idx == worker_id {
            continue;
        }
        let victim = &inner.workers[idx];
        if let Some(job) = victim.queues.steal_one() {
            return Some(job);
        }
        if let Some(job) = victim.lifo_slot.steal() {
            return Some(job);
        }
    }
    None
}

/// Thread-local xorshift64 producing a randomized starting victim index.
///
/// Seeded lazily from the per-thread RNG cell's own address (stable and unique
/// per worker thread, forced non-zero), so it needs no shared atomic on the hot
/// path -- the seed source is contention-free by construction.
fn next_steal_start() -> usize {
    use std::cell::Cell;
    std::thread_local! {
        // clippy 1.97.0 FP: already const. ATLAS-MNEMOSYNE-CI-1.
        #[allow(clippy::missing_const_for_thread_local)]
        static RNG: Cell<u64> = const { Cell::new(0) };
    }
    RNG.with(|cell| {
        let mut x = cell.get();
        if x == 0 {
            x = (cell as *const Cell<u64> as u64) | 1;
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        cell.set(x);
        x as usize
    })
}

pub(super) fn execute_job<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
    job: ScheduledJob,
) {
    execute_job_with_counters(
        inner,
        worker_id,
        job,
        &inner.pending_tasks,
        &inner.active_workers,
    );
}

pub(super) fn execute_blocking_job<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
    job: ScheduledJob,
) {
    execute_job_with_counters(
        inner,
        worker_id,
        job,
        &inner.blocking_pending_tasks,
        &inner.blocking_active_workers,
    );
}

fn execute_job_with_counters<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
    worker_id: usize,
    job: ScheduledJob,
    pending_tasks: &std::sync::atomic::AtomicUsize,
    active_workers: &std::sync::atomic::AtomicUsize,
) {
    use std::sync::atomic::Ordering;
    active_workers.fetch_add(1, Ordering::Release);
    pending_tasks.fetch_sub(1, Ordering::Release);

    // These counters double as the completion epoch that `is_quiescent`
    // brackets its counter reads with. The increment must be a release that
    // follows the job's admissions and precedes its `active` decrement, so a
    // joiner whose zero `active` read acquired that decrement sees the epoch
    // move. SeqCst is stronger than the proof needs; it keeps every quiescence
    // atom in one total order and is free on x86, where every `lock xadd` is
    // already a full barrier.
    let (completed_counter, failed_counter) = if let Some(worker) = inner.workers.get(worker_id) {
        (&worker.counters.completed, &worker.counters.failed)
    } else {
        (&inner.completed_tasks.0, &inner.failed_tasks.0)
    };
    if job.execute(worker_id) {
        completed_counter.fetch_add(1, Ordering::SeqCst);
    } else {
        failed_counter.fetch_add(1, Ordering::SeqCst);
    }

    // SeqCst (not AcqRel): this decrement-to-zero publishes quiescence to a
    // parking `join()` waiter and is one half of a store-buffer (Dekker)
    // handshake — the worker stores `active -> 0` here then `notify_quiescent`
    // loads `join_waiters`, while `join` stores `join_waiters += 1` then
    // `is_quiescent` loads `active`. All four accesses must share one SeqCst
    // total order; with AcqRel the StoreLoad reordering admits the lost-wakeup
    // outcome (joiner reads stale `active != 0` and parks while the worker reads
    // stale `join_waiters == 0` and never signals — a hung `join()`), proven
    // reachable by `tests/loom_join_quiescence.rs`. On x86 `lock sub`/`lock xadd`
    // is already a full barrier, so this is free.
    if active_workers.fetch_sub(1, Ordering::SeqCst) == 1 {
        notify_quiescent(inner);
    }
}

pub(super) fn wake_worker(worker: &WorkerState) {
    if let Some(thread) = worker.thread.get() {
        thread.unpark();
    }
}

pub(super) fn wake_all_workers<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
) {
    for worker in inner.workers.iter() {
        wake_worker(worker);
    }
}

#[cfg(feature = "scheduler-diagnostics")]
pub(super) trait ContendedWakable {
    /// Worker-pool size; consumed only by the diagnostics wake-decision path.
    fn worker_count(&self) -> usize;
    /// Direct single-worker wake; consumed only by the diagnostics wake-decision path.
    fn wake_worker(&self, worker_index: usize);
    fn wake_contended<P>(&self, worker_index: usize, previous_pending: usize) -> usize
    where
        P: ContendedWakePolicy;
}

#[cfg(feature = "scheduler-diagnostics")]
impl<const BLOCKING_QUEUE_CAPACITY: usize> ContendedWakable
    for SchedulerInner<BLOCKING_QUEUE_CAPACITY>
{
    fn worker_count(&self) -> usize {
        self.workers.len()
    }

    fn wake_worker(&self, worker_index: usize) {
        wake_worker(&self.workers[worker_index]);
    }

    fn wake_contended<P>(&self, worker_index: usize, previous_pending: usize) -> usize
    where
        P: ContendedWakePolicy,
    {
        let worker_count = self.workers.len();
        wake_worker(&self.workers[worker_index]);

        if P::WAKE_LIMIT < 2 || worker_count < 2 {
            return 1;
        }

        let peer_index = worker_index.wrapping_add(previous_pending) % worker_count;
        wake_worker(&self.workers[peer_index]);
        2
    }
}

#[cfg(feature = "scheduler-diagnostics")]
#[cold]
#[inline(never)]
pub(super) fn wake_contended_workers<P>(
    inner: &impl ContendedWakable,
    worker_index: usize,
    previous_pending: usize,
) -> usize
where
    P: ContendedWakePolicy,
{
    inner.wake_contended::<P>(worker_index, previous_pending)
}

#[cfg(feature = "scheduler-diagnostics")]
#[inline]
pub(super) fn diagnostic_publish_work_available(
    inner: &impl ContendedWakable,
    worker_index: usize,
    previous_pending: usize,
) -> usize {
    let worker_count = inner.worker_count();
    if previous_pending == 0 {
        inner.wake_worker(worker_index);
        1
    } else if previous_pending < worker_count {
        wake_contended_workers::<BoundedContendedWake>(inner, worker_index, previous_pending)
    } else {
        0
    }
}

pub(super) fn notify_quiescent<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
) {
    use std::sync::atomic::Ordering;
    // SeqCst: the worker half of the quiescence Dekker handshake (see the
    // `active_workers` decrement in `execute_job`). This load must be in the same
    // SeqCst total order as `join`'s `join_waiters` increment, or a just-arrived
    // waiter is missed.
    if inner.join_waiters.load(Ordering::SeqCst) != 0 && is_quiescent(inner) {
        let _guard = lock_mutex(&inner.wait_lock);
        if is_quiescent(inner) {
            inner.wait_signal.notify_all();
        }
    }
}

pub(super) fn is_quiescent<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
) -> bool {
    use std::sync::atomic::Ordering;
    // The four counters are separate atoms, so reading them one by one is not a
    // snapshot. A running job that admits a child and then finishes can slip
    // between the reads: the `pending` load runs before the child is admitted
    // and the `active` load after the parent finished, and both read 0 while the
    // child is still queued. The completion epoch closes that window. Any job
    // that can still admit work after the `pending` loads has not yet done its
    // completion increment, and the zero `active` read proves it has since
    // finished, so the epoch read last differs from the one read first. A job's
    // increment precedes its `active` decrement, so the closing epoch load,
    // ordered after the `active` loads, always observes it.
    //
    // SeqCst: the `active_workers` loads are the joiner's half of the quiescence
    // Dekker handshake (see `execute_job`) and every load here must sit in the
    // shared SeqCst total order. SeqCst loads are a plain load on x86 (`mov`),
    // so this is cheap on the common target.
    let epoch = completion_epoch(inner);
    inner.pending_tasks.load(Ordering::SeqCst) == 0
        && inner.blocking_pending_tasks.load(Ordering::SeqCst) == 0
        && inner.active_workers.load(Ordering::SeqCst) == 0
        && inner.blocking_active_workers.load(Ordering::SeqCst) == 0
        && completion_epoch(inner) == epoch
}

/// Count of jobs that have finished executing, successfully or not. Monotonic,
/// so two equal reads prove no job finished between them.
fn completion_epoch<const BLOCKING_QUEUE_CAPACITY: usize>(
    inner: &SchedulerInner<BLOCKING_QUEUE_CAPACITY>,
) -> u64 {
    use std::sync::atomic::Ordering;
    let (completed, failed) = inner.completion_totals(Ordering::SeqCst);
    completed.wrapping_add(failed)
}

pub(super) fn lock_mutex<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
