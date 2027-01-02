//! Per-worker queue state: the shared stealer side and its single owner.

use std::sync::{
    Arc,
    atomic::{AtomicU8, AtomicUsize, Ordering},
};

use moirai_core::Priority;
use moirai_scheduler::{ChaseLevDeque, ChaseLevStealer, DequeCapacity};
use moirai_utils::CacheAligned;

use super::priority::{PRIORITY_LEVELS, PRIORITY_POP_ORDER};
use super::steal::steal_after_contention;
use crate::schedule::job::ScheduledJob;

const _: () = {
    assert!(PRIORITY_LEVELS <= 8);
    let mut i = 0;
    while i < PRIORITY_LEVELS {
        assert!(PRIORITY_POP_ORDER[i] == PRIORITY_LEVELS - 1 - i);
        i += 1;
    }
};

/// Per-worker task queues partitioned by priority using lock-free Chase-Lev deques.
///
/// Local pop operations and push operations are lock-free. Local operations (from the owner thread)
/// proceed directly on the private SPSC deques, while non-local schedules place tasks into the
/// lock-free multi-producer injector queue. Steal operations are entirely lock-free and proceed
/// without acquiring any locks.
///
/// Queue contents are synchronized by `state` (note: required contract comment).
/// Worker queues are also used to coordinate scheduler quiescence.
pub(crate) struct WorkerQueues {
    local_stealers: [ChaseLevStealer<ScheduledJob>; PRIORITY_LEVELS],
    injector: moirai_utils::queue::LockFreeQueue<(Priority, ScheduledJob)>,
    /// Advisory fast-path count used to skip checking when the queues are visibly
    /// empty. The owner writes it on every push/pop and thieves write it on every
    /// `steal_batch`, so it is cache-line isolated to keep those cross-thread RMWs
    /// from false-sharing with the multi-producer `injector` metadata above.
    len: CacheAligned<AtomicUsize>,
    /// Bitmask of local priority planes that may hold jobs, written solely by
    /// the queue owner on empty <-> non-empty transitions (`Release`) and read
    /// by thieves (`Acquire`) to skip unused priority planes without probing
    /// empty Chase-Lev deques.
    local_active_planes: CacheAligned<AtomicU8>,
}

/// Unique bottom-side queue capabilities owned by one worker thread.
pub(crate) struct WorkerQueueOwner {
    local_queues: [ChaseLevDeque<ScheduledJob>; PRIORITY_LEVELS],
    /// Slot count each plane was created with: the size it returns to once a
    /// burst has drained.
    base_capacities: [DequeCapacity<ScheduledJob>; PRIORITY_LEVELS],
    /// Owner-local mirror of `shared.local_active_planes`, eliminating atomic
    /// reads on `pop_local` and atomic stores on steady-state pushes.
    active_planes: u8,
    shared: Arc<WorkerQueues>,
}
impl WorkerQueues {
    /// Create empty queues for one worker.
    pub(crate) fn new(
        injector_capacity: usize,
        local_queue_capacity: DequeCapacity<ScheduledJob>,
    ) -> (WorkerQueueOwner, Arc<Self>) {
        // Only the default-priority plane starts at the configured capacity.
        //
        // Every plane is the same size, so the retained storage is
        // `priority levels x capacity`, but a workload's pushes are not spread
        // over the planes: a submission carries one priority, and a consumer
        // that never sets one uses the default plane exclusively. Measured by
        // counting first pushes per plane, Apollo's chunked transforms touch
        // only the default plane, and across this workspace's own suite the
        // default plane is touched by 85 test processes against 4, 4 and 7 for
        // the other three.
        //
        // The three unused planes are not free: the payload is eager and
        // exactly `capacity x size_of::<ScheduledJob>()`, so at the 128-slot
        // default they retain 16,384 bytes each, 49,152 bytes per worker.
        // Starting them at the minimum keeps the busy plane's measured policy
        // (ADR 0035) untouched while the others pay 2,048 bytes and grow on the
        // owner's push if work does arrive -- the same resize the algorithm
        // already performs, and the same trade ADR 0035 accepted when it took
        // the default from 256 to 128.
        let default_plane = Priority::default().index();
        let base_capacities = std::array::from_fn(|plane| {
            if plane == default_plane {
                local_queue_capacity
            } else {
                DequeCapacity::minimum()
            }
        });
        let local_queues = std::array::from_fn(|plane| ChaseLevDeque::new(base_capacities[plane]));
        let local_stealers = std::array::from_fn(|index| local_queues[index].stealer());
        let shared = Arc::new(Self {
            local_stealers,
            injector: moirai_utils::queue::LockFreeQueue::with_capacity(injector_capacity),
            len: CacheAligned::new(AtomicUsize::new(0)),
            local_active_planes: CacheAligned::new(AtomicU8::new(0)),
        });
        (
            WorkerQueueOwner {
                local_queues,
                base_capacities,
                active_planes: 0,
                shared: Arc::clone(&shared),
            },
            shared,
        )
    }

    /// Push a job from an external thread (non-local push).
    pub(crate) fn try_push_external(
        &self,
        priority: Priority,
        job: ScheduledJob,
    ) -> Option<ScheduledJob> {
        // Pre-credit `len` before publishing into the injector so a concurrent
        // consumer/thief that dequeues the job can never decrement `len` past 0.
        // `LockFreeQueue::try_enqueue` publishes with `Release` (and
        // `try_dequeue` loads with `Acquire`), ordering this relaxed increment
        // before the item becomes visible.
        self.len.fetch_add(1, Ordering::Relaxed);
        match self.injector.try_enqueue((priority, job)) {
            Ok(()) => None,
            Err((_priority, job)) => {
                self.len.fetch_sub(1, Ordering::Relaxed);
                Some(job)
            }
        }
    }

    /// Steal one job without acquiring a bottom-side owner capability.
    pub(crate) fn steal_one(&self) -> Option<ScheduledJob> {
        if self.len.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let mut active = self.local_active_planes.load(Ordering::Acquire);
        while active != 0 {
            let index = 7 - active.leading_zeros() as usize;
            active &= !(1u8 << index);
            if let Some(job) = steal_after_contention(|| self.local_stealers[index].steal()) {
                self.len.fetch_sub(1, Ordering::Relaxed);
                return Some(job);
            }
        }
        if let Some((_priority, job)) = self.injector.try_dequeue() {
            self.len.fetch_sub(1, Ordering::Relaxed);
            return Some(job);
        }
        None
    }

    /// Returns true when the queue has no visible jobs.
    pub(crate) fn is_empty(&self) -> bool {
        self.len.load(Ordering::Relaxed) == 0
    }

    /// Approximate queued job count.
    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.len.load(Ordering::Relaxed)
    }

    /// Initial slot count of the multi-producer injector queue.
    #[cfg(test)]
    pub(crate) fn injector_capacity(&self) -> usize {
        self.injector.capacity()
    }

    /// Allocated slot count of each local priority plane, read from the deques.
    ///
    /// Reads the live arrays through the stealers rather than a recorded
    /// intent, so a test of the per-plane policy fails when the construction
    /// changes.
    #[cfg(test)]
    pub(crate) fn local_queue_capacities(&self) -> [usize; PRIORITY_LEVELS] {
        std::array::from_fn(|plane| self.local_stealers[plane].capacity())
    }

    #[cfg(test)]
    pub(crate) fn local_active_planes(&self) -> u8 {
        self.local_active_planes.load(Ordering::Acquire)
    }
}

impl WorkerQueueOwner {
    #[inline]
    fn push_local_plane(&mut self, plane: usize, job: ScheduledJob) {
        self.local_queues[plane].push(job);
        let bit = 1u8 << plane;
        if (self.active_planes & bit) == 0 {
            self.active_planes |= bit;
            self.shared
                .local_active_planes
                .store(self.active_planes, Ordering::Release);
        }
    }

    #[inline]
    fn clear_active_plane(&mut self, plane: usize) {
        self.active_planes &= !(1u8 << plane);
        self.shared
            .local_active_planes
            .store(self.active_planes, Ordering::Release);
    }

    /// Return every drained plane that grew past its creation size to that
    /// size, freeing the grown and retired buffers.
    ///
    /// A plane grows on the owner's push and never shrinks on its own, so one
    /// burst would otherwise pin its peak storage for the runtime's lifetime.
    /// The worker calls this where it has found no work and is about to park.
    /// A plane that still holds work, or holds more than the base size fits,
    /// is left as it is, and a plane already at its base size costs one load.
    pub(crate) fn shrink_drained_planes(&mut self) {
        for (deque, &base) in self.local_queues.iter_mut().zip(&self.base_capacities) {
            deque.shrink_to(base);
        }
    }

    pub(crate) fn pop_local(&mut self) -> Option<ScheduledJob> {
        if self.shared.len.load(Ordering::Relaxed) == 0 {
            return None;
        }
        let mut active = self.active_planes;
        while active != 0 {
            let index = 7 - active.leading_zeros() as usize;
            active &= !(1u8 << index);
            if let Some(job) = self.local_queues[index].pop() {
                self.shared.len.fetch_sub(1, Ordering::Relaxed);
                return Some(job);
            }
            // `ChaseLevDeque::pop` can return `None` while restoring `bottom`
            // if a slot's generation claim races with a concurrent thief (even
            // when `bottom > top`). Only clear the active-plane bit once the
            // deque is observably empty (`bottom <= top`): because only the
            // owner advances `bottom` and `top` is monotonically non-decreasing,
            // `is_empty()` returning `true` here proves no item remains and
            // cannot strand a queued job.
            if self.local_queues[index].is_empty() {
                self.clear_active_plane(index);
            }
        }
        let mut chosen: Option<(usize, ScheduledJob)> = None;
        while let Some((priority, job)) = self.shared.injector.try_dequeue() {
            let plane = priority.index();
            if let Some((best_plane, _)) = &chosen {
                // `PRIORITY_POP_ORDER` is strictly descending in `plane`
                // (compile-time asserted above), so higher `plane` is strictly
                // higher priority.
                if plane > *best_plane {
                    if let Some((old_plane, old_job)) = chosen.replace((plane, job)) {
                        self.push_local_plane(old_plane, old_job);
                    }
                } else {
                    self.push_local_plane(plane, job);
                }
            } else {
                chosen = Some((plane, job));
            }
        }
        if let Some((_, job)) = chosen {
            self.shared.len.fetch_sub(1, Ordering::Relaxed);
            return Some(job);
        }
        None
    }

    /// Steal multiple jobs from another worker, retaining all but one locally.
    pub(crate) fn steal_batch(&mut self, target: &WorkerQueues) -> Option<ScheduledJob> {
        if target.len.load(Ordering::Relaxed) == 0 {
            return None;
        }

        // 1. Try to steal only from target's active local priority planes.
        let mut active = target.local_active_planes.load(Ordering::Acquire);
        while active != 0 {
            let index = 7 - active.leading_zeros() as usize;
            active &= !(1u8 << index);
            if let Some(mut batch) =
                steal_after_contention(|| target.local_stealers[index].steal_batch())
            {
                let first_job = batch
                    .next()
                    .expect("invariant: successful batch contains one job");
                // Credit `self.shared.len` BEFORE publishing stolen jobs to
                // `self.local_queues` and `self.shared.local_active_planes` so
                // concurrent thieves stealing from us cannot underflow
                // `self.shared.len` past 0 or observe a false-empty count.
                let remaining = batch.size_hint().0;
                if remaining > 0 {
                    self.shared.len.fetch_add(remaining, Ordering::Relaxed);
                }
                let mut pushed_count = 0;
                for job in batch {
                    self.push_local_plane(index, job);
                    pushed_count += 1;
                }
                debug_assert_eq!(pushed_count, remaining);
                target.len.fetch_sub(pushed_count + 1, Ordering::Relaxed);
                return Some(first_job);
            }
        }

        // 2. Try to steal from target's injector
        if let Some((_priority, first_job)) = target.injector.try_dequeue() {
            // Buffer up to 15 extra tasks on the stack so we credit
            // `self.shared.len` in a single atomic RMW BEFORE publishing any
            // of them to `self.local_queues` and `self.shared.local_active_planes`.
            let mut stolen: [Option<(Priority, ScheduledJob)>; 15] = [const { None }; 15];
            let mut pushed_count = 0;
            while pushed_count < stolen.len() {
                if let Some(item) = target.injector.try_dequeue() {
                    stolen[pushed_count] = Some(item);
                    pushed_count += 1;
                } else {
                    break;
                }
            }
            if pushed_count > 0 {
                self.shared.len.fetch_add(pushed_count, Ordering::Relaxed);
                for slot in &mut stolen[..pushed_count] {
                    if let Some((p, job)) = slot.take() {
                        self.push_local_plane(p.index(), job);
                    }
                }
            }
            target.len.fetch_sub(pushed_count + 1, Ordering::Relaxed);
            return Some(first_job);
        }

        None
    }
}
