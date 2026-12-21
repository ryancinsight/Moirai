//! The process-wide native timer service.
//!
//! Every pending native timer — [`super::Timer`], and through it the async
//! layer's `Delay`, `Timeout` and `Interval` — is one entry in a single
//! deadline heap, served by one lazily started worker thread. The worker
//! count is therefore constant in the number of pending timers.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};
use std::sync::{Arc, OnceLock, PoisonError};
use std::task::Waker;
use std::time::Instant;

use super::diagnostics;
use super::registration::{TimerRegistration, WakerSlot};
use super::sync::{AtomicBool, Condvar, Mutex, MutexGuard, Ordering as SyncOrdering};

pub(super) struct ScheduledTimer {
    pub(super) deadline: Instant,
    pub(super) sequence: u64,
    pub(super) registration: Arc<TimerRegistration>,
}

impl PartialEq for ScheduledTimer {
    fn eq(&self, other: &Self) -> bool {
        self.deadline == other.deadline && self.sequence == other.sequence
    }
}

impl Eq for ScheduledTimer {}

impl PartialOrd for ScheduledTimer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ScheduledTimer {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .deadline
            .cmp(&self.deadline)
            .then_with(|| other.sequence.cmp(&self.sequence))
    }
}

pub(super) struct TimerDriver {
    state: Mutex<TimerDriverState>,
    available: Condvar,
    /// Set once a worker thread serves this driver. Written only while the
    /// state mutex is held, so at most one worker is ever started; read
    /// without the mutex on the scheduling fast path.
    worker_started: AtomicBool,
    #[cfg(test)]
    notifications: AtomicUsize,
}

struct TimerDriverState {
    timers: BinaryHeap<ScheduledTimer>,
    next_sequence: u64,
    /// Number of heap entries whose registration has been cancelled but which
    /// are still resident in `timers`. Invariant (all mutations happen under
    /// the state mutex): every cancelled-and-resident entry is counted exactly
    /// once — [`TimerDriver::cancel`] increments on the first cancellation of
    /// an in-heap registration; entry removal (head drain, compaction)
    /// decrements or resets.
    dead: usize,
    /// Asks a test-owned worker to return. The process-wide driver is never
    /// closed.
    #[cfg(test)]
    closing: bool,
}

impl TimerDriverState {
    /// Rebuild the heap retaining only live (non-cancelled) timers.
    ///
    /// Without compaction, the dominant `timeout(op)` pattern — cancellation
    /// after milliseconds against a 30-60 s deadline — retains every cancelled
    /// entry until its deadline, so memory grows as cancel-rate x
    /// timeout-horizon.
    fn compact(&mut self) {
        self.timers.retain(|timer| {
            let live = !timer.registration.is_cancelled();
            if !live {
                timer.registration.clear_in_heap();
            }
            live
        });
        self.dead = 0;
        // A burst of cancellations can leave capacity far above the live
        // count; release it so the process-wide heap tracks its live size.
        let len = self.timers.len();
        if self.timers.capacity() > 4 * len.max(16) {
            self.timers.shrink_to(2 * len);
        }
    }
}

impl TimerDriver {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(TimerDriverState {
                timers: BinaryHeap::new(),
                next_sequence: 0,
                dead: 0,
                #[cfg(test)]
                closing: false,
            }),
            available: Condvar::new(),
            worker_started: AtomicBool::new(false),
            #[cfg(test)]
            notifications: AtomicUsize::new(0),
        }
    }

    fn lock_state(&self) -> MutexGuard<'_, TimerDriverState> {
        // No user code runs while this guard is held (wakers run after it is
        // released), so a poisoned state is still internally consistent.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Start this driver's single worker with `spawn` unless one already
    /// serves it.
    ///
    /// The state mutex serializes concurrent first uses, so exactly one
    /// worker is started however many timers race to schedule. A spawn
    /// failure is returned unchanged and leaves the driver unstarted, so a
    /// later timer retries; nothing was scheduled.
    pub(super) fn ensure_worker(
        &'static self,
        spawn: impl FnOnce(&'static Self) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.worker_started.load(SyncOrdering::Acquire) {
            return Ok(());
        }
        let state = self.lock_state();
        if !self.worker_started.load(SyncOrdering::Acquire) {
            // The new worker blocks on the state mutex until this returns.
            spawn(self)?;
            self.worker_started.store(true, SyncOrdering::Release);
        }
        drop(state);
        Ok(())
    }

    pub(super) fn schedule(&self, deadline: Instant, registration: Arc<TimerRegistration>) {
        let mut state = self.lock_state();
        let sequence = state.next_sequence;
        state.next_sequence = state.next_sequence.wrapping_add(1);
        registration.mark_in_heap();
        state.timers.push(ScheduledTimer {
            deadline,
            sequence,
            registration,
        });
        // The worker sleeps until the current head's deadline, so only a new
        // head changes its wait. An empty heap makes this entry the head, and
        // a worker that is firing re-reads the heap under this mutex before
        // it waits again, so no wakeup is lost.
        let new_head = state
            .timers
            .peek()
            .is_some_and(|timer| timer.sequence == sequence);
        drop(state);
        if new_head {
            self.notify_driver();
        }
    }

    /// Cancel a registration, accounting for its now-dead heap entry and
    /// compacting the heap when dead entries dominate.
    ///
    /// Compaction threshold derivation: the heap is rebuilt (`retain` +
    /// re-heapify, O(n)) when dead entries outnumber live ones
    /// (`2 * dead > len`). `dead` resets to 0 on every rebuild, so at least
    /// `len / 2` cancellations must occur between two rebuilds; the O(n)
    /// rebuild therefore amortizes to O(1) per cancellation, while retained
    /// heap size stays bounded below 2x the live timer count instead of
    /// growing with the cancel-rate x timeout-horizon product.
    pub(super) fn cancel(&self, registration: &TimerRegistration) -> Option<Waker> {
        let mut state = self.lock_state();
        let mut wake_driver = false;
        // First cancellation of a still-resident entry: count it dead. Both
        // checks happen under the state mutex, so they cannot race the driver
        // thread's pops.
        if registration.cancel() && registration.is_in_heap() {
            wake_driver = state
                .timers
                .peek()
                .is_some_and(|timer| std::ptr::eq(timer.registration.as_ref(), registration));
            state.dead += 1;
            if state.dead > state.timers.len() / 2 {
                state.compact();
                wake_driver = true;
            }
        }
        drop(state);

        // Moving the waker out guarantees cancellation releases its captured
        // task state promptly. The caller invokes or drops it after both the
        // driver-state and registration mutexes have been released.
        let waker = registration.take_waker();

        // Cancellation changes the driver's current wait only when it removes
        // the heap head or a compaction rebuilds the heap. The state mutex and
        // condition-variable wait prevent a notification from being lost.
        if wake_driver {
            self.notify_driver();
        }
        waker
    }

    pub(super) fn notify_driver(&self) {
        #[cfg(test)]
        self.notifications.fetch_add(1, AtomicOrdering::Relaxed);
        self.available.notify_one();
    }

    /// Ask a test-owned worker to return at its next loop turn.
    #[cfg(test)]
    pub(super) fn close(&self) {
        self.lock_state().closing = true;
        self.available.notify_one();
    }

    /// Number of heap-resident entries (live + not-yet-reclaimed dead).
    /// Test-only observability for the compaction invariant.
    #[cfg(test)]
    pub(super) fn scheduled_len(&self) -> usize {
        self.lock_state().timers.len()
    }

    /// Heap entries counted dead and not yet reclaimed.
    #[cfg(test)]
    pub(super) fn dead_len(&self) -> usize {
        self.lock_state().dead
    }

    /// Whether the state mutex is free; waker callbacks assert this to prove
    /// they run outside the driver lock.
    #[cfg(test)]
    pub(super) fn state_is_unlocked(&self) -> bool {
        self.state.try_lock().is_ok()
    }

    #[cfg(all(test, not(loom)))]
    fn notification_count(&self) -> usize {
        self.notifications.load(AtomicOrdering::Relaxed)
    }

    pub(super) fn run(&self) {
        let mut state = self.lock_state();
        loop {
            #[cfg(test)]
            if state.closing {
                return;
            }

            while state
                .timers
                .peek()
                .is_some_and(|timer| timer.registration.is_cancelled())
            {
                let timer = state.timers.pop().expect("timer existed after peek");
                timer.registration.clear_in_heap();
                // The entry was dead-counted when cancelled in-heap; reclaim it.
                debug_assert!(state.dead > 0, "cancelled in-heap entry must be counted");
                state.dead = state.dead.saturating_sub(1);
            }

            let Some(next_deadline) = state.timers.peek().map(|timer| timer.deadline) else {
                state = self
                    .available
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
                continue;
            };

            let now = Instant::now();
            if next_deadline <= now {
                let timer = state.timers.pop().expect("timer existed after peek");
                timer.registration.clear_in_heap();
                drop(state);
                if !timer.registration.is_cancelled() {
                    diagnostics::wake(timer.deadline);
                    wake_registration(&timer.registration);
                }
                state = self.lock_state();
                continue;
            }

            // Loom models time-free interleavings; its `wait_timeout` waits
            // for a notification, as `park_timeout` did for per-timer workers.
            let timeout = next_deadline - now;
            let (guard, _) = self
                .available
                .wait_timeout(state, timeout)
                .unwrap_or_else(PoisonError::into_inner);
            state = guard;
        }
    }
}

fn wake_registration(registration: &TimerRegistration) {
    let Err(payload) = catch_unwind(AssertUnwindSafe(|| registration.wake())) else {
        return;
    };

    // A panic payload may itself own arbitrary code in Drop. Keep that second
    // unwind off the process-wide driver thread too. A recursively panicking
    // replacement payload cannot be dropped safely, so retain that exceptional
    // payload rather than terminating the timer service.
    let payload_drop_panicked = match catch_unwind(AssertUnwindSafe(|| drop(payload))) {
        Ok(()) => false,
        Err(payload) => {
            std::mem::forget(payload);
            true
        }
    };
    diagnostics::waker_panicked(payload_drop_panicked);
}

/// A timer scheduled on a driver: the owner's handle to its heap entry.
///
/// The owning future cancels it when it completes early, resets or drops;
/// cancellation hands the waker back so the owner drops or wakes it outside
/// every driver lock.
pub(super) struct TimerEntry {
    driver: &'static TimerDriver,
    registration: Arc<TimerRegistration>,
}

impl TimerEntry {
    pub(super) fn schedule(driver: &'static TimerDriver, deadline: Instant, waker: &Waker) -> Self {
        // Clone the task waker (user code) before any driver lock is taken.
        let registration = TimerRegistration::new(waker.clone());
        driver.schedule(deadline, Arc::clone(&registration));
        Self {
            driver,
            registration,
        }
    }

    /// Offer the current task waker; [`WakerSlot::Consumed`] means the driver
    /// already fired this timer.
    pub(super) fn replace_waker(&self, waker: &Waker) -> WakerSlot {
        self.registration.replace_waker(waker)
    }

    /// Remove the timer from its driver and return the waker it still held.
    pub(super) fn cancel(self) -> Option<Waker> {
        self.driver.cancel(&self.registration)
    }

    #[cfg(all(test, not(loom)))]
    pub(super) fn registration_arc(&self) -> &Arc<TimerRegistration> {
        &self.registration
    }
}

#[cfg(test)]
static WORKERS_STARTED: AtomicUsize = AtomicUsize::new(0);

/// Worker threads ever started for the process-wide driver.
#[cfg(all(test, not(loom)))]
pub(super) fn workers_started() -> usize {
    WORKERS_STARTED.load(AtomicOrdering::Acquire)
}

/// Start the detached worker that serves `driver` for the rest of the process.
pub(super) fn spawn_worker(driver: &'static TimerDriver) -> io::Result<()> {
    std::thread::Builder::new()
        .name("moirai-timer-driver".to_owned())
        .spawn(move || driver.run())?;
    #[cfg(test)]
    WORKERS_STARTED.fetch_add(1, AtomicOrdering::AcqRel);
    Ok(())
}

/// The process-wide timer driver, its worker started on first use.
///
/// The worker thread is detached and runs for the rest of the process: the
/// driver lives in a `static`, which is never dropped, so no owner exists whose
/// drop could stop and join it, and it waits on `available` while no timer is
/// scheduled. Under Miri it fails a test run with "the main thread terminated
/// without waiting for all remaining threads"; `-Zmiri-ignore-leaks` disables
/// that check. Drivers built with `TimerDriver::new` in tests own no thread
/// until a test starts one.
///
/// # Errors
///
/// Returns the operating system's thread-spawn error when the worker cannot
/// be started (for example on `wasm32-unknown-unknown`, which has no
/// threads). The next call retries.
pub(super) fn global() -> io::Result<&'static TimerDriver> {
    static DRIVER: OnceLock<TimerDriver> = OnceLock::new();
    let driver = DRIVER.get_or_init(TimerDriver::new);
    driver.ensure_worker(spawn_worker)?;
    Ok(driver)
}

#[cfg(all(test, not(loom)))]
mod tests {
    use super::{TimerDriver, TimerEntry, global};
    use crate::timer::registration::TimerRegistration;
    use crate::timer::registration::WakerSlot;
    use std::sync::{Arc, mpsc::SyncSender, mpsc::sync_channel};
    use std::task::{Wake, Waker};
    use std::time::{Duration, Instant};

    const TIMER_WORKER_TEST_TIMEOUT: Duration = Duration::from_secs(5);

    struct OwnerWake {
        owner: Arc<()>,
    }

    impl Wake for OwnerWake {
        fn wake(self: Arc<Self>) {
            assert!(Arc::strong_count(&self.owner) > 0);
            panic!("pending owner waker must not run");
        }
    }

    struct PanicPayload {
        dropping: SyncSender<()>,
    }

    impl Drop for PanicPayload {
        fn drop(&mut self) {
            self.dropping
                .send(())
                .expect("invariant: payload-drop receiver remains active");
            panic!("panic payload destructor");
        }
    }

    struct PanickingWake {
        started: SyncSender<()>,
        payload_dropping: SyncSender<()>,
    }

    impl Wake for PanickingWake {
        fn wake(self: Arc<Self>) {
            self.started
                .send(())
                .expect("invariant: panic-start receiver remains active");
            std::panic::panic_any(PanicPayload {
                dropping: self.payload_dropping.clone(),
            });
        }
    }

    struct ChannelWake {
        woke: SyncSender<()>,
    }

    impl Wake for ChannelWake {
        fn wake(self: Arc<Self>) {
            self.woke
                .send(())
                .expect("invariant: later-timer receiver remains active");
        }
    }

    #[test]
    fn cancellation_notifies_only_for_effective_head_changes() {
        let driver = TimerDriver::new();
        let now = Instant::now();
        let head = TimerRegistration::new(Waker::noop().clone());
        let later = TimerRegistration::new(Waker::noop().clone());

        driver.schedule(now + Duration::from_secs(60), Arc::clone(&head));
        let head_notifications = driver.notification_count();
        driver.schedule(now + Duration::from_secs(120), Arc::clone(&later));
        let scheduled_notifications = driver.notification_count();
        assert_eq!(
            scheduled_notifications, head_notifications,
            "a timer that does not become the head leaves the worker's wait alone"
        );

        drop(driver.cancel(&later));
        assert_eq!(driver.notification_count(), scheduled_notifications);

        drop(driver.cancel(&head));
        assert_eq!(driver.notification_count(), scheduled_notifications + 1);
        assert_eq!(driver.scheduled_len(), 0);

        drop(driver.cancel(&head));
        assert_eq!(driver.notification_count(), scheduled_notifications + 1);
    }

    #[test]
    fn scheduling_notifies_only_when_the_new_timer_becomes_the_head() {
        let driver = TimerDriver::new();
        let now = Instant::now();

        driver.schedule(
            now + Duration::from_secs(60),
            TimerRegistration::new(Waker::noop().clone()),
        );
        assert_eq!(
            driver.notification_count(),
            1,
            "the first timer is the head"
        );

        driver.schedule(
            now + Duration::from_secs(120),
            TimerRegistration::new(Waker::noop().clone()),
        );
        assert_eq!(
            driver.notification_count(),
            1,
            "a later deadline keeps the head"
        );

        driver.schedule(
            now + Duration::from_secs(30),
            TimerRegistration::new(Waker::noop().clone()),
        );
        assert_eq!(
            driver.notification_count(),
            2,
            "an earlier deadline is a new head"
        );
    }

    #[test]
    fn compaction_releases_capacity_left_by_a_cancellation_burst() {
        let driver = TimerDriver::new();
        let now = Instant::now();
        let registrations: Vec<_> = (0..1024)
            .map(|_| TimerRegistration::new(Waker::noop().clone()))
            .collect();
        for (offset, registration) in (1_u64..).zip(&registrations) {
            driver.schedule(now + Duration::from_secs(offset), Arc::clone(registration));
        }
        for registration in &registrations[..1000] {
            drop(driver.cancel(registration));
        }
        let state = driver.lock_state();
        assert!(state.timers.len() < 1024);
        assert!(
            state.timers.capacity() <= 4 * state.timers.len().max(16),
            "capacity {} for {} entries",
            state.timers.capacity(),
            state.timers.len()
        );
    }

    #[test]
    fn cancelled_delay_registration_detaches_waker_behind_live_head() {
        let driver = TimerDriver::new();
        let now = Instant::now();
        let head = TimerRegistration::new(Waker::noop().clone());
        let owner = Arc::new(());
        let later = TimerRegistration::new(Waker::from(Arc::new(OwnerWake {
            owner: Arc::clone(&owner),
        })));

        driver.schedule(now + Duration::from_secs(60), Arc::clone(&head));
        driver.schedule(now + Duration::from_secs(120), Arc::clone(&later));
        assert_eq!(Arc::strong_count(&owner), 2);

        drop(driver.cancel(&later));

        assert_eq!(driver.scheduled_len(), 2);
        assert!(later.is_cancelled());
        assert_eq!(Arc::strong_count(&owner), 1);
    }

    #[test]
    fn panicking_waker_does_not_stop_timer_driver() {
        let (panic_started_tx, panic_started_rx) = sync_channel(0);
        let (payload_dropping_tx, payload_dropping_rx) = sync_channel(0);
        let (later_woke_tx, later_woke_rx) = sync_channel(0);
        let now = Instant::now();
        let panicking = TimerRegistration::new(Waker::from(Arc::new(PanickingWake {
            started: panic_started_tx,
            payload_dropping: payload_dropping_tx,
        })));
        let later = TimerRegistration::new(Waker::from(Arc::new(ChannelWake {
            woke: later_woke_tx,
        })));

        let driver = global().expect("the timer worker starts on a threaded host");
        driver.schedule(now, panicking);
        driver.schedule(now + Duration::from_millis(1), later);

        panic_started_rx
            .recv_timeout(TIMER_WORKER_TEST_TIMEOUT)
            .expect("panicking timer must begin within the test budget");
        payload_dropping_rx
            .recv_timeout(TIMER_WORKER_TEST_TIMEOUT)
            .expect("panic payload destructor must run within the test budget");
        later_woke_rx
            .recv_timeout(TIMER_WORKER_TEST_TIMEOUT)
            .expect("later timer must wake within the test budget");
    }

    #[test]
    fn cancelled_timers_are_compacted_before_their_deadline() {
        // Regression for unbounded retention: cancelled entries used to stay in
        // the heap until their deadline (removed only at the heap head), so the
        // dominant timeout(op) pattern — ms-scale cancels against 30-60 s
        // deadlines — grew memory as cancel-rate x timeout-horizon.
        //
        // Bound derivation: compaction fires whenever `2 * dead > len` and
        // resets `dead` to 0, so at rest `2 * dead <= len` always holds. With
        // `live = 1` timer remaining, `len = live + dead = 1 + dead` gives
        // `dead <= 1`, hence `len <= 2`. A test-owned driver keeps the bound
        // exact: no other test schedules on it.
        const SCHEDULED: usize = 100;
        let driver: &'static TimerDriver = Box::leak(Box::new(TimerDriver::new()));
        let far = Instant::now() + Duration::from_secs(3600);
        let mut entries: Vec<TimerEntry> = (0..SCHEDULED)
            .map(|_| TimerEntry::schedule(driver, far, Waker::noop()))
            .collect();
        assert_eq!(driver.scheduled_len(), SCHEDULED);

        let survivor = entries.swap_remove(0);
        for entry in entries {
            drop(entry.cancel());
        }

        let retained = driver.scheduled_len();
        assert!(
            retained <= 2,
            "compaction must retain at most twice the live timer count: retained {retained}"
        );
        assert!(driver.dead_len() <= 1);

        // The surviving timer is still scheduled with its waker.
        assert_eq!(survivor.replace_waker(Waker::noop()), WakerSlot::Registered);
        drop(survivor.cancel());
        assert!(driver.scheduled_len() <= 1);
    }
}
