// Loom builds run only the `loom_timer_` models, so the real-thread helpers
// here go unused there.
#![cfg_attr(loom, allow(dead_code, unused_imports))]

use std::{
    future::Future,
    mem::ManuallyDrop,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    task::{Context, Poll},
    time::Duration,
};

#[cfg(not(loom))]
use futures::task::{ArcWake, waker};

use super::driver::{TimerDriver, TimerEntry};
use super::registration::{TimerRegistration, WakerSlot};
use super::{Timer, sleep};

#[derive(Debug, PartialEq, Eq)]
struct CallbackCounts {
    clones: usize,
    wakes: usize,
    drops: usize,
}

enum CallbackKind {
    Clone,
    Wake,
    Drop,
}

/// A raw waker whose every callback counts itself and asserts that it runs
/// outside the registration lock and, when observed, the driver lock.
struct CallbackProbe {
    registration: OnceLock<Arc<TimerRegistration>>,
    driver: OnceLock<&'static TimerDriver>,
    clones: AtomicUsize,
    wakes: AtomicUsize,
    drops: AtomicUsize,
    panic_on_clone: AtomicBool,
    panic_on_wake: AtomicBool,
    panic_on_drop: AtomicBool,
}

impl CallbackProbe {
    fn new() -> Self {
        Self {
            registration: OnceLock::new(),
            driver: OnceLock::new(),
            clones: AtomicUsize::new(0),
            wakes: AtomicUsize::new(0),
            drops: AtomicUsize::new(0),
            panic_on_clone: AtomicBool::new(false),
            panic_on_wake: AtomicBool::new(false),
            panic_on_drop: AtomicBool::new(false),
        }
    }

    /// A probe that also asserts the driver lock is free; only for drivers
    /// that run no worker, which could hold the lock legitimately.
    fn observing(driver: &'static TimerDriver) -> Self {
        let probe = Self::new();
        assert!(probe.driver.set(driver).is_ok());
        probe
    }

    fn observe_registration(&self, registration: &Arc<TimerRegistration>) {
        assert!(self.registration.set(Arc::clone(registration)).is_ok());
    }

    fn record(&self, kind: CallbackKind) {
        if std::thread::panicking() {
            return;
        }
        if let Some(registration) = self.registration.get() {
            assert!(
                registration.waker_slot_is_unlocked(),
                "waker callback must run outside the registration lock"
            );
        }
        if let Some(driver) = self.driver.get() {
            assert!(
                driver.state_is_unlocked(),
                "waker callback must run outside the driver lock"
            );
        }
        let (count, panics, name) = match kind {
            CallbackKind::Clone => (&self.clones, &self.panic_on_clone, "clone"),
            CallbackKind::Wake => (&self.wakes, &self.panic_on_wake, "wake"),
            CallbackKind::Drop => (&self.drops, &self.panic_on_drop, "drop"),
        };
        count.fetch_add(1, Ordering::Relaxed);
        assert!(
            !panics.load(Ordering::Relaxed),
            "injected {name} callback panic"
        );
    }

    fn counts(&self) -> CallbackCounts {
        CallbackCounts {
            clones: self.clones.load(Ordering::Relaxed),
            wakes: self.wakes.load(Ordering::Relaxed),
            drops: self.drops.load(Ordering::Relaxed),
        }
    }
}

static CALLBACK_WAKER: std::task::RawWakerVTable = std::task::RawWakerVTable::new(
    clone_callback,
    wake_callback,
    wake_by_ref_callback,
    drop_callback,
);

unsafe fn clone_callback(data: *const ()) -> std::task::RawWaker {
    // SAFETY: `data` owns one `Arc<CallbackProbe>` under `CALLBACK_WAKER`.
    let probe = ManuallyDrop::new(unsafe { Arc::from_raw(data.cast::<CallbackProbe>()) });
    probe.record(CallbackKind::Clone);
    let clone = Arc::clone(&probe);
    std::task::RawWaker::new(Arc::into_raw(clone).cast(), &CALLBACK_WAKER)
}

unsafe fn wake_callback(data: *const ()) {
    // SAFETY: wake consumes the `Arc<CallbackProbe>` owned by this raw waker.
    let probe = unsafe { Arc::from_raw(data.cast::<CallbackProbe>()) };
    probe.record(CallbackKind::Wake);
}

unsafe fn wake_by_ref_callback(data: *const ()) {
    // SAFETY: wake-by-reference borrows the raw waker's owned Arc.
    let probe = ManuallyDrop::new(unsafe { Arc::from_raw(data.cast::<CallbackProbe>()) });
    probe.record(CallbackKind::Wake);
}

unsafe fn drop_callback(data: *const ()) {
    // SAFETY: drop consumes the `Arc<CallbackProbe>` owned by this raw waker.
    let probe = unsafe { Arc::from_raw(data.cast::<CallbackProbe>()) };
    probe.record(CallbackKind::Drop);
}

fn callback_waker(probe: &Arc<CallbackProbe>) -> std::task::Waker {
    let raw = std::task::RawWaker::new(Arc::into_raw(Arc::clone(probe)).cast(), &CALLBACK_WAKER);
    // SAFETY: `CALLBACK_WAKER` preserves the Arc ownership represented by `raw`.
    unsafe { std::task::Waker::from_raw(raw) }
}

/// A driver owned by one test, so its heap holds only that test's timers.
/// It runs no worker unless the test starts one.
fn owned_driver() -> &'static TimerDriver {
    Box::leak(Box::new(TimerDriver::new()))
}

fn expect_callback_panic(callback: impl FnOnce()) {
    let Err(_) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(callback)) else {
        panic!("injected callback must panic");
    };
}

#[cfg(not(loom))]
struct WakeFlag {
    woke: AtomicBool,
    wake_tx: std::sync::mpsc::SyncSender<()>,
}

#[cfg(not(loom))]
impl WakeFlag {
    fn new(wake_tx: std::sync::mpsc::SyncSender<()>) -> Self {
        Self {
            woke: AtomicBool::new(false),
            wake_tx,
        }
    }
}

#[cfg(not(loom))]
impl ArcWake for WakeFlag {
    fn wake_by_ref(arc_self: &Arc<Self>) {
        arc_self.woke.store(true, Ordering::Release);
        if let Err(error) = arc_self.wake_tx.try_send(()) {
            assert!(
                matches!(error, std::sync::mpsc::TrySendError::Full(())),
                "timer wake observer must remain connected"
            );
        }
    }
}

#[cfg(not(loom))]
#[test]
fn pal_timer_is_pending_before_deadline_and_wakes() {
    let (wake_tx, wake_rx) = std::sync::mpsc::sync_channel(1);
    let wake_flag = Arc::new(WakeFlag::new(wake_tx));
    let waker = waker(Arc::clone(&wake_flag));
    let mut context = Context::from_waker(&waker);
    let mut timer = Box::pin(sleep(Duration::from_millis(20)));

    assert!(matches!(timer.as_mut().poll(&mut context), Poll::Pending));
    assert!(!wake_flag.woke.load(Ordering::Acquire));

    wake_rx
        .recv_timeout(Duration::from_secs(1))
        .expect("timer must publish its wake event");

    assert!(wake_flag.woke.load(Ordering::Acquire));
    assert!(matches!(
        timer.as_mut().poll(&mut context),
        Poll::Ready(Ok(()))
    ));
}

#[cfg(not(loom))]
#[test]
fn pal_timer_zero_duration_completes_immediately() {
    let (wake_tx, _wake_rx) = std::sync::mpsc::sync_channel(1);
    let wake_flag = Arc::new(WakeFlag::new(wake_tx));
    let waker = waker(wake_flag);
    let mut context = Context::from_waker(&waker);
    let mut timer = Box::pin(sleep(Duration::ZERO));

    assert!(matches!(
        timer.as_mut().poll(&mut context),
        Poll::Ready(Ok(()))
    ));

    // An elapsed deadline never consults (or starts) a driver worker.
    let mut timer = sleep(Duration::ZERO);
    assert!(matches!(
        timer.poll_on(&mut context, || panic!(
            "a zero-duration timer must not start the driver worker"
        )),
        Poll::Ready(Ok(()))
    ));
    assert!(timer.entry.is_none());
}

#[test]
fn pal_timer_extreme_duration_does_not_panic() {
    // Regression: `Instant::now() + Duration::MAX` panics on overflow. The
    // deadline computation must clamp/`checked_add` instead, yielding a far-future
    // deadline rather than aborting.
    let year = Duration::from_secs(365 * 24 * 60 * 60);
    let timer = Timer::new(Duration::MAX);
    assert!(timer.deadline() > std::time::Instant::now() + year);

    let timer = Timer::new(Duration::from_secs(u64::MAX));
    assert!(timer.deadline() > std::time::Instant::now() + year);

    let mut timer = Timer::new(Duration::from_millis(1));
    timer.reset(Duration::MAX);
    assert!(timer.deadline() > std::time::Instant::now() + year);
}

#[cfg(not(loom))]
#[test]
fn pal_timer_pending_fanout_starts_one_driver_worker() {
    // Concurrent first polls race to start the shared worker; exactly one
    // thread may serve every pending timer in the process.
    const THREADS: usize = 8;
    const TIMERS_PER_THREAD: usize = 32;
    let start = Arc::new(std::sync::Barrier::new(THREADS));
    let pollers: Vec<_> = (0..THREADS)
        .map(|_| {
            let start = Arc::clone(&start);
            std::thread::spawn(move || {
                let mut context = Context::from_waker(std::task::Waker::noop());
                let mut timers: Vec<Timer> = (0..TIMERS_PER_THREAD)
                    .map(|_| sleep(Duration::from_secs(60)))
                    .collect();
                start.wait();
                for timer in &mut timers {
                    assert!(matches!(
                        std::pin::Pin::new(timer).poll(&mut context),
                        Poll::Pending
                    ));
                }
                timers
            })
        })
        .collect();
    let timers: Vec<Vec<Timer>> = pollers
        .into_iter()
        .map(|poller| poller.join().expect("timer poller must not panic"))
        .collect();

    assert_eq!(
        timers.iter().map(Vec::len).sum::<usize>(),
        THREADS * TIMERS_PER_THREAD
    );
    assert_eq!(super::driver::workers_started(), 1);
}

#[cfg(not(loom))]
#[test]
fn pal_timer_waker_callbacks_run_outside_the_registry_lock() {
    let driver = owned_driver();
    let deadline = std::time::Instant::now() + Duration::from_secs(60);
    let retained_probe = Arc::new(CallbackProbe::observing(driver));
    let retained = callback_waker(&retained_probe);

    // Scheduling clones the task waker once; offering the same task again
    // clones nothing (`will_wake`).
    let entry = TimerEntry::schedule(driver, deadline, &retained);
    let registration = Arc::clone(entry.registration_arc());
    retained_probe.observe_registration(&registration);
    assert_eq!(entry.replace_waker(&retained), WakerSlot::Registered);
    assert_eq!(
        retained_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 0,
            drops: 0,
        }
    );
    assert!(registration.holds_waker_for(&retained));

    let rejected_probe = Arc::new(CallbackProbe::observing(driver));
    rejected_probe.observe_registration(&registration);
    let rejected = callback_waker(&rejected_probe);
    rejected_probe.panic_on_clone.store(true, Ordering::Relaxed);
    expect_callback_panic(|| {
        entry.replace_waker(&rejected);
    });
    rejected_probe
        .panic_on_clone
        .store(false, Ordering::Relaxed);
    assert!(!registration.waker_slot_is_poisoned());
    assert!(registration.holds_waker_for(&retained));
    assert!(!registration.holds_waker_for(&rejected));
    assert_eq!(
        rejected_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 0,
            drops: 0,
        }
    );

    let replacement_probe = Arc::new(CallbackProbe::observing(driver));
    replacement_probe.observe_registration(&registration);
    let replacement = callback_waker(&replacement_probe);
    retained_probe.panic_on_drop.store(true, Ordering::Relaxed);
    expect_callback_panic(|| {
        entry.replace_waker(&replacement);
    });
    retained_probe.panic_on_drop.store(false, Ordering::Relaxed);
    assert!(!registration.waker_slot_is_poisoned());
    assert!(registration.holds_waker_for(&replacement));
    assert!(!registration.holds_waker_for(&retained));
    assert_eq!(
        retained_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 0,
            drops: 1,
        }
    );

    // The driver's fire path takes the waker, then wakes it unlocked.
    registration.wake();
    assert!(!registration.holds_waker());
    assert_eq!(entry.replace_waker(&replacement), WakerSlot::Consumed);
    assert_eq!(
        replacement_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 1,
            drops: 0,
        }
    );
    assert!(entry.cancel().is_none());
    drop(retained);
    drop(rejected);
    drop(replacement);
    assert_eq!(
        retained_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 0,
            drops: 2,
        }
    );
    assert_eq!(
        rejected_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 0,
            drops: 1,
        }
    );
    assert_eq!(
        replacement_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 1,
            drops: 1,
        }
    );

    // A panicking wake still consumes the slot and leaves it unpoisoned.
    let wake_probe = Arc::new(CallbackProbe::observing(driver));
    let wake = callback_waker(&wake_probe);
    let wake_entry = TimerEntry::schedule(driver, deadline, &wake);
    wake_probe.observe_registration(wake_entry.registration_arc());
    wake_probe.panic_on_wake.store(true, Ordering::Relaxed);
    expect_callback_panic(|| wake_entry.registration_arc().wake());
    wake_probe.panic_on_wake.store(false, Ordering::Relaxed);
    assert!(!wake_entry.registration_arc().waker_slot_is_poisoned());
    assert!(!wake_entry.registration_arc().holds_waker());
    assert_eq!(wake_entry.replace_waker(&wake), WakerSlot::Consumed);
    assert_eq!(
        wake_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 1,
            drops: 0,
        }
    );
    assert!(wake_entry.cancel().is_none());
    drop(wake);
    assert_eq!(
        wake_probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 1,
            drops: 1,
        }
    );
    assert_eq!(driver.scheduled_len(), 0);
}

#[cfg(not(loom))]
#[test]
fn pal_timer_spawn_failure_preserves_error_and_releases_the_waker() {
    let driver = owned_driver();
    let probe = Arc::new(CallbackProbe::observing(driver));
    let task_waker = callback_waker(&probe);
    let mut context = Context::from_waker(&task_waker);
    let mut timer = sleep(Duration::from_secs(60));

    let failed = timer.poll_on(&mut context, || {
        driver
            .ensure_worker(|_| Err(std::io::Error::from_raw_os_error(i32::MAX)))
            .map(|()| driver)
    });
    let Poll::Ready(Err(error)) = failed else {
        panic!("injected worker spawn failure must remain an error");
    };
    assert_eq!(error.raw_os_error(), Some(i32::MAX));
    // Nothing of the task was retained or scheduled.
    assert!(timer.entry.is_none());
    assert_eq!(driver.scheduled_len(), 0);
    assert_eq!(Arc::strong_count(&probe), 2);
    assert_eq!(probe.counts().clones, 0);

    // The failure left the driver unstarted, so the next poll retries, and
    // a started worker is never started twice.
    let spawned = AtomicUsize::new(0);
    for _ in 0..2 {
        let polled = timer.poll_on(&mut context, || {
            driver
                .ensure_worker(|_| {
                    spawned.fetch_add(1, Ordering::Relaxed);
                    Ok(())
                })
                .map(|()| driver)
        });
        assert!(matches!(polled, Poll::Pending));
    }
    assert_eq!(spawned.load(Ordering::Relaxed), 1);
    assert_eq!(driver.scheduled_len(), 1);

    drop(task_waker);
    drop(timer);
    assert_eq!(Arc::strong_count(&probe), 1);
    assert_eq!(
        probe.counts(),
        CallbackCounts {
            clones: 1,
            wakes: 0,
            drops: 2,
        }
    );
    assert_eq!(driver.scheduled_len(), 0);
}

#[cfg(not(loom))]
#[test]
fn pal_timer_reset_wakes_the_detached_waker() {
    let driver = owned_driver();
    let probe = Arc::new(CallbackProbe::observing(driver));
    let task_waker = callback_waker(&probe);
    let mut context = Context::from_waker(&task_waker);
    let mut timer = sleep(Duration::from_secs(60));
    assert!(matches!(
        timer.poll_on(&mut context, || Ok(driver)),
        Poll::Pending
    ));

    timer.reset(Duration::ZERO);

    assert!(timer.entry.is_none());
    assert_eq!(driver.scheduled_len(), 0);
    assert_eq!(probe.counts().wakes, 1);
    assert!(matches!(
        timer.poll_on(&mut context, || panic!("an elapsed timer needs no driver")),
        Poll::Ready(Ok(()))
    ));
}

#[cfg(not(loom))]
#[test]
fn pal_timer_fired_registration_completes_the_next_poll() {
    // Completion wins: once the driver fired (took the waker), the next poll
    // completes even if it observes the clock before the deadline.
    let driver = owned_driver();
    let mut context = Context::from_waker(std::task::Waker::noop());
    let mut timer = sleep(Duration::from_secs(60));
    assert!(matches!(
        timer.poll_on(&mut context, || Ok(driver)),
        Poll::Pending
    ));
    timer
        .entry
        .as_ref()
        .expect("pending timer is scheduled")
        .registration_arc()
        .wake();

    assert!(matches!(
        timer.poll_on(&mut context, || panic!("a fired timer is not rescheduled")),
        Poll::Ready(Ok(()))
    ));
    assert!(timer.entry.is_none());
}

#[cfg(not(loom))]
#[test]
fn pal_timer_drop_compacts_cancelled_entries() {
    // Through the public future: dropped pending timers are reclaimed before
    // their deadline, bounded by twice the live count (see
    // `TimerDriver::cancel`).
    let driver = owned_driver();
    let mut context = Context::from_waker(std::task::Waker::noop());
    let mut timers: Vec<Timer> = (0..100).map(|_| sleep(Duration::from_secs(3600))).collect();
    for timer in &mut timers {
        assert!(matches!(
            timer.poll_on(&mut context, || Ok(driver)),
            Poll::Pending
        ));
    }
    assert_eq!(driver.scheduled_len(), 100);

    timers.truncate(1);

    assert!(driver.scheduled_len() <= 2);
    assert!(matches!(
        timers[0].poll_on(&mut context, || Ok(driver)),
        Poll::Pending
    ));
}

#[path = "tests/cancellation.rs"]
mod cancellation;
