use std::time::Instant;

#[cfg(loom)]
use super::super::driver::TimerDriver;
use super::*;

#[cfg(not(loom))]
const PENDING_DEADLINE: Duration = Duration::from_secs(60);

/// Polls `timer` once on the process-wide driver with `waker`.
#[cfg(not(loom))]
fn poll_pending(timer: &mut std::pin::Pin<Box<Timer>>, waker: &std::task::Waker) {
    let mut context = Context::from_waker(waker);
    assert!(matches!(timer.as_mut().poll(&mut context), Poll::Pending));
}

#[cfg(not(loom))]
#[test]
fn pal_timer_cancellation_before_wait_releases_the_waker() {
    // Cancelling an entry the worker has not reached yet hands the waker
    // back to the owner, who drops it outside every lock.
    let driver = owned_driver();
    let probe = Arc::new(CallbackProbe::observing(driver));
    let task_waker = callback_waker(&probe);
    let entry = TimerEntry::schedule(driver, Instant::now() + PENDING_DEADLINE, &task_waker);
    probe.observe_registration(entry.registration_arc());
    drop(task_waker);
    assert_eq!(Arc::strong_count(&probe), 2);

    let released = entry
        .cancel()
        .expect("an unfired entry still holds its waker");
    drop(released);

    assert_eq!(Arc::strong_count(&probe), 1);
    assert_eq!(probe.counts().wakes, 0);
    assert_eq!(probe.counts().drops, 2);
    assert_eq!(driver.scheduled_len(), 0);
}

#[cfg(not(loom))]
#[test]
fn pal_timer_drop_during_wait_releases_the_waker_promptly() {
    let mut timer = Box::pin(sleep(PENDING_DEADLINE));
    let probe = Arc::new(CallbackProbe::new());
    let task_waker = callback_waker(&probe);
    poll_pending(&mut timer, &task_waker);
    probe.observe_registration(
        timer
            .entry
            .as_ref()
            .expect("pending timer is scheduled")
            .registration_arc(),
    );
    drop(task_waker);
    assert_eq!(Arc::strong_count(&probe), 2);

    // The waker is gone when `drop` returns: no worker hand-off remains.
    drop(timer);

    assert_eq!(Arc::strong_count(&probe), 1);
    assert_eq!(probe.counts().wakes, 0);
}

#[cfg(not(loom))]
#[test]
fn pal_timer_spurious_driver_wakeups_do_not_fire_early() {
    let driver = owned_driver();
    let worker = std::thread::spawn(move || driver.run());
    let entry = TimerEntry::schedule(
        driver,
        Instant::now() + PENDING_DEADLINE,
        std::task::Waker::noop(),
    );

    for _ in 0..16 {
        driver.notify_driver();
    }
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        entry.replace_waker(std::task::Waker::noop()),
        WakerSlot::Registered,
        "a notification without an elapsed deadline must not fire the timer"
    );

    driver.close();
    worker.join().expect("test-owned timer worker must exit");
    assert!(entry.cancel().is_some());
}

#[cfg(not(loom))]
#[test]
fn pal_timer_repeated_ready_polls_release_the_waker() {
    let mut timer = Box::pin(sleep(PENDING_DEADLINE));
    let probe = Arc::new(CallbackProbe::new());
    let task_waker = callback_waker(&probe);
    poll_pending(&mut timer, &task_waker);
    drop(task_waker);
    assert_eq!(Arc::strong_count(&probe), 2);

    timer.as_mut().get_mut().deadline = Instant::now();
    let mut context = Context::from_waker(std::task::Waker::noop());
    for _ in 0..2 {
        assert!(matches!(
            timer.as_mut().poll(&mut context),
            Poll::Ready(Ok(()))
        ));
    }
    assert!(timer.entry.is_none());
    assert_eq!(Arc::strong_count(&probe), 1);
}

#[cfg(not(loom))]
#[test]
fn pal_timer_cancellation_racing_the_worker_wakes_at_most_once() {
    // Real-thread companion of the loom model below: drop timers whose
    // deadlines fall due while the shared worker fires them.
    for round in 0..64_u64 {
        let probe = Arc::new(CallbackProbe::new());
        let task_waker = callback_waker(&probe);
        let mut timer = Box::pin(sleep(Duration::from_micros(round % 8 * 50 + 1)));
        let mut context = Context::from_waker(&task_waker);
        if timer.as_mut().poll(&mut context).is_pending() {
            std::thread::sleep(Duration::from_micros(round % 5 * 40));
        }
        drop(task_waker);
        drop(timer);
        assert!(probe.counts().wakes <= 1);
        assert_eq!(
            Arc::strong_count(&probe),
            1,
            "round {round} retained the waker"
        );
    }
}

/// Counts wakes; optionally closes a model driver from inside the wake, so
/// the worker can exit only if it was actually woken to fire.
#[cfg(loom)]
struct ModelWake {
    wakes: std::sync::atomic::AtomicUsize,
    close: Option<Arc<TimerDriver>>,
}

#[cfg(loom)]
impl std::task::Wake for ModelWake {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.wakes.fetch_add(1, Ordering::Relaxed);
        if let Some(driver) = &self.close {
            driver.close();
        }
    }
}

#[cfg(loom)]
fn model_waker(close: Option<Arc<TimerDriver>>) -> (Arc<ModelWake>, std::task::Waker) {
    let wake = Arc::new(ModelWake {
        wakes: std::sync::atomic::AtomicUsize::new(0),
        close,
    });
    let waker = std::task::Waker::from(Arc::clone(&wake));
    (wake, waker)
}

#[cfg(loom)]
#[test]
fn loom_timer_cancellation_publication_has_no_lost_wakeup() {
    // Owner cancellation races the worker firing an elapsed entry: the waker
    // is handed off exactly once (woken by the worker or returned to the
    // owner), never retained, and the heap accounting returns to empty.
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(3);
    model.check(|| {
        let driver = Arc::new(TimerDriver::new());
        let worker_driver = Arc::clone(&driver);
        let worker = loom::thread::spawn(move || worker_driver.run());
        let (wake, waker) = model_waker(None);
        let registration = TimerRegistration::new(waker);

        driver.schedule(Instant::now(), Arc::clone(&registration));
        let returned = driver.cancel(&registration);
        let returned_count = usize::from(returned.is_some());
        drop(returned);
        driver.close();
        worker.join().expect("model timer worker must exit");

        assert_eq!(wake.wakes.load(Ordering::Relaxed) + returned_count, 1);
        assert!(!registration.holds_waker());
        assert_eq!(driver.scheduled_len(), 0);
        assert_eq!(driver.dead_len(), 0);
    });
}

#[cfg(loom)]
#[test]
fn loom_timer_schedule_wakes_an_idle_worker() {
    // The worker may be waiting on an empty heap when an elapsed entry is
    // scheduled. Only the firing wake closes the driver, so a lost
    // scheduling notification leaves the worker waiting forever, which
    // loom reports as a deadlock.
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(3);
    model.check(|| {
        let driver = Arc::new(TimerDriver::new());
        let worker_driver = Arc::clone(&driver);
        let worker = loom::thread::spawn(move || worker_driver.run());
        let (wake, waker) = model_waker(Some(Arc::clone(&driver)));
        let registration = TimerRegistration::new(waker);

        driver.schedule(Instant::now(), Arc::clone(&registration));
        worker.join().expect("model timer worker must exit");

        assert_eq!(wake.wakes.load(Ordering::Relaxed), 1);
        assert!(!registration.holds_waker());
        assert_eq!(driver.scheduled_len(), 0);
    });
}

#[cfg(loom)]
#[test]
fn loom_timer_completion_and_registration_release_the_waker() {
    // A poll replacing the waker races the worker firing the entry: either
    // the poll observes completion, or the replacement waker is the one the
    // worker wakes. No waker is lost or left behind.
    let mut model = loom::model::Builder::new();
    model.preemption_bound = Some(4);
    model.check(|| {
        let (first, first_waker) = model_waker(None);
        let (second, second_waker) = model_waker(None);
        let registration = TimerRegistration::new(first_waker);
        let registering = Arc::clone(&registration);
        let firing = Arc::clone(&registration);
        let register = loom::thread::spawn(move || registering.replace_waker(&second_waker));
        let fire = loom::thread::spawn(move || firing.wake());

        let slot = register.join().expect("registration must finish");
        fire.join().expect("completion must finish");

        let first_wakes = first.wakes.load(Ordering::Relaxed);
        let second_wakes = second.wakes.load(Ordering::Relaxed);
        assert_eq!(first_wakes + second_wakes, 1);
        if slot == WakerSlot::Registered {
            assert_eq!(second_wakes, 1);
        } else {
            assert_eq!(first_wakes, 1);
        }
        assert!(!registration.holds_waker());
    });
}
