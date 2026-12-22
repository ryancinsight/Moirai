#![expect(clippy::unwrap_used, reason = "test scope")]

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use super::{
    EventWait, INFINITE_MILLISECONDS, WaitOutcome, WakeHandle, WakeTarget, finite_wait_milliseconds,
};

const fn assert_send_sync<T: Send + Sync>() {}
const _: () = assert_send_sync::<WakeHandle>();

#[test]
fn finite_wait_rounds_up_and_stays_below_infinite() {
    assert_eq!(finite_wait_milliseconds(Duration::ZERO), 0);
    assert_eq!(finite_wait_milliseconds(Duration::from_nanos(1)), 1);
    assert_eq!(finite_wait_milliseconds(Duration::from_millis(1)), 1);
    assert_eq!(finite_wait_milliseconds(Duration::from_micros(1_500)), 2);
    assert_eq!(
        finite_wait_milliseconds(Duration::from_millis(u64::from(INFINITE_MILLISECONDS) - 1)),
        INFINITE_MILLISECONDS - 1
    );
    assert_eq!(
        finite_wait_milliseconds(Duration::from_millis(u64::from(INFINITE_MILLISECONDS))),
        INFINITE_MILLISECONDS - 1
    );
    assert_eq!(
        finite_wait_milliseconds(Duration::MAX),
        INFINITE_MILLISECONDS - 1
    );
}

#[test]
fn zero_timeout_checks_without_blocking() {
    let wait = EventWait::new().unwrap();
    assert_eq!(
        wait.wait(Some(Duration::ZERO)).unwrap(),
        WaitOutcome::TimedOut
    );
    assert_eq!(
        wait.wait_until(Some(Instant::now())).unwrap(),
        WaitOutcome::TimedOut
    );
}

#[test]
fn a_past_deadline_still_reports_a_pending_wake() {
    let wait = EventWait::new().unwrap();
    let past = Instant::now();
    wait.wake_handle().wake();
    assert_eq!(wait.wait_until(Some(past)).unwrap(), WaitOutcome::Woken);
}

#[test]
fn wakes_before_the_wait_coalesce_into_one_outcome() {
    let wait = EventWait::new().unwrap();
    let handle = wait.wake_handle();
    handle.wake();
    handle.clone().wake();
    wait.waker().wake_by_ref();
    assert_eq!(wait.wait(None).unwrap(), WaitOutcome::Woken);
    assert_eq!(
        wait.wait(Some(Duration::ZERO)).unwrap(),
        WaitOutcome::TimedOut
    );
}

#[test]
fn a_timeout_never_ends_before_its_deadline() {
    let wait = EventWait::new().unwrap();
    let timeout = Duration::from_millis(30);
    let start = Instant::now();
    assert_eq!(wait.wait(Some(timeout)).unwrap(), WaitOutcome::TimedOut);
    assert!(
        start.elapsed() >= timeout,
        "returned after {:?}",
        start.elapsed()
    );
}

#[test]
fn a_wake_from_another_thread_ends_an_unbounded_wait() {
    let wait = EventWait::new().unwrap();
    let handle = wait.wake_handle();
    let waker_thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        handle.wake();
    });
    assert_eq!(wait.wait(None).unwrap(), WaitOutcome::Woken);
    waker_thread.join().unwrap();
}

#[test]
fn a_waker_moved_to_another_thread_ends_a_finite_wait_early() {
    let wait = EventWait::new().unwrap();
    let waker = wait.waker();
    let waker_thread = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        waker.wake();
    });
    let start = Instant::now();
    assert_eq!(
        wait.wait(Some(Duration::from_secs(30))).unwrap(),
        WaitOutcome::Woken
    );
    assert!(start.elapsed() < Duration::from_secs(30));
    waker_thread.join().unwrap();
}

#[test]
fn a_moirai_timer_deadline_reaches_the_wait_through_its_waker() {
    let wait = EventWait::new().unwrap();
    let waker = wait.waker();
    let mut context = Context::from_waker(&waker);
    let mut timer = crate::timer::Timer::new(Duration::from_millis(20));
    if Pin::new(&mut timer).poll(&mut context).is_ready() {
        return;
    }
    // The timer worker thread, not this one, observes the deadline.
    assert_eq!(
        wait.wait(Some(Duration::from_secs(30))).unwrap(),
        WaitOutcome::Woken
    );
    assert!(matches!(
        Pin::new(&mut timer).poll(&mut context),
        Poll::Ready(Ok(()))
    ));
}

#[test]
fn a_foreign_target_receives_every_wake() {
    struct Counter(AtomicUsize);
    impl WakeTarget for Counter {
        fn wake(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }
    let counter = Arc::new(Counter(AtomicUsize::new(0)));
    let handle = WakeHandle::from_target(Arc::clone(&counter) as Arc<dyn WakeTarget>);
    handle.wake();
    let waker = handle.waker();
    waker.wake_by_ref();
    waker.wake();
    assert_eq!(counter.0.load(Ordering::Relaxed), 3);
}

#[test]
fn a_wake_after_the_wait_is_dropped_is_harmless() {
    let wait = EventWait::new().unwrap();
    let handle = wait.wake_handle();
    drop(wait);
    handle.wake();
}

#[cfg(windows)]
#[test]
fn queued_thread_input_ends_the_wait_as_os_input() {
    use windows::Win32::Foundation::{LPARAM, WPARAM};
    use windows::Win32::System::Threading::GetCurrentThreadId;
    use windows::Win32::UI::WindowsAndMessaging::{
        MSG, PM_NOREMOVE, PM_REMOVE, PeekMessageW, PostThreadMessageW, WM_USER,
    };

    let wait = EventWait::new().unwrap();
    let mut message = MSG::default();
    // SAFETY: `message` is writable storage owned by this test; the peek
    // creates this thread's queue and removes nothing.
    unsafe {
        let _ = PeekMessageW(&mut message, None, 0, 0, PM_NOREMOVE);
    }
    // SAFETY: posts a parameterless message to this thread's own queue.
    unsafe { PostThreadMessageW(GetCurrentThreadId(), WM_USER, WPARAM(0), LPARAM(0)) }.unwrap();
    assert_eq!(
        wait.wait(Some(Duration::from_secs(5))).unwrap(),
        WaitOutcome::OsInput
    );
    // Input stays pending until removed, and a wake is reported first.
    wait.wake_handle().wake();
    assert_eq!(wait.wait(Some(Duration::ZERO)).unwrap(), WaitOutcome::Woken);
    assert_eq!(
        wait.wait(Some(Duration::ZERO)).unwrap(),
        WaitOutcome::OsInput
    );
    // SAFETY: as above; removes the posted message.
    let removed = unsafe { PeekMessageW(&mut message, None, WM_USER, WM_USER, PM_REMOVE) };
    assert!(removed.as_bool());
    assert_eq!(
        wait.wait(Some(Duration::ZERO)).unwrap(),
        WaitOutcome::TimedOut
    );
}
