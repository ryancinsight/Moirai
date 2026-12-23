//! A dedicated desktop loop must deliver messages to auxiliary windows too.

use super::super::{NativeWindow, WindowConfig, WindowEvent, WindowVisibility};
use std::time::Duration;
use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::UI::WindowsAndMessaging::{
    MSG, PM_NOREMOVE, PM_REMOVE, PeekMessageW, PostMessageW, PostQuitMessage, WM_CLOSE, WM_QUIT,
};

#[test]
fn dedicated_dispatch_services_siblings_without_stealing_their_events_or_quit_code() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (mut form, mut helper) = tracing::info_span!("arrange").in_scope(|| {
        let config = WindowConfig::with_visibility("Dispatch", 320, 240, WindowVisibility::Hidden)
            .expect("valid configuration");
        let mut form = NativeWindow::new(&config).expect("form");
        let mut helper = NativeWindow::new(&config).expect("helper");
        form.poll_events().expect("drain form");
        helper.poll_events().expect("drain helper");
        // SAFETY: this thread owns the live helper. WM_CLOSE carries no pointer.
        unsafe { PostMessageW(Some(helper.hwnd), WM_CLOSE, WPARAM(0), LPARAM(0)) }
            .expect("queue helper close");
        (form, helper)
    });
    let pending = || {
        let mut msg = MSG::default();
        // SAFETY: the helper remains live and the local MSG is writable.
        unsafe { PeekMessageW(&mut msg, Some(helper.hwnd), WM_CLOSE, WM_CLOSE, PM_NOREMOVE) }
            .as_bool()
    };
    let (before, after, events) = tracing::info_span!("act").in_scope(|| {
        form.poll_events().expect("isolated poll");
        let before = pending();
        form.enable_thread_dispatch();
        let events = form.wait_events(Duration::ZERO).expect("dedicated poll");
        (before, pending(), events)
    });
    let _assert = tracing::info_span!("assert").entered();
    assert!(before && !after);
    assert!(!events.contains(&WindowEvent::CloseRequested));
    let events = helper.poll_events().expect("helper events");
    assert_eq!(
        events
            .iter()
            .filter(|e| **e == WindowEvent::CloseRequested)
            .count(),
        1
    );
    // SAFETY: this test owns the thread queue and consumes the repost below.
    unsafe { PostQuitMessage(37) };
    assert!(
        form.poll_events()
            .expect("quit")
            .contains(&WindowEvent::CloseRequested)
    );
    let mut quit = MSG::default();
    // SAFETY: the local MSG is writable and the queue belongs to this test.
    assert!(unsafe { PeekMessageW(&mut quit, None, WM_QUIT, WM_QUIT, PM_REMOVE) }.as_bool());
    assert_eq!(quit.wParam.0, 37);
}
