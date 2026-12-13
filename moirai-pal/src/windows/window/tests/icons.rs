//! Absence of executable artwork must not change an unbranded window.
use super::super::{NativeWindow, WindowConfig, WindowVisibility};
use windows::Win32::Foundation::WPARAM;
use windows::Win32::UI::WindowsAndMessaging::{ICON_BIG, ICON_SMALL, SendMessageW, WM_GETICON};

#[test]
fn native_destruction_releases_icons_even_with_a_live_state_observer() {
    use super::super::icon::{self, OwnedIcon};
    use windows::Win32::UI::WindowsAndMessaging::{CopyIcon, IDI_APPLICATION, LoadIconW};
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _test = tracing::info_span!("native_icon_lifetime").entered();
    let (window, icons) = tracing::info_span!("arrange").in_scope(|| {
        let config =
            WindowConfig::with_visibility("Owned icons", 128, 96, WindowVisibility::Hidden)
                .expect("hidden window");
        let window = NativeWindow::new(&config).expect("window");
        // SAFETY: Windows owns the shared stock icon. Each copy is private.
        let icons = unsafe {
            let source = LoadIconW(None, IDI_APPLICATION).expect("system artwork");
            [ICON_SMALL, ICON_BIG].map(|_| OwnedIcon(CopyIcon(source).expect("copy icon")))
        };
        (window, icons)
    });
    let observer = window.state.clone();
    let expected = icons.each_ref().map(|icon| icon.0.0 as isize);
    let actual = tracing::info_span!("act").in_scope(|| {
        icon::assign(window.hwnd, &observer, icons);
        let handles = [ICON_SMALL, ICON_BIG].map(|kind| {
            // SAFETY: the test owns this live HWND and the query is synchronous.
            unsafe { SendMessageW(window.hwnd, WM_GETICON, Some(WPARAM(kind as usize)), None) }.0
        });
        assert!(observer.with(|state| state.window_icons.is_some()));
        drop(window);
        handles
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(actual, expected);
    assert_eq!(observer.holders(), 1);
    assert!(observer.with(|state| state.window_icons.is_none()));
}

#[test]
fn unbranded_window_has_no_synthetic_icons() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let _test = tracing::info_span!("window_icons").entered();
    let config = tracing::info_span!("arrange").in_scope(|| {
        WindowConfig::with_visibility("Window without artwork", 128, 96, WindowVisibility::Hidden)
            .expect("hidden window")
    });
    let mut window =
        tracing::info_span!("act").in_scope(|| NativeWindow::new(&config).expect("window"));
    let _assert = tracing::info_span!("assert").entered();
    for kind in [ICON_SMALL, ICON_BIG] {
        // SAFETY: A scalar query against the test thread's live HWND.
        let icon =
            unsafe { SendMessageW(window.hwnd, WM_GETICON, Some(WPARAM(kind as usize)), None) };
        assert_eq!(icon.0, 0);
    }
    window.close().expect("close");
}
