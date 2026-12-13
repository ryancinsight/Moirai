//! Absence of executable artwork must not change an unbranded window.
use super::super::{NativeWindow, WindowConfig, WindowVisibility};
use windows::Win32::Foundation::WPARAM;
use windows::Win32::UI::WindowsAndMessaging::{ICON_BIG, ICON_SMALL, SendMessageW, WM_GETICON};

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
