//! Exercise the real window procedure. Only the live desktop test proves
//! that an installed IME generates these messages from physical keys.
use super::super::{NativeWindow, WindowConfig, WindowVisibility, input_counts::InputCounts};
use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::UI::Input::Ime::{GCS_COMPSTR, GCS_RESULTSTR};
use windows::Win32::UI::Input::KeyboardAndMouse::VK_PROCESSKEY;
use windows::Win32::UI::WindowsAndMessaging::{
    SendMessageW, WM_CHAR, WM_IME_COMPOSITION, WM_IME_ENDCOMPOSITION, WM_IME_STARTCOMPOSITION,
    WM_KEYDOWN, WM_KEYUP,
};

#[test]
fn input_counts_are_per_window_and_keep_characters_separate_from_composition() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let (form, sibling) = tracing::info_span!("arrange").in_scope(|| {
        let config =
            WindowConfig::with_visibility("Input metrics", 320, 240, WindowVisibility::Hidden)
                .expect("valid window");
        (
            NativeWindow::new(&config).expect("form"),
            NativeWindow::new(&config).expect("sibling"),
        )
    });
    let (observed, other) = tracing::info_span!("act").in_scope(|| {
        for (message, word) in [
            (WM_KEYDOWN, usize::from(VK_PROCESSKEY.0)),
            (WM_IME_STARTCOMPOSITION, 0),
            (WM_IME_ENDCOMPOSITION, 0),
            (WM_KEYUP, usize::from(VK_PROCESSKEY.0)),
            (WM_KEYDOWN, 0x41),
            (WM_CHAR, 0x61),
            (WM_CHAR, 0x62),
        ] {
            // SAFETY: The test owns this HWND. All messages carry only scalar arguments.
            unsafe { SendMessageW(form.hwnd, message, Some(WPARAM(word)), Some(LPARAM(0))) };
        }
        (
            form.state.with(|state| state.input_counts),
            sibling.state.with(|state| state.input_counts),
        )
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(other, InputCounts::default());
    assert_eq!(
        observed,
        InputCounts {
            keys: 2,
            processed: 1,
            characters: 2,
            starts: 1,
            ends: 1,
            previews: 0,
            results: 0,
        }
    );
}

#[test]
fn composition_flags_are_independent_and_counts_never_wrap() {
    let _trace = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_test_writer()
            .with_span_events(tracing_subscriber::fmt::format::FmtSpan::FULL)
            .finish(),
    );
    let mut counts = tracing::info_span!("arrange").in_scope(|| InputCounts {
        characters: u64::MAX,
        ..InputCounts::default()
    });
    tracing::info_span!("act").in_scope(|| {
        for bits in [0, GCS_COMPSTR.0, GCS_COMPSTR.0 | GCS_RESULTSTR.0] {
            counts.observe(
                WM_IME_COMPOSITION,
                WPARAM(0),
                LPARAM(isize::try_from(bits).expect("low bits")),
            );
        }
        counts.observe(WM_CHAR, WPARAM(0x41), LPARAM(0));
    });
    let _assert = tracing::info_span!("assert").entered();
    assert_eq!(
        (counts.previews, counts.results, counts.characters),
        (2, 1, u64::MAX)
    );
}
