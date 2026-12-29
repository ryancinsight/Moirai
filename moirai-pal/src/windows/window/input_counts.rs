//! Per-HWND input traffic before translation to PAL events.
//!
//! A message can have both composition flags. Count each independently,
//! saturating at the largest representable total. Never retain the key,
//! text, handle, or a pointer supplied with a message.

use windows::Win32::Foundation::{LPARAM, WPARAM};
use windows::Win32::UI::Input::Ime::{GCS_COMPSTR, GCS_RESULTSTR};
use windows::Win32::UI::Input::KeyboardAndMouse::VK_PROCESSKEY;
use windows::Win32::UI::WindowsAndMessaging::{
    WM_CHAR, WM_IME_COMPOSITION, WM_IME_ENDCOMPOSITION, WM_IME_STARTCOMPOSITION, WM_KEYDOWN,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct InputCounts {
    pub(super) keys: u64,
    pub(super) processed: u64,
    pub(super) characters: u64,
    pub(super) starts: u64,
    pub(super) previews: u64,
    pub(super) results: u64,
    pub(super) ends: u64,
}

impl InputCounts {
    pub(super) fn observe(&mut self, message: u32, word: WPARAM, parameter: LPARAM) {
        fn increment(total: &mut u64) {
            *total = total.saturating_add(1);
        }
        match message {
            WM_KEYDOWN => {
                increment(&mut self.keys);
                if word.0 == usize::from(VK_PROCESSKEY.0) {
                    increment(&mut self.processed);
                }
            }
            WM_CHAR => increment(&mut self.characters),
            WM_IME_STARTCOMPOSITION => increment(&mut self.starts),
            WM_IME_ENDCOMPOSITION => increment(&mut self.ends),
            WM_IME_COMPOSITION => {
                let flags = parameter.0.cast_unsigned();
                if flags & GCS_COMPSTR.0 as usize != 0 {
                    increment(&mut self.previews);
                }
                if flags & GCS_RESULTSTR.0 as usize != 0 {
                    increment(&mut self.results);
                }
            }
            _ => {}
        }
    }

    /// Dispatch tracing only after leaving the OS callback and releasing the state borrow.
    pub(super) fn report(self) {
        tracing::debug!(
            target: "moirai_pal::windows::input",
            keys = self.keys, processed = self.processed, characters = self.characters,
            starts = self.starts, previews = self.previews, results = self.results,
            ends = self.ends, "window_input"
        );
    }
}
