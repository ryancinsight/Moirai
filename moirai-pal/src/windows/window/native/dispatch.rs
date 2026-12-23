//! Bounded Win32 dispatch for an embedded window or an owned desktop loop.

use super::{MAX_PUMP_MESSAGES, NativeWindow, WindowEvent};
use windows::Win32::UI::WindowsAndMessaging::{
    DispatchMessageW, MSG, PM_REMOVE, PeekMessageW, PostQuitMessage, TranslateMessage, WM_QUIT,
};

impl NativeWindow {
    /// Service the creating thread's queue during polls and waits.
    ///
    /// Use only when this window owns the desktop event loop. This allows
    /// hidden text-service windows to receive their own messages. Callbacks
    /// for other windows can run, but their events stay in their own queues.
    /// A thread quit requests closure and preserves the original exit code
    /// for the enclosing loop. Other thread messages are consumed by this
    /// loop. Leave the default HWND filter in place for embedded windows.
    pub fn enable_thread_dispatch(&mut self) {
        self.thread_dispatch = true;
    }

    pub(super) fn dispatch_pending(&mut self) {
        let filter = (!self.thread_dispatch).then_some(self.hwnd);
        let mut message = MSG::default();
        self.destroyed |= self.state.with(|state| state.natively_destroyed);
        for _ in 0..MAX_PUMP_MESSAGES {
            if self.destroyed {
                break;
            }
            // SAFETY: the filter selects the local HWND or the calling thread.
            // No state borrow spans a reentrant call into a window procedure.
            let present = unsafe { PeekMessageW(&mut message, filter, 0, 0, PM_REMOVE) };
            if !present.as_bool() {
                break;
            }
            if self.thread_dispatch && message.message == WM_QUIT {
                // SAFETY: PostQuitMessage stores its signed INT in WPARAM.
                // Repost once and end the batch before reading it again.
                unsafe { PostQuitMessage(message.wParam.0 as i32) };
                self.state
                    .with(|state| state.push(WindowEvent::CloseRequested));
                break;
            }
            // SAFETY: PeekMessageW populated the MSG for synchronous dispatch.
            unsafe {
                let _ = TranslateMessage(&message);
                DispatchMessageW(&message);
            }
            self.destroyed = self.state.with(|state| state.natively_destroyed);
        }
    }
}
