//! The Windows message-queue wait and its wake event.

use std::io;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

use windows::Win32::Foundation::{HANDLE, WAIT_FAILED, WAIT_OBJECT_0, WAIT_TIMEOUT};
use windows::Win32::System::Threading::{CreateEventW, SetEvent};
use windows::Win32::UI::WindowsAndMessaging::{
    MWMO_INPUTAVAILABLE, MsgWaitForMultipleObjectsEx, QS_ALLINPUT,
};
use windows::core::PCWSTR;

/// An unnamed auto-reset event closed on drop.
///
/// Auto-reset: one satisfied wait consumes the signal, so a wake that the
/// wait already observed through its flag leaves at most one stale return.
pub(crate) struct WakeEvent(OwnedHandle);

impl WakeEvent {
    pub(crate) fn new() -> io::Result<Self> {
        // SAFETY: default security, auto-reset, initially unsignaled and
        // unnamed; no caller memory is passed or retained.
        let event =
            unsafe { CreateEventW(None, false, false, PCWSTR::null()) }.map_err(io::Error::from)?;
        // SAFETY: `CreateEventW` returned a new handle that nothing else owns.
        Ok(Self(unsafe { OwnedHandle::from_raw_handle(event.0 as _) }))
    }

    fn raw(&self) -> HANDLE {
        HANDLE(self.0.as_raw_handle() as _)
    }

    /// Signal the event. Callable from any thread.
    pub(crate) fn set(&self) {
        // SAFETY: the handle is owned by `self` and stays open for the call.
        // `SetEvent` fails only for an invalid or under-privileged handle,
        // which an owned event created with full access is not, so the
        // result carries no information a waker could act on.
        let _ = unsafe { SetEvent(self.raw()) };
    }
}

/// What one message-queue wait observed.
pub(crate) enum QueueWait {
    /// The wake event was signaled.
    Handle,
    /// The calling thread's queue holds input (`QS_ALLINPUT`), including
    /// input already seen by an earlier peek (`MWMO_INPUTAVAILABLE`).
    Input,
    /// The time elapsed.
    Elapsed,
}

/// Wait on the calling thread's message queue and, when given, `event`.
///
/// `milliseconds` is the native wait length; `u32::MAX` waits without a
/// limit. Messages are not removed or dispatched: the caller drains them.
///
/// # Errors
/// Returns the operating-system error when the wait fails.
pub(crate) fn wait_message_queue(
    event: Option<&WakeEvent>,
    milliseconds: u32,
) -> io::Result<QueueWait> {
    let handle = event.map(WakeEvent::raw);
    let handles = handle.as_ref().map(std::slice::from_ref);
    let handle_count = u32::from(handle.is_some());
    // SAFETY: `handles` borrows at most one open event owned by the caller for
    // the whole call; the wait observes only the calling thread's queue and
    // retains no pointer after it returns.
    let result = unsafe {
        MsgWaitForMultipleObjectsEx(handles, milliseconds, QS_ALLINPUT, MWMO_INPUTAVAILABLE)
    };
    if result == WAIT_FAILED {
        return Err(io::Error::last_os_error());
    }
    if result == WAIT_TIMEOUT {
        return Ok(QueueWait::Elapsed);
    }
    match result.0.wrapping_sub(WAIT_OBJECT_0.0) {
        index if index < handle_count => Ok(QueueWait::Handle),
        index if index == handle_count => Ok(QueueWait::Input),
        _ => Err(io::Error::other(format!(
            "message-queue wait returned unexpected status {:#x}",
            result.0
        ))),
    }
}
