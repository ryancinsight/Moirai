//! The Windows text clipboard, through Win32's global-memory handles.
//!
//! This module is the mechanism half of a scoped clipboard provider: it
//! reads and writes the system's `CF_UNICODETEXT` format and nothing else.
//! Every call owns one `OpenClipboard`/`CloseClipboard` region, re-reads
//! the sequence number so a concurrent writer is reported, and never
//! executes or transforms the text it carries.

use std::io;

use windows::Win32::Foundation::{GlobalFree, HANDLE, HGLOBAL, HWND};
use windows::Win32::System::DataExchange::{
    CloseClipboard, EmptyClipboard, GetClipboardData, GetClipboardSequenceNumber, OpenClipboard,
    SetClipboardData,
};
use windows::Win32::System::Memory::{
    GMEM_MOVEABLE, GlobalAlloc, GlobalLock, GlobalSize, GlobalUnlock,
};
use windows::Win32::System::Ole::CF_UNICODETEXT;

/// Maximum UTF-16 units one read or write may carry.
pub const MAX_CLIPBOARD_UNITS: usize = 1 << 20;

/// Reads the clipboard's text content.
///
/// The read is bounded by [`MAX_CLIPBOARD_UNITS`]: a clipboard without text
/// or one carrying more than the bound means `ErrorKind::Unsupported`
/// rather than an unbounded allocation from the reported global size.
///
/// # Errors
/// Returns `ErrorKind::Unsupported` when the text exceeds the bound,
/// `ErrorKind::Interrupted` when another application wrote to the clipboard
/// during the read, and an OS error when the clipboard or its memory could
/// not be used. Text absent from the clipboard is `Ok(None)`.
pub fn read_text() -> io::Result<Option<String>> {
    let session = ClipboardSession::open()?;
    // SAFETY: `GetClipboardSequenceNumber` has no pointer or lifetime preconditions.
    let snapshot = unsafe { GetClipboardSequenceNumber() };
    // SAFETY: the clipboard is open on this thread; the returned data handle
    // is locked and unlocked below and is not modified.
    let Ok(handle) = (unsafe { GetClipboardData(u32::from(CF_UNICODETEXT.0)) }) else {
        // Not text, or a viewer owns the data as a non-text format.
        return Ok(None);
    };
    let Some(units_result) = read_handle_units(handle) else {
        return Ok(None);
    };
    // SAFETY: `GetClipboardSequenceNumber` has no pointer or lifetime preconditions.
    if unsafe { GetClipboardSequenceNumber() } != snapshot {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            "the clipboard changed while the read was open",
        ));
    }
    drop(session);
    let units = units_result?;
    String::from_utf16(&units).map(Some).map_err(|_| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            "clipboard text is not valid UTF-16",
        )
    })
}

/// Places `text` on the clipboard as `CF_UNICODETEXT`, replacing whatever
/// was there.
///
/// Empty text and text longer than [`MAX_CLIPBOARD_UNITS`] are refused
/// before the clipboard is touched. The returned value is the UTF-8 byte
/// count carried onto the clipboard.
///
/// # Errors
/// Returns `ErrorKind::InvalidInput` for empty or oversized text and an OS
/// error when the clipboard or its memory could not be used.
pub fn write_text(text: &str) -> io::Result<usize> {
    let mut units: Vec<u16> = text.encode_utf16().collect();
    if units.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "clipboard text is empty",
        ));
    }
    if units.len() > MAX_CLIPBOARD_UNITS {
        return Err(bound_error("clipboard text exceeds the write bound"));
    }
    units.push(0);
    let bytes: Vec<u8> = units.iter().flat_map(|unit| unit.to_le_bytes()).collect();
    let byte_len = bytes.len();

    let _session = ClipboardSession::open()?;
    // SAFETY: `_session` opened the clipboard on this thread for the call duration.
    unsafe { EmptyClipboard() }.map_err(os_error)?;
    // SAFETY: the allocation is shared only with the clipboard API through
    // `SetClipboardData` below; the locked region is only modified here.
    let handle = unsafe { GlobalAlloc(GMEM_MOVEABLE, byte_len) }.map_err(os_error)?;
    let write_succeeded = (|| {
        // SAFETY: the handle was allocated above, is locked here exactly
        // once and unlocked by the guard, and is not yet owned by the
        // system.
        let target = unsafe { GlobalLock(handle) };
        if target.is_null() {
            return false;
        }
        struct Unlock(HGLOBAL);
        impl Drop for Unlock {
            fn drop(&mut self) {
                // SAFETY: this is the handle locked above.
                unsafe { GlobalUnlock(self.0).ok() };
            }
        }
        let _unlock = Unlock(handle);
        // SAFETY: the locked global holds at least `byte_len` bytes and the
        // source slice is exactly `byte_len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), target.cast(), bytes.len());
        }
        true
    })();
    if !write_succeeded {
        // SAFETY: the handle was allocated above and was never handed to
        // the clipboard, so this call still owns it.
        let _ = unsafe { GlobalFree(Some(handle)) };
        return Err(io::Error::other("clipboard memory could not be locked"));
    }
    // SAFETY: the clipboard is open, was emptied above, and takes ownership
    // of the handle; the system now owns and frees the memory.
    unsafe { SetClipboardData(u32::from(CF_UNICODETEXT.0), Some(handle_as_data(handle))) }
        .map_err(|error| {
            // The system did not take ownership, so the handle is still
            // ours to release.
            // SAFETY: allocated above, never accepted by the clipboard.
            let _ = unsafe { GlobalFree(Some(handle)) };
            os_error(error)
        })?;
    Ok(text.len())
}

/// The data handle's UTF-16 content, bounded and NUL-terminated.
fn read_handle_units(handle: HANDLE) -> Option<io::Result<Vec<u16>>> {
    // SAFETY: the handle came from `GetClipboardData` on this thread; the
    // lock is held by the guard below and never taken twice.
    let locked = unsafe { GlobalLock(handle_as_global(handle)) };
    if locked.is_null() {
        return None;
    }
    struct Unlock(HGLOBAL);
    impl Drop for Unlock {
        fn drop(&mut self) {
            // SAFETY: this is the handle locked above.
            unsafe { GlobalUnlock(self.0).ok() };
        }
    }
    let _unlock = Unlock(handle_as_global(handle));
    // SAFETY: `_unlock` keeps the global handle locked while `GlobalSize`
    // queries its allocation size in bytes.
    let byte_count = unsafe { GlobalSize(handle_as_global(handle)) };
    // SAFETY: `locked` is a non-null `GlobalLock` pointer pinned by `_unlock`
    // while `OpenClipboard` holds the clipboard open on this thread;
    // `CF_UNICODETEXT` requires initialized UTF-16 through the terminating NUL,
    // and scanning stops at `0` without touching trailing `GlobalSize` slack.
    unsafe { read_nul_terminated_utf16(locked, byte_count, MAX_CLIPBOARD_UNITS) }
}

/// Reads a NUL-terminated UTF-16 prefix from a locked global-memory block.
///
/// Scans at most `(byte_count / 2).min(max_units.saturating_add(1))` units and
/// stops at the first `0` unit so trailing uninitialized slack reported by
/// `GlobalSize` is never read.
///
/// # Safety
/// - `locked` must be non-null and valid for reads of at least the prefix
///   through the first terminating `0` unit (or `byte_count` bytes if absent),
///   up to `max_units + 1` units, for the duration of the call.
/// - No thread may mutate the referenced range concurrently.
/// - Every `u16` unit visited before returning (through and including the
///   terminating `0` unit) must be initialized.
unsafe fn read_nul_terminated_utf16(
    locked: *const std::ffi::c_void,
    byte_count: usize,
    max_units: usize,
) -> Option<io::Result<Vec<u16>>> {
    let ptr = locked.cast::<u16>();
    if !ptr.is_aligned() {
        return None;
    }
    let safe_bytes = byte_count.min(usize::try_from(isize::MAX).unwrap_or(usize::MAX));
    let unit_cap = safe_bytes / size_of::<u16>();
    let scan_limit = unit_cap.min(max_units.saturating_add(1));
    let mut len = 0usize;
    for idx in 0..scan_limit {
        // SAFETY: `ptr` is non-null and `u16`-aligned; `idx < scan_limit <=
        // unit_cap` keeps `ptr.add(idx)` within `safe_bytes <= isize::MAX`;
        // the caller guarantees every unit visited before returning on `0`
        // is initialized and free from concurrent writes.
        let unit = unsafe { ptr.add(idx).read() };
        if unit == 0 {
            break;
        }
        if len == max_units {
            return Some(Err(bound_error("clipboard text exceeds the read bound")));
        }
        len += 1;
    }
    if len == 0 {
        return Some(Ok(Vec::new()));
    }
    let mut out = Vec::with_capacity(len);
    // SAFETY: the loop above proved `ptr[0..len]` is initialized, `u16`-aligned,
    // within `isize::MAX` bytes, and unaliased for writes; `out` has capacity `len`.
    unsafe {
        std::ptr::copy_nonoverlapping(ptr, out.as_mut_ptr(), len);
        out.set_len(len);
    }
    Some(Ok(out))
}

/// The clipboard's data handle as the memory handle the global API takes.
fn handle_as_global(handle: HANDLE) -> HGLOBAL {
    HGLOBAL(handle.0)
}

/// The allocated handle as the clipboard API's generic data handle.
fn handle_as_data(handle: HGLOBAL) -> HANDLE {
    HANDLE(handle.0)
}

/// One bounded OpenClipboard/CloseClipboard region on the calling thread.
struct ClipboardSession {
    _not_send: std::marker::PhantomData<*mut ()>,
}

impl ClipboardSession {
    fn open() -> io::Result<Self> {
        // SAFETY: the clipboard is opened for this thread and closed exactly
        // once by `Drop`; the null window is the documented no-owner form.
        unsafe { OpenClipboard(Some(HWND::default())) }
            .map(|_| Self {
                _not_send: std::marker::PhantomData,
            })
            .map_err(|error| io_os_error(&error))
    }
}

impl Drop for ClipboardSession {
    fn drop(&mut self) {
        // SAFETY: the clipboard was opened above on this thread.
        let _ = unsafe { CloseClipboard() };
    }
}

/// Error text for a clipboard over the provider bound.
fn bound_error(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, message)
}

fn os_error(error: windows::core::Error) -> io::Error {
    io_os_error(&error)
}

fn io_os_error(error: &windows::core::Error) -> io::Error {
    // The clipboard APIs report failures as Win32-facility HRESULTs
    // (`0x8007_xxxx`), whose low sixteen bits are the operating system's own
    // error code: `io::Error` maps that code to its kind — ERROR_ACCESS_DENIED
    // under clipboard contention becomes `PermissionDenied` — which is the
    // typing this module's contracts promise. HRESULTs from any other
    // facility carry no operating-system code and stay unclassified.
    let code = error.code().0.cast_unsigned();
    if code & 0xFFFF_0000 == 0x8007_0000 {
        io::Error::from_raw_os_error((code & 0xFFFF).cast_signed())
    } else {
        io::Error::other(error.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::{MAX_CLIPBOARD_UNITS, read_nul_terminated_utf16, read_text, write_text};
    use std::io::ErrorKind;

    #[test]
    fn empty_and_oversized_text_are_refused_before_touching_the_clipboard() {
        assert!(write_text("").is_err());
        let long = "\u{2022}".repeat(MAX_CLIPBOARD_UNITS + 1);
        assert!(write_text(&long).is_err());
    }

    #[test]
    fn absent_text_is_none_and_read_errors_are_typed() {
        // The real clipboard may hold text or nothing; the mechanism must
        // report one of the admitted outcomes, never panic. The clipboard is
        // shared with every other process on the host, so an operating-system
        // failure — another application holding it open is the ordinary case
        // on a shared host — is an admitted typed outcome whenever it carries
        // the operating system's own code, which the conversion above maps to
        // its error kind.
        match read_text() {
            Ok(None | Some(_)) => {}
            Err(error) => assert!(
                error.raw_os_error().is_some()
                    || matches!(
                        error.kind(),
                        ErrorKind::Unsupported
                            | ErrorKind::Interrupted
                            | ErrorKind::InvalidData
                            | ErrorKind::Other
                    ),
                "unexpected read error: {error}"
            ),
        }
    }

    #[test]
    #[ignore = "replaces the real system clipboard; run explicitly on an owned host"]
    fn text_round_trips_through_the_real_clipboard() {
        // Mutation of the user's real clipboard is a host effect, so this
        // journey restores whatever it observes first.
        let original = read_text().ok().flatten().unwrap_or_default();
        let text = "Métis \u{1F9E9} clipboard round trip";
        write_text(text).expect("write");
        assert_eq!(read_text().expect("read").as_deref(), Some(text));
        if original.is_empty() {
            let _ = write_text("Métis clipboard round-trip sentinel");
        } else {
            let _ = write_text(&original);
        }
    }

    #[test]
    fn read_nul_terminated_utf16_stops_before_uninit_slack() {
        let mut buf = [std::mem::MaybeUninit::<u16>::uninit(); 8];
        for (idx, unit) in [u16::from(b'o'), u16::from(b'k'), 0]
            .into_iter()
            .enumerate()
        {
            buf[idx].write(unit);
        }
        // SAFETY: `buf` is non-null, `u16`-aligned, and initialized through the NUL at index 2.
        let res = unsafe {
            read_nul_terminated_utf16(buf.as_ptr().cast(), buf.len() * size_of::<u16>(), 16)
        };
        assert_eq!(
            res.expect("aligned").expect("in bounds"),
            vec![u16::from(b'o'), u16::from(b'k')]
        );
    }

    #[test]
    fn read_nul_terminated_utf16_rejects_oversized_without_nul() {
        let buf = [u16::from(b'a'); 5];
        // SAFETY: `buf` is initialized for 5 UTF-16 units and `max_units` is 4.
        let res = unsafe {
            read_nul_terminated_utf16(buf.as_ptr().cast(), buf.len() * size_of::<u16>(), 4)
        };
        assert_eq!(
            res.expect("aligned").expect_err("oversized").kind(),
            ErrorKind::Unsupported
        );
    }

    #[test]
    fn read_nul_terminated_utf16_rejects_misaligned_and_empty() {
        let words = [0u16; 2];
        let bytes = words.as_ptr().cast::<u8>();
        // SAFETY: `words` is `u16`-aligned and 4 bytes long, so `bytes.add(1)` is deterministically misaligned.
        let misaligned = unsafe { read_nul_terminated_utf16(bytes.add(1).cast(), 2, 4) };
        assert!(misaligned.is_none());
        // SAFETY: `bytes` is `u16`-aligned and `byte_count == 0` performs zero reads.
        let empty = unsafe { read_nul_terminated_utf16(bytes.cast(), 0, 4) };
        assert_eq!(empty.expect("aligned").expect("empty"), Vec::<u16>::new());
    }
}
