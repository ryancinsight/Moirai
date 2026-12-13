//! Window artwork belongs to the executable. Group 1 is the application
//! icon convention used by the Métis packager. No filesystem lookup, tray
//! icon, class-global mutation or provider artwork participates in selection.

use std::io;
use windows::Win32::Foundation::{
    ERROR_RESOURCE_DATA_NOT_FOUND, ERROR_RESOURCE_NAME_NOT_FOUND, ERROR_RESOURCE_TYPE_NOT_FOUND,
    GetLastError, HINSTANCE, HMODULE, HWND, LPARAM, WPARAM,
};
use windows::Win32::System::LibraryLoader::FindResourceW;
use windows::Win32::UI::HiDpi::{GetDpiForWindow, GetSystemMetricsForDpi};
use windows::Win32::UI::WindowsAndMessaging::{
    DestroyIcon, HICON, ICON_BIG, ICON_SMALL, IMAGE_ICON, LR_DEFAULTCOLOR, LoadImageW,
    RT_GROUP_ICON, SM_CXICON, SM_CXSMICON, SM_CYICON, SM_CYSMICON, SendMessageW, WM_SETICON,
};
use windows::core::PCWSTR;

use super::config::windows_error;
use super::state::SharedWindowState;

/// A private icon, never a shared class or stock handle.
#[derive(Debug)]
pub(super) struct OwnedIcon(pub(super) HICON);

impl Drop for OwnedIcon {
    fn drop(&mut self) {
        // SAFETY: CreateIcon and LoadImageW without LR_SHARED transfer
        // ownership. The window or notification has finished using the icon.
        let _ = unsafe { DestroyIcon(self.0) };
    }
}

/// Called on a new, hidden HWND. Both loads precede either assignment so a
/// failed decode can never leave one installed handle pointing to freed data.
/// The callback state owns both handles through final HWND destruction.
pub(super) fn install(hwnd: HWND, module: HMODULE, state: &SharedWindowState) -> io::Result<()> {
    // MAKEINTRESOURCEW(1) is an ordinal, never a dereferenceable address.
    let group = PCWSTR(std::ptr::without_provenance(1));
    // SAFETY: module is the process executable and both names are resource ordinals.
    if unsafe { FindResourceW(Some(module), group, RT_GROUP_ICON) }.is_invalid() {
        // SAFETY: query the thread's last error immediately after FindResourceW.
        let error = unsafe { GetLastError() };
        return match error {
            ERROR_RESOURCE_DATA_NOT_FOUND
            | ERROR_RESOURCE_TYPE_NOT_FOUND
            | ERROR_RESOURCE_NAME_NOT_FOUND => Ok(()),
            other => Err(io::Error::from_raw_os_error(other.0 as i32)),
        };
    }
    // SAFETY: hwnd is live and belongs to this thread.
    let dpi = unsafe { GetDpiForWindow(hwnd) };
    if dpi == 0 {
        return Err(io::Error::other(
            "window DPI unavailable for icon selection",
        ));
    }
    let load = |horizontal, vertical| -> io::Result<OwnedIcon> {
        // SAFETY: both metric identifiers are Win32 icon size constants.
        let (width, height) = unsafe {
            (
                GetSystemMetricsForDpi(horizontal, dpi),
                GetSystemMetricsForDpi(vertical, dpi),
            )
        };
        if width <= 0 || height <= 0 {
            return Err(io::Error::other("invalid window icon dimensions"));
        }
        // SAFETY: The module and resource live for the process lifetime.
        // IMAGE_ICON selects HICON. Omitting LR_SHARED gives each size its own handle.
        let handle = unsafe {
            LoadImageW(
                Some(HINSTANCE::from(module)),
                group,
                IMAGE_ICON,
                width,
                height,
                LR_DEFAULTCOLOR,
            )
        }
        .map_err(windows_error)?;
        Ok(OwnedIcon(HICON(handle.0)))
    };
    let icons = [load(SM_CXSMICON, SM_CYSMICON)?, load(SM_CXICON, SM_CYICON)?];
    assign(hwnd, state, icons);
    Ok(())
}

/// Called once per new window. Keep native calls outside the state borrow.
pub(super) fn assign(hwnd: HWND, state: &SharedWindowState, icons: [OwnedIcon; 2]) {
    for (kind, icon) in [ICON_SMALL, ICON_BIG].into_iter().zip(&icons) {
        // SAFETY: the caller owns this fresh HWND. WM_SETICON borrows each
        // live handle until destruction. No prior application icon is installed.
        unsafe {
            SendMessageW(
                hwnd,
                WM_SETICON,
                Some(WPARAM(kind as usize)),
                Some(LPARAM(icon.0.0 as isize)),
            );
        }
    }
    state.with(|state| state.window_icons = Some(icons));
}
