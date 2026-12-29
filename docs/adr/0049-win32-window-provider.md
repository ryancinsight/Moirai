# ADR 0049: Win32 window provider

Status: Accepted (event wait superseded by [ADR 0096](0096-gui-event-wait-seam.md))

An embedded HWND must leave its sibling's messages for the outer loop.
A standalone form instead owns the creating thread. Filtering every
[PeekMessageW](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-peekmessagew)
by form HWND excludes hidden input service windows, even though the queue
wait wakes for their messages. Provide explicit thread dispatch for the
sole loop owner. The message budget applies across all recipients. Dispatch
without a state borrow and drain only the form's own events. Preserve a
quit code for the enclosing caller. A [two-window test](../../moirai-pal/src/windows/window/tests/dispatch.rs)
checks isolation, delivery and quit. The installed input method requires
an independent application-level composition test.

With `metrics` enabled, count the [composition flags](https://learn.microsoft.com/en-us/windows/win32/intl/wm-ime-composition)
and [processed keys](https://learn.microsoft.com/en-us/windows/win32/api/imm/nf-imm-immgetvirtualkey)
at the window procedure. Count each flag independently. Message counts
are per window and saturate at the counter limit. Do not retain key codes,
text or window handles. Emit one debug event at owner drop after leaving
the callback, with no outstanding state borrow. Normal builds omit all
counters. Test isolation with two HWNDs and confirm installed IME behavior
separately using the consumer's foreground desktop.

The [Server 2025 comparison](https://github.com/ryancinsight/metis/actions/runs/52440997699/job/162223744114)
at `9d97a877` verified that the application can lose composition before
Windows dispatches any IME message. With `SystemRoot` alone the native
window received two starts, 27 preview flags, one result, two ends and
no character messages. Without this path the window received eleven
characters and no composition. The same desktop's EDIT control retained
composition after the first Escape. Compare transaction boundaries and
values across controls, since the EDIT's default procedure also delivers
characters. Keep the event handling unchanged.

Date: 2026-09-08

Revision 2026-09-08: add a bounded message-queue wait so native consumers can
run an event-driven loop without busy polling or an unbounded blocking call;
retained events are drained before the operating-system wait. Add bounded
Windows IME composition phases and surface retrieval failures through the
provider result.

Revision 2026-09-10: add signed horizontal and vertical wheel detents with a
modifier snapshot to the same bounded event seam. Preserve Win32 client
coordinates and message-state modifiers without sampling global key state.

Revision 2026-09-10: decode generic Control, Shift and Alt transitions from
the keyboard message scan-code and extended-key fields so simultaneous left
and right modifiers remain independent. Record system-key events before
forwarding them to `DefWindowProcW`, preserving the operating system's menu
and close-command behavior.

Revision 2026-09-12: render the retained client frame for both `WM_PRINT` and
`WM_PRINTCLIENT`, so the standard `PrintWindow` capture path observes the same
input-sensitive pixels as `WM_PAINT` without a consumer-specific renderer.

Revision 2026-09-15: attach the provider's tracked modifier snapshot to every
`KeyDown` and `KeyUp` event. The keydown snapshot is taken after the pressed
transition, while the keyup snapshot is taken after the released transition,
so a consumer can distinguish `Ctrl+O` from an unmodified `O` without sampling
global keyboard state. Repeated-key status remains a separate value.

Revision 2026-11-09: capture the mouse on button-down and release it on the
button-up that leaves no button held, when this window still owns the capture,
so a release outside the client area still produces its `PointerUp`. The event
is queued before the capture call so messages the losing window sends back
follow it; a capture failure is returned by the next `poll_events` or
`wait_events` call, and the event arrives on the call after it. Every button-down requests the
capture: a press reaches this window only when no peer holds it, and a press
after the capture was lost mid-drag takes it back. The request returns early
when this window already owns the capture, because `SetCapture` would send
`WM_CAPTURECHANGED` to the window itself.

Revision 2026-12-12. The provider reads optional executable icon group 1
after placement, before first show. It loads both sizes at the window DPI
before sending either [WM_SETICON](https://learn.microsoft.com/windows/win32/winmsg/wm-seticon).
Per-window private handles avoid shared-size caching and class-global state.
The HWND's shared callback state retains both through default processing
of WM_NCDESTROY, including when the owner's DestroyWindow call fails.
Releasing them outside the state borrow permits reentry. Missing artwork preserves
the system default. Invalid declared artwork fails creation. The native
and WebView2 paths share this construction and require no new handle API.

Driver: MOI-WINDOW-WIN32-2026-09-08 (delivered; see repository history),
[Metis desktop](../../metis/backlog.md#METIS-DESKTOP-001)

## Context

Moirai's PAL owns native readiness reactors and the browser DOM boundary, but it
has no native window or operating-system event producer. Atlas applications
currently receive `PlatformEvent` values only from their caller. Adding a GUI
toolkit would duplicate Moirai's scheduler and process ownership and would not
provide a common bounded frame and authority boundary for Metis.

## Decision

Add a Windows-only `moirai_pal::windows::window` provider using the existing
Windows system-binding dependency. `NativeWindow::new` validates a bounded
`WindowConfig`, registers one process-local window class, creates an HWND and
retains callback state in an owned allocation. The public handle is thread-bound
because Win32 window procedures and message queues are thread-affine.

`NativeWindow::poll_events` removes only messages addressed to its HWND and
returns a bounded batch. The window procedure translates `WM_CLOSE`, focus
changes, mouse-button and movement messages, `WM_MOUSEWHEEL`,
`WM_MOUSEHWHEEL`, `WM_KEYDOWN`, `WM_CHAR`, `WM_SIZE` and `WM_DPICHANGED` into
the provider's value events. `WM_SYSKEYDOWN` and `WM_SYSKEYUP` are recorded as
keyboard events and then passed to `DefWindowProcW` so system menu and close
commands remain available. Key events retain the modifier snapshot captured
from this window: keydown includes the newly pressed modifier and keyup
excludes the released modifier. Wheel deltas retain their signed Win32 detent
count and client coordinates; Control and Shift come from the wheel message's
button-state word, while Alt and the Windows key come from modifier key
transitions observed by this window. Generic modifier virtual keys use the
scan-code and extended-key fields to preserve left/right state. Focus loss
clears the tracked state, and the provider never samples global key state.
A button-down message captures the mouse for the window and a button-up
message whose button-state word holds no button releases it when this window
still owns the capture; a capture held by another window is left alone. A
release outside the client area therefore still produces its `PointerUp` with
signed client coordinates. Every button-down requests the capture, so a press after the
capture was lost mid-drag takes it back; a window that already owns the
capture is not asked again, which would notify the window itself. A failed
capture call is returned by the next `poll_events` or `wait_events` call and
never replaces the button event, which arrives on the call after it.
`WM_NCDESTROY` reports
completed destruction. Surrogate pairs are combined before text delivery.
`WM_IME_STARTCOMPOSITION`, `WM_IME_COMPOSITION` and `WM_IME_ENDCOMPOSITION`
become `TextComposition` events carrying start, preedit, commit or cancel
phases. IME strings are read through the existing Windows system binding,
capped at `MAX_COMPOSITION_UNITS` and validated as UTF-16 before they enter the
event queue. An active composition is canceled when a composition message has
no string flag or when the composition ends, so an empty update cannot leave a
stale preedit value in a consumer.
`present_argb8888` validates
the dimensions and exact pixel count, reuses the retained vector when possible,
and invalidates the client area. `WM_PAINT`, `WM_PRINT` and `WM_PRINTCLIENT` use
a top-down 32-bit DIB and `StretchDIBits` to repaint the retained frame.
`Drop` calls `DestroyWindow` only
for a live handle; callback state is cleared at `WM_NCDESTROY` and remains owned
by the Rust handle until destruction returns.

`NativeWindow::wait_events` is the event-driven companion to `poll_events`. It
first drains retained events (including constructor lifecycle state and queue
overflow) so readiness is not lost, then waits on the owning thread's queue for
a caller-supplied finite duration capped at 30 seconds. A timeout returns an
empty batch; the provider never sleeps or spins on behalf of the consumer.

The provider contains no process, filesystem, network, WebView or authorization
policy. Those capabilities remain in Moirai's existing lifecycle APIs or in the
consumer's host policy. The class and event limits are constants so a consumer
cannot turn message traffic or pixel dimensions into unbounded allocation.

## Alternatives

Winit, tao, egui, GPUI, Iced and Tauri were rejected because they introduce a
second runtime and do not extend the existing Moirai PAL contract. A global
window map was rejected because it adds shared mutable state and cross-window
identity races. Calling Win32 from each Atlas consumer was rejected because it
duplicates unsafe callback ownership and makes teardown inconsistent. Keeping
application-supplied events only would leave the native host gap open.

## Safety and failure behavior

Every Win32 call is isolated in this module and its `SAFETY` comment states the
pointer, lifetime and thread assumptions. The callback never unwinds across the
system ABI. Null callback state, invalid UTF-16 and invalid client dimensions
fall back to the default window procedure or a bounded diagnostic event; they
do not dereference an unproven pointer. Frame presentation retains no borrowed
pointer after the call returns. A failed creation or repaint returns an `io::Error`
with the native error code; no silent fallback renderer is selected.

This increment is Windows-only and supplies a software frame surface, native
IME event production and wheel/modifier input. WebView2 COM hosting,
accessibility providers, OS
permission enforcement and macOS/Linux implementations require separate
providers and runtime evidence. Application editing policy still owns how a
consumer displays or commits the composition phases.

## Verification

Unit tests cover value-level decoding, composition bounds and queue limits. A
Windows test creates a real window, pumps creation and destruction messages,
posts representative messages including IME start/end, verifies
lifecycle/resize/DPI/text values and presents a bounded frame; a second native
test verifies retained initial readiness, rejects an overlong wait, proves a
posted input wakes the finite wait and observes an empty queue afterward; a
third native test drives generic left/right Alt messages, verifies the tracked
modifier remains set until both sides release, and sends the real
`WM_SYSCOMMAND(SC_CLOSE)` close command used by Alt+F4. The tests do not claim
a particular installed IME or CJK keyboard journey. The lifecycle test also
asserts that an ordinary key retains simultaneous Control and Shift state and
that releasing a modifier clears it from the corresponding keyup snapshot.
The PAL package must pass warning-denied Clippy and native tests on Windows;
cross-target library checks verify that non-Windows and WASM builds do not
compile the provider. Miri cannot execute Win32 calls, so the FFI path is
covered by the Windows host test and the documented pointer/lifetime boundary.
