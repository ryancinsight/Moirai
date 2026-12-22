# ADR 0096: GUI event-wait seam

Status: Accepted

Date: 2026-12-22

Driver: #848 step 1 (roadmap row 0.14.12). Supersedes the event-wait part
of [ADR 0049](0049-win32-window-provider.md).

## Context

ADR 0049 put the Win32 window provider in `moirai-pal` so that a GUI toolkit
would not duplicate Moirai's scheduler. #848 keeps that reason for the event
wait and moves everything else (windows, WebView hosts, menus, dialogs,
accessibility, browser DOM and canvas) to Métis. Before the code can move,
Moirai has to publish the part Métis will still need from it, with no
presentation type in it.

What the provider actually did was narrower than "reactor integration".
`NativeWindow::wait_events` and the WebView2 pump each called
`MsgWaitForMultipleObjectsEx(None, ms, QS_ALLINPUT, MWMO_INPUTAVAILABLE)`:
a wait on the thread's message queue and nothing else. Nothing could end it
early from another thread, so a future polled on the GUI thread whose
readiness, timer or channel wake arrived mid-wait was not seen until the next
message or the timeout.

Moirai's native reactor (epoll, kqueue, `WSAPoll`) and timer heap each run on
their own driver thread and report progress only by waking a `Waker` (ADR
0014, `timer::driver`). A GUI thread therefore never needs to run the reactor
or know the next timer deadline. It needs a waker that interrupts its wait,
and a wait that ends on that waker or on operating-system input.

## Decision

Add `moirai_pal::event_wait`, compiled on every target and generic over
nothing:

```rust
pub trait WakeTarget: Send + Sync + 'static { fn wake(&self); }

#[derive(Clone)]
pub struct WakeHandle { /* Arc<dyn WakeTarget> */ }
impl WakeHandle {
    pub fn from_target(target: Arc<dyn WakeTarget>) -> Self;
    pub fn wake(&self);
    pub fn waker(&self) -> Waker;
}

pub enum WaitOutcome { Woken, OsInput, TimedOut }

// not on wasm32
pub struct EventWait { /* thread-bound */ }
impl EventWait {
    pub fn new() -> io::Result<Self>;
    pub fn wake_handle(&self) -> WakeHandle;
    pub fn waker(&self) -> Waker;
    pub fn wait(&self, timeout: Option<Duration>) -> io::Result<WaitOutcome>;
    pub fn wait_until(&self, deadline: Option<Instant>) -> io::Result<WaitOutcome>;
}
```

1. **One wake flag, one OS primitive.** A wake sets an atomic flag and, only
   when it was clear, signals the OS primitive; a wait consumes the flag. The
   flag, not the primitive, decides `Woken`, so a stale signal is a spurious
   return the wait loop absorbs, and coalesced wakes cost one signal. The
   flag swap is acquire-release, so writes before a wake are visible after
   `Woken`.
2. **Windows.** The primitive is an unnamed auto-reset event.
   `wait_until` calls `MsgWaitForMultipleObjectsEx([event], ms, QS_ALLINPUT,
   MWMO_INPUTAVAILABLE)`: the same queue mask and flag ADR 0049 used, plus the
   event. Input already peeked still ends the wait, so `OsInput` is level
   triggered and a wake reported first loses no input. Messages are neither
   removed nor dispatched; the caller drains them.
3. **Other native targets.** Moirai owns no GUI queue there, so the wait ends
   only on a wake or the deadline. The primitive is a private mutex and
   condition variable, not the thread's park token, so the wait neither
   consumes nor is ended by another park user's unpark on the same thread;
   a spurious return is absorbed like a stale event. `EventWait` is `!Send`
   and `!Sync` because on Windows the message queue belongs to the creating
   thread, and every target keeps the same rule.
4. **Deadlines.** `None` waits without a limit; Windows passes `INFINITE`.
   A finite remainder is rounded up to whole milliseconds and kept below
   `INFINITE`, and a native wait that ends early is repeated with the new
   remainder, so `TimedOut` is never reported before the deadline. A zero or
   passed deadline still reports a pending wake, then pending input. `wait`
   clamps its timeout with `timer::clamped_deadline`.
5. **Foreign loops.** winit, AppKit and UIKit run loops and the browser event
   loop keep their own wait. They supply their wake primitive as a
   `WakeTarget` (winit's `EventLoopProxy`, a `CFRunLoopSource` signal plus
   `CFRunLoopWakeUp`, a Rust-side flag the next animation frame reads) and
   poll their Moirai futures with `WakeHandle::waker`. No timer deadline is
   exported, because the timer worker fires that waker itself.
6. **Browser.** The JavaScript thread cannot block, so `EventWait` is not
   compiled for `wasm32`. Browser scheduling stays as ADR 0007 has it:
   `spawn_local` runs futures on the event loop, `WebAnimationFrame` and
   `WebTimer` own their registrations, and their wakes already re-enter the
   loop. `WakeHandle` and `WakeTarget` compile there so shared Métis code can
   name them.
7. **Moirai's own callers.** `NativeWindow::wait_events` now waits through an
   `EventWait` it creates on first use, and the WebView2 pump waits through
   an `EventWait` per callback wait. Neither calls a crate-private wait, so
   both move to Métis unchanged. Both keep their bounds (30 s and the
   WebView limit), their drain-first order and their results; only an
   early native timeout is now finished instead of returned.
8. **Win32 modal loops.** While a window is in a system modal loop (moving,
   sizing, a menu), Windows runs its own message loop and the `EventWait`
   is not waiting, so a wake sets the flag and the event but is seen only
   when the modal loop ends. A Métis window that must make progress during
   one needs a wake that also posts a message to the window (for example a
   `WakeTarget` that calls `PostMessageW`), or a timer inside the modal
   loop.

ADR 0049's section on `wait_events` stays true of the provider's contract;
the wait it describes is now this seam. When #848 step 2 moves the provider
to Métis, Métis's window keeps an `EventWait`, may hand out its
`wake_handle`, and calls nothing else of Moirai's for waiting.

## Alternatives

- **Export the next timer deadline and a reactor poll** so a foreign loop
  sets its own timeout and drives readiness inline. Rejected: Moirai's
  reactor and timer already run on driver threads, so the deadline would
  only duplicate a wake the waker delivers, and running the reactor on the
  GUI thread would contend with its driver (ADR 0067 decision 10 admits one
  poller).
- **`PostThreadMessageW` as the Windows wake.** Rejected: thread messages are
  dropped by modal loops (menus, dialogs, window moves) and need a queue to
  exist; an event handle in the wait does neither.
- **Waiting on the reactor's own handle.** `WSAPoll` has no waitable handle,
  and a completion port (ADR 0067) is not a documented
  `MsgWaitForMultipleObjects` target.
- **A Unix wait on caller descriptors** (a Wayland or X11 connection beside
  an eventfd). Deferred: Métis drives Linux and macOS through winit, whose
  proxy is a `WakeTarget`. A descriptor-set wait can be added beside
  `EventWait` if a consumer owns its display connection.
- **A generic `EventWait<T: WakeTarget>`.** Rejected: one `dyn` call per
  wake keeps one copy of the wait code.

## Verification

Linux unit tests in `event_wait::tests` cover millisecond rounding and the
`INFINITE` bound, a zero and a passed deadline, a wake before the wait,
coalesced wakes, a timeout that never ends early, wakes from another thread
through the handle and through a moved `Waker`, a Moirai `Timer` waking the
wait from the timer worker, a foreign `WakeTarget`, and a wake after the wait
is dropped. A compile-fail doctest keeps `EventWait` off other threads. A
Windows test posts a thread message and checks `OsInput`, wake-before-input
ordering and that removal clears the input; it and the existing
`wait_events` tests run on the Windows runner. The Windows build is
cross-checked with warning-denied Clippy for `x86_64-pc-windows-msvc` with
and without `webview2`, and the browser build with `wasm32-unknown-unknown`.
