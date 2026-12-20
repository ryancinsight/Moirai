use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, Ordering};

/// The waker slot of a [`TaskState`](super::state::TaskState): an `Option<Waker>` behind a tiny
/// self-contained spin lock.
///
/// [`std::sync::Mutex`] was rejected for this slot: `Mutex<Option<Waker>>` is
/// 32 bytes on macOS, where std reaches its `pthread_mutex_t` through a lazily
/// boxed pointer, against 24 on the futex targets (Linux, Windows), and with it
/// the per-task state was 80 bytes on macOS. The lock here is one flag byte
/// plus padding, and the critical sections move an already-cloned waker, run
/// [`Waker::will_wake`](std::task::Waker::will_wake) over a short member list,
/// or take the waker out — all
/// bounded, never blocking, so spinning with a yield is safe under any
/// scheduler.
pub(super) struct WakerSlot {
    locked: AtomicBool,
    slot: UnsafeCell<Option<std::task::Waker>>,
}

struct WakerSlotGuard<'slot> {
    locked: &'slot AtomicBool,
}

impl Drop for WakerSlotGuard<'_> {
    fn drop(&mut self) {
        self.locked.store(false, Ordering::Release);
    }
}

impl WakerSlot {
    pub(super) const fn new() -> Self {
        Self {
            locked: AtomicBool::new(false),
            slot: UnsafeCell::new(None),
        }
    }

    /// Run `body` with exclusive access to the slot.
    pub(super) fn with_slot<R>(&self, body: impl FnOnce(&mut Option<std::task::Waker>) -> R) -> R {
        let mut spins = 0_usize;
        while self
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            // Bounded spin first, then yield: the critical sections are short,
            // but a preempted holder must never deadlock the contender.
            if spins < 16 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
            spins += 1;
        }
        let guard = WakerSlotGuard {
            locked: &self.locked,
        };
        // SAFETY: the `locked` flag is held by this call, so this borrow is the
        // only slot access; it ends before the flag is released.
        let slot = unsafe { &mut *self.slot.get() };
        let result = body(slot);
        drop(guard);
        result
    }

    #[cfg(test)]
    pub(super) fn is_locked(&self) -> bool {
        self.locked.load(Ordering::Acquire)
    }
}

// SAFETY: the slot is reached only through `with_slot`, which serializes access
// with the `locked` flag; a `Waker` is `Send`, so moving one between threads
// through the slot is sound.
unsafe impl Send for WakerSlot {}
// SAFETY: see above; `with_slot` serializes every access to the slot with `locked`.
unsafe impl Sync for WakerSlot {}
