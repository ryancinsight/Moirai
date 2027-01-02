//! Worker-side idle hooks for quiescent resource reclamation.
//!
//! Executor workers are long-lived: they outlive individual data-parallel
//! operations, so thread-local scratch buffers and allocator arenas can remain
//! resident for the process lifetime. A consumer that can name a cheap,
//! owner-thread-only reclamation step registers it here; workers run the hooks
//! after exhausting their spin budget and before parking for more work.
//!
//! Registration is bounded and allocation-free. The fixed capacity makes an
//! accepted registration a guarantee that the hook appears in every later
//! snapshot, instead of accepting entries that the old snapshot bound could
//! silently discard.

use std::fmt;
use std::sync::{Mutex, MutexGuard, OnceLock};

/// Maximum number of process-wide worker idle hooks.
///
/// A registration beyond this capacity returns
/// [`IdleHookRegistrationError::CapacityExhausted`] without changing the
/// registry.
pub const MAX_IDLE_HOOKS: usize = 16;

/// A worker idle hook: a plain function pointer called on the worker thread
/// immediately before it parks for work.
pub type IdleHook = fn();

/// Failure returned when a worker idle hook cannot be admitted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum IdleHookRegistrationError {
    /// The fixed registry has no remaining registration slot.
    CapacityExhausted,
}

impl fmt::Display for IdleHookRegistrationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CapacityExhausted => write!(
                formatter,
                "worker idle-hook registry capacity ({MAX_IDLE_HOOKS}) is exhausted"
            ),
        }
    }
}

impl std::error::Error for IdleHookRegistrationError {}

/// Slot storage guarded by one mutex so generation counters update atomically
/// with slot occupancy.
struct RegistrySlots {
    hooks: [Option<IdleHook>; MAX_IDLE_HOOKS],
    generations: [u64; MAX_IDLE_HOOKS],
}

impl fmt::Debug for RegistrySlots {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RegistrySlots")
            .field("active", &self.hooks.iter().flatten().count())
            .finish_non_exhaustive()
    }
}

/// Fixed-capacity registry used by the process-wide API and isolated tests.
#[derive(Debug)]
struct HookRegistry {
    hooks: Mutex<RegistrySlots>,
}

impl HookRegistry {
    const fn new() -> Self {
        Self {
            hooks: Mutex::new(RegistrySlots {
                hooks: [None; MAX_IDLE_HOOKS],
                generations: [0; MAX_IDLE_HOOKS],
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, RegistrySlots> {
        self.hooks
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn insert_in_first_empty(
        slots: &mut RegistrySlots,
        hook: IdleHook,
    ) -> Result<(usize, u64), IdleHookRegistrationError> {
        let Some(index) = slots.hooks.iter().position(Option::is_none) else {
            return Err(IdleHookRegistrationError::CapacityExhausted);
        };
        let generation = slots.generations[index].wrapping_add(1);
        slots.generations[index] = generation;
        slots.hooks[index] = Some(hook);
        Ok((index, generation))
    }

    fn register(&self, hook: IdleHook) -> Result<(), IdleHookRegistrationError> {
        let mut slots = self.lock();
        Self::insert_in_first_empty(&mut slots, hook).map(|_| ())
    }

    fn register_once(&self, hook: IdleHook) -> Result<bool, IdleHookRegistrationError> {
        let mut slots = self.lock();
        if slots
            .hooks
            .iter()
            .flatten()
            .any(|&existing| core::ptr::fn_addr_eq(existing, hook))
        {
            return Ok(false);
        }
        Self::insert_in_first_empty(&mut slots, hook).map(|_| true)
    }

    fn register_scoped_slot(
        &self,
        hook: IdleHook,
    ) -> Result<(usize, u64), IdleHookRegistrationError> {
        let mut slots = self.lock();
        Self::insert_in_first_empty(&mut slots, hook)
    }

    fn unregister_slot(&self, slot: usize, generation: u64) {
        let mut slots = self.lock();
        if slots.generations.get(slot).copied() == Some(generation) {
            slots.hooks[slot] = None;
            slots.generations[slot] = generation.wrapping_add(1);
        }
    }

    fn run(&self) {
        let snapshot = {
            let slots = self.lock();
            slots.hooks
        };
        for hook in snapshot.into_iter().flatten() {
            hook();
        }
    }
}

/// RAII handle that releases its worker idle-hook slot on drop.
///
/// The slot is cleared only if its generation still matches this handle, so a
/// stale handle cannot remove a hook registered after the slot was reused.
#[derive(Debug)]
pub struct IdleHookGuard {
    slot: usize,
    generation: u64,
    #[cfg(test)]
    target: Option<std::sync::Arc<HookRegistry>>,
}

impl Drop for IdleHookGuard {
    fn drop(&mut self) {
        #[cfg(test)]
        if let Some(target) = &self.target {
            target.unregister_slot(self.slot, self.generation);
            return;
        }
        registry().unregister_slot(self.slot, self.generation);
    }
}

/// Process-wide worker idle-hook registry.
static HOOKS: OnceLock<HookRegistry> = OnceLock::new();

fn registry() -> &'static HookRegistry {
    HOOKS.get_or_init(HookRegistry::new)
}

/// Registers `hook` to run on every worker thread before it parks for work.
///
/// Registration fills the next fixed slot and never allocates. Hooks run in
/// registration order, and duplicate function pointers are retained as
/// separate registrations. The registry lock is released before callbacks
/// execute, so a callback may register a later hook without deadlocking.
///
/// # Errors
/// Returns [`IdleHookRegistrationError::CapacityExhausted`] when all
/// [`MAX_IDLE_HOOKS`] slots are occupied. A rejected registration leaves every
/// existing slot unchanged.
///
/// # Panics in a hook
/// A hook that panics on a scheduler worker shuts that scheduler down: the
/// worker closes admission, so later submissions get
/// [`ExecutorError::ShuttingDown`](moirai_core::error::ExecutorError::ShuttingDown),
/// drains the jobs already queued, and then resumes the panic.
pub fn register_idle_hook(hook: IdleHook) -> Result<(), IdleHookRegistrationError> {
    registry().register(hook)
}

/// Registers `hook` only if an identical function pointer is not already
/// present in the process-wide idle-hook registry.
///
/// Returns `Ok(true)` when a new slot was allocated and `Ok(false)` when `hook`
/// was already registered (even if the registry is full).
///
/// # Errors
/// Returns [`IdleHookRegistrationError::CapacityExhausted`] when `hook` is not
/// yet registered and all [`MAX_IDLE_HOOKS`] slots are occupied.
pub fn register_idle_hook_once(hook: IdleHook) -> Result<bool, IdleHookRegistrationError> {
    registry().register_once(hook)
}

/// Registers `hook` and returns an [`IdleHookGuard`] that frees its slot when
/// dropped.
///
/// # Errors
/// Returns [`IdleHookRegistrationError::CapacityExhausted`] when all
/// [`MAX_IDLE_HOOKS`] slots are occupied.
pub fn register_idle_hook_scoped(
    hook: IdleHook,
) -> Result<IdleHookGuard, IdleHookRegistrationError> {
    let (slot, generation) = registry().register_scoped_slot(hook)?;
    Ok(IdleHookGuard {
        slot,
        generation,
        #[cfg(test)]
        target: None,
    })
}

/// Runs the hooks registered for the calling worker.
///
/// The fixed function-pointer snapshot is copied while the registry lock is
/// held and callbacks run after that lock is released. A callback panic stops
/// the current snapshot and propagates to the caller; it does not poison the
/// registry because callbacks never run while the lock is held. On a scheduler
/// worker the worker catches it, closes admission, drains the jobs already
/// queued, and then resumes the panic.
pub fn run_idle_hooks() {
    registry().run();
}

#[cfg(test)]
mod tests;
