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
use std::sync::OnceLock;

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

/// Fixed-capacity registry used by the process-wide API and isolated tests.
struct HookRegistry {
    hooks: [OnceLock<IdleHook>; MAX_IDLE_HOOKS],
}

impl HookRegistry {
    const fn new() -> Self {
        Self {
            hooks: [const { OnceLock::new() }; MAX_IDLE_HOOKS],
        }
    }

    fn register(&self, hook: IdleHook) -> Result<(), IdleHookRegistrationError> {
        // A failed set observes a published slot. Visiting slots in order
        // therefore maintains a contiguous, immutable prefix under races.
        for slot in &self.hooks {
            if slot.set(hook).is_ok() {
                return Ok(());
            }
        }
        Err(IdleHookRegistrationError::CapacityExhausted)
    }

    fn snapshot(&self) -> &[OnceLock<IdleHook>] {
        // Linearize at the first unpublished slot (or the final load when
        // full). Reentrant registrations cannot extend this borrowed slice.
        let count = self
            .hooks
            .iter()
            .take_while(|slot| slot.get().is_some())
            .count();
        &self.hooks[..count]
    }

    fn run(&self) {
        for slot in self.snapshot() {
            let hook = slot.get().expect("published hooks are never removed");
            hook();
        }
    }
}

static HOOKS: HookRegistry = HookRegistry::new();

/// Registers `hook` to run on every worker thread before it parks for work.
///
/// Registration fills the next fixed slot and never allocates. Hooks run in
/// registration order, and duplicate function pointers are retained as
/// separate registrations. A callback may register a later hook without
/// changing the snapshot being executed.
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
    HOOKS.register(hook)
}

/// Runs the hooks registered for the calling worker.
///
/// Each invocation borrows the immutable prefix published before the
/// snapshot boundary. A callback panic stops
/// the current snapshot and propagates to the caller; it does not poison the
/// registry because callbacks run after slot publication. On a scheduler
/// worker the worker catches it, closes admission, drains the jobs already
/// queued, and then resumes the panic.
pub fn run_idle_hooks() {
    HOOKS.run();
}

#[cfg(test)]
mod tests;
