//! Job panic containment and mandatory completion boundaries.
use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Run `task`, reporting whether it returned.
///
/// A panic payload is dropped here, inside a second catch: a payload whose `Drop`
/// panics would otherwise unwind out of the job past the completion accounting
/// (a scope waiter would then return while scoped jobs still borrow its frame),
/// so that case aborts, as `std::thread::scope` does.
pub(crate) fn run_caught(task: impl FnOnce()) -> bool {
    match catch_unwind(AssertUnwindSafe(task)) {
        Ok(()) => true,
        Err(payload) => {
            dispose_caught(payload);
            false
        }
    }
}

/// Drop a caught panic payload, aborting if its `Drop` panics.
///
/// Shared by every job type, so the second catch is compiled once rather
/// than once per closure passed to [`run_caught`].
#[cold]
#[inline(never)]
fn dispose_caught(payload: Box<dyn Any + Send>) {
    abort_on_unwind(move || drop(payload));
}

/// Protect a boundary whose caller cannot safely continue on unwind.
pub(crate) fn abort_on_unwind(operation: impl FnOnce()) {
    // Retain the payload until abort. Its destructor may itself panic.
    if let Err(_payload) = catch_unwind(AssertUnwindSafe(operation)) {
        std::process::abort();
    }
}
