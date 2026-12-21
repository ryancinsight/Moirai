//! Error type of the execution contexts.

use core::fmt;

/// Failure of an execution-context operation.
///
/// No execution context can fail today: chunked work runs to completion on the
/// caller and the scheduler, and a panic in user code propagates to the caller
/// as a panic. The enum has no variants, so `Result<T, ExecutionError>` has the
/// size of `T` and a `match error {}` proves an `Err` impossible inside this
/// crate. It is `#[non_exhaustive]` so a context that gains a real failure mode
/// (for example a bounded async queue that can refuse work) can add a variant
/// without breaking callers; code outside this crate handles `Err` with a
/// wildcard arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionError {}

impl fmt::Display for ExecutionError {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {}
    }
}

impl std::error::Error for ExecutionError {}

/// Unwrap a result whose error type is uninhabited.
pub(crate) fn infallible<T>(result: Result<T, ExecutionError>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => match error {},
    }
}
