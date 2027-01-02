//! Loom-instrumented model primitives for the deque family.
//!
//! Under `--cfg loom` every alias routes to loom's tracked equivalent, so the
//! model checker enumerates the interleavings of the production code itself
//! instead of a protocol copy; without the cfg each alias is exactly the std
//! type it replaces and compiles to identical code. The gap audit
//! `MOI-GAP-CHASE-LEV-LOOM-COVERAGE-001` tracks what remains unmodelled:
//! the slot cells stay an uninstrumented `UnsafeCell`, so loom witnesses the
//! index and gate protocol through the atomic aliases and observes values
//! only through the endpoint return channel.

// Select the synchronization provider once. Each consumer imports only
// its own atomic operations, including the standalone resize-gate model.
#[cfg(loom)]
pub(crate) use loom::sync::{Arc, atomic};
#[cfg(not(loom))]
pub(crate) use std::sync::{Arc, atomic};
