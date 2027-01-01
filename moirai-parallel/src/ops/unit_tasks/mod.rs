//! Whole-unit tasks sized by the bytes each unit moves (ADR 0059).
//!
//! The operators take `unit_bytes` as a plain `usize` hint, since it is read
//! once per call to size the tasks; [`units_per_task_of`] and
//! [`unit_task_size`] are the typed [`ByteSize`](moirai_core::bytes::ByteSize)
//! forms of the planning arithmetic.
//!
//! A unit is a lane, row or matrix: a fixed run of elements that one closure
//! call transforms together. How many units a task carries, and whether the
//! pass runs in parallel at all, depend on the bytes a unit moves â€” including

mod driver;
mod layout;
mod many;
mod pair;
mod range;
mod single;
mod triple;

#[cfg(test)]
mod tests;

#[allow(deprecated)] // Keeps the deprecated raw form reachable until 0.17.0.
pub use layout::units_per_task;
pub use layout::{UNIT_TASK_BYTES, unit_task_size, units_per_task_of};
pub use many::{for_each_unit_task_many_mut_with, try_for_each_unit_task_many_mut_with};
pub use pair::{for_each_unit_task_pair_mut_with, try_for_each_unit_task_pair_mut_with};
pub use range::{for_each_unit_task_range_with, try_for_each_unit_task_range_with};
pub use single::{for_each_unit_task_mut_with, try_for_each_unit_task_mut_with};
pub use triple::{for_each_unit_task_triple_mut_with, try_for_each_unit_task_triple_mut_with};
