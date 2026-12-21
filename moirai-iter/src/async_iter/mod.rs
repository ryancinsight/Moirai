//! Async iterator implementations for I/O-bound workloads.

mod adapters;
mod consumers;
mod drain;
mod in_place;
mod parallel;
mod slot;
mod sources;
mod traits;

pub use adapters::{
    AsyncEnumerate, AsyncFilter, AsyncMap, AsyncParallelAdapter, AsyncSkip, AsyncTake, AsyncZip,
};
pub use consumers::{AsyncCollect, AsyncFold, AsyncForEach, AsyncNext, AsyncReduce};
pub use parallel::{ParAsyncFilter, ParAsyncMap, ParFilterFn, ParMapFn};
pub use sources::{AsyncRangeIter, AsyncVecIter};
pub use traits::{AsyncIterator, AsyncParallelIterator, IntoAsyncIterator};

#[cfg(test)]
#[path = "../async_iter_tests.rs"]
mod async_iter_tests;

#[cfg(test)]
#[path = "../async_iter_fast_path_tests.rs"]
mod fast_path_tests;
