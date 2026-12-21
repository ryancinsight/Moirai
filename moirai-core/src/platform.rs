//! Platform abstraction layer for cross-platform compatibility.
//!
//! This module provides a unified interface for platform-specific functionality,
//! following the Dependency Inversion Principle (SOLID) and making the code more
//! composable (CUPID).

// Re-export common types based on platform
#[cfg(feature = "std")]
pub use std::{
    boxed::Box,
    collections::HashMap,
    string::String,
    sync::Arc,
    time::{Duration, Instant},
    vec::Vec,
};

#[cfg(not(feature = "std"))]
pub use alloc::{boxed::Box, string::String, sync::Arc, vec::Vec};

#[cfg(not(feature = "std"))]
pub use core::time::Duration;

// Platform-specific atomic operations
#[cfg(feature = "std")]
pub use std::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, compiler_fence, fence,
};

#[cfg(not(feature = "std"))]
pub use core::sync::atomic::{
    AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering, compiler_fence, fence,
};

// Platform-specific cell types
#[cfg(feature = "std")]
pub use std::cell::{Cell, RefCell, UnsafeCell};

#[cfg(not(feature = "std"))]
pub use core::cell::{Cell, RefCell, UnsafeCell};

// Platform-specific memory operations
#[cfg(feature = "std")]
pub use std::mem::{self, MaybeUninit, align_of, forget, replace, size_of, swap};

#[cfg(not(feature = "std"))]
pub use core::mem::{self, MaybeUninit, align_of, forget, replace, size_of, swap};

// Platform-specific pointer operations
#[cfg(feature = "std")]
pub use std::ptr::{self, NonNull, null, null_mut};

#[cfg(not(feature = "std"))]
pub use core::ptr::{self, NonNull, null, null_mut};

// Platform-specific marker types
#[cfg(feature = "std")]
pub use std::marker::{PhantomData, Send, Sync};

#[cfg(not(feature = "std"))]
pub use core::marker::{PhantomData, Send, Sync};

// Platform-specific ops
#[cfg(feature = "std")]
pub use std::ops::{Deref, DerefMut, Drop, Fn, FnMut, FnOnce};

#[cfg(not(feature = "std"))]
pub use core::ops::{Deref, DerefMut, Drop, Fn, FnMut, FnOnce};

// Platform-specific formatting
#[cfg(feature = "std")]
pub use std::fmt::{self, Debug, Display};

#[cfg(not(feature = "std"))]
pub use core::fmt::{self, Debug, Display};

// Time abstraction for no-std environments
/// Monotonic tick, available with and without `std`.
///
/// Without `std` there is no platform clock, so the `no_std`
/// [`Instant`] is this type: a tick, not a point in wall-clock time.
/// [`TickInstant::now`] returns the next value of one process-wide counter:
/// successive calls are strictly ordered, but the difference between two of
/// them counts calls, not nanoseconds. [`TickInstant::duration_since`]
/// reports the tick difference as nanoseconds, so a duration between two
/// `now()` ticks is an ordering, not a measurement.
///
/// To measure time, read a monotonic hardware or OS clock yourself and wrap
/// its nanosecond reading with [`TickInstant::from_ticks`]. Durations between
/// two such instants are then real. Do not mix the two sources: `now()`, and
/// so [`TickInstant::elapsed`], keep counting calls.
///
/// This type exists in every build, so code that supplies its own clock
/// compiles the same whether or not another crate in the graph enables
/// `moirai-core/std` (which turns [`Instant`] into [`std::time::Instant`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TickInstant(u64);

impl TickInstant {
    /// The next tick of the process-wide counter.
    ///
    /// This counts calls; it does not read a clock. See the type docs.
    pub fn now() -> Self {
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        TickInstant(COUNTER.fetch_add(1, Ordering::Relaxed))
    }

    /// An instant from a caller-supplied clock reading.
    ///
    /// Pass a monotonic reading in nanoseconds, such as a hardware timer
    /// scaled to nanoseconds; durations between instants built this way are
    /// then wall-clock durations.
    ///
    /// ```
    /// use core::time::Duration;
    /// use moirai_core::platform::TickInstant;
    ///
    /// let start = TickInstant::from_ticks(1_000);
    /// let end = TickInstant::from_ticks(4_500);
    /// assert_eq!(end.duration_since(start), Duration::from_nanos(3_500));
    /// assert_eq!(end.ticks(), 4_500);
    /// ```
    #[must_use]
    pub const fn from_ticks(ticks: u64) -> Self {
        TickInstant(ticks)
    }

    /// The tick this instant holds: a counter value from [`Self::now`], or
    /// the clock reading passed to [`Self::from_ticks`].
    #[must_use]
    pub const fn ticks(self) -> u64 {
        self.0
    }

    /// Tick difference since `earlier`, as nanoseconds, saturating at zero.
    pub fn duration_since(&self, earlier: TickInstant) -> Duration {
        let nanos = self.0.saturating_sub(earlier.0);
        Duration::from_nanos(nanos)
    }

    /// Ticks since this instant, measured against [`Self::now`].
    pub fn elapsed(&self) -> Duration {
        TickInstant::now().duration_since(*self)
    }
}

/// The platform instant: [`std::time::Instant`] with the `std` feature, and
/// a [`TickInstant`] without it. See [`TickInstant`] for what a `no_std`
/// instant measures; use `TickInstant` directly for a caller-supplied clock,
/// since its constructors exist in every build.
#[cfg(not(feature = "std"))]
pub type Instant = TickInstant;

// Mutex abstraction
#[cfg(feature = "std")]
pub use std::sync::{Mutex, MutexGuard, RwLock, RwLockReadGuard, RwLockWriteGuard};

/// Channel abstraction for cross-platform message passing.
///
/// This module provides a unified interface for channels that works
/// across different platforms and feature configurations.
#[cfg(feature = "std")]
pub mod channel {
    pub use std::sync::mpsc::{Receiver, RecvError, Sender, TryRecvError, channel};
}

/// Thread abstraction for cross-platform threading support.
///
/// This module provides a unified interface for thread operations that works
/// across different platforms and feature configurations.
#[cfg(feature = "std")]
pub mod thread {
    pub use std::thread::{JoinHandle, Thread, ThreadId, sleep, spawn, yield_now};
}
