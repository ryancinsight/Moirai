use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, PoisonError};

/// A wait group for synchronizing multiple threads (Go-inspired).
/// This provides value beyond standard library primitives.
pub struct WaitGroup {
    counter: AtomicU64,
    wait_lock: Mutex<()>,
    cond: Condvar,
}

impl fmt::Debug for WaitGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WaitGroup")
            .field("counter", &self.counter.load(Ordering::Relaxed))
            .finish()
    }
}

impl Default for WaitGroup {
    fn default() -> Self {
        Self::new()
    }
}

impl WaitGroup {
    /// Create a new wait group.
    pub fn new() -> Self {
        Self {
            counter: AtomicU64::new(0),
            wait_lock: Mutex::new(()),
            cond: Condvar::new(),
        }
    }

    /// Add to the wait group counter.
    pub fn add(&self, delta: u64) {
        if delta == 0 {
            return;
        }
        let mut current = self.counter.load(Ordering::Relaxed);
        loop {
            let next = current
                .checked_add(delta)
                .expect("WaitGroup counter overflow");
            match self.counter.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(actual) => current = actual,
            }
        }
    }

    /// Decrement the wait group counter.
    pub fn done(&self) {
        let mut current = self.counter.load(Ordering::Relaxed);
        loop {
            if current == 0 {
                panic!("WaitGroup counter decremented below zero");
            }
            match self.counter.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    if current == 1 {
                        // Lock before notifying so a concurrent `wait()`
                        // cannot observe `counter > 0` and miss this signal.
                        let _guard = self
                            .wait_lock
                            .lock()
                            .unwrap_or_else(PoisonError::into_inner);
                        self.cond.notify_all();
                    }
                    return;
                }
                Err(actual) => current = actual,
            }
        }
    }

    /// Wait for the counter to reach zero.
    pub fn wait(&self) {
        if self.counter.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut guard = self
            .wait_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while self.counter.load(Ordering::Acquire) > 0 {
            guard = self
                .cond
                .wait(guard)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }
}
