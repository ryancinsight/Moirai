//! Executor ownership of live async futures.
//!
//! Every handle-bearing future spawned through the hybrid executor is retained
//! here, as its own type-erased `Waker`, from admission until its settlement
//! has published the result, run lifecycle callbacks, and destroyed any caught
//! panic payload. The task holds only a weak reference back, so the table never
//! keeps itself alive through its entries. Retention means a future that
//! stores no waker is not destroyed, and reported cancelled, before anyone
//! cancelled it, and that cancellation and shutdown can settle parked work
//! without help from the future's event source.
//!
//! Entries are erased to `Waker`, so this table and the shutdown sweep compile
//! once regardless of how many future types the executor runs.

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
    task::Waker,
};

use moirai_core::error::{ExecutorError, ExecutorResult};

use crate::{
    registry::{CancelOutcome, TaskRegistry},
    schedule::job::run_caught,
};

#[derive(Default)]
struct Entries {
    closed: bool,
    tasks: HashMap<u64, Waker>,
}

/// Live async tasks owned by one executor.
#[derive(Default)]
pub(crate) struct AsyncTasks {
    entries: Mutex<Entries>,
}

impl AsyncTasks {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, Entries> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Retain a live task until its settlement removes it.
    ///
    /// # Errors
    /// Returns `ShuttingDown` once shutdown closed admission; the task is not
    /// retained and the caller still owns its unpolled future.
    pub(super) fn register(&self, id: u64, task: Waker) -> ExecutorResult<()> {
        let refused = {
            let mut entries = self.lock();
            if entries.closed {
                Some(task)
            } else {
                let previous = entries.tasks.insert(id, task);
                debug_assert!(previous.is_none(), "task registry issues unique ids");
                None
            }
        };
        // Release task references only after the table lock.
        match refused {
            Some(task) => {
                drop(task);
                Err(ExecutorError::ShuttingDown)
            }
            None => Ok(()),
        }
    }

    /// Release the executor's reference to a task.
    pub(super) fn remove(&self, id: u64) {
        // The entry may hold the last reference: destroy it after unlocking.
        let removed = self.lock().tasks.remove(&id);
        drop(removed);
    }

    /// Wake a live task whose cancel flag is already published.
    ///
    /// The poll owner observes the flag at its next poll boundary, so an idle
    /// task is settled without its event source. Unknown or settled ids are
    /// ignored.
    pub(crate) fn wake(&self, id: u64) {
        let task = self.lock().tasks.get(&id).cloned();
        if let Some(task) = task {
            task.wake();
        }
    }

    /// Whether the executor still retains task `id`.
    #[cfg(test)]
    pub(crate) fn retains(&self, id: u64) -> bool {
        self.lock().tasks.contains_key(&id)
    }

    /// Close admission and clone every live entry.
    ///
    /// Entries stay in the table: only settlement removes them, so concurrent
    /// shutdown callers can each settle the same tasks.
    pub(crate) fn close_and_snapshot(&self) -> Vec<(u64, Waker)> {
        let mut entries = self.lock();
        entries.closed = true;
        entries
            .tasks
            .iter()
            .map(|(id, task)| (*id, task.clone()))
            .collect()
    }

    /// Cancel every live task and wake it outside the table lock.
    ///
    /// Each wake is contained, so a panicking completion callback cannot skip
    /// cancellation of the remaining tasks.
    pub(crate) fn shutdown(&self, registry: &TaskRegistry) {
        for (id, task) in self.close_and_snapshot() {
            match registry.request_cancel(id) {
                Some(CancelOutcome::Requested) => {
                    let _ = run_caught(move || task.wake());
                }
                Some(CancelOutcome::AlreadyCompleted) | None => drop(task),
            }
        }
    }
}

/// A task's weak link back to the table that retains it.
pub(super) struct Registration {
    tasks: Weak<AsyncTasks>,
    id: u64,
}

impl Registration {
    pub(super) fn new(tasks: &Arc<AsyncTasks>, id: u64) -> Self {
        Self {
            tasks: Arc::downgrade(tasks),
            id,
        }
    }

    /// Release the table's reference, if the executor still exists.
    pub(super) fn remove(&self) {
        if let Some(tasks) = self.tasks.upgrade() {
            tasks.remove(self.id);
        }
    }
}
