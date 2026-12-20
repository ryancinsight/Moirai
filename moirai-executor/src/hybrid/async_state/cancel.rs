//! Weak registry mapping live async task IDs to their cancel-wake handle.

use std::{
    collections::HashMap,
    future::Future,
    sync::{Arc, Mutex, Weak},
};

use super::future_state::AsyncFutureState;
use crate::{registry::StateLease, schedule::WorkSubmit};

pub(crate) trait CancelWake: Send + Sync {
    fn wake_for_cancel(self: Arc<Self>);
}

#[derive(Default)]
pub(crate) struct AsyncCancelWakers {
    entries: Mutex<HashMap<u64, Weak<dyn CancelWake>>>,
}

impl AsyncCancelWakers {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    fn lock_entries(&self) -> std::sync::MutexGuard<'_, HashMap<u64, Weak<dyn CancelWake>>> {
        self.entries
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn insert(&self, task_id: u64, wake: Weak<dyn CancelWake>) {
        self.lock_entries().insert(task_id, wake);
    }

    pub(crate) fn remove(&self, task_id: u64) {
        self.lock_entries().remove(&task_id);
    }

    pub(crate) fn wake_and_remove(&self, task_id: u64) {
        let wake = self.lock_entries().remove(&task_id);
        if let Some(target) = wake.and_then(|weak| weak.upgrade()) {
            target.wake_for_cancel();
        }
    }
}

impl<S, F, L> CancelWake for AsyncFutureState<S, F, L>
where
    S: WorkSubmit,
    F: Future + Send + 'static,
    F::Output: Send + 'static,
    L: StateLease,
{
    fn wake_for_cancel(self: Arc<Self>) {
        self.schedule_wake();
    }
}
