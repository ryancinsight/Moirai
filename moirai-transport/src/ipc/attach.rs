use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, PoisonError};

use moirai_core::ipc::{IpcError, SharedQueue};

use super::{ATTACH_ATTEMPTS, IPC_QUEUE_CAPACITY, IpcFrame, QueueHandle};
use crate::{TransportError, TransportResult, lock_mutex};

pub(super) struct AttachFlight {
    state: Mutex<Option<Option<QueueHandle>>>,
    cv: Condvar,
}

impl AttachFlight {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(None),
            cv: Condvar::new(),
        }
    }

    pub(super) fn complete(&self, outcome: Option<QueueHandle>) {
        let mut guard = lock_mutex(&self.state);
        *guard = Some(outcome);
        self.cv.notify_all();
    }

    pub(super) fn wait(&self) -> Option<QueueHandle> {
        let mut guard = lock_mutex(&self.state);
        loop {
            if let Some(outcome) = guard.as_ref() {
                return outcome.clone();
            }
            guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

pub(super) struct AttachGuard<'a> {
    pub(super) attaching: &'a Mutex<HashMap<String, Arc<AttachFlight>>>,
    pub(super) name: &'a str,
    pub(super) flight: &'a Arc<AttachFlight>,
    pub(super) completed: bool,
}

impl Drop for AttachGuard<'_> {
    fn drop(&mut self) {
        {
            let mut attaching = lock_mutex(self.attaching);
            attaching.remove(self.name);
        }
        if !self.completed {
            self.flight.complete(None);
        }
    }
}

pub(super) fn is_permanent_open_error(error: &IpcError) -> bool {
    match error {
        IpcError::PermissionDenied => true,
        #[cfg(unix)]
        IpcError::SystemError(code) => *code == libc::EACCES || *code == libc::EPERM,
        _ => false,
    }
}

pub(super) fn attach_with(
    mut open: impl FnMut() -> Result<SharedQueue<IpcFrame>, IpcError>,
    mut create: impl FnMut() -> Result<SharedQueue<IpcFrame>, IpcError>,
) -> TransportResult<SharedQueue<IpcFrame>> {
    for _ in 0..ATTACH_ATTEMPTS {
        match open() {
            Ok(queue) => return Ok(queue),
            Err(error) if is_permanent_open_error(&error) => {
                return Err(TransportError::Closed);
            }
            Err(_) => {}
        }
        match create() {
            Ok(queue) => return Ok(queue),
            Err(IpcError::AlreadyExists) => std::thread::yield_now(),
            Err(_) => return Err(TransportError::Closed),
        }
    }
    Err(TransportError::Closed)
}

/// Attach to the segment `name`, creating it when no live segment holds the
/// name.
///
/// `create` is exclusive, so two parties first-touching one name cannot both
/// create it: the loser reports `AlreadyExists` and retries `open`, which
/// succeeds once the winner finishes initialising the header. That window
/// spans the winner's `ftruncate` and header stores, so the retry is bounded
/// by `ATTACH_ATTEMPTS` yields rather than a wait.
pub(super) fn attach(name: &str) -> TransportResult<SharedQueue<IpcFrame>> {
    attach_with(
        || SharedQueue::open(name, IPC_QUEUE_CAPACITY),
        || SharedQueue::create(name, IPC_QUEUE_CAPACITY),
    )
}
