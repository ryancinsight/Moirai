//! Reactor-bound cancellation for independently owned socket readiness.
use std::collections::HashMap;
use std::io;
use std::sync::{
    Arc, Mutex, Weak,
    atomic::{AtomicBool, AtomicU64, Ordering},
};
use std::task::Waker;

use super::core::{FdKey, IoReactor, RegisteredFd, WaiterSet};
use super::driver_failure::DriverFailureState;
#[cfg(windows)]
use super::registration::RegistrationGeneration;
use crate::{Interest, PlatformReactor, RawFd, Reactor};

pub(super) struct WaiterCancellationState {
    platform: Arc<PlatformReactor>,
    running: Arc<AtomicBool>,
    fds: Arc<Mutex<HashMap<FdKey, RegisteredFd>>>,
    #[cfg(windows)]
    generations: Arc<Mutex<HashMap<FdKey, RegistrationGeneration>>>,
    driver_failure: DriverFailureState,
    next_id: AtomicU64,
}

impl WaiterCancellationState {
    pub(super) fn new(
        platform: Arc<PlatformReactor>,
        running: Arc<AtomicBool>,
        fds: Arc<Mutex<HashMap<FdKey, RegisteredFd>>>,
        #[cfg(windows)] generations: Arc<Mutex<HashMap<FdKey, RegistrationGeneration>>>,
        driver_failure: DriverFailureState,
    ) -> Arc<Self> {
        Arc::new(Self {
            platform,
            running,
            fds,
            #[cfg(windows)]
            generations,
            driver_failure,
            next_id: AtomicU64::new(0),
        })
    }

    pub(super) fn reserve(
        self: &Arc<Self>,
        fd: RawFd,
        interest: Interest,
    ) -> io::Result<WaiterCancellation> {
        let id = self
            .next_id
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| io::Error::other("reactor waiter cancellation identity exhausted"))?
            + 1;
        Ok(WaiterCancellation {
            state: Arc::downgrade(self),
            key: FdKey::from(fd),
            id,
            interest,
        })
    }

    #[cfg(all(test, windows))]
    pub(super) fn has_interest(&self, key: FdKey, interest: Interest) -> bool {
        let fds = self.fds.lock().unwrap_or_else(|poison| poison.into_inner());
        fds.get(&key).is_some_and(|entry| {
            (!interest.readable || entry.read_waker.as_ref().is_some_and(WaiterSet::is_owned))
                && (!interest.writable
                    || entry.write_waker.as_ref().is_some_and(WaiterSet::is_owned))
        })
    }

    fn refresh(&self, cancellation: &WaiterCancellation, waker: &Waker) -> io::Result<bool> {
        // Clone outside the lock and return all unused/displaced wakers to
        // this stack frame, so custom callbacks never execute while locked.
        let read = cancellation.interest.readable.then(|| waker.clone());
        let write = cancellation.interest.writable.then(|| waker.clone());
        let mut fds = self.fds.lock().unwrap_or_else(|poison| poison.into_inner());
        if let Some(error) = self.driver_failure.registration_error() {
            return Err(error);
        }
        let Some(info) = fds.get_mut(&cancellation.key) else {
            return Ok(false);
        };
        let (read_active, retired_read) = match read {
            Some(waker) => {
                let (active, retired) =
                    WaiterSet::refresh(&mut info.read_waker, cancellation.id, waker);
                (active, Some(retired))
            }
            None => (false, None),
        };
        let (write_active, retired_write) = match write {
            Some(waker) => {
                let (active, retired) =
                    WaiterSet::refresh(&mut info.write_waker, cancellation.id, waker);
                (active, Some(retired))
            }
            None => (false, None),
        };
        drop(fds);
        drop(retired_read);
        drop(retired_write);
        Ok((!cancellation.interest.readable || read_active)
            && (!cancellation.interest.writable || write_active)
            && (cancellation.interest.readable || cancellation.interest.writable))
    }

    fn cancel(&self, cancellation: &WaiterCancellation) {
        let mut fds = self.fds.lock().unwrap_or_else(|poison| poison.into_inner());
        let Some(fd_info) = fds.get_mut(&cancellation.key) else {
            return;
        };
        let read = if cancellation.interest.readable {
            WaiterSet::remove(&mut fd_info.read_waker, cancellation.id)
        } else {
            None
        };
        let write = if cancellation.interest.writable {
            WaiterSet::remove(&mut fd_info.write_waker, cancellation.id)
        } else {
            None
        };
        let cancel_read = read.is_some() && fd_info.read_waker.is_none();
        let cancel_write = write.is_some() && fd_info.write_waker.is_none();
        if !cancel_read && !cancel_write {
            drop(fds);
            drop(read);
            drop(write);
            return;
        }
        let remaining = Interest {
            readable: fd_info.interest.readable && !cancel_read,
            writable: fd_info.interest.writable && !cancel_write,
            error: fd_info.interest.error,
        };
        let platform_result = self
            .platform
            .update_registration(cancellation.key.0 as RawFd, remaining);
        let mut platform_error = None;
        let mut stranded = None;
        let remove = match platform_result {
            Ok(()) => {
                fd_info.interest = remaining;
                !remaining.readable && !remaining.writable
            }
            Err(failure) if failure.descriptor_closed() => true,
            Err(failure) => {
                platform_error = Some(failure.into_error());
                false
            }
        };
        if remove {
            stranded = fds.remove(&cancellation.key);
            #[cfg(windows)]
            self.generations
                .lock()
                .unwrap_or_else(|poison| poison.into_inner())
                .remove(&cancellation.key);
        }
        drop(fds);
        drop(read);
        drop(write);
        if let Some(info) = stranded {
            if let Some(waiters) = info.read_waker {
                waiters.wake();
            }
            if let Some(waiters) = info.write_waker {
                waiters.wake();
            }
        }
        if let Some(error) = platform_error {
            self.publish_failure(error);
        } else if let Err(error) = self.platform.wake() {
            self.publish_failure(error);
        }
    }

    fn publish_failure(&self, error: io::Error) {
        let _ = self
            .driver_failure
            .publish(error, &self.running, &self.fds, || {
                #[cfg(windows)]
                self.generations
                    .lock()
                    .unwrap_or_else(|poison| poison.into_inner())
                    .clear();
            });
    }
}

/// An exact registration identity bound to its originating reactor.
pub(crate) struct WaiterCancellation {
    state: Weak<WaiterCancellationState>,
    key: FdKey,
    id: u64,
    interest: Interest,
}

impl WaiterCancellation {
    pub(super) const fn id(&self) -> u64 {
        self.id
    }

    pub(crate) fn is_bound_to(&self, reactor: &IoReactor) -> bool {
        self.state.as_ptr() == Arc::as_ptr(&reactor.waiter_cancellations)
    }

    /// Update the task waker if the registration is still armed. A false
    /// result is a consumed readiness hint (or a retired reactor).
    pub(crate) fn refresh(&self, waker: &Waker) -> io::Result<bool> {
        match self.state.upgrade() {
            Some(state) => state.refresh(self, waker),
            None => Ok(false),
        }
    }
}

impl Drop for WaiterCancellation {
    fn drop(&mut self) {
        if let Some(state) = self.state.upgrade() {
            state.cancel(self);
        }
    }
}
